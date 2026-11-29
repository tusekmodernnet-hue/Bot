"""Binance archive 1-minute bars (trades and premium index) for chosen days only. Round 16 needs the minutes around
funding settlements of about 350 contracts, not their full minute histories.

- Daily archive files `data/futures/um/daily/<dataset>/<SYMBOL>/1m/<SYMBOL>-1m-<YYYY-MM-DD>.zip`, each verified
  against its published SHA-256 like every archive download. A day the daily archive does not have (404) is taken
  from the month's file `.../monthly/<dataset>/<SYMBOL>/1m/<SYMBOL>-1m-<YYYY-MM>.zip` when that file has rows on it
  (the daily premium files of February 2021 are mostly absent, the monthly ones complete). A day neither has is
  recorded as missing in the manifest and never filled.
- Stored per symbol and dataset as `1m_days.parquet`, with a manifest of the requested and missing days and the
  checksum of every source file, so `store.data_fingerprint` covers them.
- Days in the holdout are refused before any request; loads go through the holdout guard like every store load.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
from pathlib import Path

import pandas as pd

from cqs import config
from cqs.data import archive, guard, store

MARKET = "futures/um"
INTERVAL = "1m"
NAME = "1m_days"
LISTING = "1m_listing"                          # round 18: the listing day and the day after it
PREMIUM = "premiumIndexKlines"
DATASETS = (store.KLINES, PREMIUM)
COLUMNS = ["open_time", "open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_volume",
           "taker_buy_quote_volume"]


def key(dataset: str, symbol: str, day) -> str:
    d = pd.Timestamp(day).strftime("%Y-%m-%d")
    return f"data/{MARKET}/daily/{dataset}/{symbol}/{INTERVAL}/{symbol}-{INTERVAL}-{d}.zip"


def month_key(dataset: str, symbol: str, month) -> str:
    m = pd.Timestamp(month).strftime("%Y-%m")
    return f"data/{MARKET}/monthly/{dataset}/{symbol}/{INTERVAL}/{symbol}-{INTERVAL}-{m}.zip"


def path(dataset: str, symbol: str, name: str = NAME) -> Path:
    """Stored minutes of one symbol. `name` keeps separate day sets apart (round 16 uses the default, round 18
    `LISTING`), so building one never overwrites another."""
    return store.parquet_path(MARKET, dataset, symbol, name)


def utc_days(days) -> list[pd.Timestamp]:
    """Sorted unique UTC days; refuses any day in the locked holdout."""
    out = sorted({store._utc(d).normalize() for d in days})
    late = [d for d in out if d >= config.HOLDOUT_START]
    if late and not guard.holdout_open():
        raise guard.HoldoutAccessError(f"{len(late)} requested days are in the locked holdout, the first {late[0].date()}")
    return out


def _fetch(k: str) -> Path | None:
    try:
        return archive.download(k)
    except FileNotFoundError:
        return None


def _empty() -> pd.DataFrame:
    df = pd.DataFrame({c: pd.Series(dtype="float64") for c in COLUMNS})
    df["open_time"] = pd.Series(dtype="datetime64[ms, UTC]")
    return df


def build(dataset: str, symbol: str, days, workers: int = 16, name: str = NAME) -> Path:
    """Download (cached) the daily files of `days`, fill days the daily archive lacks from the monthly files, and
    write one sorted Parquet file with a manifest."""
    days = utc_days(days)
    keys = [key(dataset, symbol, d) for d in days]
    with cf.ThreadPoolExecutor(workers) as ex:
        paths = list(ex.map(_fetch, keys))
    have = [(k, p) for k, p in zip(keys, paths) if p is not None]
    frames = [f for f in (store._PARSERS[dataset](p) for _, p in have) if not f.empty]
    absent = [d for d, p in zip(days, paths) if p is None]
    mkeys = [month_key(dataset, symbol, m) for m in sorted({d.strftime("%Y-%m") for d in absent})]
    with cf.ThreadPoolExecutor(workers) as ex:
        mpaths = list(ex.map(_fetch, mkeys))
    filled: set = set()
    for k, p in zip(mkeys, mpaths):
        if p is None:
            continue
        f = store._PARSERS[dataset](p)
        day = pd.DatetimeIndex(f["open_time"]).floor("1D")
        f = f[day.isin(pd.DatetimeIndex(absent))]
        if not f.empty:
            frames.append(f)
            filled |= set(pd.DatetimeIndex(f["open_time"]).floor("1D"))
            have.append((k, p))
    df = pd.concat(frames, ignore_index=True) if frames else _empty()
    df = df.sort_values("open_time").drop_duplicates("open_time", keep="last").reset_index(drop=True)
    out = path(dataset, symbol, name)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    manifest = {"market": MARKET, "dataset": dataset, "symbol": symbol, "interval": INTERVAL, "rows": len(df),
                "days_requested": [str(d.date()) for d in days],
                "days_from_monthly": [str(d.date()) for d in absent if d in filled],
                "days_missing": [str(d.date()) for d in absent if d not in filled],
                "sources": {k: store._sha256(p) for k, p in have}}
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=1))
    return out


def manifest(dataset: str, symbol: str, name: str = NAME) -> dict:
    return json.loads(path(dataset, symbol, name).with_suffix(".manifest.json").read_text())


def load(dataset: str, symbol: str, name: str = NAME) -> pd.DataFrame:
    """Stored 1-minute bars of one symbol (only the downloaded days), holdout-guarded, indexed by open time."""
    df = store._load(path(dataset, symbol, name), "open_time", None, None)
    return df.set_index("open_time").sort_index()
