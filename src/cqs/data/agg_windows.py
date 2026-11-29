"""Binance archive aggregated trades (aggTrades) in short windows around chosen times. Round 17 needs the trades of
the minutes around funding settlements of about 200 contracts, not their full trade histories.

- Daily archive files `data/futures/um/daily/aggTrades/<SYMBOL>/<SYMBOL>-aggTrades-<YYYY-MM-DD>.zip`, each verified
  against its published SHA-256 like every archive download. A day the archive does not have (404) is recorded as
  missing in the manifest and never filled.
- Each trade keeps its time (UTC; milliseconds or microseconds detected per value), price, quantity and whether the
  buyer was the maker: true when the aggressor sold (the trade is at the bid), false when the aggressor bought (at
  the ask).
- Stored per symbol as `windows.parquet`: the trades inside each requested window [start, end], tagged with the
  window's anchor time, with a manifest of the windows, the missing days and the checksum of every source file, so
  `store.data_fingerprint`-style fingerprints cover them.
- Windows reaching the locked holdout are refused before any request; loads go through the holdout guard.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
from pathlib import Path

import pandas as pd

from cqs import config
from cqs.data import archive, guard, parsers, store

MARKET = "futures/um"
DATASET = "aggTrades"
NAME = "windows"
COLUMNS = ["agg_trade_id", "price", "quantity", "first_trade_id", "last_trade_id", "transact_time", "is_buyer_maker"]
DAY = pd.Timedelta(days=1)


def key(symbol: str, day) -> str:
    d = pd.Timestamp(day).strftime("%Y-%m-%d")
    return f"data/{MARKET}/daily/{DATASET}/{symbol}/{symbol}-{DATASET}-{d}.zip"


def path(symbol: str) -> Path:
    return store.parquet_path(MARKET, DATASET, symbol, NAME)


def parse(p: Path) -> pd.DataFrame:
    """One daily aggTrades file: trade_time, price, quantity, buyer_maker (bool), sorted by trade_time."""
    df = parsers.read_zip_csv(p, COLUMNS)
    if df.empty:
        return _empty()
    out = pd.DataFrame({"trade_time": parsers.epoch_to_utc(df["transact_time"]),
                        "price": df["price"].astype("float64"),
                        "quantity": df["quantity"].astype("float64"),
                        "buyer_maker": df["is_buyer_maker"].astype(str).str.strip().str.lower().eq("true")})
    return out.sort_values("trade_time", kind="stable").reset_index(drop=True)


def _empty() -> pd.DataFrame:
    return pd.DataFrame({"trade_time": pd.Series(dtype="datetime64[ms, UTC]"), "price": pd.Series(dtype="float64"),
                         "quantity": pd.Series(dtype="float64"), "buyer_maker": pd.Series(dtype="bool")})


def _fetch(k: str) -> Path | None:
    try:
        return archive.download(k)
    except FileNotFoundError:
        return None


def _windows(windows) -> list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    out = sorted({(store._utc(a), store._utc(s), store._utc(e)) for a, s, e in windows})
    late = [w for w in out if w[2] >= config.HOLDOUT_START]
    if late and not guard.holdout_open():
        raise guard.HoldoutAccessError(f"{len(late)} windows reach the locked holdout, the first ending {late[0][2]}")
    return out


def build(symbol: str, windows, workers: int = 8) -> Path:
    """Download (cached) the daily files the windows `(anchor, start, end)` touch and write the trades inside each
    window, tagged with its anchor, to one Parquet file with a manifest."""
    wins = _windows(windows)
    days = sorted({d for _, s, e in wins for d in pd.date_range(s.floor("1D"), e.floor("1D"), freq="1D")})
    keys = [key(symbol, d) for d in days]
    with cf.ThreadPoolExecutor(workers) as ex:
        paths = list(ex.map(_fetch, keys))
    frames, sources = [], {}
    for d, k, p in zip(days, keys, paths):
        if p is None:
            continue
        sources[k] = store._sha256(p)
        t = parse(p)
        for a, s, e in wins:
            if e < d or s >= d + DAY:
                continue
            w = t[(t["trade_time"] >= s) & (t["trade_time"] <= e)]
            if len(w):
                frames.append(w.assign(anchor=a))
    df = pd.concat(frames, ignore_index=True) if frames else _empty().assign(
        anchor=pd.Series(dtype="datetime64[ns, UTC]"))
    df = df.sort_values(["anchor", "trade_time"], kind="stable").reset_index(drop=True)
    out = path(symbol)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    manifest = {"market": MARKET, "dataset": DATASET, "symbol": symbol, "rows": len(df),
                "windows": [[str(a), str(s), str(e)] for a, s, e in wins],
                "days_requested": [str(d.date()) for d in days],
                "days_missing": [str(d.date()) for d, p in zip(days, paths) if p is None],
                "sources": sources}
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=1))
    return out


def manifest(symbol: str) -> dict:
    return json.loads(path(symbol).with_suffix(".manifest.json").read_text())


def load(symbol: str) -> pd.DataFrame:
    """Stored window trades of one symbol, holdout-guarded, sorted by anchor and trade time."""
    df = store._load(path(symbol), "trade_time", None, None)
    if not df.empty:
        df["anchor"] = pd.to_datetime(df["anchor"], utc=True)
    return df.sort_values(["anchor", "trade_time"], kind="stable").reset_index(drop=True)
