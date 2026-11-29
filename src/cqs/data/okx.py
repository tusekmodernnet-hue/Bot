"""OKX public history archive: one file a day for every perpetual swap (1-minute candles, funding settlements),
delisted swaps included. Used by round 19 (research/preregistration.md, "Runda 19") to replicate R9A on OKX.

- Files: https://www.okx.com/cdn/okex/traderecords/candlesticks/daily/YYYYMMDD/allswap-candlesticks-YYYY-MM-DD.zip
  and .../swaprates/daily/YYYYMMDD/allswap-fundingrates-YYYY-MM-DD.zip. The history API
  (api/v5/public/market-data-history) links to static.okx.com, which the proxy refuses; the same paths on
  www.okx.com/cdn download. OKX publishes no checksums, so the SHA-256 of every file goes into the manifest.
- A file named D covers the UTC+8 day, [D-1 16:00, D 16:00) UTC, so a UTC day is rebuilt from two files. The last
  file without holdout hours is 2025-05-31 and the last complete UTC day is 2025-05-30; later files are never
  requested.
- Candle rows: instrument_name, open, high, low, close, vol (contracts), vol_ccy (base currency), vol_quote (quote
  currency), open_time (ms), confirm. Rows can repeat (identical copies). vol_ccy and vol_quote are empty before
  late 2023, so the quote volume is vol x ctVal x price: ctVal = vol_ccy / vol where both are given, else the
  instruments API. A swap that was delisted carries "#OLD#<ms>" after its name in the candle files; the name
  without it is the family (one family can have several incarnations, never at the same time).
- Funding rows: instrument_name, funding_rate, funding_time (ms, some seconds after the settlement). A positive
  rate is paid by longs to shorts. The files are missing from 2021-10-01 to 2022-01-16.

Run: python -m cqs.data.okx  -> data/parquet/okx/..., download_summary.json
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import io
import json
import re
import sys
import urllib.parse
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from cqs import config
from cqs.data import guard, store
from cqs.data.archive import ArchiveError, _http_get

BASE = "https://www.okx.com/cdn/okex/traderecords"
INSTRUMENTS_URL = "https://www.okx.com/api/v5/public/instruments?instType=SWAP"
MARKET = "okx"
FIRST_DAY = pd.Timestamp("2021-09-01")          # first daily all-swap file
FILE_SHIFT = pd.Timedelta(hours=16)             # file D starts at D - 8 h UTC and ends at D + 16 h UTC
OLD = re.compile(r"(#OLD#\d+|-OLD)$")         # a delisted incarnation in the files up to the format switch
RATIO_TOL = 0.02                                # a day's vol_ccy / vol must be within 2% of the contract's ctVal
LIFE_GAP = pd.Timedelta(days=7)                 # more days than this without a bar end a contract's trading life
KIND = {"candles": ("candlesticks", "allswap-candlesticks"), "funding": ("swaprates", "allswap-fundingrates")}
PART_COLS = ["instrument", "day", "first_bar", "last_bar", "open", "high", "low", "close", "vol", "vol_ccy",
             "vol_quote", "vol_px", "n_bars", "n_traded"]


def raw_dir() -> Path:
    return config.RAW_DIR / MARKET


def key(kind: str, day) -> str:
    d = pd.Timestamp(day)
    folder, stem = KIND[kind]
    return f"{folder}/daily/{d:%Y%m%d}/{stem}-{d:%Y-%m-%d}.zip"


def last_file_day(end=None) -> pd.Timestamp:
    """Last file day whose hours all fall before `end` (default: just before the holdout)."""
    e = guard.resolve_end(end).tz_convert(None)
    return (e - FILE_SHIFT).floor("D")


def file_days(start=FIRST_DAY, end=None) -> list[pd.Timestamp]:
    return list(pd.date_range(pd.Timestamp(start), last_file_day(end), freq="1D"))


def family(name: str) -> str:
    return OLD.sub("", name)


def inst_type(fam: str) -> str | None:
    m = re.search(r"-(USDT|USDC|USD)-SWAP$", fam)
    return m.group(1) if m else None


def token(fam: str) -> str:
    return fam.split("-")[0]


# ------------------------------------------------------------------ download
def download_file(k: str) -> tuple[str, str | None]:
    """(key, sha256) of one file, cached under data/raw/okx; sha256 None if OKX has no such file."""
    path = raw_dir() / k
    if not path.exists():
        try:
            payload = _http_get(f"{BASE}/{urllib.parse.quote(k)}", timeout=120.0, retries=6)
        except FileNotFoundError:
            return k, None
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        tmp.write_bytes(payload)
        tmp.replace(path)
    return k, hashlib.sha256(path.read_bytes()).hexdigest()


def download(kind: str, days, workers: int = 8, log=print) -> dict[str, str | None]:
    keys = [key(kind, d) for d in days]
    out: dict[str, str | None] = {}
    with cf.ThreadPoolExecutor(workers) as ex:
        for i, (k, h) in enumerate(ex.map(download_file, keys)):
            out[k] = h
            if (i + 1) % 100 == 0:
                log(f"{kind}: {i + 1}/{len(keys)}")
    return out


# ------------------------------------------------------------------ parse
def _read_zip(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.endswith(".csv")]
        if len(names) != 1:
            raise ArchiveError(f"{path}: expected one csv, found {names}")
        return pd.read_csv(io.BytesIO(z.read(names[0])))


def parse_candles(path: Path) -> tuple[pd.DataFrame, int]:
    """Rows of one candle file with exact repeats dropped, and the number of (instrument, minute) keys that still
    have two different rows (the last one is kept; the count goes into the download summary)."""
    df = _read_zip(path)
    df = df.drop_duplicates()
    dup = df.duplicated(["instrument_name", "open_time"], keep="last")
    conflicts = int(dup.sum())
    df = df[~dup]
    for c in ("open", "high", "low", "close", "vol", "vol_ccy", "vol_quote"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.assign(open_time=pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True))
    return df.rename(columns={"instrument_name": "instrument"}).reset_index(drop=True), conflicts


def day_parts(df: pd.DataFrame) -> pd.DataFrame:
    """Per instrument and UTC day, the part of the day in one file: OHLC, volumes, and vol_px = sum of
    vol x (o + h + l + c) / 4, which times ctVal is the quote volume. Holdout minutes are dropped."""
    df = guard.enforce(df, "open_time")
    if df.empty:
        return pd.DataFrame(columns=PART_COLS)
    df = df.sort_values(["instrument", "open_time"])
    px = (df["open"] + df["high"] + df["low"] + df["close"]) / 4.0
    df = df.assign(day=df["open_time"].dt.floor("1D"), vol_px=df["vol"] * px, traded=(df["vol"] > 0).astype(int))
    g = df.groupby(["instrument", "day"], sort=False)
    out = g.agg(first_bar=("open_time", "first"), last_bar=("open_time", "last"), open=("open", "first"),
                high=("high", "max"), low=("low", "min"), close=("close", "last"), vol=("vol", "sum"),
                vol_ccy=("vol_ccy", lambda s: s.sum(min_count=1)),
                vol_quote=("vol_quote", lambda s: s.sum(min_count=1)), vol_px=("vol_px", "sum"),
                n_bars=("open_time", "size"), n_traded=("traded", "sum")).reset_index()
    return out[PART_COLS]


def _merge(p: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """One bar per key from parts sorted by their first minute: first open, last close, extremes and sums."""
    g = p.sort_values(keys + ["first_bar"]).groupby(keys, sort=False)
    return g.agg(first_bar=("first_bar", "min"), last_bar=("last_bar", "max"), open=("open", "first"),
                 high=("high", "max"), low=("low", "min"), close=("close", "last"), vol=("vol", "sum"),
                 vol_ccy=("vol_ccy", lambda s: s.sum(min_count=1)),
                 vol_quote=("vol_quote", lambda s: s.sum(min_count=1)), vol_px=("vol_px", "sum"),
                 n_bars=("n_bars", "sum"), n_traded=("n_traded", "sum")).reset_index()


def combine_parts(parts: pd.DataFrame) -> pd.DataFrame:
    """One bar per instrument and UTC day from the parts of two files."""
    out = _merge(parts, ["instrument", "day"])
    out["family"] = out["instrument"].map(family)
    out["type"] = out["family"].map(inst_type)
    return out.rename(columns={"day": "open_time"})


def parse_funding(path: Path) -> pd.DataFrame:
    df = _read_zip(path)
    df = df.drop_duplicates()
    out = pd.DataFrame({"family": df["instrument_name"].astype(str).map(family),
                        "funding_time": pd.to_datetime(df["funding_time"].astype("int64"), unit="ms", utc=True),
                        "rate": pd.to_numeric(df["funding_rate"], errors="coerce")})
    out = guard.enforce(out, "funding_time")
    return out.drop_duplicates(["family", "funding_time"], keep="last").reset_index(drop=True)


def _parts_of(path: str) -> tuple[pd.DataFrame, int]:
    df, conflicts = parse_candles(Path(path))
    return day_parts(df), conflicts


# ------------------------------------------------------------------ store
def daily_path() -> Path:
    return store.parquet_path(MARKET, store.KLINES, "allswap", "1d")


def funding_path() -> Path:
    return store.parquet_path(MARKET, store.FUNDING, "allswap")


def instruments_path() -> Path:
    return config.PARQUET_DIR / MARKET / "instruments.json"


def summary_path() -> Path:
    return config.PARQUET_DIR / MARKET / "download_summary.json"


def _write(df: pd.DataFrame, out: Path, dataset: str, tcol: str, sources: dict) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    manifest = {"market": MARKET, "dataset": dataset, "symbol": "allswap", "rows": len(df),
                "first": str(df[tcol].min()) if len(df) else None, "last": str(df[tcol].max()) if len(df) else None,
                "sources": sources}
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=1))


def complete_days(candle_sources: dict[str, str | None]) -> pd.DatetimeIndex:
    """UTC days covered by two downloaded files (file D and file D + 1)."""
    have = {pd.Timestamp(re.search(r"(\d{4}-\d{2}-\d{2})\.zip$", k).group(1)) for k, h in candle_sources.items() if h}
    days = sorted(d for d in have if d + pd.Timedelta(days=1) in have)
    return pd.DatetimeIndex(days).tz_localize("UTC")


def build(workers: int = 4, log=print) -> dict:
    """Download every file up to the holdout and write the daily bars and the funding table."""
    days = file_days()
    csrc = download("candles", days, log=log)
    fsrc = download("funding", days, log=log)
    paths = [str(raw_dir() / k) for k, h in csrc.items() if h]
    frames, conflicts = [], {}
    with cf.ProcessPoolExecutor(workers) as ex:
        for i, (path, (p, n)) in enumerate(zip(paths, ex.map(_parts_of, paths, chunksize=4))):
            frames.append(p)
            if n:
                conflicts[Path(path).name] = n
            if (i + 1) % 100 == 0:
                log(f"parsed {i + 1}/{len(paths)}")
    full = complete_days(csrc)
    daily = combine_parts(pd.concat(frames, ignore_index=True))
    daily = daily[daily["open_time"].isin(full)].sort_values(["open_time", "instrument"]).reset_index(drop=True)
    _write(daily, daily_path(), store.KLINES, "open_time", {k: h for k, h in csrc.items() if h})
    fund = [parse_funding(raw_dir() / k) for k, h in fsrc.items() if h]
    fund = pd.concat(fund, ignore_index=True).drop_duplicates(["family", "funding_time"], keep="last")
    fund = fund.sort_values(["funding_time", "family"]).reset_index(drop=True)
    _write(fund, funding_path(), store.FUNDING, "funding_time", {k: h for k, h in fsrc.items() if h})
    summ = {"file_days": [str(days[0].date()), str(days[-1].date())],
            "complete_utc_days": [str(full[0].date()), str(full[-1].date())] if len(full) else None,
            "candle_files": sum(1 for h in csrc.values() if h),
            "candle_files_missing": sorted(k for k, h in csrc.items() if not h),
            "funding_files": sum(1 for h in fsrc.values() if h),
            "funding_files_missing": sorted(k for k, h in fsrc.items() if not h),
            "conflicting_minutes": conflicts,
            "daily_rows": len(daily), "instruments": int(daily["instrument"].nunique()),
            "funding_rows": len(fund), "end": str(guard.resolve_end(None))}
    summary_path().write_text(json.dumps(summ, indent=1))
    return summ


def fetch_instruments() -> dict:
    """The live SWAP instruments (ctVal per instrument), saved with the SHA-256 of the response."""
    raw = _http_get(INSTRUMENTS_URL, timeout=60.0, retries=6)
    data = json.loads(raw)
    rows = [{k: a.get(k) for k in ("instId", "ctVal", "ctMult", "ctValCcy", "ctType", "settleCcy", "listTime",
                                     "expTime", "state", "lever")} for a in data.get("data", [])]
    out = {"fetched": pd.Timestamp.now(tz="UTC").isoformat(), "sha256": hashlib.sha256(raw).hexdigest(),
           "instruments": rows}
    instruments_path().parent.mkdir(parents=True, exist_ok=True)
    instruments_path().write_text(json.dumps(out, indent=1))
    return out


# ------------------------------------------------------------------ load
def load_daily(end=None) -> pd.DataFrame:
    return store._load(daily_path(), "open_time", None, end).reset_index(drop=True)


def load_funding(end=None) -> pd.DataFrame:
    f = store._load(funding_path(), "funding_time", None, end).reset_index(drop=True)
    return f.assign(family=f["family"].map(family))


def lives(daily: pd.DataFrame) -> pd.DataFrame:
    """`daily` with a `contract` column: one trading life of a family. The names of one swap change at the format
    switch of the files (a later-delisted swap is "<name>#OLD#<ms>" or "<name>-OLD" up to 2023-08-20 and "<name>"
    after it), so a contract is the family's rows without a gap of more than LIFE_GAP; a later life (a relisting)
    is "<family>~2", "~3"..."""
    d = daily.assign(family=daily["instrument"].map(family))
    d = d.assign(type=d["family"].map(inst_type)).sort_values(["family", "open_time", "first_bar"])
    gap = d.groupby("family")["open_time"].diff() > LIFE_GAP
    n = gap.astype(int).groupby(d["family"]).cumsum()
    d["contract"] = d["family"] + np.where(n > 0, "~" + (n + 1).astype(str), "")
    return d.sort_values(["open_time", "contract"]).reset_index(drop=True)


def contract_daily(d: pd.DataFrame) -> pd.DataFrame:
    """One bar per contract and UTC day (rows of `lives`): on the switch day a swap's two names become one bar."""
    out = _merge(d, ["contract", "open_time"])
    first = d.drop_duplicates("contract").set_index("contract")
    out["family"] = out["contract"].map(first["family"])
    out["type"] = out["contract"].map(first["type"])
    return out.sort_values(["open_time", "contract"]).reset_index(drop=True)


def format_switch(daily: pd.DataFrame) -> pd.Timestamp:
    """First UTC day with vol_ccy: that day is mixed (only its last 8 hours have it), every later day has it."""
    return daily.loc[daily["vol_ccy"].notna(), "open_time"].min()


def contract_values(d: pd.DataFrame) -> tuple[pd.Series, dict]:
    """ctVal per contract (rows of `lives`): vol_ccy / vol on the days after the format switch, rounded to the power
    of ten OKX uses; a contract whose days disagree by more than RATIO_TOL gets none. Contracts that ended before the
    switch get none here (see `impute_contract_values`)."""
    sw = format_switch(d)
    p = d[(d["open_time"] > sw) & (d["vol"] > 0) & d["vol_ccy"].notna()]
    ratio = p["vol_ccy"] / p["vol"]
    ct = 10.0 ** np.log10(ratio.groupby(p["contract"]).median()).round()
    dev = (ratio / p["contract"].map(ct) - 1.0).abs().groupby(p["contract"]).max()
    bad = sorted(dev.index[dev > RATIO_TOL])
    ct = ct.drop(bad)
    q = p[p["vol_quote"] > 0]
    err = (q["vol_px"] * q["contract"].map(ct) / q["vol_quote"] - 1.0).abs().dropna()
    rep = {"format_switch": str(sw.date()), "from_files": int(len(ct)), "inconsistent": bad,
           "max_day_deviation": float(dev.drop(bad).max()) if len(dev.drop(bad)) else None,
           "quote_volume_abs_error_median": float(err.median()) if len(err) else None,
           "quote_volume_abs_error_p99": float(err.quantile(0.99)) if len(err) else None}
    return ct, rep


def impute_contract_values(d: pd.DataFrame, known: pd.Series, binance_qv: pd.DataFrame, match) -> tuple[pd.Series, dict]:
    """ctVal of the contracts that ended before the format switch, from the token's Binance volume on the same
    days: ctVal = the power of ten nearest to rho / median(vol_px / Binance quote volume), where rho is the median
    over contracts with a known ctVal of their own median ratio of OKX to Binance quote volume before the switch.
    `match(token)` gives the Binance symbol or None. The same estimate on the known contracts is the accuracy check.
    Contracts without a Binance match or with fewer than 5 common days keep no value."""
    sw = format_switch(d)
    pre = d[(d["open_time"] < sw) & (d["vol_px"] > 0) & (d["type"] == "USDT")]
    ratio = {}
    for c, g in pre.groupby("contract"):
        b = match(token(c))
        if b is None or b not in binance_qv.columns:
            continue
        bq = binance_qv[b].reindex(g["open_time"]).to_numpy(dtype=float)
        ok = np.isfinite(bq) & (bq > 0)
        if ok.sum() >= 5:
            ratio[c] = float(np.median(g["vol_px"].to_numpy()[ok] / bq[ok]))
    ratio = pd.Series(ratio, dtype=float)
    kn = ratio[ratio.index.isin(known.index)]
    log_rho = float(np.median(np.log10(kn * known[kn.index]))) if len(kn) else float("nan")
    est = 10.0 ** (log_rho - np.log10(ratio)).round()
    acc = float(np.isclose(est[kn.index], known[kn.index]).mean()) if len(kn) else float("nan")
    todo = sorted(set(pre["contract"]) - set(known.index))
    out = est.reindex([c for c in todo if c in est.index])
    rep = {"log10_venue_ratio": log_rho, "venue_ratio": 10 ** log_rho, "checked_on_known": int(len(kn)),
           "accuracy_on_known": acc, "imputed": {c: float(v) for c, v in out.items()},
           "without_value": [c for c in todo if c not in out.index]}
    return out, rep


def quote_volume(d: pd.DataFrame, ct: pd.Series) -> pd.Series:
    """USDT volume per row: ctVal x vol_px, one formula for the whole period (NaN when ctVal is unknown). After the
    switch it matches the files' vol_quote to a median 0.01%."""
    return d["vol_px"] * d["contract"].map(ct)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv if argv is not None else sys.argv[1:])
    s = build(workers=a.workers, log=lambda m: print(m, flush=True))
    fetch_instruments()
    print(json.dumps({k: v for k, v in s.items() if not k.endswith("_missing")} |
                     {k: len(v) for k, v in s.items() if k.endswith("_missing")}, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
