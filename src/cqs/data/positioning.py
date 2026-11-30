"""Binance USDⓈ-M positioning metrics from the public archive (dataset "metrics"), for round 22.

Each daily file holds 5-minute snapshots (create_time) of open interest, the top-trader long/short ratio by
accounts (count_toptrader_long_short_ratio) and by positions (sum_toptrader_long_short_ratio), the long/short
ratio of all accounts (count_long_short_ratio) and the taker buy/sell volume ratio (sum_taker_long_short_vol_ratio).
A snapshot stamped t is usable from t + 5 minutes (`config.METRICS_DELAY`), so the 23:55 snapshot of day d is
usable at the daily close of d (00:00 of d + 1). For alts the archive starts on 2021-12-01.

The archive has only daily files for this dataset (about 11 KB each). `build(symbol, start, end)` downloads the
files dated start..end and never a file dated in the holdout: an end on or after `config.HOLDOUT_START` is refused
before anything is listed. It writes the same Parquet file and manifest as `store.build`, so `store.load_metrics`
(holdout-guarded) reads it. An existing Parquet file is kept (BTC and ETH were built in round 5).

`daily(symbol)` gives one row per UTC day d: the mean of each ratio over the snapshots stamped on d, and the number
of those snapshots that have a value of it. Every snapshot of d is usable at the close of d. In the archive the
top-trader ratios and the taker ratio are empty from 2021-12-31 to 2022-12-13 except for a few isolated days (the
files exist, the fields are ""), for every contract checked.

Run: python -m cqs.data.positioning build --windows <csv: symbol,start,end> [--parallel 4] [--workers 12]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd

from cqs import config
from cqs.data import archive, guard, parsers, store

SPEC = archive.DatasetSpec("futures/um", store.METRICS)
RATIOS = ("count_long_short_ratio", "sum_toptrader_long_short_ratio", "count_toptrader_long_short_ratio",
          "sum_taker_long_short_vol_ratio")
_DAY = re.compile(r"-(\d{4}-\d{2}-\d{2})\.zip$")


def _utc_day(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    return t.normalize()


def check_end(end) -> pd.Timestamp:
    """The last day to download; refused when it lies in the holdout."""
    e = _utc_day(end)
    if e >= config.HOLDOUT_START:
        raise guard.HoldoutAccessError(f"metrics download up to {e.date()} would reach the holdout "
                                       f"({config.HOLDOUT_START.date()}); research downloads stop before it")
    return e


def keys_between(keys: list[str], start, end) -> list[str]:
    """Daily archive keys dated start..end (inclusive), sorted. Keys without a date are dropped."""
    a, b = _utc_day(start), check_end(end)
    out = []
    for k in keys:
        m = _DAY.search(k)
        if m and a <= pd.Timestamp(m.group(1), tz="UTC") <= b:
            out.append(k)
    return sorted(out)


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(symbol: str, start, end, workers: int = 12, force: bool = False) -> Path:
    """Download the daily metrics files of `symbol` dated start..end and write the store's Parquet file."""
    b = check_end(end)
    out = store.parquet_path("futures/um", store.METRICS, symbol)
    if out.exists() and not force:
        return out
    keys = keys_between(archive.list_files(SPEC, symbol, "daily"), start, b)
    if not keys:
        raise FileNotFoundError(f"no metrics files for {symbol} between {start} and {b.date()}")
    paths = archive.download_many(keys, workers=workers)
    frames = [parsers.parse_metrics(p) for p in paths]
    df = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    n_before = len(df)
    df = df.sort_values("create_time").drop_duplicates("create_time", keep="last")
    df = df[df["create_time"] < config.HOLDOUT_START].reset_index(drop=True)
    if df.empty:
        raise FileNotFoundError(f"metrics files for {symbol} hold no snapshot before the holdout")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    manifest = {"market": "futures/um", "dataset": store.METRICS, "symbol": symbol, "interval": None,
                "rows": len(df), "duplicates_dropped": n_before - len(df), "first": str(df["create_time"].iloc[0]),
                "last": str(df["create_time"].iloc[-1]), "requested": [str(_utc_day(start).date()), str(b.date())],
                "sources": {k: _sha256(p) for k, p in zip(keys, paths)}}
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=1))
    return out


def count_column(ratio: str) -> str:
    """Name of the column of `daily` that counts the snapshots of a day with a value of `ratio`."""
    return f"n_{ratio}"


def daily(symbol: str, start=None, end=None) -> pd.DataFrame:
    """UTC day -> mean of each ratio over the snapshots stamped that day with a value, `n_<ratio>` (how many
    snapshots of the day have a value of that ratio) and `snapshots` (all rows of the day). The archive leaves the
    top-trader and taker ratios empty on most days of 2022, so a row count alone would overstate them."""
    m = store.load_metrics(symbol, start=start, end=end)
    cols = [c for c in RATIOS if c in m.columns]
    if m.empty:
        return pd.DataFrame(columns=cols + [count_column(c) for c in cols] + ["snapshots"],
                            index=pd.DatetimeIndex([], tz="UTC"))
    day = m["create_time"].dt.floor("D")
    g = m.groupby(day)
    out = g[cols].mean()
    for c in cols:
        out[count_column(c)] = g[c].count()
    out["snapshots"] = g.size()
    out.index.name = None
    return out


def build_windows(windows: pd.DataFrame, parallel: int = 4, workers: int = 12) -> dict:
    """Build every (symbol, start, end) row; failures are reported, never hidden."""
    done, failed = [], {}
    with cf.ThreadPoolExecutor(parallel) as ex:
        futs = {ex.submit(build, r.symbol, r.start, r.end, workers): r.symbol for r in windows.itertuples()}
        for i, f in enumerate(cf.as_completed(futs), 1):
            s = futs[f]
            try:
                f.result()
                done.append(s)
                print(f"ok   {i}/{len(futs)} {s}", flush=True)
            except Exception as e:  # report and continue
                failed[s] = f"{type(e).__name__}: {e}"
                print(f"FAIL {i}/{len(futs)} {s} {failed[s]}", file=sys.stderr, flush=True)
    return {"built": len(done), "failed": failed}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cqs.data.positioning")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="download metrics for the windows in a CSV (symbol,start,end)")
    b.add_argument("--windows", required=True)
    b.add_argument("--parallel", type=int, default=4)
    b.add_argument("--workers", type=int, default=12)
    a = ap.parse_args(argv)
    w = pd.read_csv(a.windows)
    rep = build_windows(w, a.parallel, a.workers)
    print(json.dumps(rep, indent=1))
    return 1 if rep["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
