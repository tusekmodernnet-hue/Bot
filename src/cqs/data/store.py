"""Parquet store: build per-symbol datasets from the archive and load them point-in-time.

Each Parquet file has a sidecar manifest with the archive keys and SHA-256 of the source zips, so an
experiment can record exactly which data it used (`data_fingerprint`).
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import duckdb
import pandas as pd

from cqs import config
from cqs.data import archive, guard, parsers
from cqs.data.validate import strip_zombie_tail

KLINES = "klines"
FUNDING = "fundingRate"
METRICS = "metrics"

_PARSERS = {
    KLINES: parsers.parse_klines,
    "premiumIndexKlines": parsers.parse_klines,
    "markPriceKlines": parsers.parse_klines,
    "indexPriceKlines": parsers.parse_klines,
    FUNDING: parsers.parse_funding,
    METRICS: parsers.parse_metrics,
}
_TIME_COL = {FUNDING: "funding_time", METRICS: "create_time"}


def parquet_path(market: str, dataset: str, symbol: str, interval: str | None = None) -> Path:
    name = f"{interval}.parquet" if interval else "all.parquet"
    return config.PARQUET_DIR / market.replace("/", "_") / dataset / symbol / name


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _file_month(key: str) -> str:
    """YYYY-MM of an archive file (monthly ...-YYYY-MM.zip or daily ...-YYYY-MM-DD.zip)."""
    m = re.search(r"-(\d{4}-\d{2})(?:-\d{2})?\.zip$", key)
    if not m:
        raise ValueError(f"no date in archive key {key}")
    return m.group(1)


def _bars_per_day(interval: str) -> int:
    m = re.fullmatch(r"(\d+)([mhd])", interval or "")
    step = pd.Timedelta(int(m.group(1)), unit={"m": "min", "h": "h", "d": "D"}[m.group(2)]) if m else None
    if step is None or step > pd.Timedelta(days=1) or pd.Timedelta(days=1) % step != pd.Timedelta(0):
        raise ValueError(f"filling days needs an interval that divides a day, not {interval}")
    return int(pd.Timedelta(days=1) / step)


def _incomplete_day_keys(spec: archive.DatasetSpec, symbol: str, times: pd.Series, until: str | None,
                         have: list[str]) -> list[str]:
    """Daily archive files (of `until` or earlier) of the days that the files in `have` leave without their full
    count of bars. Some monthly files lack days that the daily files hold (the COIN-M quarterlies miss
    2023-08-28..31 in their 2023-08 file)."""
    per_day = _bars_per_day(spec.interval)
    counts = pd.DatetimeIndex(pd.to_datetime(times, utc=True)).floor("D").value_counts()
    have_set = set(have)
    out = []
    for k in archive.list_files(spec, symbol, "daily"):
        m = re.search(r"-(\d{4}-\d{2}-\d{2})\.zip$", k)
        if k in have_set or not m or (until is not None and m.group(1)[:7] > until):
            continue
        if counts.get(pd.Timestamp(m.group(1), tz="UTC"), 0) < per_day:
            out.append(k)
    return out


def build(market: str, dataset: str, symbol: str, interval: str | None = None, workers: int = 16,
          until: str | None = None, fill_days: bool = False) -> Path:
    """Download (cached) every archive file for one symbol and write a single sorted Parquet file.

    `until` ("YYYY-MM"): only files of that month or earlier are downloaded, so data of later months (e.g. the
    holdout) never reaches the disk.
    `fill_days` (kline datasets): also download the daily files of the days the monthly files leave incomplete,
    and add their bars at times the other files lack (a bar already present is never replaced)."""
    spec = archive.DatasetSpec(market, dataset, interval)
    keys = archive.files_for_symbol(spec, symbol)
    if until is not None:
        keys = [k for k in keys if _file_month(k) <= until]
    if not keys:
        raise FileNotFoundError(f"no archive files for {market}/{dataset}/{symbol}/{interval}")
    paths = archive.download_many(keys, workers=workers)
    parse = _PARSERS[dataset]
    frames = [parse(p) for p in paths]
    df = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    tcol = _TIME_COL.get(dataset, "open_time")
    filled_days, filled_rows = 0, 0
    if fill_days:
        if interval is None:
            raise ValueError("fill_days needs a kline dataset with an interval")
        extra = _incomplete_day_keys(spec, symbol, df[tcol], until, keys)
        if extra:
            extra_paths = archive.download_many(extra, workers=workers)
            add = pd.concat([parse(p) for p in extra_paths], ignore_index=True)
            add = add[~add[tcol].isin(df[tcol])].drop_duplicates(tcol)
            filled_days, filled_rows = len(extra), len(add)
            df = pd.concat([df, add], ignore_index=True)
            keys, paths = keys + extra, list(paths) + list(extra_paths)
    n_before = len(df)
    df = df.sort_values(tcol).drop_duplicates(tcol, keep="last").reset_index(drop=True)
    out = parquet_path(market, dataset, symbol, interval)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    manifest = {
        "market": market,
        "dataset": dataset,
        "symbol": symbol,
        "interval": interval,
        "until": until,
        **({"fill_days": {"daily_files": filled_days, "rows_added": filled_rows}} if fill_days else {}),
        "rows": len(df),
        "duplicates_dropped": n_before - len(df),
        "first": str(df[tcol].iloc[0]),
        "last": str(df[tcol].iloc[-1]),
        "sources": {k: _sha256(p) for k, p in zip(keys, paths)},
    }
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=1))
    return out


def data_fingerprint(paths: list[Path]) -> str:
    """Hash of the source checksums behind the given Parquet files: identifies the exact data used."""
    h = hashlib.sha256()
    for p in sorted(paths):
        m = json.loads(Path(p).with_suffix(".manifest.json").read_text())
        h.update(json.dumps(m["sources"], sort_keys=True).encode())
    return h.hexdigest()[:16]


def _utc(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _load(path: Path, tcol: str, start, end) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not built yet; run `cqs download`")
    end_ts = guard.resolve_end(end)
    start_ts = _utc(start) if start is not None else None
    q = f"SELECT * FROM read_parquet('{path.as_posix()}') WHERE {tcol} <= ?"
    params: list = [end_ts.to_pydatetime()]
    if start_ts is not None:
        q += f" AND {tcol} >= ?"
        params.append(start_ts.to_pydatetime())
    q += f" ORDER BY {tcol}"
    df = duckdb.execute(q, params).df()
    if not df.empty:
        df[tcol] = pd.to_datetime(df[tcol], utc=True)
    return guard.enforce(df, tcol)


def load_klines(symbol: str, interval: str = "1h", start=None, end=None, market: str = "futures/um",
                strip_zombies: bool = True, dataset: str = KLINES) -> pd.DataFrame:
    """Bars for one symbol, holdout-guarded, with the post-delisting zombie tail removed.

    Note: the zombie tail is judged on the full stored history, so a contract that was delisted after
    `end` is never cut early.
    """
    df = _load(parquet_path(market, dataset, symbol, interval), "open_time", start, end)
    if strip_zombies and not df.empty:
        full_tail_end = _last_traded_open_time(market, dataset, symbol, interval)
        if full_tail_end is not None:
            df = df[df["open_time"] <= full_tail_end]
    return df.reset_index(drop=True)


def _last_traded_open_time(market, dataset, symbol, interval):
    path = parquet_path(market, dataset, symbol, interval)
    full = pd.read_parquet(path, columns=["open_time", "open", "high", "low", "close", "volume"])
    traded = strip_zombie_tail(full)
    return None if traded.empty else pd.Timestamp(traded["open_time"].iloc[-1])


def load_funding(symbol: str, start=None, end=None, market: str = "futures/um") -> pd.DataFrame:
    return _load(parquet_path(market, FUNDING, symbol), "funding_time", start, end).reset_index(drop=True)


def load_metrics(symbol: str, start=None, end=None, market: str = "futures/um") -> pd.DataFrame:
    """OI and positioning snapshots. Use `available_time`, not `create_time`, when joining to decisions."""
    return _load(parquet_path(market, METRICS, symbol), "create_time", start, end).reset_index(drop=True)
