"""Deribit BTC and ETH daily options for round 25: the next-day at-the-money call and put around 08:00 UTC.

- Daily options expire at 08:00 UTC every day, weekends included, and settle on the Deribit delivery price of the
  index (`public/get_delivery_prices`, the 30-minute average of the index before 08:00). Names: BTC-5MAR22-42000-C.
- Prices are in the coin (inverse options). The tick is 0.0001 below a price of 0.005 and 0.0005 from 0.005.
- history.deribit.com (old trades) is blocked from the cloud container. www.deribit.com serves 1-minute candles of
  expired options through `get_tradingview_chart_data` (tick = minute open time). A minute without trades has
  volume 0 and repeats the last price. A name that was never listed returns HTTP 400 "instrument not found".
- For each entry day the strike is the listed strike nearest to the perpetual's price at 08:00 (the close of the
  07:00 hourly bar), searched on a 500 (BTC) or 25 (ETH) grid up to 4 steps away. The row keeps the first minute
  with trades from 08:00 to 08:59 for the call and for the put, and the perpetual's open in those minutes.
- `get_delivery_prices` returns the newest records first, so pagination starts just below the holdout and every
  record dated from the holdout start is dropped before anything is saved or printed (registry note 2026-11-30).
- Every request ends before the holdout start. Raw responses are cached on disk; the manifest keeps the SHA-256 of
  each one, so `store.data_fingerprint` and the holdout guard apply unchanged.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from cqs import config
from cqs.data import guard, store
from cqs.data.archive import USER_AGENT, ArchiveError
from cqs.data.deribit import MONTHS

BASE = "https://www.deribit.com/api/v2/public/"
MARKET = "deribit"
DATASET_ATM = "options_atm_daily"
DATASET_DELIVERY = "delivery_prices"
COINS = ("BTC", "ETH")
INDEX = {"BTC": "btc_usd", "ETH": "eth_usd"}
GRID = {"BTC": 500, "ETH": 25}
SEARCH_STEPS = 4
EXPIRY_HOUR = 8
WINDOW_MINUTES = 60
TICK_SMALL, TICK_LARGE, TICK_BREAK = 0.0001, 0.0005, 0.005
DATASET_MONTHLY = "options_atm_monthly"         # round 27
DATASET_HOURS = "options_monthly_hours"         # round 27: hourly candles of the chosen monthly options
GRID_MONTHLY = {"BTC": 500, "ETH": 10}
STEPS_MONTHLY = 20
MIN_TENOR_DAYS = 21
DELIVERY_PAGE = 100
DAY = pd.Timedelta(days=1)
MINUTE = pd.Timedelta(minutes=1)


def tick(price: float) -> float:
    return TICK_SMALL if price < TICK_BREAK else TICK_LARGE


def option_name(coin: str, expiry: pd.Timestamp, strike: int, cp: str) -> str:
    """('BTC', 2022-03-05 08:00, 42000, 'C') -> BTC-5MAR22-42000-C."""
    return f"{coin}-{expiry.day}{MONTHS[expiry.month - 1]}{expiry.year % 100:02d}-{int(strike)}-{cp}"


def strike_candidates(s: float, grid: int, steps: int = SEARCH_STEPS) -> list[int]:
    """Grid strikes within `steps` grid steps of the nearest one, nearest to `s` first (ties: the lower strike)."""
    k0 = int(round(s / grid)) * grid
    ks = [k0 + i * grid for i in range(-steps, steps + 1) if k0 + i * grid > 0]
    return sorted(ks, key=lambda k: (abs(k - s), k))


def _ms(t: pd.Timestamp) -> int:
    return int(pd.Timestamp(t).timestamp() * 1000)


class _Cache:
    """Raw responses by URL (JSON lines), so an interrupted download resumes without asking again."""

    def __init__(self, path: Path):
        self.path = path
        self.data: dict[str, dict] = {}
        if path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    x = json.loads(line)
                    self.data[x["url"]] = x
        path.parent.mkdir(parents=True, exist_ok=True)

    def get(self, url: str) -> dict | None:
        return self.data.get(url)

    def put(self, url: str, status: str, body: str) -> dict:
        x = {"url": url, "status": status, "body": body}
        with self.path.open("a") as f:
            f.write(json.dumps(x) + "\n")
        self.data[url] = x
        return x


def _request(url: str, retries: int = 6, pause: float = 0.05) -> tuple[str, str]:
    """('ok', body) or ('not_listed', body). Other HTTP errors are retried, then raised."""
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as r:
                body = r.read().decode("utf-8")
            time.sleep(pause)
            return "ok", body
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")
            if e.code == 400 and "instrument not found" in body:
                time.sleep(pause)
                return "not_listed", body
            last = e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = e
        time.sleep(min(30.0, 2.0 ** attempt))
    raise ArchiveError(f"GET failed after {retries} attempts: {url}: {last}")


def _fetch(url: str, cache: _Cache, sources: dict) -> dict | None:
    x = cache.get(url) or cache.put(url, *_request(url))
    sources[url] = hashlib.sha256(x["body"].encode("utf-8")).hexdigest()
    if x["status"] == "not_listed":
        return None
    return json.loads(x["body"])["result"]


def minutes(instrument: str, start: pd.Timestamp, cache: _Cache, sources: dict,
            n: int = WINDOW_MINUTES) -> pd.DataFrame | None:
    """1-minute candles from `start` for `n` minutes; None when the instrument was never listed."""
    end = start + (n - 1) * MINUTE
    if end >= config.HOLDOUT_START and not guard.holdout_open():
        raise PermissionError(f"{instrument}: request up to {end} reaches the holdout")
    url = (f"{BASE}get_tradingview_chart_data?instrument_name={instrument}&start_timestamp={_ms(start)}"
           f"&end_timestamp={_ms(end)}&resolution=1")
    res = _fetch(url, cache, sources)
    if res is None:
        return None
    if res.get("status") != "ok":
        return pd.DataFrame(columns=["open_time", "open", "close", "volume"])
    df = pd.DataFrame({"open_time": pd.to_datetime(res["ticks"], unit="ms", utc=True), "open": res["open"],
                       "close": res["close"], "volume": res["volume"]})
    return df[(df["open_time"] >= start) & (df["open_time"] <= end)].reset_index(drop=True)


def first_trade(df: pd.DataFrame | None) -> tuple:
    """(minute, open price, volume of the window) of the first minute with trades, or (NaT, nan, volume)."""
    if df is None or df.empty:
        return pd.NaT, np.nan, 0.0
    vol = float(df["volume"].sum())
    traded = df[df["volume"] > 0]
    if traded.empty:
        return pd.NaT, np.nan, vol
    first = traded.iloc[0]
    return pd.Timestamp(first["open_time"]), float(first["open"]), vol


def atm_row(coin: str, day: pd.Timestamp, s_dec: float, cache: _Cache, sources: dict, grid: int | None = None,
            steps: int = SEARCH_STEPS) -> dict:
    """The option pair chosen at 08:00 of `day` (expiring `day` + 1 at 08:00) and its first trades. The strike
    search runs on `grid` (default GRID[coin]) up to `steps` steps from the nearest grid point."""
    t0 = day + pd.Timedelta(hours=EXPIRY_HOUR)
    return option_row(coin, day, t0 + DAY, s_dec, cache, sources, grid, steps)


def option_row(coin: str, day: pd.Timestamp, expiry: pd.Timestamp, s_dec: float, cache: _Cache, sources: dict,
               grid: int | None = None, steps: int = SEARCH_STEPS) -> dict:
    """The call and put expiring at `expiry`, chosen at 08:00 of `day` at the listed strike nearest to `s_dec`, and
    their first trades from 08:00 to 08:59 with the perpetual's open in those minutes."""
    t0 = day + pd.Timedelta(hours=EXPIRY_HOUR)
    row = {"day": day, "expiry": expiry, "s_dec": s_dec, "listed": False, "strike": np.nan, "probes": 0,
           "call_minute": pd.NaT, "call_price": np.nan, "call_window_volume": 0.0,
           "put_minute": pd.NaT, "put_price": np.nan, "put_window_volume": 0.0,
           "s_call": np.nan, "s_put": np.nan}
    if not np.isfinite(s_dec) or s_dec <= 0:
        return row
    for k in strike_candidates(s_dec, grid or GRID[coin], steps):
        row["probes"] += 1
        c = minutes(option_name(coin, expiry, k, "C"), t0, cache, sources)
        if c is None:
            continue
        p = minutes(option_name(coin, expiry, k, "P"), t0, cache, sources)
        if p is None:
            continue
        row["listed"], row["strike"] = True, float(k)
        row["call_minute"], row["call_price"], row["call_window_volume"] = first_trade(c)
        row["put_minute"], row["put_price"], row["put_window_volume"] = first_trade(p)
        break
    if pd.notna(row["call_minute"]) or pd.notna(row["put_minute"]):
        perp = minutes(f"{coin}-PERPETUAL", t0, cache, sources)
        if perp is not None and not perp.empty:
            px = perp.set_index("open_time")["open"]
            for leg in ("call", "put"):
                m = row[f"{leg}_minute"]
                if pd.notna(m) and m in px.index:
                    row[f"s_{leg}"] = float(px.loc[m])
    return row


def monthly_expiry(year: int, month: int) -> pd.Timestamp:
    """Deribit monthly expiry: the last Friday of the month at 08:00 UTC."""
    from cqs.data.deribit import last_friday
    return pd.Timestamp(last_friday(year, month), tz="UTC") + pd.Timedelta(hours=EXPIRY_HOUR)


def target_monthly(day: pd.Timestamp, min_days: int = MIN_TENOR_DAYS) -> pd.Timestamp:
    """Round 27: the first monthly expiry at least `min_days` days after 08:00 of `day`."""
    t0 = day + pd.Timedelta(hours=EXPIRY_HOUR)
    for i in range(4):
        e = monthly_expiry(day.year + (day.month - 1 + i) // 12, (day.month - 1 + i) % 12 + 1)
        if e >= t0 + pd.Timedelta(days=min_days):
            return e
    raise ValueError(f"no monthly expiry found after {day}")


def hours(instrument: str, start: pd.Timestamp, end: pd.Timestamp, cache: _Cache, sources: dict) -> pd.DataFrame | None:
    """Hourly candles with open times from `start` to `end` (inclusive); None when the instrument was never listed.
    An hour without trades has volume 0 and repeats the last price."""
    if end >= config.HOLDOUT_START:
        raise PermissionError(f"{instrument}: request up to {end} reaches the holdout")
    url = (f"{BASE}get_tradingview_chart_data?instrument_name={instrument}&start_timestamp={_ms(start)}"
           f"&end_timestamp={_ms(end)}&resolution=60")
    res = _fetch(url, cache, sources)
    if res is None:
        return None
    if res.get("status") != "ok":
        return pd.DataFrame(columns=["open_time", "open", "close", "volume"])
    df = pd.DataFrame({"open_time": pd.to_datetime(res["ticks"], unit="ms", utc=True), "open": res["open"],
                       "close": res["close"], "volume": res["volume"]})
    return df[(df["open_time"] >= start) & (df["open_time"] <= end)].reset_index(drop=True)


def build_monthly(coin: str, first_entry: str, last_entry: str, log_every: int = 50, s_dec: pd.Series | None = None,
                  grid: int | None = None, steps: int = STEPS_MONTHLY, min_days: int = MIN_TENOR_DAYS,
                  dataset: str = DATASET_MONTHLY, hours_dataset: str = DATASET_HOURS) -> tuple[Path, Path]:
    """Round 27: for every Friday in [first_entry, last_entry], the call and put of the monthly expiry at least
    `min_days` days ahead at the listed strike nearest to the perpetual at 08:00 (`option_row`), then the hourly
    candles of every listed pair from its first entry to the last hour before its expiry. Every expiry must fall
    before the holdout."""
    days = pd.date_range(first_entry, last_entry, freq="W-FRI", tz="UTC")
    expiries = [target_monthly(d, min_days) for d in days]
    if max(expiries) >= config.HOLDOUT_START:
        raise PermissionError("the last expiry would fall inside the holdout")
    s = (decision_prices(coin) if s_dec is None else s_dec).reindex(days)
    cache = _Cache(config.RAW_DIR / "deribit_options" / f"{coin}_monthly.jsonl")
    sources: dict = {}
    rows = []
    for i, (d, e) in enumerate(zip(days, expiries)):
        r = option_row(coin, d, e, float(s.loc[d]) if pd.notna(s.loc[d]) else np.nan, cache, sources,
                       grid or GRID_MONTHLY[coin], steps)
        r["tenor_days"] = (e - (d + pd.Timedelta(hours=EXPIRY_HOUR))) / DAY
        rows.append(r)
        if log_every and (i + 1) % log_every == 0:
            print(coin, d.date(), f"{i + 1}/{len(days)}", flush=True)
    need: dict[str, tuple] = {}
    for r in rows:
        if r["listed"]:
            start = r["day"] + pd.Timedelta(hours=EXPIRY_HOUR)
            for cp in ("C", "P"):
                name = option_name(coin, r["expiry"], int(r["strike"]), cp)
                if name not in need or start < need[name][0]:
                    need[name] = (start, r["expiry"])
    frames = []
    for name, (start, expiry) in sorted(need.items()):
        h = hours(name, start, expiry - pd.Timedelta(hours=1), cache, sources)
        if h is not None and len(h):
            h.insert(0, "instrument", name)
            frames.append(h)
    cols = ["instrument", "open_time", "open", "close", "volume"]
    hdf = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)
    hdf = hdf.sort_values(["open_time", "instrument"]).reset_index(drop=True)
    return (_write(pd.DataFrame(rows), dataset, coin, sources, "expiry"),
            _write(hdf, hours_dataset, coin, sources, "open_time"))


def _write(df: pd.DataFrame, dataset: str, symbol: str, sources: dict, tcol: str) -> Path:
    out = store.parquet_path(MARKET, dataset, symbol)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    manifest = {"market": MARKET, "dataset": dataset, "symbol": symbol, "interval": None, "rows": len(df),
                "first": str(df[tcol].iloc[0]) if len(df) else None, "last": str(df[tcol].iloc[-1]) if len(df) else None,
                "sources": sources}
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=1))
    return out


def decision_prices(coin: str) -> pd.Series:
    """Perpetual price at 08:00 of each day: the close of the 07:00 hourly bar, indexed by the day."""
    from cqs.data import deribit
    k = deribit.load_candles(f"{coin}-PERPETUAL").set_index("open_time")["close"]
    k = k[k.index.hour == EXPIRY_HOUR - 1]
    return pd.Series(k.to_numpy(), index=k.index.floor("D"))


def build_atm(coin: str, first_day: str, last_day: str, log_every: int = 100, s_dec: pd.Series | None = None,
              weekdays: tuple[int, ...] | None = None, grid: int | None = None, steps: int = SEARCH_STEPS,
              dataset: str = DATASET_ATM) -> Path:
    """Rows for every entry day in [first_day, last_day] (only `weekdays`, Monday = 0, when given); the last expiry
    must end before the holdout, unless a declared final test has opened it (`guard.holdout_open`). `s_dec` (from `decision_prices`) can be passed in, so that threads do not share the
    store's DuckDB connection. `grid` and `steps` set the strike search, `dataset` where the rows are stored."""
    days = pd.date_range(first_day, last_day, freq="D", tz="UTC")
    if days[-1] + DAY + pd.Timedelta(hours=EXPIRY_HOUR) >= config.HOLDOUT_START and not guard.holdout_open():
        raise PermissionError("the last expiry would fall inside the holdout")
    if weekdays is not None:
        days = days[days.dayofweek.isin(list(weekdays))]
    s = (decision_prices(coin) if s_dec is None else s_dec).reindex(days)
    cache = _Cache(config.RAW_DIR / "deribit_options" / f"{coin}.jsonl")
    sources: dict = {}
    rows = []
    for i, d in enumerate(days):
        rows.append(atm_row(coin, d, float(s.loc[d]) if pd.notna(s.loc[d]) else np.nan, cache, sources, grid, steps))
        if log_every and (i + 1) % log_every == 0:
            print(coin, d.date(), f"{i + 1}/{len(days)}", flush=True)
    return _write(pd.DataFrame(rows), dataset, coin, sources, "expiry")


def _keep_before() -> dt.date:
    """Delivery records dated on or after this day are dropped: the holdout start, or, inside a declared final test,
    the day after the holdout ends."""
    if guard.holdout_open():
        return (guard.resolve_end(None).floor("D") + pd.Timedelta(days=1)).date()
    return config.HOLDOUT_START.date()


def _delivery_start_offset(today: dt.date | None = None, margin: int = 10) -> int:
    today = today or dt.datetime.now(dt.timezone.utc).date()
    return max(0, (today - _keep_before()).days - margin)


def build_delivery(coin: str, first_date: str, dataset: str = DATASET_DELIVERY) -> Path:
    """Daily delivery prices from `first_date` to the day before the holdout (to the holdout's last day inside a
    declared final test). Later records are dropped as they arrive; the first page must reach below that day, or
    nothing is kept."""
    lo = pd.Timestamp(first_date).date()
    hold = _keep_before()
    sources: dict = {}
    kept: dict = {}
    offset, first_page = _delivery_start_offset(), True
    while True:
        # Not cached: a raw page may hold holdout records, so only its hash and the earlier records are kept.
        url = f"{BASE}get_delivery_prices?index_name={INDEX[coin]}&offset={offset}&count={DELIVERY_PAGE}"
        status, body = _request(url)
        if status != "ok":
            raise ArchiveError(f"{url}: {status}")
        sources[url] = hashlib.sha256(body.encode("utf-8")).hexdigest()
        data = json.loads(body)["result"]["data"]
        del body
        if not data:
            break
        dates = [dt.date.fromisoformat(r["date"]) for r in data]
        if first_page and min(dates) >= hold:
            raise RuntimeError("first page did not reach below the holdout; lower the start offset")
        if first_page and max(dates) < hold:
            raise RuntimeError("first page starts below the holdout: records before it may be missing")
        first_page = False
        for d_, r in zip(dates, data):
            if lo <= d_ < hold:
                kept[d_] = float(r["delivery_price"])
        if min(dates) < lo:
            break
        offset += DELIVERY_PAGE
    ser = pd.Series(kept).sort_index()
    df = pd.DataFrame({"delivery_time": pd.to_datetime(ser.index).tz_localize("UTC") + pd.Timedelta(hours=EXPIRY_HOUR),
                       "delivery_price": ser.to_numpy()})
    return _write(df, dataset, INDEX[coin], sources, "delivery_time")


def load_atm(coin: str, end=None, dataset: str = DATASET_ATM) -> pd.DataFrame:
    df = store._load(store.parquet_path(MARKET, dataset, coin), "expiry", None, end).reset_index(drop=True)
    for c in ("day", "call_minute", "put_minute"):
        df[c] = pd.to_datetime(df[c], utc=True)
    return df


def load_monthly(coin: str, end=None, dataset: str = DATASET_MONTHLY) -> pd.DataFrame:
    return load_atm(coin, end, dataset)


def load_hours(coin: str, end=None, dataset: str = DATASET_HOURS) -> pd.DataFrame:
    df = store._load(store.parquet_path(MARKET, dataset, coin), "open_time", None, end).reset_index(drop=True)
    df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
    return df


def load_delivery(coin: str, end=None, dataset: str = DATASET_DELIVERY) -> pd.Series:
    df = store._load(store.parquet_path(MARKET, dataset, INDEX[coin]), "delivery_time", None, end)
    return pd.Series(df["delivery_price"].to_numpy(dtype=float), index=pd.DatetimeIndex(df["delivery_time"]))


def paths(atm: str = DATASET_ATM, delivery: str = DATASET_DELIVERY) -> list[Path]:
    out = [store.parquet_path(MARKET, atm, c) for c in COINS]
    return out + [store.parquet_path(MARKET, delivery, INDEX[c]) for c in COINS]


if __name__ == "__main__":
    import sys
    import threading

    first, last = (sys.argv[1:3] if len(sys.argv) >= 3 else ("2021-12-31", "2025-05-30"))
    coins = sys.argv[3].split(",") if len(sys.argv) >= 4 else list(COINS)
    for c in coins:
        print(build_delivery(c, first), flush=True)
    s_dec = {c: decision_prices(c) for c in coins}          # loaded before the threads start
    threads = [threading.Thread(target=lambda c=c: print(build_atm(c, first, last, s_dec=s_dec[c]), flush=True))
               for c in coins]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
