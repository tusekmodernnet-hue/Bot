"""Coin Metrics Community API: the Binance futures symbol map and each token's estimated circulating supply.

Coin Metrics sources its estimated supply (SplyEstNtv) from CoinGecko's circulating supply. The community tier does
not serve SplyEstNtv itself, but it serves CapMrktEstUSD (estimated supply x PriceUSD) and PriceUSD, so the supply
is their ratio. A daily value stamped day d covers [d, d+1) and may be used at the close of day d+1
(config.OFF_EXCHANGE_DAILY_DELAY). Coin Metrics and CoinGecko can revise values afterwards, so the series is not
strictly point-in-time; results that depend on it deserve extra suspicion.

Round 29 adds one network metric: AdrBalCnt, the number of addresses holding a positive balance of the asset at the
end of the day (on-chain, computed by Coin Metrics; for an ERC-20 token only its Ethereum balances count). It is
stamped and delayed like the supply.

Requests never reach the holdout: the last day requested is the last research day unless a final test is declared.

    python -m cqs.data.coinmetrics            # map every stored Binance perpetual and download its supply
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.parse

import numpy as np
import pandas as pd

from cqs import config
from cqs.data import guard
from cqs.data.archive import ArchiveError, _http_get

BASE = "https://community-api.coinmetrics.io/v4"
PAUSE = 0.7                       # the community tier allows 10 requests per 6 seconds
BATCH = 40                        # assets per request
FIRST_DAY = "2019-01-01"
CAP, PRICE = "CapMrktEstUSD", "PriceUSD"
ADR_BAL = "AdrBalCnt"


def root():
    return config.DATA_DIR / "external" / "coinmetrics"


def markets_path():
    return root() / "binance_futures_markets.json"


def supply_path():
    return root() / "supply.parquet"


def addresses_path():
    return root() / "adr_bal.parquet"


def _get(url: str, sources: dict | None) -> dict:
    raw = _http_get(url, timeout=120.0)
    if sources is not None:
        sources[url] = hashlib.sha256(raw).hexdigest()
    time.sleep(PAUSE)
    page = json.loads(raw)
    if "error" in page:
        raise ArchiveError(f"Coin Metrics error for {url}: {page['error']}")
    return page


def _pages(url: str, sources: dict | None):
    while url:
        page = _get(url, sources)
        yield from page.get("data", [])
        url = page.get("next_page_url")


def last_day(end=None) -> pd.Timestamp:
    """Last daily stamp that may be requested: the day that ends at the allowed end (2025-05-31 while the holdout
    is closed)."""
    return guard.resolve_end(end).normalize()


# ------------------------------------------------------------------ symbol map
def fetch_markets(sources: dict | None = None) -> list[dict]:
    """Every Binance futures market Coin Metrics tracks, delisted ones included: symbol, base asset, contract size."""
    url = f"{BASE}/reference-data/markets?" + urllib.parse.urlencode(
        {"exchange": "binance", "type": "future", "page_size": 10000})
    return [{"symbol": r["symbol"], "base": r["base"], "contract_size": r.get("contract_size")}
            for r in _pages(url, sources)]


def futures_map(markets: list[dict]) -> dict[str, str]:
    """Binance symbol -> Coin Metrics asset id. A symbol listed twice with different bases is dropped."""
    out: dict[str, str] = {}
    bad: set[str] = set()
    for m in markets:
        s, b = m["symbol"], m["base"]
        if s in out and out[s] != b:
            bad.add(s)
        out[s] = b
    return {s: b for s, b in out.items() if s not in bad}


def load_map() -> dict[str, str]:
    return futures_map(json.loads(markets_path().read_text())["markets"])


# ------------------------------------------------------------------ supply
def supply_rows(rows) -> pd.DataFrame:
    """Rows of the timeseries endpoint -> asset, day, cap_est_usd, price_usd (floats, NaN when absent)."""
    recs = [{"asset": r["asset"], "day": pd.Timestamp(r["time"]).tz_convert("UTC").normalize(),
             "cap_est_usd": float(r[CAP]) if r.get(CAP) not in (None, "") else np.nan,
             "price_usd": float(r[PRICE]) if r.get(PRICE) not in (None, "") else np.nan} for r in rows]
    df = pd.DataFrame(recs, columns=["asset", "day", "cap_est_usd", "price_usd"])
    if len(df):
        df = df[df["day"] < config.HOLDOUT_START] if not guard.holdout_open() else df
    return df.reset_index(drop=True)


def fetch_supply(assets: list[str], sources: dict | None = None, start: str = FIRST_DAY, end=None) -> pd.DataFrame:
    stop = last_day(end)
    parts = []
    for i in range(0, len(assets), BATCH):
        q = {"assets": ",".join(assets[i:i + BATCH]), "metrics": f"{CAP},{PRICE}", "frequency": "1d",
             "start_time": start, "end_time": stop.strftime("%Y-%m-%d"), "end_inclusive": "true",
             "page_size": 10000, "ignore_unsupported_errors": "true"}
        parts.append(supply_rows(_pages(f"{BASE}/timeseries/asset-metrics?" + urllib.parse.urlencode(q), sources)))
    df = pd.concat(parts, ignore_index=True) if parts else supply_rows([])
    return df.sort_values(["asset", "day"]).reset_index(drop=True)


def estimated_supply(df: pd.DataFrame) -> pd.DataFrame:
    """Wide day x asset frame of the estimated circulating supply in native units, stamped by Coin Metrics day.
    NaN where the market cap or the price is missing or not positive."""
    ok = (df["cap_est_usd"] > 0) & (df["price_usd"] > 0)
    s = (df["cap_est_usd"] / df["price_usd"]).where(ok)
    wide = pd.DataFrame({"asset": df["asset"], "day": df["day"], "s": s}).pivot(index="day", columns="asset",
                                                                                   values="s")
    return wide.sort_index()


def usable(frame: pd.DataFrame) -> pd.DataFrame:
    """Re-stamp a daily frame by the close at which each value may first be used (the day after its stamp)."""
    out = frame.copy()
    out.index = out.index + config.OFF_EXCHANGE_DAILY_DELAY
    return out


def load_supply() -> pd.DataFrame:
    """Stored rows (asset, day, cap_est_usd, price_usd), never past the allowed end."""
    df = pd.read_parquet(supply_path())
    return df[df["day"] <= last_day()].reset_index(drop=True)


def manifest() -> dict:
    return json.loads(supply_path().with_suffix(".manifest.json").read_text())


# ------------------------------------------------------------------ one network metric (round 29)
def metric_rows(rows, metric: str) -> pd.DataFrame:
    """Rows of the timeseries endpoint -> asset, day, value (float, NaN when absent), never in the holdout unless
    a final test is declared."""
    recs = [{"asset": r["asset"], "day": pd.Timestamp(r["time"]).tz_convert("UTC").normalize(),
             "value": float(r[metric]) if r.get(metric) not in (None, "") else np.nan} for r in rows]
    df = pd.DataFrame(recs, columns=["asset", "day", "value"])
    if len(df) and not guard.holdout_open():
        df = df[df["day"] < config.HOLDOUT_START]
    return df.reset_index(drop=True)


def fetch_metric(assets: list[str], metric: str, sources: dict | None = None, start: str = FIRST_DAY,
                 end=None) -> pd.DataFrame:
    """Daily values of one metric for `assets` (unsupported assets are skipped by the API), up to the allowed end."""
    stop = last_day(end)
    parts = []
    for i in range(0, len(assets), BATCH):
        q = {"assets": ",".join(assets[i:i + BATCH]), "metrics": metric, "frequency": "1d",
             "start_time": start, "end_time": stop.strftime("%Y-%m-%d"), "end_inclusive": "true",
             "page_size": 10000, "ignore_unsupported_errors": "true"}
        parts.append(metric_rows(_pages(f"{BASE}/timeseries/asset-metrics?" + urllib.parse.urlencode(q), sources),
                                 metric))
    df = pd.concat(parts, ignore_index=True) if parts else metric_rows([], metric)
    return df.sort_values(["asset", "day"]).reset_index(drop=True)


def catalog_assets(metric: str, sources: dict | None = None) -> list[str]:
    """Assets for which the community tier serves `metric` at daily frequency (the API refuses a request that
    names an asset outside the community tier, even with ignore_unsupported_errors)."""
    url = f"{BASE}/catalog-v2/asset-metrics?" + urllib.parse.urlencode({"metrics": metric, "page_size": 10000})
    return sorted({r["asset"] for r in _pages(url, sources) for m in r.get("metrics", [])
                   if m.get("metric") == metric and any(f.get("frequency") == "1d" for f in m.get("frequencies", []))})


def download_addresses(assets: list[str], log=print) -> dict:
    """Store AdrBalCnt of those of `assets` that the community catalog serves, with a manifest of response
    hashes."""
    root().mkdir(parents=True, exist_ok=True)
    sources: dict = {}
    served = set(catalog_assets(ADR_BAL, sources))
    asked = sorted(set(assets))
    assets = [a for a in asked if a in served]
    log(f"{len(assets)} of {len(asked)} assets have a daily {ADR_BAL} in the community catalog")
    df = fetch_metric(assets, ADR_BAL, sources)
    if len(df) and df["day"].max() > last_day():
        raise guard.HoldoutAccessError("Coin Metrics returned a day after the allowed end")
    df.to_parquet(addresses_path(), index=False)
    with_data = sorted(df.loc[df["value"].notna(), "asset"].unique())
    man = {"metric": ADR_BAL, "rows": int(len(df)), "assets_asked": len(asked), "assets_in_catalog": len(assets),
           "assets_requested": assets, "assets_with_data": len(with_data), "first_day": FIRST_DAY,
           "last_day": str(last_day().date()), "sources": sources}
    addresses_path().with_suffix(".manifest.json").write_text(json.dumps(man, indent=0))
    log(f"{ADR_BAL}: {len(df)} rows, {len(with_data)} of {len(assets)} assets with data")
    return man


def load_addresses() -> pd.DataFrame:
    """Stored AdrBalCnt rows (asset, day, value), never past the allowed end."""
    df = pd.read_parquet(addresses_path())
    return df[df["day"] <= last_day()].reset_index(drop=True)


def addresses_manifest() -> dict:
    return json.loads(addresses_path().with_suffix(".manifest.json").read_text())


# ------------------------------------------------------------------ download
def download(symbols: list[str], log=print) -> dict:
    """Map `symbols` to Coin Metrics assets and store their supply rows with a manifest of response hashes."""
    root().mkdir(parents=True, exist_ok=True)
    msrc: dict = {}
    markets = fetch_markets(msrc)
    markets_path().write_text(json.dumps({"sources": msrc, "markets": markets}, indent=0))
    cmap = futures_map(markets)
    mapped = {s: cmap[s] for s in symbols if s in cmap}
    assets = sorted(set(mapped.values()))
    log(f"{len(mapped)} of {len(symbols)} symbols mapped to {len(assets)} Coin Metrics assets")
    sources: dict = {}
    df = fetch_supply(assets, sources)
    df.to_parquet(supply_path(), index=False)
    with_data = sorted(df.loc[df["cap_est_usd"].notna(), "asset"].unique())
    # the symbol map decides which supply belongs to which contract, so its responses are part of the fingerprint
    man = {"rows": int(len(df)), "assets_requested": len(assets), "assets_with_supply": len(with_data),
           "last_day": str(last_day().date()), "unmapped_symbols": sorted(set(symbols) - set(mapped)),
           "sources": msrc | sources}
    supply_path().with_suffix(".manifest.json").write_text(json.dumps(man, indent=0))
    log(f"{len(df)} rows, {len(with_data)} of {len(assets)} assets with an estimated supply")
    return man


def main(argv=None) -> int:
    from cqs.research.run_round10 import liquid_contracts
    args = argv if argv is not None else sys.argv[1:]
    symbols = args or liquid_contracts()
    download(symbols)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
