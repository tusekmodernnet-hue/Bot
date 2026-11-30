"""Binance quarterly delivery contracts: USDⓈ-M (BTCUSDT_210326, ...) and COIN-M (ADAUSD_210326, ...): delivery
time, listing and 1h bars.

COIN-M contracts are inverse: a contract is worth CM_CONTRACT_USD of the coin (100 USD for BTC, 10 USD for the
others); in their bars `volume` counts contracts and `quote_volume` holds the base-asset (coin) volume. Their hourly
bars are downloaded only up to CM_LAST_MONTH (`build_cm`), so no archive file of the holdout reaches the disk.

Delivery is at 08:00 UTC on the date in the symbol. The archive keeps printing records for some contracts after
delivery (e.g. BTCUSDT_230929 until 2023-11-14); those are not trades, so bars are kept only while the contract
was alive (open time before delivery). Until 2023-08 Binance listed the next quarterly only 3-9 days before the
current one delivered; from then on two quarterlies trade at once.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

from cqs import config
from cqs.data import archive, store

DELIVERY_HOUR = 8
_SYMBOL = re.compile(r"^([A-Z0-9]+USDT?)_(\d{6})$")
CM = "futures/cm"
CM_LAST_MONTH = "2025-05"          # the last month before the holdout (2025-06-01)
CM_ALT_BASES = ("BNBUSD", "XRPUSD", "ADAUSD", "LINKUSD", "BCHUSD", "DOTUSD", "LTCUSD", "SOLUSD", "EOSUSD",
                "ETCUSD", "FILUSD", "TRXUSD")    # every COIN-M base with quarterlies in the archive except BTC, ETH


def cm_contract_usd(symbol: str) -> float:
    """USD value of one COIN-M contract."""
    return 100.0 if symbol.startswith("BTCUSD_") else 10.0


@dataclass(frozen=True)
class Contract:
    symbol: str
    listed: pd.Timestamp  # open time of the first bar
    delivery: pd.Timestamp


def delivery(symbol: str) -> pd.Timestamp:
    m = _SYMBOL.match(symbol)
    if not m:
        raise ValueError(f"not a quarterly contract symbol: {symbol}")
    return pd.Timestamp(f"20{m.group(2)}", tz="UTC") + pd.Timedelta(hours=DELIVERY_HOUR)


def stored_symbols(base: str, interval: str = "1h", market: str = "futures/um") -> list[str]:
    """Quarterly contracts of `base` (e.g. "BTCUSDT") present in the local store, by delivery date."""
    root = config.PARQUET_DIR / market.replace("/", "_") / store.KLINES
    syms = [p.name for p in root.glob(f"{base}_*") if _SYMBOL.match(p.name) and (p / f"{interval}.parquet").exists()]
    return sorted(syms, key=delivery)


def cut_at_delivery(bars: pd.DataFrame, symbol: str) -> pd.DataFrame:
    return bars[bars["open_time"] < delivery(symbol)].reset_index(drop=True)


def load_bars(symbol: str, interval: str = "1h", end=None, market: str = "futures/um") -> pd.DataFrame:
    """Holdout-guarded bars of one quarterly contract, ending at delivery."""
    k = store.load_klines(symbol, interval, end=end, market=market, strip_zombies=False)
    return cut_at_delivery(k, symbol)


def archive_symbols(base: str, market: str = CM) -> list[str]:
    """Quarterly contracts of `base` (e.g. "ADAUSD") with monthly klines in the Binance archive, by delivery date."""
    syms = [x for x in archive.list_symbols(market, "klines", "monthly") if x.startswith(base + "_") and _SYMBOL.match(x)]
    return sorted(syms, key=delivery)


def build_cm(bases=CM_ALT_BASES, interval: str = "1h", until: str = CM_LAST_MONTH, workers: int = 8) -> dict:
    """Downloads the hourly bars of every COIN-M quarterly of `bases`, from archive files up to `until` only, with
    the daily files of the days their monthly files leave incomplete (`store.build(fill_days=True)`).
    Returns {symbol: parquet path, or None when the contract has no file up to `until`}."""
    listed = archive.list_symbols(CM, "klines", "monthly")
    out = {}
    for base in bases:
        for sym in sorted((x for x in listed if x.startswith(base + "_") and _SYMBOL.match(x)), key=delivery):
            try:
                out[sym] = store.build(CM, store.KLINES, sym, interval, workers=workers, until=until,
                                       fill_days=True)
            except FileNotFoundError:
                out[sym] = None
    return out
