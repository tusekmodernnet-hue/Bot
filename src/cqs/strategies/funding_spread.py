"""Round 15 (research/preregistration.md, "Runda 15"): the funding spread between Binance and Deribit perpetuals.

R15A  for BTC and ETH: the annualised mean over the last 3 daily bars of (Binance funding - Deribit funding), each
      rate counted from the first close at least 5 minutes after it settled. While that spread exceeds the T-bill
      yield by more than M, the Binance USDT-M perpetual is shorted and the Deribit perpetual bought for the same
      notional (0.5 of equity per leg); while the opposite spread does, the reverse. A position ends when its
      excess falls below M / 2, and a trigger on the other side switches it directly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cqs import config

PER_LEG = 0.5
WINDOW = 3
PAIRS = {"BTC": ("BTCUSDT", "BTC-PERPETUAL"), "ETH": ("ETHUSDT", "ETH-PERPETUAL")}


def usable_day(times: pd.DatetimeIndex, delay: pd.Timedelta = config.METRICS_DELAY) -> pd.DatetimeIndex:
    """Daily bar (stamped by its open) at whose close a rate settled at `times` is first known: the first close
    (open + 1 day) at or after settlement + delay. A settlement at the close itself waits for the next close."""
    return (pd.DatetimeIndex(times) + delay - pd.Timedelta(days=1)).ceil("1D")


def daily_known(rates: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Sum of the rates first known at the close of each daily bar of `index` (NaN on a bar with none)."""
    r = rates.dropna()
    return r.groupby(usable_day(r.index)).sum(min_count=1).reindex(index)


def spread(binance_rates: pd.Series, deribit_rates: pd.Series, index: pd.DatetimeIndex,
           window: int = WINDOW) -> pd.Series:
    """Annualised mean over the last `window` bars of (Binance - Deribit) funding known at each close. A bar without
    a known rate of either venue leaves the window incomplete (no signal)."""
    b = daily_known(binance_rates, index)
    d = daily_known(deribit_rates, index)
    return (b - d).rolling(window, min_periods=window).mean() * 365.0


def states(spread_: pd.Series, rf: pd.Series, margin: float) -> pd.Series:
    """+1 = short Binance / long Deribit, -1 = the reverse, 0 = flat. `rf` is the decimal T-bill yield indexed by
    the day it is usable. Entry when the spread on a side exceeds rf by more than `margin`, exit when the held
    side's excess falls below margin / 2, a trigger on the other side switches directly, no signal means flat."""
    r = rf.reindex(spread_.index, method="ffill")
    up, dn = (spread_ - r).to_numpy(), (-spread_ - r).to_numpy()
    state, out = 0, np.zeros(len(up))
    for i, (u, d) in enumerate(zip(up, dn)):
        if np.isnan(u) or np.isnan(d):
            state = 0
        elif u > margin:
            state = 1
        elif d > margin:
            state = -1
        elif (state == 1 and u < margin / 2) or (state == -1 and d < margin / 2):
            state = 0
        out[i] = state
    return pd.Series(out, index=spread_.index)


def weights(state: dict, close: pd.DataFrame, per_leg: float = PER_LEG, pairs: dict = PAIRS) -> pd.DataFrame:
    """Binance leg -per_leg x state, Deribit leg +per_leg x state; a pair is flat unless both legs have a bar."""
    W = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    for coin, (b, d) in pairs.items():
        s = state[coin].reindex(close.index).fillna(0.0)
        s = s.where(close[b].notna() & close[d].notna(), 0.0)
        W[b] = -per_leg * s
        W[d] = per_leg * s
    return W


def daily_bars(hourly: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """UTC daily OHLCV from hourly candles (open_time, open, high, low, close, volume), stamped by the day's open."""
    k = hourly.set_index("open_time").sort_index()
    d = k.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    return d.reindex(index)


def r15a(spreads: dict, rf: pd.Series, close: pd.DataFrame, margin: float, per_leg: float = PER_LEG):
    st = {coin: states(spreads[coin], rf, margin) for coin in PAIRS}
    return weights(st, close, per_leg), st
