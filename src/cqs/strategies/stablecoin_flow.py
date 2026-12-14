"""Round 36 (research/preregistration.md, "Runda 36"): stablecoin issuance as a capital-inflow signal for BTC and ETH.

Mechanism: new USDT and USDC are created when money enters the crypto market (and largely sits on exchanges as
buying power); redemptions shrink the supply when money leaves. Ante, Fiedler and Strehle (Finance Research Letters
2021, event study of large issuances 2019-2020) report positive abnormal BTC returns after large issuances; Wei
(Economics Letters 2018) and Kristoufek (Finance Research Letters 2022) find no effect on returns. The program has
not used stablecoin data before.

At every Sunday close t (decision; execution at Monday's open), with on-chain supply from Coin Metrics Community
(SplyCur of `usdt` (all chains) and `usdc`), a value stamped day d being usable at the close of d + 1:
- S(d) = USDT(d) + USDC(d); no value when either is missing;
- flow g(t) = S(t - 1) / S(t - 8) - 1 (net issuance over the last 7 stamps).
R36A: long BTCUSDT and ETHUSDT perpetuals, LEG each, when g(t) > 0; flat otherwise.
R36B: as R36A, but each coin only while its own daily close at t is above its 200-day simple average (both must
      hold: inflow and the coin's own trend).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cqs.strategies import supply

ASSETS = ("usdt", "usdc")
LOOKBACK = 7                # stamps between the two supplies
DELAY = 1                   # a value stamped d is usable at the close of d + 1
LEG = 0.5                   # equity in each coin when long
SMA_DAYS = 200
COINS = ("BTCUSDT", "ETHUSDT")


def aggregate(wide: pd.DataFrame, assets=ASSETS) -> pd.Series:
    """Day-indexed sum of the assets' supplies on a complete daily index; NaN when any asset is missing."""
    w = wide.reindex(columns=list(assets))
    w = w.reindex(pd.date_range(w.index.min(), w.index.max(), freq="D", tz=w.index.tz))
    return w.sum(axis=1, min_count=len(assets)).where(w.notna().all(axis=1))


def flow(total: pd.Series, lookback: int = LOOKBACK, delay: int = DELAY) -> pd.Series:
    """At the close of day t: total[t - delay] / total[t - delay - lookback] - 1 (index = days)."""
    t = total.where(total > 0)
    return t.shift(delay) / t.shift(delay + lookback) - 1.0


def sma_trend(close: pd.DataFrame, days: int = SMA_DAYS) -> pd.DataFrame:
    """True where the close is above its `days`-day simple average (needs `days` closes)."""
    return close > close.rolling(days, min_periods=days).mean()


def weights(g: pd.Series, close: pd.DataFrame, trend: pd.DataFrame | None = None, leg: float = LEG) -> pd.DataFrame:
    """Day x coin weights decided at each Sunday close and kept to the next one. A coin without a close that day,
    or with a missing flow, gets 0."""
    idx = close.index
    gg = g.reindex(idx)
    on = pd.DataFrame({c: (gg > 0) for c in close.columns}, index=idx)
    if trend is not None:
        on = on & trend.reindex(index=idx, columns=close.columns).fillna(False).astype(bool)
    on = on & close.notna()
    held = supply._weekly(on)
    return held.astype(float) * leg * close.notna().astype(float)


def entries(W: pd.DataFrame) -> int:
    """Times a coin goes from no position to a position."""
    w = W.fillna(0.0)
    return int(((w > 0) & (w.shift(1).fillna(0.0) <= 0)).sum().sum())


def conditional_returns(g: pd.Series, open_: pd.DataFrame, sundays: pd.DatetimeIndex) -> dict:
    """Diagnostic (after the trial): mean next-week open-to-open return of each coin after Sundays with g > 0 and
    with g <= 0."""
    fwd = open_.shift(-8) / open_.shift(-1) - 1.0
    out = {}
    for c in open_.columns:
        f = fwd[c].reindex(sundays)
        x = g.reindex(sundays)
        a, b = f[x > 0].dropna(), f[x <= 0].dropna()
        out[c] = {"weeks_inflow": int(len(a)), "weeks_outflow": int(len(b)),
                  "mean_after_inflow": float(a.mean()) if len(a) else None,
                  "mean_after_outflow": float(b.mean()) if len(b) else None,
                  "t_difference": float((a.mean() - b.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b)))
                  if len(a) > 2 and len(b) > 2 else None}
    return out
