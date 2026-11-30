"""Round 22 (research/preregistration.md, "Runda 22"): following the positions of Binance's top traders.

R22A  For each contract and UTC day, x = ln of the top-trader long/short position ratio, the mean over that day's
      5-minute snapshots (archive dataset "metrics", column sum_toptrader_long_short_ratio; Binance's top traders
      are the 20% of accounts with the largest margin balance). A day counts when at least 144 of its 288
      snapshots have a value of the ratio. The weekly position w is the mean of x over the last 7 days (at least 5
      with data). The sentiment index SI = (w - mean) / standard deviation of w over the last 90 days (at least 80
      values): positioning relative to the contract's own recent history, the idea of the trader-position
      sentiment index of Wang (2001), here as a z-score, because a min-max scaling over the window sits at exactly 0
      or 1 for many contracts at once, which leaves quintiles undefined. The window is short because the archive has
      the ratio for alts only from 12.2021, and leaves it empty from 2021-12-31 to 2022-12-13, so the first SI comes
      in March 2023.
      At each Sunday close the members of R14A's liquid universe that have an SI are ranked: the top quintile is
      bought and the bottom quintile shorted, in equal weights, +0.5 and -0.5 of equity, held until the next Sunday
      close. No position unless both legs have at least 5 names with a bar.

Everything is known at the close of the decision day: the day's last snapshot (23:55) is usable at 00:00.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cqs.data import positioning
from cqs.strategies import dilution, supply

COLUMN = "sum_toptrader_long_short_ratio"
MIN_SNAPSHOTS = 144
WEEK = 7
MIN_WEEK = 5
LOOKBACK = 90
MIN_LOOKBACK = 80
Q = 0.2
LEG = 0.5
MIN_NAMES = 5


def log_ratio(daily: pd.DataFrame, column: str = COLUMN, min_snapshots: int = MIN_SNAPSHOTS) -> pd.Series:
    """Daily ln(ratio) from `cqs.data.positioning.daily` output. A day is NaN when fewer than `min_snapshots` of its
    snapshots have a value of `column` (the `n_<column>` count, not the row count) or when the mean is <= 0."""
    if daily is None or daily.empty or column not in daily.columns:
        return pd.Series(dtype=float)
    n = daily[positioning.count_column(column)]
    v = daily[column].astype(float)
    ok = (n >= min_snapshots) & (v > 0)
    return np.log(v.where(ok))


def sentiment_index(x: pd.DataFrame, week: int = WEEK, min_week: int = MIN_WEEK, lookback: int = LOOKBACK,
                    min_lookback: int = MIN_LOOKBACK) -> pd.DataFrame:
    """Day x contract z-score of the weekly mean position against its last `lookback` daily values (the current
    one included); NaN when the deviation is zero or the data are too thin. The frame must have one row per
    calendar day (missing days as NaN rows)."""
    w = x.rolling(week, min_periods=min_week).mean()
    mu = w.rolling(lookback, min_periods=min_lookback).mean()
    sd = w.rolling(lookback, min_periods=min_lookback).std()
    si = (w - mu) / sd.where(sd > 0)
    return si.where(w.notna())


def legs(universe: pd.DataFrame, si: pd.DataFrame, q: float = Q) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(long, short) membership: percentile rank of SI above 1 - q (long) and at most q (short) among the universe
    members with an SI (average ranks for ties), decided at each Sunday close and kept until the next one."""
    cols = [c for c in universe.columns if c in si.columns]
    U = universe[cols].fillna(False).astype(bool)
    S = si.reindex(index=U.index, columns=cols).where(U)
    pct = S.rank(axis=1, method="average", pct=True)
    return supply._weekly(pct > 1.0 - q), supply._weekly(pct <= q)


def weights(long_: pd.DataFrame, short: pd.DataFrame, close: pd.DataFrame, leg: float = LEG,
            min_names: int = MIN_NAMES) -> pd.DataFrame:
    """+leg in equal weights over the long names and -leg over the short names (`dilution.leg_weights`, whose
    first argument is the short side). A name without a bar gets 0; both legs need `min_names` names with a bar."""
    return dilution.leg_weights(short, long_, close, leg, min_names)


def r22a(universe: pd.DataFrame, si: pd.DataFrame, close: pd.DataFrame, q: float = Q):
    long_, short = legs(universe, si, q)
    return weights(long_, short, close), (long_, short)
