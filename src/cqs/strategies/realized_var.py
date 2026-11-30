"""Round 31 (research/preregistration.md, "Runda 31"): intraday realized variance, after Lee and Wang (2024).

Lee and Wang ("Variance decomposition and cryptocurrency return prediction", January 2024; Kaiko 15-minute
mid-quotes of 100 coins traded on Coinbase, 2015-10..2023-06) sort coins every week into terciles of total
variance, the sum of squared 15-minute log returns over weeks w-3..w, and find that the highest tercile earns
about 3.7% less than the lowest in week w+1 (equal weights), with lottery demand as the proposed mechanism. Here,
at every Sunday close t (the instant b = t + 1 day, 00:00 UTC on Monday):

1. Realized variance of a contract = mean of squared log returns between the closes of adjacent 15-minute bars that
   both open in [b - WINDOW_DAYS days, b), from the contract's own bars; no value when fewer than MIN_COVERAGE of the
   possible returns exist (`sunday_variance`). Every return used ends at or before b.
2. Among the universe members with a value, provided there are at least MIN_MEMBERS, the lowest tercile of variance
   is long and the highest tercile short, kept until the next Sunday (`network.legs` on minus the variance).
3. Equal weights +LEG / -LEG, each leg needing MIN_NAMES names with a bar (`network.weights`).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from cqs.strategies import network as NET

WINDOW_DAYS = 28            # weeks w-3..w
BAR = pd.Timedelta(minutes=15)
MIN_COVERAGE = 0.90         # share of the possible 15-minute returns in the window
Q = 1.0 / 3.0               # terciles
LEG = 0.5
MIN_MEMBERS = 30
MIN_NAMES = 5


def sunday_variance(bars: pd.DataFrame, days: pd.DatetimeIndex, window_days: int = WINDOW_DAYS,
                    bar: pd.Timedelta = BAR, min_coverage: float = MIN_COVERAGE) -> pd.Series:
    """Mean squared log close-to-close return of adjacent bars in the window ending at the close of each day in
    `days` (UTC midnights): bars opening in [d + 1 day - window_days days, d + 1 day). NaN when fewer than
    `min_coverage` of the window's possible returns exist. `bars` has columns open_time and close."""
    out = pd.Series(np.nan, index=days, dtype=float)
    if bars is None or bars.empty or not len(days):
        return out
    b = bars[["open_time", "close"]].dropna()
    b = b[b["close"] > 0].sort_values("open_time").drop_duplicates("open_time")
    t = pd.DatetimeIndex(pd.to_datetime(b["open_time"], utc=True)).as_unit("ns")   # asi8 in ns, as .value
    c = b["close"].to_numpy(dtype=float)
    if len(c) < 2:
        return out
    adjacent = np.asarray((t[1:] - t[:-1]) == bar)
    r2 = np.log(c[1:] / c[:-1])[adjacent] ** 2
    t_later = t[1:][adjacent]                           # a return is placed at the open of its later bar
    ns = t_later.asi8
    cum = np.concatenate([[0.0], np.cumsum(r2)])
    possible = int(round(pd.Timedelta(days=window_days) / bar)) - 1
    for d in days:
        end = d + pd.Timedelta(days=1)                  # the day's close
        start = end - pd.Timedelta(days=window_days)    # first bar of the window opens here
        lo = np.searchsorted(ns, (start + bar).value, side="left")   # later bar opens >= start + bar
        hi = np.searchsorted(ns, end.value, side="left")             # later bar opens < end
        n = hi - lo
        if n >= min_coverage * possible and n > 0:
            out.loc[d] = (cum[hi] - cum[lo]) / n
    return out


def variance_panel(symbols, days: pd.DatetimeIndex, load: Callable[[str], pd.DataFrame], **kw) -> pd.DataFrame:
    """Day x contract realized variance at the given days, loading each contract's 15-minute bars with `load`
    (a contract whose bars cannot be loaded has no value)."""
    cols = {}
    for s in symbols:
        try:
            bars = load(s)
        except FileNotFoundError:
            bars = None
        cols[s] = sunday_variance(bars, days, **kw)
    return pd.DataFrame(cols, index=days)


def legs(variance: pd.DataFrame, members: pd.DataFrame, daily_index: pd.DatetimeIndex
         ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(long, short): long the lowest tercile of variance, short the highest, among members with a value."""
    return NET.legs(-variance, members, daily_index, q=Q, min_members=MIN_MEMBERS)


def weights(long_: pd.DataFrame, short: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    return NET.weights(long_, short, close, leg=LEG, min_names=MIN_NAMES)
