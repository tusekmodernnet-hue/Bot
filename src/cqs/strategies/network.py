"""Round 29 (research/preregistration.md, "Runda 29"): the network adoption factor NET.

Cong, Karolyi, Tang and Zhao ("Value Premium, Network Adoption, and Factor Pricing of Crypto Assets", 2022; sample
2014-01..2021-01) sort coins every week by the growth rate of their total number of addresses with a positive
balance and go long the top 30% and short the bottom 30% (breakpoints 30/40/30). Here, at every Sunday close t:

1. The count of a contract's asset is Coin Metrics' AdrBalCnt. A count stamped day d covers that day and may be used
   at the close of d + 1, so the last usable count at the close of t is the one stamped t - 1.
2. NET signal = count(t - 1) / count(t - 8) - 1, the growth over the last 7 stamps (`growth`). No signal when either
   count is missing or not positive, or when the 8 counts t - 8..t - 1 are all equal (a frozen series).
3. Among the universe members with a signal, provided there are at least MIN_MEMBERS, the percentile rank (average
   ranks for ties) above 1 - Q is long and at most Q is short (`legs`); the legs are kept until the next Sunday.
4. Equal weights: +LEG over the long names and -LEG over the short names, each leg needing MIN_NAMES names with a
   bar (`weights`, through `dilution.leg_weights`). The engine executes at the next open.
"""

from __future__ import annotations

import pandas as pd

from cqs.strategies import dilution, supply

Q = 0.30                    # breakpoints 30% / 40% / 30%
LEG = 0.5                   # equity in each leg
MIN_MEMBERS = 15            # members with a signal needed to form the legs on a Sunday
MIN_NAMES = 4               # names with a bar needed in each leg
LOOKBACK = 7                # stamps between the two counts
DELAY = 1                   # a count stamped d is usable at the close of d + 1


def counts_wide(rows: pd.DataFrame, assets: list[str] | None = None) -> pd.DataFrame:
    """Rows (asset, day, value) -> day x asset frame of the counts on a complete daily index (missing days NaN)."""
    if rows.empty:
        return pd.DataFrame(columns=assets or [], dtype=float)
    w = rows.pivot_table(index="day", columns="asset", values="value", aggfunc="last").sort_index()
    w = w.reindex(pd.date_range(w.index.min(), w.index.max(), freq="1D", tz=w.index.tz))
    if assets is not None:
        w = w.reindex(columns=assets)
    return w.astype(float)


def growth(counts: pd.DataFrame, lookback: int = LOOKBACK, delay: int = DELAY) -> pd.DataFrame:
    """Day x asset: at the close of day t, counts[t - delay] / counts[t - delay - lookback] - 1 (stamps are days).
    NaN if either count is missing or not positive, or if the lookback + 1 counts are all equal."""
    c = counts.where(counts > 0)
    last = c.shift(delay)
    first = c.shift(delay + lookback)
    g = last / first - 1.0
    win = c.rolling(lookback + 1, min_periods=lookback + 1)
    frozen = (win.max() == win.min()).shift(delay).fillna(False).astype(bool)
    return g.where(~frozen)


def contract_signal(sig_asset: pd.DataFrame, asset_of: dict[str, str], days: pd.DatetimeIndex) -> pd.DataFrame:
    """Day x contract signal: each contract takes its asset's signal (NaN when the asset has none)."""
    s = sig_asset.reindex(days)
    return pd.DataFrame({c: (s[a] if a in s.columns else pd.Series(float("nan"), index=days))
                         for c, a in asset_of.items()}, index=days)


def legs(signal: pd.DataFrame, members: pd.DataFrame, daily_index: pd.DatetimeIndex, q: float = Q,
         min_members: int = MIN_MEMBERS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(long, short) day x contract membership decided at each Sunday close in `daily_index` and kept until the next
    one: percentile rank of the signal among the members with a signal above 1 - q (long) and at most q (short);
    nothing on a Sunday with fewer than `min_members` members with a signal."""
    sun = daily_index[daily_index.dayofweek == 6]
    m = members.reindex(index=sun, columns=signal.columns, fill_value=False).fillna(False).astype(bool)
    v = signal.reindex(index=sun).where(m)
    n = v.notna().sum(axis=1)
    pct = v.rank(axis=1, method="average", pct=True).where((n >= min_members), axis=0)
    lo = (pct > 1.0 - q).reindex(daily_index, fill_value=False)
    sh = (pct <= q).reindex(daily_index, fill_value=False)
    return supply._weekly(lo.astype(bool)), supply._weekly(sh.astype(bool))


def weights(long_: pd.DataFrame, short: pd.DataFrame, close: pd.DataFrame, leg: float = LEG,
            min_names: int = MIN_NAMES) -> pd.DataFrame:
    """+leg in equal weights over the long names with a bar, -leg over the short names with a bar; no position
    unless both legs have `min_names` such names (`dilution.leg_weights`, whose first argument is the short side)."""
    return dilution.leg_weights(short, long_, close, leg, min_names)
