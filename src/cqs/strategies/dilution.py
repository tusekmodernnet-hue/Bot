"""Round 14 (research/preregistration.md, "Runda 14"): supply dilution across liquid tokens.

R14A  at every Sunday close, the members of the liquid universe that have a signal are ranked by the growth of
      their estimated circulating supply over the last L days (Coin Metrics, sourced from CoinGecko, usable one day
      after its stamp). The top quintile is shorted and the bottom quintile bought, in equal weights, -0.5 and +0.5
      of equity, held until the next Sunday close. No position unless both legs have at least 5 names with a bar.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cqs.strategies import supply

LEG = 0.5
Q = 0.2
MIN_NAMES = 5


def supply_growth(supply_usable: pd.DataFrame, index: pd.DatetimeIndex, lookback: int) -> pd.DataFrame:
    """g(t) = S(t) / S(t - lookback days) - 1 on `index`, where S(t) is the value stamped as usable at the close of
    day t. Nothing is carried forward: a missing or non-positive value at either end gives no signal."""
    now = supply_usable.reindex(index)
    past = supply_usable.copy()
    past.index = past.index + pd.Timedelta(days=lookback)
    past = past.reindex(index)
    return (now / past - 1.0).where((now > 0) & (past > 0))


def contract_growth(supply_usable: pd.DataFrame, cmap: dict, contracts, index: pd.DatetimeIndex,
                    lookback: int) -> pd.DataFrame:
    """Day x contract supply growth, through the Binance symbol -> Coin Metrics asset map."""
    g = supply_growth(supply_usable, index, lookback)
    cols = {c: g[cmap[c]] if cmap.get(c) in g.columns else pd.Series(np.nan, index=index) for c in contracts}
    return pd.DataFrame(cols, index=index)


def coverage(universe: pd.DataFrame, growth: pd.DataFrame, start=None, end=None) -> dict:
    """Share of universe member-days with a signal, overall and by year (diagnostic, no prices involved)."""
    U = universe.reindex(columns=growth.columns, fill_value=False).fillna(False).astype(bool)
    V = U & growth.reindex(index=U.index).notna()
    m = pd.Series(True, index=U.index)
    if start is not None:
        m &= U.index >= pd.Timestamp(start, tz="UTC")
    if end is not None:
        m &= U.index < pd.Timestamp(end, tz="UTC")
    n, v = U[m].sum(axis=1), V[m].sum(axis=1)
    by_year = {str(y): float(v[n.index.year == y].sum() / max(n[n.index.year == y].sum(), 1))
               for y in sorted(set(n.index.year))}
    ever = [c for c in U.columns if U[c].any()]
    return {"member_days": int(n.sum()), "with_signal": float(v.sum() / max(n.sum(), 1)), "by_year": by_year,
            "mean_members": float(n.mean()), "mean_with_signal": float(v.mean()),
            "members_never_with_signal": sorted(c for c in ever if not V[c].any())}


def dilution_legs(universe: pd.DataFrame, growth: pd.DataFrame, q: float = Q) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(high, low) membership: percentile rank of g above 1 - q (short) and at most q (long) among the universe
    members with a signal (average ranks for ties), decided at each Sunday close and kept until the next one."""
    cols = [c for c in universe.columns if c in growth.columns]
    U = universe[cols].fillna(False).astype(bool)
    G = growth.reindex(index=U.index, columns=cols).where(U)
    pct = G.rank(axis=1, method="average", pct=True)
    return supply._weekly(pct > 1.0 - q), supply._weekly(pct <= q)


def leg_weights(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, leg: float = LEG,
                min_names: int = MIN_NAMES) -> pd.DataFrame:
    """Equal weights: -leg over the high names, +leg over the low names. A name without a bar that day gets 0 and
    the rest of its leg shares the notional; no position unless both legs have `min_names` names with a bar."""
    C = close.reindex(index=high.index, columns=high.columns)
    live = C.notna()
    h = high & live
    lo = low.reindex(index=high.index, columns=high.columns, fill_value=False) & live
    nh, nl = h.sum(axis=1), lo.sum(axis=1)
    on = ((nh >= min_names) & (nl >= min_names)).astype(float)
    wh = (leg / nh.where(nh > 0)).fillna(0.0) * on
    wl = (leg / nl.where(nl > 0)).fillna(0.0) * on
    return lo.astype(float).mul(wl, axis=0) - h.astype(float).mul(wh, axis=0)


def r14a(universe: pd.DataFrame, growth: pd.DataFrame, close: pd.DataFrame, q: float = Q):
    high, low = dilution_legs(universe, growth, q)
    return leg_weights(high, low, close), (high, low)
