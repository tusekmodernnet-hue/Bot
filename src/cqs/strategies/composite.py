"""Round 35 (research/preregistration.md, "Runda 35"): a multi-source composite, long only in altcoins, hedged.

What earlier rounds taught, and how this rule uses it:
- Three single signals from three different data sources ordered the cross-section of liquid perpetuals but lost
  as dollar-neutral long-short portfolios: 15-minute realized variance (R31A: rank IC 0.095, t 6.6, positive every
  year, yet Sharpe -0.41), estimated supply growth from Coin Metrics (R14A, Sharpe 0.61, fragile) and the funding
  rate across contracts (H3a / R2B, weak). R31A's diagnostic showed why: the short leg holds lottery-like contracts,
  and the 1% of name-weeks that explode decide its dollar result (the round 7 and 10 lesson again).
- So the composite averages the three ranks (different sources, so partly independent errors) and holds only the
  long side: the best third of the liquid universe by the composite. The short side is a hedge that cannot hold a
  lottery contract: either the equal-weight top-20 alt basket of round 8 (R35A) or BTC sized by the long basket's
  beta (R35B).

At every Sunday close t (instant b = t + 1 day, 00:00 UTC Monday):
1. Signals per universe member, all usable at b:
   - variance: R31A's realized variance (mean squared 15-minute log return over the 28 days before b);
   - funding: mean of the funding rates settled in [b - 7 days, b) (at least FUNDING_MIN settlements);
   - dilution: growth of Coin Metrics estimated supply over 180 days, value usable at the close of t (R14A).
2. Each signal is turned into a percentile rank among the members that have it, oriented so that a high rank is
   good: low variance, low funding, low dilution (`oriented_ranks`).
3. Composite = mean of the available ranks of a member; needs at least MIN_SIGNALS of the three (`composite`).
4. Long: members whose composite's percentile rank among members with a composite is above 1 - Q, provided at least
   MIN_MEMBERS members have one; equal weights summing to +LEG, at least MIN_NAMES names with a bar, kept to the
   next Sunday (`long_weights`).
5. Hedge (`hedge_basket` or `hedge_btc`) with the long leg's notional; no long without a hedge.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cqs.strategies import supply

Q = 1.0 / 3.0               # the best third is long
LEG = 0.5                   # equity in the long leg
MIN_MEMBERS = 30            # members with a composite needed on a Sunday
MIN_NAMES = 5               # long names with a bar needed
MIN_SIGNALS = 2             # signals of three needed for a composite
FUNDING_DAYS = 7
FUNDING_MIN = 9             # settlements in the 7-day window (3 per day at 8-hour funding)
DILUTION_DAYS = 180
BETA_DAYS = 90              # daily returns in the beta of R35B
BETA_MIN_OBS = 60
BETA_CLIP = (0.5, 2.0)


def sunday_funding(funding: pd.DataFrame, sundays: pd.DatetimeIndex, days: int = FUNDING_DAYS,
                   min_obs: int = FUNDING_MIN) -> pd.DataFrame:
    """Sunday x contract mean of the rates settled in [b - days, b), b = the Sunday + 1 day (00:00 UTC Monday)."""
    out = pd.DataFrame(np.nan, index=sundays, columns=funding.columns, dtype=float)
    if funding.empty:
        return out
    f = funding.sort_index()
    for t in sundays:
        b = t + pd.Timedelta(days=1)
        w = f[(f.index >= b - pd.Timedelta(days=days)) & (f.index < b)]
        n = w.notna().sum()
        out.loc[t] = w.mean().where(n >= min_obs)
    return out


def oriented_ranks(signal: pd.DataFrame, members: pd.DataFrame) -> pd.DataFrame:
    """Percentile rank (average ranks for ties) of MINUS the signal among the members that have it: the lowest
    value gets the highest rank."""
    m = members.reindex(index=signal.index, columns=signal.columns, fill_value=False).fillna(False).astype(bool)
    return (-signal).where(m).rank(axis=1, method="average", pct=True)


def composite(ranks: list[pd.DataFrame], min_signals: int = MIN_SIGNALS) -> pd.DataFrame:
    """Mean of the available ranks of each member; NaN with fewer than `min_signals` of them."""
    cols = sorted(set().union(*[r.columns for r in ranks]))
    idx = ranks[0].index
    stack = [r.reindex(index=idx, columns=cols) for r in ranks]
    n = sum(s.notna().astype(int) for s in stack)
    total = sum(s.fillna(0.0) for s in stack)
    return (total / n.where(n > 0)).where(n >= min_signals)


def long_members(comp: pd.DataFrame, daily_index: pd.DatetimeIndex, q: float = Q,
                 min_members: int = MIN_MEMBERS) -> pd.DataFrame:
    """Day x contract long membership decided at each Sunday in `comp` (Sunday-indexed) and kept to the next one:
    percentile rank of the composite above 1 - q, when at least `min_members` members have a composite."""
    n = comp.notna().sum(axis=1)
    pct = comp.rank(axis=1, method="average", pct=True).where(n >= min_members, axis=0)
    lo = (pct > 1.0 - q).reindex(daily_index, fill_value=False)
    return supply._weekly(lo.astype(bool))


def long_weights(long_: pd.DataFrame, close: pd.DataFrame, leg: float = LEG, min_names: int = MIN_NAMES) -> pd.DataFrame:
    """+leg in equal weights over the long names with a bar; nothing with fewer than `min_names` of them."""
    C = close.reindex(index=long_.index, columns=long_.columns)
    lo = long_ & C.notna()
    n = lo.sum(axis=1)
    w = (leg / n.where(n >= min_names)).fillna(0.0)
    return lo.astype(float).mul(w, axis=0)


def hedge_basket(L: pd.DataFrame, basket: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    """R35A: L plus an equal-weight short over the alt-basket members with a bar, for L's notional. A name in both
    nets out. With no member that day, no position at all."""
    idx = L.index
    cols = list(dict.fromkeys(list(L.columns) + list(basket.columns)))
    W = L.reindex(columns=cols, fill_value=0.0)
    live = close.reindex(index=idx, columns=cols).notna()
    B = basket.reindex(index=idx, columns=cols, fill_value=False).fillna(False).astype(bool) & live
    n = B.sum(axis=1)
    total = W.clip(lower=0).sum(axis=1)
    on = (n > 0).astype(float)
    W = W.mul(on, axis=0)
    short = B.astype(float).mul((total / n.where(n > 0)).fillna(0.0), axis=0)
    return W - short


def basket_beta(L: pd.DataFrame, close: pd.DataFrame, btc_close: pd.Series, days: int = BETA_DAYS,
                min_obs: int = BETA_MIN_OBS, clip=BETA_CLIP) -> pd.Series:
    """At each Sunday where L holds names: OLS beta of the equal-weight daily close-to-close return of those names
    over the `days` days ending at that Sunday's close on BTC's return of the same days, clipped to `clip`. Kept to
    the next Sunday. Uses closes up to the Sunday only."""
    C = close.reindex(index=L.index)
    R = C.pct_change(fill_method=None)
    rb = btc_close.reindex(L.index).pct_change(fill_method=None)
    beta = pd.Series(np.nan, index=L.index)
    for t in L.index[(L.index.dayofweek == 6)]:
        names = [c for c in L.columns if L.at[t, c] > 0]
        if not names:
            continue
        win = (R.index > t - pd.Timedelta(days=days)) & (R.index <= t)
        y = R.loc[win, names].mean(axis=1)
        a = pd.concat([y.rename("y"), rb[win].rename("x")], axis=1).dropna()
        if len(a) < min_obs or a["x"].var() <= 0:
            continue
        beta.loc[t] = float(np.clip(a["y"].cov(a["x"]) / a["x"].var(), *clip))
    s = beta.where(beta.index.dayofweek == 6)
    sun = beta.index.dayofweek == 6
    return s[sun].reindex(beta.index).ffill()


def hedge_btc(L: pd.DataFrame, beta: pd.Series, btc: str, close: pd.DataFrame) -> pd.DataFrame:
    """R35B: L plus a BTC short of beta x L's notional. No beta or no BTC bar: no position at all."""
    cols = list(dict.fromkeys(list(L.columns) + [btc]))
    W = L.reindex(columns=cols, fill_value=0.0)
    b = beta.reindex(W.index)
    live = close[btc].reindex(W.index).notna()
    on = (b.notna() & live).astype(float)
    W = W.mul(on, axis=0)
    W[btc] = W[btc] - (W.drop(columns=[btc]).clip(lower=0).sum(axis=1) * b.fillna(0.0))
    return W
