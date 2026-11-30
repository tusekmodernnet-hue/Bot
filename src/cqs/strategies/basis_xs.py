"""Round 33 (research/preregistration.md, "Runda 33"): the cross-sectional basis factor of Chi, Hao, Hu and Ran
("An empirical investigation on risk factors in cryptocurrency futures", Journal of Futures Markets 43(8), 2023;
working paper "Factor Structure of Cryptocurrencies"), on Binance COIN-M quarterlies.

At the daily close t, a base is valid when its front quarterly (round 24's rule with round 28's full-bar option,
`cash_carry.front`: at least MIN_DAYS to delivery, listed at least a day, a full daily bar that day) traded in the
last hourly bar before the close and its spot pair has a close. Its basis is the paper's Eq. 1:
    BB = (S - F) / F        (S the spot close, F the front quarterly's close)
Bases are ranked on BB annualised by 365 / D (D the front's days to delivery): the paper's ranking whenever the
fronts share one delivery, as the quarterlies of all bases do, and a comparable one on a day they do not.
With n valid bases and n >= MIN_BASES, k = n // 3 (the paper's terciles): long the k bases with the highest basis
(the futures cheapest relative to spot), short the k with the lowest, +LEG/k and -LEG/k of equity on their front
contracts, decided at the close of t and held until the next decision. Ties are broken by base name.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cqs.strategies import cash_carry as CC

MIN_BASES = 6
LEG = 0.5


def basis_panel(days: pd.DatetimeIndex, spot_close: dict, q_close: pd.DataFrame, q_open: pd.DataFrame,
                contracts: dict, fresh: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Day x base: the basis BB = (S - F) / F, the front contract's symbol and its days to delivery D; NaN (None for
    the symbol) when the base is not valid that day. `spot_close[base]` is the spot close series,
    `contracts[base]` the base's quarterlies, `fresh[symbol]` a bool series by day (the contract traded in the
    hourly bar that ends at the close)."""
    bb, fr, dd = {}, {}, {}
    for base, cs in contracts.items():
        cols = [c.symbol for c in cs]
        f = CC.front(days, q_close.reindex(columns=cols), cs, q_open=q_open.reindex(columns=cols))
        s = spot_close[base].reindex(days).to_numpy(dtype=float)
        F = f["F"].to_numpy(dtype=float)
        ok = np.array([isinstance(sym, str) and sym in fresh and bool(fresh[sym].get(t, False))
                       for t, sym in zip(days, f["front"])], dtype=bool)
        ok &= np.isfinite(F) & (F > 0) & np.isfinite(s) & (s > 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            b = (s - F) / F
        bb[base] = pd.Series(np.where(ok, b, np.nan), index=days)
        fr[base] = pd.Series([sym if o else None for sym, o in zip(f["front"], ok)], index=days, dtype=object)
        dd[base] = pd.Series(np.where(ok, f["D"].to_numpy(dtype=float), np.nan), index=days)
    return pd.DataFrame(bb, index=days), pd.DataFrame(fr, index=days, dtype=object), pd.DataFrame(dd, index=days)


def annualised(bb: pd.DataFrame, D: pd.DataFrame) -> pd.DataFrame:
    """BB x 365 / D: the ranking key (a common positive factor on a day whose fronts share one delivery)."""
    return bb * 365.0 / D


def legs(basis: pd.DataFrame, min_bases: int = MIN_BASES) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Day x base booleans: long (the k highest basis) and short (the k lowest), k = n // 3 of the n valid bases;
    no legs when n < min_bases."""
    long_ = pd.DataFrame(False, index=basis.index, columns=basis.columns)
    short = long_.copy()
    cols = sorted(basis.columns)
    for t in basis.index:
        row = basis.loc[t, cols].dropna()
        n = len(row)
        if n < min_bases:
            continue
        k = n // 3
        high = sorted(row.index, key=lambda c: (-row[c], c))          # highest basis first, ties by name
        low = sorted(row.index, key=lambda c: (row[c], c))            # lowest basis first, ties by name
        long_.loc[t, high[:k]] = True
        short.loc[t, low[:k]] = True
    return long_, short


def weights(long_: pd.DataFrame, short: pd.DataFrame, front: pd.DataFrame, columns, leg: float = LEG) -> pd.DataFrame:
    """Day x contract target weights: +leg/k on the front contracts of the long bases, -leg/k on the short ones,
    0 elsewhere (flat on a day without legs)."""
    W = pd.DataFrame(0.0, index=long_.index, columns=list(columns))
    for t in long_.index:
        lo = [b for b in long_.columns if long_.at[t, b]]
        sh = [b for b in short.columns if short.at[t, b]]
        if not lo or not sh:
            continue
        for b in lo:
            W.at[t, front.at[t, b]] += leg / len(lo)
        for b in sh:
            W.at[t, front.at[t, b]] -= leg / len(sh)
    return W
