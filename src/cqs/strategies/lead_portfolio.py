"""Round 34: a risk-parity portfolio of research leads, built from their daily excess return series.

Weights are set on the first day of each calendar month from each component's daily returns up to the day before
(no look-ahead): w_i proportional to 1 / sigma_i, sigma_i the standard deviation of the trailing LOOKBACK days
(at least MIN_OBS observations, else equal weights for every component), floored at SIGMA_FLOOR (annualised), each
weight capped at CAP with the excess shared among the others in proportion to their weights, weights summing to 1.
The portfolio's daily return is the weighted sum of the component returns (sub-accounts reset to target weights
daily; drift between rebalances ignored) minus a rebalancing cost charged on the first day of each month:
REBAL_COST x sum |w_new - w_old| (the first allocation pays the cost on the full weights).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LOOKBACK = 180
MIN_OBS = 60
SIGMA_FLOOR = 0.01            # annualised
CAP = 0.6
REBAL_COST = 0.0020           # 20 bp of the capital moved: both legs at taker 5 bp + slippage 5 bp
PERIODS = 365


def cap_weights(w: np.ndarray, cap: float = CAP) -> np.ndarray:
    """Cap each weight at `cap`, giving the excess to the uncapped weights in proportion to their size."""
    w = np.asarray(w, dtype=float) / np.sum(w)
    if cap * len(w) < 1:
        raise ValueError("cap too small for the number of components")
    for _ in range(len(w)):
        over = w > cap + 1e-12
        if not over.any():
            break
        excess = float((w[over] - cap).sum())
        w[over] = cap
        free = ~over & (w < cap - 1e-12)
        w[free] += excess * w[free] / w[free].sum()
    return w


def target_weights(hist: pd.DataFrame) -> np.ndarray:
    """Weights from a component history that ends the day before the rebalance."""
    n = hist.shape[1]
    tail = hist.iloc[-LOOKBACK:]
    if len(tail) < MIN_OBS or tail.isna().any().any():
        return np.full(n, 1.0 / n)
    sigma = np.maximum(tail.std(ddof=1).to_numpy() * np.sqrt(PERIODS), SIGMA_FLOOR)
    return cap_weights(1.0 / sigma)


def weights_path(R: pd.DataFrame) -> pd.DataFrame:
    """Daily weights: reset on the first day of each month (and on the first day of the series)."""
    W = pd.DataFrame(np.nan, index=R.index, columns=R.columns)
    for i, t in enumerate(R.index):
        if i == 0 or t.month != R.index[i - 1].month:
            W.iloc[i] = target_weights(R.iloc[:i])
    return W.ffill()


def portfolio(R: pd.DataFrame, W: pd.DataFrame | None = None, rebal_cost: float = REBAL_COST) -> pd.Series:
    W = weights_path(R) if W is None else W
    gross = (W * R).sum(axis=1)
    dw = W.diff().abs().sum(axis=1)
    dw.iloc[0] = W.iloc[0].abs().sum()
    return (gross - rebal_cost * dw).rename("portfolio")
