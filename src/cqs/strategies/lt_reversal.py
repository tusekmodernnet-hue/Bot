"""Round 30 (research/preregistration.md, "Runda 30"): long-term reversal, the crypto value factor VAL.

Cong, Karolyi, Tang and Zhao ("Value Premium, Network Adoption, and Factor Pricing of Crypto Assets", 2022; sample
2014-01..2021-01) measure crypto value as the negative of the past 52-week return (NPast52) and sort coins every week
into the lowest 30%, middle 40% and highest 30%. Here, at every Sunday close t:

1. Value of a contract = -(close(t) / close(t - 364 days) - 1), from the contract's own daily closes; no value when
   either close is missing (`value`).
2. Among the universe members with a value, provided there are at least MIN_MEMBERS, the percentile rank above
   1 - Q is long (the largest past losers) and at most Q is short (the largest past winners), kept until the next
   Sunday (`network.legs`).
3. Equal weights +LEG / -LEG, each leg needing MIN_NAMES names with a bar (`network.weights`).
"""

from __future__ import annotations

import pandas as pd

from cqs.strategies import network as NET

LOOKBACK_DAYS = 364         # 52 weeks
Q = 0.30
LEG = 0.5
MIN_MEMBERS = 30
MIN_NAMES = 5


def value(close: pd.DataFrame, lookback: int = LOOKBACK_DAYS) -> pd.DataFrame:
    """Day x contract: -(close(t) / close(t - lookback days) - 1) on a daily index; NaN unless both closes exist and
    are positive."""
    c = close.where(close > 0)
    past = c.shift(lookback, freq="D").reindex(c.index)
    return -(c / past - 1.0)


def legs(val: pd.DataFrame, members: pd.DataFrame, daily_index: pd.DatetimeIndex
         ) -> tuple[pd.DataFrame, pd.DataFrame]:
    return NET.legs(val, members, daily_index, q=Q, min_members=MIN_MEMBERS)


def weights(long_: pd.DataFrame, short: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    return NET.weights(long_, short, close, leg=LEG, min_names=MIN_NAMES)
