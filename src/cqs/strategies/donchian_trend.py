"""Round 32 (research/preregistration.md, "Runda 32"): the long-only Donchian trend ensemble of Zarattini, Pagani and
Barbon ("Catching Crypto Trends: A Tactical Approach for Bitcoin and Altcoins", Swiss Finance Institute Research
Paper 25-80, April 2025), on Binance USD-M perpetuals.

Per contract, one model for each lookback n in LOOKBACKS (days), on daily closes:
- the upper band is the highest close of the last n days (today included), the midline the mean of that highest and
  the lowest close of the same days;
- a model enters when the close reaches the upper band (it is the highest close of the last n days);
- its trailing stop starts at the midline of the entry day and then follows TS(t + 1) = max(TS(t), mid(t));
- it exits at the first later close below the stop, and may enter again at the next new n-day high.
A model is 1 in a position and 0 otherwise; the ensemble is the mean of the models (0, 1/9, ..., 1).

Weight of a universe member = (1 / B) x min(TARGET_VOL / sigma, MAX_LEV) x ensemble, where sigma is the annualised
standard deviation of the last VOL_DAYS daily close-to-close returns. The universe is set at every month-end close
for the following month: the B contracts with the highest median daily quote volume over the last LIQ_DAYS days among
those with at least MIN_AGE_DAYS daily bars, a bar and volume on that day, a median quote volume of at least
MIN_MEDIAN_QV and a median absolute daily change of at least MIN_MEDIAN_ABS_CHANGE (the paper's filter against
pegged coins). Everything at day t uses closes up to t; the engine executes at the next open.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LOOKBACKS = (5, 10, 20, 30, 60, 90, 150, 250, 360)
TARGET_VOL = 0.25
MAX_LEV = 2.0
B = 20
VOL_DAYS = 90
VOL_MIN_OBS = 60
MIN_AGE_DAYS = 365
LIQ_DAYS = 30
LIQ_MIN_OBS = 25            # the median needs 25 of the 30 days (tolerates short archive gaps)
MIN_MEDIAN_QV = 2e6
MIN_MEDIAN_ABS_CHANGE = 0.005
DAY = pd.Timedelta(days=1)


def model_state(close: pd.Series, n: int) -> pd.Series:
    """1.0 while the n-day Donchian model is long at a day's close, else 0.0. A day without a close keeps the state
    and the stop unchanged; the bands need n closes in their window."""
    c = close.to_numpy(dtype=float)
    up = close.rolling(n, min_periods=n).max().to_numpy(dtype=float)
    lo = close.rolling(n, min_periods=n).min().to_numpy(dtype=float)
    mid = (up + lo) / 2.0
    out = np.zeros(len(c))
    inpos, stop = False, np.nan
    for t in range(len(c)):
        x = c[t]
        if np.isnan(x):
            out[t] = 1.0 if inpos else 0.0
            continue
        if inpos:
            if x < stop:
                inpos = False
            elif not np.isnan(mid[t]):
                stop = max(stop, mid[t])
        elif not np.isnan(up[t]) and x >= up[t]:
            inpos, stop = True, mid[t]
        out[t] = 1.0 if inpos else 0.0
    return pd.Series(out, index=close.index)


def ensemble(close: pd.DataFrame, lookbacks=LOOKBACKS) -> pd.DataFrame:
    """Mean of the Donchian models of every contract (columns of `close`)."""
    out = {}
    for s in close.columns:
        out[s] = sum(model_state(close[s], n) for n in lookbacks) / len(lookbacks)
    return pd.DataFrame(out, index=close.index).reindex(columns=close.columns)


def volatility(close: pd.DataFrame, days: int = VOL_DAYS, min_obs: int = VOL_MIN_OBS) -> pd.DataFrame:
    """Annualised standard deviation of the last `days` daily close-to-close returns (365 days a year)."""
    return close.pct_change(fill_method=None).rolling(days, min_periods=min_obs).std() * np.sqrt(365.0)


def month_ends(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The days of `index` that are the last calendar day of their month."""
    return index[(index + DAY).day == 1]


def eligibility(close: pd.DataFrame, quote_volume: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    """Day x contract: passes every filter at that day's close (before the top-B cut)."""
    exists = close.notna()
    age = exists.cumsum()
    med_qv = quote_volume.rolling(LIQ_DAYS, min_periods=LIQ_MIN_OBS).median()
    med_abs = close.pct_change(fill_method=None).abs().rolling(LIQ_DAYS, min_periods=LIQ_MIN_OBS).median()
    return exists & (volume.fillna(0) > 0) & (age >= MIN_AGE_DAYS) & (med_qv >= MIN_MEDIAN_QV) \
        & (med_abs >= MIN_MEDIAN_ABS_CHANGE)


def membership(close: pd.DataFrame, quote_volume: pd.DataFrame, volume: pd.DataFrame, b: int = B) -> pd.DataFrame:
    """Month-end x contract: the top `b` eligible contracts by median quote volume of the last LIQ_DAYS days."""
    ok = eligibility(close, quote_volume, volume)
    med_qv = quote_volume.rolling(LIQ_DAYS, min_periods=LIQ_MIN_OBS).median()
    rank = med_qv.where(ok).rank(axis=1, ascending=False, method="first")
    top = ok & (rank <= b)
    return top.loc[month_ends(close.index)]


def daily_members(top: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Day x contract: the membership set at the latest month-end close at or before each day (False before the
    first month-end)."""
    m = top.astype(float).reindex(index).ffill().fillna(0.0)
    return m > 0.5


def weights(close: pd.DataFrame, members: pd.DataFrame, ens: pd.DataFrame, vol: pd.DataFrame,
            b: int = B) -> pd.DataFrame:
    """Target weights decided at each day's close: (1/b) x min(TARGET_VOL / vol, MAX_LEV) x ensemble for members
    with a close and a volatility, else 0."""
    size = (TARGET_VOL / vol).clip(upper=MAX_LEV) / b
    ok = members.reindex_like(close).fillna(False).astype(bool) & vol.notna() & close.notna()
    return (size * ens.reindex_like(close)).where(ok, 0.0).fillna(0.0)


def fill_missing_days(daily: pd.DataFrame, bars15: pd.DataFrame | None, before: pd.Timestamp,
                      per_day: int = 96) -> tuple[pd.DataFrame, list[pd.Timestamp]]:
    """Add the daily bars the daily file lacks between its first and last bar (days before `before`), built from
    the day's 15-minute bars when all `per_day` of them exist: open of the first, high max, low min, close of the
    last, volumes summed. Returns the completed frame (sorted by open_time) and the days added."""
    if daily is None or daily.empty or bars15 is None or bars15.empty:
        return daily, []
    d = daily.copy()
    t = pd.DatetimeIndex(d["open_time"])
    have = set(t.normalize())
    days = pd.date_range(t.min().normalize(), min(t.max().normalize(), before - DAY), freq="D")
    missing = [x for x in days if x not in have]
    if not missing:
        return d, []
    b = bars15.copy()
    b["day"] = pd.DatetimeIndex(b["open_time"]).normalize()
    b = b[b["day"].isin(missing)].sort_values("open_time")
    rows, added = [], []
    for day, g in b.groupby("day"):
        if len(g) != per_day:
            continue
        row = {"open_time": day, "open": float(g["open"].iloc[0]), "high": float(g["high"].max()),
               "low": float(g["low"].min()), "close": float(g["close"].iloc[-1]),
               "volume": float(g["volume"].sum()), "quote_volume": float(g["quote_volume"].sum())}
        rows.append(row)
        added.append(day)
    if rows:
        extra = pd.DataFrame(rows)
        d = pd.concat([d, extra], ignore_index=True).sort_values("open_time").reset_index(drop=True)
    return d, added
