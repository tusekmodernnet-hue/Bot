"""Round 23 (research/preregistration.md, "Runda 23"): the CTREND trend factor on Binance perpetuals.

CTREND (Fieberg, Liedtke, Poddig, Walker and Zaremba, "A Trend Factor for the Cross Section of Cryptocurrency
Returns", JFQA 60(7), 2025; sample 04.2015-05.2022) combines 28 technical indicators with the cross-sectional
combined elastic net (CS-C-ENet). At every Sunday close t:

1. The 28 indicators are computed from daily bars (`indicators`) and ranked across the universe members, the ranks
   mapped into [-0.5, 0.5] (`rank_scale`); a member without a value gets 0, the middle rank.
2. For each indicator j and each week s of the last 52, the members' weekly close-to-close return of week s
   (truncated at the 0.5% and 99.5% cross-sectional percentiles and demeaned) is regressed on their rank at the
   previous Sunday (`weekly_slopes`). The 52 intercepts and slopes are averaged.
3. The averaged coefficients give, for each week of the window, the fitted forecast of every indicator. A
   non-negative elastic net (L1/L2 mix 0.5, penalty chosen by the corrected AIC) regresses the window's returns on
   these 28 forecasts (`enet_select`). The indicators with a positive coefficient are selected.
4. CTREND of a member = the mean of the selected indicators' forecasts at t (`ctrend_forecasts`).

Everything uses data known at the close of t: the last return in the window ends at that close.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from cqs.strategies import dilution, supply

WINDOW = 52                 # weeks of regressions averaged, and of the elastic-net panel
MIN_OBS = 25                # members with a return needed for a weekly regression
TRUNC = (0.005, 0.995)      # cross-sectional truncation of the weekly returns used for estimation
ALPHA = 0.5                 # elastic-net mix of L1 and L2
N_LAMBDA = 100
LAMBDA_RATIO = 1e-4
Q = 0.2
LEG = 0.5
MIN_NAMES = 5
SMA = (3, 5, 10, 20, 50, 100, 200)
NAMES = (["rsi", "stoch_k", "stoch_d", "stoch_rsi", "cci"]
         + [f"sma_{n}" for n in SMA] + ["macd", "macd_diff_signal"]
         + [f"volsma_{n}" for n in SMA] + ["volmacd", "volmacd_diff_signal", "chaikin"]
         + ["boll_low", "boll_mid", "boll_high", "boll_width"])


# ------------------------------------------------------------------ indicators (daily, per contract column)
def _sma(x: pd.DataFrame, n: int) -> pd.DataFrame:
    return x.rolling(n, min_periods=n).mean()


def _ema(x: pd.DataFrame, n: int) -> pd.DataFrame:
    return x.ewm(span=n, adjust=False, min_periods=n).mean()


def _ratio(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    return a / b.where(b != 0)


def rsi(close: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    """100 - 100 / (1 + average gain / average loss) over the last n daily changes (simple averages, as the
    paper describes it). 100 when there is no loss, NaN when the price did not move."""
    d = close.diff()
    g = d.clip(lower=0).rolling(n, min_periods=n).mean()
    l_ = (-d).clip(lower=0).rolling(n, min_periods=n).mean()
    out = 100.0 - 100.0 / (1.0 + g / l_.where(l_ > 0))
    out = out.where(l_ > 0, 100.0).where(g + l_ > 0)
    return out.where(g.notna() & l_.notna())


def indicators(open_: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame,
               volume: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The 28 CTREND indicators on daily bars (volume = quote volume in USDT). Windows: RSI, stochastics and
    stochastic RSI 14 days, %D 3 days, CCI 20 days, MACD 12/26 with a 9-day signal, Chaikin money flow 20 days,
    Bollinger 20 days and 2 standard deviations. Moving averages are divided by the day's close (volume ones by
    the day's volume). Each value needs its full window of history."""
    out: dict[str, pd.DataFrame] = {}
    r = rsi(close)
    out["rsi"] = r
    lo14, hi14 = low.rolling(14, min_periods=14).min(), high.rolling(14, min_periods=14).max()
    k = 100.0 * _ratio(close - lo14, hi14 - lo14)
    out["stoch_k"] = k
    out["stoch_d"] = _sma(k, 3)
    rlo, rhi = r.rolling(14, min_periods=14).min(), r.rolling(14, min_periods=14).max()
    out["stoch_rsi"] = _ratio(r - rlo, rhi - rlo)
    tp = (high + low + close) / 3.0
    tp_ma = _sma(tp, 20)
    mad = sum((tp.shift(k) - tp_ma).abs() for k in range(20)) / 20.0     # mean absolute deviation, 20 days
    out["cci"] = _ratio(tp - tp_ma, 0.015 * mad)
    for n in SMA:
        out[f"sma_{n}"] = _ratio(_sma(close, n), close)
    fast, slow = _ema(close, 12), _ema(close, 26)
    macd = _ratio(slow - fast, fast)
    out["macd"] = macd
    out["macd_diff_signal"] = macd - _ema(macd, 9)
    for n in SMA:
        out[f"volsma_{n}"] = _ratio(_sma(volume, n), volume)
    vfast, vslow = _ema(volume, 12), _ema(volume, 26)
    vmacd = _ratio(vslow - vfast, vfast)
    out["volmacd"] = vmacd
    out["volmacd_diff_signal"] = vmacd - _ema(vmacd, 9)
    rng = high - low
    mfm = (((close - low) - (high - close)) / rng.where(rng > 0)).fillna(0.0).where(close.notna())
    out["chaikin"] = _ratio((mfm * volume).rolling(20, min_periods=20).sum(), volume.rolling(20, min_periods=20).sum())
    mid = _sma(close, 20)
    sd = close.rolling(20, min_periods=20).std(ddof=0)
    out["boll_low"] = _ratio(mid - 2.0 * sd, close)
    out["boll_mid"] = _ratio(mid, close)
    out["boll_high"] = _ratio(mid + 2.0 * sd, close)
    out["boll_width"] = _ratio(4.0 * sd, mid)
    assert list(out) == NAMES
    return out


# ------------------------------------------------------------------ weekly cross sections
def sundays(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return index[index.dayofweek == 6]


def rank_scale(z: pd.DataFrame, members: pd.DataFrame) -> pd.DataFrame:
    """Week x contract: cross-sectional rank among the members with a value (average ranks for ties), mapped
    linearly into [-0.5, 0.5]; a member without a value, or the only member with one, gets 0; non-members NaN."""
    m = members.reindex(index=z.index, columns=z.columns, fill_value=False).fillna(False).astype(bool)
    v = z.where(m)
    r = v.rank(axis=1, method="average")
    n = v.notna().sum(axis=1)
    s = r.sub(1.0).div((n - 1).where(n > 1), axis=0) - 0.5
    s = s.fillna(0.0)                                   # no value, or a single value: the middle rank
    return s.where(m)


def weekly_returns(close_sun: pd.DataFrame) -> pd.DataFrame:
    """Close-to-close return of the week that ends at each Sunday close."""
    return close_sun / close_sun.shift(1) - 1.0


def estimation_target(ret: pd.DataFrame, members_prev: pd.DataFrame, trunc=TRUNC) -> pd.DataFrame:
    """Returns of the members of the previous Sunday, truncated at the cross-sectional percentiles and demeaned."""
    m = members_prev.reindex(index=ret.index, columns=ret.columns, fill_value=False).fillna(False).astype(bool)
    r = ret.where(m)
    lo = r.quantile(trunc[0], axis=1)
    hi = r.quantile(trunc[1], axis=1)
    r = r.clip(lower=lo, upper=hi, axis=0)
    return r.sub(r.mean(axis=1), axis=0)


def weekly_slopes(target: pd.DataFrame, z_prev: dict[str, pd.DataFrame], min_obs: int = MIN_OBS
                  ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Univariate cross-sectional OLS of each week's target on each indicator's rank at the previous Sunday.
    Returns (alpha, beta), week x indicator; NaN when fewer than `min_obs` members have both."""
    alpha = pd.DataFrame(np.nan, index=target.index, columns=list(z_prev))
    beta = alpha.copy()
    y_all = target.to_numpy(dtype=float)
    for j, zj in z_prev.items():
        x_all = zj.reindex(index=target.index, columns=target.columns).to_numpy(dtype=float)
        for t in range(len(target.index)):
            y, x = y_all[t], x_all[t]
            ok = np.isfinite(y) & np.isfinite(x)
            if ok.sum() < min_obs:
                continue
            xo, yo = x[ok], y[ok]
            xm, ym = xo.mean(), yo.mean()
            vx = ((xo - xm) ** 2).sum()
            if vx <= 0:
                continue
            b = ((xo - xm) * (yo - ym)).sum() / vx
            beta.iat[t, beta.columns.get_loc(j)] = b
            alpha.iat[t, alpha.columns.get_loc(j)] = ym - b * xm
    return alpha, beta


# ------------------------------------------------------------------ elastic net with a sign restriction
def enet_nonneg(G: np.ndarray, c: np.ndarray, lam: float, alpha: float = ALPHA) -> np.ndarray:
    """Exact minimiser of (1/2n)|y - X theta|^2 + lam (alpha |theta|_1 + (1 - alpha)/2 |theta|^2) subject to
    theta >= 0, given G = X'X/n and c = X'y/n. With theta >= 0 the L1 norm is linear, so the problem is
    min 1/2 theta'(G + mu I) theta - (c - lam alpha)'theta with mu = lam (1 - alpha) > 0: a non-negative least
    squares problem |R theta - d|^2 with R'R = G + mu I and R'd = c - lam alpha, solved by the Lawson-Hanson
    active-set method (finite and exact, also for identical columns, which get equal coefficients)."""
    p = len(c)
    L = np.linalg.cholesky(G + lam * (1.0 - alpha) * np.eye(p))      # L L' = G + mu I, R = L'
    d = np.linalg.solve(L, c - lam * alpha)
    th, _ = nnls(L.T, d)
    return th


def enet_select(F: np.ndarray, y: np.ndarray, alpha: float = ALPHA, n_lambda: int = N_LAMBDA,
                ratio: float = LAMBDA_RATIO) -> np.ndarray:
    """Indices of the forecasts selected by the non-negative elastic net at the penalty with the lowest corrected
    AIC, n ln(RSS/n) + 2k + 2k(k + 1)/(n - k - 1) with k = coefficients above zero, over a path of `n_lambda`
    penalties from the smallest that keeps every coefficient at zero down to `ratio` times it. The empty model
    (k = 0) is a candidate, so the selection can be empty. Forecasts and returns are centred and scaled to unit
    variance (1/n), as glmnet does for a gaussian response, which makes the selection independent of their units."""
    ok = np.isfinite(y) & np.isfinite(F).all(axis=1)
    F, y = F[ok], y[ok]
    n = len(y)
    if n < 10 or not y.std() > 0:
        return np.array([], dtype=int)
    sd = F.std(axis=0)
    use = np.flatnonzero(sd > 0)
    if not len(use):
        return np.array([], dtype=int)
    X = (F[:, use] - F[:, use].mean(axis=0)) / sd[use]
    yc = (y - y.mean()) / y.std()
    G, c = X.T @ X / n, X.T @ yc / n
    best, best_aicc = np.array([], dtype=int), 0.0                   # null model: RSS/n = 1, ln 1 = 0
    lam_max = c.max() / alpha
    if not lam_max > 0:
        return best
    for lam in np.geomspace(lam_max, lam_max * ratio, n_lambda):
        th = enet_nonneg(G, c, lam, alpha)
        k = int((th > 0).sum())
        if k == 0 or n - k - 1 <= 0:
            continue
        rss_n = 1.0 - 2.0 * c @ th + th @ G @ th
        aicc = n * np.log(max(rss_n, 1e-300)) + 2 * k + 2 * k * (k + 1) / (n - k - 1)
        if aicc < best_aicc:
            best_aicc, best = aicc, use[th > 0]
    return np.sort(best)


# ------------------------------------------------------------------ CTREND
def ctrend_forecasts(z: dict[str, pd.DataFrame], target: pd.DataFrame, window: int = WINDOW,
                     min_obs: int = MIN_OBS, from_week=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(forecast, selected): week x contract CTREND forecasts and week x indicator selection flags.

    `z` holds the scaled ranks (week x contract, members only) and `target` the estimation returns of the week
    ending at each Sunday for the members of the previous Sunday. The forecast at t uses the `window` regressions
    of weeks t - window + 1 .. t (all of them must exist) and nothing after the close of t. Weeks before
    `from_week` are skipped (no forecast)."""
    if len(target.index) > 1 and not ((target.index[1:] - target.index[:-1]) == pd.Timedelta(days=7)).all():
        raise ValueError("ctrend_forecasts needs consecutive weekly rows")
    names = list(z)
    weeks = target.index
    z_prev = {j: zj.reindex(index=weeks).shift(1) for j, zj in z.items()}
    alpha, beta = weekly_slopes(target, z_prev, min_obs)
    Zp = np.stack([z_prev[j].reindex(columns=target.columns).to_numpy(dtype=float) for j in names])   # j, t, i
    Zt = np.stack([z[j].reindex(index=weeks, columns=target.columns).to_numpy(dtype=float) for j in names])
    Y = target.to_numpy(dtype=float)
    fc = pd.DataFrame(np.nan, index=weeks, columns=target.columns)
    sel = pd.DataFrame(False, index=weeks, columns=names)
    A, B = alpha.to_numpy(), beta.to_numpy()
    first = window - 1 if from_week is None else max(window - 1, int(weeks.searchsorted(pd.Timestamp(from_week))))
    for t in range(first, len(weeks)):
        w = slice(t - window + 1, t + 1)
        if not np.isfinite(B[w]).all():
            continue
        a_bar, b_bar = A[w].mean(axis=0), B[w].mean(axis=0)                 # per indicator
        # fitted forecasts of the window: rows (s, i) with a target and a previous-Sunday rank
        Fw = a_bar[:, None, None] + b_bar[:, None, None] * Zp[:, w, :]      # j, s, i
        yw = Y[w]
        rows = np.isfinite(yw) & np.isfinite(Fw).all(axis=0)
        if rows.sum() < 10:
            continue
        F = Fw[:, rows].T                                                   # n x p
        chosen = enet_select(F, yw[rows])
        if not len(chosen):
            continue
        sel.iloc[t, chosen] = True
        ft = a_bar[chosen, None] + b_bar[chosen, None] * Zt[chosen, t, :]    # selected j x i
        fc.iloc[t] = np.where(np.isfinite(ft).all(axis=0), ft.mean(axis=0), np.nan)
    return fc, sel


def legs(forecast: pd.DataFrame, members: pd.DataFrame, daily_index: pd.DatetimeIndex, q: float = Q
         ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(long, short) day x contract membership: percentile rank of CTREND among the members with a forecast above
    1 - q (long) and at most q (short), decided at each Sunday close and kept until the next one."""
    m = members.reindex(index=forecast.index, columns=forecast.columns, fill_value=False).fillna(False).astype(bool)
    pct = forecast.where(m).rank(axis=1, method="average", pct=True)
    lo = (pct > 1.0 - q).reindex(daily_index, fill_value=False)
    sh = (pct <= q).reindex(daily_index, fill_value=False)
    return supply._weekly(lo.astype(bool)), supply._weekly(sh.astype(bool))


def weights(long_: pd.DataFrame, short: pd.DataFrame, close: pd.DataFrame, leg: float = LEG,
            min_names: int = MIN_NAMES) -> pd.DataFrame:
    """+leg in equal weights over the long names and -leg over the short names; both legs need `min_names`
    names with a bar (`dilution.leg_weights`, whose first argument is the short side)."""
    return dilution.leg_weights(short, long_, close, leg, min_names)
