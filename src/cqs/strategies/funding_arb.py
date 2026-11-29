"""Round 20 (research/preregistration.md, "Runda 20"): the funding spread between a Binance USDT-M perpetual and the
OKX USDT swap of the same alt token.

R20A  A pair is an OKX USDT swap contract and the Binance USDT perpetual of its token (token + USDT, or the same with
      a 1000, 1000000 or 1M prefix; the first match in that order), BTC, ETH and stablecoins excluded. D = Binance
      funding - OKX funding first known at each daily close (the sum of each venue's settlements first known then,
      5-minute delay), so D is a rate per day. The excess of a side over the T-bill yield on its margin is
      D - rf / 365 for short Binance / long OKX (state +1) and -D - rf / 365 for the reverse (state -1).
      - A flat pair enters when one side's excess is above M = 0.1% a day on each of the last 3 days (M is the
        default min_funding_rate_profitability of Hummingbot's scripts/v2_funding_rate_arb.py) and the pair is
        eligible: both legs traded on each of the last 30 days, a 30-day mean quote volume of at least 20M USDT on
        Binance and 6M USDT on OKX, and a median absolute log price ratio (OKX x factor / Binance) over the last 30
        days of at most 2%.
      - A held pair exits when the mean excess of its side over the last 3 days is below M / 2 (round 15's exit),
        undefined (a day without a known rate), or when a leg has no bar. A pair that exits may enter the other side
        at the same close, which is a switch.
      - 0.1 of equity per leg, at most 10 pairs; new entries go by the larger 3-day mean excess, then by name; a held
        pair is never displaced.
Funding at a daily bar open: a settlement less than a minute after the open goes to the position before or after
that open's rebalance, whichever pays more (venues apply funding within seconds to a minute of its time, round 17).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cqs.data import okx
from cqs.strategies import funding_spread as FS
from cqs.strategies import okx_listings

M = 0.001                              # per day: Hummingbot v2_funding_rate_arb.py, min_funding_rate_profitability
EXIT = M / 2                           # round 15: exit below half of the entry margin
RUN = 3                                # days in a row above M to enter; window of the exit mean
PER_LEG = 0.10
MAX_PAIRS = 10                         # gross notional at most 2.0, margin (50%) at most the equity
MIN_BINANCE_QV = 20e6                  # R9A's volume threshold
MIN_OKX_QV = okx_listings.MIN_QUOTE_VOLUME   # 6M, R19's OKX equivalent
LIQ_DAYS = 30
MAX_LOG_DEV = 0.02
FIRST_SIGNAL_DAY = okx_listings.EVENTS_FROM  # 2022-01-17, the first full UTC day of OKX funding after the files' gap
EXCLUDED = okx_listings.STABLE | {"BTC", "ETH"}
FACTOR = {"": 1.0, "1000": 1e3, "1000000": 1e6, "1M": 1e6}
BOUNDARY = pd.Timedelta(minutes=1)


def pairs(okx_contracts, binance_symbols) -> pd.DataFrame:
    """One row per OKX USDT swap contract whose token has a Binance USDT perpetual, indexed by the OKX contract:
    the Binance symbol (the first match in the order of okx_listings.PREFIXES), its price factor (a Binance price is
    factor x the OKX price) and the token. Excluded tokens have no row."""
    bset = set(binance_symbols)
    rows = []
    for c in sorted(okx_contracts):
        tok = okx.token(c)
        if tok in EXCLUDED:
            continue
        for p in okx_listings.PREFIXES:
            if f"{p}{tok}USDT" in bset:
                rows.append((c, f"{p}{tok}USDT", FACTOR[p], tok))
                break
    return pd.DataFrame(rows, columns=["okx", "binance", "factor", "token"]).set_index("okx", drop=False)


def eligible(o_close: pd.Series, b_close: pd.Series, o_qv: pd.Series, b_qv: pd.Series, factor: float) -> pd.Series:
    """Entry eligibility known at each close: both legs have a bar on each of the last LIQ_DAYS days, their mean
    quote volumes pass the thresholds and the median absolute log price ratio is at most MAX_LOG_DEV."""
    roll = dict(window=LIQ_DAYS, min_periods=LIQ_DAYS)
    both = o_close.notna() & b_close.notna()
    full = both.astype(float).rolling(**roll).sum() >= LIQ_DAYS
    liq = (b_qv.rolling(**roll).mean() >= MIN_BINANCE_QV) & (o_qv.rolling(**roll).mean() >= MIN_OKX_QV)
    dev = np.log(o_close * factor / b_close).abs().rolling(**roll).median()
    return both & full & liq & (dev <= MAX_LOG_DEV)


def daily_spread(b_rates: pd.Series, o_rates: pd.Series, index: pd.DatetimeIndex,
                 first_day: pd.Timestamp = FIRST_SIGNAL_DAY) -> pd.Series:
    """Binance minus OKX funding first known at each daily close (rate per day); NaN before `first_day` and on a day
    without a known rate of either venue."""
    d = FS.daily_known(b_rates, index) - FS.daily_known(o_rates, index)
    return d.where(d.index >= first_day)


def excess(spread: pd.DataFrame, rf: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Excess of each side over the T-bill yield per day (rf: decimal yield a year, indexed by the usable day)."""
    r = rf.reindex(spread.index, method="ffill").fillna(0.0) / 365.0
    return spread.sub(r, axis=0), (-spread).sub(r, axis=0)


def decide(up: pd.DataFrame, dn: pd.DataFrame, ok: pd.DataFrame, live: pd.DataFrame, m: float = M, run: int = RUN,
           max_pairs: int = MAX_PAIRS) -> pd.DataFrame:
    """State of each pair (column) decided at each close: +1 short Binance / long OKX, -1 the reverse, 0 flat.
    up / dn: excess of each side (NaN = unknown); ok: entry eligibility; live: both legs have a bar."""
    U, D = up.to_numpy(float), dn.to_numpy(float)
    trig_u = (up > m).astype(float).rolling(run, min_periods=run).sum().to_numpy() == run
    trig_d = (dn > m).astype(float).rolling(run, min_periods=run).sum().to_numpy() == run
    mean_u = pd.DataFrame(U).rolling(run, min_periods=run).mean().to_numpy()
    mean_d = pd.DataFrame(D).rolling(run, min_periods=run).mean().to_numpy()
    OK = ok.reindex_like(up).astype("boolean").fillna(False).to_numpy(bool)
    LV = live.reindex_like(up).astype("boolean").fillna(False).to_numpy(bool)
    names = list(up.columns)
    state = np.zeros(len(names), dtype=int)
    out = np.zeros(U.shape, dtype=int)
    for i in range(len(up.index)):
        for j in np.flatnonzero(state):
            mu = mean_u[i, j] if state[j] == 1 else mean_d[i, j]
            if not LV[i, j] or not np.isfinite(mu) or mu < m / 2:
                state[j] = 0
        free = max_pairs - int(np.count_nonzero(state))
        if free > 0:
            cand = []
            for j in np.flatnonzero((state == 0) & OK[i] & LV[i]):
                if trig_u[i, j]:
                    cand.append((-mean_u[i, j], names[j], j, 1))
                elif trig_d[i, j]:
                    cand.append((-mean_d[i, j], names[j], j, -1))
            for _, _, j, s in sorted(cand)[:free]:
                state[j] = s
        out[i] = state
    return pd.DataFrame(out, index=up.index, columns=up.columns)


def weights(state: pd.DataFrame, prs: pd.DataFrame, columns, per_leg: float = PER_LEG) -> pd.DataFrame:
    """Binance leg -per_leg x state, OKX leg +per_leg x state (two OKX lives of one token never overlap in time)."""
    W = pd.DataFrame(0.0, index=state.index, columns=list(columns))
    for pid, row in prs.iterrows():
        if pid in state.columns:
            s = state[pid].astype(float)
            W[row["binance"]] -= per_leg * s
            W[row["okx"]] += per_leg * s
    return W


def charged_funding(settlements: pd.DataFrame, W: pd.DataFrame, boundary: pd.Timedelta = BOUNDARY) -> pd.DataFrame:
    """Settlement time x asset frame for the engine (which charges a settlement at time T to the position held just
    before the first bar open at or after T). `settlements`: columns asset, funding_time, rate. A settlement less
    than `boundary` after a daily bar open is stamped at that open (the position before the rebalance pays) or one
    second after it (the position after the rebalance pays), whichever pays more; W.iloc[k] is the target decided at
    close k and held during bar k + 1. Other settlements keep their time. Assets outside W are dropped."""
    s = settlements[settlements["asset"].isin(W.columns)].reset_index(drop=True)
    t = s["funding_time"]
    day = t.dt.floor("D")
    at_open = ((t - day) < boundary).to_numpy()
    i = W.index.get_indexer(day)
    j = W.columns.get_indexer(s["asset"])
    Wv = np.vstack([np.zeros((2, W.shape[1])), W.to_numpy(float)])      # row k + 2 = W.iloc[k]; rows 0, 1 flat
    use = at_open & (i >= 0)
    old = np.where(use, Wv[np.clip(i, 0, None), j], 0.0)                  # W.iloc[i - 2]: held during bar i - 1
    new = np.where(use, Wv[np.clip(i, 0, None) + 1, j], 0.0)              # W.iloc[i - 1]: held during bar i
    rate = s["rate"].to_numpy(float)
    after = use & (new * rate > old * rate)
    stamp = t.where(~use, day + pd.to_timedelta(np.where(after, 1, 0), unit="s"))
    return s.assign(t=stamp).groupby(["t", "asset"])["rate"].sum().unstack("asset").sort_index()


def venue_stress(positions: pd.DataFrame, O: pd.DataFrame, H: pd.DataFrame, L: pd.DataFrame, C: pd.DataFrame,
                 venues: dict[str, list[str]], equity: pd.Series) -> dict:
    """Upper bound of each venue's intraday loss as a share of its capital (half of the equity at the previous
    close): the notional held during each bar valued at the open, shorts at the bar's high, longs at its low."""
    out = {}
    cap = 0.5 * equity.shift(1).fillna(equity.iloc[0])
    for v, cols in venues.items():
        p = positions[cols]
        o, h, lo, c = (x.reindex(index=p.index, columns=cols) for x in (O, H, L, C))
        n_open = (p * o / c).fillna(0.0)
        up = (h / o - 1.0).clip(lower=0.0).fillna(0.0)
        dn = (1.0 - lo / o).clip(lower=0.0).fillna(0.0)
        loss = (n_open.abs() * up).where(n_open < 0, 0.0) + (n_open.abs() * dn).where(n_open > 0, 0.0)
        share = loss.sum(axis=1) / cap
        out[v] = {"max": float(share.max()) if len(share) else 0.0,
                  "day": str(share.idxmax().date()) if len(share) and share.max() > 0 else None,
                  "p99": float(share.quantile(0.99)) if len(share) else 0.0}
    return out
