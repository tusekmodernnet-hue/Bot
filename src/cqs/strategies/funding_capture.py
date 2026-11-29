"""Round 16 (research/preregistration.md, "Runda 16"): capturing the funding payment around the settlement.

R16A  For each settlement of a USDT-M perpetual whose previous rate (settled 1, 2, 4 or 8 hours earlier) was at least
      X/2 in absolute value, the rate predicted from the premium index known h minutes before the settlement decides:
      when |predicted| >= X with the sign of the previous rate, the side that receives the funding (long when the
      rate is negative) is taken at the open of the 1-minute bar h minutes before the settlement and closed at the
      open of the bar one minute after it. 0.1 of equity per trade, at most 1.0 in total at one settlement time.

Prices are 1-minute trade bars of the Binance archive. The premium index is an exchange series and carries the
5-minute delay of exchange metrics. P&L of a trade, as a fraction of its entry notional: price change + funding
(the settled rate on the notional at the settlement) - costs of both legs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cqs import config

PER_TRADE = 0.1
GROSS_CAP = 1.0
MIN_QUOTE_VOLUME = 20e6
INTERVALS_H = (1, 2, 4, 8)
H_MAX = pd.Timedelta(minutes=30)          # the earliest decision in the grid: liquidity day and data windows
EXIT_AFTER = pd.Timedelta(minutes=1)
EXIT_WINDOW = pd.Timedelta(minutes=60)    # no bar this long after the planned exit = forced exit
CLAMP = 0.0005
INTEREST_8H = 0.0001
MIN_SAMPLES = 10
MARGIN = 0.5                              # margin as a fraction of the notional, for the T-bill measure
MINUTE = pd.Timedelta(minutes=1)


def candidates(funding: dict, x_prev: float, end) -> pd.DataFrame:
    """Settlements T whose previous settlement (t_prev, 1, 2, 4 or 8 hours earlier) had |rate| >= x_prev, T < end.
    `funding`: symbol -> frame with funding_time and rate."""
    rows = []
    for sym, f in funding.items():
        f = f.sort_values("funding_time")
        t, r = f["funding_time"], f["rate"].astype(float)
        prev, tp = r.shift(1), t.shift(1)
        gap = (t - tp) / pd.Timedelta(hours=1)
        m = (prev.abs() >= x_prev) & gap.isin(INTERVALS_H) & (t < end)
        rows.append(pd.DataFrame({"symbol": sym, "T": t[m].to_numpy(), "t_prev": tp[m].to_numpy(),
                                  "rate": r[m].to_numpy(), "prev_rate": prev[m].to_numpy(),
                                  "interval_h": gap[m].to_numpy()}))
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["symbol", "T", "t_prev", "rate", "prev_rate", "interval_h"])
    for c in ("T", "t_prev"):
        out[c] = pd.to_datetime(out[c], utc=True)
    return out.sort_values(["T", "symbol"]).reset_index(drop=True)


def liquidity_day(T) -> pd.DatetimeIndex:
    """Last complete UTC day before the earliest decision (T - H_MAX). Settlements fall on whole hours, so the
    decisions at T - 30 min and T - 1 min share it."""
    return pd.DatetimeIndex(T - H_MAX).floor("1D") - pd.Timedelta(days=1)


def liquid(cands: pd.DataFrame, quote_volume: dict, minimum: float = MIN_QUOTE_VOLUME) -> pd.DataFrame:
    """Keep candidates whose contract traded at least `minimum` USDT on the liquidity day (daily quote volume)."""
    qv = np.full(len(cands), np.nan)
    for sym, idx in cands.groupby("symbol").groups.items():
        q = quote_volume.get(sym)
        if q is not None:
            qv[np.asarray(idx)] = q.reindex(liquidity_day(cands.loc[idx, "T"])).to_numpy()
    out = cands.assign(quote_volume=qv)
    return out[out["quote_volume"] >= minimum].reset_index(drop=True)


def data_days(cands: pd.DataFrame, delay: pd.Timedelta = config.METRICS_DELAY) -> dict:
    """UTC days of 1-minute data each symbol needs: trade bars from T - H_MAX to the end of the exit window, premium
    bars from the previous settlement to the last bar the latest decision can see."""
    price, premium = {}, {}
    for row in cands.itertuples(index=False):
        lo, hi = row.T - H_MAX, row.T + EXIT_AFTER + EXIT_WINDOW
        price.setdefault(row.symbol, set()).update(pd.date_range(lo.floor("1D"), hi.floor("1D"), freq="1D"))
        last = row.T - MINUTE - delay - MINUTE
        premium.setdefault(row.symbol, set()).update(pd.date_range(row.t_prev.floor("1D"), last.floor("1D"), freq="1D"))
    return {"klines": price, "premiumIndexKlines": premium}


def predicted_rate(premium_close: pd.Series, t_prev, tau, interval_h: float,
                   delay: pd.Timedelta = config.METRICS_DELAY) -> float:
    """Funding rate implied by the premium index known at `tau`: closes of the 1-minute bars opened from `t_prev` whose
    close + delay <= tau, averaged with weights rising linearly through the period (Binance's average premium index:
    1, 2, ..., n on a complete minute series; a bar's weight is its minute's position, so a gap does not shift the
    weights of the later bars), then P + clamp(I - P, -0.05%, 0.05%) with I = 0.01% per 8 hours. NaN with fewer than
    MIN_SAMPLES bars."""
    t0 = pd.Timestamp(t_prev).floor("1min")
    last_open = tau - delay - MINUTE
    p = premium_close.loc[t0:last_open].dropna()
    if len(p) < MIN_SAMPLES:
        return float("nan")
    w = ((p.index - t0) / MINUTE).to_numpy(dtype=float) + 1.0
    P = float(np.dot(w, p.to_numpy()) / w.sum())
    interest = INTEREST_8H * interval_h / 8.0
    return P + min(max(interest - P, -CLAMP), CLAMP)


def decide(cands: pd.DataFrame, premium: dict, x: float, h_minutes: int) -> tuple[pd.DataFrame, dict]:
    """Trades of variant (x, h): |previous rate| >= x/2 and |predicted rate at T - h| >= x with the same sign.
    Returns the trades and counts of candidates without enough premium data."""
    h = pd.Timedelta(minutes=h_minutes)
    rows, no_premium = [], 0
    for row in cands.itertuples(index=False):
        if abs(row.prev_rate) < x / 2:
            continue
        prem = premium.get(row.symbol)
        T = row.T.floor("1min")
        fp = predicted_rate(prem, row.t_prev, T - h, row.interval_h) if prem is not None else float("nan")
        if np.isnan(fp):
            no_premium += 1
            continue
        if abs(fp) >= x and np.sign(fp) == np.sign(row.prev_rate):
            rows.append({"symbol": row.symbol, "T": T, "entry_time": T - h, "side": -float(np.sign(fp)),
                         "predicted": fp, "rate": row.rate, "prev_rate": row.prev_rate, "interval_h": row.interval_h})
    cols = ["symbol", "T", "entry_time", "side", "predicted", "rate", "prev_rate", "interval_h"]
    return pd.DataFrame(rows, columns=cols), {"without_premium": no_premium}


def _first_open(b: pd.DataFrame, lo, hi):
    s = b.loc[lo:hi]
    s = s[s["open"].notna()]
    return (s.index[0], float(s["open"].iloc[0])) if len(s) else (None, None)


def simulate(trades: pd.DataFrame, bars: dict, costs) -> pd.DataFrame:
    """P&L of each trade as a fraction of its entry notional. Entry: open of the first bar opened in
    [entry_time, T - 1 min] (none: the trade is skipped). Settlement price: open of the bar at T, else the last close
    before it. Exit: open of the first bar opened in [T + 1 min, T + 61 min]; none: forced exit at the next stored bar's
    open, or the last stored close, at the forced cost rate. Funding: -side x rate x notional at the settlement."""
    out = []
    for tr in trades.itertuples(index=False):
        b = bars.get(tr.symbol)
        if b is None:
            continue
        t0, p0 = _first_open(b, tr.entry_time, tr.T - MINUTE)
        if t0 is None:
            continue
        at = b.loc[tr.T:tr.T]
        before = b.loc[t0:tr.T - MINUTE, "close"].dropna()
        pT = float(at["open"].iloc[0]) if len(at) and pd.notna(at["open"].iloc[0]) else \
            (float(before.iloc[-1]) if len(before) else p0)
        t1, p1 = _first_open(b, tr.T + EXIT_AFTER, tr.T + EXIT_AFTER + EXIT_WINDOW)
        forced = t1 is None
        if forced:
            t1, p1 = _first_open(b, tr.T + EXIT_AFTER + EXIT_WINDOW, None)
            if t1 is None:
                last = b.loc[tr.T:, "close"].dropna()
                t1, p1 = (last.index[-1], float(last.iloc[-1])) if len(last) else (tr.T, pT)
        s = tr.side
        price_pre = s * (pT / p0 - 1.0)
        price_post = s * (p1 - pT) / p0
        funding = -s * tr.rate * pT / p0
        c_in = costs.rate(tr.symbol)
        c_out = costs.forced_rate() if forced else costs.rate(tr.symbol)
        cost = c_in + c_out * p1 / p0
        out.append({"symbol": tr.symbol, "T": tr.T, "entry": t0, "exit": t1, "side": s, "rate": tr.rate,
                    "predicted": tr.predicted, "interval_h": tr.interval_h, "forced": forced,
                    "price_pre": price_pre, "price_post": price_post, "funding": funding, "cost": cost,
                    "r": price_pre + price_post + funding - cost})
    cols = ["symbol", "T", "entry", "exit", "side", "rate", "predicted", "interval_h", "forced", "price_pre",
            "price_post", "funding", "cost", "r"]
    return pd.DataFrame(out, columns=cols)


def sized(pnl: pd.DataFrame, per_trade: float = PER_TRADE, cap: float = GROSS_CAP) -> pd.Series:
    """Weight of each trade: per_trade, scaled down so that trades sharing a settlement time sum to at most cap."""
    n = pnl.groupby("T")["r"].transform("size")
    return np.minimum(per_trade, cap / n)


def daily(pnl: pd.DataFrame, index: pd.DatetimeIndex, rf: pd.Series, per_trade: float = PER_TRADE,
          cap: float = GROSS_CAP) -> tuple[pd.Series, pd.Series]:
    """Daily return (sum of weight x trade return, by the settlement's UTC day) and the T-bill yield forgone on the
    margin (MARGIN x weight for the minutes held)."""
    if pnl.empty:
        z = pd.Series(0.0, index=index)
        return z, z
    w = sized(pnl, per_trade, cap)
    day = pnl["T"].dt.floor("1D")
    ret = (w * pnl["r"]).groupby(day).sum().reindex(index, fill_value=0.0)
    held = (pnl["exit"] - pnl["entry"]) / pd.Timedelta(days=1)
    r = rf.reindex(index).ffill().fillna(0.0)
    tied = (MARGIN * w * held).groupby(day).sum().reindex(index, fill_value=0.0)
    return ret, tied * r / 365.0
