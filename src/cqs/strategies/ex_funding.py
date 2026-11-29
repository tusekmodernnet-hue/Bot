"""Round 17 (research/preregistration.md, "Runda 17"): the price move in the seconds after a funding settlement.

R17A  At the settlements where R16A with h = 1 minute takes the side receiving the funding (|previous rate| >= X/2,
      |rate predicted from the premium index known at T - 1 min| >= X, same sign), take the paying side d seconds
      after the settlement, when no funding is due on it any more, and close it 60 seconds after the settlement.
      Round 16 found the receiving side's price falling in the minute after the settlement by about the rate paid
      (from the first trade of the settlement minute to the first trade of the next one). This round tests whether
      the move is still there d seconds after the settlement, with fills at the bid or the ask.

Fills come from the aggregated trades of the Binance archive. A market sell fills at the price of the first trade at
or after the order time whose aggressor sold (the buyer was the maker: the bid), a market buy at the first trade
whose aggressor bought (the ask). Taker fee and slippage of the cost model are charged on both legs. No funding is
paid or received: the position opens after the settlement and closes long before the next one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cqs.strategies import funding_capture as FC

DECISION_H = 1                                    # minutes before T: R16A's decision (premium known at T - 1 min)
ENTRY_WINDOW = pd.Timedelta(seconds=30)           # no fill this long after T + d: no trade
EXIT_AFTER = pd.Timedelta(seconds=60)
EXIT_WINDOW = pd.Timedelta(seconds=60)            # no closing fill in [T + 60 s, T + 120 s]: forced exit
PRE = pd.Timedelta(seconds=120)                   # stored window: [T - 2 min, T + 10 min]
POST = pd.Timedelta(minutes=10)


def events(cands: pd.DataFrame, premium: dict, x: float) -> tuple[pd.DataFrame, dict]:
    """R16A's trades at h = 1 minute with the side reversed: the side that pays the funding."""
    t, skipped = FC.decide(cands, premium, x, DECISION_H)
    t = t.assign(side=-t["side"]).drop(columns=["entry_time"])
    return t.reset_index(drop=True), skipped


def windows(ev: pd.DataFrame) -> dict:
    """symbol -> list of (anchor T, start, end) trade windows the simulation and its diagnostics read."""
    out: dict = {}
    for e in ev.itertuples(index=False):
        out.setdefault(e.symbol, set()).add((e.T, e.T - PRE, e.T + POST))
    return {s: sorted(w) for s, w in out.items()}


def by_anchor(df: pd.DataFrame) -> dict:
    """Window trades of one symbol (columns anchor, trade_time, price, buyer_maker) keyed by the window's anchor."""
    if df is None or df.empty:
        return {}
    return {pd.Timestamp(a).as_unit("ns"): g.sort_values("trade_time", kind="stable") for a, g in df.groupby("anchor")}


def _fill(tr: pd.DataFrame, t0, t1, sell: bool):
    """First trade in [t0, t1] on the side a market order would hit: a sell takes the bid (buyer was the maker)."""
    s = tr[(tr["trade_time"] >= t0) & (tr["trade_time"] <= t1) & (tr["buyer_maker"] == sell)]
    return (s["trade_time"].iloc[0], float(s["price"].iloc[0])) if len(s) else (None, None)


def simulate(ev: pd.DataFrame, trades: dict, costs, d_seconds: float) -> tuple[pd.DataFrame, dict]:
    """P&L of each event as a fraction of the entry notional. `trades`: symbol -> {anchor: window trades} (see
    `by_anchor`). Entry at T + d (first fill within 30 s, else no trade), exit at T + 60 s (first fill within 60 s,
    else forced at the last stored trade at the forced cost rate). Diagnostics per trade: the last trade before T,
    the first trade at or after T and its delay."""
    d = pd.Timedelta(seconds=d_seconds)
    out, skipped = [], {"no_trades": 0, "no_entry_fill": 0}
    for e in ev.itertuples(index=False):
        tr = trades.get(e.symbol, {}).get(pd.Timestamp(e.T).as_unit("ns"))
        if tr is None or tr.empty:
            skipped["no_trades"] += 1
            continue
        s = float(e.side)
        t0, p0 = _fill(tr, e.T + d, e.T + d + ENTRY_WINDOW, sell=s < 0)
        if t0 is None:
            skipped["no_entry_fill"] += 1
            continue
        t1, p1 = _fill(tr, e.T + EXIT_AFTER, e.T + EXIT_AFTER + EXIT_WINDOW, sell=s > 0)
        forced = t1 is None
        if forced:
            after = tr[tr["trade_time"] > t0]
            t1, p1 = (after["trade_time"].iloc[-1], float(after["price"].iloc[-1])) if len(after) else (t0, p0)
        before = tr[tr["trade_time"] < e.T]
        first = tr[tr["trade_time"] >= e.T]
        c_in = costs.rate(e.symbol)
        c_out = costs.forced_rate() if forced else costs.rate(e.symbol)
        cost = c_in + c_out * p1 / p0
        out.append({"symbol": e.symbol, "T": e.T, "entry": t0, "exit": t1, "side": s, "rate": e.rate,
                    "predicted": e.predicted, "interval_h": e.interval_h, "forced": forced, "p_entry": p0,
                    "p_exit": p1, "p_before": float(before["price"].iloc[-1]) if len(before) else np.nan,
                    "p_first": float(first["price"].iloc[0]) if len(first) else np.nan,
                    "first_delay_s": float((first["trade_time"].iloc[0] - e.T) / pd.Timedelta(seconds=1))
                    if len(first) else np.nan,
                    "price": s * (p1 / p0 - 1.0), "cost": cost, "r": s * (p1 / p0 - 1.0) - cost})
    cols = ["symbol", "T", "entry", "exit", "side", "rate", "predicted", "interval_h", "forced", "p_entry", "p_exit",
            "p_before", "p_first", "first_delay_s", "price", "cost", "r"]
    return pd.DataFrame(out, columns=cols), skipped
