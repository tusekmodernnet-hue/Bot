"""Round 26 (research/preregistration.md, "Runda 26"): the weekend calendar of Deribit daily options.

R26A, per coin (BTC, ETH): on Saturday at 08:00 UTC sell the at-the-money straddle of the daily option that expires
on Sunday at 08:00; on Sunday at 08:00 buy the at-the-money straddle that expires on Monday at 08:00. No position on
the other days. Strike choice, size, first-trade fills, fees and settlement follow round 25
(`cqs.strategies.short_straddle`); a purchase fills `ticks` ticks above the first traded price (the ask), a sale
`ticks` ticks below it (the bid).

- Size: n = LEG * E / S_dec coins per leg, on the equity after the previous settlement.
- Return of day tau (the expiry day): P&L / E. Excess over T-bills: the yield is charged on the capital tied, MARGIN
  x the gross underlying notional of a sold straddle (as round 25) and the premium paid for a bought one, at most
  the equity.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cqs.data.deribit_options import tick
from cqs.strategies import short_straddle as SS

SELL, BUY = -1, 1
SIDES = {5: SELL, 6: BUY}       # weekday of the entry day (Monday = 0) -> side
DAY = SS.DAY


def fill_price(p: float, side: int, ticks: int = SS.TICKS) -> float:
    """Coin price paid (side BUY) or received (side SELL) when the first trade printed at `p`."""
    if not np.isfinite(p):
        return np.nan
    if side == BUY:
        return p + ticks * tick(p)
    return max(p - ticks * tick(p), 0.0)


def straddle(row, delivery: float, side: int, ticks: int = SS.TICKS, fee_mult: float = 1.0) -> dict:
    """USD amounts per coin of underlying for the straddle in `row` settled at `delivery`: the premium at the fill
    price, the fees, the payoff |D - K| and the P&L of the given side."""
    k = float(row["strike"])
    prem = fee = 0.0
    for leg in ("call", "put"):
        pf = fill_price(float(row[f"{leg}_price"]), side, ticks)
        s = float(row[f"s_{leg}"])
        prem += pf * s
        fee += SS.fee_usd(pf, s, fee_mult)
    payoff = max(delivery - k, 0.0) + max(k - delivery, 0.0)
    pnl = (payoff - prem if side == BUY else prem - payoff) - fee
    return {"premium": prem, "fee": fee, "payoff": payoff, "pnl": pnl}


def simulate(rows: dict, delivery: dict, rf: pd.Series, days: pd.DatetimeIndex, sides: dict = SIDES,
             leg: float = SS.LEG, ticks: int = SS.TICKS, fee_mult: float = 1.0, margin: float = SS.MARGIN) -> pd.DataFrame:
    """Daily path over the expiry days `days` (UTC midnights), with zero return on days without a position.

    rows[coin]: round-25 style rows (`deribit_options.atm_row`) indexed by entry day; delivery[coin]: delivery price
    indexed by delivery time (08:00); rf: annual T-bill yield usable on each day. One row per day with each coin's
    side, premium, fee, payoff and contribution, and the portfolio return, capital tied, T-bill charge and excess."""
    coins = list(rows)
    eq = 1.0
    out = []
    for tau in days:
        d = tau - DAY
        side = sides.get(int(d.dayofweek))
        e0 = eq
        rec = {"day": tau, "equity_start": e0, "side": side or 0}
        pnl, tied = 0.0, 0.0
        r_f = float(rf.get(tau, np.nan)) if len(rf) else np.nan
        r_f = r_f if np.isfinite(r_f) else 0.0
        for c in coins:
            rec[f"{c}_traded"] = False
            rec[f"{c}_contrib"] = 0.0
            for k_ in ("premium", "fee", "payoff"):
                rec[f"{c}_{k_}"] = 0.0
            if side is None:
                continue
            row = rows[c].loc[d] if d in rows[c].index else None
            if row is None or not SS.traded(row):
                continue
            dp = delivery[c].get(tau + pd.Timedelta(hours=8), np.nan)
            if not np.isfinite(dp):
                raise RuntimeError(f"no delivery price for {c} at {tau.date()}")
            n = leg * e0 / float(row["s_dec"])
            x = straddle(row, float(dp), side, ticks, fee_mult)
            t_c = min(1.0, (margin * 2.0 * n * float(row["s_dec"]) if side == SELL else n * x["premium"]) / e0)
            pnl += n * x["pnl"]
            tied += t_c
            rec[f"{c}_traded"] = True
            for k_ in ("premium", "fee", "payoff"):
                rec[f"{c}_{k_}"] = n * x[k_] / e0
            rec[f"{c}_contrib"] = n * x["pnl"] / e0 - t_c * r_f / 365.0
        r = pnl / e0
        tied = min(1.0, tied)
        rec |= {"ret": r, "tied": tied, "tbill": tied * r_f / 365.0, "excess": r - tied * r_f / 365.0}
        eq = e0 * (1.0 + r)
        if eq <= 0:
            raise RuntimeError(f"equity wiped out on {tau.date()}")
        out.append(rec)
    return pd.DataFrame(out).set_index("day")
