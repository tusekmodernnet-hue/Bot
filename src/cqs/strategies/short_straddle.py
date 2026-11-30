"""Round 25 (research/preregistration.md, "Runda 25"): sell the next-day at-the-money straddle on Deribit, daily.

R25A, per coin (BTC, ETH), every day: at 08:00 UTC sell one call and one put of the daily option that expires the
next day at 08:00, at the listed strike nearest to the perpetual's price at 08:00 (`cqs.data.deribit_options`).
The pair is held to expiry and settles on the Deribit delivery price. Nothing is hedged.

- Size: underlying notional of LEG x equity per coin, on the equity after the previous settlement:
  n = LEG * E / S_dec coins per leg.
- Fill: each leg sells at the first traded price from 08:00 to 08:59, TICKS ticks lower (the bid), converted to USD
  at the perpetual's open in that minute. If either leg has no trade in that hour, neither is sold that day.
- Fees: FEE_RATE of the underlying per option, at most FEE_CAP of the option's price; daily options pay no
  delivery fee. Costs x2 doubles the ticks and the fees.
- Return of day tau (the expiry day): P&L / E. Excess over T-bills: minus the yield on MARGIN x the gross
  underlying notional of both legs (as rounds 7-24), at most the equity.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cqs.data.deribit_options import tick

LEG = 0.25             # underlying notional of each straddle, as a fraction of equity, per coin
TICKS = 1              # each sale fills one tick below the first traded price
FEE_RATE = 0.0003      # Deribit options: 0.03% of the underlying per contract ...
FEE_CAP = 0.125        # ... never more than 12.5% of the option price
MARGIN = 0.5           # T-bill yield forgone on 50% of the gross underlying notional (rounds 7-24)
DAY = pd.Timedelta(days=1)


def fill_price(p: float, ticks: int = TICKS) -> float:
    """Coin price received for a sale: `ticks` ticks below the traded price (never below zero)."""
    if not np.isfinite(p):
        return np.nan
    return max(p - ticks * tick(p), 0.0)


def fee_usd(p_fill: float, s: float, mult: float = 1.0) -> float:
    """USD fee per coin of underlying for one option traded at coin price `p_fill` with the index at `s`."""
    return mult * min(FEE_RATE * s, FEE_CAP * p_fill * s)


def leg_usd(p: float, s: float, payoff: float, ticks: int, fee_mult: float) -> dict:
    """USD amounts per coin of underlying for one short option leg."""
    pf = fill_price(p, ticks)
    prem = pf * s
    fee = fee_usd(pf, s, fee_mult)
    return {"premium": prem, "fee": fee, "payoff": payoff, "pnl": prem - fee - payoff}


def traded(row) -> bool:
    return (bool(row["listed"]) and pd.notna(row["call_minute"]) and pd.notna(row["put_minute"])
            and np.isfinite(row["s_call"]) and np.isfinite(row["s_put"]) and np.isfinite(row["s_dec"])
            and row["s_dec"] > 0)


def straddle(row, delivery: float, ticks: int = TICKS, fee_mult: float = 1.0) -> dict:
    """USD P&L per coin of underlying of the short straddle in `row` settled at `delivery`."""
    k = float(row["strike"])
    c = leg_usd(float(row["call_price"]), float(row["s_call"]), max(delivery - k, 0.0), ticks, fee_mult)
    p = leg_usd(float(row["put_price"]), float(row["s_put"]), max(k - delivery, 0.0), ticks, fee_mult)
    return {k_: c[k_] + p[k_] for k_ in ("premium", "fee", "payoff", "pnl")}


def simulate(rows: dict, delivery: dict, rf: pd.Series, days: pd.DatetimeIndex, leg: float = LEG,
             ticks: int = TICKS, fee_mult: float = 1.0, margin: float = MARGIN) -> pd.DataFrame:
    """Daily path over the expiry days `days` (UTC midnights).

    rows[coin]: DataFrame of `deribit_options.atm_row` rows indexed by entry day; delivery[coin]: delivery price
    indexed by delivery time (08:00); rf: annual T-bill yield usable on each day. Returns one row per day with the
    return, the T-bill charge, the excess return and each coin's contribution."""
    coins = list(rows)
    eq = 1.0
    out = []
    for tau in days:
        d = tau - DAY
        e0 = eq
        rec = {"day": tau, "equity_start": e0}
        pnl, gross = 0.0, 0.0
        r_f = float(rf.get(tau, np.nan)) if len(rf) else np.nan
        r_f = r_f if np.isfinite(r_f) else 0.0
        for c in coins:
            row = rows[c].loc[d] if d in rows[c].index else None
            rec[f"{c}_traded"] = False
            rec[f"{c}_contrib"] = 0.0
            for k_ in ("premium", "fee", "payoff"):
                rec[f"{c}_{k_}"] = 0.0
            if row is None or not traded(row):
                continue
            dp = delivery[c].get(tau + pd.Timedelta(hours=8), np.nan)
            if not np.isfinite(dp):
                raise RuntimeError(f"no delivery price for {c} at {tau.date()}")
            n = leg * e0 / float(row["s_dec"])
            x = straddle(row, float(dp), ticks, fee_mult)
            g = 2.0 * n * float(row["s_dec"])
            pnl += n * x["pnl"]
            gross += g
            rec[f"{c}_traded"] = True
            for k_ in ("premium", "fee", "payoff"):
                rec[f"{c}_{k_}"] = n * x[k_] / e0
            rec[f"{c}_contrib"] = n * x["pnl"] / e0 - min(1.0, margin * g / e0) * r_f / 365.0
        r = pnl / e0
        tied = min(1.0, margin * gross / e0)
        rec |= {"ret": r, "tied": tied, "tbill": tied * r_f / 365.0, "excess": r - tied * r_f / 365.0}
        eq = e0 * (1.0 + r)
        if eq <= 0:
            raise RuntimeError(f"equity wiped out on {tau.date()}")
        out.append(rec)
    return pd.DataFrame(out).set_index("day")


def implied_vol(premium_frac: float, hours: float) -> float:
    """Rough ATM implied vol from a straddle price as a fraction of the underlying: price ~ 0.7979 sigma sqrt(T)."""
    t = hours / (24.0 * 365.0)
    return premium_frac / (0.7979 * np.sqrt(t)) if t > 0 else np.nan
