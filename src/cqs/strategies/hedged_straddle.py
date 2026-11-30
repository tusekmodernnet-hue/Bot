"""Round 27 (research/preregistration.md, "Runda 27"): sell the at-the-money straddle of the Deribit monthly option and
hedge its delta every day with the perpetual.

R27A, per coin (BTC, ETH): every Friday at 08:00 UTC sell one call and one put of the monthly option (last Friday of a
month, 08:00 UTC) that expires at least 21 days later, at the listed strike nearest to the perpetual's price
(`cqs.data.deribit_options.build_monthly`). Fills (`fills_from_hours`): each leg sells `ticks` ticks below the opening
trade of its first hour with trades from 08:00 to 19:59 (FILL_HOURS hourly candles), converted to USD at the
perpetual's open of that hour; if either leg has no trade in those hours, nothing is sold that week. Option fees as in
round 25 (`short_straddle`). Each straddle is held to expiry and settles on the Deribit delivery price, |D - K|,
paying the delivery fee (DELIVERY_FEE of the underlying per leg in the money, at most DELIVERY_CAP of the leg's
value).

- Size: n = LEG x E / S coins per leg, on the equity at the start of the entry day.
- Marks: every day at 08:00 each leg is valued with Black-Scholes (no rates, the perpetual as the underlying) at the
  perpetual's close of the 07:00 hour and the leg's latest implied volatility: the one of its last hour with trades
  that ended by 08:00, from that hour's closing prices of the option and the perpetual. Until a leg trades again it
  keeps its previous volatility (first: the volatility of its fill).
- Hedge: every day at 08:00 the perpetual position is set to the sum of the open straddles' deltas at those
  volatilities (decided on the 07:00 hourly close, executed at the 08:00 open, cost from `CostModel`). A straddle
  sold that day joins the hedge the next day, because whether it is sold is known only by 19:59. The position pays
  or receives the hourly Deribit funding.
- Return of day d: the P&L from 08:00 of the day before to 08:00 of d, plus the sales and hedge trades at 08:00 of d,
  over the equity at the start. Excess over T-bills: the yield on MARGIN x the gross underlying notional of the
  straddles open during the day (as rounds 7-26), at most the equity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from cqs.backtest.costs import CostModel
from cqs.data import deribit_options as DO
from cqs.strategies import short_straddle as SS

LEG = 0.05                 # underlying notional per leg of each weekly sale, as a fraction of equity, per coin
DELIVERY_FEE = 0.00015     # Deribit delivery fee of weekly and monthly options: 0.015% of the underlying ...
DELIVERY_CAP = 0.125       # ... never more than 12.5% of the option's value
IV_MIN, IV_MAX = 0.05, 5.0
YEAR_SECONDS = 365.0 * 24 * 3600
HEDGE_COST = CostModel(taker_fee=0.0005, default_slippage_bps=2.0)
FILL_HOURS = 12            # a leg's fill: its first hour with trades from 08:00 to 19:59 (hourly candles)
HOUR = pd.Timedelta(hours=1)
DAY = pd.Timedelta(days=1)
LEGS = ("C", "P")


def ncdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs(s: float, k: float, tau: float, sigma: float, cp: str) -> float:
    """Black-Scholes value of a call ('C') or put ('P') with no rates; intrinsic value when tau or sigma is 0."""
    if tau <= 0 or sigma <= 0:
        return max(s - k, 0.0) if cp == "C" else max(k - s, 0.0)
    v = sigma * math.sqrt(tau)
    d1 = (math.log(s / k) + 0.5 * v * v) / v
    call = s * ncdf(d1) - k * ncdf(d1 - v)
    return call if cp == "C" else call - s + k


def delta(s: float, k: float, tau: float, sigma: float, cp: str) -> float:
    if tau <= 0 or sigma <= 0:
        if cp == "C":
            return 1.0 if s > k else 0.0
        return -1.0 if s < k else 0.0
    v = sigma * math.sqrt(tau)
    d1 = (math.log(s / k) + 0.5 * v * v) / v
    return ncdf(d1) if cp == "C" else ncdf(d1) - 1.0


def implied_vol(price: float, s: float, k: float, tau: float, cp: str) -> float:
    """Volatility in [IV_MIN, IV_MAX] that reprices `price` (bisection); nan outside that range or the bounds."""
    if not (np.isfinite(price) and np.isfinite(s) and s > 0 and k > 0 and tau > 0):
        return np.nan
    intrinsic = max(s - k, 0.0) if cp == "C" else max(k - s, 0.0)
    if price <= intrinsic or price >= (s if cp == "C" else k):
        return np.nan
    lo, hi = IV_MIN, IV_MAX
    if bs(s, k, tau, lo, cp) > price or bs(s, k, tau, hi, cp) < price:
        return np.nan
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if bs(s, k, tau, mid, cp) > price:
            hi = mid
        else:
            lo = mid
        if hi - lo < 1e-7:
            break
    return 0.5 * (lo + hi)


def years(a: pd.Timestamp, b: pd.Timestamp) -> float:
    return (b - a).total_seconds() / YEAR_SECONDS


@dataclass
class Position:
    coin: str
    entry: pd.Timestamp            # 08:00 of the entry day
    expiry: pd.Timestamp
    strike: float
    n: float                       # coins per leg
    names: dict
    iv: dict                       # latest implied volatility per leg
    iv_entry: float
    value: float                   # USD per coin of both legs at the last mark
    premium: float                 # USD per coin received for both legs (after the ticks)
    v0: float                      # USD per coin at the traded prices (first mark)
    fee: float                     # USD per coin of option fees at the sale
    s_entry: float
    hedge: float = 0.0             # this straddle's own share of the perpetual hedge (coins)
    pnl_option: float = 0.0        # USD, scaled by n: mark-to-market and settlement of the legs
    pnl_hedge: float = 0.0         # USD: its own hedge share, before trading costs and funding
    marks: list = field(default_factory=list)


class Marks:
    """Traded hours of every option leg: end of the hour, option close (coin), perpetual close."""

    def __init__(self, hours: pd.DataFrame, perp_close: pd.Series):
        self.data: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        if hours is None or hours.empty:
            return
        h = hours[hours["volume"] > 0]
        for name, g in h.groupby("instrument"):
            g = g.sort_values("open_time")
            ot = pd.DatetimeIndex(g["open_time"]).as_unit("ns")
            s = perp_close.reindex(ot).to_numpy(dtype=float)
            end = (ot + HOUR).asi8
            self.data[name] = (end, g["close"].to_numpy(dtype=float), s)

    def latest_iv(self, name: str, k: float, expiry: pd.Timestamp, cp: str, after: pd.Timestamp,
                  upto: pd.Timestamp) -> float:
        """Implied volatility of the last traded hour ending in (after, upto], going back while it is not defined."""
        x = self.data.get(name)
        if x is None:
            return np.nan
        end, close, s = x
        i0 = np.searchsorted(end, pd.Timestamp(after).as_unit("ns").value, side="right")
        i1 = np.searchsorted(end, pd.Timestamp(upto).as_unit("ns").value, side="right")
        for i in range(i1 - 1, i0 - 1, -1):
            t_end = pd.Timestamp(end[i], tz="UTC")
            iv = implied_vol(close[i] * s[i], s[i], k, years(t_end, expiry), cp)
            if np.isfinite(iv):
                return iv
        return np.nan


def entry_ivs(row, k: float, expiry: pd.Timestamp) -> tuple[dict, float]:
    ivs = {}
    for cp, leg in (("C", "call"), ("P", "put")):
        s = float(row[f"s_{leg}"])
        ivs[cp] = implied_vol(float(row[f"{leg}_price"]) * s, s, k, years(pd.Timestamp(row[f"{leg}_minute"]), expiry),
                              cp)
    ok = [v for v in ivs.values() if np.isfinite(v)]
    if ok:
        iv0 = float(np.mean(ok))
    else:
        hrs = (pd.Timestamp(expiry) - pd.Timestamp(row["call_minute"])).total_seconds() / 3600.0
        iv0 = float(np.clip(SS.implied_vol(float(row["call_price"] + row["put_price"]), hrs), IV_MIN, IV_MAX))
    return {cp: (v if np.isfinite(v) else iv0) for cp, v in ivs.items()}, iv0


def fills_from_hours(rows: pd.DataFrame, hours: pd.DataFrame, perp_open: pd.Series, coin: str,
                     window: int = FILL_HOURS) -> pd.DataFrame:
    """The fills of round 27. For each sale (rows indexed by day) and leg: the first hour with trades from 08:00 of
    that day, within `window` hours; the fill reference is that hour's opening trade, converted at the perpetual's
    open of the same hour. call_minute / put_minute hold that hour, call_price / put_price the option price and
    s_call / s_put the perpetual. A leg without trades in the window gets NaT and nan, so the week is skipped."""
    out = rows.copy()
    for leg in ("call", "put"):
        out[f"{leg}_minute"] = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns, UTC]")
        out[f"{leg}_price"] = np.nan
        out[f"s_{leg}"] = np.nan
    traded = hours[hours["volume"] > 0] if hours is not None and len(hours) else None
    by = {} if traded is None else {n: g.sort_values("open_time") for n, g in traded.groupby("instrument")}
    for d, row in rows.iterrows():
        if not bool(row["listed"]) or not np.isfinite(row["strike"]):
            continue
        t0 = d + pd.Timedelta(hours=DO.EXPIRY_HOUR)
        for cp, leg in (("C", "call"), ("P", "put")):
            g = by.get(DO.option_name(coin, pd.Timestamp(row["expiry"]), int(row["strike"]), cp))
            if g is None:
                continue
            m = g[(g["open_time"] >= t0) & (g["open_time"] < t0 + window * HOUR)]
            if m.empty:
                continue
            first = m.iloc[0]
            out.at[d, f"{leg}_minute"] = pd.Timestamp(first["open_time"])
            out.at[d, f"{leg}_price"] = float(first["open"])
            out.at[d, f"s_{leg}"] = float(perp_open.get(pd.Timestamp(first["open_time"]), np.nan))
    return out


def settle_fee(d: float, k: float, fee_mult: float) -> float:
    """Delivery fee per coin of both legs settled at `d`."""
    fee = 0.0
    for payoff in (max(d - k, 0.0), max(k - d, 0.0)):
        if payoff > 0:
            fee += min(DELIVERY_FEE * d, DELIVERY_CAP * payoff)
    return fee_mult * fee


def simulate(rows: dict, hours: dict, perp: dict, funding: dict, delivery: dict, rf: pd.Series,
             days: pd.DatetimeIndex, leg: float = LEG, ticks: int = SS.TICKS, fee_mult: float = 1.0,
             cost: CostModel = HEDGE_COST, margin: float = SS.MARGIN, hedge: bool = True) -> tuple[pd.DataFrame, list]:
    """Daily path over `days` (UTC midnights; the step of day d ends at 08:00 of d) and the closed straddles.

    rows[coin]: `build_monthly` rows indexed by entry day; hours[coin]: their hourly candles; perp[coin]: perpetual
    hourly candles indexed by open time (open, close); funding[coin]: hourly funding rate by funding time;
    delivery[coin]: delivery price by delivery time; rf: annual T-bill yield usable on each day."""
    coins = list(rows)
    marks = {c: Marks(hours[c], perp[c]["close"]) for c in coins}
    eq = 1.0
    book: dict[str, list[Position]] = {c: [] for c in coins}
    h = {c: 0.0 for c in coins}
    closed: list[dict] = []
    out = []
    t_prev = None
    for d in days:
        t = d + pd.Timedelta(hours=DO.EXPIRY_HOUR)
        e0 = eq
        r_f = float(rf.get(d, np.nan)) if len(rf) else np.nan
        r_f = r_f if np.isfinite(r_f) else 0.0
        rec = {"day": d, "equity_start": e0}
        pnl, gross = 0.0, 0.0
        for c in coins:
            pc = perp[c]
            bar = t - HOUR
            if bar not in pc.index or t not in pc.index:
                raise RuntimeError(f"no perpetual bar for {c} at {t}")
            x_t, y_t = float(pc.at[bar, "close"]), float(pc.at[t, "open"])
            parts = dict.fromkeys(("option_pnl", "hedge_pnl", "funding", "hedge_cost", "entry_cost",
                                   "delivery_fee", "premium"), 0.0)
            g_c = 0.0
            # 1. hedge and funding from t_prev to t
            if t_prev is not None:
                x_prev = float(pc.at[t_prev - HOUR, "close"])
                parts["hedge_pnl"] += h[c] * (x_t - x_prev)
                for p in book[c]:
                    p.pnl_hedge += p.hedge * (x_t - x_prev)
                if h[c] != 0.0:
                    f = funding[c]
                    fr = f[(f.index > t_prev) & (f.index <= t)]
                    px = pc["close"].reindex(fr.index - HOUR).to_numpy(dtype=float)
                    parts["funding"] -= h[c] * float(np.nansum(fr.to_numpy(dtype=float) * px))
                for p in book[c]:
                    g_c += 2.0 * p.n * x_prev
            # 2. marks and settlements at t
            keep = []
            for p in book[c]:
                if p.expiry <= t:
                    dp = delivery[c].get(p.expiry, np.nan)
                    if not np.isfinite(dp):
                        raise RuntimeError(f"no delivery price for {c} at {p.expiry}")
                    v = abs(dp - p.strike)
                    fee = settle_fee(dp, p.strike, fee_mult)
                    parts["option_pnl"] -= p.n * (v - p.value)
                    parts["delivery_fee"] -= p.n * fee
                    p.pnl_option -= p.n * (v - p.value) + p.n * fee
                    p.value = v
                    closed.append({"coin": c, "entry": p.entry, "expiry": p.expiry, "strike": p.strike,
                                   "n": p.n, "s_entry": p.s_entry, "iv_entry": p.iv_entry, "premium": p.premium,
                                   "v0": p.v0, "fee": p.fee, "delivery": dp, "payoff": v, "delivery_fee": fee,
                                   "pnl_option": p.pnl_option, "pnl_hedge": p.pnl_hedge})
                    continue
                tau = years(t, p.expiry)
                for cp in LEGS:
                    iv = marks[c].latest_iv(p.names[cp], p.strike, p.expiry, cp, t_prev if t_prev is not None
                                            else p.entry, t)
                    if np.isfinite(iv):
                        p.iv[cp] = iv
                v = sum(bs(x_t, p.strike, tau, p.iv[cp], cp) for cp in LEGS)
                parts["option_pnl"] -= p.n * (v - p.value)
                p.pnl_option -= p.n * (v - p.value)
                p.value = v
                keep.append(p)
            book[c] = keep
            # 3. the hedge for the straddles open before today's sale
            if hedge:
                for p in book[c]:
                    tau = years(t, p.expiry)
                    p.hedge = p.n * sum(delta(x_t, p.strike, tau, p.iv[cp], cp) for cp in LEGS)
                target = sum(p.hedge for p in book[c])
                q = target - h[c]
                parts["hedge_cost"] -= abs(q) * y_t * cost.rate(c)
                parts["hedge_pnl"] += q * (x_t - y_t)
                h[c] = target
            # 4. today's sale
            rows_c = rows[c]
            if d in rows_c.index and SS.traded(rows_c.loc[d]):
                row = rows_c.loc[d]
                k = float(row["strike"])
                expiry = pd.Timestamp(row["expiry"])
                n = leg * e0 / float(row["s_dec"])
                ivs, iv0 = entry_ivs(row, k, expiry)
                v0 = prem = fee = 0.0
                for leg_name in ("call", "put"):
                    p_ = float(row[f"{leg_name}_price"])
                    s_ = float(row[f"s_{leg_name}"])
                    pf = SS.fill_price(p_, ticks)
                    v0 += p_ * s_
                    prem += pf * s_
                    fee += SS.fee_usd(pf, s_, fee_mult)
                parts["entry_cost"] += n * (prem - v0 - fee)
                parts["premium"] += n * prem
                names = {cp: DO.option_name(c, expiry, int(k), cp) for cp in LEGS}
                pos = Position(c, t, expiry, k, n, names, dict(ivs), iv0, v0, prem, v0, fee, float(row["s_dec"]))
                pos.pnl_option = n * (prem - v0 - fee)
                book[c].append(pos)
                rec[f"{c}_sold"] = True
            else:
                rec[f"{c}_sold"] = False
            pnl_c = sum(v for k_, v in parts.items() if k_ != "premium")
            pnl += pnl_c
            gross += g_c
            tied_c = min(1.0, margin * g_c / e0)
            rec[f"{c}_open"] = len(book[c])
            rec[f"{c}_hedge"] = h[c] * x_t / e0
            for k_, v in parts.items():
                rec[f"{c}_{k_}"] = v / e0
            rec[f"{c}_contrib"] = pnl_c / e0 - tied_c * r_f / 365.0
        r = pnl / e0
        tied = min(1.0, margin * gross / e0)
        rec |= {"ret": r, "tied": tied, "tbill": tied * r_f / 365.0, "excess": r - tied * r_f / 365.0}
        eq = e0 * (1.0 + r)
        if eq <= 0:
            raise RuntimeError(f"equity wiped out on {d.date()}")
        out.append(rec)
        t_prev = t
    open_left = sum(len(v) for v in book.values())
    if open_left:
        raise RuntimeError(f"{open_left} straddles still open after the last day")
    return pd.DataFrame(out).set_index("day"), closed
