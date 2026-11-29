"""Round 18 (research/preregistration.md, "Runda 18"): short a new USDT perpetual in the hours after its launch,
until a day after the launch.

Events are the R9A listings (the R7C and R8B pools). The launch time T0 is the open of the first 1-minute bar with
trades on the contract's first day. A decision at T0 + e uses only the bars closed by then (the quote volume traded
in [T0, T0 + e)), and the short opens at the open of the bar at T0 + e, the first bar at or after it within 30 minutes.
It closes at the open of the bar at T0 + 1435 minutes (5 minutes short of a day, so a launch on a funding hour does not
put the exit on the next settlement). A stop closes it at the open of the bar after a 1-minute close at or above
(1 + k) x the entry price. With no bar for an exit, the position closes at the last close before it at the forced-exit cost (2%).

Funding: the short receives the settled rate (pays it when negative) at every settlement it holds, valued at the open
of the settlement's bar. Exchanges charge funding up to 15 seconds (Binance) or a minute (OKX) after the settlement, so
a settlement up to 60 seconds before an entry or an exit counts only when it costs the short.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cqs import config

SIZE = 0.1                                      # of equity per short
CAP = 1.0                                       # most equity short at one time; a short beyond it is skipped
MARGIN = 0.5                                    # deposit per unit of notional (T-bill measure)
EXIT_AFTER = pd.Timedelta(minutes=1435)
MIN_QV = 2e6                                    # USDT traded in [T0, T0 + e) before the entry
FILL_WINDOW = pd.Timedelta(minutes=30)
STOP_EXTRA = 0.01                               # extra slippage of a stop exit (x2 in the doubled-cost test)
AMBIGUOUS = pd.Timedelta(seconds=60)
MINUTE = pd.Timedelta(minutes=1)


def launch_time(bars: pd.DataFrame, d0) -> pd.Timestamp | None:
    """Open time of the first 1-minute bar with trades on the listing day `d0`."""
    d0 = pd.Timestamp(d0)
    day = bars[(bars.index >= d0) & (bars.index < d0 + pd.Timedelta(days=1))]
    day = day[day["trades"] > 0] if "trades" in day else day[day["volume"] > 0]
    return day.index[0] if len(day) else None


def events(listing_days: pd.Series, bars: dict, kinds: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """One row per listing with its launch time: symbol, d0, T0, kind. No prices are read."""
    rows, skipped = [], {"no_bars": 0, "no_trades_on_d0": 0}
    for sym, d0 in listing_days.items():
        b = bars.get(sym)
        if b is None or b.empty:
            skipped["no_bars"] += 1
            continue
        t0 = launch_time(b, d0)
        if t0 is None:
            skipped["no_trades_on_d0"] += 1
            continue
        rows.append({"symbol": sym, "d0": pd.Timestamp(d0), "T0": t0, "kind": (kinds or {}).get(sym, "")})
    ev = pd.DataFrame(rows, columns=["symbol", "d0", "T0", "kind"])
    return ev.sort_values(["T0", "symbol"]).reset_index(drop=True), skipped


def quote_volume_before(bars: pd.DataFrame, t0: pd.Timestamp, t: pd.Timestamp) -> float:
    """USDT traded in the bars that opened in [t0, t) - all closed by t."""
    return float(bars.loc[(bars.index >= t0) & (bars.index < t), "quote_volume"].sum())


def _bar_at(bars: pd.DataFrame, t: pd.Timestamp) -> tuple[pd.Timestamp, float] | tuple[None, None]:
    """First bar opening at or after t, within the fill window."""
    i = bars.index.searchsorted(t, side="left")
    if i < len(bars) and bars.index[i] < t + FILL_WINDOW:
        return bars.index[i], float(bars["open"].iloc[i])
    return None, None


def funding_pnl(fund: pd.DataFrame, bars: pd.DataFrame, t_in: pd.Timestamp, t_out: pd.Timestamp,
                p0: float) -> tuple[float, list]:
    """Funding of a short held from t_in to t_out, per unit of entry notional, and its settlements (time, amount)."""
    if fund is None or fund.empty:
        return 0.0, []
    f = fund[(fund["funding_time"] > t_in - AMBIGUOUS) & (fund["funding_time"] <= t_out)]
    out = []
    for s, rate in zip(f["funding_time"], f["rate"]):
        held = t_in < s and t_out > s + AMBIGUOUS
        unclear = (s <= t_in <= s + AMBIGUOUS) or (s <= t_out <= s + AMBIGUOUS)
        if not (held or (unclear and rate < 0)):
            continue
        i = bars.index.searchsorted(s, side="left")
        px = float(bars["open"].iloc[i]) if i < len(bars) and bars.index[i] < s + MINUTE else \
            float(bars["close"].iloc[max(i - 1, 0)])
        out.append((s, float(rate) * px / p0))
    return float(sum(a for _, a in out)), out


def simulate(ev: pd.DataFrame, bars: dict, funding: dict, costs, e_minutes: int, stop_k: float | None,
             min_qv: float = MIN_QV, size: float = SIZE, cap: float = CAP, extra_scale: float = 1.0,
             research_end: pd.Timestamp = config.HOLDOUT_START) -> tuple[pd.DataFrame, dict]:
    """Shorts of every event in launch order. Returns the trades and the counts of skipped events.

    r = price + funding - cost, per unit of entry notional, with price = 1 - p1/p0 and
    cost = c_in + c_out x p1/p0 (fee and slippage of each leg on its own notional). c_in and a normal exit's c_out are
    `costs.rate`; a stop exit adds STOP_EXTRA x extra_scale (2 in the doubled-cost test); an exit without a bar pays
    `costs.forced_rate()`."""
    e = pd.Timedelta(minutes=e_minutes)
    rows = []
    skipped = {"low_volume": 0, "no_entry_bar": 0, "capacity": 0, "past_research_end": 0}
    open_exits: list[pd.Timestamp] = []
    for x in ev.itertuples(index=False):
        b = bars[x.symbol]
        te, tx = x.T0 + e, x.T0 + EXIT_AFTER
        if tx >= research_end:
            skipped["past_research_end"] += 1
            continue
        if quote_volume_before(b, x.T0, te) < min_qv:
            skipped["low_volume"] += 1
            continue
        t_in, p0 = _bar_at(b, te)
        if t_in is None or t_in >= tx:
            skipped["no_entry_bar"] += 1
            continue
        open_exits = [t for t in open_exits if t > t_in]
        if (len(open_exits) + 1) * size > cap + 1e-12:
            skipped["capacity"] += 1
            continue
        path = b[(b.index >= t_in) & (b.index < tx)]
        stop, forced = False, False
        t_out, p1 = None, None
        if stop_k is not None:
            hit = path.index[path["close"].to_numpy() >= p0 * (1.0 + stop_k)]
            if len(hit):
                stop = True
                t_out, p1 = _bar_at(b, hit[0] + MINUTE)
                if t_out is None:
                    t_out, p1, forced = hit[0] + MINUTE, float(b.loc[hit[0], "close"]), True
        if t_out is None:
            t_out, p1 = _bar_at(b, tx)
            if t_out is None:
                last = b[b.index < tx]
                t_out, p1, forced = last.index[-1] + MINUTE, float(last["close"].iloc[-1]), True
        c_in = costs.rate(x.symbol)
        c_out = costs.forced_rate() if forced else costs.rate(x.symbol) + (STOP_EXTRA * extra_scale if stop else 0.0)
        rel = p1 / p0
        fpnl, settles = funding_pnl(funding.get(x.symbol), b, t_in, t_out, p0)
        price = 1.0 - rel
        cost = c_in + c_out * rel
        t0_bar = b.index.searchsorted(x.T0, side="left")
        p_t0 = float(b["open"].iloc[t0_bar])
        rows.append({"symbol": x.symbol, "kind": x.kind, "d0": x.d0, "T0": x.T0, "entry": t_in, "exit": t_out,
                     "p_t0": p_t0, "p_entry": p0, "p_exit": p1, "stop": stop, "forced": forced,
                     "settlements": len(settles), "funding": fpnl, "price": price, "cost": cost,
                     "cost_in": c_in, "cost_out": c_out * rel, "r": price + fpnl - cost, "settles": settles})
        open_exits.append(t_out)
    cols = ["symbol", "kind", "d0", "T0", "entry", "exit", "p_t0", "p_entry", "p_exit", "stop", "forced",
            "settlements", "funding", "price", "cost", "cost_in", "cost_out", "r", "settles"]
    return pd.DataFrame(rows, columns=cols), skipped


def _price_at(b: pd.DataFrame, t: pd.Timestamp) -> float:
    """Open of the bar at t, else the last close before t (marks a position at a UTC midnight)."""
    i = b.index.searchsorted(t, side="left")
    if i < len(b) and b.index[i] == t:
        return float(b["open"].iloc[i])
    return float(b["close"].iloc[max(i - 1, 0)])


def daily(pnl: pd.DataFrame, bars: dict, index: pd.DatetimeIndex, rf: pd.Series, size: float = SIZE,
          margin: float = MARGIN) -> pd.Series:
    """Daily excess return over T-bills on the margin: each short marked at every UTC midnight it spans, the entry
    cost on the entry day, the exit cost on the exit day, funding on the settlement's day, minus the T-bill yield of
    margin x size for the time held."""
    ret = pd.Series(0.0, index=index)
    tied = pd.Series(0.0, index=index)
    if pnl.empty:
        return ret
    for t in pnl.itertuples(index=False):
        b = bars[t.symbol]
        p0, p1 = t.p_entry, t.p_exit
        marks = [t.entry] + list(pd.date_range(t.entry.floor("1D") + pd.Timedelta(days=1), t.exit, freq="1D",
                                               inclusive="left")) + [t.exit]
        prices = [p0] + [_price_at(b, m) for m in marks[1:-1]] + [p1]
        for j in range(1, len(marks)):
            day = marks[j - 1].floor("1D")
            ret.loc[day] += size * -(prices[j] - prices[j - 1]) / p0
            tied.loc[day] += margin * size * (marks[j] - marks[j - 1]) / pd.Timedelta(days=1)
        ret.loc[t.entry.floor("1D")] -= size * t.cost_in
        ret.loc[t.exit.floor("1D")] -= size * t.cost_out
        for s, amount in t.settles:
            ret.loc[s.floor("1D")] += size * amount
    r = rf.reindex(index).ffill().fillna(0.0)
    return ret - tied * r / 365.0


def path_stats(pnl: pd.DataFrame) -> dict:
    """Mean price moves for the short (positive = falling price): launch to entry and entry to exit."""
    if pnl.empty:
        return {}
    pre = 1.0 - pnl["p_entry"] / pnl["p_t0"]
    return {"launch_to_entry": float(pre.mean()), "entry_to_exit": float(pnl["price"].mean()),
            "launch_to_entry_median": float(pre.median()), "entry_to_exit_median": float(pnl["price"].median()),
            "share_price_falls": float((pnl["price"] > 0).mean()),
            "p10_p90_price": [float(np.quantile(pnl["price"], 0.1)), float(np.quantile(pnl["price"], 0.9))]}
