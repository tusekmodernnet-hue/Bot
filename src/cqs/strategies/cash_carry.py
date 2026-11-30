"""Round 24 (research/preregistration.md, "Runda 24"): cash-and-carry on the front quarterly future.

R24A, per coin (BTC, ETH): long spot and short the front quarterly future on the same number of coins while the
basis locked in by the pair beats the 3-month T-bill. One decision a day at the daily close (00:00 UTC), executed
by the engine at the next day's open.

- Daily bars of a quarterly are built from its hourly bars: open = open of the 00:00 bar, close = close of the
  23:00 bar (so F and the spot close S are prices of the same instant), high/low over the day's bars. A day
  without its 00:00 (23:00) bar has no open (close).
- Front contract at the close of day t (time tau = t + 1 day): among the quarterlies listed (first hourly bar with
  volume) at least WARMUP before tau, with at least MIN_DAYS days from tau to delivery and a close on day t, the
  one that delivers first. Round 6's rule.
- Annualised basis b = (F / S - 1) * 365 / D, with D the days from tau to delivery; rf is the 3M T-bill yield
  usable at tau.
- Flat: enter when (b - rf) * (D - MIN_DAYS) / 365 > C_RT, i.e. the basis captured until the roll beats T-bills by
  more than a full round trip of both legs.
- Holding contract c:
  * at the first decision with D_c < MIN_DAYS (the roll), short the new front if (b' - rf) * (D' - MIN_DAYS) / 365
    > C_ROLL (only the futures leg trades again); otherwise close both legs;
  * otherwise close both legs when b_c < rf: holding on earns less than T-bills.
- A decision needs the spot close and the price of the contract it looks at; without them nothing changes that
  day, except that a roll with no priced front closes the position.
- Weights at a change: spot +LEG of equity and the held contract -LEG * F / S (the same number of coins); an exit
  sets both to 0; NaN (hold) in between, so both legs drift with their prices.
- Round 28 option (`spot_open` and `q_open` given): a leg needs a full daily bar (open and close) on the decision
  day. The front must have one (a contract without it is skipped), an entry needs the spot's, and a position whose
  spot or held contract lacks one (an outage, or a contract delisted before delivery) is closed that day:
  "exit_missing". The engine has already closed the leg without a bar at its last close; the other leg is sold at
  the next open. Without these arguments the rule is round 24's, unchanged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cqs.data.quarterly import Contract

MIN_DAYS = 7.0                       # round 6: a contract with less than 7 days to delivery is rolled
WARMUP = pd.Timedelta(days=1)        # round 6: a contract trades for at least a day before it is used
LEG = 0.5                            # of equity per leg and coin; both coins in: 1x spot, 1x short futures
TAKER_FEE = 0.0005
SPOT_SLIPPAGE_BPS = 7.0              # R2A: 5 + 7 = 12 bp per spot trade (Binance spot fee is 10 bp)
FUTURES_SLIPPAGE_BPS = 3.0           # round 6: quarterly contracts
SPOT_SIDE = TAKER_FEE + SPOT_SLIPPAGE_BPS / 1e4          # 0.0012
FUTURES_SIDE = TAKER_FEE + FUTURES_SLIPPAGE_BPS / 1e4    # 0.0008
C_RT = 2 * (SPOT_SIDE + FUTURES_SIDE)                    # 0.0040: both legs in and out
C_ROLL = 2 * FUTURES_SIDE                                # 0.0016: one futures leg in and out
DAY = pd.Timedelta(days=1)
ACTIONS = ("enter", "roll", "exit_yield", "exit_roll")
EXITS = ("exit_yield", "exit_roll", "exit_missing")      # exit_missing: round 28 option only


def daily_from_hourly(h: pd.DataFrame) -> pd.DataFrame:
    """Hourly bars (open_time, open, high, low, close, volume) -> daily bars indexed by UTC day."""
    if h.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"],
                            index=pd.DatetimeIndex([], tz="UTC", name="day"))
    t = pd.DatetimeIndex(h["open_time"])
    day = t.floor("D")
    g = h.assign(day=day, hour=t.hour).groupby("day")
    out = pd.DataFrame({"high": g["high"].max(), "low": g["low"].min(), "volume": g["volume"].sum()})
    first = h[t.hour == 0].assign(day=day[t.hour == 0]).set_index("day")["open"]
    last = h[t.hour == 23].assign(day=day[t.hour == 23]).set_index("day")["close"]
    out["open"] = first.reindex(out.index)
    out["close"] = last.reindex(out.index)
    out.index.name = "day"
    return out[["open", "high", "low", "close", "volume"]]


def front(days: pd.DatetimeIndex, q_close: pd.DataFrame, contracts: list[Contract], min_days: float = MIN_DAYS,
          warmup: pd.Timedelta = WARMUP, q_open: pd.DataFrame | None = None) -> pd.DataFrame:
    """Front contract at the close of each day: symbol, its close F and the days D from tau = day + 1 to delivery.
    With `q_open` (round 28) a contract also needs that day's open (a full daily bar)."""
    order = sorted(contracts, key=lambda c: c.delivery)
    Q = q_close.reindex(index=days)
    QO = q_open.reindex(index=days) if q_open is not None else None
    sym, F, D = [None] * len(days), np.full(len(days), np.nan), np.full(len(days), np.nan)
    for k, t in enumerate(days):
        tau = t + DAY
        for c in order:
            dd = (c.delivery - tau) / DAY
            if dd < min_days or c.listed > tau - warmup:
                continue
            f = Q.at[t, c.symbol] if c.symbol in Q.columns else np.nan
            if QO is not None and not (c.symbol in QO.columns and np.isfinite(QO.at[t, c.symbol])):
                continue
            if np.isfinite(f):        # round 6: a contract without a close that day is skipped
                sym[k], F[k], D[k] = c.symbol, float(f), float(dd)
                break
    return pd.DataFrame({"front": pd.Series(sym, index=days, dtype=object), "F": F, "D": D}, index=days)


def annual_basis(F, S, D):
    with np.errstate(invalid="ignore", divide="ignore"):
        return (np.asarray(F, float) / np.asarray(S, float) - 1.0) * 365.0 / np.asarray(D, float)


def plan(days: pd.DatetimeIndex, spot_close: pd.Series, q_close: pd.DataFrame, contracts: list[Contract],
         rf: pd.Series, c_rt: float = C_RT, c_roll: float = C_ROLL, min_days: float = MIN_DAYS,
         spot_open: pd.Series | None = None, q_open: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per day: the front, the held contract after the decision, its basis and the action taken.
    `rf` is the T-bill yield usable at each decision (indexed by the day whose close is the decision).
    `spot_open` and `q_open` (both or neither) switch on the round 28 option (module docstring)."""
    if (spot_open is None) != (q_open is None):
        raise ValueError("pass both spot_open and q_open, or neither")
    full = q_open is not None
    fr = front(days, q_close, contracts, min_days, q_open=q_open)
    S = spot_close.reindex(days).to_numpy(dtype=float)
    R = rf.reindex(days).to_numpy(dtype=float)
    Q = q_close.reindex(index=days)
    SO = spot_open.reindex(days).to_numpy(dtype=float) if full else None
    QO = q_open.reindex(index=days) if full else None
    deliv = {c.symbol: c.delivery for c in contracts}
    held: str | None = None
    rows = []
    for k, t in enumerate(days):
        tau = t + DAY
        f, Ff, Df = fr["front"].iloc[k], fr["F"].iloc[k], fr["D"].iloc[k]
        f = f if isinstance(f, str) else None
        s, r = S[k], R[k]
        action, b_used, D_used, F_used = "", np.nan, np.nan, np.nan
        ok_sr = np.isfinite(s) and s > 0 and np.isfinite(r)
        spot_bar = not full or (np.isfinite(SO[k]) and np.isfinite(s))
        if held is not None and full and not (spot_bar and held in QO.columns and np.isfinite(QO.at[t, held])
                                              and np.isfinite(Q.at[t, held])):
            held, action = None, "exit_missing"               # round 28: a leg without a full bar today
        elif held is None:
            if ok_sr and spot_bar and f is not None and np.isfinite(Ff) and Df > min_days:
                b = float(annual_basis(Ff, s, Df))
                if (b - r) * (Df - min_days) / 365.0 > c_rt:
                    held, action = f, "enter"
                b_used, D_used, F_used = b, Df, Ff
        else:
            Dh = (deliv[held] - tau) / DAY
            if Dh < min_days:                                    # roll
                if ok_sr and f is not None and f != held and np.isfinite(Ff) and Df > min_days:
                    b = float(annual_basis(Ff, s, Df))
                    b_used, D_used, F_used = b, Df, Ff
                    if (b - r) * (Df - min_days) / 365.0 > c_roll:
                        held, action = f, "roll"
                    else:
                        held, action = None, "exit_roll"
                else:
                    held, action = None, "exit_roll"
            else:
                Fh = Q.at[t, held] if held in Q.columns else np.nan
                if ok_sr and np.isfinite(Fh):
                    b = float(annual_basis(Fh, s, Dh))
                    b_used, D_used, F_used = b, Dh, float(Fh)
                    if b < r:
                        held, action = None, "exit_yield"
        rows.append({"front": f, "held": held, "action": action, "basis": b_used, "D": D_used, "F": F_used,
                     "S": s, "rf": r})
    out = pd.DataFrame(rows, index=days)
    out["held"] = out["held"].astype(object)
    return out


def weights(days: pd.DatetimeIndex, pl: pd.DataFrame, spot_col: str, contract_cols: list[str],
            leg: float = LEG) -> pd.DataFrame:
    """Target weights (NaN = hold) for one coin: emitted only on the days of an action."""
    cols = [spot_col] + list(contract_cols)
    W = pd.DataFrame(np.nan, index=days, columns=cols)
    prev = None
    for t, row in pl.iterrows():
        a = row["action"]
        if not a:
            continue
        if a in EXITS:
            W.at[t, spot_col] = 0.0
            if prev is not None:
                W.at[t, prev] = 0.0
            prev = None
            continue
        c = row["held"]
        W.at[t, spot_col] = leg
        if prev is not None and prev != c:
            W.at[t, prev] = 0.0
        W.at[t, c] = -leg * row["F"] / row["S"]
        prev = c
    return W


def episodes(pl: pd.DataFrame) -> pd.DataFrame:
    """Diagnostics: one row per carry episode (enter .. exit), with its contracts and the basis at entry."""
    rows, cur = [], None
    for t, row in pl.iterrows():
        a = row["action"]
        if a == "enter":
            cur = {"enter": t, "basis_at_entry": row["basis"], "rf_at_entry": row["rf"], "D_at_entry": row["D"],
                   "contracts": [row["held"]], "rolls": 0}
        elif a == "roll" and cur is not None:
            cur["contracts"].append(row["held"])
            cur["rolls"] += 1
        elif a in EXITS and cur is not None:
            cur |= {"exit": t, "exit_reason": a, "days": int((t - cur["enter"]) / DAY)}
            rows.append(cur)
            cur = None
    if cur is not None:
        rows.append(cur | {"exit": None, "exit_reason": "open_at_end", "days": int((pl.index[-1] - cur["enter"]) / DAY)})
    return pd.DataFrame(rows)
