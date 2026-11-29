"""Round 21 (research/preregistration.md, "Runda 21"): shorts in the two weeks before large insider unlocks.

R21A  An event is a UTC day E on which a token's documented insider schedule (DefiLlama adapters, categories
      "insiders" and "privateSale", cliff and step entries; `cqs.data.unlocks`) releases at least 1% of its estimated
      circulating supply (Coin Metrics, usable at the decision close). The decision is taken at the close of E - 15:
      if the token's Binance USDT perpetual has a bar on each of the last 30 days and a 30-day mean quote volume of at
      least 20M USDT, it is shorted at the next open (E - 14) and covered at the open of E, before the unlock: 14
      daily bars in position. -0.05 of equity per token, at most 20 at a time (larger events first, then by name),
      hedged with the equal-weight top-20 alt basket of round 8 for the same notional (`supply.basket_weights`).
      Windows of one token that overlap merge into one position. R9A's stop applies: the first daily close at or
      above 2 x the entry open ends the position (covered at the next open), and events of that token decided at or
      before that close are dropped. A position also ends when the contract has no bar.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cqs.strategies import listings

HOLD = 14                     # daily bars in position: E - 14 .. E - 1
LEAD = HOLD + 1               # decision at the close of E - 15
MIN_SIZE = 0.01               # Keyrock's "medium" bucket starts at 1% of supply
MIN_QV = listings.MIN_QUOTE_VOLUME      # 20M USDT, R9A
LIQ_DAYS = 30
SIZE = 0.05                   # R9A
MAX_SHORTS = 20               # R9A
STOP_K = 1.0                  # R9A final rule
SUPPLY_MAX_AGE = pd.Timedelta(days=3)
PREFIXES = ("", "1000", "1000000", "1M")


def perp_of(base: str, perps) -> str | None:
    """The Binance USDT perpetual of a base asset: base + USDT with the first prefix that exists."""
    s = set(perps)
    for p in PREFIXES:
        if f"{p}{base}USDT" in s:
            return f"{p}{base}USDT"
    return None


def events(days: pd.DataFrame, token_map: pd.Series, perps, excluded=frozenset()) -> pd.DataFrame:
    """Insider unlock days (protocol, day, amount) -> one row per perpetual and day E: perp, E, amount, protocols.
    Protocols without a perpetual, or mapped to an excluded contract, are dropped."""
    rows = []
    for proto, g in days.groupby("protocol"):
        base = token_map.get(proto)
        perp = perp_of(base, perps) if isinstance(base, str) else None
        if perp is None or perp in excluded:
            continue
        rows.append(g.assign(perp=perp))
    if not rows:
        return pd.DataFrame(columns=["perp", "E", "amount", "protocols"])
    df = pd.concat(rows, ignore_index=True)
    out = df.groupby(["perp", "day"]).agg(amount=("amount", "sum"),
                                          protocols=("protocol", lambda x: ",".join(sorted(set(x))))).reset_index()
    return out.rename(columns={"day": "E"}).sort_values(["E", "perp"]).reset_index(drop=True)


def supply_at(supply_usable: pd.DataFrame, asset, day: pd.Timestamp, max_age: pd.Timedelta = SUPPLY_MAX_AGE) -> float:
    """Estimated supply usable at the close of `day`: the last value stamped usable at or before it, if at most
    `max_age` old (no older value is carried)."""
    if asset is None or asset not in supply_usable.columns:
        return float("nan")
    s = supply_usable[asset].loc[:day].dropna()
    s = s[s > 0]
    if not len(s) or day - s.index[-1] > max_age:
        return float("nan")
    return float(s.iloc[-1])


def sized(ev: pd.DataFrame, supply_usable: pd.DataFrame, cm_map: dict, lead: int = LEAD) -> pd.DataFrame:
    """Adds the decision day d = E - lead, the supply S known at its close and size = amount / S."""
    out = ev.copy()
    out["d"] = out["E"] - pd.Timedelta(days=lead)
    out["S"] = [supply_at(supply_usable, cm_map.get(p), d) for p, d in zip(out["perp"], out["d"])]
    out["size"] = out["amount"] / out["S"]
    return out


def eligible(ev: pd.DataFrame, close: pd.DataFrame, quote_volume: pd.DataFrame, min_size: float = MIN_SIZE,
             min_qv: float = MIN_QV, liq_days: int = LIQ_DAYS) -> pd.Series:
    """Event passes at its decision close: size >= min_size, a bar on each of the last `liq_days` days and their
    mean quote volume >= min_qv. Everything used is known at the close of d."""
    ok = []
    for p, d, size in zip(ev["perp"], ev["d"], ev["size"]):
        if not (np.isfinite(size) and size >= min_size) or p not in close.columns:
            ok.append(False)
            continue
        w0 = d - pd.Timedelta(days=liq_days - 1)
        c = close[p].loc[w0:d]
        q = quote_volume[p].loc[w0:d]
        ok.append(bool(len(c) == liq_days and c.notna().all() and q.notna().all() and q.mean() >= min_qv))
    return pd.Series(ok, index=ev.index)


def held_shorts(open_: pd.DataFrame, close: pd.DataFrame, ev: pd.DataFrame, hold: int = HOLD,
                max_shorts: int = MAX_SHORTS, stop_k: float | None = STOP_K) -> tuple[pd.DataFrame, list[dict], dict]:
    """Bool day x contract: short decided at the close of row i (held during bar i + 1).

    `ev` rows (perp, d, E, size) are the eligible events. An event decided at the close of d is held on rows
    d .. E - 2 (bars E - 14 .. E - 1) unless stopped; a token already short extends its position to the later end.
    New positions at a close go by larger size, then name, while fewer than `max_shorts` are held; an event that
    finds every slot taken is skipped. Stops as in `listing_risk.shorts_with_stop`: from the bar after the entry, a
    close at or above (1 + stop_k) x the entry open ends the position at that row (covered at the next open), and
    the token's events decided at or before that row are dropped. A row without a close ends the position.
    Returns the frame, one record per stop and counts (entries, merged, skipped_capacity, ended_no_bar)."""
    idx = close.index
    row = {t: i for i, t in enumerate(idx)}
    cols = sorted(set(ev["perp"]) & set(close.columns))
    col = {p: j for j, p in enumerate(cols)}
    Cv = close.reindex(columns=cols).to_numpy(dtype=float)
    Ov = open_.reindex(index=idx, columns=cols).to_numpy(dtype=float)
    by_row: dict[int, list] = {}
    for p, d, E, size in zip(ev["perp"], ev["d"], ev["E"], ev["size"]):
        last = pd.Timestamp(E) - pd.Timedelta(days=2)
        if p in col and d in row and last in row and row[last] >= row[d]:
            by_row.setdefault(row[d], []).append((-float(size), p, row[last]))
    out = np.zeros((len(idx), len(cols)), dtype=bool)
    active: dict[str, list] = {}                  # perp -> [entry row, last row]
    stopped_at: dict[str, int] = {}
    stops: list[dict] = []
    counts = {"entries": 0, "merged": 0, "skipped_capacity": 0, "ended_no_bar": 0, "dropped_after_stop": 0}
    for i in range(len(idx)):
        for p, (i0, last) in list(active.items()):
            j = col[p]
            if i > last:
                del active[p]
                continue
            if not np.isfinite(Cv[i, j]):
                counts["ended_no_bar"] += 1
                del active[p]
                continue
            if stop_k is not None and i > i0:
                entry = Ov[i0 + 1, j] if i0 + 1 < len(idx) else np.nan
                if np.isfinite(entry) and entry > 0 and Cv[i, j] >= (1.0 + stop_k) * entry:
                    stops.append({"contract": p, "decided": idx[i0], "stopped": idx[i], "entry_open": float(entry),
                                  "stop_close": float(Cv[i, j]), "days_in_position": i - i0})
                    stopped_at[p] = i
                    del active[p]
        for _, p, last in sorted(by_row.get(i, [])):
            if p in stopped_at and i <= stopped_at[p]:
                counts["dropped_after_stop"] += 1
                continue
            if p in active:
                active[p][1] = max(active[p][1], last)
                counts["merged"] += 1
                continue
            if len(active) >= max_shorts:
                counts["skipped_capacity"] += 1
                continue
            if not np.isfinite(Cv[i, col[p]]):
                continue
            active[p] = [i, last]
            counts["entries"] += 1
        for p in active:
            out[i, col[p]] = True
    return pd.DataFrame(out, index=idx, columns=cols), stops, counts


def event_returns(ev: pd.DataFrame, held: pd.DataFrame, open_: pd.DataFrame, basket: pd.DataFrame,
                  hold: int = HOLD) -> pd.DataFrame:
    """Diagnostics only: for each eligible event, the token's and the equal-weight basket's open-to-open return
    over its window (open of E - hold to open of E, the basket members of the decision day, shorted names and
    names without both opens left out) and whether the token was short on the decision row."""
    rows = []
    for p, d, E, size in zip(ev["perp"], ev["d"], ev["E"], ev["size"]):
        a, b = pd.Timestamp(E) - pd.Timedelta(days=hold), pd.Timestamp(E)
        if p not in open_.columns or a not in open_.index or b not in open_.index:
            continue
        rt = open_.at[b, p] / open_.at[a, p] - 1.0
        mem = basket.loc[d] if d in basket.index else pd.Series(dtype=bool)
        names = [c for c in mem.index[mem.fillna(False).astype(bool)] if c != p and c in open_.columns]
        rb = (open_.loc[b, names] / open_.loc[a, names] - 1.0).dropna()
        rows.append({"perp": p, "E": E, "size": float(size), "token": float(rt),
                     "basket": float(rb.mean()) if len(rb) else np.nan,
                     "short": bool(p in held.columns and d in held.index and held.at[d, p])})
    out = pd.DataFrame(rows)
    if len(out):
        out["abnormal"] = out["token"] - out["basket"]
    return out
