"""Round 19 (research/preregistration.md, "Runda 19"): the events and the hedge basket of R19A, R9A's rule on new
OKX USDT perpetual swaps.

Contracts are the trading lives of OKX USDT swaps in the daily all-swap files (`okx.lives`): the family is the name
without the "#OLD#<ms>" or "-OLD" suffix of a later-delisted swap, the token is the part before the first dash, and a
relisting after more than 7 days without a bar is a later life ("<family>~2"), never an event. A family's D0 is the
first UTC day with a traded minute of its first life. An event is a family with EVENTS_FROM <= D0 <= EVENTS_UNTIL,
except:
- left_censored: its first life has a bar on the first complete day of the files (the swap may be older);
- btc: the token is BTC (BTC-USDT-SWAP gives the regime series); stable: a stablecoin;
- other_margin: an OKX USD- or USDC-margined swap of the token traded more than 30 days before D0;
- renamed_token: a matching Binance contract is a new name of an old token (`listings.RENAMES`);
- old_token: a Binance USDT perpetual of the token first traded more than 30 days before D0. A token matches
  token + USDT and the same with a 1000, 1000000 or 1M prefix; the earliest match counts.
The basket is the point-in-time top 20 OKX USDT contracts by 30-day mean quote volume (at least MIN_QUOTE_VOLUME, at
least 90 days traded), with BTC and stablecoins removed after the ranking, as in the round-8 basket of R9A.
"""

from __future__ import annotations

import pandas as pd

from cqs.data import okx
from cqs.data.universe import UniverseRules, eligible
from cqs.strategies import listings

OLD_LEAD = pd.Timedelta(days=30)
EVENTS_FROM = pd.Timestamp("2022-01-17", tz="UTC")     # first day of the funding files after their gap
EVENTS_UNTIL = pd.Timestamp("2025-05-28", tz="UTC")    # decision at the close of D0 + 1, entry at the D0 + 2 open
MIN_QUOTE_VOLUME = 6e6                               # 20M (R9A) x 0.32, OKX's median volume share of Binance
HEDGE = "BTC-USDT-SWAP"
STABLE = frozenset({"USDC", "USDT", "TUSD", "BUSD", "FDUSD", "USDP", "DAI", "USDE", "PYUSD", "USDD", "USTC", "UST",
                    "EURT", "USDG", "RLUSD", "USD1"})
PREFIXES = ("", "1000", "1000000", "1M")
BASKET_RULES = UniverseRules(min_age_days=90, liquidity_window_days=30, min_avg_quote_volume=MIN_QUOTE_VOLUME,
                             top_n=20, quote_asset="")


def binance_matches(tok: str, binance: set[str]) -> list[str]:
    """Binance USDT perpetuals that are the OKX token under one of the unit prefixes."""
    return [f"{p}{tok}USDT" for p in PREFIXES if f"{p}{tok}USDT" in binance]


def first_days(cd: pd.DataFrame) -> pd.DataFrame:
    """Per family (rows of `okx.contract_daily`): first traded UTC day of its first life, that contract, its type,
    the first day with any bar of that life, and the token."""
    life1 = cd[~cd["contract"].str.contains("~", regex=False)]
    t = life1[life1["n_traded"] > 0]
    first = t.sort_values(["open_time", "contract"]).groupby("family", sort=False).first()
    out = pd.DataFrame({"d0": first["open_time"], "contract": first["contract"], "type": first["type"],
                        "first_bar_day": life1.groupby("family")["open_time"].min().reindex(first.index)})
    out["token"] = [okx.token(f) for f in out.index]
    return out.sort_index()


def events(first: pd.DataFrame, binance_first: dict[str, pd.Timestamp], since: pd.Timestamp,
           until: pd.Timestamp = EVENTS_UNTIL, start: pd.Timestamp = EVENTS_FROM) -> tuple[pd.Series, dict]:
    """contract -> D0 for every R19A event, and the excluded families by reason. `since`: first complete UTC day
    of the files; a family with a bar on it is left-censored (its swap may be older)."""
    bset = set(binance_first)
    other = first[first["type"].isin(["USD", "USDC"])].groupby("token")["d0"].min()
    ev = {}
    why: dict[str, list] = {k: [] for k in ("left_censored", "before_window", "after_window", "btc", "stable",
                                             "other_margin", "renamed_token", "old_token")}
    for fam, row in first[first["type"] == "USDT"].iterrows():
        d0, tok = row["d0"], row["token"]
        if row["first_bar_day"] <= since:
            why["left_censored"].append(fam)
            continue
        if d0 < start:
            why["before_window"].append(fam)
            continue
        if d0 > until:
            why["after_window"].append(fam)
            continue
        if tok == "BTC":
            why["btc"].append(fam)
            continue
        if tok in STABLE:
            why["stable"].append(fam)
            continue
        if tok in other.index and other[tok] < d0 - OLD_LEAD:
            why["other_margin"].append(fam)
            continue
        m = binance_matches(tok, bset)
        if any(b in listings.RENAMES for b in m):
            why["renamed_token"].append(fam)
            continue
        if m and min(binance_first[b] for b in m) < d0 - OLD_LEAD:
            why["old_token"].append(fam)
            continue
        ev[row["contract"]] = pd.Timestamp(d0)
    s = pd.Series(ev, dtype=object)
    return (s.sort_values() if len(s) else s), why


def near_misses(event_contracts, binance: set[str]) -> dict[str, list[str]]:
    """Diagnostics only: event tokens with no Binance match but a Binance symbol ending in token + USDT (another
    unit prefix), listed in the report; the rule is unchanged."""
    out = {}
    for c in event_contracts:
        tok = okx.token(c)
        if binance_matches(tok, binance):
            continue
        hits = sorted(b for b in binance if b.endswith(f"{tok}USDT") and b != f"{tok}USDT")
        if hits:
            out[c] = hits
    return out


def basket(close: pd.DataFrame, quote_volume: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    """Bool day x contract: the point-in-time top 20 by volume, then BTC and stablecoins removed (as the round-8
    basket of R9A, which ranks every contract and drops BTC, index and stable contracts afterwards)."""
    b = eligible({"close": close, "quote_volume": quote_volume, "volume": volume}, BASKET_RULES)
    drop = STABLE | {"BTC"}
    return b[[c for c in b.columns if okx.token(c) not in drop and bool(b[c].any())]]
