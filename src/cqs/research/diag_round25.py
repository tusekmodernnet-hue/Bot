"""Diagnostic of round 25 (not a trial): payoff of the sold straddles against their premium at traded prices,
before the one-tick haircut and the fees, by coin, year and expiry weekday.

R25A (`run_round25`) lost after costs. This splits the loss into the premium the options carried at their traded
prices (the variance risk premium of next-day options at 08:00 UTC) and the costs the rule assumed. Nothing here is
tuned or logged as a trial; it reads the same stored rows and delivery prices as the trial.

Run: python -m cqs.research.diag_round25  -> research/results/R25A_gross_diagnostic.json
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from cqs.data import deribit_options as DO
from cqs.research import registry
from cqs.research import run_round25 as R25
from cqs.research.run_family import RESULTS_DIR
from cqs.strategies import short_straddle as SS

WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def legs(d: dict) -> pd.DataFrame:
    """One row per traded coin-day: premium at traded prices and payoff, both per coin of underlying in USD."""
    out = []
    for c in DO.COINS:
        rows, dlv = d["rows"][c], d["delivery"][c]
        for day, row in rows.iterrows():
            if not SS.traded(row):
                continue
            tau = day + SS.DAY
            if tau < R25.START or tau > R25.LAST_DAY:
                continue
            D = float(dlv.loc[tau + pd.Timedelta(hours=8)])
            k = float(row["strike"])
            prem = float(row["call_price"]) * float(row["s_call"]) + float(row["put_price"]) * float(row["s_put"])
            out.append({"coin": c, "expiry": tau, "premium_traded": prem, "payoff": abs(D - k),
                        "s": float(row["s_dec"]), "ticks": (DO.tick(row["call_price"]) * row["s_call"]
                                                             + DO.tick(row["put_price"]) * row["s_put"])})
    return pd.DataFrame(out)


def _ratio(g: pd.DataFrame) -> dict:
    p, y = g["premium_traded"].sum(), g["payoff"].sum()
    return {"straddles": int(len(g)), "payoff_over_traded_premium": float(y / p) if p > 0 else None,
            "premium_frac_mean": float((g["premium_traded"] / g["s"]).mean()),
            "payoff_frac_mean": float((g["payoff"] / g["s"]).mean()),
            "tick_over_traded_premium": float(g["ticks"].sum() / p) if p > 0 else None}


def compute(d: dict) -> dict:
    x = legs(d)
    out = {"note": "diagnostic after the R25A trial, not a trial; premiums at traded prices, before the one-tick "
                   "haircut and the fees",
           "coins": {}}
    for c, g in x.groupby("coin"):
        out["coins"][c] = {"all": _ratio(g),
                           "by_year": {str(y): _ratio(h) for y, h in g.groupby(g["expiry"].dt.year)},
                           "by_expiry_weekday": {WEEKDAYS[w]: _ratio(h) for w, h in g.groupby(g["expiry"].dt.dayofweek)}}
    big = x["payoff"] / x["s"] > 3 * x["premium_traded"] / x["s"]
    out["days_payoff_above_3x_premium"] = int(big.sum())
    out["share_of_payoff_on_those_days"] = float(x.loc[big, "payoff"].sum() / x["payoff"].sum())
    out["premium_minus_payoff_without_those_days_over_premium"] = float(
        (x.loc[~big, "premium_traded"].sum() - x.loc[~big, "payoff"].sum()) / x.loc[~big, "premium_traded"].sum())
    return out


def main() -> int:
    out = compute(R25.load())
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "R25A_gross_diagnostic.json").write_text(json.dumps(registry._clean(out), indent=1))
    print(json.dumps(registry._clean(out), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
