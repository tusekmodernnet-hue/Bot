"""Round 14 (research/preregistration.md, "Runda 14"): supply dilution across the liquid universe, daily bars.

R14A  at every Sunday close, the members of the liquid universe of R8C (age >= 90 days, 30-day average quote
      volume >= 20M USDT, delisted contracts kept, no BTC, index, stablecoin or renamed contracts) that have a
      signal are ranked by the growth of their estimated circulating supply over L days (Coin Metrics CapMrktEstUSD
      / PriceUSD, usable one day after its stamp). Top quintile short, bottom quintile long, equal weights, -0.5 and
      +0.5 of equity, held until the next Sunday; no position unless both legs have 5 names with a bar.
      L in {90, 180} days.
Measured in excess of T-bills on the margin (50% of gross notional, at most the equity), as in rounds 7 to 12,
through the engine: next-day open, taker fee, slippage, actual funding, a rebalance band of 20% of each target.

Run: python -m cqs.data.coinmetrics (stores the supply), then python -m cqs.research.run_round14
     -> research/results/R14A.json, R14A_oos.csv, R14_summary.json
A family already in the registry is never rerun. The runner refuses to start unless the round-14 section of the
pre-registration is committed, and refuses a family whose contracts lack funding data.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from cqs.data import coinmetrics as CM
from cqs.data.universe import UniverseRules, daily_panel, eligible
from cqs.research import metrics_window, registry
from cqs.research import panel as panel_mod
from cqs.research import run_round7 as R7
from cqs.research import run_round8 as R8
from cqs.research.run_ext import _name
from cqs.research.run_family import COSTS, RESULTS_DIR, evaluate_runs
from cqs.research.run_round3 import DEV_END
from cqs.strategies import dilution, listings, supply

BAND_REL = 0.20
OOS_START = "2022-01-01"
RESEARCH_END = "2025-06-01"            # exclusive
LOOKBACKS = (90, 180)
GRIDS = {"R14A": ("r14a_supply_dilution", [dict(lookback=90), dict(lookback=180)])}
LABELS = {"R14A": "liquid universe (age >= 90d, 20M, no BTC): top quintile of estimated circulating supply growth "
                  "over L days short, bottom quintile long, equal weights -0.5/+0.5, weekly membership, 1d"}
COMPARE = ("R8C", "R9A")               # daily OOS series this round is correlated with (diagnostic)


def load_r14a() -> dict:
    first_perp, first_spot = R7.listing_dates()
    syms = [s for s in sorted(first_perp) if s not in supply.EXCLUDED]
    uni = eligible(daily_panel(syms), UniverseRules(top_n=None))
    members = [c for c in uni.columns if c != listings.HEDGE and bool(uni[c].any())]
    load = members + [listings.HEDGE]
    p = panel_mod.load(load)
    uni = uni.reindex(index=p.close.index, columns=p.close.columns, fill_value=False).fillna(False).astype(bool)
    uni[listings.HEDGE] = False
    cmap = CM.load_map()
    S = CM.usable(CM.estimated_supply(CM.load_supply()))
    growth = {L: dilution.contract_growth(S, cmap, members, p.close.index, L) for L in LOOKBACKS}
    birth = supply.token_birth(first_perp, first_spot)
    age = supply.age_days(p.close.index, {s: birth.get(s) for s in members})
    cov = {str(L): {"full": dilution.coverage(uni, g), "oos": dilution.coverage(uni, g, OOS_START, RESEARCH_END)}
           for L, g in growth.items()}
    missing = [s for s in members if s not in p.funding.columns]
    return dict(p=p, bars=(p.open, p.high, p.low, p.close), universe=uni, growth=growth, age=age,
                rf=R7.rf_daily(p.close.index), costs=R8._costs(),
                fingerprint=R7._fp(R8._paths(load) + [CM.supply_path()]), missing_funding=missing, coverage=cov,
                unmapped=sorted(c for c in members if c not in cmap))


def leg_stats(W: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, growth: pd.DataFrame,
              age: pd.DataFrame | None) -> dict:
    """Decision diagnostics (no returns): legs on days with positions, and the signal and token age in each leg."""
    on = (W != 0).any(axis=1)
    sun = W.index[(W.index.dayofweek == 6) & on.to_numpy()]
    out = {"days_with_positions": float(on.mean()),
           "mean_short_names": float((W < 0).sum(axis=1)[on].mean()) if on.any() else 0.0,
           "mean_long_names": float((W > 0).sum(axis=1)[on].mean()) if on.any() else 0.0,
           "mean_gross": float(W.abs().sum(axis=1)[on].mean()) if on.any() else 0.0}
    G = growth.reindex(index=W.index, columns=W.columns)
    for leg, m in (("short", high), ("long", low)):
        M = m.reindex(index=W.index, columns=W.columns, fill_value=False).loc[sun]
        g = G.loc[sun].where(M).stack()
        out[f"{leg}_growth_median"] = float(g.median()) if len(g) else None
        if age is not None:
            a = age.reindex(index=W.index, columns=W.columns).loc[sun].where(M).stack()
            out[f"{leg}_age_days_median"] = float(a.median()) if len(a) else None
        prev = M.shift(1, fill_value=False)
        kept = (M & prev).sum(axis=1)
        out[f"{leg}_weekly_kept_share"] = float((kept / prev.sum(axis=1).where(prev.sum(axis=1) > 0)).mean()) \
            if len(M) > 1 else None
    return out


def gross_by_leg(W: pd.DataFrame, open_: pd.DataFrame, start=OOS_START, end=RESEARCH_END) -> dict:
    """Approximate gross P&L of each leg, as a fraction of equity summed over days: the weight decided at the close of
    day i-1 earns the open-to-open return from day i to day i+1. Costs and funding are left out (diagnostic)."""
    O = open_.reindex(index=W.index, columns=W.columns)
    r = (O.shift(-1) / O - 1.0).fillna(0.0)
    held = W.shift(1).fillna(0.0)
    m = (W.index >= pd.Timestamp(start, tz="UTC")) & (W.index < pd.Timestamp(end, tz="UTC"))
    pnl = (held * r)[m]
    out = {}
    for leg, mask in (("short", held[m] < 0), ("long", held[m] > 0)):
        s = pnl.where(mask).sum(axis=1)
        out[leg] = {"total": float(s.sum()), "by_year": {str(y): float(v) for y, v in s.groupby(s.index.year).sum().items()}}
    return out


def r14a_runs(d: dict):
    fname, grid = GRIDS["R14A"]
    p = d["p"]
    runs, stats_ = [], {}
    for params in grid:
        g = d["growth"][params["lookback"]]
        W, (high, low) = dilution.r14a(d["universe"], g, p.close)
        W = W.reindex(columns=p.close.columns, fill_value=0.0)
        name = _name(fname, params)
        runs.append((name, params, W, None))
        stats_[name] = leg_stats(W, high, low, g, d.get("age")) | {"gross_by_leg_oos": gross_by_leg(W, p.open)}
    return runs, stats_


LOADERS = {"R14A": (load_r14a, r14a_runs)}


def by_year(r: pd.Series) -> dict:
    return {str(y): float((1 + v).prod() - 1) for y, v in r.groupby(r.index.year)}


def correlations(oos: pd.Series) -> dict:
    out = {}
    for fam in COMPARE:
        path = RESULTS_DIR / f"{fam}_oos.csv"
        if not path.exists():
            continue
        other = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
        a, b = oos.align(other, join="inner")
        out[fam] = {"days": int(len(a)), "corr": float(np.corrcoef(a, b)[0, 1]) if len(a) > 30 else None}
    return out


def run_family(fam: str, d: dict, log: bool = True):
    runs, decision_stats = LOADERS[fam][1](d)
    p = d["p"]
    out = evaluate_runs(fam, runs, d["bars"], p.funding, p.close[listings.HEDGE], LABELS[fam], d["fingerprint"],
                        log=log, rebalance_band=0.0, costs=d["costs"],
                        return_adjust=lambda res: R7.tbill_on_margin(res, d["rf"]), keep_series=True,
                        engine_kwargs={"rebalance_band_rel": BAND_REL})
    oos = out.pop("_oos")
    out.pop("_oos_x2", None)
    out["decisions"] = decision_stats
    out["measure"] = "excess over T-bills on margin"
    out["rebalance"] = f"band {BAND_REL:.0%} of each target notional; entries and exits always trade"
    out["coverage"] = d.get("coverage")
    out["unmapped_members"] = d.get("unmapped", [])
    if len(oos):
        out["oos_by_year"] = by_year(oos)
        out["correlation_oos"] = correlations(oos)
        out["benchmarks_same_window"] = metrics_window.benchmarks_in_window(str(oos.index[0].date()), DEV_END, COSTS)
    return out, oos


def preregistered() -> bool:
    path = RESULTS_DIR.parent / "preregistration.md"
    committed = registry._git("status", "--porcelain", "--", str(path)) == ""
    return committed and "## Runda 14" in path.read_text(encoding="utf-8")


def _done(fam: str) -> bool:
    return registry.trial_count(fam) > 0


def main(argv=None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if not preregistered():
        raise SystemExit("round 14 is not pre-registered in a committed research/preregistration.md")
    fams = args or list(GRIDS)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ran = False
    for fam in fams:
        if _done(fam):
            print(fam, "already in the registry: kept, not rerun", flush=True)
            continue
        t0 = time.time()
        d = LOADERS[fam][0]()
        if d["missing_funding"]:
            raise SystemExit(f"{fam}: no funding data for {len(d['missing_funding'])} contracts, "
                             f"e.g. {d['missing_funding'][:5]}")
        out, o = run_family(fam, d)
        o.rename(fam).to_csv(RESULTS_DIR / f"{fam}_oos.csv")
        (RESULTS_DIR / f"{fam}.json").write_text(json.dumps(registry._clean(out), indent=1, ensure_ascii=False))
        print(fam, f"{time.time() - t0:.0f}s", "OOS:", out["walk_forward"]["oos"], "PBO:", out["pbo"], flush=True)
        ran = True
    if (ran or not (RESULTS_DIR / "R14_summary.json").exists()) and \
            all(_done(f) and (RESULTS_DIR / f"{f}_oos.csv").exists() for f in GRIDS):
        results = {f: json.loads((RESULTS_DIR / f"{f}.json").read_text()) for f in GRIDS}
        oos = {f: pd.read_csv(RESULTS_DIR / f"{f}_oos.csv", index_col=0, parse_dates=True).iloc[:, 0] for f in GRIDS}
        summ = R7.summarize(results, oos)
        (RESULTS_DIR / "R14_summary.json").write_text(json.dumps(registry._clean(summ), indent=1, ensure_ascii=False))
        registry.log_event("round14_summary", {"candidates": summ["candidates"],
                                               "n_trials_program": summ["n_trials_program"]})
        print("candidates:", summ["candidates"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
