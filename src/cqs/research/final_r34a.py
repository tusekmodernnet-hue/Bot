"""Final test of R34A on the holdout (research/preregistration.md, "Test końcowy R34A").

R34A (round 34) is the risk-parity portfolio of R9A, R21A and R24A. It failed only the DSR check; the owner chose on
2026-12-13 to open the holdout once for it. The components are recomputed by their registered code over one
continuous period ending at the end of the holdout, with every rule unchanged:
- R9A: the three stop variants (none, 0.5, 1.0) simulated from the first stored bar, stitched by the same walk-forward
  (24 months train, 3 months test, windows from 2020-01-01) that produced research/results/R9A_oos.csv;
- R21A: round 21's rule with the last event day moved to the end of the holdout;
- R24A: round 24's Binance rule with the last decision day moved to the end of the holdout.
The portfolio's weights (`cqs.strategies.lead_portfolio`) run over the stored research series followed by the
recomputed holdout series, so the first holdout month is weighted from research data only.

Two steps:
  python -m cqs.research.final_r34a reproduce
      holdout closed: recomputes the three components on 2022-01-01..2025-05-31 from the rebuilt data and compares
      them with the stored series -> research/results/FINAL_R34A_reproduction.json. The final test refuses to run
      unless every component reproduces (correlation >= 0.999 and Sharpe within 0.02).
  CQS_ALLOW_HOLDOUT=1 python -m cqs.research.final_r34a run --approval "<the owner's words and date>"
      -> research/results/FINAL_R34A.json, FINAL_R34A_holdout.csv and a "final_test_r34a" event. Never repeated.
Pass (pre-registered): on 2025-06-01..2026-11-23 the portfolio's excess Sharpe >= 1.0, max drawdown no worse than
-25% and Sharpe at costs x2 > 0.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time

import numpy as np
import pandas as pd

from cqs import config
from cqs.backtest import engine
from cqs.data import coinmetrics as CM
from cqs.data import guard
from cqs.research import metrics_window, registry, stats, walkforward
from cqs.research import final_r9a as F9
from cqs.research import run_round7 as R7
from cqs.research import run_round8 as R8
from cqs.research import run_round13 as R13
from cqs.research import run_round21 as R21
from cqs.research import run_round24 as R24
from cqs.research import run_round34 as R34
from cqs.research.run_family import COSTS, RESULTS_DIR, _daily_net
from cqs.strategies import lead_portfolio as LP
from cqs.strategies import listing_risk, listings, supply
from cqs.strategies import unlocks as U

HEADING = "## Test końcowy R34A"
EVENT = "final_test_r34a"
SHARPE_MIN, MAX_DD = 1.0, -0.25
DEV_START, DEV_END = pd.Timestamp("2022-01-01", tz="UTC"), pd.Timestamp("2025-05-31", tz="UTC")
HOLD_START = config.HOLDOUT_START
HOLD_END = config.HOLDOUT_END.normalize()
WF_START = pd.Timestamp("2020-01-01", tz="UTC")
STOPS = (None, 0.5, 1.0)
R9_BAND = 0.20                                # round 9's rebalance band
REPRO_CORR, REPRO_SHARPE = 0.999, 0.02
REPRO_FILE = "FINAL_R34A_reproduction.json"


@contextlib.contextmanager
def patched(module, **values):
    old = {k: getattr(module, k) for k in values}
    for k, v in values.items():
        setattr(module, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(module, k, v)


# ------------------------------------------------------------------ components
def r9a(last_day: pd.Timestamp) -> tuple[pd.Series, pd.Series, list]:
    first_perp, first_spot = R7.listing_dates()
    ev7 = listings.new_token_events(first_perp, first_spot, R7.LISTINGS_AFTER, last_day)
    ev8, _, _ = R8.r8b_events(first_perp, first_spot, last_day)
    d = R8._event_family(listing_risk.pooled_events(ev7, ev8), universe=F9.all_perps())
    if d["missing_funding"]:
        raise SystemExit(f"R9A: no funding data for {d['missing_funding'][:5]}")
    p = d["p"]
    D, D2 = {}, {}
    for k in STOPS:
        W, _, _ = listing_risk.r9a(p.open, p.close, p.quote_volume, d["events"], d["basket"], k)
        W = W.reindex(columns=p.close.columns, fill_value=0.0)
        name = f"r9a_pooled_listing_shorts_stop(stop={k})"
        for scale, out in ((1.0, D), (2.0, D2)):
            cm = d["costs"] if scale == 1.0 else d["costs"].scaled(scale)
            res = engine.run(p.open, p.high, p.low, p.close, W, cm, funding=p.funding,
                             rebalance_band_rel=R9_BAND)
            out[name] = _daily_net(res) - R7.tbill_on_margin(res, d["rf"]).reindex(_daily_net(res).index).fillna(0.0)
    D = pd.DataFrame(D).dropna(how="all").fillna(0.0)
    D2 = pd.DataFrame(D2).reindex_like(D).fillna(0.0)
    active = (D != 0).any(axis=1)
    D, D2 = D.loc[active.idxmax():], D2.loc[active.idxmax():]
    oos, choices = walkforward.select_oos(D, start=WF_START)
    oos2 = pd.concat([D2.loc[(D2.index >= ch["test_start"]) & (D2.index < ch["test_end"]), ch["variant"]]
                      for ch in choices])
    return oos.loc[DEV_START:last_day], oos2.loc[DEV_START:last_day], choices


def r21a(last_day: pd.Timestamp) -> tuple[pd.Series, pd.Series, dict]:
    with patched(R21, LAST_DAY=last_day), patched(R7, _top50=F9.all_perps):
        d = R21.load_r21a()
    p, ev = d["p"], d["events"]
    if d["missing_funding"]:
        raise SystemExit(f"R21A: no funding data for {d['missing_funding'][:5]}")
    el = ev[ev["eligible"]].reset_index(drop=True)
    held, stops, counts = U.held_shorts(p.open, p.close, el)
    W = supply.basket_weights(held, d["basket"], p.close, U.SIZE).reindex(columns=p.close.columns, fill_value=0.0)
    traded = [c for c in W.columns if bool((W[c] != 0).any())]
    W = W[traded]
    O, H, L, C = (x.reindex(columns=W.columns) for x in (p.open, p.high, p.low, p.close))
    F = p.funding.reindex(columns=W.columns)
    res = engine.run(O, H, L, C, W, d["costs"], funding=F, rebalance_band_rel=R21.BAND_REL)
    res2 = engine.run(O, H, L, C, W, d["costs"].scaled(2), funding=F, rebalance_band_rel=R21.BAND_REL)
    r = R13.excess_daily(res, d["rf"]).loc[DEV_START:last_day]
    r2 = R13.excess_daily(res2, d["rf"]).loc[DEV_START:last_day]
    E = el["E"]
    info = {"eligible_events": int(len(el)), "eligible_events_in_holdout_window": int((E >= HOLD_START).sum()),
            "unmapped_supply": d["unmapped_supply"], "stops": len(stops)}
    return r, r2, info


def r24a(last_day: pd.Timestamp) -> tuple[pd.Series, pd.Series, dict]:
    with patched(R24, LAST_DAY=last_day):
        vb = R24.load_binance()
        rf = R7.rf_daily(vb.index)
        W, plans, res, res2, r, r2 = R24.simulate(vb, rf)
        ps = R24.plan_summary(plans)
    return r, r2, {"entries_total": int(sum(v["actions"]["enter"] for v in ps.values())), "by_coin": ps}


def components(last_day: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    r9, r9x2, choices = r9a(last_day)
    r21, r21x2, i21 = r21a(last_day)
    r24, r24x2, i24 = r24a(last_day)
    idx = pd.date_range(DEV_START, last_day, freq="D", tz="UTC")
    R = pd.DataFrame({"R9A": r9, "R21A": r21, "R24A": r24}).reindex(idx)
    R2 = pd.DataFrame({"R9A": r9x2, "R21A": r21x2, "R24A": r24x2}).reindex(idx)
    info = {"R9A_choices": choices, "R21A": i21, "R24A": i24,
            "missing_days": {c: int(R[c].isna().sum()) for c in R.columns}}
    return R, R2, info


def supply_symbols() -> list[str]:
    """The contracts whose Coin Metrics supply is stored: `python -m cqs.data.coinmetrics`'s default (round 14),
    the liquid contracts of round 10, computed on the data the guard allows."""
    from cqs.research.run_round10 import liquid_contracts
    return liquid_contracts()


# ------------------------------------------------------------------ reproduction (holdout closed)
def compare(recomputed: pd.DataFrame, stored: pd.DataFrame) -> dict:
    out = {}
    for c in stored.columns:
        a = pd.concat([recomputed[c].rename("a"), stored[c].rename("b")], axis=1).loc[DEV_START:DEV_END]
        corr = float(a["a"].corr(a["b"]))
        sa, sb = walkforward.ann_sharpe(a["a"].fillna(0.0)), walkforward.ann_sharpe(a["b"])
        out[c] = {"days": int(len(a)), "missing": int(a["a"].isna().sum()), "correlation": corr,
                  "sharpe_recomputed": sa, "sharpe_stored": sb, "max_abs_diff": float((a["a"] - a["b"]).abs().max()),
                  "ok": bool(a["a"].notna().all() and corr >= REPRO_CORR and abs(sa - sb) <= REPRO_SHARPE)}
    return out


def reproduce() -> dict:
    if guard.holdout_open():
        raise SystemExit("reproduction runs with the holdout closed")
    stored, _ = R34.load_components()
    R, _, info = components(DEV_END)
    out = {"comparison": compare(R, stored), "R9A_choices_match": None}
    stored_choices = json.loads((RESULTS_DIR / "R9A.json").read_text())["walk_forward"]["choices"]
    got = [(c["test_start"], c["variant"]) for c in info["R9A_choices"]]
    want = [(c["test_start"], c["variant"]) for c in stored_choices]
    out["R9A_choices_match"] = got[:len(want)] == want
    out["ok"] = bool(all(v["ok"] for v in out["comparison"].values()) and out["R9A_choices_match"])
    out["code"] = registry._code_version()
    (RESULTS_DIR / REPRO_FILE).write_text(json.dumps(registry._clean(out), indent=1))
    return out


# ------------------------------------------------------------------ final test
def verdict(r: pd.Series, r2: pd.Series) -> dict:
    s = walkforward.summary(r)
    s2 = walkforward.ann_sharpe(r2)
    checks = {"sharpe_ge_1": bool(s["sharpe"] >= SHARPE_MIN), "max_dd_within_25pct": bool(s["max_drawdown"] >= MAX_DD),
              "positive_sharpe_at_costs_x2": bool(s2 > 0)}
    return {"holdout": s, "sharpe_costs_x2": s2, "holdout_costs_x2": walkforward.summary(r2), "checks": checks,
            "passed": all(checks.values())}


def portfolio_holdout(stored: pd.DataFrame, H: pd.DataFrame, H2: pd.DataFrame, stored_x2: pd.DataFrame):
    full = pd.concat([stored, H.loc[HOLD_START:]])
    W = LP.weights_path(full)
    r = LP.portfolio(full, W).loc[HOLD_START:]
    full2 = pd.concat([stored_x2, H2.loc[HOLD_START:]])
    r2 = LP.portfolio(full2, W, rebal_cost=2 * LP.REBAL_COST).loc[HOLD_START:]
    return r, r2, W.loc[HOLD_START:]


def by_month(r: pd.Series) -> dict:
    return {str(k.date())[:7]: float(v) for k, v in (1 + r).groupby(r.index.to_period("M").to_timestamp()).prod()
            .sub(1).items()}


def preregistered() -> bool:
    path = RESULTS_DIR.parent / "preregistration.md"
    committed = registry._git("status", "--porcelain", "--", str(path)) == ""
    return committed and HEADING in path.read_text(encoding="utf-8")


def _already_run() -> bool:
    return any(x.get("type") == "event" and x.get("event") == EVENT for x in registry.read())


def run_final(approval: str) -> dict:
    if not preregistered():
        raise SystemExit("the final test of R34A is not pre-registered in a committed research/preregistration.md")
    if registry._code_version().get("dirty"):
        raise SystemExit("commit the code first: the registry must record the exact version")
    if _already_run():
        raise SystemExit("the final test of R34A already ran: it is never repeated")
    rep = json.loads((RESULTS_DIR / REPRO_FILE).read_text()) if (RESULTS_DIR / REPRO_FILE).exists() else {}
    if not rep.get("ok"):
        raise SystemExit("the components did not reproduce on research data: the final test does not run")
    stored, _ = R34.load_components()
    drag = pd.Series(R34.x2_drags(stored))
    stored_x2 = stored - drag
    with guard.final_test(f"R34A final test, approved by the owner: {approval}"):
        supply_manifest = CM.download(supply_symbols(), log=print)   # Coin Metrics supply through the holdout
        H, H2, info = components(HOLD_END)
        if H.loc[HOLD_START:].isna().any().any():
            raise SystemExit(f"holdout days missing in a component: {info['missing_days']}")
        r, r2, W = portfolio_holdout(stored, H, H2, stored_x2)
        out = verdict(r, r2)
        hc = {c: walkforward.summary(H.loc[HOLD_START:, c]) for c in H.columns}
        hc2 = {c: walkforward.ann_sharpe(H2.loc[HOLD_START:, c]) for c in H2.columns}
        out |= {"strategy": R34.NAME, "approval": approval, "window": [str(HOLD_START.date()), str(HOLD_END.date())],
                "measure": "excess over T-bills on margin (components' own measure), weighted",
                "rule": {"sharpe_min": SHARPE_MIN, "max_dd": MAX_DD, "costs_x2_sharpe_gt": 0.0},
                "components_holdout": hc, "components_sharpe_costs_x2": hc2,
                "components_dev_reproduction_in_this_run": compare(H, stored),
                "component_correlation_holdout": H.loc[HOLD_START:].corr().round(4).to_dict(),
                "weights_holdout": {"mean": W.mean().to_dict(), "first": W.iloc[0].to_dict(),
                                    "last": W.iloc[-1].to_dict()},
                "by_month": by_month(r), "psr_vs_0": stats.probabilistic_sharpe(r.to_numpy(), 0.0),
                "info": info, "supply_last_day": supply_manifest.get("last_day"),
                "benchmarks_same_window": metrics_window.benchmarks_in_window(str(HOLD_START.date()),
                                                                              str(HOLD_END.date()), COSTS)}
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        pd.concat([r.rename("R34A"), H.loc[HOLD_START:]], axis=1).to_csv(RESULTS_DIR / "FINAL_R34A_holdout.csv")
        (RESULTS_DIR / "FINAL_R34A.json").write_text(json.dumps(registry._clean(out), indent=1, ensure_ascii=False))
        registry.log_event(EVENT, registry._clean({k: out[k] for k in ("strategy", "holdout", "sharpe_costs_x2",
                                                                       "checks", "passed", "approval")}))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["reproduce", "run"])
    ap.add_argument("--approval", default="")
    a = ap.parse_args(argv)
    t0 = time.time()
    if a.step == "reproduce":
        out = reproduce()
        print(json.dumps(registry._clean(out), indent=1), flush=True)
        return 0 if out["ok"] else 1
    if len(a.approval.strip()) < 10:
        raise SystemExit("quote the owner's approval (at least 10 characters)")
    out = run_final(a.approval.strip())
    print("R34A final test", f"{time.time() - t0:.0f}s", "passed:", out["passed"], out["holdout"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
