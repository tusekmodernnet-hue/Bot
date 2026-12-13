"""Round 34 (research/preregistration.md, "Runda 34"): R34A, a risk-parity portfolio of the three leads that share
the 2022-01-01..2025-05-31 window: R9A (pooled new-perp shorts), R21A (shorts before insider unlocks) and R24A
(cash-and-carry spot vs front quarterly). Inputs are their stored daily excess return series (excess over T-bills on
margin, net of all costs, as logged in rounds 9, 21 and 24); weights by `cqs.strategies.lead_portfolio`.

Costs x2: each component's x2 run is stored only as a summary, so its extra cost is charged as a constant daily drag
d_i = (ln(1 + TR_i) - ln(1 + TR_i,x2)) / days, and the rebalancing cost is doubled.

Run: python -m cqs.research.run_round34          -> research/results/R34A.json, R34A_daily.csv, R34_summary.json
The family is never rerun once in the registry. The runner refuses to start unless the round-34 section of the
pre-registration is committed. The report is checked to serialise before the trial is logged.
"""

from __future__ import annotations

import hashlib
import json
import sys

import numpy as np
import pandas as pd

from cqs.data import store
from cqs.research import registry, stats, walkforward
from cqs.research import run_round5 as R5
from cqs.research import run_round7 as R7
from cqs.research import run_round13 as R13
from cqs.research import run_round22 as R22
from cqs.research.run_family import RESULTS_DIR
from cqs.strategies import lead_portfolio as LP

FAMILY = "R34A"
NAME = "r34a_lead_risk_parity(lookback=180, cap=0.6)"
START, LAST_DAY = "2022-01-01", "2025-05-31"
COMPONENTS = {"R9A": "R9A_oos.csv", "R21A": "R21A_daily.csv", "R24A": "R24A_daily.csv"}
SHARPE_MIN, DSR_MIN, DD_MIN, MIN_DAYS = 1.0, 0.95, -0.25, 730
LABEL = ("Risk-parity portfolio of leads R9A, R21A, R24A (daily excess series): monthly inverse 180-day volatility "
         "weights from past data only, cap 0.6, rebalancing cost 20 bp of capital moved")
PARAMS = {"components": list(COMPONENTS), "lookback": LP.LOOKBACK, "min_obs": LP.MIN_OBS,
          "sigma_floor": LP.SIGMA_FLOOR, "cap": LP.CAP, "rebal_cost": LP.REBAL_COST, "rebalance": "monthly"}


def load_components() -> tuple[pd.DataFrame, str]:
    cols, h = {}, hashlib.sha256()
    for fam, fname in COMPONENTS.items():
        path = RESULTS_DIR / fname
        h.update(path.read_bytes())
        s = pd.read_csv(path, index_col=0).iloc[:, 0]
        s.index = pd.to_datetime(s.index, utc=True).normalize()
        cols[fam] = s
    R = pd.concat(cols, axis=1).loc[START:LAST_DAY]
    if R.isna().any().any():
        raise RuntimeError("component series do not share the window")
    return R, h.hexdigest()[:16]


def x2_drags(R: pd.DataFrame) -> dict:
    """Constant daily drag equal to each component's extra cost at x2 costs (from its stored report)."""
    out = {}
    for fam in R.columns:
        d = json.loads((RESULTS_DIR / f"{fam}.json").read_text(encoding="utf-8"))
        if fam == "R9A":
            base, x2 = d["walk_forward"]["oos"], d["walk_forward"]["oos_costs_x2"]
        else:
            base, x2 = d["excess"], d["excess_costs_x2"]
        tr = float((1 + R[fam]).prod() - 1)
        if not np.isclose(tr, base["total_return"], rtol=1e-6):
            raise RuntimeError(f"{fam}: stored series and report disagree")
        out[fam] = (np.log1p(base["total_return"]) - np.log1p(x2["total_return"])) / len(R)
    return out


def benchmarks() -> dict:
    """The registered benchmarks over 2022-01-01..2025-05-31, as stored by round 24 (same window)."""
    return json.loads((RESULTS_DIR / "R24A.json").read_text(encoding="utf-8"))["benchmarks_same_window"]


def checks(out: dict) -> dict:
    ex, x2, reg = out["excess"], out["excess_costs_x2"], out["regimes"]
    best = max(v["sharpe"] for v in out["benchmarks_same_window"].values())
    ok = R22._ok
    return {
        "days_ge_730": ex["days"] >= MIN_DAYS,
        "sharpe_ge_1": ok(ex["sharpe"], lambda x: x >= SHARPE_MIN),
        "dsr_ge_0_95": ok(out["dsr_program_null_variance"], lambda x: x >= DSR_MIN),
        "both_halves_positive": all(ok(h, lambda x: x > 0) for h in out["sharpe_halves"]),
        "max_dd_within_25pct": ok(ex["max_drawdown"], lambda x: x >= DD_MIN),
        "positive_at_costs_x2": ok(x2["total_return"], lambda x: x > 0),
        "sharpe_ge_0_bull_bear_range": all(ok(reg[k]["sharpe"], lambda x: x >= 0) for k in ("bull", "bear", "range")),
        "beats_benchmarks": ok(ex["sharpe"], lambda x: x > best),
    }


def run(log: bool = True) -> tuple[dict, pd.Series]:
    R, fp = load_components()
    W = LP.weights_path(R)
    r = LP.portfolio(R, W)
    drag = pd.Series(x2_drags(R))
    r2 = LP.portfolio(R - drag, W, rebal_cost=2 * LP.REBAL_COST)
    btc = store.load_klines("BTCUSDT", "1d").set_index("open_time")["close"]
    btc.index = pd.to_datetime(btc.index, utc=True).normalize()
    reg = walkforward.regimes(btc)
    n_prog = R22._n_program() + (1 if log else 0)
    arr = r.to_numpy()
    rq = r.copy()
    eq_cap = (R.mean(axis=1))                                   # diagnostic only, not a trial
    contrib = {c: float((W[c] * R[c]).sum()) for c in R.columns}
    out = {"family": FAMILY, "variant": NAME, "market": LABEL, "data": fp, "period": (START, LAST_DAY),
           "measure": "excess over T-bills on margin (components' own measure), weighted",
           "excess": walkforward.summary(r), "excess_costs_x2": walkforward.summary(r2),
           "x2_daily_drag": drag.to_dict(),
           "by_year": R13.by_year(r), "sharpe_halves": R22.halves(r),
           "regimes": R7._regime_ok(walkforward.by_regime(r, reg)),
           "psr_vs_0": stats.probabilistic_sharpe(arr, 0.0),
           "dsr_program_null_variance": stats.deflated_sharpe(arr, n_prog, 1.0 / R5.T_DAYS),
           "dsr_null_variance_1_over_window": stats.deflated_sharpe(arr, n_prog, 1.0 / len(arr)),
           "n_trials_program": n_prog,
           "benchmarks_same_window": benchmarks(),
           "weights": {"mean": W.mean().to_dict(), "min": W.min().to_dict(), "max": W.max().to_dict(),
                       "share_of_months_capped": {c: float((W[c].resample("MS").first() >= LP.CAP - 1e-9).mean())
                                                  for c in W.columns}},
           "rebalancing_cost_total": float(LP.REBAL_COST * (W.diff().abs().sum(axis=1).sum()
                                                            + W.iloc[0].abs().sum())),
           "contribution_sum_of_weighted_returns": contrib,
           "component_correlation": R.corr().round(4).to_dict(),
           "components": {c: walkforward.summary(R[c]) for c in R.columns},
           "diagnostic_equal_capital_not_a_trial": {"excess": walkforward.summary(eq_cap),
                                                    "by_year": R13.by_year(eq_cap)}}
    out["checks"] = checks(out)
    out["candidate"] = all(out["checks"].values())
    json.dumps(registry._clean(out))
    if log:
        m = dict(out["excess"]) | {"sharpe_excess": out["excess"]["sharpe"],
                                   "total_excess_return": out["excess"]["total_return"]}
        m = {k: v for k, v in m.items() if k not in ("start", "end")}
        registry.log_experiment(FAMILY, NAME, PARAMS | {"market": LABEL}, m, fp, (START, LAST_DAY),
                                sharpe_per_period=stats.sharpe_per_period(rq.to_numpy()))
        if R22._n_program() != n_prog:
            raise SystemExit(f"registry count {R22._n_program()} differs from the {n_prog} used for the DSR")
    return out, r


def preregistered() -> bool:
    path = RESULTS_DIR.parent / "preregistration.md"
    committed = registry._git("status", "--porcelain", "--", str(path)) == ""
    return committed and "## Runda 34" in path.read_text(encoding="utf-8")


def main(argv=None) -> int:
    if not preregistered():
        raise SystemExit("round 34 is not pre-registered in a committed research/preregistration.md")
    if registry.trial_count(FAMILY) > 0:
        print(FAMILY, "already in the registry: kept, not rerun", flush=True)
        return 0
    out, r = run()
    r.rename(FAMILY).to_csv(RESULTS_DIR / f"{FAMILY}_daily.csv")
    (RESULTS_DIR / f"{FAMILY}.json").write_text(json.dumps(registry._clean(out), indent=1, ensure_ascii=False))
    summ = {"family": FAMILY, "candidate": out["candidate"], "checks": out["checks"], "excess": out["excess"],
            "excess_costs_x2": out["excess_costs_x2"], "dsr_program_null_variance": out["dsr_program_null_variance"],
            "n_trials_program": out["n_trials_program"], "candidates": [FAMILY] if out["candidate"] else []}
    (RESULTS_DIR / "R34_summary.json").write_text(json.dumps(registry._clean(summ), indent=1, ensure_ascii=False))
    registry.log_event("round34_summary", {"candidates": summ["candidates"], "n_trials_program": out["n_trials_program"]})
    print(json.dumps(registry._clean(summ), indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
