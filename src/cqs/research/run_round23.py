"""Round 23 (research/preregistration.md, "Runda 23"): the CTREND trend factor on Binance perpetuals.

R23A  At every Sunday close the members of R14A's liquid universe (age >= 90 days, 30-day average quote volume
      >= 20M USDT, delisted contracts kept, no BTC, index, stablecoin or renamed contracts) are ranked by CTREND
      (`cqs.strategies.ctrend`: 28 technical indicators combined by rolling 52-week Fama-MacBeth regressions and a
      non-negative elastic net, Fieberg et al. 2025): top quintile long, bottom quintile short, equal weights
      +0.5 / -0.5 of equity, held until the next Sunday. One trial.
The model is estimated on the universe's history from 2020 on; the first decision of the trial is the Sunday
2022-06-05, after the end of the paper's sample (May 2022). Measured in excess of T-bills on the margin (50% of gross
notional, at most the equity) from 2022-06-06 to 2025-05-31, through the engine: next-day open, taker fee, 10 bp
slippage (2 bp BTC and ETH), actual funding, rebalance band 20%.

Run: python -m cqs.research.run_round23 report   (facts checked before the pre-registration: no returns, no model)
     python -m cqs.research.run_round23          -> research/results/R23A.json, R23A_daily.csv, R23_summary.json
The family is never rerun once in the registry. The runner refuses to start unless the round-23 section of the
pre-registration is committed and refuses traded contracts without funding data. The report is checked to
serialise before the trial is logged.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from cqs.backtest import engine, metrics
from cqs.research import metrics_window, registry, stats, walkforward
from cqs.research import panel as panel_mod
from cqs.research import run_round5 as R5
from cqs.research import run_round7 as R7
from cqs.research import run_round8 as R8
from cqs.research import run_round13 as R13
from cqs.research import run_round22 as R22
from cqs.research.run_ext import _name
from cqs.research.run_family import COSTS as BENCH_COSTS
from cqs.research.run_family import RESULTS_DIR
from cqs.strategies import ctrend as CT
from cqs.strategies import listings

FAMILY = "R23A"
PARAMS = dict(indicators=len(CT.NAMES), window=CT.WINDOW, min_obs=CT.MIN_OBS, trunc=list(CT.TRUNC), alpha=CT.ALPHA,
              n_lambda=CT.N_LAMBDA, lambda_ratio=CT.LAMBDA_RATIO, q=CT.Q, leg=CT.LEG, min_names=CT.MIN_NAMES)
NAME = _name("r23a_ctrend", dict(window=CT.WINDOW, q=CT.Q))
BAND_REL = 0.20
TRAIN_START = pd.Timestamp("2020-01-01", tz="UTC")       # first day of the universe
FIRST_DECISION = pd.Timestamp("2022-06-05", tz="UTC")    # first Sunday after the paper's sample (04.2015-05.2022)
START = pd.Timestamp("2022-06-06", tz="UTC")
LAST_DAY = pd.Timestamp("2025-05-31", tz="UTC")
SHARPE_MIN = 1.0
DSR_MIN = 0.95
DD_MIN = -0.25
MIN_REBALANCES = 130                                     # Sundays with positions (of 156 decisions)
COMPARE = ("R9A_oos.csv", "R14A_oos.csv", "R21A_daily.csv", "R22A_daily.csv")
LABEL = ("R14A liquid universe (age >= 90d, 20M, no BTC): weekly CTREND (28 technical indicators, 52-week "
         "Fama-MacBeth slopes, non-negative elastic net 0.5 with AICc) top quintile long, bottom quintile short, "
         "equal weights +0.5/-0.5, 1d")


# ------------------------------------------------------------------ data
def load_r23a() -> dict:
    uni = R22.universe()
    span = uni.loc[TRAIN_START:LAST_DAY]
    members = [c for c in span.columns if bool(span[c].any())]
    load = members + [listings.HEDGE]
    p = panel_mod.load(load)
    uni = uni.reindex(index=p.close.index, columns=p.close.columns, fill_value=False).fillna(False).astype(bool)
    uni[listings.HEDGE] = False
    days = p.close.loc[TRAIN_START:LAST_DAY].index
    sun = CT.sundays(days)
    return dict(p=p, universe=uni, sundays=sun, rf=R7.rf_daily(p.close.index), costs=R8._costs(),
                btc=p.close[listings.HEDGE], fingerprint=R7._fp(R8._paths(load)), members=members,
                missing_funding=[s for s in members if s not in p.funding.columns])


def weekly_inputs(d: dict) -> dict:
    """Indicators (daily), scaled ranks, members and estimation targets on the Sundays from TRAIN_START."""
    p, sun = d["p"], d["sundays"]
    cols = [c for c in d["members"] if c in p.close.columns]
    O, H, L, C = (x[cols] for x in (p.open, p.high, p.low, p.close))
    V = p.quote_volume[cols]
    ind = CT.indicators(O, H, L, C, V)
    mem = d["universe"].loc[sun, cols]
    z = {j: CT.rank_scale(f.loc[sun], mem) for j, f in ind.items()}
    ret = CT.weekly_returns(C.loc[sun])
    mem_prev = mem.shift(1, fill_value=False).astype(bool)
    target = CT.estimation_target(ret, mem_prev)
    return dict(indicators=ind, members=mem, z=z, ret=ret, members_prev=mem_prev, target=target)


def facts(d: dict, w: dict | None = None) -> dict:
    """Facts checked before the pre-registration: universe size, data coverage of the indicators and the first
    week the model can be estimated. No return value and no model output is used (only whether a weekly
    return exists)."""
    w = w or weekly_inputs(d)
    mem, ind = w["members"], w["indicators"]
    sun = mem.index
    win = (sun >= FIRST_DECISION) & (sun <= LAST_DAY)
    n_mem = mem.sum(axis=1)
    has_ret = (w["members_prev"] & w["ret"].notna()).sum(axis=1)
    enough = has_ret >= CT.MIN_OBS
    run = enough.astype(int).groupby((~enough).cumsum()).cumsum()        # consecutive weeks with a regression
    first_model = run.index[run >= CT.WINDOW]
    cover = {}
    M = mem.loc[win]
    for j, f in ind.items():
        v = f.loc[sun].loc[win].where(M)
        cover[j] = float(v.notna().sum().sum() / max(M.sum().sum(), 1))
    allv = np.logical_and.reduce([ind[j].loc[sun].loc[win].where(M).notna().to_numpy() for j in ind])
    return {"contracts_loaded": len(d["members"]), "missing_funding": d["missing_funding"],
            "sundays_in_window": int(win.sum()), "member_sundays_in_window": int(M.sum().sum()),
            "mean_members_per_sunday": float(n_mem[win].mean()),
            "min_members_per_sunday": int(n_mem[win].min()),
            "first_sunday_with_min_obs": str(enough.index[enough.to_numpy()].min().date()) if enough.any() else None,
            "first_sunday_model_estimable": str(first_model.min().date()) if len(first_model) else None,
            "weeks_in_window_without_regression": int((~enough[win]).sum()),
            "indicator_coverage_in_window": cover,
            "share_of_members_with_all_28": float(allv.sum() / max(M.to_numpy().sum(), 1))}


# ------------------------------------------------------------------ diagnostics
def sunday_spearman(signal: pd.DataFrame, members: pd.DataFrame, ret: pd.DataFrame, start=START,
                    end=LAST_DAY, min_n: int = 10) -> dict:
    """Weekly Spearman correlation across members between `signal` at a Sunday close and `ret` on that Sunday."""
    ics = []
    for t in signal.index[(signal.index >= start - pd.Timedelta(days=1)) & (signal.index <= end)]:
        m = members.loc[t]
        cols = [c for c in m.index[m.to_numpy(dtype=bool)] if c in signal.columns and c in ret.columns]
        a = pd.concat([signal.loc[t, cols].rename("s"), ret.loc[t, cols].rename("r")], axis=1).dropna()
        if len(a) >= min_n:
            ics.append((t, float(a["s"].rank().corr(a["r"].rank()))))
    if not ics:
        return {"weeks": 0}
    s = pd.Series(dict(ics))
    t_stat = float(s.mean() / (s.std(ddof=1) / np.sqrt(len(s)))) if len(s) > 2 and s.std(ddof=1) > 0 else None
    return {"weeks": int(len(s)), "mean": float(s.mean()), "t": t_stat, "share_positive": float((s > 0).mean()),
            "by_year": {str(y): float(v.mean()) for y, v in s.groupby(s.index.year)}}


def selection_summary(sel: pd.DataFrame) -> dict:
    s = sel.loc[FIRST_DECISION:LAST_DAY]
    k = s.sum(axis=1)
    return {"decision_weeks": int(len(s)), "weeks_with_empty_selection": int((k == 0).sum()),
            "mean_selected": float(k.mean()) if len(k) else 0.0,
            "share_selected": {j: float(v) for j, v in s.mean().sort_values(ascending=False).items()}}


def correlations(r: pd.Series) -> dict:
    out = {}
    for fname in COMPARE:
        path = RESULTS_DIR / fname
        if not path.exists():
            continue
        s = pd.read_csv(path, index_col=0).iloc[:, 0]
        s.index = pd.to_datetime(s.index, utc=True).normalize()
        a = pd.concat([r.rename("a"), s.rename("b")], axis=1, join="inner").dropna()
        out[fname.split("_")[0]] = {"common_days": int(len(a)),
                                    "correlation": float(a["a"].corr(a["b"])) if len(a) > 30 else None}
    return out


def checks(out: dict) -> dict:
    """Pre-registered candidate checks of round 23 (all must hold)."""
    ex, x2 = out["excess"] or {}, out["excess_costs_x2"] or {}
    reg = out.get("regimes") or {}
    best = max((v["sharpe"] for v in (out.get("benchmarks_same_window") or {}).values()
                if v.get("sharpe") is not None and np.isfinite(v["sharpe"])), default=np.nan)
    sr = ex.get("sharpe")
    ok = R22._ok
    return {
        "rebalances_ge_130": out["decisions"]["rebalances_with_positions"] >= MIN_REBALANCES,
        "sharpe_ge_1": ok(sr, lambda x: x >= SHARPE_MIN),
        "dsr_ge_0_95": ok(out.get("dsr_program_null_variance"), lambda x: x >= DSR_MIN),
        "both_halves_positive": all(ok(h, lambda x: x > 0) for h in out["sharpe_halves"]),
        "max_dd_within_25pct": ok(ex.get("max_drawdown"), lambda x: x >= DD_MIN),
        "positive_at_costs_x2": ok(x2.get("total_return"), lambda x: x > 0),
        "sharpe_ge_0_bull_bear_range": all(ok((reg.get(k) or {}).get("sharpe"), lambda x: x >= 0)
                                           for k in ("bull", "bear", "range")),
        "beats_benchmarks": ok(sr, lambda x: np.isfinite(best) and x > best),
    }


# ------------------------------------------------------------------ run
def run(d: dict, log: bool = True) -> tuple[dict, pd.Series]:
    """Computes the trial, checks that its report serialises, then logs it (when `log`)."""
    p = d["p"]
    w = weekly_inputs(d)
    fc, sel = CT.ctrend_forecasts(w["z"], w["target"], from_week=FIRST_DECISION)
    fc = fc.loc[:LAST_DAY]
    long_, short = CT.legs(fc, w["members"], p.close.index)
    W = CT.weights(long_, short, p.close.reindex(columns=long_.columns))
    W.loc[W.index < FIRST_DECISION] = 0.0
    W = W.reindex(columns=p.close.columns, fill_value=0.0)
    traded = [c for c in W.columns if bool((W[c] != 0).any())]
    missing = [c for c in traded if c not in p.funding.columns]
    if missing:
        raise SystemExit(f"R23A: no funding data for {len(missing)} traded contracts, e.g. {missing[:5]}")
    W = W[traded] if traded else W.iloc[:, :0]
    O, H, L, C = (x.reindex(columns=W.columns) for x in (p.open, p.high, p.low, p.close))
    F = p.funding.reindex(columns=W.columns)
    res = engine.run(O, H, L, C, W, d["costs"], funding=F, rebalance_band_rel=BAND_REL)
    res2 = engine.run(O, H, L, C, W, d["costs"].scaled(2), funding=F, rebalance_band_rel=BAND_REL)
    r = R13.excess_daily(res, d["rf"]).loc[START:LAST_DAY]
    r2 = R13.excess_daily(res2, d["rf"]).loc[START:LAST_DAY]
    m = metrics.compute(res)
    m["sharpe_excess"] = walkforward.ann_sharpe(r)
    m["total_excess_return"] = float((1 + r).prod() - 1) if len(r) else float("nan")
    period = (str(r.index[0].date()), str(r.index[-1].date())) if len(r) else ("", "")
    n_prog = R22._n_program() + (1 if log else 0)
    arr = r.to_numpy()
    psr = stats.probabilistic_sharpe(arr, 0.0) if len(arr) > 30 else float("nan")
    dsr = stats.deflated_sharpe(arr, n_prog, 1.0 / R5.T_DAYS) if len(arr) > 30 else float("nan")
    dsr_w = stats.deflated_sharpe(arr, n_prog, 1.0 / len(arr)) if len(arr) > 30 else float("nan")
    reg = walkforward.regimes(d["btc"])
    Wd = W.loc[START:LAST_DAY]
    sun = Wd.index[Wd.index.dayofweek == 6]
    on = (Wd != 0).any(axis=1)
    on_dec = (W.loc[FIRST_DECISION:LAST_DAY] != 0).any(axis=1)
    on_dec = on_dec[on_dec.index.dayofweek == 6]
    fwd = p.open.shift(-8) / p.open.shift(-1) - 1.0                     # Monday open -> next Monday open
    out = {"family": FAMILY, "variant": NAME, "market": LABEL, "data": d["fingerprint"], "period": period,
           "measure": "excess over T-bills on margin",
           "costs": {"taker_fee": d["costs"].taker_fee, "slippage_bps": d["costs"].default_slippage_bps},
           "rebalance": f"band {BAND_REL:.0%} of each target notional",
           "facts": facts(d, w),
           "decisions": {"rebalances_with_positions": int(on_dec.sum()), "decision_sundays": int(len(on_dec)),
                         "days_with_positions": float(on.mean()), "contracts_traded": len(traded),
                         "mean_long_names": float((Wd > 0).sum(axis=1)[on].mean()) if on.any() else 0.0,
                         "mean_short_names": float((Wd < 0).sum(axis=1)[on].mean()) if on.any() else 0.0,
                         "sundays_in_measured_window": int(len(sun))},
           "selection": selection_summary(sel),
           "excess": walkforward.summary(r) if len(r) else None,
           "excess_costs_x2": walkforward.summary(r2) if len(r2) else None,
           "by_year": R13.by_year(r) if len(r) else {}, "sharpe_halves": R22.halves(r) if len(r) else [np.nan, np.nan],
           "regimes": R7._regime_ok(walkforward.by_regime(r, reg)) if len(r) else None,
           "psr_vs_0": psr, "dsr_program_null_variance": dsr, "dsr_null_variance_1_over_window": dsr_w,
           "n_trials_program": n_prog,
           "benchmarks_same_window": metrics_window.benchmarks_in_window(period[0], period[1], BENCH_COSTS)
           if len(r) else {},
           "gross_split": R22.gross_split(W, O, F, start=START),
           "information_coefficient": sunday_spearman(fc, w["members"], fwd),
           "engine_metrics": {k: m[k] for k in ("sharpe", "cagr", "max_drawdown", "n_trades", "win_rate",
                                                "profit_factor", "exposure", "turnover_per_year", "costs_paid",
                                                "funding_paid")},
           "correlation": correlations(r)}
    out["checks"] = checks(out)
    out["candidate"] = all(out["checks"].values())
    json.dumps(registry._clean(out))                  # must serialise before anything is logged
    if log:
        registry.log_experiment(FAMILY, NAME, PARAMS | {"market": LABEL}, m, d["fingerprint"], period,
                                sharpe_per_period=stats.sharpe_per_period(r.to_numpy()) if len(r) > 2 else None)
        if R22._n_program() != n_prog:
            raise SystemExit(f"registry count {R22._n_program()} differs from the {n_prog} used for the DSR")
    return out, r


# ------------------------------------------------------------------ main
def preregistered() -> bool:
    path = RESULTS_DIR.parent / "preregistration.md"
    committed = registry._git("status", "--porcelain", "--", str(path)) == ""
    return committed and "## Runda 23" in path.read_text(encoding="utf-8")


def _done() -> bool:
    return registry.trial_count(FAMILY) > 0


def write_outputs(out: dict, r: pd.Series) -> dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    r.rename(FAMILY).to_csv(RESULTS_DIR / f"{FAMILY}_daily.csv")
    (RESULTS_DIR / f"{FAMILY}.json").write_text(json.dumps(registry._clean(out), indent=1, ensure_ascii=False))
    summ = {"family": FAMILY, "candidate": out["candidate"], "checks": out["checks"], "excess": out["excess"],
            "excess_costs_x2": out["excess_costs_x2"], "psr_vs_0": out["psr_vs_0"],
            "dsr_program_null_variance": out["dsr_program_null_variance"], "n_trials_program": out["n_trials_program"],
            "rebalances_with_positions": out["decisions"]["rebalances_with_positions"],
            "candidates": [FAMILY] if out["candidate"] else []}
    (RESULTS_DIR / "R23_summary.json").write_text(json.dumps(registry._clean(summ), indent=1, ensure_ascii=False))
    return summ


def main(argv=None) -> int:
    argv = list(argv or [])
    if argv[:1] == ["report"]:
        print(json.dumps(registry._clean(facts(load_r23a())), indent=1))
        return 0
    if not preregistered():
        raise SystemExit("round 23 is not pre-registered in a committed research/preregistration.md")
    if _done():
        print(FAMILY, "already in the registry: kept, not rerun", flush=True)
        return 0
    t0 = time.time()
    d = load_r23a()
    out, r = run(d)
    summ = write_outputs(out, r)
    registry.log_event("round23_summary", {"candidates": summ["candidates"], "n_trials_program": out["n_trials_program"]})
    print(FAMILY, f"{time.time() - t0:.0f}s", "candidate:", out["candidate"], "excess:", out["excess"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
