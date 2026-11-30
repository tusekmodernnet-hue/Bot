"""Round 30 (research/preregistration.md, "Runda 30"): long-term reversal, the crypto value factor VAL.

R30A  At every Sunday close the members of R14A's liquid universe (age >= 90 days, 30-day average quote volume
      >= 20M USDT, delisted contracts kept, no BTC, index, stablecoin or renamed contracts) that have a close 364
      days earlier are ranked by the negative of their past 52-week return (`cqs.strategies.lt_reversal`, after
      Cong, Karolyi, Tang and Zhao 2022): top 30% (largest past losers) long, bottom 30% (largest past winners)
      short, equal weights +0.5 / -0.5 of equity, held until the next Sunday; no position on a Sunday with fewer
      than 30 members with a value. One trial.
The first decision is the Sunday 2021-07-11, the first with 30 members with a value, after the end of the paper's
sample (2021-01-04). Measured in excess of T-bills on the margin (50% of gross notional, at most the equity) from
2021-07-12 to 2025-05-31, through the engine:
next-day open, taker fee, 10 bp slippage (2 bp BTC and ETH), actual funding, rebalance band 20%.

Run: python -m cqs.research.run_round30 report    (facts checked before the pre-registration: counts only)
     python -m cqs.research.run_round30           -> research/results/R30A.json, R30A_daily.csv, R30_summary.json
The family is never rerun once in the registry. The runner refuses to start unless the round-30 section of the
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
from cqs.strategies import listings
from cqs.strategies import lt_reversal as LTR

FAMILY = "R30A"
PARAMS = dict(lookback_days=LTR.LOOKBACK_DAYS, q=LTR.Q, leg=LTR.LEG, min_members=LTR.MIN_MEMBERS,
              min_names=LTR.MIN_NAMES)
NAME = _name("r30a_val", dict(lookback=LTR.LOOKBACK_DAYS, q=LTR.Q))
BAND_REL = 0.20
FIRST_DECISION = pd.Timestamp("2021-07-11", tz="UTC")    # first Sunday with 30 members with a value (counts only),
START = pd.Timestamp("2021-07-12", tz="UTC")             # after the paper's sample (2014-01..2021-01-04)
LAST_DAY = pd.Timestamp("2025-05-31", tz="UTC")
SHARPE_MIN = 1.0
DSR_MIN = 0.95
DD_MIN = -0.25
MIN_REBALANCES = 180                                     # Sundays with positions (of 203 decisions)
COMPARE = ("R9A_oos.csv", "R14A_oos.csv", "R21A_daily.csv", "R22A_daily.csv", "R23A_daily.csv", "R24A_daily.csv",
           "R26A_daily.csv", "R28A_daily.csv", "R29A_daily.csv")
LABEL = ("R14A liquid universe (age >= 90d, 20M, no BTC) with a close 364 days earlier: weekly negative past 52-week "
         "return, top 30% (past losers) long, bottom 30% (past winners) short, equal weights +0.5/-0.5, 1d")


# ------------------------------------------------------------------ data
def load_r30a() -> dict:
    uni = R22.universe()
    members_count = uni.sum(axis=1)                      # whole universe, before it is cut to the loaded contracts
    span = uni.loc[FIRST_DECISION:LAST_DAY]
    span = span[span.index.dayofweek == 6]
    members = [c for c in span.columns if bool(span[c].any())]
    load = members + [listings.HEDGE]
    p = panel_mod.load(load)
    uni = uni.reindex(index=p.close.index, columns=p.close.columns, fill_value=False).fillna(False).astype(bool)
    uni[listings.HEDGE] = False
    val = LTR.value(p.close[members])
    return dict(p=p, universe=uni, signal=val, rf=R7.rf_daily(p.close.index), costs=R8._costs(),
                btc=p.close[listings.HEDGE], fingerprint=R7._fp(R8._paths(load)), members_all=members,
                members_count=members_count, missing_funding=[s for s in members if s not in p.funding.columns])


def _sundays(index: pd.DatetimeIndex, start=FIRST_DECISION, end=LAST_DAY) -> pd.DatetimeIndex:
    return index[(index.dayofweek == 6) & (index >= start) & (index <= end)]


def facts(d: dict) -> dict:
    """Facts checked before the pre-registration: universe size and how many members have a close 364 days
    earlier. Only whether a value exists is used, never its size."""
    p, uni, val = d["p"], d["universe"], d["signal"]
    sun = _sundays(p.close.index)
    cols = list(val.columns)
    mem = uni.loc[sun, cols]
    has = val.loc[sun, cols].notna() & mem
    n_mem_all = d["members_count"].reindex(sun) if "members_count" in d else uni.loc[sun].sum(axis=1)
    n_sig = has.sum(axis=1)
    by_year = {}
    for y in sorted(set(sun.year)):
        k = sun.year == y
        by_year[str(y)] = {"sundays": int(k.sum()), "members_mean": float(n_mem_all[k].mean()),
                           "with_value_mean": float(n_sig[k].mean()), "with_value_min": int(n_sig[k].min()),
                           "with_value_max": int(n_sig[k].max())}
    first = sun[n_sig.to_numpy() >= LTR.MIN_MEMBERS]
    return {"member_contracts": len(d["members_all"]), "missing_funding": d["missing_funding"],
            "decision_sundays": int(len(sun)), "sundays_with_min_members": int((n_sig >= LTR.MIN_MEMBERS).sum()),
            "first_sunday_with_min_members": str(first.min().date()) if len(first) else None,
            "contracts_with_a_value_on_some_sunday": int(has.any().sum()),
            "member_sundays": int(mem.sum().sum()), "member_sundays_with_value": int(has.sum().sum()),
            "by_year": by_year}


# ------------------------------------------------------------------ diagnostics
def sunday_spearman(signal: pd.DataFrame, members: pd.DataFrame, ret: pd.DataFrame, start=FIRST_DECISION,
                    end=LAST_DAY, min_n: int = 10) -> dict:
    """Weekly Spearman correlation across members between `signal` at a Sunday close and `ret` on that Sunday."""
    ics = []
    for t in _sundays(signal.index, start, end):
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
    """Pre-registered candidate checks of round 30 (all must hold)."""
    ex, x2 = out["excess"] or {}, out["excess_costs_x2"] or {}
    reg = out.get("regimes") or {}
    best = max((v["sharpe"] for v in (out.get("benchmarks_same_window") or {}).values()
                if v.get("sharpe") is not None and np.isfinite(v["sharpe"])), default=np.nan)
    sr = ex.get("sharpe")
    ok = R22._ok
    return {
        "rebalances_ge_180": out["decisions"]["rebalances_with_positions"] >= MIN_REBALANCES,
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
def build_weights(d: dict) -> pd.DataFrame:
    p = d["p"]
    long_, short = LTR.legs(d["signal"], d["universe"], p.close.index)
    W = LTR.weights(long_, short, p.close.reindex(columns=long_.columns))
    W.loc[(W.index < FIRST_DECISION) | (W.index > LAST_DAY)] = 0.0
    return W.reindex(columns=p.close.columns, fill_value=0.0)


def run(d: dict, log: bool = True) -> tuple[dict, pd.Series]:
    """Computes the trial, checks that its report serialises, then logs it (when `log`)."""
    p = d["p"]
    W = build_weights(d)
    traded = [c for c in W.columns if bool((W[c] != 0).any())]
    missing = [c for c in traded if c not in p.funding.columns]
    if missing:
        raise SystemExit(f"R30A: no funding data for {len(missing)} traded contracts, e.g. {missing[:5]}")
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
    on = (Wd != 0).any(axis=1)
    on_dec = (W.loc[FIRST_DECISION:LAST_DAY] != 0).any(axis=1)
    on_dec = on_dec[on_dec.index.dayofweek == 6]
    fwd = p.open.shift(-8) / p.open.shift(-1) - 1.0                     # Monday open -> next Monday open
    out = {"family": FAMILY, "variant": NAME, "market": LABEL, "data": d["fingerprint"], "period": period,
           "measure": "excess over T-bills on margin",
           "costs": {"taker_fee": d["costs"].taker_fee, "slippage_bps": d["costs"].default_slippage_bps},
           "rebalance": f"band {BAND_REL:.0%} of each target notional",
           "facts": facts(d),
           "decisions": {"rebalances_with_positions": int(on_dec.sum()), "decision_sundays": int(len(on_dec)),
                         "days_with_positions": float(on.mean()), "contracts_traded": len(traded),
                         "mean_long_names": float((Wd > 0).sum(axis=1)[on].mean()) if on.any() else 0.0,
                         "mean_short_names": float((Wd < 0).sum(axis=1)[on].mean()) if on.any() else 0.0,
                         "share_of_weeks_long_by_contract": {c: float(v) for c, v in
                                                             (W.loc[FIRST_DECISION:LAST_DAY][
                                                                 W.loc[FIRST_DECISION:LAST_DAY].index.dayofweek == 6]
                                                              > 0).mean().sort_values(ascending=False).items()},
                         "share_of_weeks_short_by_contract": {c: float(v) for c, v in
                                                              (W.loc[FIRST_DECISION:LAST_DAY][
                                                                  W.loc[FIRST_DECISION:LAST_DAY].index.dayofweek == 6]
                                                               < 0).mean().sort_values(ascending=False).items()}},
           "excess": walkforward.summary(r) if len(r) else None,
           "excess_costs_x2": walkforward.summary(r2) if len(r2) else None,
           "by_year": R13.by_year(r) if len(r) else {}, "sharpe_halves": R22.halves(r) if len(r) else [np.nan, np.nan],
           "regimes": R7._regime_ok(walkforward.by_regime(r, reg)) if len(r) else None,
           "psr_vs_0": psr, "dsr_program_null_variance": dsr, "dsr_null_variance_1_over_window": dsr_w,
           "n_trials_program": n_prog,
           "benchmarks_same_window": metrics_window.benchmarks_in_window(period[0], period[1], BENCH_COSTS)
           if len(r) else {},
           "gross_split": R22.gross_split(W, O, F, start=START),
           "information_coefficient": sunday_spearman(d["signal"], d["universe"], fwd),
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
    return committed and "## Runda 30" in path.read_text(encoding="utf-8")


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
    (RESULTS_DIR / "R30_summary.json").write_text(json.dumps(registry._clean(summ), indent=1, ensure_ascii=False))
    return summ


def main(argv=None) -> int:
    argv = list(argv or [])
    if argv[:1] == ["report"]:
        print(json.dumps(registry._clean(facts(load_r30a())), indent=1))
        return 0
    if not preregistered():
        raise SystemExit("round 30 is not pre-registered in a committed research/preregistration.md")
    if _done():
        print(FAMILY, "already in the registry: kept, not rerun", flush=True)
        return 0
    t0 = time.time()
    d = load_r30a()
    out, r = run(d)
    summ = write_outputs(out, r)
    registry.log_event("round30_summary", {"candidates": summ["candidates"], "n_trials_program": out["n_trials_program"]})
    print(FAMILY, f"{time.time() - t0:.0f}s", "candidate:", out["candidate"], "excess:", out["excess"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
