"""Round 31 (research/preregistration.md, "Runda 31"): intraday realized variance, after Lee and Wang (2024).

R31A  At every Sunday close the members of R14A's liquid universe (age >= 90 days, 30-day average quote volume
      >= 20M USDT, delisted contracts kept, no BTC, index, stablecoin or renamed contracts) that have a realized
      variance are ranked by it (`cqs.strategies.realized_var`: mean squared 15-minute log return over the last 28
      days, at least 90% of the possible returns present): the lowest tercile long, the highest tercile short,
      equal weights +0.5 / -0.5 of equity, held until the next Sunday; no position on a Sunday with fewer than 30
      members with a value. One trial.
The first decision is the first Sunday with 30 members with a value (FIRST_DECISION, counts only). Measured in
excess of T-bills on the margin (50% of gross notional, at most the equity) from START to 2025-05-31, through the
engine: next-day open, taker fee, 10 bp slippage (2 bp BTC and ETH), actual funding, rebalance band 20%.

Run: python -m cqs.research.run_round31 download  (15-minute archive bars of the members, months up to 2025-05)
     python -m cqs.research.run_round31 report    (facts checked before the pre-registration: counts only)
     python -m cqs.research.run_round31           -> research/results/R31A.json, R31A_daily.csv, R31_summary.json
     python -m cqs.research.run_round31 diagnostics -> research/results/R31A_diagnostics.json (after the trial)
The family is never rerun once in the registry. The runner refuses to start unless the round-31 section of the
pre-registration is committed and refuses traded contracts without funding data. The report is checked to
serialise before the trial is logged.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import sys
import time

import numpy as np
import pandas as pd

from cqs.backtest import engine, metrics
from cqs.data import store
from cqs.research import metrics_window, registry, stats, walkforward
from cqs.research import panel as panel_mod
from cqs.research import run_round5 as R5
from cqs.research import run_round7 as R7
from cqs.research import run_round8 as R8
from cqs.research import run_round13 as R13
from cqs.research import run_round22 as R22
from cqs.research import run_round30 as R30
from cqs.research.run_ext import _name
from cqs.research.run_family import COSTS as BENCH_COSTS
from cqs.research.run_family import RESULTS_DIR
from cqs.strategies import listings
from cqs.strategies import realized_var as RVM

FAMILY = "R31A"
PARAMS = dict(window_days=RVM.WINDOW_DAYS, bar="15m", min_coverage=RVM.MIN_COVERAGE, q="1/3", leg=RVM.LEG,
              min_members=RVM.MIN_MEMBERS, min_names=RVM.MIN_NAMES)
NAME = _name("r31a_rv", dict(window=RVM.WINDOW_DAYS, bar="15m", q="1/3"))
BAND_REL = 0.20
INTERVAL = "15m"
UNTIL = "2025-05"                                        # archive months downloaded: none of the holdout
FIRST_DECISION = pd.Timestamp("2020-12-06", tz="UTC")    # first Sunday with 30 members with a value (counts only)
START = pd.Timestamp("2020-12-07", tz="UTC")
LAST_DAY = pd.Timestamp("2025-05-31", tz="UTC")
LAST_BAR = LAST_DAY + pd.Timedelta(hours=23, minutes=45)
SHARPE_MIN = 1.0
DSR_MIN = 0.95
DD_MIN = -0.25
MIN_REBALANCES = 210                                     # Sundays with positions (of 234 decisions)
COMPARE = ("R9A_oos.csv", "R14A_oos.csv", "R21A_daily.csv", "R22A_daily.csv", "R23A_daily.csv", "R24A_daily.csv",
           "R26A_daily.csv", "R28A_daily.csv", "R29A_daily.csv", "R30A_daily.csv")
LABEL = ("R14A liquid universe (age >= 90d, 20M, no BTC) with a 28-day realized variance from 15-minute closes: "
         "weekly lowest tercile long, highest tercile short, equal weights +0.5/-0.5, 1d")


# ------------------------------------------------------------------ data
def members_since(first=FIRST_DECISION) -> tuple[pd.DataFrame, list[str]]:
    uni = R22.universe()
    span = uni.loc[first:LAST_DAY]
    span = span[span.index.dayofweek == 6]
    return uni, [c for c in span.columns if bool(span[c].any())]


def bars_path(symbol: str):
    return store.parquet_path("futures/um", store.KLINES, symbol, INTERVAL)


def download(symbols=None, parallel: int = 4, log=print) -> dict:
    """15-minute archive bars of every member without them (monthly files up to UNTIL, gaps filled from daily
    files). A contract that already has 15-minute bars keeps its file (ETHUSDT's comes from round 3)."""
    if symbols is None:
        symbols = members_since()[1]
    symbols = [s for s in symbols if not bars_path(s).exists()]
    failed = {}
    with cf.ThreadPoolExecutor(parallel) as ex:
        futs = {ex.submit(store.build, "futures/um", store.KLINES, s, INTERVAL, 16, UNTIL, True): s
                for s in symbols}
        for f in cf.as_completed(futs):
            s = futs[f]
            try:
                f.result()
            except Exception as e:                     # listed, never hidden
                failed[s] = f"{type(e).__name__}: {e}"
                log("FAIL", s, failed[s])
    return {"symbols": len(symbols), "failed": failed}


def _load_bars(symbol: str) -> pd.DataFrame:
    return store.load_klines(symbol, INTERVAL, start=FIRST_DECISION - pd.Timedelta(days=RVM.WINDOW_DAYS + 1),
                             end=LAST_BAR)


def load_r31a() -> dict:
    uni, members = members_since()
    members_count = uni.sum(axis=1)                      # whole universe, before it is cut to the loaded contracts
    load = members + [listings.HEDGE]
    p = panel_mod.load(load)
    uni = uni.reindex(index=p.close.index, columns=p.close.columns, fill_value=False).fillna(False).astype(bool)
    uni[listings.HEDGE] = False
    sun = R30._sundays(p.close.index, FIRST_DECISION, LAST_DAY)
    have = [s for s in members if bars_path(s).exists()]
    var = RVM.variance_panel(have, sun, _load_bars).reindex(index=p.close.index, columns=members)
    paths = R8._paths(load) + [bars_path(s) for s in have]
    return dict(p=p, universe=uni, variance=var, signal=-var, rf=R7.rf_daily(p.close.index), costs=R8._costs(),
                btc=p.close[listings.HEDGE], fingerprint=R7._fp(paths), members_all=members,
                members_count=members_count, missing_bars=[s for s in members if s not in have],
                missing_funding=[s for s in members if s not in p.funding.columns])


def facts(d: dict) -> dict:
    """Facts checked before the pre-registration: universe size and how many members have a realized variance.
    Only whether a value exists is used, never its size."""
    p, uni, var = d["p"], d["universe"], d["variance"]
    sun = R30._sundays(p.close.index, FIRST_DECISION, LAST_DAY)
    cols = list(var.columns)
    mem = uni.loc[sun, cols]
    has = var.loc[sun, cols].notna() & mem
    n_mem_all = d["members_count"].reindex(sun) if "members_count" in d else uni.loc[sun].sum(axis=1)
    n_sig = has.sum(axis=1)
    by_year = {}
    for y in sorted(set(sun.year)):
        k = sun.year == y
        by_year[str(y)] = {"sundays": int(k.sum()), "members_mean": float(n_mem_all[k].mean()),
                           "with_value_mean": float(n_sig[k].mean()), "with_value_min": int(n_sig[k].min()),
                           "with_value_max": int(n_sig[k].max())}
    first = sun[n_sig.to_numpy() >= RVM.MIN_MEMBERS]
    no_value = (mem & ~has).sum().sum()
    return {"member_contracts": len(d["members_all"]), "missing_bars": d["missing_bars"],
            "missing_funding": d["missing_funding"],
            "decision_sundays": int(len(sun)), "sundays_with_min_members": int((n_sig >= RVM.MIN_MEMBERS).sum()),
            "first_sunday_with_min_members": str(first.min().date()) if len(first) else None,
            "contracts_with_a_value_on_some_sunday": int(has.any().sum()),
            "member_sundays": int(mem.sum().sum()), "member_sundays_with_value": int(has.sum().sum()),
            "member_sundays_without_value": int(no_value), "by_year": by_year}


# ------------------------------------------------------------------ diagnostics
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


def leg_betas(W: pd.DataFrame, open_: pd.DataFrame, btc_open: pd.Series, start=START, end=LAST_DAY) -> dict:
    """Diagnostic: OLS beta on BTC of each leg's daily gross price P&L (the weight decided at the close of day i-1
    earns the open-to-open return of day i to i+1, as in `gross_split`), and of the two legs together."""
    O = open_.reindex(index=W.index, columns=W.columns)
    r = (O.shift(-1) / O - 1.0).fillna(0.0)
    held = W.shift(1).fillna(0.0)
    b = (btc_open.shift(-1) / btc_open - 1.0).reindex(W.index)
    m = (W.index >= start) & (W.index <= end) & b.notna().to_numpy()
    out = {}
    for leg, mask in (("long", held > 0), ("short", held < 0), ("both", held != 0)):
        y = (held * r).where(mask).sum(axis=1)[m]
        x = b[m]
        v = float(x.var())
        out[leg] = float(y.cov(x) / v) if v > 0 else None
    return out


def checks(out: dict) -> dict:
    """Pre-registered candidate checks of round 31 (all must hold)."""
    ex, x2 = out["excess"] or {}, out["excess_costs_x2"] or {}
    reg = out.get("regimes") or {}
    best = max((v["sharpe"] for v in (out.get("benchmarks_same_window") or {}).values()
                if v.get("sharpe") is not None and np.isfinite(v["sharpe"])), default=np.nan)
    sr = ex.get("sharpe")
    ok = R22._ok
    return {
        f"rebalances_ge_{MIN_REBALANCES}": out["decisions"]["rebalances_with_positions"] >= MIN_REBALANCES,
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
    long_, short = RVM.legs(d["variance"], d["universe"], p.close.index)
    W = RVM.weights(long_, short, p.close.reindex(columns=long_.columns))
    W.loc[(W.index < FIRST_DECISION) | (W.index > LAST_DAY)] = 0.0
    return W.reindex(columns=p.close.columns, fill_value=0.0)


def _share_of_weeks(W: pd.DataFrame, sign: int) -> dict:
    w = W.loc[FIRST_DECISION:LAST_DAY]
    w = w[w.index.dayofweek == 6]
    s = ((w > 0) if sign > 0 else (w < 0)).mean().sort_values(ascending=False)
    return {c: float(v) for c, v in s.items() if v > 0}


def run(d: dict, log: bool = True) -> tuple[dict, pd.Series]:
    """Computes the trial, checks that its report serialises, then logs it (when `log`)."""
    p = d["p"]
    W = build_weights(d)
    traded = [c for c in W.columns if bool((W[c] != 0).any())]
    missing = [c for c in traded if c not in p.funding.columns]
    if missing:
        raise SystemExit(f"R31A: no funding data for {len(missing)} traded contracts, e.g. {missing[:5]}")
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
                         "share_of_weeks_long_by_contract": _share_of_weeks(W, 1),
                         "share_of_weeks_short_by_contract": _share_of_weeks(W, -1)},
           "excess": walkforward.summary(r) if len(r) else None,
           "excess_costs_x2": walkforward.summary(r2) if len(r2) else None,
           "by_year": R13.by_year(r) if len(r) else {}, "sharpe_halves": R22.halves(r) if len(r) else [np.nan, np.nan],
           "regimes": R7._regime_ok(walkforward.by_regime(r, reg)) if len(r) else None,
           "psr_vs_0": psr, "dsr_program_null_variance": dsr, "dsr_null_variance_1_over_window": dsr_w,
           "n_trials_program": n_prog,
           "benchmarks_same_window": metrics_window.benchmarks_in_window(period[0], period[1], BENCH_COSTS)
           if len(r) else {},
           "gross_split": R22.gross_split(W, O, F, start=START),
           "leg_betas_on_btc": leg_betas(W, O, p.open[listings.HEDGE]),
           "information_coefficient": R30.sunday_spearman(d["signal"], d["universe"], fwd, start=FIRST_DECISION,
                                                          end=LAST_DAY),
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


# ------------------------------------------------------------------ post-run diagnostics (not a trial)
def leg_tails(long_: pd.DataFrame, short: pd.DataFrame, fwd: pd.DataFrame, sundays, top_share: float = 0.01) -> dict:
    """Mean versus median of the legs' next-week returns at the given Sundays (equal weights inside a leg, no costs
    or funding), and how much of the short leg's equal-weight sum comes from its largest name-weeks (the top
    `top_share` of them). A rank signal can order the typical contract while a few large winners decide the
    dollar result; this separates the two."""
    rows, names = [], []
    for t in sundays:
        lo = [c for c in long_.columns if bool(long_.at[t, c]) and c in fwd.columns]
        sh = [c for c in short.columns if bool(short.at[t, c]) and c in fwd.columns]
        fl, fs = fwd.loc[t, lo].dropna(), fwd.loc[t, sh].dropna()
        if len(fl) and len(fs):
            rows.append((t, fl.mean(), fs.mean(), fl.median(), fs.median()))
            names += [(t, c, float(x), 1.0 / len(fs)) for c, x in fs.items()]
    if not rows:
        return {"weeks": 0}
    df = pd.DataFrame(rows, columns=["t", "mean_l", "mean_s", "med_l", "med_s"]).set_index("t")
    sp_mean, sp_med = df.mean_l - df.mean_s, df.med_l - df.med_s
    s = pd.DataFrame(names, columns=["t", "contract", "r", "w"]).sort_values(["r", "t", "contract"],
                                                                           ascending=[False, True, True])
    k = max(1, int(round(top_share * len(s))))
    yr = sp_mean.index.year
    return {
        "weeks": int(len(df)),
        "mean_weekly_spread_long_minus_short": float(sp_mean.mean()),
        "mean_weekly_spread_of_leg_medians": float(sp_med.mean()),
        "share_weeks_mean_spread_positive": float((sp_mean > 0).mean()),
        "share_weeks_median_spread_positive": float((sp_med > 0).mean()),
        "by_year_mean_spread": {str(y): float(v) for y, v in sp_mean.groupby(yr).mean().items()},
        "by_year_median_spread": {str(y): float(v) for y, v in sp_med.groupby(yr).mean().items()},
        "short_leg_name_weeks": int(len(s)),
        "short_leg_mean_return": float(s["r"].mean()),
        "short_leg_median_return": float(s["r"].median()),
        "short_leg_weighted_sum_all": float((s["r"] * s["w"]).sum()),
        "short_leg_top_name_weeks": k,
        "short_leg_top_min_return": float(s["r"].iloc[k - 1]),
        "short_leg_weighted_sum_top": float((s["r"] * s["w"]).iloc[:k].sum()),
        "short_leg_top5": [[str(t.date()), c, float(r)] for t, c, r in s[["t", "contract", "r"]].iloc[:5].itertuples(
            index=False)],
    }


def diagnostics(d: dict) -> dict:
    """Post-run diagnostic of the logged trial (not a trial): `leg_tails` on the legs of R31A, with the next-week
    return measured as the information coefficient measures it (Monday open to the next Monday open)."""
    p = d["p"]
    long_, short = RVM.legs(d["variance"], d["universe"], p.close.index)
    fwd = p.open.shift(-8) / p.open.shift(-1) - 1.0
    sundays = [t for t in long_.index if t.dayofweek == 6 and FIRST_DECISION <= t <= LAST_DAY]
    return {"family": FAMILY, "note": "post-run diagnostic, not a trial: equal-weight leg returns from Monday open to "
                                      "the next Monday open, before costs and funding",
            "leg_tails": leg_tails(long_, short, fwd, sundays)}


# ------------------------------------------------------------------ main
def preregistered() -> bool:
    path = RESULTS_DIR.parent / "preregistration.md"
    committed = registry._git("status", "--porcelain", "--", str(path)) == ""
    return committed and "## Runda 31" in path.read_text(encoding="utf-8")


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
    (RESULTS_DIR / "R31_summary.json").write_text(json.dumps(registry._clean(summ), indent=1, ensure_ascii=False))
    return summ


def main(argv=None) -> int:
    argv = list(argv or [])
    if argv[:1] == ["download"]:
        print(json.dumps(download(), indent=1))
        return 0
    if argv[:1] == ["report"]:
        print(json.dumps(registry._clean(facts(load_r31a())), indent=1))
        return 0
    if argv[:1] == ["diagnostics"]:
        if not _done():
            raise SystemExit("diagnostics come after the trial: R31A is not in the registry")
        diag = registry._clean(diagnostics(load_r31a()))
        (RESULTS_DIR / f"{FAMILY}_diagnostics.json").write_text(json.dumps(diag, indent=1, ensure_ascii=False))
        print(json.dumps(diag, indent=1))
        return 0
    if not preregistered():
        raise SystemExit("round 31 is not pre-registered in a committed research/preregistration.md")
    if _done():
        print(FAMILY, "already in the registry: kept, not rerun", flush=True)
        return 0
    t0 = time.time()
    d = load_r31a()
    out, r = run(d)
    summ = write_outputs(out, r)
    registry.log_event("round31_summary", {"candidates": summ["candidates"], "n_trials_program": out["n_trials_program"]})
    print(FAMILY, f"{time.time() - t0:.0f}s", "candidate:", out["candidate"], "excess:", out["excess"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
