"""Round 22 (research/preregistration.md, "Runda 22"): following the positions of Binance's top traders.

R22A  At every Sunday close the members of R14A's liquid universe (age >= 90 days, 30-day average quote volume
      >= 20M USDT, delisted contracts kept, no BTC, index, stablecoin or renamed contracts) are ranked by the
      sentiment index of the top traders' long/short position ratio (`cqs.strategies.top_traders`): top quintile
      long, bottom quintile short, equal weights +0.5 / -0.5 of equity, held until the next Sunday. One trial.
Measured in excess of T-bills on the margin (50% of gross notional, at most the equity) from START (the Monday after
the first Sunday on which the rule can hold positions) to 2025-05-31, through the engine: next-day open, taker fee,
10 bp slippage (2 bp BTC and ETH), actual funding, rebalance band 20%. The archive leaves the top-trader ratio empty
from 2021-12-31 to 2022-12-13, so with the 90-day index the first positions come in March 2023.

Run: python -m cqs.research.run_round22 windows <csv>   (download windows: symbol, start, end)
     python -m cqs.data.positioning build --windows <csv>
     python -m cqs.research.run_round22 report          (facts checked before the pre-registration, no prices)
     python -m cqs.research.run_round22                 -> research/results/R22A.json, R22A_daily.csv,
                                                           R22_summary.json
The family is never rerun once in the registry. The runner refuses to start unless the round-22 section of the
pre-registration is committed, refuses traded contracts without funding data and refuses a signal coverage below
the pre-registered minimum. The report is checked to serialise before the trial is logged.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from cqs.backtest import engine, metrics
from cqs.data import positioning as POS
from cqs.data import store
from cqs.data.universe import UniverseRules, daily_panel, eligible
from cqs.research import metrics_window, registry, stats, walkforward
from cqs.research import panel as panel_mod
from cqs.research import run_round5 as R5
from cqs.research import run_round7 as R7
from cqs.research import run_round8 as R8
from cqs.research import run_round13 as R13
from cqs.research.run_ext import _name
from cqs.research.run_family import COSTS as BENCH_COSTS
from cqs.research.run_family import RESULTS_DIR
from cqs.strategies import listings, supply
from cqs.strategies import top_traders as TT

FAMILY = "R22A"
PARAMS = dict(column=TT.COLUMN, week=TT.WEEK, lookback=TT.LOOKBACK, q=TT.Q, leg=TT.LEG, min_names=TT.MIN_NAMES,
              min_snapshots=TT.MIN_SNAPSHOTS)
NAME = _name("r22a_top_trader_positions", dict(week=TT.WEEK, lookback=TT.LOOKBACK))
BAND_REL = 0.20
DATA_START = pd.Timestamp("2021-12-01", tz="UTC")     # first archive day of the metrics of alts
START = pd.Timestamp("2023-03-13", tz="UTC")        # Monday after the first Sunday with positions (2023-03-12)
LAST_DAY = pd.Timestamp("2025-05-31", tz="UTC")
LEAD_DAYS = 100                                       # metrics downloaded from 100 days before a first membership
SHARPE_MIN = 1.0
DSR_MIN = 0.95
DD_MIN = -0.25
MIN_REBALANCES = 100                                  # Sundays with both legs of at least MIN_NAMES names (of 115)
MIN_COVERAGE = 0.70                                   # share of member Sundays with an SI, else the runner refuses
COMPARE = ("R9A_oos.csv", "R14A_oos.csv", "R21A_daily.csv")
LABEL = ("R14A liquid universe (age >= 90d, 20M, no BTC): weekly top quintile of the top-trader long/short "
         "position ratio z-score (7-day mean vs its 90 days) long, bottom quintile short, equal weights +0.5/-0.5, 1d")


# ------------------------------------------------------------------ data
def universe() -> pd.DataFrame:
    """R14A's liquid universe (day x contract bool) on every stored day."""
    first_perp, _ = R7.listing_dates()
    syms = [s for s in sorted(first_perp) if s not in supply.EXCLUDED]
    uni = eligible(daily_panel(syms), UniverseRules(top_n=None))
    if listings.HEDGE in uni.columns:
        uni[listings.HEDGE] = False
    return uni


def windows(uni: pd.DataFrame) -> pd.DataFrame:
    """Metrics download window of every contract that is a member between START and LAST_DAY: from LEAD_DAYS
    before its first membership (not before DATA_START) to 8 days after its last one (not after LAST_DAY)."""
    u = uni.loc[START:LAST_DAY]
    rows = []
    for c in u.columns:
        idx = u.index[u[c].fillna(False).to_numpy(dtype=bool)]
        if not len(idx):
            continue
        a = max(DATA_START, idx.min() - pd.Timedelta(days=LEAD_DAYS))
        b = min(LAST_DAY, idx.max() + pd.Timedelta(days=8))
        rows.append((c, str(a.date()), str(b.date())))
    return pd.DataFrame(rows, columns=["symbol", "start", "end"])


def metrics_frame(contracts, index: pd.DatetimeIndex) -> tuple[pd.DataFrame, list[str]]:
    """Calendar-day x contract ln(top-trader position ratio) and the contracts without stored metrics."""
    cols, missing = {}, []
    for c in contracts:
        try:
            x = TT.log_ratio(POS.daily(c, end=LAST_DAY + pd.Timedelta(hours=23, minutes=55)))
        except FileNotFoundError:
            missing.append(c)
            continue
        cols[c] = x
    X = pd.DataFrame(cols).reindex(index)
    return X, missing


def load_r22a() -> dict:
    uni = universe()
    members = [c for c in uni.loc[START:LAST_DAY].columns if bool(uni.loc[START:LAST_DAY, c].any())]
    load = members + [listings.HEDGE]
    p = panel_mod.load(load)
    uni = uni.reindex(index=p.close.index, columns=p.close.columns, fill_value=False).fillna(False).astype(bool)
    uni[listings.HEDGE] = False
    days = pd.date_range(DATA_START, LAST_DAY, freq="D", tz="UTC")
    X, missing = metrics_frame(members, days)
    si = TT.sentiment_index(X).reindex(p.close.index)
    mpaths = [store.parquet_path("futures/um", store.METRICS, c) for c in members if c not in missing]
    fp = R7._fp(R8._paths(load) + mpaths)
    return dict(p=p, universe=uni, x=X, si=si, rf=R7.rf_daily(p.close.index), costs=R8._costs(),
                btc=p.close[listings.HEDGE], fingerprint=fp, members=members, missing_metrics=missing,
                missing_funding=[s for s in members if s not in p.funding.columns])


def facts(d: dict) -> dict:
    """Facts checked before the pre-registration (no returns): signal coverage, leg sizes, turnover."""
    uni, si = d["universe"], d["si"]
    U = uni.loc[START:LAST_DAY]
    sun = U.index[U.index.dayofweek == 6]
    Us = U.loc[sun]
    S = si.reindex(index=sun, columns=U.columns)
    has = Us & S.notna()
    n_mem, n_si = Us.sum(axis=1), has.sum(axis=1)
    by_year = {str(y): float(n_si[n_si.index.year == y].sum() / max(n_mem[n_mem.index.year == y].sum(), 1))
               for y in sorted(set(sun.year))}
    long_, short = TT.legs(uni, si)
    W_all = TT.weights(long_, short, d["p"].close).loc[:LAST_DAY]
    on_all = (W_all != 0).any(axis=1)
    on_all = on_all[(on_all.index.dayofweek == 6) & on_all.to_numpy()]
    W = W_all.loc[START:LAST_DAY]
    on_sun = (W.loc[sun] != 0).any(axis=1)
    L = (W.loc[sun] > 0)
    kept = (L & L.shift(1, fill_value=False)).sum(axis=1) / L.shift(1, fill_value=False).sum(axis=1).replace(0, np.nan)
    x = d["x"].loc[START:LAST_DAY]
    first_si = S.notna().any(axis=1)
    return {"members": len(d["members"]), "missing_metrics": d["missing_metrics"],
            "missing_funding": d["missing_funding"],
            "member_sundays": int(n_mem.sum()), "coverage": float(n_si.sum() / max(n_mem.sum(), 1)),
            "coverage_by_year": by_year, "mean_members_per_sunday": float(n_mem.mean()),
            "mean_with_si_per_sunday": float(n_si.mean()),
            "first_sunday_with_si": str(first_si.index[first_si.to_numpy()].min().date()) if first_si.any() else None,
            "first_sunday_with_positions_in_all_data": str(on_all.index.min().date()) if len(on_all) else None,
            "sundays": int(len(sun)), "sundays_with_positions": int(on_sun.sum()),
            "mean_long_names": float((W.loc[sun] > 0).sum(axis=1)[on_sun].mean()) if on_sun.any() else 0.0,
            "mean_short_names": float((W.loc[sun] < 0).sum(axis=1)[on_sun].mean()) if on_sun.any() else 0.0,
            "long_leg_weekly_kept_share": float(kept.mean()) if kept.notna().any() else None,
            "ln_ratio_median": float(np.nanmedian(x.to_numpy())) if x.notna().any().any() else None,
            "ln_ratio_p10_p90": [float(np.nanpercentile(x.to_numpy(), 10)), float(np.nanpercentile(x.to_numpy(), 90))]
            if x.notna().any().any() else None}


# ------------------------------------------------------------------ diagnostics
def gross_split(W: pd.DataFrame, open_: pd.DataFrame, funding: pd.DataFrame, start=START) -> dict:
    """Approximate gross P&L as a fraction of equity summed over days, by leg, with the funding each leg received;
    the weight decided at the close of day i-1 earns open i -> open i+1."""
    O = open_.reindex(index=W.index, columns=W.columns)
    r = (O.shift(-1) / O - 1.0).fillna(0.0)
    held = W.shift(1).fillna(0.0)
    m = W.index >= start
    pnl = (held * r)[m]
    out = {}
    F = funding.reindex(columns=W.columns).fillna(0.0) if funding is not None and len(funding) else None
    for leg, mask in (("long", held[m] > 0), ("short", held[m] < 0)):
        s = pnl.where(mask).sum(axis=1)
        out[leg] = {"price_total": float(s.sum()),
                    "price_by_year": {str(y): float(v) for y, v in s.groupby(s.index.year).sum().items()}}
        if F is not None:
            w = held.where(mask, 0.0)
            f = -(w.reindex(F.index, method="ffill").fillna(0.0) * F).sum(axis=1)
            out[leg]["funding_received"] = float(f[f.index >= start].sum())
    return out


def _sunday_spearman(si: pd.DataFrame, universe: pd.DataFrame, ret: pd.DataFrame) -> dict:
    """Weekly Spearman correlation, across the universe members with an SI (at least 10), between the SI at each
    Sunday close in START..LAST_DAY and `ret` on that Sunday; mean, t-statistic and by year."""
    sun = universe.loc[START:LAST_DAY].index
    sun = sun[sun.dayofweek == 6]
    ics = []
    for t in sun:
        m = universe.loc[t]
        cols = [c for c in m.index[m.to_numpy(dtype=bool)] if c in si.columns and c in ret.columns]
        a = pd.concat([si.loc[t, cols].rename("s"), ret.loc[t, cols].rename("r")], axis=1).dropna()
        if len(a) >= 10:
            ics.append((t, float(a["s"].rank().corr(a["r"].rank()))))
    if not ics:
        return {"weeks": 0}
    s = pd.Series(dict(ics))
    t_stat = float(s.mean() / (s.std(ddof=1) / np.sqrt(len(s)))) if len(s) > 2 and s.std(ddof=1) > 0 else None
    return {"weeks": int(len(s)), "mean": float(s.mean()), "t": t_stat, "share_positive": float((s > 0).mean()),
            "by_year": {str(y): float(v.mean()) for y, v in s.groupby(s.index.year)}}


def information_coefficient(si: pd.DataFrame, universe: pd.DataFrame, open_: pd.DataFrame) -> dict:
    """Diagnostic: Spearman correlation between the SI at a Sunday close and the open-to-open return of the
    following 7 days (Monday open to the next Monday open)."""
    return _sunday_spearman(si, universe, open_.shift(-8) / open_.shift(-1) - 1.0)


def past_week_correlation(si: pd.DataFrame, universe: pd.DataFrame, open_: pd.DataFrame,
                          close: pd.DataFrame) -> dict:
    """Diagnostic: Spearman correlation between the SI at a Sunday close and the return of the week that ends there
    (Monday open to Sunday close), which is known at the decision: do top traders follow or fade the price?"""
    return _sunday_spearman(si, universe, close / open_.shift(6) - 1.0)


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


def halves(r: pd.Series) -> list[float]:
    k = len(r) // 2
    return [walkforward.ann_sharpe(r.iloc[:k]), walkforward.ann_sharpe(r.iloc[k:])]


def _ok(x, f) -> bool:
    return x is not None and np.isfinite(x) and bool(f(x))


def checks(out: dict) -> dict:
    """Pre-registered candidate checks of round 22 (all must hold)."""
    ex, x2 = out["excess"] or {}, out["excess_costs_x2"] or {}
    reg = out.get("regimes") or {}
    best = max((v["sharpe"] for v in (out.get("benchmarks_same_window") or {}).values()
                if v.get("sharpe") is not None and np.isfinite(v["sharpe"])), default=np.nan)
    sr = ex.get("sharpe")
    return {
        "rebalances_ge_100": out["decisions"]["rebalances_with_positions"] >= MIN_REBALANCES,
        "sharpe_ge_1": _ok(sr, lambda x: x >= SHARPE_MIN),
        "dsr_ge_0_95": _ok(out.get("dsr_program_null_variance"), lambda x: x >= DSR_MIN),
        "both_halves_positive": all(_ok(h, lambda x: x > 0) for h in out["sharpe_halves"]),
        "max_dd_within_25pct": _ok(ex.get("max_drawdown"), lambda x: x >= DD_MIN),
        "positive_at_costs_x2": _ok(x2.get("total_return"), lambda x: x > 0),
        "sharpe_ge_0_bull_bear_range": all(_ok((reg.get(k) or {}).get("sharpe"), lambda x: x >= 0)
                                           for k in ("bull", "bear", "range")),
        "beats_benchmarks": _ok(sr, lambda x: np.isfinite(best) and x > best),
    }


# ------------------------------------------------------------------ run
def _n_program() -> int:
    return len([x for x in registry.read() if x.get("type") == "experiment" and x.get("family") != "BENCH"])


def run(d: dict, log: bool = True) -> tuple[dict, pd.Series]:
    """Computes the trial, checks that its report serialises, then logs it (when `log`)."""
    p = d["p"]
    W, (long_, short) = TT.r22a(d["universe"], d["si"], p.close)
    W = W.reindex(columns=p.close.columns, fill_value=0.0)
    traded = [c for c in W.columns if bool((W[c] != 0).any())]
    missing = [c for c in traded if c not in p.funding.columns]
    if missing:
        raise SystemExit(f"R22A: no funding data for {len(missing)} traded contracts, e.g. {missing[:5]}")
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
    n_prog = _n_program() + (1 if log else 0)
    arr = r.to_numpy()
    psr = stats.probabilistic_sharpe(arr, 0.0) if len(arr) > 30 else float("nan")
    dsr = stats.deflated_sharpe(arr, n_prog, 1.0 / R5.T_DAYS) if len(arr) > 30 else float("nan")
    dsr_w = stats.deflated_sharpe(arr, n_prog, 1.0 / len(arr)) if len(arr) > 30 else float("nan")
    reg = walkforward.regimes(d["btc"])
    Wd = W.loc[START:LAST_DAY]
    sun = Wd.index[Wd.index.dayofweek == 6]
    on = (Wd != 0).any(axis=1)
    out = {"family": FAMILY, "variant": NAME, "market": LABEL, "data": d["fingerprint"], "period": period,
           "measure": "excess over T-bills on margin",
           "costs": {"taker_fee": d["costs"].taker_fee, "slippage_bps": d["costs"].default_slippage_bps},
           "rebalance": f"band {BAND_REL:.0%} of each target notional",
           "facts": facts(d),
           "decisions": {"rebalances_with_positions": int(on.loc[sun].sum()), "days_with_positions": float(on.mean()),
                         "contracts_traded": len(traded),
                         "mean_long_names": float((Wd > 0).sum(axis=1)[on].mean()) if on.any() else 0.0,
                         "mean_short_names": float((Wd < 0).sum(axis=1)[on].mean()) if on.any() else 0.0},
           "excess": walkforward.summary(r) if len(r) else None,
           "excess_costs_x2": walkforward.summary(r2) if len(r2) else None,
           "by_year": R13.by_year(r) if len(r) else {}, "sharpe_halves": halves(r) if len(r) else [np.nan, np.nan],
           "regimes": R7._regime_ok(walkforward.by_regime(r, reg)) if len(r) else None,
           "psr_vs_0": psr, "dsr_program_null_variance": dsr, "dsr_null_variance_1_over_window": dsr_w,
           "n_trials_program": n_prog,
           "benchmarks_same_window": metrics_window.benchmarks_in_window(period[0], period[1], BENCH_COSTS)
           if len(r) else {},
           "gross_split": gross_split(W, O, F),
           "information_coefficient": information_coefficient(d["si"], d["universe"], p.open),
           "si_vs_past_week_return": past_week_correlation(d["si"], d["universe"], p.open, p.close),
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
        if _n_program() != n_prog:
            raise SystemExit(f"registry count {_n_program()} differs from the {n_prog} used for the DSR")
    return out, r


# ------------------------------------------------------------------ main
def preregistered() -> bool:
    path = RESULTS_DIR.parent / "preregistration.md"
    committed = registry._git("status", "--porcelain", "--", str(path)) == ""
    return committed and "## Runda 22" in path.read_text(encoding="utf-8")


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
    (RESULTS_DIR / "R22_summary.json").write_text(json.dumps(registry._clean(summ), indent=1, ensure_ascii=False))
    return summ


def main(argv=None) -> int:
    argv = list(argv or [])
    if argv[:1] == ["windows"]:
        if len(argv) < 2:
            raise SystemExit("usage: windows <output csv>")
        w = windows(universe())
        w.to_csv(argv[1], index=False)
        print(len(w), "contracts ->", argv[1])
        return 0
    if argv[:1] == ["report"]:
        print(json.dumps(registry._clean(facts(load_r22a())), indent=1))
        return 0
    if not preregistered():
        raise SystemExit("round 22 is not pre-registered in a committed research/preregistration.md")
    if _done():
        print(FAMILY, "already in the registry: kept, not rerun", flush=True)
        return 0
    t0 = time.time()
    d = load_r22a()
    f = facts(d)
    if f["coverage"] < MIN_COVERAGE:
        raise SystemExit(f"R22A: signal coverage {f['coverage']:.2f} is below the pre-registered {MIN_COVERAGE}")
    out, r = run(d)
    summ = write_outputs(out, r)
    registry.log_event("round22_summary", {"candidates": summ["candidates"], "n_trials_program": out["n_trials_program"]})
    print(FAMILY, f"{time.time() - t0:.0f}s", "candidate:", out["candidate"], "excess:", out["excess"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
