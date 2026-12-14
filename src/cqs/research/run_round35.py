"""Round 35 (research/preregistration.md, "Runda 35"): a composite of three data sources (15-minute realized
variance from Binance bars, funding from Binance, estimated supply growth from Coin Metrics), long only the best third
of the liquid universe, hedged without shorting single altcoins (`cqs.strategies.composite`).

R35A  long leg + equal-weight short of the round-8 top-20 alt basket for the same notional.
R35B  long leg + BTCUSDT short of beta x the long notional (90-day beta of the long basket on BTC, clipped 0.5..2).
Two trials. Engine with R8 costs (taker 5 bp, slippage 10 bp, 2 bp BTC/ETH), actual funding, band 20%, excess over
T-bills on margin, from the Monday after the first Sunday with MIN_MEMBERS composites to 2025-05-31.

Run: python -m cqs.research.run_round35 download   (15-minute bars to 2025-05 and Coin Metrics supply)
     python -m cqs.research.run_round35 report     (facts before the pre-registration: counts only)
     python -m cqs.research.run_round35            -> research/results/R35A.json, R35B.json, *_daily.csv, R35_summary.json
Never rerun once in the registry. Refuses to start unless the round-35 section of the pre-registration is committed.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from cqs.backtest import engine, metrics
from cqs.data import coinmetrics as CM
from cqs.data import store
from cqs.data.universe import UniverseRules, eligible
from cqs.research import metrics_window, registry, stats, walkforward
from cqs.research import panel as panel_mod
from cqs.research import run_round5 as R5
from cqs.research import run_round7 as R7
from cqs.research import run_round8 as R8
from cqs.research import run_round13 as R13
from cqs.research import run_round22 as R22
from cqs.research import run_round30 as R30
from cqs.research import run_round31 as R31
from cqs.research.run_ext import _name
from cqs.research.run_family import COSTS as BENCH_COSTS
from cqs.research.run_family import RESULTS_DIR
from cqs.research.run_round14 import daily_panel
from cqs.strategies import composite as CP
from cqs.strategies import dilution, listings, supply
from cqs.strategies import realized_var as RVM

FAMILIES = ("R35A", "R35B")
BAND_REL = 0.20
SCAN_FROM = pd.Timestamp("2020-12-06", tz="UTC")      # R31A's first Sunday with 30 variance values
LAST_DAY = pd.Timestamp("2025-05-31", tz="UTC")
SHARPE_MIN = 1.0
DSR_MIN = 0.95
DD_MIN = -0.25
MIN_REBALANCE_SHARE = 0.90                            # Sundays with positions / decision Sundays
COMPARE = ("R9A_oos.csv", "R14A_oos.csv", "R21A_daily.csv", "R24A_daily.csv", "R31A_daily.csv", "R32A_daily.csv")
PARAMS = dict(q="1/3", leg=CP.LEG, min_members=CP.MIN_MEMBERS, min_names=CP.MIN_NAMES, min_signals=CP.MIN_SIGNALS,
              variance="R31A 15m 28d", funding_days=CP.FUNDING_DAYS, funding_min=CP.FUNDING_MIN,
              dilution_days=CP.DILUTION_DAYS, band_rel=BAND_REL)
HEDGES = {"R35A": dict(hedge="top20_alt_basket"),
          "R35B": dict(hedge="btc_beta", beta_days=CP.BETA_DAYS, beta_min_obs=CP.BETA_MIN_OBS, beta_clip=CP.BETA_CLIP)}
LABEL = ("R14A liquid universe: composite of ranks of low 15m realized variance (28d), low 7d funding and low 180d "
         "Coin Metrics supply growth; long the best third, equal weights +0.5; hedge {hedge}; weekly, 1d")


# ------------------------------------------------------------------ data
def download(log=print) -> dict:
    """15-minute bars of the universe members (R31A's downloader, archive months to 2025-05) and Coin Metrics
    estimated supply of the mapped assets."""
    out = {"bars": R31.download(log=log)}
    first_perp, _ = R7.listing_dates()
    out["coinmetrics"] = CM.download([s for s in sorted(first_perp) if s not in supply.EXCLUDED], log=log)
    return out


def load() -> dict:
    uni, members = R31.members_since(SCAN_FROM)
    first_perp, _ = R7.listing_dates()
    allc = [s for s in sorted(first_perp) if s not in supply.EXCLUDED]
    basket = eligible(daily_panel(allc), UniverseRules(top_n=20))
    basket = basket[[c for c in basket.columns if c != listings.HEDGE and c not in listings.INDEX
                     and c not in listings.STABLE and bool(basket.loc[SCAN_FROM:LAST_DAY, c].any())]]
    syms = list(dict.fromkeys(members + list(basket.columns) + [listings.HEDGE]))
    p = panel_mod.load(syms)
    idx = p.close.index
    uni = uni.reindex(index=idx, columns=p.close.columns, fill_value=False).fillna(False).astype(bool)
    uni[listings.HEDGE] = False
    basket = basket.reindex(index=idx, columns=p.close.columns, fill_value=False).fillna(False).astype(bool)
    sun = R30._sundays(idx, SCAN_FROM, LAST_DAY)
    have = [s for s in members if R31.bars_path(s).exists()]
    var = RVM.variance_panel(have, sun, R31._load_bars).reindex(columns=members)
    fund = CP.sunday_funding(p.funding.reindex(columns=[c for c in members if c in p.funding.columns]), sun)
    fund = fund.reindex(columns=members)
    cmap = CM.load_map()
    S = CM.usable(CM.estimated_supply(CM.load_supply()))
    dil = dilution.contract_growth(S, cmap, members, idx, CP.DILUTION_DAYS).reindex(sun)
    mem = uni.loc[sun, members]
    ranks = {k: CP.oriented_ranks(v, mem) for k, v in (("variance", var), ("funding", fund), ("dilution", dil))}
    comp = CP.composite(list(ranks.values()))
    paths = R8._paths(syms) + [R31.bars_path(s) for s in have] + [CM.supply_path()]
    return dict(p=p, universe=uni, members=members, basket=basket, sundays=sun, signals=dict(variance=var,
                funding=fund, dilution=dil), ranks=ranks, composite=comp, rf=R7.rf_daily(idx), costs=R8._costs(),
                btc=p.close[listings.HEDGE], fingerprint=R7._fp(paths),
                missing_bars=[s for s in members if s not in have],
                missing_funding=[s for s in syms if s not in p.funding.columns],
                unmapped=sorted(c for c in members if c not in cmap))


def first_decision(d: dict) -> pd.Timestamp:
    n = d["composite"].notna().sum(axis=1)
    ok = n.index[n >= CP.MIN_MEMBERS]
    if not len(ok):
        raise SystemExit("no Sunday with enough composites")
    return ok.min()


def facts(d: dict) -> dict:
    """Facts before the pre-registration: how many members have each signal and a composite. Only whether a value
    exists is used, never its size."""
    sun, mem = d["sundays"], d["universe"].loc[d["sundays"], d["members"]]
    out = {"member_contracts": len(d["members"]), "missing_bars": d["missing_bars"],
           "missing_funding": d["missing_funding"], "unmapped_to_coinmetrics": d["unmapped"],
           "basket_contracts": int(d["basket"].any().sum()), "decision_sundays_scanned": int(len(sun))}
    has = {k: (v.notna() & mem) for k, v in d["signals"].items()}
    has["composite"] = d["composite"].notna() & mem
    fd = first_decision(d)
    out["first_sunday_with_min_composites"] = str(fd.date())
    by_year = {}
    for y in sorted(set(sun.year)):
        k = (sun.year == y) & (sun >= fd)
        if not k.any():
            continue
        by_year[str(y)] = {"sundays": int(k.sum()), "members_mean": float(mem[k].sum(axis=1).mean())} | {
            f"{n}_mean": float(h[k].sum(axis=1).mean()) for n, h in has.items()} | {
            "composite_min": int(has["composite"][k].sum(axis=1).min())}
    out["by_year"] = by_year
    after = sun >= fd
    out["sundays_from_first"] = int(after.sum())
    out["sundays_below_min_after_first"] = int((has["composite"][after].sum(axis=1) < CP.MIN_MEMBERS).sum())
    return out


# ------------------------------------------------------------------ weights
def long_leg(d: dict) -> pd.DataFrame:
    p = d["p"]
    lm = CP.long_members(d["composite"], p.close.index)
    L = CP.long_weights(lm, p.close.reindex(columns=lm.columns))
    fd = first_decision(d)
    L.loc[(L.index < fd) | (L.index > LAST_DAY)] = 0.0
    return L


def build_weights(d: dict, fam: str) -> tuple[pd.DataFrame, pd.Series | None]:
    p, L = d["p"], long_leg(d)
    if fam == "R35A":
        W, beta = CP.hedge_basket(L, d["basket"], p.close), None
    else:
        beta = CP.basket_beta(L, p.close, p.close[listings.HEDGE])
        W = CP.hedge_btc(L, beta, listings.HEDGE, p.close)
    W = W.reindex(columns=p.close.columns, fill_value=0.0)
    fd = first_decision(d)
    W.loc[(W.index < fd) | (W.index > LAST_DAY)] = 0.0
    return W, beta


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


def signal_ics(d: dict, fd: pd.Timestamp) -> dict:
    """Weekly Spearman IC (Monday open -> next Monday open) of each oriented rank and of the composite."""
    p = d["p"]
    fwd = p.open.shift(-8) / p.open.shift(-1) - 1.0
    U = d["universe"]
    out = {}
    for k, v in list(d["ranks"].items()) + [("composite", d["composite"])]:
        sig = v.reindex(index=p.close.index)
        out[k] = R30.sunday_spearman(sig, U, fwd, start=fd, end=LAST_DAY)
    return out


def checks(out: dict) -> dict:
    ex, x2 = out["excess"] or {}, out["excess_costs_x2"] or {}
    reg = out.get("regimes") or {}
    best = max((v["sharpe"] for v in (out.get("benchmarks_same_window") or {}).values()
                if v.get("sharpe") is not None and np.isfinite(v["sharpe"])), default=np.nan)
    sr = ex.get("sharpe")
    ok = R22._ok
    dec = out["decisions"]
    return {
        "rebalances_ge_90pct": dec["rebalances_with_positions"] >= MIN_REBALANCE_SHARE * dec["decision_sundays"],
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
def run(d: dict, fam: str, log: bool = True) -> tuple[dict, pd.Series]:
    p = d["p"]
    fd = first_decision(d)
    start = fd + pd.Timedelta(days=1)
    W, beta = build_weights(d, fam)
    traded = [c for c in W.columns if bool((W[c] != 0).any())]
    missing = [c for c in traded if c not in p.funding.columns]
    if missing:
        raise SystemExit(f"{fam}: no funding data for {len(missing)} traded contracts, e.g. {missing[:5]}")
    W = W[traded]
    O, H, L_, C = (x.reindex(columns=W.columns) for x in (p.open, p.high, p.low, p.close))
    F = p.funding.reindex(columns=W.columns)
    res = engine.run(O, H, L_, C, W, d["costs"], funding=F, rebalance_band_rel=BAND_REL)
    res2 = engine.run(O, H, L_, C, W, d["costs"].scaled(2), funding=F, rebalance_band_rel=BAND_REL)
    r = R13.excess_daily(res, d["rf"]).loc[start:LAST_DAY]
    r2 = R13.excess_daily(res2, d["rf"]).loc[start:LAST_DAY]
    m = metrics.compute(res)
    m["sharpe_excess"] = walkforward.ann_sharpe(r)
    m["total_excess_return"] = float((1 + r).prod() - 1)
    period = (str(r.index[0].date()), str(r.index[-1].date()))
    n_prog = R22._n_program() + (1 if log else 0)
    arr = r.to_numpy()
    reg = walkforward.regimes(d["btc"])
    Wd = W.loc[start:LAST_DAY]
    on = (Wd != 0).any(axis=1)
    dec = (W.loc[fd:LAST_DAY] != 0).any(axis=1)
    dec = dec[dec.index.dayofweek == 6]
    longs = (Wd > 0).sum(axis=1)
    out = {"family": fam, "variant": _name(f"r35_{HEDGES[fam]['hedge']}", {}), "market": LABEL.format(**HEDGES[fam]),
           "data": d["fingerprint"], "period": period, "measure": "excess over T-bills on margin",
           "costs": {"taker_fee": d["costs"].taker_fee, "slippage_bps": d["costs"].default_slippage_bps},
           "rebalance": f"band {BAND_REL:.0%} of each target notional", "first_decision": str(fd.date()),
           "decisions": {"rebalances_with_positions": int(dec.sum()), "decision_sundays": int(len(dec)),
                         "days_with_positions": float(on.mean()), "contracts_traded": len(traded),
                         "mean_long_names": float(longs[on].mean()) if on.any() else 0.0,
                         "mean_gross": float(Wd.abs().sum(axis=1)[on].mean()) if on.any() else 0.0},
           "excess": walkforward.summary(r), "excess_costs_x2": walkforward.summary(r2),
           "by_year": R13.by_year(r), "sharpe_halves": R22.halves(r),
           "regimes": R7._regime_ok(walkforward.by_regime(r, reg)),
           "psr_vs_0": stats.probabilistic_sharpe(arr, 0.0),
           "dsr_program_null_variance": stats.deflated_sharpe(arr, n_prog, 1.0 / R5.T_DAYS),
           "dsr_null_variance_1_over_window": stats.deflated_sharpe(arr, n_prog, 1.0 / len(arr)),
           "n_trials_program": n_prog,
           "benchmarks_same_window": metrics_window.benchmarks_in_window(period[0], period[1], BENCH_COSTS),
           "gross_split": R22.gross_split(W, O, F, start=start),
           "leg_betas_on_btc": R31.leg_betas(W, O, p.open[listings.HEDGE], start=start, end=LAST_DAY),
           "engine_metrics": {k: m[k] for k in ("sharpe", "cagr", "max_drawdown", "n_trades", "win_rate",
                                                "profit_factor", "exposure", "turnover_per_year", "costs_paid",
                                                "funding_paid")},
           "correlation": correlations(r)}
    if beta is not None:
        b = beta.loc[start:LAST_DAY].dropna()
        out["beta_used"] = {"mean": float(b.mean()), "min": float(b.min()), "max": float(b.max())} if len(b) else None
    out["checks"] = checks(out)
    out["candidate"] = all(out["checks"].values())
    json.dumps(registry._clean(out))
    if log:
        registry.log_experiment(fam, out["variant"], PARAMS | HEDGES[fam] | {"market": out["market"]}, m,
                                d["fingerprint"], period, sharpe_per_period=stats.sharpe_per_period(arr))
        if R22._n_program() != n_prog:
            raise SystemExit(f"registry count {R22._n_program()} differs from the {n_prog} used for the DSR")
    return out, r


def preregistered() -> bool:
    path = RESULTS_DIR.parent / "preregistration.md"
    committed = registry._git("status", "--porcelain", "--", str(path)) == ""
    return committed and "## Runda 35" in path.read_text(encoding="utf-8")


def main(argv=None) -> int:
    argv = list(argv or [])
    if argv[:1] == ["download"]:
        print(json.dumps(registry._clean(download()), indent=1))
        return 0
    if argv[:1] == ["report"]:
        print(json.dumps(registry._clean(facts(load())), indent=1))
        return 0
    if not preregistered():
        raise SystemExit("round 35 is not pre-registered in a committed research/preregistration.md")
    if any(registry.trial_count(f) > 0 for f in FAMILIES):
        print("round 35 already in the registry: kept, not rerun", flush=True)
        return 0
    t0 = time.time()
    d = load()
    outs = {}
    for fam in FAMILIES:
        out, r = run(d, fam)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        r.rename(fam).to_csv(RESULTS_DIR / f"{fam}_daily.csv")
        (RESULTS_DIR / f"{fam}.json").write_text(json.dumps(registry._clean(out), indent=1, ensure_ascii=False))
        outs[fam] = out
        print(fam, f"{time.time() - t0:.0f}s", "candidate:", out["candidate"], "excess:", out["excess"], flush=True)
    summ = {"families": {f: {"candidate": o["candidate"], "checks": o["checks"], "excess": o["excess"],
                             "excess_costs_x2": o["excess_costs_x2"], "dsr": o["dsr_program_null_variance"]}
                         for f, o in outs.items()},
            "signal_ics_diagnostic": signal_ics(d, first_decision(d)),
            "n_trials_program": outs[FAMILIES[-1]]["n_trials_program"],
            "candidates": [f for f, o in outs.items() if o["candidate"]]}
    (RESULTS_DIR / "R35_summary.json").write_text(json.dumps(registry._clean(summ), indent=1, ensure_ascii=False))
    registry.log_event("round35_summary", {"candidates": summ["candidates"], "n_trials_program": summ["n_trials_program"]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
