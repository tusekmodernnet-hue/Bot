"""Round 21 (research/preregistration.md, "Runda 21"): shorts in the 14 days before large insider token unlocks.

R21A  insider unlock days of the tokens in research/data/unlock_token_map.csv (DefiLlama adapters, documented
      cliff and step entries of the "insiders" and "privateSale" categories, `cqs.data.unlocks`); an event releases
      at least 1% of the estimated circulating supply (Coin Metrics) known at the decision close of E - 15. A liquid
      Binance USDT perpetual (30 bars, 30-day mean quote volume >= 20M USDT) is shorted from the open of E - 14 to
      the open of E: -0.05 of equity per token, at most 20, top-20 alt basket hedge, R9A's stop (k = 1). One trial.
Measured in excess of T-bills on the margin (50% of gross notional, at most the equity) from 2022-01-01 to
2025-05-31, through the engine: next-day open, taker fee, 10 bp slippage (2 bp BTC and ETH), actual funding,
rebalance band 20%.

Run: python -m cqs.data.unlocks build --repo <mirror checkout>   (writes research/data/unlock_insider_days.csv)
     python -m cqs.research.run_round21 report                    (facts checked before the pre-registration, no prices)
     python -m cqs.research.run_round21                           -> research/results/R21A.json, R21A_daily.csv,
                                                                     R21A_events.csv, R21_summary.json
The family is never rerun once in the registry. The runner refuses to start unless the round-21 section of the
pre-registration is committed, and refuses traded contracts without funding data.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from cqs.backtest import engine, metrics
from cqs.data import coinmetrics as CM
from cqs.data import unlocks as UL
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
from cqs.strategies import unlocks as U

FAMILY = "R21A"
PARAMS = dict(hold=U.HOLD, min_size=U.MIN_SIZE, min_qv=U.MIN_QV, size=U.SIZE, max_shorts=U.MAX_SHORTS,
              stop=U.STOP_K)
NAME = _name("r21a_pre_unlock_shorts", dict(hold=U.HOLD, min_size=U.MIN_SIZE))
BAND_REL = 0.20
START = pd.Timestamp("2022-01-01", tz="UTC")
LAST_DAY = pd.Timestamp("2025-05-31", tz="UTC")      # last research day; an event's E must not be later
MIN_ENTRIES = 30
SHARPE_MIN = 1.0
DSR_MIN = 0.95
DD_MIN = -0.25
EXCLUDED = listings.INDEX | listings.STABLE | {"BTCUSDT", "ETHUSDT"}
COMPARE = ("R9A_oos.csv", "R14A_oos.csv")
SIZE_BUCKETS = ((0.01, 0.05), (0.05, 0.10), (0.10, np.inf))
LABEL = ("insider (team, advisors, investors) cliff/step unlocks >= 1% of estimated circulating supply, DefiLlama "
         "adapters: short the Binance USDT perp from the open of E-14 to the open of E, 30 bars and 20M USDT, -0.05 "
         "each, max 20, top20 alt basket hedge, close stop at 2x the entry open, 1d")


# ------------------------------------------------------------------ data
def load_r21a() -> dict:
    first_perp, _ = R7.listing_dates()
    perps = sorted(first_perp)
    ev = U.events(UL.load_days(), UL.load_map(), perps, EXCLUDED)
    ev = ev[(ev["E"] - pd.Timedelta(days=U.LEAD) >= START) & (ev["E"] <= LAST_DAY)].reset_index(drop=True)
    cmap = CM.load_map()
    S = CM.usable(CM.estimated_supply(CM.load_supply()))
    ev = U.sized(ev, S, cmap)
    top = R7._top50()
    basket = eligible(daily_panel(top), UniverseRules(top_n=20))
    basket = basket[[c for c in basket.columns if c != listings.HEDGE and c not in listings.INDEX
                     and c not in listings.STABLE and bool(basket[c].any())]]
    syms = list(dict.fromkeys(sorted(set(ev["perp"])) + list(basket.columns) + [listings.HEDGE]))
    p = panel_mod.load(syms)
    basket = basket.reindex(index=p.close.index, columns=p.close.columns, fill_value=False).fillna(False).astype(bool)
    ev["eligible"] = U.eligible(ev, p.close, p.quote_volume).to_numpy()
    fp = f"{R7._fp(R8._paths(syms) + [CM.supply_path()])}+unlocks:{UL.fingerprint()}"
    return dict(p=p, events=ev, basket=basket, rf=R7.rf_daily(p.close.index), costs=R8._costs(),
                btc=p.close[listings.HEDGE], fingerprint=fp,
                missing_funding=[s for s in syms if s not in p.funding.columns],
                unmapped_supply=sorted({x for x in ev["perp"] if x not in cmap}))


def facts(d: dict) -> dict:
    """Facts checked before the pre-registration (no returns): events, sizes, eligibility, overlap."""
    ev = d["events"]
    el = ev[ev["eligible"]]
    days = pd.date_range(START, LAST_DAY, tz="UTC")
    act = pd.DataFrame(False, index=days, columns=sorted(set(el["perp"])))
    for p, E in zip(el["perp"], el["E"]):
        act.loc[E - pd.Timedelta(days=U.HOLD):E - pd.Timedelta(days=1), p] = True
    n = act.sum(axis=1)
    return {"events": int(len(ev)), "tokens": int(ev["perp"].nunique()),
            "without_supply": int(ev["S"].isna().sum()),
            "size_ge_min": int((ev["size"] >= U.MIN_SIZE).sum()),
            "eligible": int(len(el)), "eligible_tokens": int(el["perp"].nunique()),
            "eligible_by_year": {str(k): int(v) for k, v in el["E"].dt.year.value_counts().sort_index().items()},
            "eligible_by_token": {k: int(v) for k, v in el["perp"].value_counts().items()},
            "eligible_size_quantiles": {str(q): float(v) for q, v in el["size"].quantile([.1, .5, .9]).items()},
            "concurrent_windows_mean": float(n.mean()), "concurrent_windows_max": int(n.max()) if len(n) else 0,
            "unmapped_supply": d["unmapped_supply"], "missing_funding": d["missing_funding"]}


# ------------------------------------------------------------------ diagnostics
def gross_split(W: pd.DataFrame, open_: pd.DataFrame, funding: pd.DataFrame, start=START) -> dict:
    """Approximate gross P&L as a fraction of equity summed over days, by leg (short tokens, long basket), and the
    funding received by each leg; the weight decided at the close of day i-1 earns open i -> open i+1."""
    O = open_.reindex(index=W.index, columns=W.columns)
    r = (O.shift(-1) / O - 1.0).fillna(0.0)
    held = W.shift(1).fillna(0.0)
    m = W.index >= start
    pnl = (held * r)[m]
    out = {}
    F = funding.reindex(columns=W.columns).fillna(0.0) if funding is not None and len(funding) else None
    for leg, mask in (("short", held[m] < 0), ("basket", held[m] > 0)):
        s = pnl.where(mask).sum(axis=1)
        out[leg] = {"price_total": float(s.sum()),
                    "price_by_year": {str(y): float(v) for y, v in s.groupby(s.index.year).sum().items()}}
        if F is not None:
            w = held.where(mask, 0.0)
            f = -(w.reindex(F.index, method="ffill").fillna(0.0) * F).sum(axis=1)
            out[leg]["funding_received"] = float(f[f.index >= start].sum())
    return out


def event_stats(er: pd.DataFrame) -> dict:
    """Mean abnormal (token minus basket) open-to-open return of the eligible events over the 14-day window."""
    def one(x: pd.DataFrame) -> dict:
        a = x["abnormal"].dropna()
        if not len(a):
            return {"n": 0}
        t = float(a.mean() / (a.std(ddof=1) / np.sqrt(len(a)))) if len(a) > 2 and a.std(ddof=1) > 0 else None
        return {"n": int(len(a)), "mean": float(a.mean()), "median": float(a.median()), "t": t,
                "share_negative": float((a < 0).mean())}
    if not len(er):
        return {"all": {"n": 0}}
    out = {"all": one(er), "shorted": one(er[er["short"]]),
           "by_year": {str(y): one(g) for y, g in er.groupby(er["E"].dt.year)},
           "by_size": {f"{lo:.2f}-{hi:.2f}": one(er[(er["size"] >= lo) & (er["size"] < hi)]) for lo, hi in SIZE_BUCKETS}}
    first = er.sort_values("E").groupby("perp").head(1).index
    out["first_event_of_token"] = one(er.loc[first])
    out["later_events"] = one(er.drop(first))
    return out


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
    """Pre-registered candidate checks of round 21 (all must hold)."""
    ex, x2 = out["excess"] or {}, out["excess_costs_x2"] or {}
    reg = out.get("regimes") or {}
    best = max((v["sharpe"] for v in (out.get("benchmarks_same_window") or {}).values()
                if v.get("sharpe") is not None and np.isfinite(v["sharpe"])), default=np.nan)
    sr = ex.get("sharpe")
    return {
        "entries_ge_30": out["decisions"]["entries"] >= MIN_ENTRIES,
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
def run(d: dict, log: bool = True) -> tuple[dict, pd.Series, pd.DataFrame]:
    p, ev = d["p"], d["events"]
    el = ev[ev["eligible"]].reset_index(drop=True)
    held, stops, counts = U.held_shorts(p.open, p.close, el)
    W = supply.basket_weights(held, d["basket"], p.close, U.SIZE).reindex(columns=p.close.columns, fill_value=0.0)
    traded = [c for c in W.columns if bool((W[c] != 0).any())]
    missing = [c for c in traded if c not in p.funding.columns]
    if missing:
        raise SystemExit(f"R21A: no funding data for {len(missing)} traded contracts, e.g. {missing[:5]}")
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
    if log:
        registry.log_experiment(FAMILY, NAME, PARAMS | {"market": LABEL}, m, d["fingerprint"], period,
                                sharpe_per_period=stats.sharpe_per_period(r.to_numpy()) if len(r) > 2 else None)
    n_prog = len([x for x in registry.read() if x.get("type") == "experiment" and x.get("family") != "BENCH"])
    arr = r.to_numpy()
    psr = stats.probabilistic_sharpe(arr, 0.0) if len(arr) > 30 else float("nan")
    dsr = stats.deflated_sharpe(arr, n_prog, 1.0 / R5.T_DAYS) if len(arr) > 30 else float("nan")
    dsr_w = stats.deflated_sharpe(arr, n_prog, 1.0 / len(arr)) if len(arr) > 30 else float("nan")
    reg = walkforward.regimes(d["btc"])
    er = U.event_returns(el, held, p.open, d["basket"])
    n_short = held.sum(axis=1)
    out = {"family": FAMILY, "variant": NAME, "market": LABEL, "data": d["fingerprint"], "period": period,
           "measure": "excess over T-bills on margin", "source": UL.SOURCE,
           "costs": {"taker_fee": d["costs"].taker_fee, "slippage_bps": d["costs"].default_slippage_bps},
           "rebalance": f"band {BAND_REL:.0%} of each target notional; entries and exits always trade",
           "facts": facts(d),
           "decisions": counts | {"stops": len(stops), "tokens_traded": int(held.any().sum()),
                                  "mean_shorts": float(n_short.loc[START:].mean()),
                                  "max_shorts": int(n_short.max()) if len(n_short) else 0,
                                  "days_with_shorts": float((n_short.loc[START:] > 0).mean())},
           "stops": [s | {"decided": str(s["decided"].date()), "stopped": str(s["stopped"].date())} for s in stops],
           "excess": walkforward.summary(r) if len(r) else None,
           "excess_costs_x2": walkforward.summary(r2) if len(r2) else None,
           "by_year": R13.by_year(r) if len(r) else {}, "sharpe_halves": halves(r) if len(r) else [np.nan, np.nan],
           "regimes": R7._regime_ok(walkforward.by_regime(r, reg)) if len(r) else None,
           "psr_vs_0": psr, "dsr_program_null_variance": dsr, "dsr_null_variance_1_over_window": dsr_w,
           "n_trials_program": n_prog,
           "benchmarks_same_window": metrics_window.benchmarks_in_window(period[0], period[1], BENCH_COSTS)
           if len(r) else {},
           "gross_split": gross_split(W, O, F),
           "event_abnormal_returns": event_stats(er),
           "engine_metrics": {k: m[k] for k in ("sharpe", "cagr", "max_drawdown", "n_trades", "win_rate",
                                                "profit_factor", "exposure", "turnover_per_year", "costs_paid",
                                                "funding_paid")},
           "correlation": correlations(r)}
    out["checks"] = checks(out)
    out["candidate"] = all(out["checks"].values())
    return out, r, er


# ------------------------------------------------------------------ main
def preregistered() -> bool:
    path = RESULTS_DIR.parent / "preregistration.md"
    committed = registry._git("status", "--porcelain", "--", str(path)) == ""
    return committed and "## Runda 21" in path.read_text(encoding="utf-8")


def _done() -> bool:
    return registry.trial_count(FAMILY) > 0


def same_as_logged(out_metrics: dict, r: pd.Series) -> bool:
    """The recomputed trial equals the one in the registry (same code path and data, `log=False`)."""
    t = registry.trials(FAMILY)
    if len(t) != 1:
        return False
    logged = t[0]
    spp = stats.sharpe_per_period(r.to_numpy()) if len(r) > 2 else None
    keys = ("sharpe_excess", "total_excess_return", "sharpe", "cagr", "max_drawdown", "costs_paid", "funding_paid")
    return logged.get("sharpe_per_period") == registry._clean(spp) and \
        all(logged["metrics"].get(k) == registry._clean(out_metrics.get(k)) for k in keys)


def write_outputs(out: dict, r: pd.Series, er: pd.DataFrame) -> dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    r.rename(FAMILY).to_csv(RESULTS_DIR / f"{FAMILY}_daily.csv")
    er.to_csv(RESULTS_DIR / f"{FAMILY}_events.csv", index=False)
    (RESULTS_DIR / f"{FAMILY}.json").write_text(json.dumps(registry._clean(out), indent=1, ensure_ascii=False))
    summ = {"family": FAMILY, "candidate": out["candidate"], "checks": out["checks"], "excess": out["excess"],
            "excess_costs_x2": out["excess_costs_x2"], "psr_vs_0": out["psr_vs_0"],
            "dsr_program_null_variance": out["dsr_program_null_variance"], "n_trials_program": out["n_trials_program"],
            "entries": out["decisions"]["entries"], "candidates": [FAMILY] if out["candidate"] else []}
    (RESULTS_DIR / "R21_summary.json").write_text(json.dumps(registry._clean(summ), indent=1, ensure_ascii=False))
    return summ


def main(argv=None) -> int:
    argv = list(argv or [])
    if argv[:1] == ["report"]:
        print(json.dumps(registry._clean(facts(load_r21a())), indent=1))
        return 0
    if not preregistered():
        raise SystemExit("round 21 is not pre-registered in a committed research/preregistration.md")
    if argv[:1] == ["write-results"]:
        # The trial is in the registry but its report was not written (run of 2026-11-29: a stop date was not JSON
        # serialisable). Recompute it without logging, check it equals the logged trial, then write the files.
        if registry.trial_count(FAMILY) != 1:
            raise SystemExit("write-results needs exactly one logged R21A trial")
        d = load_r21a()
        out, r, er = run(d, log=False)
        if not same_as_logged(out["engine_metrics"] | {"sharpe_excess": walkforward.ann_sharpe(r),
                                                       "total_excess_return": float((1 + r).prod() - 1)}, r):
            raise SystemExit("recomputed R21A differs from the logged trial: nothing written")
        out["report_note"] = "written by write-results after the logged run failed to serialise its stop dates"
        summ = write_outputs(out, r, er)
        registry.log_event("round21_summary", {"candidates": summ["candidates"], "n_trials_program": out["n_trials_program"],
                                               "note": "report written by write-results; same metrics as the logged trial"})
        print(FAMILY, "results written; candidate:", out["candidate"], "excess:", out["excess"], flush=True)
        return 0
    if _done():
        print(FAMILY, "already in the registry: kept, not rerun", flush=True)
        return 0
    if not UL.days_path().exists():
        raise SystemExit("no unlock data: run python -m cqs.data.unlocks build first")
    t0 = time.time()
    d = load_r21a()
    out, r, er = run(d)
    summ = write_outputs(out, r, er)
    registry.log_event("round21_summary", {"candidates": summ["candidates"], "n_trials_program": out["n_trials_program"]})
    print(FAMILY, f"{time.time() - t0:.0f}s", "candidate:", out["candidate"], "excess:", out["excess"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
