"""Round 36 (research/preregistration.md, "Runda 36"): stablecoin issuance (USDT + USDC on-chain supply, Coin
Metrics) as a weekly capital-inflow signal for the BTC and ETH perpetuals (`cqs.strategies.stablecoin_flow`).

R36A  long BTCUSDT and ETHUSDT (0.5 of equity each) for the week after a Sunday whose 7-day net issuance is > 0.
R36B  the same, each coin only while its close is also above its 200-day average (flow AND trend).
Two trials. Engine with R8 costs (taker 5 bp, 2 bp slippage on BTC/ETH), actual funding, band 20%, excess over
T-bills on margin, from the Monday after the first Sunday where every input exists (FIRST_DECISION) to 2025-05-31.

Run: python -m cqs.research.run_round36 download   (Coin Metrics SplyCur of usdt and usdc, to 2025-05-31)
     python -m cqs.research.run_round36 report     (facts before the pre-registration: coverage only)
     python -m cqs.research.run_round36            -> research/results/R36A.json, R36B.json, *_daily.csv, R36_summary.json
Never rerun once in the registry. Refuses to start unless the round-36 section of the pre-registration is committed.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from cqs import config
from cqs.backtest import engine, metrics
from cqs.data import coinmetrics as CM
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
from cqs.strategies import stablecoin_flow as SF

FAMILIES = ("R36A", "R36B")
BAND_REL = 0.20
LAST_DAY = pd.Timestamp("2025-05-31", tz="UTC")
SHARPE_MIN, DSR_MIN, DD_MIN = 1.0, 0.95, -0.25
MIN_ENTRIES = 15
COMPARE = ("R21A_daily.csv", "R24A_daily.csv", "R32A_daily.csv", "R35A_daily.csv")
PARAMS = dict(assets=list(SF.ASSETS), lookback=SF.LOOKBACK, delay=SF.DELAY, leg=SF.LEG, band_rel=BAND_REL)
LABELS = {"R36A": "BTCUSDT+ETHUSDT perps, long 0.5 each for the week after a Sunday with 7-day USDT+USDC net "
                  "issuance > 0 (Coin Metrics SplyCur, 1-day delay), flat otherwise, 1d",
          "R36B": "as R36A, each coin only while its close is above its 200-day SMA (flow and trend), 1d"}


def data_path():
    return config.DATA_DIR / "coinmetrics" / "stablecoin_supply.parquet"


# ------------------------------------------------------------------ data
def download() -> dict:
    sources: dict = {}
    df = CM.fetch_metric(list(SF.ASSETS), "SplyCur", sources)
    data_path().parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(data_path(), index=False)
    man = {"rows": int(len(df)), "assets": sorted(df["asset"].unique()), "first": str(df["day"].min()),
           "last": str(df["day"].max()), "sources": sources}
    data_path().with_suffix(".manifest.json").write_text(json.dumps(man, indent=0))
    return {k: v for k, v in man.items() if k != "sources"}


def load(path=None) -> dict:
    path = path or data_path()
    rows = pd.read_parquet(path)
    rows["day"] = pd.to_datetime(rows["day"], utc=True)
    rows = rows[rows["day"] <= LAST_DAY]
    wide = rows.pivot_table(index="day", columns="asset", values="value", aggfunc="last").sort_index()
    total = SF.aggregate(wide)
    g = SF.flow(total)
    p = panel_mod.load(list(SF.COINS))
    close = p.close[list(SF.COINS)].loc[:LAST_DAY]
    trend = SF.sma_trend(close)
    paths = R8._paths(list(SF.COINS)) + [path]
    return dict(p=p, wide=wide, total=total, g=g, close=close, trend=trend, rf=R7.rf_daily(p.close.index),
                costs=R8._costs(), btc=p.close["BTCUSDT"], fingerprint=R7._fp(paths),
                missing_funding=[c for c in SF.COINS if c not in p.funding.columns])


def first_decision(d: dict) -> pd.Timestamp:
    """First Sunday with a flow value, both closes and both 200-day averages (availability only, no values)."""
    idx = d["close"].index
    sma_ok = d["close"].rolling(SF.SMA_DAYS, min_periods=SF.SMA_DAYS).mean().notna().all(axis=1)
    ok = d["g"].reindex(idx).notna() & sma_ok & d["close"].notna().all(axis=1)
    sun = idx[(idx.dayofweek == 6) & ok.to_numpy()]
    return sun.min()


def sundays(d: dict) -> pd.DatetimeIndex:
    idx = d["close"].index
    fd = first_decision(d)
    return idx[(idx.dayofweek == 6) & (idx >= fd) & (idx <= LAST_DAY)]


def facts(d: dict) -> dict:
    sun = sundays(d)
    w = d["wide"].reindex(columns=list(SF.ASSETS))
    out = {"first_stamp": {a: str(w[a].first_valid_index()) for a in w.columns},
           "last_stamp": {a: str(w[a].last_valid_index()) for a in w.columns},
           "first_decision": str(first_decision(d).date()), "decision_sundays": int(len(sun)),
           "sundays_without_flow": int(d["g"].reindex(sun).isna().sum()),
           "missing_stamp_days_since_2019_06": {a: int(w[a].reindex(pd.date_range(
               pd.Timestamp("2019-06-01", tz="UTC"), LAST_DAY, freq="D")).isna().sum()) for a in w.columns},
           "missing_funding": d["missing_funding"]}
    return out


# ------------------------------------------------------------------ run
def build_weights(d: dict, fam: str) -> pd.DataFrame:
    W = SF.weights(d["g"], d["close"], d["trend"] if fam == "R36B" else None)
    fd = first_decision(d)
    W.loc[(W.index < fd) | (W.index > LAST_DAY)] = 0.0
    return W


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
    ex, x2 = out["excess"] or {}, out["excess_costs_x2"] or {}
    reg = out.get("regimes") or {}
    best = max((v["sharpe"] for v in (out.get("benchmarks_same_window") or {}).values()
                if v.get("sharpe") is not None and np.isfinite(v["sharpe"])), default=np.nan)
    sr = ex.get("sharpe")
    ok = R22._ok
    return {
        f"entries_ge_{MIN_ENTRIES}": out["decisions"]["entries"] >= MIN_ENTRIES,
        "sharpe_ge_1": ok(sr, lambda x: x >= SHARPE_MIN),
        "dsr_ge_0_95": ok(out.get("dsr_program_null_variance"), lambda x: x >= DSR_MIN),
        "both_halves_positive": all(ok(h, lambda x: x > 0) for h in out["sharpe_halves"]),
        "max_dd_within_25pct": ok(ex.get("max_drawdown"), lambda x: x >= DD_MIN),
        "positive_at_costs_x2": ok(x2.get("total_return"), lambda x: x > 0),
        "sharpe_ge_0_bull_bear_range": all(ok((reg.get(k) or {}).get("sharpe"), lambda x: x >= 0)
                                           for k in ("bull", "bear", "range")),
        "beats_benchmarks": ok(sr, lambda x: np.isfinite(best) and x > best),
    }


def simulate(d: dict, fam: str):
    """Weights, engine result and the excess series at costs x1 and x2 from the Monday after FIRST_DECISION to
    LAST_DAY (used by `run` and by the final test)."""
    p = d["p"]
    start = first_decision(d) + pd.Timedelta(days=1)
    W = build_weights(d, fam)
    cols = list(SF.COINS)
    O, H, L, C = (x.reindex(index=W.index, columns=cols) for x in (p.open, p.high, p.low, p.close))
    F = p.funding.reindex(columns=cols)
    res = engine.run(O, H, L, C, W, d["costs"], funding=F, rebalance_band_rel=BAND_REL)
    res2 = engine.run(O, H, L, C, W, d["costs"].scaled(2), funding=F, rebalance_band_rel=BAND_REL)
    r = R13.excess_daily(res, d["rf"]).loc[start:LAST_DAY]
    r2 = R13.excess_daily(res2, d["rf"]).loc[start:LAST_DAY]
    return W, res, r, r2


def run(d: dict, fam: str, log: bool = True) -> tuple[dict, pd.Series]:
    p = d["p"]
    if d["missing_funding"]:
        raise SystemExit(f"{fam}: no funding for {d['missing_funding']}")
    fd = first_decision(d)
    start = fd + pd.Timedelta(days=1)
    cols = list(SF.COINS)
    W, res, r, r2 = simulate(d, fam)
    m = metrics.compute(res)
    m["sharpe_excess"] = walkforward.ann_sharpe(r)
    m["total_excess_return"] = float((1 + r).prod() - 1)
    period = (str(r.index[0].date()), str(r.index[-1].date()))
    n_prog = R22._n_program() + (1 if log else 0)
    arr = r.to_numpy()
    Wd = W.loc[start:LAST_DAY]
    out = {"family": fam, "variant": _name(f"r36_{fam.lower()}_stablecoin_flow", dict(lookback=SF.LOOKBACK)),
           "market": LABELS[fam], "data": d["fingerprint"], "period": period,
           "measure": "excess over T-bills on margin", "first_decision": str(fd.date()),
           "costs": {"taker_fee": d["costs"].taker_fee, "slippage_bps": d["costs"].slippage_bps},
           "decisions": {"entries": SF.entries(W.loc[fd:LAST_DAY]),
                         "share_days_long": {c: float((Wd[c] > 0).mean()) for c in cols},
                         "decision_sundays": int(len(sundays(d)))},
           "excess": walkforward.summary(r), "excess_costs_x2": walkforward.summary(r2),
           "by_year": R13.by_year(r), "sharpe_halves": R22.halves(r),
           "regimes": R7._regime_ok(walkforward.by_regime(r, walkforward.regimes(d["btc"]))),
           "psr_vs_0": stats.probabilistic_sharpe(arr, 0.0),
           "dsr_program_null_variance": stats.deflated_sharpe(arr, n_prog, 1.0 / R5.T_DAYS),
           "dsr_null_variance_1_over_window": stats.deflated_sharpe(arr, n_prog, 1.0 / len(arr)),
           "n_trials_program": n_prog,
           "benchmarks_same_window": metrics_window.benchmarks_in_window(period[0], period[1], BENCH_COSTS),
           "engine_metrics": {k: m[k] for k in ("sharpe", "cagr", "max_drawdown", "n_trades", "exposure",
                                                "turnover_per_year", "costs_paid", "funding_paid")},
           "correlation": correlations(r)}
    out["checks"] = checks(out)
    out["candidate"] = all(out["checks"].values())
    json.dumps(registry._clean(out))
    if log:
        registry.log_experiment(fam, out["variant"], PARAMS | {"market": LABELS[fam]}, m, d["fingerprint"], period,
                                sharpe_per_period=stats.sharpe_per_period(arr))
        if R22._n_program() != n_prog:
            raise SystemExit(f"registry count {R22._n_program()} differs from the {n_prog} used for the DSR")
    return out, r


def diagnostics(d: dict) -> dict:
    """After the trials (not a trial): next-week returns after inflow and outflow Sundays, and how often the flow
    signal agrees with the 200-day trend."""
    sun = sundays(d)
    g = d["g"].reindex(sun)
    agree = {c: float(((g > 0) == d["trend"][c].reindex(sun)).mean()) for c in SF.COINS}
    return {"conditional_returns": SF.conditional_returns(d["g"], d["p"].open[list(SF.COINS)], sun),
            "share_sundays_inflow": float((g > 0).mean()), "agreement_with_sma200": agree}


def preregistered() -> bool:
    path = RESULTS_DIR.parent / "preregistration.md"
    committed = registry._git("status", "--porcelain", "--", str(path)) == ""
    return committed and "## Runda 36" in path.read_text(encoding="utf-8")


def main(argv=None) -> int:
    argv = list(argv or [])
    if argv[:1] == ["download"]:
        print(json.dumps(download(), indent=1))
        return 0
    if argv[:1] == ["report"]:
        print(json.dumps(registry._clean(facts(load())), indent=1))
        return 0
    if not preregistered():
        raise SystemExit("round 36 is not pre-registered in a committed research/preregistration.md")
    if any(registry.trial_count(f) > 0 for f in FAMILIES):
        print("round 36 already in the registry: kept, not rerun", flush=True)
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
            "diagnostics": diagnostics(d), "n_trials_program": outs[FAMILIES[-1]]["n_trials_program"],
            "candidates": [f for f, o in outs.items() if o["candidate"]]}
    (RESULTS_DIR / "R36_summary.json").write_text(json.dumps(registry._clean(summ), indent=1, ensure_ascii=False))
    registry.log_event("round36_summary", {"candidates": summ["candidates"], "n_trials_program": summ["n_trials_program"]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
