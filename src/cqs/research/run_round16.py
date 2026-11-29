"""Round 16 (research/preregistration.md, "Runda 16"): capturing the funding payment around the settlement.

R16A  every USDT-M perpetual listed before the holdout (delisted ones included): take the side that receives an
      extreme funding rate h minutes before the settlement and leave one minute after it (see
      `cqs.strategies.funding_capture`). X in {0.5%, 1%, 2%} per settlement, h in {1, 30} minutes.
Measured in excess of T-bills on the margin, like rounds 7 to 15. Taker 0.05% and slippage 2 bp (BTC, ETH) or
10 bp (others) on both legs, the settled funding rate, 1-minute bars of the Binance archive.

Data:  python -m cqs.research.run_round16 download   (1-minute trade and premium bars of the needed days)
Run:   python -m cqs.research.run_round16            -> research/results/R16A.json, R16A_oos.csv, R16_summary.json
A family already in the registry is never rerun. The runner refuses to start unless the round-16 section of the
pre-registration is committed, and refuses to run when a candidate contract lacks its 1-minute data.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from cqs import config
from cqs.backtest import metrics
from cqs.data import minute_windows as MW
from cqs.data import store
from cqs.research import metrics_window, registry, stats, walkforward
from cqs.research import run_round7 as R7
from cqs.research import run_round8 as R8
from cqs.research.run_ext import _name
from cqs.research.run_family import COSTS, RESULTS_DIR, evaluate_daily
from cqs.research.run_round3 import DEV_END
from cqs.strategies import funding_capture as FC

GRIDS = {"R16A": ("r16a_funding_capture", [dict(x=x, h=h) for x in (0.005, 0.01, 0.02) for h in (1, 30)])}
LABELS = {"R16A": "USDT-M perpetuals listed before the holdout: receive an extreme funding rate from h minutes before "
                  "the settlement to 1 minute after it, |predicted rate| >= X with the sign of the previous rate, "
                  "previous |rate| >= X/2, 0.1 of equity per trade, at most 1.0 per settlement, 1m"}
X_MIN = min(p["x"] for p in GRIDS["R16A"][1])
END = pd.Timestamp("2025-05-31 23:00", tz="UTC")    # settlements before it; the exit window ends before the holdout
START = pd.Timestamp("2020-01-01", tz="UTC")
COMPARE = ("R9A", "R11A")                            # daily OOS series this round is correlated with (diagnostic)


def funding_symbols() -> list[str]:
    root = config.PARQUET_DIR / "futures_um" / store.FUNDING
    return sorted(p.name for p in root.iterdir() if (p / "all.parquet").exists())


def load_inputs() -> dict:
    """Funding of every stored contract, daily quote volumes and the liquid candidate settlements."""
    syms = funding_symbols()
    funding = {s: store.load_funding(s) for s in syms}
    qv = {}
    for s in syms:
        k = store.load_klines(s, "1d")
        qv[s] = k.set_index("open_time")["quote_volume"]
    raw = FC.candidates(funding, X_MIN / 2, END)
    cands = FC.liquid(raw, qv)
    return dict(symbols=syms, funding=funding, quote_volume=qv, candidates_all=raw, candidates=cands)


def download(log=print) -> dict:
    """Build the 1-minute trade and premium bars of every day the candidates need."""
    inp = load_inputs()
    days = FC.data_days(inp["candidates"])
    report = {}
    for dataset, per_symbol in days.items():
        missing = n = 0
        for i, (sym, ds) in enumerate(sorted(per_symbol.items())):
            MW.build(dataset, sym, ds)
            m = MW.manifest(dataset, sym)
            n += len(m["days_requested"])
            missing += len(m["days_missing"])
            if i % 25 == 0:
                log(f"{dataset}: {i + 1}/{len(per_symbol)} symbols, {n} days, {missing} missing")
        report[dataset] = {"symbols": len(per_symbol), "days": n, "days_missing": missing}
    log(report)
    return report


def _quote_volume(sym: str) -> pd.Series:
    return store.load_klines(sym, "1d").set_index("open_time")["quote_volume"]


def _paths(symbols) -> list:
    out = [store.parquet_path("futures/um", store.FUNDING, s) for s in funding_symbols()]
    out += [store.parquet_path("futures/um", store.KLINES, s, "1d") for s in funding_symbols()]
    out += [MW.path(ds, s) for ds in MW.DATASETS for s in symbols]
    return out


def load_r16a() -> dict:
    inp = load_inputs()
    cands = inp["candidates"]
    syms = sorted(cands["symbol"].unique())
    missing = [s for s in syms if any(not MW.path(ds, s).exists() for ds in MW.DATASETS)]
    present = [s for s in syms if s not in missing]
    premium = {s: MW.load(MW.PREMIUM, s)["close"] for s in present}
    bars = {s: MW.load(store.KLINES, s)[["open", "close"]] for s in present}
    index = pd.date_range(START, END.normalize(), freq="1D")
    btc = store.load_klines("BTCUSDT", "1d").set_index("open_time")["close"].reindex(index)
    days_missing = {ds: sum(len(MW.manifest(ds, s)["days_missing"]) for s in present) for ds in MW.DATASETS}
    return dict(candidates=cands, candidates_all=inp["candidates_all"], premium=premium, bars=bars, index=index,
                btc_close=btc, rf=R7.rf_daily(index), costs=R8._costs(), fingerprint=R7._fp(_paths(present)),
                missing_data=missing, days_missing=days_missing)


def variant_runs(d: dict) -> dict:
    """Trades, per-trade P&L and daily excess returns (base and doubled costs) of every variant."""
    fname, grid = GRIDS["R16A"]
    out = {}
    for params in grid:
        trades, skipped = FC.decide(d["candidates"], d["premium"], params["x"], params["h"])
        pnl = FC.simulate(trades, d["bars"], d["costs"])
        pnl2 = FC.simulate(trades, d["bars"], d["costs"].scaled(2))
        r, tb = FC.daily(pnl, d["index"], d["rf"])
        r2, tb2 = FC.daily(pnl2, d["index"], d["rf"])
        out[_name(fname, params)] = dict(params=params, trades=trades, skipped=skipped, pnl=pnl,
                                         daily=r - tb, daily_x2=r2 - tb2)
    return out


def variant_metrics(r: pd.Series, pnl: pd.DataFrame) -> dict:
    eq = (1.0 + r).cumprod()
    years = len(r) / 365.0
    w = FC.sized(pnl) if len(pnl) else pd.Series(dtype=float)
    wr = w * pnl["r"] if len(pnl) else pd.Series(dtype=float)
    gains, losses = float(wr[wr > 0].sum()), float(-wr[wr < 0].sum())
    return {"sharpe": metrics.sharpe(r), "cagr": float(eq.iloc[-1] ** (1 / years) - 1) if years > 0 else float("nan"),
            "max_drawdown": float((eq / eq.cummax() - 1.0).min()), "n_trades": int(len(pnl)),
            "win_rate": float((pnl["r"] > 0).mean()) if len(pnl) else float("nan"),
            "profit_factor": gains / losses if losses > 0 else float("nan"),
            "exposure": float((r != 0).mean()), "costs_paid": float((w * pnl["cost"]).sum()) if len(pnl) else 0.0,
            "funding_received": float((w * pnl["funding"]).sum()) if len(pnl) else 0.0,
            "forced_exits": int(pnl["forced"].sum()) if len(pnl) else 0}


def trade_stats(pnl: pd.DataFrame, start=None, end=None) -> dict:
    """Mean per-trade components (fractions of the entry notional) and weighted sums (fractions of equity)."""
    p = pnl
    if start is not None:
        p = p[(p["T"] >= pd.Timestamp(start, tz="UTC")) & (p["T"] < pd.Timestamp(end, tz="UTC"))]
    if p.empty:
        return {"n": 0}
    w = FC.sized(p)
    comp = ("funding", "price_pre", "price_post", "cost", "r")
    return {"n": int(len(p)), "symbols": int(p["symbol"].nunique()), "share_long": float((p["side"] > 0).mean()),
            "mean": {c: float(p[c].mean()) for c in comp}, "median_r": float(p["r"].median()),
            "weighted_sum": {c: float((w * p[c]).sum()) for c in comp},
            "win_rate": float((p["r"] > 0).mean()), "forced_exits": int(p["forced"].sum()),
            "by_year": {str(y): {"n": int(len(g)), "mean_r": float(g["r"].mean()),
                                 "mean_funding": float(g["funding"].mean())} for y, g in p.groupby(p["T"].dt.year)},
            "by_interval_h": {str(int(k)): {"n": int(len(g)), "mean_r": float(g["r"].mean())}
                              for k, g in p.groupby("interval_h")},
            "realized_vs_predicted": {"median_ratio": float((p["rate"] / p["predicted"]).median()),
                                      "share_same_sign": float((np.sign(p["rate"]) == np.sign(p["predicted"])).mean())},
            "top_symbols_by_trades": p["symbol"].value_counts().head(10).to_dict(),
            "top_symbols_by_contribution": (w * p["r"]).groupby(p["symbol"]).sum().sort_values().iloc[[0, 1, 2, -3, -2, -1]]
            .to_dict() if p["symbol"].nunique() >= 6 else {}}


def data_report(d: dict) -> dict:
    """Facts checked before any result: candidates, 1-minute data coverage and trade counts per variant."""
    c, a = d["candidates"], d["candidates_all"]
    rep = {"candidates_prev_rate_ge_x_min_half": int(len(a)), "candidates_liquid": int(len(c)),
           "symbols_liquid": int(c["symbol"].nunique()), "days_missing": d["days_missing"],
           "missing_data": d["missing_data"], "by_year_liquid": c.groupby(c["T"].dt.year).size().to_dict()}
    trades = {}
    for name, params in ((_name(GRIDS["R16A"][0], p), p) for p in GRIDS["R16A"][1]):
        t, skipped = FC.decide(c, d["premium"], params["x"], params["h"])
        trades[name] = {"trades": int(len(t)), "symbols": int(t["symbol"].nunique()) if len(t) else 0,
                        "without_premium": skipped["without_premium"],
                        "by_year": t.groupby(t["T"].dt.year).size().to_dict() if len(t) else {},
                        "share_long": float((t["side"] > 0).mean()) if len(t) else float("nan")}
    rep["trades"] = trades
    return rep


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
    runs = variant_runs(d)
    period = (str(d["index"][0].date()), str(d["index"][-1].date()))
    daily, daily_x2, per_variant, diag = {}, {}, {}, {}
    for name, v in runs.items():
        m = variant_metrics(v["daily"], v["pnl"])
        per_variant[name] = m
        daily[name], daily_x2[name] = v["daily"], v["daily_x2"]
        if log:
            registry.log_experiment(fam, name, v["params"] | {"market": LABELS[fam]}, m, d["fingerprint"], period,
                                    sharpe_per_period=stats.sharpe_per_period(v["daily"].to_numpy()))
        diag[name] = {"skipped": v["skipped"], "all": trade_stats(v["pnl"]),
                      "oos": trade_stats(v["pnl"], R7_OOS_START, RESEARCH_END)}
    out = evaluate_daily(fam, daily, daily_x2, per_variant, d["btc_close"], LABELS[fam], d["fingerprint"], log,
                         keep_series=True, n_variants=len(runs), start=d["index"][0])
    oos = out.pop("_oos")
    out.pop("_oos_x2", None)
    out["decisions"] = diag
    out["data_report"] = data_report(d)
    out["measure"] = "excess over T-bills on margin"
    if len(oos):
        out["oos_by_year"] = by_year(oos)
        out["correlation_oos"] = correlations(oos)
        out["benchmarks_same_window"] = metrics_window.benchmarks_in_window(str(oos.index[0].date()), DEV_END, COSTS)
    return out, oos


R7_OOS_START = "2022-01-01"
RESEARCH_END = "2025-06-01"            # exclusive
LOADERS = {"R16A": load_r16a}


def preregistered() -> bool:
    path = RESULTS_DIR.parent / "preregistration.md"
    committed = registry._git("status", "--porcelain", "--", str(path)) == ""
    return committed and "## Runda 16" in path.read_text(encoding="utf-8")


def _done(fam: str) -> bool:
    return registry.trial_count(fam) > 0


def main(argv=None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if args[:1] == ["download"]:
        download()
        return 0
    if args[:1] == ["report"]:
        print(json.dumps(registry._clean(data_report(LOADERS["R16A"]())), indent=1, default=str))
        return 0
    if not preregistered():
        raise SystemExit("round 16 is not pre-registered in a committed research/preregistration.md")
    fams = args or list(GRIDS)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ran = False
    for fam in fams:
        if _done(fam):
            print(fam, "already in the registry: kept, not rerun", flush=True)
            continue
        t0 = time.time()
        d = LOADERS[fam]()
        if d["missing_data"]:
            raise SystemExit(f"{fam}: no 1-minute data for {d['missing_data'][:5]} ({len(d['missing_data'])} contracts)")
        out, o = run_family(fam, d)
        o.rename(fam).to_csv(RESULTS_DIR / f"{fam}_oos.csv")
        (RESULTS_DIR / f"{fam}.json").write_text(json.dumps(registry._clean(out), indent=1, ensure_ascii=False,
                                                            default=str))
        print(fam, f"{time.time() - t0:.0f}s", "OOS:", out["walk_forward"]["oos"], "PBO:", out["pbo"], flush=True)
        ran = True
    if (ran or not (RESULTS_DIR / "R16_summary.json").exists()) and \
            all(_done(f) and (RESULTS_DIR / f"{f}_oos.csv").exists() for f in GRIDS):
        results = {f: json.loads((RESULTS_DIR / f"{f}.json").read_text()) for f in GRIDS}
        oos = {f: pd.read_csv(RESULTS_DIR / f"{f}_oos.csv", index_col=0, parse_dates=True).iloc[:, 0] for f in GRIDS}
        summ = R7.summarize(results, oos)
        (RESULTS_DIR / "R16_summary.json").write_text(json.dumps(registry._clean(summ), indent=1, ensure_ascii=False))
        registry.log_event("round16_summary", {"candidates": summ["candidates"],
                                               "n_trials_program": summ["n_trials_program"]})
        print("candidates:", summ["candidates"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
