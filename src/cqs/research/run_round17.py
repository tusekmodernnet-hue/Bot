"""Round 17 (research/preregistration.md, "Runda 17"): the price move in the seconds after a funding settlement.

R17A  at the settlements where R16A (h = 1 min) takes the side receiving an extreme funding rate, take the paying
      side d seconds after the settlement and close it 60 seconds after it (see `cqs.strategies.ex_funding`).
      X in {0.5%, 1%, 2%} per settlement, d in {1, 10} seconds.
Measured in excess of T-bills on the margin, like rounds 7 to 16. Taker 0.05% and slippage 2 bp (BTC, ETH) or
10 bp (others) on both legs, fills at the bid or the ask from the aggregated trades of the Binance archive.

Data:  python -m cqs.research.run_round17 download   (trades of [T - 2 min, T + 10 min] around every event)
       python -m cqs.research.run_round17 report     (data facts checked before the pre-registration, no returns)
Run:   python -m cqs.research.run_round17            -> research/results/R17A.json, R17A_oos.csv, R17_summary.json
A family already in the registry is never rerun. The runner refuses to start unless the round-17 section of the
pre-registration is committed, and refuses to run when an event's contract lacks its trade windows.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from cqs.backtest import metrics
from cqs.data import agg_windows as AW
from cqs.data import minute_windows as MW
from cqs.data import store
from cqs.research import metrics_window, registry, stats
from cqs.research import run_round7 as R7
from cqs.research import run_round8 as R8
from cqs.research import run_round16 as R16
from cqs.research.run_ext import _name
from cqs.research.run_family import COSTS, RESULTS_DIR, evaluate_daily
from cqs.research.run_round3 import DEV_END
from cqs.strategies import ex_funding as EF
from cqs.strategies import funding_capture as FC

GRIDS = {"R17A": ("r17a_ex_funding", [dict(x=x, d=d) for x in (0.005, 0.01, 0.02) for d in (1, 10)])}
LABELS = {"R17A": "USDT-M perpetuals listed before the holdout: at the settlements where R16A (h = 1 min) receives "
                  "an extreme funding rate, take the paying side d seconds after the settlement and close it 60 s "
                  "after it, fills at the bid or ask of aggregated trades, 0.1 of equity per trade, at most 1.0 per "
                  "settlement"}
X_MIN = min(p["x"] for p in GRIDS["R17A"][1])
D_GRID = sorted({p["d"] for p in GRIDS["R17A"][1]})
COMPARE = ("R9A", "R16A")                       # daily OOS series this round is correlated with (diagnostic)
R7_OOS_START = "2022-01-01"
RESEARCH_END = "2025-06-01"                     # exclusive


def load_events() -> dict:
    """R16's liquid candidates, their premium bars and the round-17 events at the smallest X."""
    inp = R16.load_inputs()
    cands = inp["candidates"]
    syms = sorted(cands["symbol"].unique())
    premium = {s: MW.load(MW.PREMIUM, s)["close"] for s in syms if MW.path(MW.PREMIUM, s).exists()}
    ev, skipped = EF.events(cands, premium, X_MIN)
    return dict(inp=inp, candidates=cands, premium=premium, events=ev, skipped=skipped)


def download(log=lambda *a: print(*a, flush=True)) -> dict:
    """Build the trade windows of every event at the smallest X (larger X are subsets)."""
    wins = EF.windows(load_events()["events"])
    rep = {"symbols": len(wins), "windows": 0, "days": 0, "days_missing": 0, "rows": 0}
    for i, (sym, w) in enumerate(sorted(wins.items())):
        AW.build(sym, w)
        m = AW.manifest(sym)
        rep["windows"] += len(m["windows"])
        rep["days"] += len(m["days_requested"])
        rep["days_missing"] += len(m["days_missing"])
        rep["rows"] += m["rows"]
        if i % 20 == 0:
            log(f"{i + 1}/{len(wins)} symbols, {rep['windows']} windows, {rep['days']} days, "
                f"{rep['days_missing']} missing")
    log(rep)
    return rep


def _paths(symbols) -> list:
    out = R16._paths(symbols)
    out += [AW.path(s) for s in symbols]
    return out


def load_r17a() -> dict:
    e = load_events()
    ev = e["events"]
    syms = sorted(ev["symbol"].unique())
    missing = [s for s in syms if not AW.path(s).exists()]
    present = [s for s in syms if s not in missing]
    trades = {s: EF.by_anchor(AW.load(s)) for s in present}
    index = pd.date_range(R16.START, R16.END.normalize(), freq="1D")
    btc = store.load_klines("BTCUSDT", "1d").set_index("open_time")["close"].reindex(index)
    days_missing = sum(len(AW.manifest(s)["days_missing"]) for s in present)
    return dict(candidates=e["candidates"], premium=e["premium"], events=ev, trades=trades, index=index,
                btc_close=btc, rf=R7.rf_daily(index), costs=R8._costs(), fingerprint=R7._fp(_paths(present)),
                missing_data=missing, days_missing=days_missing)


def variant_runs(d: dict) -> dict:
    """Trades, per-trade P&L and daily excess returns (base and doubled costs) of every variant."""
    fname, grid = GRIDS["R17A"]
    out, events = {}, {}
    for params in grid:
        if params["x"] not in events:
            events[params["x"]] = EF.events(d["candidates"], d["premium"], params["x"])
        ev, skipped = events[params["x"]]
        pnl, sk = EF.simulate(ev, d["trades"], d["costs"], params["d"])
        pnl2, _ = EF.simulate(ev, d["trades"], d["costs"].scaled(2), params["d"])
        r, tb = FC.daily(pnl, d["index"], d["rf"])
        r2, tb2 = FC.daily(pnl2, d["index"], d["rf"])
        out[_name(fname, params)] = dict(params=params, events=ev, skipped=skipped | sk, pnl=pnl,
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
            "forced_exits": int(pnl["forced"].sum()) if len(pnl) else 0}


def trade_stats(pnl: pd.DataFrame, start=None, end=None) -> dict:
    """Mean per-trade results (fractions of the entry notional), weighted sums (fractions of equity) and where the
    move after the settlement happens: last trade before T -> first trade at or after T -> entry fill -> exit."""
    p = pnl
    if start is not None:
        p = p[(p["T"] >= pd.Timestamp(start, tz="UTC")) & (p["T"] < pd.Timestamp(end, tz="UTC"))]
    if p.empty:
        return {"n": 0}
    w = FC.sized(p)
    s = p["side"]
    path = {"before_to_first": s * (p["p_first"] / p["p_before"] - 1.0),
            "first_to_entry": s * (p["p_entry"] / p["p_first"] - 1.0),
            "entry_to_exit": p["price"]}
    rate = p["rate"].abs()
    return {"n": int(len(p)), "symbols": int(p["symbol"].nunique()), "share_long": float((s > 0).mean()),
            "mean": {c: float(p[c].mean()) for c in ("price", "cost", "r")}, "median_r": float(p["r"].median()),
            "weighted_sum": {c: float((w * p[c]).sum()) for c in ("price", "cost", "r")},
            "win_rate": float((p["r"] > 0).mean()), "forced_exits": int(p["forced"].sum()),
            "mean_abs_rate": float(rate.mean()),
            "path_mean": {k: float(v.mean()) for k, v in path.items()},
            "path_over_rate": {k: float(v.mean() / rate.mean()) for k, v in path.items()},
            "first_trade_delay_s": {"median": float(p["first_delay_s"].median()),
                                    "p90": float(p["first_delay_s"].quantile(0.9))},
            "entry_delay_s_median": float(((p["entry"] - p["T"]) / pd.Timedelta(seconds=1)).median()),
            "by_year": {str(y): {"n": int(len(g)), "mean_r": float(g["r"].mean()),
                                 "mean_price": float(g["price"].mean())} for y, g in p.groupby(p["T"].dt.year)},
            "by_interval_h": {str(int(k)): {"n": int(len(g)), "mean_r": float(g["r"].mean())}
                              for k, g in p.groupby("interval_h")},
            "top_symbols_by_contribution": (w * p["r"]).groupby(p["symbol"]).sum().sort_values()
            .iloc[[0, 1, 2, -3, -2, -1]].to_dict() if p["symbol"].nunique() >= 6 else {}}


def data_report(d: dict) -> dict:
    """Facts checked before any result: events, trade-window coverage and fill availability (no prices)."""
    ev = d["events"]
    rep = {"events_x_min": int(len(ev)), "symbols": int(ev["symbol"].nunique()) if len(ev) else 0,
           "events_by_year": ev.groupby(ev["T"].dt.year).size().to_dict() if len(ev) else {},
           "share_short": float((ev["side"] < 0).mean()) if len(ev) else float("nan"),
           "days_missing": d["days_missing"], "missing_data": d["missing_data"]}
    cov = {"with_trades": 0, "first_delay_s": [], "exit_fill": 0, **{f"entry_fill_d{x}": 0 for x in D_GRID}}
    for e in ev.itertuples(index=False):
        tr = d["trades"].get(e.symbol, {}).get(pd.Timestamp(e.T).as_unit("ns"))
        if tr is None or tr.empty:
            continue
        cov["with_trades"] += 1
        after = tr[tr["trade_time"] >= e.T]
        if len(after):
            cov["first_delay_s"].append((after["trade_time"].iloc[0] - e.T) / pd.Timedelta(seconds=1))
        for x in D_GRID:
            t0, _ = EF._fill(tr, e.T + pd.Timedelta(seconds=x), e.T + pd.Timedelta(seconds=x) + EF.ENTRY_WINDOW,
                             sell=e.side < 0)
            cov[f"entry_fill_d{x}"] += t0 is not None
        t1, _ = EF._fill(tr, e.T + EF.EXIT_AFTER, e.T + EF.EXIT_AFTER + EF.EXIT_WINDOW, sell=e.side > 0)
        cov["exit_fill"] += t1 is not None
    fd = pd.Series(cov.pop("first_delay_s"), dtype=float)
    cov["first_delay_s"] = {"median": float(fd.median()), "p90": float(fd.quantile(0.9)),
                            "share_le_1s": float((fd <= 1).mean()), "share_le_10s": float((fd <= 10).mean())} \
        if len(fd) else {}
    rep["coverage"] = cov
    counts = {}
    for x in sorted({p["x"] for p in GRIDS["R17A"][1]}):
        t, _ = EF.events(d["candidates"], d["premium"], x)
        counts[str(x)] = {"events": int(len(t)), "symbols": int(t["symbol"].nunique()) if len(t) else 0,
                          "oos": int((t["T"] >= pd.Timestamp(R7_OOS_START, tz="UTC")).sum()) if len(t) else 0}
    rep["events_by_x"] = counts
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


LOADERS = {"R17A": load_r17a}


def preregistered() -> bool:
    path = RESULTS_DIR.parent / "preregistration.md"
    committed = registry._git("status", "--porcelain", "--", str(path)) == ""
    return committed and "## Runda 17" in path.read_text(encoding="utf-8")


def _done(fam: str) -> bool:
    return registry.trial_count(fam) > 0


def main(argv=None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if args[:1] == ["download"]:
        download()
        return 0
    if args[:1] == ["report"]:
        print(json.dumps(registry._clean(data_report(LOADERS["R17A"]())), indent=1, default=str))
        return 0
    if not preregistered():
        raise SystemExit("round 17 is not pre-registered in a committed research/preregistration.md")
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
            raise SystemExit(f"{fam}: no trade windows for {d['missing_data'][:5]} ({len(d['missing_data'])} contracts)")
        out, o = run_family(fam, d)
        o.rename(fam).to_csv(RESULTS_DIR / f"{fam}_oos.csv")
        (RESULTS_DIR / f"{fam}.json").write_text(json.dumps(registry._clean(out), indent=1, ensure_ascii=False,
                                                            default=str))
        print(fam, f"{time.time() - t0:.0f}s", "OOS:", out["walk_forward"]["oos"], "PBO:", out["pbo"], flush=True)
        ran = True
    if (ran or not (RESULTS_DIR / "R17_summary.json").exists()) and \
            all(_done(f) and (RESULTS_DIR / f"{f}_oos.csv").exists() for f in GRIDS):
        results = {f: json.loads((RESULTS_DIR / f"{f}.json").read_text()) for f in GRIDS}
        oos = {f: pd.read_csv(RESULTS_DIR / f"{f}_oos.csv", index_col=0, parse_dates=True).iloc[:, 0] for f in GRIDS}
        summ = R7.summarize(results, oos)
        (RESULTS_DIR / "R17_summary.json").write_text(json.dumps(registry._clean(summ), indent=1, ensure_ascii=False))
        registry.log_event("round17_summary", {"candidates": summ["candidates"],
                                               "n_trials_program": summ["n_trials_program"]})
        print("candidates:", summ["candidates"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
