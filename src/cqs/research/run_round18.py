"""Round 18 (research/preregistration.md, "Runda 18"): short a new perpetual in the hours after its launch.

R18A  the 470 R9A listings (R7C + R8B pools): short at the open of the 1-minute bar e minutes after the launch if at
      least 2M USDT traded since the launch, close 1435 minutes after the launch, optional stop at a 1-minute close
      of (1 + k) x the entry price (see `cqs.strategies.listing_day`). e in {30, 240} minutes, k in {none, 0.5}.
Measured in excess of T-bills on the margin, like rounds 7 to 17. Taker 0.05% and slippage 20 bp on both legs (the
listing day's thinner books), a stop exit 1% more, actual funding, 1-minute bars of the Binance archive.

Data:  python -m cqs.research.run_round18 download   (1-minute bars of the listing day and the day after it)
       python -m cqs.research.run_round18 report     (data facts checked before the pre-registration, no prices)
Run:   python -m cqs.research.run_round18            -> research/results/R18A.json, R18A_oos.csv, R18_summary.json
A family already in the registry is never rerun. The runner refuses to start unless the round-18 section of the
pre-registration is committed, and refuses to run when a listing lacks its minute bars or its funding history.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import sys
import time

import numpy as np
import pandas as pd

from cqs.backtest import metrics
from cqs.backtest.costs import CostModel
from cqs.data import minute_windows as MW
from cqs.data import store
from cqs.research import metrics_window, registry, stats
from cqs.research import run_round7 as R7
from cqs.research import run_round8 as R8
from cqs.research.run_ext import _name
from cqs.research.run_family import COSTS, RESULTS_DIR, evaluate_daily
from cqs.research.run_round3 import DEV_END
from cqs.strategies import listing_day as LD
from cqs.strategies import listing_risk, listings

GRIDS = {"R18A": ("r18a_listing_day_short", [dict(e=e, stop=k) for e in (30, 240) for k in (None, 0.5)])}
LABELS = {"R18A": "new USDT-M perpetuals (R9A listings, R7C + R8B pools): short e minutes after the launch if 2M USDT "
                  "traded since it, close 1435 minutes after the launch, optional 1-minute close stop at (1 + k) x "
                  "entry, 0.1 of equity per short, at most 1.0 short, unhedged, 1m bars"}
SLIPPAGE_BPS = 20.0
COMPARE = ("R9A", "R12A")                       # daily OOS series this round is correlated with (diagnostic)
START = pd.Timestamp("2020-01-01", tz="UTC")
LAST_DAY = pd.Timestamp("2025-05-31", tz="UTC")
OOS_START = "2022-01-01"
RESEARCH_END = "2025-06-01"                     # exclusive


def costs() -> CostModel:
    return CostModel(default_slippage_bps=SLIPPAGE_BPS)


def listing_events() -> tuple[pd.Series, dict]:
    """The R9A listings (first trading day of each new perpetual) and the pool each comes from."""
    first_perp, first_spot = R7.listing_dates()
    ev7 = listings.new_token_events(first_perp, first_spot, R7.LISTINGS_AFTER, R8._until())
    ev8, _, _ = R8.r8b_events(first_perp, first_spot)
    ev = listing_risk.pooled_events(ev7, ev8)
    kinds = {s: "R7C" for s in ev7.index} | {s: "R8B" for s in ev8.index}
    return ev, kinds


def _days(d0) -> list:
    d0 = pd.Timestamp(d0)
    return [d0, d0 + pd.Timedelta(days=1)]


def _build(item):
    sym, d0 = item
    MW.build(store.KLINES, sym, _days(d0), workers=4, name=MW.LISTING)
    m = MW.manifest(store.KLINES, sym, MW.LISTING)
    return sym, m["rows"], len(m["days_missing"])


def download(log=lambda *a: print(*a, flush=True), workers: int = 6) -> dict:
    ev, _ = listing_events()
    rep = {"symbols": 0, "rows": 0, "days_missing": 0}
    with cf.ProcessPoolExecutor(workers) as ex:
        for sym, rows, miss in ex.map(_build, list(ev.items())):
            rep["symbols"] += 1
            rep["rows"] += rows
            rep["days_missing"] += miss
            if rep["symbols"] % 50 == 0:
                log(rep)
    log(rep)
    return rep


def _paths(symbols) -> list:
    out = [MW.path(store.KLINES, s, MW.LISTING) for s in symbols]
    out += [store.parquet_path("futures/um", store.FUNDING, s) for s in symbols]
    out += [store.parquet_path("futures/um", store.KLINES, "BTCUSDT", "1d")]
    return out


def load_r18a() -> dict:
    ev, kinds = listing_events()
    syms = list(ev.index)
    missing = [s for s in syms if not MW.path(store.KLINES, s, MW.LISTING).exists()
               or not store.parquet_path("futures/um", store.FUNDING, s).exists()]
    present = [s for s in syms if s not in missing]
    bars = {s: MW.load(store.KLINES, s, MW.LISTING) for s in present}
    funding = {s: store.load_funding(s) for s in present}
    E, skipped = LD.events(ev[present], bars, kinds)
    index = pd.date_range(START, LAST_DAY, freq="1D")
    btc = store.load_klines("BTCUSDT", "1d").set_index("open_time")["close"].reindex(index)
    days_missing = sum(len(MW.manifest(store.KLINES, s, MW.LISTING)["days_missing"]) for s in present)
    return dict(listings=ev, kinds=kinds, events=E, skipped=skipped, bars=bars, funding=funding, index=index,
                btc_close=btc, rf=R7.rf_daily(index), costs=costs(), fingerprint=R7._fp(_paths(present)),
                missing_data=missing, days_missing=days_missing)


def variant_runs(d: dict) -> dict:
    """Trades and daily excess returns (base and doubled costs) of every variant."""
    fname, grid = GRIDS["R18A"]
    out = {}
    for params in grid:
        pnl, sk = LD.simulate(d["events"], d["bars"], d["funding"], d["costs"], params["e"], params["stop"])
        pnl2, _ = LD.simulate(d["events"], d["bars"], d["funding"], d["costs"].scaled(2), params["e"],
                              params["stop"], extra_scale=2.0)
        out[_name(fname, params)] = dict(params=params, skipped=sk, pnl=pnl,
                                         daily=LD.daily(pnl, d["bars"], d["index"], d["rf"]),
                                         daily_x2=LD.daily(pnl2, d["bars"], d["index"], d["rf"]))
    return out


def variant_metrics(r: pd.Series, pnl: pd.DataFrame) -> dict:
    eq = (1.0 + r).cumprod()
    years = len(r) / 365.0
    wr = LD.SIZE * pnl["r"] if len(pnl) else pd.Series(dtype=float)
    gains, losses = float(wr[wr > 0].sum()), float(-wr[wr < 0].sum())
    return {"sharpe": metrics.sharpe(r), "cagr": float(eq.iloc[-1] ** (1 / years) - 1) if years > 0 else float("nan"),
            "max_drawdown": float((eq / eq.cummax() - 1.0).min()), "n_trades": int(len(pnl)),
            "win_rate": float((pnl["r"] > 0).mean()) if len(pnl) else float("nan"),
            "profit_factor": gains / losses if losses > 0 else float("nan"),
            "exposure": float((r != 0).mean()), "costs_paid": float(LD.SIZE * pnl["cost"].sum()) if len(pnl) else 0.0,
            "stops": int(pnl["stop"].sum()) if len(pnl) else 0,
            "forced_exits": int(pnl["forced"].sum()) if len(pnl) else 0}


def trade_stats(pnl: pd.DataFrame, start=None, end=None) -> dict:
    """Per-trade means (fractions of the entry notional), the price path for the short and the splits by year and
    by listing pool. Diagnostics of the same runs, not trials."""
    p = pnl
    if start is not None:
        p = p[(p["T0"] >= pd.Timestamp(start, tz="UTC")) & (p["T0"] < pd.Timestamp(end, tz="UTC"))]
    if p.empty:
        return {"n": 0}
    contrib = (LD.SIZE * p["r"]).groupby(p["symbol"]).sum().sort_values()
    return {"n": int(len(p)), "symbols": int(p["symbol"].nunique()),
            "mean": {c: float(p[c].mean()) for c in ("price", "funding", "cost", "r")},
            "median_r": float(p["r"].median()), "win_rate": float((p["r"] > 0).mean()),
            "stops": int(p["stop"].sum()), "forced": int(p["forced"].sum()),
            "path": LD.path_stats(p),
            "hold_h_median": float(((p["exit"] - p["entry"]) / pd.Timedelta(hours=1)).median()),
            "by_year": {str(y): {"n": int(len(g)), "mean_r": float(g["r"].mean()), "mean_price": float(g["price"].mean()),
                                 "win_rate": float((g["r"] > 0).mean())} for y, g in p.groupby(p["T0"].dt.year)},
            "by_kind": {k: {"n": int(len(g)), "mean_r": float(g["r"].mean()), "mean_price": float(g["price"].mean())}
                        for k, g in p.groupby("kind")},
            "worst_trades": p.nsmallest(3, "r")[["symbol", "T0", "r"]].astype(str).to_dict("records"),
            "top_symbols_by_contribution": contrib.iloc[[0, 1, 2, -3, -2, -1]].to_dict() if len(contrib) >= 6 else {}}


def data_report(d: dict) -> dict:
    """Facts checked before any result: listings, launch times, volume before the entry, minute coverage and funding
    around the window (no prices)."""
    E = d["events"]
    rep = {"listings": int(len(d["listings"])), "events": int(len(E)), "skipped": d["skipped"],
           "missing_data": d["missing_data"], "days_missing": d["days_missing"],
           "by_kind": E["kind"].value_counts().to_dict(), "by_year": E.groupby(E["T0"].dt.year).size().to_dict()}
    t0 = E["T0"]
    rep["launch_minute_of_hour"] = {"00": float((t0.dt.minute == 0).mean()), "30": float((t0.dt.minute == 30).mean()),
                                    "other": float((~t0.dt.minute.isin([0, 30])).mean())}
    for e in sorted({p["e"] for p in GRIDS["R18A"][1]}):
        qv, entries_near, exits_near = [], 0, 0
        for x in E.itertuples(index=False):
            b, f = d["bars"][x.symbol], d["funding"][x.symbol]["funding_time"]
            te, tx = x.T0 + pd.Timedelta(minutes=e), x.T0 + LD.EXIT_AFTER
            qv.append(LD.quote_volume_before(b, x.T0, te))
            entries_near += bool(((f <= te) & (f >= te - LD.AMBIGUOUS)).any())
            exits_near += bool(((f <= tx) & (f >= tx - LD.AMBIGUOUS)).any())
        qv = pd.Series(qv, index=E.index)
        ok = qv >= LD.MIN_QV
        rep[f"e{e}"] = {"qv_median_musd": float(qv.median() / 1e6), "pass_min_qv": int(ok.sum()),
                        "pass_by_year": E[ok].groupby(E[ok]["T0"].dt.year).size().to_dict(),
                        "pass_oos": int((ok & (E["T0"] >= pd.Timestamp(OOS_START, tz="UTC"))).sum()),
                        "entries_within_60s_after_settlement": entries_near,
                        "exits_within_60s_after_settlement": exits_near}
    iv = []
    for x in E.itertuples(index=False):
        g = d["funding"][x.symbol]
        g = g[g["funding_time"] >= x.T0]
        iv.append(int(g["interval_hours"].iloc[0]) if len(g) else -1)
    rep["funding_interval_at_launch_h"] = pd.Series(iv).value_counts().sort_index().to_dict()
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
                      "oos": trade_stats(v["pnl"], OOS_START, RESEARCH_END)}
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


LOADERS = {"R18A": load_r18a}


def preregistered() -> bool:
    path = RESULTS_DIR.parent / "preregistration.md"
    committed = registry._git("status", "--porcelain", "--", str(path)) == ""
    return committed and "## Runda 18" in path.read_text(encoding="utf-8")


def _done(fam: str) -> bool:
    return registry.trial_count(fam) > 0


def main(argv=None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if args[:1] == ["download"]:
        download()
        return 0
    if args[:1] == ["report"]:
        print(json.dumps(registry._clean(data_report(LOADERS["R18A"]())), indent=1, default=str))
        return 0
    if not preregistered():
        raise SystemExit("round 18 is not pre-registered in a committed research/preregistration.md")
    fams = args or list(GRIDS)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ran = False
    for fam in fams:
        if _done(fam):
            print(fam, "already in the registry: kept, not rerun", flush=True)
            continue
        t0 = time.time()
        d = LOADERS[fam]()
        if d["missing_data"] or d["days_missing"]:
            raise SystemExit(f"{fam}: listings without minute bars or funding: {d['missing_data'][:5]} "
                             f"({len(d['missing_data'])}), {d['days_missing']} days missing")
        out, o = run_family(fam, d)
        o.rename(fam).to_csv(RESULTS_DIR / f"{fam}_oos.csv")
        (RESULTS_DIR / f"{fam}.json").write_text(json.dumps(registry._clean(out), indent=1, ensure_ascii=False,
                                                            default=str))
        print(fam, f"{time.time() - t0:.0f}s", "OOS:", out["walk_forward"]["oos"], "PBO:", out["pbo"], flush=True)
        ran = True
    if (ran or not (RESULTS_DIR / "R18_summary.json").exists()) and \
            all(_done(f) and (RESULTS_DIR / f"{f}_oos.csv").exists() for f in GRIDS):
        results = {f: json.loads((RESULTS_DIR / f"{f}.json").read_text()) for f in GRIDS}
        oos = {f: pd.read_csv(RESULTS_DIR / f"{f}_oos.csv", index_col=0, parse_dates=True).iloc[:, 0] for f in GRIDS}
        summ = R7.summarize(results, oos)
        (RESULTS_DIR / "R18_summary.json").write_text(json.dumps(registry._clean(summ), indent=1, ensure_ascii=False))
        registry.log_event("round18_summary", {"candidates": summ["candidates"],
                                               "n_trials_program": summ["n_trials_program"]})
        print("candidates:", summ["candidates"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
