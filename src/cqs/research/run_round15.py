"""Round 15 (research/preregistration.md, "Runda 15"): the funding spread between Binance and Deribit, daily bars.

R15A  BTC and ETH: short the Binance USDT-M perpetual and buy the Deribit perpetual (or the reverse) while the
      3-day funding spread between them exceeds the T-bill yield by more than M; exit below M / 2. 0.5 of equity
      per leg, so 2.0 gross with both pairs on. M in {2.5%, 5%, 10%} a year (R2A's grid).
Measured in excess of T-bills on the margin (50% of gross notional, at most the equity), as in rounds 7 to 14,
through the engine: next-day open, taker fee 0.05% and 2 bp slippage on every leg, actual funding of both venues
(Binance every 8 hours, Deribit hourly), a rebalance band of 20% of each target notional.

Run: python -m cqs.research.run_round15  -> research/results/R15A.json, R15A_oos.csv, R15_summary.json
A family already in the registry is never rerun. The runner refuses to start unless the round-15 section of the
pre-registration is committed, and refuses to run when a leg lacks funding data.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from cqs.backtest.costs import CostModel
from cqs.data import deribit, store
from cqs.research import metrics_window, registry
from cqs.research import panel as panel_mod
from cqs.research import run_round7 as R7
from cqs.research.run_ext import _name
from cqs.research.run_family import COSTS, RESULTS_DIR, evaluate_runs
from cqs.research.run_round3 import DEV_END
from cqs.strategies import funding_spread as FS

BAND_REL = 0.20
OOS_START = "2022-01-01"
RESEARCH_END = "2025-06-01"            # exclusive
GRIDS = {"R15A": ("r15a_funding_spread", [dict(margin=0.025), dict(margin=0.05), dict(margin=0.10)])}
LABELS = {"R15A": "BTC+ETH: Binance USDT-M perpetual vs Deribit inverse perpetual, short the leg with the higher "
                  "3-day funding and long the other while the spread exceeds T-bills by M, exit below M/2, "
                  "0.5 of equity per leg, 1d"}
COMPARE = ("R6B", "R9A")               # daily OOS series this round is correlated with (diagnostic)
BINANCE = [b for b, _ in FS.PAIRS.values()]
DERIBIT = [d for _, d in FS.PAIRS.values()]


def _costs() -> CostModel:
    return CostModel(taker_fee=0.0005, default_slippage_bps=2.0)


def _paths() -> list:
    return [store.parquet_path("futures/um", store.KLINES, s, "1d") for s in BINANCE] + \
           [store.parquet_path("futures/um", store.FUNDING, s) for s in BINANCE] + \
           [store.parquet_path(deribit.MARKET, store.KLINES, s, "1h") for s in DERIBIT] + \
           [store.parquet_path(deribit.MARKET, store.FUNDING, s) for s in DERIBIT]


def load_r15a() -> dict:
    p = panel_mod.load(BINANCE)
    index = p.close.index
    frames = {c: {b: getattr(p, c)[b] for b in BINANCE} for c in ("open", "high", "low", "close")}
    dfund = {}
    for d in DERIBIT:
        bars = FS.daily_bars(deribit.load_candles(d), index)
        for c in frames:
            frames[c][d] = bars[c]
        f = deribit.load_funding(d)
        dfund[d] = f.set_index("funding_time")["rate"].astype(float)
    O, H, L, C = (pd.DataFrame(frames[c], index=index)[BINANCE + DERIBIT] for c in ("open", "high", "low", "close"))
    funding = pd.concat([p.funding.reindex(columns=BINANCE), pd.DataFrame(dfund)], axis=1, sort=True)
    spreads = {coin: FS.spread(p.funding[b], dfund[d], index) for coin, (b, d) in FS.PAIRS.items()}
    missing = [s for s in BINANCE + DERIBIT if s not in funding.columns or funding[s].notna().sum() == 0]
    return dict(bars=(O, H, L, C), funding=funding, spreads=spreads, rf=R7.rf_daily(index), costs=_costs(),
                fingerprint=R7._fp(_paths()), missing_funding=missing)


def decision_stats(st: dict, start=OOS_START, end=RESEARCH_END) -> dict:
    out = {}
    for coin, s in st.items():
        m = (s.index >= pd.Timestamp(start, tz="UTC")) & (s.index < pd.Timestamp(end, tz="UTC"))
        prev = s.shift(1, fill_value=0.0)
        out[coin] = {"share_short_binance": float((s == 1).mean()), "share_long_binance": float((s == -1).mean()),
                     "share_short_binance_oos": float((s[m] == 1).mean()),
                     "share_long_binance_oos": float((s[m] == -1).mean()),
                     "entries_short_binance": int(((s == 1) & (prev != 1)).sum()),
                     "entries_long_binance": int(((s == -1) & (prev != -1)).sum())}
    return out


def gross_split(W: pd.DataFrame, open_: pd.DataFrame, funding: pd.DataFrame, start=OOS_START,
                end=RESEARCH_END) -> dict:
    """Approximate gross P&L (fraction of equity, summed over days) of the weights decided at the close of day i-1,
    split into price (open-to-open return over day i) and funding (settlements in (open_i, open_i+1]), by venue
    and year. Costs are left out (diagnostic). Like the engine, nothing after the last bar's open is counted."""
    held = W.shift(1).fillna(0.0)
    O = open_.reindex(index=W.index, columns=W.columns)
    price = held * (O.shift(-1) / O - 1.0).fillna(0.0)
    pos = W.index.searchsorted(funding.index, side="left") - 1      # bar i whose (open_i, open_i+1] holds it
    f = funding.reindex(columns=W.columns).fillna(0.0)
    keep = (pos >= 0) & (pos < len(W.index) - 1)
    fday = f[keep].groupby(W.index[pos[keep]]).sum().reindex(W.index).fillna(0.0)
    fund = -held * fday
    m = (W.index >= pd.Timestamp(start, tz="UTC")) & (W.index < pd.Timestamp(end, tz="UTC"))
    out = {}
    for name, frame in (("price", price[m]), ("funding", fund[m])):
        for venue, cols in (("binance", BINANCE), ("deribit", DERIBIT)):
            s = frame[cols].sum(axis=1)
            out[f"{name}_{venue}"] = {"total": float(s.sum()),
                                      "by_year": {str(y): float(v) for y, v in s.groupby(s.index.year).sum().items()}}
    return out


def r15a_runs(d: dict):
    fname, grid = GRIDS["R15A"]
    C = d["bars"][3]
    runs, stats_ = [], {}
    for params in grid:
        W, st = FS.r15a(d["spreads"], d["rf"], C, params["margin"])
        name = _name(fname, params)
        runs.append((name, params, W, None))
        stats_[name] = {"states": decision_stats(st), "gross_split_oos": gross_split(W, d["bars"][0], d["funding"]),
                        "mean_gross_when_on": float(W.abs().sum(axis=1)[(W != 0).any(axis=1)].mean())
                        if (W != 0).any().any() else 0.0}
    return runs, stats_


LOADERS = {"R15A": (load_r15a, r15a_runs)}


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
    runs, decision_stats_ = LOADERS[fam][1](d)
    out = evaluate_runs(fam, runs, d["bars"], d["funding"], d["bars"][3]["BTCUSDT"], LABELS[fam], d["fingerprint"],
                        log=log, rebalance_band=0.0, costs=d["costs"],
                        return_adjust=lambda res: R7.tbill_on_margin(res, d["rf"]), keep_series=True,
                        engine_kwargs={"rebalance_band_rel": BAND_REL})
    oos = out.pop("_oos")
    out.pop("_oos_x2", None)
    out["decisions"] = decision_stats_
    out["measure"] = "excess over T-bills on margin"
    out["rebalance"] = f"band {BAND_REL:.0%} of each target notional; entries and exits always trade"
    if len(oos):
        out["oos_by_year"] = by_year(oos)
        out["correlation_oos"] = correlations(oos)
        out["benchmarks_same_window"] = metrics_window.benchmarks_in_window(str(oos.index[0].date()), DEV_END, COSTS)
    return out, oos


def preregistered() -> bool:
    path = RESULTS_DIR.parent / "preregistration.md"
    committed = registry._git("status", "--porcelain", "--", str(path)) == ""
    return committed and "## Runda 15" in path.read_text(encoding="utf-8")


def _done(fam: str) -> bool:
    return registry.trial_count(fam) > 0


def main(argv=None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if not preregistered():
        raise SystemExit("round 15 is not pre-registered in a committed research/preregistration.md")
    fams = args or list(GRIDS)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ran = False
    for fam in fams:
        if _done(fam):
            print(fam, "already in the registry: kept, not rerun", flush=True)
            continue
        t0 = time.time()
        d = LOADERS[fam][0]()
        if d["missing_funding"]:
            raise SystemExit(f"{fam}: no funding data for {d['missing_funding']}")
        out, o = run_family(fam, d)
        o.rename(fam).to_csv(RESULTS_DIR / f"{fam}_oos.csv")
        (RESULTS_DIR / f"{fam}.json").write_text(json.dumps(registry._clean(out), indent=1, ensure_ascii=False))
        print(fam, f"{time.time() - t0:.0f}s", "OOS:", out["walk_forward"]["oos"], "PBO:", out["pbo"], flush=True)
        ran = True
    if (ran or not (RESULTS_DIR / "R15_summary.json").exists()) and \
            all(_done(f) and (RESULTS_DIR / f"{f}_oos.csv").exists() for f in GRIDS):
        results = {f: json.loads((RESULTS_DIR / f"{f}.json").read_text()) for f in GRIDS}
        oos = {f: pd.read_csv(RESULTS_DIR / f"{f}_oos.csv", index_col=0, parse_dates=True).iloc[:, 0] for f in GRIDS}
        summ = R7.summarize(results, oos)
        (RESULTS_DIR / "R15_summary.json").write_text(json.dumps(registry._clean(summ), indent=1, ensure_ascii=False))
        registry.log_event("round15_summary", {"candidates": summ["candidates"],
                                               "n_trials_program": summ["n_trials_program"]})
        print("candidates:", summ["candidates"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
