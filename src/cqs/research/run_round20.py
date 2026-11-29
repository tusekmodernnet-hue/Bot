"""Round 20 (research/preregistration.md, "Runda 20"): the funding spread between Binance USDT-M perpetuals and OKX
USDT swaps of the same alt token, one trial on daily UTC bars, data before 2025-06-01 only.

R20A  short the venue with the higher funding and buy the same token on the other one while the daily funding
      difference beats the T-bill yield by M = 0.1% a day on each of 3 days in a row (entry) and until its 3-day mean
      falls below M / 2 (exit); 0.1 of equity per leg, at most 10 pairs; eligibility, costs and the funding rule at
      the bar open as in `cqs.strategies.funding_arb`. Taker 0.05% and 10 bp slippage on every leg on both venues,
      actual funding of both venues, a rebalance band of 20% of each target notional.
The rule is fixed before any test (M from Hummingbot's open-source funding-arbitrage script, the exit and the
3-day window from round 15, the eligibility thresholds from rounds 9 and 19), so there is no walk-forward and no
PBO: the whole window is out of sample for it. Measured in excess of T-bills on the margin (50% of gross notional, at
most the equity). The pre-registered candidate checks are in `checks`; the DSR there uses the program's null variance
1/T with T = the development period in days (rounds 5-18), and the report adds 1/T with T = the days of the window.

Run: python -m cqs.data.okx (once), then python -m cqs.research.run_round20
     -> research/results/R20A.json, R20A_daily.csv, R20_summary.json
A family already in the registry is never rerun. The runner refuses to start unless the round-20 section of the
pre-registration is committed, and refuses traded contracts without funding data.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from cqs.backtest import engine, metrics
from cqs.backtest.costs import CostModel
from cqs.data import okx, store
from cqs.research import metrics_window, registry, stats, walkforward
from cqs.research import run_round5 as R5
from cqs.research import run_round7 as R7
from cqs.research import run_round13 as R13
from cqs.research import run_round19 as R19
from cqs.research.run_ext import _name
from cqs.research.run_family import COSTS as BENCH_COSTS
from cqs.research.run_family import RESULTS_DIR
from cqs.strategies import funding_arb as FA
from cqs.strategies import okx_listings

FAMILY = "R20A"
PARAMS = dict(m=FA.M, run=FA.RUN, per_leg=FA.PER_LEG, max_pairs=FA.MAX_PAIRS)
NAME = _name("r20a_binance_okx_funding_arb", dict(m=FA.M))
COSTS = CostModel(taker_fee=0.0005, default_slippage_bps=10.0)
BAND_REL = 0.20
MIN_ENTRIES = 30
SHARPE_MIN = 1.0
DSR_MIN = 0.95
DD_MIN = -0.25
MAX_VENUE_STRESS = 0.5
EVAL_START = FA.FIRST_SIGNAL_DAY + pd.Timedelta(days=FA.RUN)     # first day a position can be held
COMPARE = ("R9A_oos.csv", "R15A_oos.csv")
LABEL = ("Binance USDT-M perpetual vs OKX USDT swap of the same alt (BTC, ETH, stables excluded): short the higher "
         "funding, long the other while D - rf/365 > 0.1%/day on 3 days in a row, exit when its 3-day mean < 0.05%, "
         "0.1 of equity per leg, max 10 pairs, 1d")


# ------------------------------------------------------------------ data
def okx_settlements(fund: pd.DataFrame, cd: pd.DataFrame, end: pd.Timestamp) -> tuple[pd.DataFrame, int]:
    """Long table (asset, funding_time, rate) of OKX USDT swap settlements: a family's settlement goes to the
    contract trading at that time (its first to its last bar plus a minute), as in round 19 but with the raw times.
    Settlements after `end` are dropped. Also returns the number with no contract trading."""
    span = cd[cd["type"] == "USDT"].groupby("contract").agg(family=("family", "first"), lo=("first_bar", "min"),
                                                            hi=("last_bar", "max"))
    f = fund[fund["family"].isin(set(span["family"])) & (fund["funding_time"] <= end)].copy()
    f["asset"] = None
    for c, s in span.iterrows():
        m = (f["family"] == s["family"]) & (f["funding_time"] >= s["lo"]) & \
            (f["funding_time"] <= s["hi"] + pd.Timedelta(minutes=1))
        f.loc[m, "asset"] = c
    unmatched = int(f["asset"].isna().sum())
    f = f.dropna(subset=["asset"])
    return f[["asset", "funding_time", "rate"]].astype({"rate": float}).reset_index(drop=True), unmatched


def binance_bars(symbols, index: pd.DatetimeIndex) -> tuple[dict[str, pd.DataFrame], list]:
    cols = {f: {} for f in ("open", "high", "low", "close", "quote_volume")}
    paths = []
    for s in sorted(set(symbols)):
        try:
            k = store.load_klines(s, "1d")
        except FileNotFoundError:
            continue
        if not len(k):
            continue
        k = k.assign(open_time=k["open_time"].dt.normalize()).drop_duplicates("open_time", keep="last")
        k = k.set_index("open_time")
        for f in cols:
            cols[f][s] = k[f]
        paths.append(store.parquet_path("futures/um", store.KLINES, s, "1d"))
    return {f: pd.DataFrame(v, index=index, dtype=float) for f, v in cols.items()}, paths


def binance_settlements(symbols, end: pd.Timestamp) -> tuple[pd.DataFrame, list, list]:
    out, paths, missing = [], [], []
    for s in sorted(set(symbols)):
        try:
            f = store.load_funding(s, end=end)
        except FileNotFoundError:
            missing.append(s)
            continue
        out.append(pd.DataFrame({"asset": s, "funding_time": f["funding_time"], "rate": f["rate"].astype(float)}))
        paths.append(store.parquet_path("futures/um", store.FUNDING, s))
    cols = ["asset", "funding_time", "rate"]
    return (pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=cols)), paths, missing


def load_r20a() -> dict:
    cd = okx.contract_daily(okx.lives(okx.load_daily()))
    fund = okx.load_funding()
    summary = json.loads(okx.summary_path().read_text())
    lo, hi = summary["complete_utc_days"]
    index = pd.date_range(lo, hi, freq="1D", tz="UTC")
    end = index[-1] + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    bfirst = R13.binance_first_days()
    bset = set(bfirst)
    ct_files, ct_rep = okx.contract_values(cd)

    def match(tok):
        m = okx_listings.binance_matches(tok, bset)
        return m[0] if m else None

    usdt = cd[cd["type"] == "USDT"]
    need = [match(okx.token(c)) for c in usdt["contract"].unique()]
    bq, _ = R19.binance_quote_volume([b for b in need if b is not None])
    ct_imp, imp_rep = okx.impute_contract_values(cd, ct_files, bq, match)
    ct = pd.concat([ct_files, ct_imp])
    fr = R19.frames(cd, ct, index)
    prs = FA.pairs(fr["close"].columns, bset)
    B, bpaths = binance_bars(prs["binance"], index)
    prs = prs[prs["binance"].isin(B["close"].columns)]
    o_set, o_unmatched = okx_settlements(fund, cd, end)
    b_set, fpaths, b_missing = binance_settlements(prs["binance"], end)
    btc = store.load_klines("BTCUSDT", "1d").set_index("open_time")["close"]
    btc.index = btc.index.normalize()
    paths = [okx.daily_path(), okx.funding_path()] + bpaths + fpaths + \
        [store.parquet_path("futures/um", store.KLINES, "BTCUSDT", "1d")]
    return dict(fr=fr, B=B, pairs=prs, okx_settlements=o_set, binance_settlements=b_set, index=index,
                rf=R7.rf_daily(index), costs=COSTS, btc=btc.reindex(index), fingerprint=R7._fp(paths),
                download=summary, ct=ct, ct_report=ct_rep | {"imputation": imp_rep},
                unmatched_settlements=o_unmatched, binance_without_funding=b_missing)


def signals(d: dict) -> dict[str, pd.DataFrame]:
    """Day x pair frames: the spread D, the excess of each side, entry eligibility and live (both legs have a bar)."""
    fr, B, prs, index = d["fr"], d["B"], d["pairs"], d["index"]
    bs = {a: g.set_index("funding_time")["rate"] for a, g in d["binance_settlements"].groupby("asset")}
    os_ = {a: g.set_index("funding_time")["rate"] for a, g in d["okx_settlements"].groupby("asset")}
    empty = pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
    spread, ok, live = {}, {}, {}
    for pid, row in prs.iterrows():
        o, b = row["okx"], row["binance"]
        spread[pid] = FA.daily_spread(bs.get(b, empty), os_.get(o, empty), index)
        ok[pid] = FA.eligible(fr["close"][o], B["close"][b], fr["quote_volume"][o], B["quote_volume"][b],
                              row["factor"])
        live[pid] = fr["open"][o].notna() & fr["close"][o].notna() & B["open"][b].notna() & B["close"][b].notna()
    spread = pd.DataFrame(spread, index=index)
    up, dn = FA.excess(spread, d["rf"])
    return dict(spread=spread, up=up, dn=dn, ok=pd.DataFrame(ok, index=index), live=pd.DataFrame(live, index=index))


def bars(d: dict, cols: list[str]) -> tuple[pd.DataFrame, ...]:
    fr, B = d["fr"], d["B"]
    out = []
    for f in ("open", "high", "low", "close"):
        okx_cols = [c for c in cols if c in fr[f].columns]
        bin_cols = [c for c in cols if c in B[f].columns]
        out.append(pd.concat([B[f][bin_cols], fr[f][okx_cols]], axis=1)[cols])
    return tuple(out)


# ------------------------------------------------------------------ diagnostics
def state_stats(state: pd.DataFrame, sig: dict) -> dict:
    """Entries by year and side, exits by reason, holding days and pairs held (decisions of this run)."""
    s = state
    prev = s.shift(1, fill_value=0)
    enter = (s != 0) & (s != prev)
    leave = (prev != 0) & (s != prev)
    switch = leave & (s != 0)
    broken = leave & ~sig["live"].reindex_like(s).astype("boolean").fillna(False).astype(bool)
    ent_year = {}
    for side, name in ((1, "short_binance"), (-1, "short_okx")):
        e = (enter & (s == side)).sum(axis=1)
        ent_year[name] = {str(y): int(v) for y, v in e.groupby(e.index.year).sum().items() if v}
    lengths = []
    for c in s.columns:
        x = s[c].to_numpy()
        start = None
        for i in range(len(x)):
            if x[i] != 0 and (i == 0 or x[i] != x[i - 1]):
                if start is not None:
                    lengths.append(i - start)
                start = i
            elif x[i] == 0 and start is not None:
                lengths.append(i - start)
                start = None
    held = (s != 0).sum(axis=1)
    return {"entries": int(enter.to_numpy().sum()), "entries_by_year": ent_year, "pairs_ever_held": int((s != 0).any().sum()),
            "exits": int(leave.to_numpy().sum()), "switches": int(switch.to_numpy().sum()),
            "exits_leg_without_bar": int(broken.to_numpy().sum()),
            "mean_days_held": float(np.mean(lengths)) if lengths else 0.0,
            "median_days_held": float(np.median(lengths)) if lengths else 0.0,
            "mean_pairs_held": float(held.loc[EVAL_START:].mean()), "max_pairs_held": int(held.max()),
            "days_at_capacity": int((held >= FA.MAX_PAIRS).sum())}


def gross_split(W: pd.DataFrame, open_: pd.DataFrame, funding: pd.DataFrame, venues: dict, start=EVAL_START) -> dict:
    """Approximate gross P&L (fraction of equity, summed over days) of the weights held during each bar, split into
    price (open-to-open) and funding (settlements charged at the next open) by venue and year, costs left out
    (diagnostic, as in round 15)."""
    held = W.shift(1).fillna(0.0)
    O = open_.reindex(index=W.index, columns=W.columns)
    price = held * (O.shift(-1) / O - 1.0).fillna(0.0)
    pos = W.index.searchsorted(funding.index, side="left") - 1
    f = funding.reindex(columns=W.columns).fillna(0.0)
    keep = (pos >= 0) & (pos < len(W.index) - 1)
    fday = f[keep].groupby(W.index[pos[keep]]).sum().reindex(W.index).fillna(0.0)
    fund = -held * fday
    m = W.index >= start
    out = {}
    for name, frame in (("price", price[m]), ("funding", fund[m])):
        for v, cols in venues.items():
            x = frame[cols].sum(axis=1)
            out[f"{name}_{v}"] = {"total": float(x.sum()),
                                  "by_year": {str(y): float(t) for y, t in x.groupby(x.index.year).sum().items()}}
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
    """Pre-registered candidate checks of round 20 (all must hold)."""
    ex, x2 = out["excess"] or {}, out["excess_costs_x2"] or {}
    reg = out.get("regimes") or {}
    best = max((v["sharpe"] for v in (out.get("benchmarks_same_window") or {}).values()
                if v.get("sharpe") is not None and np.isfinite(v["sharpe"])), default=np.nan)
    sr = ex.get("sharpe")
    stress = max((v["max"] for v in (out.get("venue_stress") or {}).values()), default=np.nan)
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
        "venue_stress_le_50pct": _ok(stress, lambda x: x <= MAX_VENUE_STRESS),
    }


# ------------------------------------------------------------------ run
def run(d: dict, log: bool = True) -> tuple[dict, pd.Series]:
    sig = signals(d)
    state = FA.decide(sig["up"], sig["dn"], sig["ok"], sig["live"])
    prs = d["pairs"]
    cols = list(dict.fromkeys(list(prs["binance"]) + list(prs["okx"])))
    W = FA.weights(state, prs, cols)
    traded = [c for c in W.columns if bool((W[c] != 0).any())]
    settle = pd.concat([d["binance_settlements"], d["okx_settlements"]], ignore_index=True)
    have = set(settle["asset"])
    missing = [c for c in traded if c not in have]
    if missing:
        raise SystemExit(f"R20A: no funding data for {len(missing)} traded contracts, e.g. {missing[:5]}")
    W = W[traded] if traded else W.iloc[:, :0]
    funding = FA.charged_funding(settle, W)
    O, H, L, C = bars(d, list(W.columns))
    res = engine.run(O, H, L, C, W, d["costs"], funding=funding, rebalance_band_rel=BAND_REL)
    res2 = engine.run(O, H, L, C, W, d["costs"].scaled(2), funding=funding, rebalance_band_rel=BAND_REL)
    r = R13.excess_daily(res, d["rf"]).loc[EVAL_START:]
    r2 = R13.excess_daily(res2, d["rf"]).loc[EVAL_START:]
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
    dsr_series = stats.deflated_sharpe(arr, n_prog, 1.0 / len(arr)) if len(arr) > 30 else float("nan")
    reg = walkforward.regimes(d["btc"])
    venues = {"binance": [c for c in W.columns if c in set(prs["binance"])],
              "okx": [c for c in W.columns if c in set(prs["okx"])]}
    used = sorted(set(state.columns[(state != 0).any()]))
    out = {"family": FAMILY, "variant": NAME, "market": LABEL, "data": d["fingerprint"], "period": period,
           "measure": "excess over T-bills on margin",
           "costs": {"taker_fee": d["costs"].taker_fee, "slippage_bps": d["costs"].default_slippage_bps},
           "rebalance": f"band {BAND_REL:.0%} of each target notional; entries and exits always trade",
           "pairs": int(len(prs)), "pairs_ever_eligible": int(sig["ok"].loc[FA.FIRST_SIGNAL_DAY:].any().sum()),
           "eligible_pair_days": int(sig["ok"].loc[FA.FIRST_SIGNAL_DAY:].to_numpy().sum()),
           "pairs_traded": used, "decisions": state_stats(state, sig),
           "unmatched_okx_settlements": d["unmatched_settlements"],
           "binance_without_funding": d["binance_without_funding"], "ctval": d["ct_report"],
           "download": {k: v for k, v in d["download"].items() if not k.endswith("_missing")},
           "excess": walkforward.summary(r) if len(r) else None,
           "excess_costs_x2": walkforward.summary(r2) if len(r2) else None,
           "by_year": R13.by_year(r) if len(r) else {}, "sharpe_halves": halves(r) if len(r) else [np.nan, np.nan],
           "regimes": R7._regime_ok(walkforward.by_regime(r, reg)) if len(r) else None,
           "psr_vs_0": psr, "dsr_program_null_variance": dsr, "dsr_null_variance_1_over_window": dsr_series,
           "n_trials_program": n_prog,
           "benchmarks_same_window": metrics_window.benchmarks_in_window(period[0], period[1], BENCH_COSTS)
           if len(r) else {},
           "venue_stress": FA.venue_stress(res.positions, O, H, L, C, venues, res.equity),
           "gross_split": gross_split(W, O, funding, venues),
           "engine_metrics": {k: m[k] for k in ("sharpe", "cagr", "max_drawdown", "n_trades", "win_rate",
                                                "profit_factor", "exposure", "turnover_per_year", "costs_paid",
                                                "funding_paid")},
           "correlation": correlations(r)}
    out["checks"] = checks(out)
    out["candidate"] = all(out["checks"].values())
    return out, r


# ------------------------------------------------------------------ main
def preregistered() -> bool:
    path = RESULTS_DIR.parent / "preregistration.md"
    committed = registry._git("status", "--porcelain", "--", str(path)) == ""
    return committed and "## Runda 20" in path.read_text(encoding="utf-8")


def _done() -> bool:
    return registry.trial_count(FAMILY) > 0


def main(argv=None) -> int:
    if not preregistered():
        raise SystemExit("round 20 is not pre-registered in a committed research/preregistration.md")
    if _done():
        print(FAMILY, "already in the registry: kept, not rerun", flush=True)
        return 0
    if not okx.summary_path().exists():
        raise SystemExit("no OKX data: run python -m cqs.data.okx first")
    t0 = time.time()
    d = load_r20a()
    out, r = run(d)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    r.rename(FAMILY).to_csv(RESULTS_DIR / f"{FAMILY}_daily.csv")
    (RESULTS_DIR / f"{FAMILY}.json").write_text(json.dumps(registry._clean(out), indent=1, ensure_ascii=False))
    summ = {"family": FAMILY, "candidate": out["candidate"], "checks": out["checks"], "excess": out["excess"],
            "excess_costs_x2": out["excess_costs_x2"], "psr_vs_0": out["psr_vs_0"],
            "dsr_program_null_variance": out["dsr_program_null_variance"], "n_trials_program": out["n_trials_program"],
            "entries": out["decisions"]["entries"], "candidates": [FAMILY] if out["candidate"] else []}
    (RESULTS_DIR / "R20_summary.json").write_text(json.dumps(registry._clean(summ), indent=1, ensure_ascii=False))
    registry.log_event("round20_summary", {"candidates": summ["candidates"], "n_trials_program": out["n_trials_program"]})
    print(FAMILY, f"{time.time() - t0:.0f}s", "candidate:", out["candidate"], "excess:", out["excess"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
