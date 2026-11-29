"""Round 19 (research/preregistration.md, "Runda 19"): R9A's rule on new OKX USDT perpetual swaps, one trial on
daily UTC bars rebuilt from OKX's daily all-swap files, data before 2025-06-01 only.

R19A  events = the first trading day D0 of each OKX USDT swap family, 2022-01-17 <= D0 <= 2025-05-28, except BTC,
      stablecoins and old tokens (an OKX USD/USDC swap or a Binance USDT perpetual more than 30 days before D0);
      shorted at the close of D0 + 1 if that day's quote volume is at least 6M USDT, -0.05 of equity each, at most
      20 at a time, 30 days in position, close stop at 2x the entry open, hedged with the top-20 OKX basket for the
      same notional. Taker 0.05%, slippage 20 bp, OKX funding.
The rule was fixed in round 9 on Binance data, so there is no walk-forward. Measured in excess of T-bills on the
margin (50% of gross notional, at most the equity). R19A is a replication, never a candidate; the pre-registered
verdict is data_risk / too_few_shorts / not_replicated / replicated / inconclusive.

A sensitivity run (pre-registered, a diagnostic, not a trial) repeats R19A with the contracts that have no ctVal
given an upper bound for it; if its verdict differs, the verdict is data_risk.

Run: python -m cqs.data.okx, then python -m cqs.research.run_round19
     -> research/results/R19A.json, R19A_daily.csv, R19_summary.json
A family already in the registry is never rerun. The runner refuses to start unless the round-19 section of the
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
from cqs.research import registry, stats, walkforward
from cqs.research import run_round7 as R7
from cqs.research import run_round13 as R13
from cqs.research.run_ext import _name
from cqs.research.run_family import RESULTS_DIR
from cqs.strategies import listing_risk, okx_listings

FAMILY = "R19A"
NAME = _name("r19a_okx_listing_shorts", dict(stop=1.0))
PARAMS = dict(stop=1.0)
STOP_K = 1.0
BAND_REL = 0.20
COSTS = CostModel(taker_fee=0.0005, default_slippage_bps=20.0)
MIN_SHORTS = 30
MAX_UNKNOWN_SHARE = 0.10
PSR_MIN = 0.90
FIELDS = ("open", "high", "low", "close", "quote_volume", "volume")
LABEL = ("OKX new USDT swaps (no OKX USD/USDC swap or Binance perp > 30 days earlier): shorts -0.05, max 20, d=1, "
         "H=30, volume >= {:.0f}M USDT, close stop 2x + top20 OKX basket long (BTC excluded), 1d")


# ------------------------------------------------------------------ data
def trim(cd: pd.DataFrame) -> pd.DataFrame:
    """Rows of each contract from its first to its last traded day (no flat bars around its trading life)."""
    t = cd[cd["n_traded"] > 0].groupby("contract")["open_time"].agg(["min", "max"])
    lo, hi = cd["contract"].map(t["min"]), cd["contract"].map(t["max"])
    return cd[(cd["open_time"] >= lo) & (cd["open_time"] <= hi)]


def frames(cd: pd.DataFrame, ct: pd.Series, index: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    """Wide day x contract frames of the USDT swaps: OHLC, quote volume (USDT) and volume (contracts)."""
    u = trim(cd[cd["type"] == "USDT"]).copy()
    u["quote_volume"] = okx.quote_volume(u, ct)
    u["volume"] = u["vol"]
    return {f: u.pivot(index="open_time", columns="contract", values=f).reindex(index).sort_index(axis=1)
            for f in FIELDS}


def contract_funding(fund: pd.DataFrame, cd: pd.DataFrame, end: pd.Timestamp) -> tuple[pd.DataFrame, int]:
    """Settlement x contract: a family's settlement goes to the contract trading at that time (its first to its last
    bar plus a minute); times rounded to the hour plus one second, as in round 13. Settlements after `end` are
    dropped. Also returns the number of settlements with no contract trading."""
    span = cd[cd["type"] == "USDT"].groupby("contract").agg(family=("family", "first"), lo=("first_bar", "min"),
                                                            hi=("last_bar", "max"))
    f = fund[fund["family"].isin(set(span["family"])) & (fund["funding_time"] <= end)].copy()
    f["contract"] = None
    for c, s in span.iterrows():
        m = (f["family"] == s["family"]) & (f["funding_time"] >= s["lo"]) & \
            (f["funding_time"] <= s["hi"] + pd.Timedelta(minutes=1))
        f.loc[m, "contract"] = c
    unmatched = int(f["contract"].isna().sum())
    f = f.dropna(subset=["contract"])
    f["t"] = f["funding_time"].dt.round("h") + pd.Timedelta(seconds=1)
    wide = f.groupby(["t", "contract"])["rate"].sum().unstack("contract").sort_index()
    return wide, unmatched


def binance_quote_volume(symbols) -> tuple[pd.DataFrame, list]:
    """Daily quote volume of Binance USDT perpetuals (research data), for the ctVal estimate only."""
    out, paths = {}, []
    for s in sorted(set(symbols)):
        try:
            k = store.load_klines(s, "1d")
        except FileNotFoundError:
            continue
        if len(k):
            out[s] = pd.Series(k["quote_volume"].to_numpy(), index=k["open_time"].dt.normalize())
            paths.append(store.parquet_path("futures/um", store.KLINES, s, "1d"))
    return pd.DataFrame(out), paths


def upper_bound_values(cd: pd.DataFrame, ct: pd.Series, since: pd.Timestamp) -> tuple[pd.Series, float]:
    """Sensitivity run only: for each USDT contract without ctVal, the largest power of ten whose contract notional
    at its first traded close is at most the largest notional at listing among contracts with a known ctVal that
    listed after `since`. Returns the values and log10 of that largest notional."""
    u = cd[(cd["type"] == "USDT") & (cd["n_traded"] > 0)].sort_values("open_time").groupby("contract").first()
    bar0 = cd[cd["type"] == "USDT"].groupby("contract")["open_time"].min()
    listed = u[(bar0.reindex(u.index) > since) & u.index.isin(ct.index) & (u["close"] > 0)]
    top = float(np.log10(listed["close"] * ct[listed.index]).max())
    todo = u[~u.index.isin(ct.index) & (u["close"] > 0)]
    return pd.Series(10.0 ** np.floor(top - np.log10(todo["close"])), index=todo.index, dtype=float), top


def load_r19a(upper_bound: bool = False) -> dict:
    """Everything R19A needs. upper_bound=True is the pre-registered sensitivity run (contracts without ctVal get
    `upper_bound_values`)."""
    cd = okx.contract_daily(okx.lives(okx.load_daily()))
    fund = okx.load_funding()
    summary = json.loads(okx.summary_path().read_text())
    lo, hi = summary["complete_utc_days"]
    index = pd.date_range(lo, hi, freq="1D", tz="UTC")
    bfirst = R13.binance_first_days()
    bset = set(bfirst)
    ct_files, ct_rep = okx.contract_values(cd)

    def match(tok):
        m = okx_listings.binance_matches(tok, bset)
        return m[0] if m else None

    usdt = cd[cd["type"] == "USDT"]
    need = [match(okx.token(c)) for c in usdt["contract"].unique()]
    bq, bpaths = binance_quote_volume([b for b in need if b is not None])
    ct_imp, imp_rep = okx.impute_contract_values(cd, ct_files, bq, match)
    ct = pd.concat([ct_files, ct_imp])
    ub_rep = None
    if upper_bound:
        ub, top = upper_bound_values(cd, ct, index[0])
        ct = pd.concat([ct, ub])
        ub_rep = {"log10_max_listing_notional": top, "values": {c: float(v) for c, v in ub.items()}}
    fr = frames(cd, ct, index)
    first = okx_listings.first_days(cd)
    events, why = okx_listings.events(first, bfirst, index[0])
    basket = okx_listings.basket(fr["close"], fr["quote_volume"], fr["volume"])
    funding, unmatched = contract_funding(fund, cd, index[-1] + pd.Timedelta(days=1) - pd.Timedelta(seconds=1))
    basket = basket.reindex(index=index, columns=fr["close"].columns, fill_value=False).fillna(False).astype(bool)
    paths = [okx.daily_path(), okx.funding_path()] + bpaths
    return dict(fr=fr, funding=funding, events=events, excluded={k: len(v) for k, v in why.items()},
                excluded_families=why, basket=basket, rf=R7.rf_daily(index), costs=COSTS,
                fingerprint=R7._fp(paths), binance_first=bfirst, download=summary, ct=ct,
                ct_report=ct_rep | {"imputation": imp_rep, "upper_bound": ub_rep}, unmatched_settlements=unmatched,
                near_misses=okx_listings.near_misses(events.index, bset),
                data_checks=data_checks(events, ct, imp_rep, summary))


def data_checks(events: pd.Series, ct: pd.Series, imp_rep: dict, summary: dict) -> dict:
    """Pre-registered data checks: events whose decision-day quote volume is unknown (no ctVal) or rests on an
    estimated ctVal, and day files missing inside the event window."""
    unknown = [c for c in events.index if c not in ct.index]
    imputed = [c for c in events.index if c in imp_rep["imputed"]]
    start = okx_listings.EVENTS_FROM.strftime("%Y%m%d")
    files = [k for k in summary.get("candle_files_missing", []) + summary.get("funding_files_missing", [])
             if k.split("/")[2] >= start]
    n = len(events)
    return {"events_without_ctval": unknown, "unknown_share": len(unknown) / n if n else 0.0,
            "events_with_estimated_ctval": imputed, "estimated_share": len(imputed) / n if n else 0.0,
            "missing_files_in_window": files}


# ------------------------------------------------------------------ run
def r19a_weights(d: dict):
    fr = d["fr"]
    W, held, stops = listing_risk.r9a(fr["open"], fr["close"], fr["quote_volume"], d["events"], d["basket"], STOP_K,
                                      min_qv=okx_listings.MIN_QUOTE_VOLUME)
    return W.reindex(columns=fr["close"].columns, fill_value=0.0), held, stops


def verdict(sharpe: float, psr: float, sharpe_x2: float, n_shorts: int, unknown_share: float,
            missing_files: int = 0) -> str:
    """Pre-registered: data risk and too few shorts come first, then the replication rule of round 13."""
    if unknown_share > MAX_UNKNOWN_SHARE or missing_files > 0:
        return "data_risk"
    if n_shorts < MIN_SHORTS:
        return "too_few_shorts"
    if not np.isfinite(sharpe) or sharpe <= 0:
        return "not_replicated"
    if psr >= PSR_MIN and np.isfinite(sharpe_x2) and sharpe_x2 > 0:
        return "replicated"
    return "inconclusive"


def final_verdict(main: str, sensitivity: str) -> str:
    """The sensitivity run must agree, or the result depends on the contracts without ctVal."""
    return main if main == sensitivity else "data_risk"


def trade_split(trades: pd.DataFrame, events: pd.Series, bfirst: dict) -> dict:
    """Diagnostics: short trades by whether the token's Binance USDT perpetual already traded at the decision."""
    bset = set(bfirst)
    out = {"binance_perp_at_decision": {"n": 0, "pnl": 0.0}, "no_binance_perp_at_decision": {"n": 0, "pnl": 0.0}}
    for t in trades[trades["side"] == "short"].itertuples(index=False):
        if t.asset not in events.index:
            continue
        m = okx_listings.binance_matches(okx.token(t.asset), bset)
        decided = pd.Timestamp(events[t.asset]) + pd.Timedelta(days=listing_risk.DELAY)
        key = "binance_perp_at_decision" if m and min(bfirst[b] for b in m) <= decided else \
            "no_binance_perp_at_decision"
        out[key]["n"] += 1
        out[key]["pnl"] += float(t.pnl)
    return out


def volume_report(fr: dict, events: pd.Series) -> dict:
    """Facts on the decision-day volume (no prices): events with a known volume and how many pass the threshold."""
    q = fr["quote_volume"]
    vals = [q.at[t, c] if t in q.index and c in q.columns else np.nan
            for c, t in ((c, pd.Timestamp(d0) + pd.Timedelta(days=1)) for c, d0 in events.items())]
    k = np.array(vals, dtype=float)
    k = k[np.isfinite(k)]
    return {"known": int(len(k)), "median": float(np.median(k)) if len(k) else None,
            "pass": int((k >= okx_listings.MIN_QUOTE_VOLUME).sum())}


def run(d: dict, log: bool) -> tuple[dict, pd.Series]:
    """One pass of R19A on `d`: the engine at costs x1 and x2, metrics and the verdict before the sensitivity run.
    log=True writes the trial to the registry (the main run only)."""
    fr = d["fr"]
    W, held, stops = r19a_weights(d)
    traded = [c for c in W.columns if bool((W[c] != 0).any())]
    missing = [c for c in traded if c not in d["funding"].columns]
    if missing:
        raise SystemExit(f"R19A: no funding data for {len(missing)} traded contracts, e.g. {missing[:5]}")
    bars = (fr["open"], fr["high"], fr["low"], fr["close"])
    res = engine.run(*bars, W, d["costs"], funding=d["funding"], rebalance_band_rel=BAND_REL)
    res2 = engine.run(*bars, W, d["costs"].scaled(2), funding=d["funding"], rebalance_band_rel=BAND_REL)
    r_all, r2_all = R13.excess_daily(res, d["rf"]), R13.excess_daily(res2, d["rf"])
    gross = res.positions.abs().sum(axis=1).resample("1D").last()
    first = gross[gross > 0].index.min() if (gross > 0).any() else None
    r = r_all.loc[first:] if first is not None else r_all.iloc[:0]
    r2 = r2_all.loc[first:] if first is not None else r2_all.iloc[:0]
    m = metrics.compute(res)
    m["sharpe_excess"] = walkforward.ann_sharpe(r)
    m["total_excess_return"] = float((1 + r).prod() - 1) if len(r) else float("nan")
    period = (str(fr["close"].index[0].date()), str(fr["close"].index[-1].date()))
    label = LABEL.format(okx_listings.MIN_QUOTE_VOLUME / 1e6)
    if log:
        registry.log_experiment(FAMILY, NAME, PARAMS | {"market": label}, m, d["fingerprint"], period,
                                sharpe_per_period=stats.sharpe_per_period(r.to_numpy()) if len(r) > 2 else None)
    n_prog = len([x for x in registry.read() if x.get("type") == "experiment" and x.get("family") != "BENCH"])
    arr = r.to_numpy()
    psr = stats.probabilistic_sharpe(arr, 0.0) if len(arr) > 30 else float("nan")
    dsr = stats.deflated_sharpe(arr, n_prog, 1.0 / len(arr)) if len(arr) > 30 else float("nan")
    shorts = int(sum(1 for c in held.columns if bool(held[c].any())))
    summ = walkforward.summary(r) if len(r) else None
    summ2 = walkforward.summary(r2) if len(r2) else None
    btc = fr["close"][okx_listings.HEDGE] if okx_listings.HEDGE in fr["close"] else None
    reg = walkforward.regimes(btc) if btc is not None else None
    checks = d["data_checks"]
    out = {"family": FAMILY, "variant": NAME, "market": label, "data": d["fingerprint"], "period": period,
           "measure": "excess over T-bills on margin", "costs": {"taker_fee": d["costs"].taker_fee,
                                                                "slippage_bps": d["costs"].default_slippage_bps},
           "rebalance": f"band {BAND_REL:.0%} of each target notional; entries and exits always trade",
           "events": int(len(d["events"])), "excluded": d["excluded"], "near_misses": d["near_misses"],
           "decision_volume": volume_report(fr, d["events"]), "data_checks": checks, "ctval": d["ct_report"],
           "unmatched_settlements": d["unmatched_settlements"],
           "shorts_traded": shorts, "stops": listing_risk.stop_stats(stops, fr["open"]),
           "mean_shorts": float(held.sum(axis=1).loc[first:].mean()) if first is not None else 0.0,
           "download": {k: v for k, v in d["download"].items() if not k.endswith("_missing")},
           "excess": summ, "excess_costs_x2": summ2, "by_year": R13.by_year(r) if len(r) else {},
           "regimes": R7._regime_ok(walkforward.by_regime(r, reg)) if reg is not None and len(r) else None,
           "psr_vs_0": psr, "dsr_program_null_variance": dsr, "n_trials_program": n_prog,
           "engine_metrics": {k: m[k] for k in ("sharpe", "cagr", "max_drawdown", "n_trades", "win_rate",
                                                "profit_factor", "exposure", "turnover_per_year", "costs_paid",
                                                "funding_paid")},
           "r9a_correlation": R13.r9a_correlation(r), "trade_split": trade_split(res.trades, d["events"],
                                                                                 d["binance_first"])}
    out["verdict_before_sensitivity"] = verdict(summ["sharpe"] if summ else float("nan"), psr,
                                                summ2["sharpe"] if summ2 else float("nan"), shorts,
                                                checks["unknown_share"], len(checks["missing_files_in_window"]))
    return out, r


def evaluate(d: dict, d_upper: dict, log: bool = True) -> tuple[dict, pd.Series]:
    """The sensitivity run goes first, so a failure in it leaves no trial in the registry."""
    sens, _ = run(d_upper, log=False)
    out, r = run(d, log=log)
    out["sensitivity_upper_bound_ctval"] = {
        "verdict": sens["verdict_before_sensitivity"], "excess": sens["excess"],
        "excess_costs_x2": sens["excess_costs_x2"], "psr_vs_0": sens["psr_vs_0"], "events": sens["events"],
        "shorts_traded": sens["shorts_traded"], "decision_volume": sens["decision_volume"],
        "upper_bound": sens["ctval"]["upper_bound"]}
    out["verdict"] = final_verdict(out["verdict_before_sensitivity"], sens["verdict_before_sensitivity"])
    return out, r


# ------------------------------------------------------------------ main
def preregistered() -> bool:
    path = RESULTS_DIR.parent / "preregistration.md"
    committed = registry._git("status", "--porcelain", "--", str(path)) == ""
    return committed and "## Runda 19" in path.read_text(encoding="utf-8")


def _done() -> bool:
    return registry.trial_count(FAMILY) > 0


def main(argv=None) -> int:
    if not preregistered():
        raise SystemExit("round 19 is not pre-registered in a committed research/preregistration.md")
    if _done():
        print(FAMILY, "already in the registry: kept, not rerun", flush=True)
        return 0
    if not okx.summary_path().exists():
        raise SystemExit("no OKX data: run python -m cqs.data.okx first")
    t0 = time.time()
    d, d_upper = load_r19a(), load_r19a(upper_bound=True)
    out, r = evaluate(d, d_upper)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    r.rename(FAMILY).to_csv(RESULTS_DIR / f"{FAMILY}_daily.csv")
    (RESULTS_DIR / f"{FAMILY}.json").write_text(json.dumps(registry._clean(out), indent=1, ensure_ascii=False))
    summ = {"family": FAMILY, "verdict": out["verdict"], "verdict_before_sensitivity": out["verdict_before_sensitivity"],
            "sensitivity_verdict": out["sensitivity_upper_bound_ctval"]["verdict"], "excess": out["excess"],
            "excess_costs_x2": out["excess_costs_x2"], "psr_vs_0": out["psr_vs_0"],
            "dsr_program_null_variance": out["dsr_program_null_variance"], "n_trials_program": out["n_trials_program"],
            "events": out["events"], "shorts_traded": out["shorts_traded"], "candidate": False,
            "note": "replication of R9A on another venue; never a candidate (pre-registered)"}
    (RESULTS_DIR / "R19_summary.json").write_text(json.dumps(registry._clean(summ), indent=1, ensure_ascii=False))
    registry.log_event("round19_summary", {"verdict": out["verdict"], "n_trials_program": out["n_trials_program"],
                                           "sensitivity_verdict": summ["sensitivity_verdict"]})
    print(FAMILY, f"{time.time() - t0:.0f}s", "verdict:", out["verdict"], "excess:", out["excess"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
