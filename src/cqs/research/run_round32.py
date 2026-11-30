"""Round 32 (research/preregistration.md, "Runda 32"): the long-only Donchian trend ensemble of Zarattini, Pagani
and Barbon ("Catching Crypto Trends", April 2025) on Binance USD-M perpetuals.

R32A  At every month-end close the 20 USDT perpetuals with the highest median daily quote volume over the last 30
      days, among those with at least 365 daily bars, a median volume of at least 2M USDT and a median absolute daily
      change of at least 0.5% (index, stablecoin and renamed contracts excluded, BTC and ETH included, delisted
      contracts kept), form the universe of the next month. Each member carries (1/20) x min(0.25 / sigma, 2) x the
      mean of nine long-only Donchian models (lookbacks 5..360 days, trailing stop on the channel midline;
      `cqs.strategies.donchian_trend`), sigma the annualised volatility of the last 90 daily returns. One trial.
The first decision is the first month-end with 20 eligible contracts (FIRST_DECISION, counts only). Measured in
excess of T-bills on the margin (50% of gross notional, at most the equity) from START to 2025-05-31, through the
engine: next-day open, taker fee, 10 bp slippage (2 bp BTC and ETH), actual funding, rebalance band 20% of each
target (entries and exits always trade).

Daily bars: the stored daily files of some contracts lack days that their 15-minute files have (2022-02-26..28 and
2022-04-01..02 for about 50 contracts). Such a day is rebuilt from its 96 fifteen-minute bars; the stored files are
not changed.

Run: python -m cqs.research.run_round32 report    (facts checked before the pre-registration: counts only)
     python -m cqs.research.run_round32           -> research/results/R32A.json, R32A_daily.csv, R32_summary.json
The family is never rerun once in the registry. The runner refuses to start unless the round-32 section of the
pre-registration is committed and refuses traded contracts without funding data. The report is checked to
serialise before the trial is logged.
"""

from __future__ import annotations

import json
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

from cqs.backtest import engine, metrics
from cqs.data import store
from cqs.research import metrics_window, registry, stats, walkforward
from cqs.research import run_round5 as R5
from cqs.research import run_round7 as R7
from cqs.research import run_round8 as R8
from cqs.research import run_round13 as R13
from cqs.research import run_round22 as R22
from cqs.research.run_ext import _name
from cqs.research.run_family import COSTS as BENCH_COSTS
from cqs.research.run_family import RESULTS_DIR
from cqs.strategies import donchian_trend as DT
from cqs.strategies import listings, supply

FAMILY = "R32A"
BAND_REL = 0.20
PARAMS = dict(lookbacks=list(DT.LOOKBACKS), target_vol=DT.TARGET_VOL, max_lev=DT.MAX_LEV, b=DT.B,
              vol_days=DT.VOL_DAYS, min_age_days=DT.MIN_AGE_DAYS, liq_days=DT.LIQ_DAYS,
              min_median_qv=DT.MIN_MEDIAN_QV, min_median_abs_change=DT.MIN_MEDIAN_ABS_CHANGE, band_rel=BAND_REL)
NAME = _name("r32a_donchian", dict(b=DT.B, vol=DT.TARGET_VOL))
DATA_START = pd.Timestamp("2020-01-01", tz="UTC")
FIRST_DECISION = pd.Timestamp("2021-02-28", tz="UTC")    # first month-end with 20 eligible contracts (counts only)
START = FIRST_DECISION + pd.Timedelta(days=1)
LAST_DAY = pd.Timestamp("2025-05-31", tz="UTC")
LAST_BAR15 = LAST_DAY + pd.Timedelta(hours=23, minutes=45)
SHARPE_MIN = 1.0
DSR_MIN = 0.95
DD_MIN = -0.25
MIN_ENTRIES = 100                                        # contract entries from a flat position in the window
MAJORS = ("BTCUSDT", "ETHUSDT")
COMPARE = ("R9A_oos.csv", "R14A_oos.csv", "R21A_daily.csv", "R22A_daily.csv", "R23A_daily.csv", "R24A_daily.csv",
           "R26A_daily.csv", "R28A_daily.csv", "R29A_daily.csv", "R30A_daily.csv", "R31A_daily.csv")
PAPER = {"source": "Zarattini, Pagani, Barbon (2025), Table 4: top-20 altcoins, long-only, 10 bp, 20% threshold",
         "cagr": 0.18, "volatility": 0.09, "sharpe": 1.57, "max_drawdown": -0.11, "beta": 0.08}
LABEL = ("monthly top 20 USDT perpetuals by 30-day median quote volume (>= 365 daily bars, median |change| >= 0.5%, "
         "BTC and ETH included): long-only mean of nine Donchian models (5..360 days, midline trailing stop), "
         "weight (1/20) x min(0.25/vol90, 2) x ensemble, 1d")


# ------------------------------------------------------------------ data
def candidates() -> list[str]:
    first_perp, _ = R7.listing_dates()
    return [s for s in sorted(first_perp) if s.endswith("USDT") and s not in supply.EXCLUDED]


def _bars15_path(symbol: str):
    return store.parquet_path("futures/um", store.KLINES, symbol, "15m")


def _gaps(k: pd.DataFrame) -> int:
    t = pd.DatetimeIndex(k["open_time"]).normalize()
    if not len(t):
        return 0
    last = min(t.max(), LAST_DAY)
    return int(len(pd.date_range(t.min(), last, freq="D")) - len(set(t[t <= last])))


def daily_bars(symbol: str) -> tuple[pd.DataFrame | None, list, list]:
    """Stored daily bars up to LAST_DAY, with missing days rebuilt from complete 15-minute days. Returns the bars,
    the days added and the source files read."""
    path = store.parquet_path("futures/um", store.KLINES, symbol, "1d")
    try:
        k = store.load_klines(symbol, "1d", start=DATA_START, end=LAST_DAY)
    except FileNotFoundError:
        return None, [], []
    if k.empty:
        return None, [], [path]
    k = k[k["open_time"] <= LAST_DAY].reset_index(drop=True)
    files = [path]
    if _gaps(k) and _bars15_path(symbol).exists():
        b15 = store.load_klines(symbol, "15m", start=pd.Timestamp(k["open_time"].min()), end=LAST_BAR15)
        k, added = DT.fill_missing_days(k, b15, before=LAST_DAY + pd.Timedelta(days=1))
        files.append(_bars15_path(symbol))
        return k, added, files
    return k, [], files


def assemble(fr: dict, funding_for, rf: pd.Series, costs) -> dict:
    """The trial's inputs from daily frames (open, high, low, close, quote_volume, volume: day x contract).
    `funding_for(symbols)` returns the funding rates (time x contract) of the contracts it is given: the members
    of at least one month in the window and BTC."""
    close = fr["close"]
    idx = close.index
    top = DT.membership(close, fr["quote_volume"], fr["volume"])
    members = DT.daily_members(top, idx)
    span = members.loc[FIRST_DECISION:LAST_DAY]
    ever = [c for c in span.columns if bool(span[c].any())]
    load = sorted(set(ever) | ({listings.HEDGE} & set(close.columns)))
    funding = funding_for(load)
    p = SimpleNamespace(open=fr["open"][load], high=fr["high"][load], low=fr["low"][load], close=close[load],
                        quote_volume=fr["quote_volume"][load], funding=funding)
    elig = DT.eligibility(close, fr["quote_volume"], fr["volume"])
    return dict(p=p, top=top, members=members[ever], ever=ever, ensemble=DT.ensemble(close[ever]),
                vol=DT.volatility(close[ever]), eligible_count=elig.loc[DT.month_ends(idx)].sum(axis=1), rf=rf,
                costs=costs, btc=close[listings.HEDGE], missing_funding=[s for s in ever if s not in funding.columns])


def load_r32a() -> dict:
    syms = candidates()
    cols = {c: {} for c in ("open", "high", "low", "close", "quote_volume", "volume")}
    filled, files, remaining_gaps = {}, [], {}
    for s in syms:
        k, added, f = daily_bars(s)
        files += f
        if k is None:
            continue
        if added:
            filled[s] = [str(x.date()) for x in added]
        g = _gaps(k)
        if g:
            remaining_gaps[s] = g
        kk = k.set_index("open_time")
        for c in cols:
            cols[c][s] = kk[c]
    idx = pd.date_range(DATA_START, LAST_DAY, freq="D")
    fr = {c: pd.DataFrame(v).reindex(idx) for c, v in cols.items()}

    def funding_for(symbols):
        out = {}
        for s in symbols:
            try:
                out[s] = store.load_funding(s, end=LAST_BAR15).set_index("funding_time")["rate"]
                files.append(store.parquet_path("futures/um", store.FUNDING, s))
            except FileNotFoundError:
                pass
        return pd.DataFrame(out).sort_index()

    d = assemble(fr, funding_for, R7.rf_daily(idx), R8._costs())
    d.update(candidates=len(syms), with_daily=len(cols["close"]), filled=filled, remaining_gaps=remaining_gaps,
             fingerprint=R7._fp(sorted(set(files))))
    return d


def facts(d: dict) -> dict:
    """Facts checked before the pre-registration: counts of eligible contracts and members, and the days rebuilt
    from 15-minute bars. No signal, weight or return is used."""
    me = d["eligible_count"]
    me = me[(me.index >= FIRST_DECISION - pd.Timedelta(days=120)) & (me.index <= LAST_DAY)]
    first = me[me >= DT.B].index.min()
    top = d["top"].loc[FIRST_DECISION:LAST_DAY]
    months = top.sum()
    by_date = {}
    for s, days in d["filled"].items():
        for x in days:
            by_date[x] = by_date.get(x, 0) + 1
    ever_gaps = {s: g for s, g in d["remaining_gaps"].items() if s in d["ever"]}
    return {"candidates": d["candidates"], "with_daily_bars": d["with_daily"],
            "first_month_end_with_b_eligible": str(first.date()) if pd.notna(first) else None,
            "eligible_by_month_end": {str(k.date()): int(v) for k, v in me.items()},
            "decision_month_ends": int(len(top)), "members_per_month_end_min": int(top.sum(axis=1).min()),
            "distinct_members": int((months > 0).sum()),
            "member_months_top": {k: int(v) for k, v in months.sort_values(ascending=False).head(25).items()},
            "days_rebuilt_from_15m": int(sum(len(v) for v in d["filled"].values())),
            "contracts_with_rebuilt_days": len(d["filled"]),
            "most_rebuilt_days": {s: len(v) for s, v in sorted(d["filled"].items(), key=lambda x: -len(x[1]))[:5]},
            "rebuilt_days_by_date": dict(sorted(by_date.items())),
            "members_with_remaining_gaps": ever_gaps, "missing_funding": d["missing_funding"]}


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


def entries(W: pd.DataFrame, start=FIRST_DECISION, end=LAST_DAY) -> int:
    """Number of times a contract's target goes from zero to a position at a decision in [start, end]."""
    w = W.fillna(0.0)
    new = (w > 0) & (w.shift(1).fillna(0.0) <= 0)
    return int(new.loc[start:end].sum().sum())


def beta_on_btc(r: pd.Series, btc_close: pd.Series) -> float | None:
    """OLS beta of the daily excess return on BTC's close-to-close return of the same day."""
    b = btc_close.pct_change(fill_method=None).reindex(r.index)
    a = pd.concat([r.rename("r"), b.rename("b")], axis=1).dropna()
    v = float(a["b"].var())
    return float(a["r"].cov(a["b"]) / v) if v > 0 else None


def price_split(W: pd.DataFrame, open_: pd.DataFrame, start=START, end=LAST_DAY) -> dict:
    """Approximate gross price P&L (weight decided at close i-1 earns open i -> open i+1) of BTC and ETH versus the
    other contracts, by year, as fractions of equity summed over days."""
    O = open_.reindex(index=W.index, columns=W.columns)
    r = (O.shift(-1) / O - 1.0).fillna(0.0)
    pnl = (W.shift(1).fillna(0.0) * r).loc[start:end]
    maj = [c for c in pnl.columns if c in MAJORS]
    alt = [c for c in pnl.columns if c not in MAJORS]
    out = {}
    for k, cs in (("btc_eth", maj), ("others", alt)):
        s = pnl[cs].sum(axis=1) if cs else pd.Series(0.0, index=pnl.index)
        out[k] = {"total": float(s.sum()), "by_year": {str(y): float(v) for y, v in s.groupby(s.index.year).sum().items()}}
    by_c = pnl.sum().sort_values()
    out["worst_contracts"] = {c: float(v) for c, v in by_c.head(5).items()}
    out["best_contracts"] = {c: float(v) for c, v in by_c.tail(5).items()}
    return out


def checks(out: dict) -> dict:
    """Pre-registered candidate checks of round 32 (all must hold)."""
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


# ------------------------------------------------------------------ run
def build_weights(d: dict) -> pd.DataFrame:
    p = d["p"]
    ever = d["ever"]
    W = DT.weights(p.close[ever], d["members"], d["ensemble"], d["vol"])
    W.loc[(W.index < FIRST_DECISION) | (W.index > LAST_DAY)] = 0.0
    tradable = p.open[ever].notna() & p.close[ever].notna()
    W = W.where(tradable, 0.0)
    return W.reindex(columns=p.close.columns, fill_value=0.0)


def run(d: dict, log: bool = True) -> tuple[dict, pd.Series]:
    """Computes the trial, checks that its report serialises, then logs it (when `log`)."""
    p = d["p"]
    W = build_weights(d)
    traded = [c for c in W.columns if bool((W[c] != 0).any())]
    missing = [c for c in traded if c not in p.funding.columns]
    if missing:
        raise SystemExit(f"R32A: no funding data for {len(missing)} traded contracts, e.g. {missing[:5]}")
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
    n_prog = R22._n_program() + (1 if log else 0)
    arr = r.to_numpy()
    psr = stats.probabilistic_sharpe(arr, 0.0) if len(arr) > 30 else float("nan")
    dsr = stats.deflated_sharpe(arr, n_prog, 1.0 / R5.T_DAYS) if len(arr) > 30 else float("nan")
    dsr_w = stats.deflated_sharpe(arr, n_prog, 1.0 / len(arr)) if len(arr) > 30 else float("nan")
    reg = walkforward.regimes(d["btc"])
    Wd = W.loc[START:LAST_DAY]
    on = (Wd != 0).any(axis=1)
    gross = Wd.abs().sum(axis=1)
    mem = d["members"].loc[START:LAST_DAY]
    ens_m = d["ensemble"].reindex(index=mem.index, columns=mem.columns).where(mem)
    tr = res.trades
    hold = float(tr["bars"].mean()) if tr is not None and len(tr) else None
    out = {"family": FAMILY, "variant": NAME, "market": LABEL, "data": d["fingerprint"], "period": period,
           "measure": "excess over T-bills on margin",
           "costs": {"taker_fee": d["costs"].taker_fee, "slippage_bps": d["costs"].default_slippage_bps},
           "rebalance": f"band {BAND_REL:.0%} of each target notional, entries and exits always trade",
           "facts": facts(d),
           "decisions": {"entries": entries(W), "days_with_positions": float(on.mean()),
                         "contracts_traded": len(traded), "mean_gross_exposure": float(gross.mean()),
                         "max_gross_exposure": float(gross.max()),
                         "mean_positions": float((Wd > 0).sum(axis=1).mean()),
                         "mean_ensemble_of_members": float(np.nanmean(ens_m.to_numpy())),
                         "episodes": int(len(tr)) if tr is not None else 0, "mean_episode_bars": hold},
           "excess": walkforward.summary(r) if len(r) else None,
           "excess_costs_x2": walkforward.summary(r2) if len(r2) else None,
           "by_year": R13.by_year(r) if len(r) else {}, "sharpe_halves": R22.halves(r) if len(r) else [np.nan, np.nan],
           "regimes": R7._regime_ok(walkforward.by_regime(r, reg)) if len(r) else None,
           "psr_vs_0": psr, "dsr_program_null_variance": dsr, "dsr_null_variance_1_over_window": dsr_w,
           "n_trials_program": n_prog,
           "benchmarks_same_window": metrics_window.benchmarks_in_window(period[0], period[1], BENCH_COSTS)
           if len(r) else {},
           "gross_split": R22.gross_split(W, O, F, start=START),
           "price_split": price_split(W, O),
           "beta_on_btc": beta_on_btc(r, d["btc"]) if len(r) else None,
           "paper_reference": PAPER,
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
        if R22._n_program() != n_prog:
            raise SystemExit(f"registry count {R22._n_program()} differs from the {n_prog} used for the DSR")
    return out, r


# ------------------------------------------------------------------ main
def preregistered() -> bool:
    path = RESULTS_DIR.parent / "preregistration.md"
    committed = registry._git("status", "--porcelain", "--", str(path)) == ""
    return committed and "## Runda 32" in path.read_text(encoding="utf-8")


def _done() -> bool:
    return registry.trial_count(FAMILY) > 0


def write_outputs(out: dict, r: pd.Series) -> dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    r.rename(FAMILY).to_csv(RESULTS_DIR / f"{FAMILY}_daily.csv")
    (RESULTS_DIR / f"{FAMILY}.json").write_text(json.dumps(registry._clean(out), indent=1, ensure_ascii=False))
    summ = {"family": FAMILY, "candidate": out["candidate"], "checks": out["checks"], "excess": out["excess"],
            "excess_costs_x2": out["excess_costs_x2"], "psr_vs_0": out["psr_vs_0"],
            "dsr_program_null_variance": out["dsr_program_null_variance"], "n_trials_program": out["n_trials_program"],
            "entries": out["decisions"]["entries"], "candidates": [FAMILY] if out["candidate"] else []}
    (RESULTS_DIR / "R32_summary.json").write_text(json.dumps(registry._clean(summ), indent=1, ensure_ascii=False))
    return summ


def main(argv=None) -> int:
    argv = list(argv or [])
    if argv[:1] == ["report"]:
        print(json.dumps(registry._clean(facts(load_r32a())), indent=1))
        return 0
    if not preregistered():
        raise SystemExit("round 32 is not pre-registered in a committed research/preregistration.md")
    if _done():
        print(FAMILY, "already in the registry: kept, not rerun", flush=True)
        return 0
    t0 = time.time()
    d = load_r32a()
    out, r = run(d)
    summ = write_outputs(out, r)
    registry.log_event("round32_summary", {"candidates": summ["candidates"], "n_trials_program": out["n_trials_program"]})
    print(FAMILY, f"{time.time() - t0:.0f}s", "candidate:", out["candidate"], "excess:", out["excess"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
