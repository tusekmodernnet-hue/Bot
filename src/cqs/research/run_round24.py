"""Round 24 (research/preregistration.md, "Runda 24"): cash-and-carry on the front quarterly future, BTC and ETH.

R24A  Binance: long BTCUSDT / ETHUSDT spot and short the front USDⓈ-M quarterly on the same number of coins while
      the basis locked in by the pair beats the 3M T-bill (`cqs.strategies.cash_carry`). One trial.
Confirmation (pre-registered; logged as an event, not a trial): the same rule on Deribit's BTC and ETH quarterlies
(inverse contracts, P&L treated as linear in USD as in round 6) against Binance spot.
Measured in excess of T-bills on the margin (50% of gross notional, at most the equity) from 2022-01-01 to
2025-05-31, through the engine: next-day open, taker fee 0.05% on every trade, slippage 7 bp on spot (12 bp a
spot trade) and 3 bp on futures. Neither leg pays funding.

Run: python -m cqs.research.run_round24 report   (facts checked before the pre-registration: no prices compared,
                                                    no basis, no returns)
     python -m cqs.research.run_round24          -> research/results/R24A.json, R24A_daily.csv,
                                                    R24A_deribit_daily.csv, R24A_episodes.csv, R24_summary.json
The family is never rerun once in the registry. The runner refuses to start unless the round-24 section of the
pre-registration is committed. The report is checked to serialise before the trial is logged.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from cqs.backtest import engine, metrics
from cqs.backtest.costs import CostModel
from cqs.data import deribit, quarterly, store
from cqs.data.quarterly import Contract
from cqs.research import metrics_window, registry, stats, walkforward
from cqs.research import run_round5 as R5
from cqs.research import run_round7 as R7
from cqs.research import run_round13 as R13
from cqs.research import run_round22 as R22
from cqs.research.run_ext import _name
from cqs.research.run_family import COSTS as BENCH_COSTS
from cqs.research.run_family import RESULTS_DIR
from cqs.strategies import cash_carry as CC

FAMILY = "R24A"
COINS = {"BTC": "BTCUSDT", "ETH": "ETHUSDT"}
PARAMS = dict(min_days=CC.MIN_DAYS, leg=CC.LEG, c_rt=CC.C_RT, c_roll=CC.C_ROLL, spot_side=CC.SPOT_SIDE,
              futures_side=CC.FUTURES_SIDE)
NAME = _name("r24a_cash_carry", dict(min_days=CC.MIN_DAYS))
BARS_FROM = pd.Timestamp("2021-11-01", tz="UTC")
FIRST_DECISION = pd.Timestamp("2021-12-31", tz="UTC")   # its close decides the position held from 2022-01-01
START = pd.Timestamp("2022-01-01", tz="UTC")
LAST_DAY = pd.Timestamp("2025-05-31", tz="UTC")
DERIBIT_DELIVERIES = ("2021-12-01", "2025-09-30")
MIN_ENTRIES = 10
SHARPE_MIN = 1.0
DSR_MIN = 0.95
DD_MIN = -0.25
COMPARE = ("R9A_oos.csv", "R14A_oos.csv", "R21A_daily.csv", "R22A_daily.csv", "R23A_daily.csv")
LABEL = ("BTC+ETH cash-and-carry: long Binance spot, short the front quarterly (>= 7 days to delivery) coin for "
         "coin while the locked basis beats the 3M T-bill after costs; exit when the basis falls below the T-bill, "
         "roll 7 days before delivery, 0.5 of equity per leg and coin, 1d")


def spot_col(base: str) -> str:
    return f"{base}_SPOT"


@dataclass
class Venue:
    name: str
    bars: tuple            # open, high, low, close: daily frames, columns = spot columns + quarterlies
    legs: dict             # base -> list[Contract]
    fingerprint: str
    hourly_gaps: dict      # contract -> days inside its life without the 00:00 or the 23:00 bar

    @property
    def index(self) -> pd.DatetimeIndex:
        return self.bars[3].index


def _frames(daily: dict) -> tuple:
    idx = pd.date_range(BARS_FROM, LAST_DAY, freq="D", tz="UTC")
    return tuple(pd.DataFrame({s: df[f] for s, df in daily.items()}).reindex(idx) for f in ("open", "high", "low",
                                                                                             "close"))


def _gaps(d: pd.DataFrame, c: Contract) -> int:
    """Days strictly inside the contract's life (after its listing day, before its delivery day) without the
    00:00 or the 23:00 hourly bar."""
    inside = d.loc[(d.index > c.listed.floor("D")) & (d.index < c.delivery.floor("D"))]
    return int((inside["open"].isna() | inside["close"].isna()).sum())


def _spot_daily(paths: list) -> dict:
    out = {}
    for base in COINS.values():
        k = store.load_klines(base, "1d", market="spot").set_index("open_time")
        out[spot_col(base)] = k[["open", "high", "low", "close", "volume"]]
        paths.append(store.parquet_path("spot", store.KLINES, base, "1d"))
    return out


def load_binance() -> Venue:
    paths: list = []
    daily = _spot_daily(paths)
    legs, gaps = {}, {}
    for base in COINS.values():
        legs[base] = []
        for sym in quarterly.stored_symbols(base):
            h = quarterly.load_bars(sym)
            if h.empty or (h["volume"] > 0).sum() == 0:
                continue                                   # listed only inside the holdout
            c = Contract(sym, pd.Timestamp(h.loc[h["volume"] > 0, "open_time"].iloc[0]), quarterly.delivery(sym))
            if c.delivery < BARS_FROM:
                continue
            d = CC.daily_from_hourly(h)
            daily[sym] = d
            legs[base].append(c)
            gaps[sym] = _gaps(d, c)
            paths.append(store.parquet_path("futures/um", store.KLINES, sym, "1h"))
    return Venue("binance", _frames(daily), legs, store.data_fingerprint(paths), gaps)


def load_deribit() -> Venue:
    paths: list = []
    daily = _spot_daily(paths)
    legs, gaps = {}, {}
    for coin, base in COINS.items():
        legs[base] = []
        for name in deribit.quarterly_names(coin, *DERIBIT_DELIVERIES):
            try:
                h = deribit.load_candles(name)
            except FileNotFoundError:
                continue
            if h.empty or (h["volume"] > 0).sum() == 0:
                continue
            c = deribit.contract(name)
            d = CC.daily_from_hourly(h)
            daily[name] = d
            legs[base].append(c)
            gaps[name] = _gaps(d, c)
            paths.append(store.parquet_path(deribit.MARKET, store.KLINES, name, "1h"))
    return Venue("deribit", _frames(daily), legs, store.data_fingerprint(paths), gaps)


def costs() -> CostModel:
    return CostModel(taker_fee=CC.TAKER_FEE, default_slippage_bps=CC.FUTURES_SLIPPAGE_BPS,
                     slippage_bps={spot_col(b): CC.SPOT_SLIPPAGE_BPS for b in COINS.values()})


def rf_at_decision(rf: pd.Series, days: pd.DatetimeIndex) -> pd.Series:
    """T-bill yield usable at each decision: the decision of day t is taken at 00:00 of day t + 1. `rf` is the
    daily series of the yield usable on each day (FRED DTB3 with its 1-day delay, `R7.rf_daily`)."""
    at = days + CC.DAY
    x = rf.reindex(rf.index.union(at)).ffill().reindex(at)
    return pd.Series(x.to_numpy(), index=days)


def decision_days(v: Venue) -> pd.DatetimeIndex:
    return v.index[(v.index >= FIRST_DECISION) & (v.index <= LAST_DAY)]


def facts(v: Venue, rf: pd.Series) -> dict:
    """Facts checked before the pre-registration: coverage of the decision days by a priced front contract and by
    spot, contracts used and data gaps. No price is compared with another one (no basis), no return is computed."""
    days = decision_days(v)
    C = v.bars[3]
    out = {"venue": v.name, "decision_days": int(len(days)), "first": str(days[0].date()), "last": str(days[-1].date()),
           "coins": {}}
    for base, cs in v.legs.items():
        fr = CC.front(days, C[[c.symbol for c in cs]], cs)
        has = fr["front"].map(lambda x: isinstance(x, str))
        listed_front = []
        for t in days:
            tau = t + CC.DAY
            ok = [c for c in cs if (c.delivery - tau) / CC.DAY >= CC.MIN_DAYS and c.listed <= tau - CC.WARMUP]
            listed_front.append(bool(ok))
        listed_front = pd.Series(listed_front, index=days)
        used = sorted(set(fr["front"].dropna()), key=lambda s: [c.delivery for c in cs if c.symbol == s][0])
        out["coins"][base] = {
            "contracts_in_store": len(cs),
            "contracts_used_as_front": len(used), "first_front": used[0] if used else None,
            "last_front": used[-1] if used else None,
            "days_with_priced_front": int(has.sum()),
            "days_without_listed_front": int((~listed_front).sum()),
            "days_listed_front_without_price": int((listed_front & ~has).sum()),
            "spot_days_missing": int(C[spot_col(base)].reindex(days).isna().sum()),
            "hourly_gap_days_of_used_contracts": {s: v.hourly_gaps.get(s, 0) for s in used},
        }
    out["rf_missing_days"] = int(rf_at_decision(rf, days).isna().sum())
    return out


# ------------------------------------------------------------------ weights and diagnostics
def build(v: Venue, rf: pd.Series) -> tuple[pd.DataFrame, dict]:
    days = decision_days(v)
    C = v.bars[3]
    rf_dec = rf_at_decision(rf, days)
    parts, plans = [], {}
    for base, cs in v.legs.items():
        cols = [c.symbol for c in cs]
        pl = CC.plan(days, C[spot_col(base)], C[cols], cs, rf_dec)
        parts.append(CC.weights(days, pl, spot_col(base), cols))
        plans[base] = pl
    W = pd.concat(parts, axis=1).reindex(index=v.index, columns=C.columns)
    return W, plans


def check_execution(v: Venue, W: pd.DataFrame) -> None:
    """Every column with a decision must have the next day's open; otherwise one leg would trade alone."""
    O = v.bars[0]
    for i in np.flatnonzero(W.notna().any(axis=1).to_numpy()):
        if i + 1 >= len(O):
            continue                                   # a decision on the last day is never executed
        cols = W.columns[W.iloc[i].notna()]
        missing = [c for c in cols if not np.isfinite(O.iloc[i + 1][c])]
        if missing:
            raise RuntimeError(f"no execution bar after {W.index[i].date()} for {missing}")


def plan_summary(plans: dict) -> dict:
    out = {}
    for base, pl in plans.items():
        m = (pl.index >= START) & (pl.index <= LAST_DAY)
        held = pl["held"].map(lambda x: isinstance(x, str))
        ep = CC.episodes(pl)
        out[base] = {"actions": {a: int((pl["action"] == a).sum()) for a in CC.ACTIONS},
                     "share_of_days_held": float(held[m].mean()),
                     "episodes": int(len(ep)),
                     "mean_basis_at_entry": float(ep["basis_at_entry"].mean()) if len(ep) else None,
                     "mean_rf_at_entry": float(ep["rf_at_entry"].mean()) if len(ep) else None,
                     "mean_episode_days": float(ep["days"].mean()) if len(ep) else None}
    return out


def leg_split(res, v: Venue) -> dict:
    """Gross P&L by leg as a fraction of initial equity (spot legs vs futures legs), from the engine's positions:
    the notional held at the close of day i-1 earns close i-1 -> close i."""
    C = v.bars[3].reindex(columns=res.positions.columns)
    pos = res.positions
    ret = C.pct_change(fill_method=None).fillna(0.0)
    pnl = (pos.shift(1).fillna(0.0) * ret)
    pnl = pnl[(pnl.index >= START) & (pnl.index <= LAST_DAY)]
    spot = [c for c in pnl.columns if c.endswith("_SPOT")]
    fut = [c for c in pnl.columns if c not in spot]
    e0 = res.initial_equity
    return {"spot_legs": float(pnl[spot].sum().sum() / e0), "futures_legs": float(pnl[fut].sum().sum() / e0),
            "costs_paid": float(res.costs_paid / e0)}


def _correlations(r: pd.Series) -> dict:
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
    """Pre-registered candidate checks of round 24 (all must hold)."""
    ex, x2 = out["excess"] or {}, out["excess_costs_x2"] or {}
    reg = out.get("regimes") or {}
    best = max((v["sharpe"] for v in (out.get("benchmarks_same_window") or {}).values()
                if v.get("sharpe") is not None and np.isfinite(v["sharpe"])), default=np.nan)
    sr = ex.get("sharpe")
    ok = R22._ok
    dx = (out.get("deribit_confirmation") or {}).get("excess") or {}
    return {
        "entries_ge_10": out["decisions"]["entries"] >= MIN_ENTRIES,
        "sharpe_ge_1": ok(sr, lambda x: x >= SHARPE_MIN),
        "dsr_ge_0_95": ok(out.get("dsr_program_null_variance"), lambda x: x >= DSR_MIN),
        "both_halves_positive": all(ok(h, lambda x: x > 0) for h in out["sharpe_halves"]),
        "max_dd_within_25pct": ok(ex.get("max_drawdown"), lambda x: x >= DD_MIN),
        "positive_at_costs_x2": ok(x2.get("total_return"), lambda x: x > 0),
        "sharpe_ge_0_bull_bear_range": all(ok((reg.get(k) or {}).get("sharpe"), lambda x: x >= 0)
                                           for k in ("bull", "bear", "range")),
        "beats_benchmarks": ok(sr, lambda x: np.isfinite(best) and x > best),
        "deribit_positive": ok(dx.get("total_return"), lambda x: x > 0),
    }


# ------------------------------------------------------------------ run
def simulate(v: Venue, rf: pd.Series):
    W, plans = build(v, rf)
    check_execution(v, W)
    traded = [c for c in W.columns if bool((W[c].fillna(0.0) != 0).any())]
    W = W[traded] if traded else W.iloc[:, :0]
    bars = tuple(x.reindex(columns=W.columns) for x in v.bars)
    cm = costs()
    res = engine.run(*bars, W, cm, funding=None)
    res2 = engine.run(*bars, W, cm.scaled(2), funding=None)
    r = R13.excess_daily(res, rf).loc[START:LAST_DAY]
    r2 = R13.excess_daily(res2, rf).loc[START:LAST_DAY]
    return W, plans, res, res2, r, r2


def run(d: dict, log: bool = True) -> tuple[dict, pd.Series, pd.Series, pd.DataFrame]:
    """Computes the trial and the Deribit confirmation, checks that the report serialises, then logs both."""
    vb, vd, rf = d["binance"], d["deribit"], d["rf"]
    W, plans, res, res2, r, r2 = simulate(vb, rf)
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
    Wd, plans_d, res_d, res2_d, r_d, r2_d = simulate(vd, rf)
    ps = plan_summary(plans)
    entries = sum(v["actions"]["enter"] for v in ps.values())
    ep = pd.concat([CC.episodes(pl).assign(coin=base) for base, pl in plans.items()], ignore_index=True)
    out = {"family": FAMILY, "variant": NAME, "market": LABEL, "data": vb.fingerprint, "period": period,
           "measure": "excess over T-bills on margin (50% of gross notional, at most the equity)",
           "costs": {"taker_fee": CC.TAKER_FEE, "spot_slippage_bps": CC.SPOT_SLIPPAGE_BPS,
                     "futures_slippage_bps": CC.FUTURES_SLIPPAGE_BPS, "c_rt": CC.C_RT, "c_roll": CC.C_ROLL},
           "facts": {"binance": facts(vb, rf), "deribit": facts(vd, rf)},
           "decisions": {"entries": int(entries), "by_coin": ps, "contracts_traded": len(W.columns)},
           "excess": walkforward.summary(r) if len(r) else None,
           "excess_costs_x2": walkforward.summary(r2) if len(r2) else None,
           "by_year": R13.by_year(r) if len(r) else {}, "sharpe_halves": R22.halves(r) if len(r) else [np.nan, np.nan],
           "regimes": R7._regime_ok(walkforward.by_regime(r, reg)) if len(r) else None,
           "psr_vs_0": psr, "dsr_program_null_variance": dsr, "dsr_null_variance_1_over_window": dsr_w,
           "n_trials_program": n_prog,
           "benchmarks_same_window": metrics_window.benchmarks_in_window(period[0], period[1], BENCH_COSTS)
           if len(r) else {},
           "leg_split": leg_split(res, vb),
           "tbill_mean_window": float(rf.loc[START:LAST_DAY].mean()),
           "engine_metrics": {k: m[k] for k in ("sharpe", "cagr", "max_drawdown", "n_trades", "exposure",
                                                "turnover_per_year", "costs_paid")},
           "correlation": _correlations(r),
           "deribit_confirmation": {
               "data": vd.fingerprint, "excess": walkforward.summary(r_d) if len(r_d) else None,
               "excess_costs_x2": walkforward.summary(r2_d) if len(r2_d) else None,
               "by_year": R13.by_year(r_d) if len(r_d) else {},
               "decisions": plan_summary(plans_d),
               "correlation_with_binance": float(pd.concat([r, r_d], axis=1).dropna().corr().iloc[0, 1])
               if len(r) and len(r_d) else None}}
    out["checks"] = checks(out)
    out["candidate"] = all(out["checks"].values())
    json.dumps(registry._clean(out))                  # must serialise before anything is logged
    if log:
        registry.log_experiment(FAMILY, NAME, PARAMS | {"market": LABEL}, m, vb.fingerprint, period,
                                sharpe_per_period=stats.sharpe_per_period(r.to_numpy()) if len(r) > 2 else None)
        if R22._n_program() != n_prog:
            raise SystemExit(f"registry count {R22._n_program()} differs from the {n_prog} used for the DSR")
        registry.log_event("round24_deribit_confirmation",
                           {"family": FAMILY, "data": vd.fingerprint,
                            "excess": out["deribit_confirmation"]["excess"], "counted_in_n": False})
    return out, r, r_d, ep


# ------------------------------------------------------------------ main
def load() -> dict:
    vb, vd = load_binance(), load_deribit()
    btc = store.load_klines("BTCUSDT", "1d").set_index("open_time")["close"]
    return {"binance": vb, "deribit": vd, "btc": btc, "rf": R7.rf_daily(vb.index)}


def preregistered() -> bool:
    path = RESULTS_DIR.parent / "preregistration.md"
    committed = registry._git("status", "--porcelain", "--", str(path)) == ""
    return committed and "## Runda 24" in path.read_text(encoding="utf-8")


def _done() -> bool:
    return registry.trial_count(FAMILY) > 0


def write_outputs(out: dict, r: pd.Series, r_d: pd.Series, ep: pd.DataFrame) -> dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    r.rename(FAMILY).to_csv(RESULTS_DIR / f"{FAMILY}_daily.csv")
    r_d.rename(f"{FAMILY}_deribit").to_csv(RESULTS_DIR / f"{FAMILY}_deribit_daily.csv")
    ep.to_csv(RESULTS_DIR / f"{FAMILY}_episodes.csv", index=False)
    (RESULTS_DIR / f"{FAMILY}.json").write_text(json.dumps(registry._clean(out), indent=1, ensure_ascii=False))
    summ = {"family": FAMILY, "candidate": out["candidate"], "checks": out["checks"], "excess": out["excess"],
            "excess_costs_x2": out["excess_costs_x2"], "psr_vs_0": out["psr_vs_0"],
            "dsr_program_null_variance": out["dsr_program_null_variance"], "n_trials_program": out["n_trials_program"],
            "entries": out["decisions"]["entries"],
            "deribit_excess": out["deribit_confirmation"]["excess"],
            "candidates": [FAMILY] if out["candidate"] else []}
    (RESULTS_DIR / "R24_summary.json").write_text(json.dumps(registry._clean(summ), indent=1, ensure_ascii=False))
    return summ


def main(argv=None) -> int:
    argv = list(argv or [])
    if argv[:1] == ["report"]:
        vb, vd = load_binance(), load_deribit()
        rf = R7.rf_daily(vb.index)
        print(json.dumps(registry._clean({"binance": facts(vb, rf), "deribit": facts(vd, rf)}), indent=1))
        return 0
    if not preregistered():
        raise SystemExit("round 24 is not pre-registered in a committed research/preregistration.md")
    if _done():
        print(FAMILY, "already in the registry: kept, not rerun", flush=True)
        return 0
    t0 = time.time()
    d = load()
    out, r, r_d, ep = run(d)
    summ = write_outputs(out, r, r_d, ep)
    registry.log_event("round24_summary", {"candidates": summ["candidates"], "n_trials_program": out["n_trials_program"]})
    print(FAMILY, f"{time.time() - t0:.0f}s", "candidate:", out["candidate"], "excess:", out["excess"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
