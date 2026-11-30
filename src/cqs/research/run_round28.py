"""Round 28 (research/preregistration.md, "Runda 28"): round 24's cash-and-carry rule on the Binance COIN-M
quarterlies of the altcoins.

R28A  Every Binance COIN-M base with quarterly contracts except BTC and ETH (`quarterly.CM_ALT_BASES`: BNB, XRP,
      ADA, LINK, BCH, DOT, LTC, SOL, EOS, ETC, FIL, TRX), point in time: a coin can trade while one of its
      quarterlies is listed. Per coin: long XXXUSDT spot and short the front COIN-M quarterly on the same number of
      coins while the basis locked in by the pair beats the 3M T-bill after costs. R24A's rule
      (`cqs.strategies.cash_carry`: front contract, entry, roll 7 days before delivery, exit below the T-bill) is
      unchanged; only the size (LEG of equity per coin and leg) and the costs of the thinner alt contracts differ,
      and the entry and roll thresholds are those costs, as in round 24. Round 28's option of the rule
      (`CC.plan(spot_open=, q_open=)`) closes a position whose spot or contract has no full daily bar, e.g. a
      contract delisted before delivery (EOS, ETC, TRX 210326 stopped trading on 2021-01-12). One trial.
Measured in excess of T-bills on the margin (50% of gross notional, at most the equity) from START to LAST_DAY,
through the engine: next-day open, taker fee 0.05% on every trade, slippage SPOT_SLIPPAGE_BPS on spot and
FUTURES_SLIPPAGE_BPS on the quarterlies. Neither leg pays funding. The inverse contracts are treated as linear in USD
coin for coin (as Deribit's in rounds 6 and 24).

Run: python -m cqs.research.run_round28 download (hourly bars of the COIN-M alt quarterlies, archive files up to
                                                   2025-05 only)
     python -m cqs.research.run_round28 report   (facts checked before the pre-registration: listings, coverage,
                                                   liquidity; no price compared with another, no basis, no return)
     python -m cqs.research.run_round28          -> research/results/R28A.json, R28A_daily.csv, R28A_episodes.csv,
                                                    R28_summary.json
     python -m cqs.research.run_round28 diagnostics -> research/results/R28A_diagnostics.json (after the trial)
The family is never rerun once in the registry. The runner refuses to start unless the round-28 section of the
pre-registration is committed. The report is checked to serialise before the trial is logged.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from cqs.backtest import engine, metrics
from cqs.backtest.costs import CostModel
from cqs.data import quarterly, store
from cqs.data.quarterly import Contract
from cqs.research import metrics_window, registry, stats, walkforward
from cqs.research import run_round5 as R5
from cqs.research import run_round7 as R7
from cqs.research import run_round13 as R13
from cqs.research import run_round22 as R22
from cqs.research import run_round24 as R24
from cqs.research.run_ext import _name
from cqs.research.run_family import COSTS as BENCH_COSTS
from cqs.research.run_family import RESULTS_DIR
from cqs.strategies import cash_carry as CC

FAMILY = "R28A"
BASES = quarterly.CM_ALT_BASES
LEG = 0.08                           # of equity per coin and leg: at most 11 coins were listed at once (0.88 x)
TAKER_FEE = 0.0005
SPOT_SLIPPAGE_BPS = 7.0              # round 24: 12 bp a spot trade
FUTURES_SLIPPAGE_BPS = 15.0          # thinner COIN-M alt quarterlies: 20 bp a trade (round 24: 8 bp)
SPOT_SIDE = TAKER_FEE + SPOT_SLIPPAGE_BPS / 1e4           # 0.0012
FUTURES_SIDE = TAKER_FEE + FUTURES_SLIPPAGE_BPS / 1e4     # 0.0020
C_RT = 2 * (SPOT_SIDE + FUTURES_SIDE)                     # 0.0064: both legs in and out
C_ROLL = 2 * FUTURES_SIDE                                 # 0.0040: one futures leg in and out
BARS_FROM = pd.Timestamp("2020-07-01", tz="UTC")
FIRST_DECISION = pd.Timestamp("2020-08-31", tz="UTC")     # its close decides the position held from START
START = pd.Timestamp("2020-09-01", tz="UTC")
LAST_DAY = pd.Timestamp("2025-05-31", tz="UTC")
SUB_START = pd.Timestamp("2022-01-01", tz="UTC")          # round 24's window, for one of the checks
MIN_ENTRIES = 20
SHARPE_MIN = 1.0
DSR_MIN = 0.95
DD_MIN = -0.25
PARAMS = dict(min_days=CC.MIN_DAYS, leg=LEG, c_rt=C_RT, c_roll=C_ROLL, spot_side=SPOT_SIDE,
              futures_side=FUTURES_SIDE, bases=list(BASES))
NAME = _name("r28a_alt_cash_carry", dict(leg=LEG))
LABEL = ("Altcoin cash-and-carry on Binance COIN-M quarterlies (12 bases, BTC and ETH excluded): long spot, short "
         "the front quarterly (>= 7 days to delivery) coin for coin while the locked basis beats the 3M T-bill after "
         "costs; exit when the basis falls below the T-bill, roll 7 days before delivery, 0.08 of equity per leg and "
         "coin, 1d")
COMPARE = ("R9A_oos.csv", "R21A_daily.csv", "R24A_daily.csv", "R26A_daily.csv")
ACTIONS = CC.ACTIONS + ("exit_missing",)


def spot_symbol(base: str) -> str:
    return base + "T"                                     # ADAUSD -> ADAUSDT


def spot_col(base: str) -> str:
    return f"{spot_symbol(base)}_SPOT"


# ------------------------------------------------------------------ data
def download() -> dict:
    return quarterly.build_cm(BASES)


def _frames(daily: dict) -> tuple:
    idx = pd.date_range(BARS_FROM, LAST_DAY, freq="D", tz="UTC")
    return tuple(pd.DataFrame({s: df[f] for s, df in daily.items()}).reindex(idx) for f in ("open", "high", "low",
                                                                                             "close"))


def _gaps(d: pd.DataFrame, c: Contract) -> list[str]:
    """Days strictly inside the contract's life (after its listing day, before its delivery day, up to LAST_DAY)
    without a full daily bar, counting days without any hourly bar (round 24's count saw only days with some bar)."""
    days = pd.date_range(c.listed.floor("D") + CC.DAY, min(c.delivery.floor("D") - CC.DAY, LAST_DAY), freq="D")
    x = d.reindex(days)
    return [str(t.date()) for t in days[(x["open"].isna() | x["close"].isna()).to_numpy()]]


def load_venue() -> tuple[R24.Venue, dict]:
    """The venue (daily bars of spot and every quarterly, legs by base) and the hourly bars of the quarterlies."""
    paths: list = []
    daily, legs, gaps, hourly = {}, {}, {}, {}
    for base in BASES:
        k = store.load_klines(spot_symbol(base), "1d", market="spot").set_index("open_time")
        daily[spot_col(base)] = k[["open", "high", "low", "close", "volume"]]
        paths.append(store.parquet_path("spot", store.KLINES, spot_symbol(base), "1d"))
        legs[base] = []
        for sym in quarterly.stored_symbols(base, market=quarterly.CM):
            h = quarterly.load_bars(sym, market=quarterly.CM)
            if h.empty or (h["volume"] > 0).sum() == 0:
                continue
            c = Contract(sym, pd.Timestamp(h.loc[h["volume"] > 0, "open_time"].iloc[0]), quarterly.delivery(sym))
            if c.delivery < BARS_FROM:
                continue
            d = CC.daily_from_hourly(h)
            daily[sym] = d
            legs[base].append(c)
            gaps[sym] = _gaps(d, c)
            hourly[sym] = h
            paths.append(store.parquet_path(quarterly.CM, store.KLINES, sym, "1h"))
    return R24.Venue("binance_cm", _frames(daily), legs, store.data_fingerprint(paths), gaps), hourly


def costs() -> CostModel:
    return CostModel(taker_fee=TAKER_FEE, default_slippage_bps=FUTURES_SLIPPAGE_BPS,
                     slippage_bps={spot_col(b): SPOT_SLIPPAGE_BPS for b in BASES})


def decision_days(v: R24.Venue) -> pd.DatetimeIndex:
    return v.index[(v.index >= FIRST_DECISION) & (v.index <= LAST_DAY)]


def _hour_traded(h: pd.DataFrame, hour: int) -> pd.Series:
    """Per UTC day: whether the bar of `hour` had trades (False when the bar is missing)."""
    t = pd.DatetimeIndex(h["open_time"])
    x = h.assign(day=t.floor("D"))[t.hour == hour].set_index("day")["volume"] > 0
    return x[~x.index.duplicated()]


def facts(v: R24.Venue, hourly: dict, rf: pd.Series) -> dict:
    """Facts checked before the pre-registration: listings, coverage of the decision days by a priced front and by
    spot, data gaps and the liquidity of the front contracts (USD volume, hours without trades). No price is
    compared with another one (no basis), no return is computed."""
    days = decision_days(v)
    O, C = v.bars[0], v.bars[3]
    out = {"decision_days": int(len(days)), "first": str(days[0].date()), "last": str(days[-1].date()),
           "coins": {}}
    for base, cs in v.legs.items():
        if not cs:
            out["coins"][base] = {"contracts_in_store": 0}
            continue
        cols = [c.symbol for c in cs]
        fr = CC.front(days, C[cols], cs, q_open=O[cols])
        has = fr["front"].map(lambda x: isinstance(x, str))
        listed_front = pd.Series([any((c.delivery - (t + CC.DAY)) / CC.DAY >= CC.MIN_DAYS
                                      and c.listed <= t + CC.DAY - CC.WARMUP for c in cs) for t in days], index=days)
        used = sorted(set(fr["front"].dropna()), key=lambda s: quarterly.delivery(s))
        usd, no23, no00 = [], [], []
        for t, sym in fr["front"].dropna().items():
            h = hourly[sym]
            dv = h[(h["open_time"] >= t) & (h["open_time"] < t + CC.DAY)]["volume"].sum()
            usd.append((t, float(dv) * quarterly.cm_contract_usd(sym)))
            no23.append(not bool(_hour_traded(h, 23).get(t, False)))
            no00.append(not bool(_hour_traded(h, 0).get(t + CC.DAY, False)))
        u = pd.Series(dict(usd), dtype=float)
        out["coins"][base] = {
            "contracts_in_store": len(cs), "first_listing": str(min(c.listed for c in cs)),
            "last_delivery": str(max(c.delivery for c in cs)),
            "contracts_used_as_front": len(used), "first_front": used[0] if used else None,
            "last_front": used[-1] if used else None,
            "days_with_priced_front": int(has.sum()),
            "days_without_listed_front": int((~listed_front).sum()),
            "days_listed_front_without_price": int((listed_front & ~has).sum()),
            "spot_days_missing_when_front": int((C[spot_col(base)].reindex(days)[has].isna()
                                                 | O[spot_col(base)].reindex(days)[has].isna()).sum()),
            "days_without_full_bar_in_life_of_used_contracts": {
                s: {"days": len(g), "first": g[0], "last": g[-1]} for s in used for g in [v.hourly_gaps.get(s) or []]
                if g},
            "contracts_ending_before_delivery": {c.symbol: str(hourly[c.symbol]["open_time"].iloc[-1])
                                                 for c in cs if c.symbol in hourly and len(hourly[c.symbol])
                                                 and hourly[c.symbol]["open_time"].iloc[-1]
                                                 < min(c.delivery, LAST_DAY + CC.DAY) - CC.DAY},
            "front_usd_volume_median_by_year": {str(y): float(g.median()) for y, g in u.groupby(u.index.year)},
            "share_front_days_23h_bar_without_trades": float(np.mean(no23)) if no23 else None,
            "share_front_days_next_00h_bar_without_trades": float(np.mean(no00)) if no00 else None,
            "_has": has.astype(int),
        }
    n_front = sum((out["coins"][b].pop("_has") for b in v.legs if "_has" in out["coins"][b]),
                  pd.Series(0, index=days))
    out["coins_with_a_priced_front_mean_by_year"] = {str(y): float(g.mean()) for y, g in n_front.groupby(days.year)}
    out["coins_with_a_priced_front_max"] = int(n_front.max())
    out["rf_missing_days"] = int(R24.rf_at_decision(rf, days).isna().sum())
    return out


# ------------------------------------------------------------------ weights and diagnostics
def build(v: R24.Venue, rf: pd.Series) -> tuple[pd.DataFrame, dict]:
    days = decision_days(v)
    C = v.bars[3]
    rf_dec = R24.rf_at_decision(rf, days)
    parts, plans = [], {}
    for base, cs in v.legs.items():
        if not cs:
            continue
        cols = [c.symbol for c in cs]
        pl = CC.plan(days, C[spot_col(base)], C[cols], cs, rf_dec, c_rt=C_RT, c_roll=C_ROLL,
                     spot_open=v.bars[0][spot_col(base)], q_open=v.bars[0][cols])
        parts.append(CC.weights(days, pl, spot_col(base), cols, leg=LEG))
        plans[base] = pl
    W = pd.concat(parts, axis=1).reindex(index=v.index, columns=C.columns)
    return W, plans


def execution_misses(v: R24.Venue, W: pd.DataFrame) -> list:
    """Non-zero decisions whose column has no full bar (open and close) the next day: the engine cannot execute them
    (that leg stays flat) and the rule closes the other leg at the next decision ("exit_missing"). Reported, never
    repaired. (R28A.json was written with a version that checked only the next open; see `diagnostics`.)"""
    O, C = v.bars[0], v.bars[3]
    out = []
    for i in np.flatnonzero(W.notna().any(axis=1).to_numpy()):
        if i + 1 >= len(O):
            continue
        row = W.iloc[i]
        out += [(str(W.index[i].date()), c) for c in W.columns[row.notna() & (row != 0)]
                if not (np.isfinite(O.iloc[i + 1][c]) and np.isfinite(C.iloc[i + 1][c]))]
    return out


def diagnostics(d: dict) -> dict:
    """Post-run diagnostics of the logged trial (not a trial): legs the engine could not execute and the net P&L of
    the other leg's position held alone (engine episode, after costs, as a fraction of the initial equity)."""
    v, rf = d["venue"], d["rf"]
    W, plans, res, r, cm = simulate(v, rf)
    base_of = _base_of(v)
    tr = res.trades
    out = []
    for day, col in execution_misses(v, W):
        t_exec = pd.Timestamp(day, tz="UTC") + CC.DAY
        other = [c for c in W.columns if base_of.get(c) == base_of.get(col) and c != col]
        alone = tr[tr["asset"].isin(other) & (tr["entry_time"] == t_exec)]
        out.append({"decision_day": day, "leg_not_executed": col,
                    "other_leg": alone[["asset", "entry_time", "exit_time", "pnl"]].astype(str).to_dict("records"),
                    "other_leg_net_pnl": float(alone["pnl"].sum() / res.initial_equity)})
    return {"family": FAMILY, "note": "post-run diagnostics, not a trial", "unexecuted_legs": out,
            "unexecuted_legs_net_pnl": float(sum(x["other_leg_net_pnl"] for x in out))}


def plan_summary(plans: dict) -> dict:
    out = {}
    for base, pl in plans.items():
        m = (pl.index >= START) & (pl.index <= LAST_DAY)
        held = pl["held"].map(lambda x: isinstance(x, str))
        ep = CC.episodes(pl)
        out[base] = {"actions": {a: int((pl["action"] == a).sum()) for a in ACTIONS},
                     "share_of_days_held": float(held[m].mean()),
                     "episodes": int(len(ep)),
                     "mean_basis_at_entry": float(ep["basis_at_entry"].mean()) if len(ep) else None,
                     "mean_rf_at_entry": float(ep["rf_at_entry"].mean()) if len(ep) else None,
                     "mean_episode_days": float(ep["days"].mean()) if len(ep) else None}
    return out


def _base_of(v: R24.Venue) -> dict:
    out = {}
    for base, cs in v.legs.items():
        out[spot_col(base)] = base
        out |= {c.symbol: base for c in cs}
    return out


def coin_split(res, v: R24.Venue) -> dict:
    """Net P&L (after costs, before T-bills) and costs by coin and by leg, as fractions of the initial equity, from
    the engine's own position episodes and fills."""
    base_of = _base_of(v)
    tr, fl = res.trades, res.fills
    e0 = res.initial_equity
    pnl = tr.groupby(tr["asset"].map(base_of))["pnl"].sum() if len(tr) else pd.Series(dtype=float)
    cost = fl.groupby(fl["asset"].map(base_of))["cost"].sum() if len(fl) else pd.Series(dtype=float)
    spot = tr["asset"].str.endswith("_SPOT") if len(tr) else pd.Series(dtype=bool)
    return {"by_coin": {b: {"net": float(pnl.get(b, 0.0) / e0), "costs": float(cost.get(b, 0.0) / e0)}
                        for b in v.legs},
            "spot_legs_net": float(tr.loc[spot, "pnl"].sum() / e0) if len(tr) else 0.0,
            "futures_legs_net": float(tr.loc[~spot, "pnl"].sum() / e0) if len(tr) else 0.0,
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
    """Pre-registered candidate checks of round 28 (all must hold)."""
    ex, x2 = out["excess"] or {}, out["excess_costs_x2"] or {}
    reg = out.get("regimes") or {}
    best = max((v["sharpe"] for v in (out.get("benchmarks_same_window") or {}).values()
                if v.get("sharpe") is not None and np.isfinite(v["sharpe"])), default=np.nan)
    sr = ex.get("sharpe")
    ok = R22._ok
    traded = [v for v in out["decisions"]["contribution_by_coin"].values() if v["entries"] > 0]
    return {
        "entries_ge_20": out["decisions"]["entries"] >= MIN_ENTRIES,
        "sharpe_ge_1": ok(sr, lambda x: x >= SHARPE_MIN),
        "dsr_ge_0_95": ok(out.get("dsr_program_null_variance"), lambda x: x >= DSR_MIN),
        "both_halves_positive": all(ok(h, lambda x: x > 0) for h in out["sharpe_halves"]),
        "max_dd_within_25pct": ok(ex.get("max_drawdown"), lambda x: x >= DD_MIN),
        "positive_at_costs_x2": ok(x2.get("total_return"), lambda x: x > 0),
        "sharpe_ge_0_bull_bear_range": all(ok((reg.get(k) or {}).get("sharpe"), lambda x: x >= 0)
                                           for k in ("bull", "bear", "range")),
        "beats_benchmarks": ok(sr, lambda x: np.isfinite(best) and x > best),
        "most_coins_positive": bool(traded) and sum(v["net"] > 0 for v in traded) > len(traded) / 2,
        "positive_2022_2025": ok((out.get("sub_window_2022_2025") or {}).get("sharpe"), lambda x: x > 0),
    }


# ------------------------------------------------------------------ run
def simulate(v: R24.Venue, rf: pd.Series, cost_mult: float = 1.0):
    W, plans = build(v, rf)
    traded = [c for c in W.columns if bool((W[c].fillna(0.0) != 0).any())]
    W = W[traded] if traded else W.iloc[:, :0]
    bars = tuple(x.reindex(columns=W.columns) for x in v.bars)
    cm = costs() if cost_mult == 1.0 else costs().scaled(cost_mult)
    res = engine.run(*bars, W, cm, funding=None)
    r = R13.excess_daily(res, rf).loc[START:LAST_DAY]
    return W, plans, res, r, cm


def run(d: dict, log: bool = True) -> tuple[dict, pd.Series, pd.DataFrame]:
    """Computes the trial, checks that the report serialises, then logs it."""
    v, rf = d["venue"], d["rf"]
    W, plans, res, r, cm = simulate(v, rf)
    _, _, _, r2, _ = simulate(v, rf, cost_mult=2.0)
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
    ps = plan_summary(plans)
    entries = sum(x["actions"]["enter"] for x in ps.values())
    ep = pd.concat([CC.episodes(pl).assign(coin=base) for base, pl in plans.items()], ignore_index=True) \
        if plans else pd.DataFrame()
    split = coin_split(res, v)
    contrib = {b: {"entries": ps.get(b, {}).get("actions", {}).get("enter", 0),
                   "net": split["by_coin"].get(b, {}).get("net", 0.0),
                   "costs": split["by_coin"].get(b, {}).get("costs", 0.0)} for b in BASES}
    sub = r.loc[SUB_START:LAST_DAY]
    out = {"family": FAMILY, "variant": NAME, "market": LABEL, "data": v.fingerprint, "period": period,
           "measure": "excess over T-bills on margin (50% of gross notional, at most the equity)",
           "costs": {"taker_fee": TAKER_FEE, "spot_slippage_bps": SPOT_SLIPPAGE_BPS,
                     "futures_slippage_bps": FUTURES_SLIPPAGE_BPS, "c_rt": C_RT, "c_roll": C_ROLL},
           "facts": facts(v, d["hourly"], rf),
           "decisions": {"entries": int(entries), "by_coin": ps, "contracts_traded": len(W.columns),
                         "contribution_by_coin": contrib, "execution_misses": execution_misses(v, W),
                         "forced_exits": int((res.fills["reason"] == "forced_exit").sum()) if len(res.fills) else 0},
           "excess": walkforward.summary(r) if len(r) else None,
           "excess_costs_x2": walkforward.summary(r2) if len(r2) else None,
           "by_year": R13.by_year(r) if len(r) else {}, "sharpe_halves": R22.halves(r) if len(r) else [np.nan, np.nan],
           "regimes": R7._regime_ok(walkforward.by_regime(r, reg)) if len(r) else None,
           "sub_window_2022_2025": walkforward.summary(sub) if len(sub) else None,
           "psr_vs_0": psr, "dsr_program_null_variance": dsr, "dsr_null_variance_1_over_window": dsr_w,
           "n_trials_program": n_prog,
           "benchmarks_same_window": metrics_window.benchmarks_in_window(period[0], period[1], BENCH_COSTS)
           if len(r) else {},
           "leg_split": {k: split[k] for k in ("spot_legs_net", "futures_legs_net", "costs_paid")},
           "tbill_mean_window": float(rf.loc[START:LAST_DAY].mean()),
           "engine_metrics": {k: m[k] for k in ("sharpe", "cagr", "max_drawdown", "n_trades", "exposure",
                                                "turnover_per_year", "costs_paid")},
           "gross_exposure": {"mean": float((res.positions.abs().sum(axis=1) / res.equity).loc[START:LAST_DAY].mean()),
                              "max": float((res.positions.abs().sum(axis=1) / res.equity).loc[START:LAST_DAY].max())},
           "correlation": _correlations(r)}
    out["checks"] = checks(out)
    out["candidate"] = all(out["checks"].values())
    json.dumps(registry._clean(out))                  # must serialise before anything is logged
    if log:
        registry.log_experiment(FAMILY, NAME, PARAMS | {"market": LABEL}, m, v.fingerprint, period,
                                sharpe_per_period=stats.sharpe_per_period(arr) if len(arr) > 2 else None)
        if R22._n_program() != n_prog:
            raise SystemExit(f"registry count {R22._n_program()} differs from the {n_prog} used for the DSR")
    return out, r, ep


# ------------------------------------------------------------------ main
def load() -> dict:
    v, hourly = load_venue()
    btc = store.load_klines("BTCUSDT", "1d").set_index("open_time")["close"]
    return {"venue": v, "hourly": hourly, "btc": btc, "rf": R7.rf_daily(v.index)}


def preregistered() -> bool:
    path = RESULTS_DIR.parent / "preregistration.md"
    committed = registry._git("status", "--porcelain", "--", str(path)) == ""
    return committed and "## Runda 28" in path.read_text(encoding="utf-8")


def _done() -> bool:
    return registry.trial_count(FAMILY) > 0


def write_outputs(out: dict, r: pd.Series, ep: pd.DataFrame) -> dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    r.rename(FAMILY).to_csv(RESULTS_DIR / f"{FAMILY}_daily.csv")
    ep.to_csv(RESULTS_DIR / f"{FAMILY}_episodes.csv", index=False)
    (RESULTS_DIR / f"{FAMILY}.json").write_text(json.dumps(registry._clean(out), indent=1, ensure_ascii=False))
    summ = {"family": FAMILY, "candidate": out["candidate"], "checks": out["checks"], "excess": out["excess"],
            "excess_costs_x2": out["excess_costs_x2"], "psr_vs_0": out["psr_vs_0"],
            "dsr_program_null_variance": out["dsr_program_null_variance"], "n_trials_program": out["n_trials_program"],
            "entries": out["decisions"]["entries"], "sub_window_2022_2025": out["sub_window_2022_2025"],
            "candidates": [FAMILY] if out["candidate"] else []}
    (RESULTS_DIR / "R28_summary.json").write_text(json.dumps(registry._clean(summ), indent=1, ensure_ascii=False))
    return summ


def main(argv=None) -> int:
    argv = list(argv or [])
    if argv[:1] == ["download"]:
        res = download()
        print(json.dumps({k: (str(p) if p else None) for k, p in res.items()}, indent=1))
        return 0
    if argv[:1] == ["diagnostics"]:
        if not _done():
            raise SystemExit("diagnostics run only after the trial is logged")
        res = diagnostics(load())
        (RESULTS_DIR / f"{FAMILY}_diagnostics.json").write_text(json.dumps(registry._clean(res), indent=1))
        print(json.dumps(registry._clean(res), indent=1))
        return 0
    if argv[:1] == ["report"]:
        v, hourly = load_venue()
        print(json.dumps(registry._clean(facts(v, hourly, R7.rf_daily(v.index))), indent=1))
        return 0
    if not preregistered():
        raise SystemExit("round 28 is not pre-registered in a committed research/preregistration.md")
    if _done():
        print(FAMILY, "already in the registry: kept, not rerun", flush=True)
        return 0
    t0 = time.time()
    d = load()
    out, r, ep = run(d)
    summ = write_outputs(out, r, ep)
    registry.log_event("round28_summary", {"candidates": summ["candidates"], "n_trials_program": out["n_trials_program"]})
    print(FAMILY, f"{time.time() - t0:.0f}s", "candidate:", out["candidate"], "excess:", out["excess"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
