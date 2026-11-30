"""Round 33 (research/preregistration.md, "Runda 33"): the cross-sectional basis factor of Chi, Hao, Hu and Ran
(Journal of Futures Markets 43(8), 2023) on the Binance COIN-M quarterlies.

R33A  Bases: BTC, ETH and every COIN-M alt base with quarterlies (`quarterly.CM_ALT_BASES`), point in time. At the
      close of day t a base is valid when its front quarterly (round 24's rule with round 28's full-bar option: at
      least 7 days to delivery, listed a day, a full daily bar) traded in the 23:00 hourly bar and its XXXUSDT spot
      has a close. Basis BB = (S - F) / F (the paper's Eq. 1), ranked annualised (x 365 / D; the paper's ranking
      whenever the fronts share one delivery). With n >= 6 valid bases, k = n // 3: long the front contracts of the
      k highest, short the k lowest, 0.5 of equity per side split equally (`cqs.strategies.basis_xs`). Decided at
      the close, executed by the engine at the next open, held to the next decision (daily). One trial.
Measured in excess of T-bills on margin from START to LAST_DAY, through the engine: taker fee 0.05% on every trade,
slippage 15 bp on the alt quarterlies (round 28) and 3 bp on those of BTC and ETH (round 24), relative rebalancing
band 20%. Quarterlies pay no funding. The inverse contracts are treated as linear coin for coin (rounds 6, 24, 28).

Run: python -m cqs.research.run_round33 download (hourly bars of the BTC and ETH COIN-M quarterlies, archive files
                                                   up to 2025-05 only; the alt quarterlies are round 28's)
     python -m cqs.research.run_round33 report   (facts checked before the pre-registration: valid bases per day,
                                                   coverage, liquidity; no price compared with another, no basis,
                                                   no return)
     python -m cqs.research.run_round33          -> research/results/R33A.json, R33A_daily.csv, R33_summary.json
     python -m cqs.research.run_round33 diagnostics -> research/results/R33A_diagnostics.json (after the trial)
The family is never rerun once in the registry. The runner refuses to start unless the round-33 section of the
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
from cqs.research import run_round28 as R28
from cqs.research.run_ext import _name
from cqs.research.run_family import COSTS as BENCH_COSTS
from cqs.research.run_family import RESULTS_DIR
from cqs.strategies import basis_xs as BX
from cqs.strategies import cash_carry as CC

FAMILY = "R33A"
MAJORS = ("BTCUSD", "ETHUSD")
BASES = MAJORS + quarterly.CM_ALT_BASES
LEG = BX.LEG                                  # 0.5 of equity per side
MIN_BASES = BX.MIN_BASES                      # k = n // 3 >= 2
TAKER_FEE = 0.0005
ALT_SLIPPAGE_BPS = 15.0                       # round 28: the thinner COIN-M alt quarterlies (20 bp a trade)
MAJOR_SLIPPAGE_BPS = 3.0                      # round 24: quarterlies of BTC and ETH (8 bp a trade)
BAND_REL = 0.20                               # rounds 30-32
BARS_FROM = pd.Timestamp("2020-07-01", tz="UTC")
FACTS_FROM = pd.Timestamp("2020-08-01", tz="UTC")         # the report's first day (before any COIN-M quarterly)
FIRST_DECISION = pd.Timestamp("2020-11-05", tz="UTC")     # the report: first close with MIN_BASES valid bases
START = FIRST_DECISION + CC.DAY
LAST_DAY = pd.Timestamp("2025-05-31", tz="UTC")
PAPER_END = pd.Timestamp("2021-03-31", tz="UTC")          # the end of the paper's sample (OKEx, from 2017-11-13)
POST_START = PAPER_END + CC.DAY
MIN_DAYS_WITH_LEGS = 730
SHARPE_MIN = 1.0
DSR_MIN = 0.95
DD_MIN = -0.25
PARAMS = dict(min_bases=MIN_BASES, leg=LEG, min_days=CC.MIN_DAYS, fresh_hour=23, band_rel=BAND_REL,
              alt_slippage_bps=ALT_SLIPPAGE_BPS, major_slippage_bps=MAJOR_SLIPPAGE_BPS, bases=list(BASES))
NAME = _name("r33a_basis_xs", dict(min_bases=MIN_BASES))
LABEL = ("Cross-sectional basis on Binance COIN-M quarterlies (BTC, ETH, 12 alts; Chi, Hao, Hu and Ran 2023): "
         "BB = (S - F) / F on the front quarterly (>= 7 days to delivery, traded in the 23:00 bar), terciles of the "
         "valid bases (n >= 6): long the highest BB, short the lowest, +0.5/-0.5 equal weights, daily, 1d")
COMPARE = ("R9A_oos.csv", "R21A_daily.csv", "R24A_daily.csv", "R26A_daily.csv", "R28A_daily.csv", "R31A_daily.csv",
           "R32A_daily.csv")
spot_symbol, spot_col, _hour_traded = R28.spot_symbol, R28.spot_col, R28._hour_traded


# ------------------------------------------------------------------ data
def download() -> dict:
    return quarterly.build_cm(MAJORS)


def _frames(daily: dict) -> tuple:
    idx = pd.date_range(BARS_FROM, LAST_DAY, freq="D", tz="UTC")
    return tuple(pd.DataFrame({s: df[f] for s, df in daily.items()}).reindex(idx) for f in ("open", "high", "low",
                                                                                             "close"))


def load_venue(bases=BASES) -> tuple[R24.Venue, dict]:
    """The venue (daily bars of spot and every quarterly, contracts by base) and the hourly bars of the quarterlies
    (round 28's loader over `bases`)."""
    paths: list = []
    daily, legs, gaps, hourly = {}, {}, {}, {}
    for base in bases:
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
            gaps[sym] = R28._gaps(d, c)
            hourly[sym] = h
            paths.append(store.parquet_path(quarterly.CM, store.KLINES, sym, "1h"))
    return R24.Venue("binance_cm", _frames(daily), legs, store.data_fingerprint(paths), gaps), hourly


def costs(v: R24.Venue) -> CostModel:
    majors = {c.symbol: MAJOR_SLIPPAGE_BPS for b in MAJORS for c in v.legs.get(b, [])}
    return CostModel(taker_fee=TAKER_FEE, default_slippage_bps=ALT_SLIPPAGE_BPS, slippage_bps=majors)


def decision_days(v: R24.Venue, first=None) -> pd.DatetimeIndex:
    first = FIRST_DECISION if first is None else first
    return v.index[(v.index >= first) & (v.index <= LAST_DAY)]


def fresh_flags(hourly: dict) -> dict:
    """Per contract and UTC day: whether its 23:00 hourly bar (the last before the daily close) had trades."""
    return {s: _hour_traded(h, 23) for s, h in hourly.items()}


def contract_cols(v: R24.Venue) -> list[str]:
    return [c.symbol for b in BASES for c in v.legs.get(b, [])]


def panel(v: R24.Venue, hourly: dict, days: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Basis BB, front symbol and days to delivery, day x base (`basis_xs.basis_panel`)."""
    O, C = v.bars[0], v.bars[3]
    cols = contract_cols(v)
    spot = {b: C[spot_col(b)] for b in v.legs}
    contracts = {b: cs for b, cs in v.legs.items() if cs}
    return BX.basis_panel(days, spot, C[cols], O[cols], contracts, fresh_flags(hourly))


# ------------------------------------------------------------------ facts (before the pre-registration)
def facts(v: R24.Venue, hourly: dict, rf: pd.Series, first=FACTS_FROM) -> dict:
    """Facts checked before the pre-registration: listings, the bases valid on each day (a priced front with a full
    bar, traded in the 23:00 bar, and a spot close), the first day with MIN_BASES valid bases, the days whose valid
    fronts do not share one delivery, the valid days whose front had no trade in the next day's 00:00 bar (its open,
    the execution price, is then the last traded price) and the liquidity of the fronts (USD volume). Only the
    presence of prices and volumes is used: no price is compared with another one (no basis), no return is
    computed."""
    days = decision_days(v, first)
    O, C = v.bars[0], v.bars[3]
    fresh = fresh_flags(hourly)
    traded00 = {s: _hour_traded(h, 0) for s, h in hourly.items()}
    out = {"days": int(len(days)), "first": str(days[0].date()), "last": str(days[-1].date()), "bases": {}}
    valid, deliv = {}, {}
    for base in BASES:
        cs = v.legs.get(base, [])
        if not cs:
            out["bases"][base] = {"contracts_in_store": 0}
            continue
        cols = [c.symbol for c in cs]
        fr = CC.front(days, C[cols], cs, q_open=O[cols])
        has = fr["front"].map(lambda x: isinstance(x, str)).astype(bool)
        is_fresh = pd.Series([isinstance(s, str) and bool(fresh[s].get(t, False)) for t, s in fr["front"].items()],
                             index=days)
        spot_ok = C[spot_col(base)].reindex(days).notna()
        ok = has & is_fresh & spot_ok
        valid[base] = ok
        deliv[base] = pd.Series([quarterly.delivery(s) if o else pd.NaT for s, o in zip(fr["front"], ok)],
                                index=days)
        usd = []
        for t, sym in fr["front"][ok].items():
            h = hourly[sym]
            dv = h[(h["open_time"] >= t) & (h["open_time"] < t + CC.DAY)]["volume"].sum()
            usd.append((t, float(dv) * quarterly.cm_contract_usd(sym)))
        u = pd.Series([x for _, x in usd], index=pd.DatetimeIndex([t for t, _ in usd]), dtype=float)
        okd = days[ok.to_numpy()]
        stale_open = [t for t, sym in fr["front"][ok].items()
                      if t + CC.DAY <= LAST_DAY and not bool(traded00[sym].get(t + CC.DAY, False))]
        out["bases"][base] = {
            "contracts_in_store": len(cs), "first_listing": str(min(c.listed for c in cs)),
            "last_delivery": str(max(c.delivery for c in cs)),
            "days_with_priced_front": int(has.sum()),
            "days_front_without_trade_in_23h_bar": int((has & ~is_fresh).sum()),
            "days_spot_missing_when_front": int((has & ~spot_ok).sum()),
            "days_valid": int(ok.sum()),
            "first_valid": str(okd[0].date()) if len(okd) else None,
            "last_valid": str(okd[-1].date()) if len(okd) else None,
            "days_valid_by_year": {str(y): int(g.sum()) for y, g in ok.groupby(days.year)},
            "days_valid_next_00h_bar_without_trades": int(len(stale_open)),
            "days_valid_next_00h_bar_without_trades_by_year": {str(y): int(sum(t.year == y for t in stale_open))
                                                               for y in sorted({t.year for t in stale_open})},
            "front_usd_volume_median_by_year": {str(y): float(g.median()) for y, g in u.groupby(u.index.year)},
        }
    V = pd.DataFrame(valid, index=days).fillna(False).astype(bool)
    n = V.sum(axis=1)
    ge = n >= MIN_BASES
    first_ge = n.index[ge.to_numpy()][0] if ge.any() else None
    after = n.loc[first_ge:] if first_ge is not None else n.iloc[:0]
    Dl = pd.DataFrame(deliv, index=days)
    mixed = Dl.apply(lambda r: r.dropna().nunique() > 1, axis=1)
    out |= {
        "valid_bases_histogram": {int(k): int(x) for k, x in n.value_counts().sort_index().items()},
        "valid_bases_mean_by_year": {str(y): float(g.mean()) for y, g in n.groupby(days.year)},
        "first_day_with_min_bases": str(first_ge.date()) if first_ge is not None else None,
        "days_from_first_with_min_bases": int(len(after)),
        "days_below_min_bases_after_first": int((after < MIN_BASES).sum()),
        "days_below_min_bases_after_first_by_year": {str(y): int((g < MIN_BASES).sum())
                                                     for y, g in after.groupby(after.index.year)},
        "k_histogram_after_first": {int(k): int(x) for k, x in
                                    (after[after >= MIN_BASES] // 3).value_counts().sort_index().items()},
        "days_valid_fronts_with_mixed_deliveries": int(mixed.sum()),
        "days_valid_fronts_with_mixed_deliveries_list": [str(t.date()) for t in days[mixed.to_numpy()]][:20],
        "rf_missing_days": int(R24.rf_at_decision(rf, days).isna().sum()),
    }
    return out


# ------------------------------------------------------------------ weights and diagnostics
def build(v: R24.Venue, hourly: dict) -> tuple[pd.DataFrame, dict]:
    days = decision_days(v)
    bb, fr, D = panel(v, hourly, days)
    ann = BX.annualised(bb, D)
    long_, short = BX.legs(ann)
    cols = contract_cols(v)
    W = BX.weights(long_, short, fr, cols).reindex(index=v.index, columns=cols)
    return W, {"bb": bb, "front": fr, "D": D, "ann": ann, "long": long_, "short": short}


def execution_misses(v: R24.Venue, W: pd.DataFrame) -> list:
    """Non-zero decisions whose contract has no full bar the next day: the engine cannot execute them. Reported,
    never repaired."""
    O, C = v.bars[0].reindex(columns=W.columns), v.bars[3].reindex(columns=W.columns)
    out = []
    for i in np.flatnonzero(W.notna().any(axis=1).to_numpy()):
        if i + 1 >= len(O):
            continue
        row = W.iloc[i]
        out += [(str(W.index[i].date()), c) for c in W.columns[row.notna() & (row != 0)]
                if not (np.isfinite(O.iloc[i + 1][c]) and np.isfinite(C.iloc[i + 1][c]))]
    return out


def rank_ic_series(ann: pd.DataFrame, front: pd.DataFrame, open_: pd.DataFrame) -> pd.Series:
    """Daily Spearman correlation across the valid bases (n >= MIN_BASES) between the annualised basis at the close
    of t and the return of each base's front contract from the open of t + 1 to the open of t + 2 (the day the
    position decided at t is held)."""
    pos = {t: i for i, t in enumerate(open_.index)}
    ics = {}
    for t in ann.index:
        row = ann.loc[t].dropna()
        i = pos.get(t)
        if len(row) < MIN_BASES or i is None or i + 2 >= len(open_.index):
            continue
        ret = {}
        for b in row.index:
            sym = front.at[t, b]
            o1, o2 = open_.iat[i + 1, open_.columns.get_loc(sym)], open_.iat[i + 2, open_.columns.get_loc(sym)]
            if np.isfinite(o1) and np.isfinite(o2) and o1 > 0:
                ret[b] = o2 / o1 - 1.0
        if len(ret) < MIN_BASES:
            continue
        x, y = row[list(ret)], pd.Series(ret)
        ics[t] = float(x.rank().corr(y.rank()))
    return pd.Series(ics, dtype=float).dropna()


def _tstat(z: pd.Series) -> float:
    return float(z.mean() / z.std(ddof=1) * np.sqrt(len(z))) if len(z) > 2 and z.std(ddof=1) > 0 else float("nan")


def rank_ic(ann: pd.DataFrame, front: pd.DataFrame, open_: pd.DataFrame) -> dict:
    """Diagnostic: the daily rank IC (`rank_ic_series`): mean, t-statistic and the number of days, over the window
    and after the paper's sample."""
    s = rank_ic_series(ann, front, open_)
    post = s.loc[POST_START:]
    return {"days": int(len(s)), "mean": float(s.mean()) if len(s) else float("nan"), "t": _tstat(s),
            "mean_after_paper_sample": float(post.mean()) if len(post) else float("nan"),
            "t_after_paper_sample": _tstat(post)}


def _base_of(v: R24.Venue) -> dict:
    return {c.symbol: b for b, cs in v.legs.items() for c in cs}


def splits(res, v: R24.Venue) -> dict:
    """Net P&L (after costs, before T-bills) by side and by base, and costs, as fractions of the initial equity,
    from the engine's own position episodes and fills."""
    base_of = _base_of(v)
    tr, fl = res.trades, res.fills
    e0 = res.initial_equity
    if not len(tr):
        return {"long_net": 0.0, "short_net": 0.0, "by_base": {}, "costs_paid": float(res.costs_paid / e0)}
    by_side = tr.groupby("side")["pnl"].sum()
    pnl = tr.groupby(tr["asset"].map(base_of))["pnl"].sum()
    cost = fl.groupby(fl["asset"].map(base_of))["cost"].sum() if len(fl) else pd.Series(dtype=float)
    return {"long_net": float(by_side.get("long", 0.0) / e0), "short_net": float(by_side.get("short", 0.0) / e0),
            "by_base": {b: {"net": float(pnl.get(b, 0.0) / e0), "costs": float(cost.get(b, 0.0) / e0)}
                        for b in BASES},
            "costs_paid": float(res.costs_paid / e0)}


def leg_days(p: dict) -> dict:
    """Days each base was long or short, and the days with legs, from START's decision on."""
    lo, sh = p["long"], p["short"]
    has = lo.any(axis=1) & sh.any(axis=1)
    n = p["ann"].notna().sum(axis=1)
    return {"days_with_legs": int(has.sum()), "days_with_legs_by_year": {str(y): int(g.sum()) for y, g in
                                                                         has.groupby(has.index.year)},
            "valid_bases_mean": float(n.mean()), "k_mean": float((n[has] // 3).mean()) if has.any() else None,
            "by_base": {b: {"long_days": int(lo[b].sum()), "short_days": int(sh[b].sum())} for b in lo.columns}}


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
    """Pre-registered candidate checks of round 33 (all must hold)."""
    ex, x2 = out["excess"] or {}, out["excess_costs_x2"] or {}
    reg = out.get("regimes") or {}
    best = max((v["sharpe"] for v in (out.get("benchmarks_same_window") or {}).values()
                if v.get("sharpe") is not None and np.isfinite(v["sharpe"])), default=np.nan)
    sr = ex.get("sharpe")
    ok = R22._ok
    return {
        "days_with_legs_ge_730": out["decisions"]["days_with_legs"] >= MIN_DAYS_WITH_LEGS,
        "sharpe_ge_1": ok(sr, lambda x: x >= SHARPE_MIN),
        "dsr_ge_0_95": ok(out.get("dsr_program_null_variance"), lambda x: x >= DSR_MIN),
        "both_halves_positive": all(ok(h, lambda x: x > 0) for h in out["sharpe_halves"]),
        "max_dd_within_25pct": ok(ex.get("max_drawdown"), lambda x: x >= DD_MIN),
        "positive_at_costs_x2": ok(x2.get("total_return"), lambda x: x > 0),
        "sharpe_ge_0_bull_bear_range": all(ok((reg.get(k) or {}).get("sharpe"), lambda x: x >= 0)
                                           for k in ("bull", "bear", "range")),
        "beats_benchmarks": ok(sr, lambda x: np.isfinite(best) and x > best),
        "positive_after_paper_sample": ok((out.get("after_paper_sample") or {}).get("sharpe"), lambda x: x > 0),
    }


def diagnostics(d: dict) -> dict:
    """Post-run diagnostics of the logged trial (not a trial): the excess at zero and at the trial's costs by year,
    turnover and costs by year (as multiples and fractions of the year's mean equity), the daily rank IC by year and
    the share of leg members that stay in their leg the next day."""
    v, hourly, rf = d["venue"], d["hourly"], d["rf"]
    W, p, res, r = simulate(v, hourly, rf)
    r0 = simulate(v, hourly, rf, cost_mult=0.0)[3]
    fl = res.fills[res.fills["time"] >= START]
    yrs = pd.DatetimeIndex(fl["time"]).year
    eq = res.equity.loc[START:LAST_DAY]
    eq_mean, ndays = eq.groupby(eq.index.year).mean(), eq.groupby(eq.index.year).size()
    turn = fl["notional"].abs().groupby(yrs).sum()
    cost = fl["cost"].groupby(yrs).sum()
    ic = rank_ic_series(p["ann"], p["front"], v.bars[0])
    stay = {}
    for side in ("long", "short"):
        X = p[side]
        prev = X.shift(1, fill_value=False)
        stay[side] = float((X & prev).to_numpy().sum() / max(int(prev.to_numpy().sum()), 1))
    return {"family": FAMILY, "note": "post-run diagnostics, not a trial",
            "excess_zero_costs_by_year": R13.by_year(r0), "excess_by_year": R13.by_year(r),
            "turnover_x_mean_equity_annualised_by_year": {str(y): float(turn[y] / eq_mean[y] * 365 / ndays[y])
                                                          for y in turn.index},
            "costs_share_of_mean_equity_by_year": {str(y): float(cost[y] / eq_mean[y]) for y in cost.index},
            "rank_ic_by_year": {str(y): {"mean": float(g.mean()), "t": _tstat(g), "days": int(len(g))}
                                for y, g in ic.groupby(ic.index.year)},
            "share_of_leg_members_kept_next_day": stay}


# ------------------------------------------------------------------ run
def simulate(v: R24.Venue, hourly: dict, rf: pd.Series, cost_mult: float = 1.0):
    W, p = build(v, hourly)
    traded = [c for c in W.columns if bool((W[c].fillna(0.0) != 0).any())]
    W = W[traded] if traded else W.iloc[:, :0]
    bars = tuple(x.reindex(columns=W.columns) for x in v.bars)
    cm = costs(v) if cost_mult == 1.0 else costs(v).scaled(cost_mult)
    res = engine.run(*bars, W, cm, funding=None, rebalance_band_rel=BAND_REL)
    r = R13.excess_daily(res, rf).loc[START:LAST_DAY]
    return W, p, res, r


def run(d: dict, log: bool = True) -> tuple[dict, pd.Series]:
    """Computes the trial, checks that the report serialises, then logs it."""
    v, hourly, rf = d["venue"], d["hourly"], d["rf"]
    W, p, res, r = simulate(v, hourly, rf)
    r2 = simulate(v, hourly, rf, cost_mult=2.0)[3]
    r0 = simulate(v, hourly, rf, cost_mult=0.0)[3]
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
    post, overlap = r.loc[POST_START:LAST_DAY], r.loc[START:PAPER_END]
    gross = (res.positions.abs().sum(axis=1) / res.equity).loc[START:LAST_DAY]
    out = {"family": FAMILY, "variant": NAME, "market": LABEL, "data": v.fingerprint, "period": period,
           "measure": "excess over T-bills on margin (50% of gross notional, at most the equity)",
           "costs": {"taker_fee": TAKER_FEE, "alt_slippage_bps": ALT_SLIPPAGE_BPS,
                     "major_slippage_bps": MAJOR_SLIPPAGE_BPS, "rebalance": f"band {BAND_REL:.0%} of each target"},
           "facts": facts(v, hourly, rf),
           "decisions": leg_days(p) | {"contracts_traded": len(W.columns),
                                       "execution_misses": execution_misses(v, W),
                                       "forced_exits": int((res.fills["reason"] == "forced_exit").sum())
                                       if len(res.fills) else 0},
           "excess": walkforward.summary(r) if len(r) else None,
           "excess_costs_x2": walkforward.summary(r2) if len(r2) else None,
           "excess_zero_costs": walkforward.summary(r0) if len(r0) else None,
           "by_year": R13.by_year(r) if len(r) else {}, "sharpe_halves": R22.halves(r) if len(r) else [np.nan, np.nan],
           "regimes": R7._regime_ok(walkforward.by_regime(r, reg)) if len(r) else None,
           "after_paper_sample": walkforward.summary(post) if len(post) else None,
           "paper_sample_overlap": walkforward.summary(overlap) if len(overlap) else None,
           "psr_vs_0": psr, "dsr_program_null_variance": dsr, "dsr_null_variance_1_over_window": dsr_w,
           "n_trials_program": n_prog,
           "benchmarks_same_window": metrics_window.benchmarks_in_window(period[0], period[1], BENCH_COSTS)
           if len(r) else {},
           "splits": splits(res, v),
           "rank_ic": rank_ic(p["ann"], p["front"], v.bars[0]),
           "tbill_mean_window": float(rf.loc[START:LAST_DAY].mean()),
           "engine_metrics": {k: m[k] for k in ("sharpe", "cagr", "max_drawdown", "n_trades", "exposure",
                                                "turnover_per_year", "costs_paid")},
           "gross_exposure": {"mean": float(gross.mean()), "max": float(gross.max())},
           "correlation": _correlations(r)}
    out["checks"] = checks(out)
    out["candidate"] = all(out["checks"].values())
    json.dumps(registry._clean(out))                  # must serialise before anything is logged
    if log:
        registry.log_experiment(FAMILY, NAME, PARAMS | {"market": LABEL}, m, v.fingerprint, period,
                                sharpe_per_period=stats.sharpe_per_period(arr) if len(arr) > 2 else None)
        if R22._n_program() != n_prog:
            raise SystemExit(f"registry count {R22._n_program()} differs from the {n_prog} used for the DSR")
    return out, r


# ------------------------------------------------------------------ main
def load() -> dict:
    v, hourly = load_venue()
    btc = store.load_klines("BTCUSDT", "1d").set_index("open_time")["close"]
    return {"venue": v, "hourly": hourly, "btc": btc, "rf": R7.rf_daily(v.index)}


def preregistered() -> bool:
    path = RESULTS_DIR.parent / "preregistration.md"
    committed = registry._git("status", "--porcelain", "--", str(path)) == ""
    return committed and "## Runda 33" in path.read_text(encoding="utf-8")


def _done() -> bool:
    return registry.trial_count(FAMILY) > 0


def write_outputs(out: dict, r: pd.Series) -> dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    r.rename(FAMILY).to_csv(RESULTS_DIR / f"{FAMILY}_daily.csv")
    (RESULTS_DIR / f"{FAMILY}.json").write_text(json.dumps(registry._clean(out), indent=1, ensure_ascii=False))
    summ = {"family": FAMILY, "candidate": out["candidate"], "checks": out["checks"], "excess": out["excess"],
            "excess_costs_x2": out["excess_costs_x2"], "excess_zero_costs": out["excess_zero_costs"],
            "after_paper_sample": out["after_paper_sample"], "psr_vs_0": out["psr_vs_0"],
            "dsr_program_null_variance": out["dsr_program_null_variance"], "n_trials_program": out["n_trials_program"],
            "days_with_legs": out["decisions"]["days_with_legs"], "rank_ic": out["rank_ic"],
            "candidates": [FAMILY] if out["candidate"] else []}
    (RESULTS_DIR / "R33_summary.json").write_text(json.dumps(registry._clean(summ), indent=1, ensure_ascii=False))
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
        raise SystemExit("round 33 is not pre-registered in a committed research/preregistration.md")
    if _done():
        print(FAMILY, "already in the registry: kept, not rerun", flush=True)
        return 0
    t0 = time.time()
    d = load()
    out, r = run(d)
    summ = write_outputs(out, r)
    registry.log_event("round33_summary", {"candidates": summ["candidates"], "n_trials_program": out["n_trials_program"]})
    print(FAMILY, f"{time.time() - t0:.0f}s", "candidate:", out["candidate"], "excess:", out["excess"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
