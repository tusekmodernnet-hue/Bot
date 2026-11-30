"""Round 27 (research/preregistration.md, "Runda 27"): the variance risk premium of Deribit monthly options, sold as a
delta-hedged straddle.

R27A  BTC and ETH: every Friday at 08:00 UTC sell the at-the-money straddle of the monthly option that expires at
      least 21 days later, hold it to expiry and hedge its delta every day at 08:00 with the Deribit perpetual
      (`cqs.strategies.hedged_straddle`). 0.05 of equity in underlying notional per coin, leg and weekly sale; each
      leg fills one tick off the opening trade of its first traded hour from 08:00 to 19:59 (hourly candles), fees
      and delivery fees as on Deribit. One trial.
Window: entries 2020-01-03 to 2025-05-09, expiries to 2025-05-30 (the last monthly expiry before the holdout). Daily
returns from START to LAST_DAY, in excess of T-bills on the capital tied (50% of the gross underlying notional of the
open straddles).

Run: python -m cqs.research.run_round27 download   (minute candles at each sale, hourly candles of every chosen
                                                    option to its expiry; into their own datasets)
     python -m cqs.research.run_round27 report     (facts checked before the pre-registration: coverage in the
                                                    first hour and in 12 hours, strikes, tenors, fill hours, hourly
                                                    trades and implied volatility at the sale; no delivery price is
                                                    compared with a strike and no return is computed)
     python -m cqs.research.run_round27            -> research/results/R27A.json, R27A_daily.csv, R27A_path.csv,
                                                    R27A_straddles.csv, R27_summary.json
The family is never rerun once in the registry. The runner refuses to start unless the round-27 section of the
pre-registration is committed. The report is checked to serialise before the trial is logged.
"""

from __future__ import annotations

import json
import sys
import threading
import time

import numpy as np
import pandas as pd

from cqs.data import deribit, store
from cqs.data import deribit_options as DO
from cqs.research import metrics_window, registry, stats, walkforward
from cqs.research import run_round5 as R5
from cqs.research import run_round7 as R7
from cqs.research import run_round13 as R13
from cqs.research import run_round22 as R22
from cqs.research.run_ext import _name
from cqs.research.run_family import COSTS as BENCH_COSTS
from cqs.research.run_family import RESULTS_DIR
from cqs.strategies import hedged_straddle as HS
from cqs.strategies import short_straddle as SS

FAMILY = "R27A"
DATASET_DELIVERY = "delivery_prices_from_2020"  # round 26's daily delivery prices, 2020-01-03 to 2025-05-31
FIRST_ENTRY = "2020-01-03"
LAST_ENTRY = "2025-05-09"                       # its expiry, 2025-05-30, is the last monthly one before the holdout
START = pd.Timestamp(FIRST_ENTRY, tz="UTC")
LAST_DAY = pd.Timestamp("2025-05-30", tz="UTC")
MIN_STRADDLES = 300
SHARPE_MIN = 1.0
DSR_MIN = 0.95
DD_MIN = -0.25
PARAMS = dict(leg=HS.LEG, ticks=SS.TICKS, fee_rate=SS.FEE_RATE, fee_cap=SS.FEE_CAP, delivery_fee=HS.DELIVERY_FEE,
              delivery_cap=HS.DELIVERY_CAP, margin=SS.MARGIN, grid=DO.GRID_MONTHLY, search_steps=DO.STEPS_MONTHLY,
              min_tenor_days=DO.MIN_TENOR_DAYS, fill_hours=HS.FILL_HOURS,
              hedge="daily 08:00, Black-Scholes delta at each leg's latest implied volatility, Deribit perpetual",
              hedge_taker_fee=HS.HEDGE_COST.taker_fee, hedge_slippage_bps=HS.HEDGE_COST.default_slippage_bps)
NAME = _name("r27a_hedged_monthly_straddle", dict(leg=HS.LEG))
LABEL = ("BTC+ETH Deribit monthly options, 2020-2025: every Friday at 08:00 UTC sell the straddle of the monthly "
         "expiry at least 21 days ahead at the listed strike nearest to the perpetual, 0.05 of equity in underlying "
         "notional per coin, leg and sale, held to the delivery price; delta hedged daily at 08:00 with the "
         "perpetual; each leg fills one tick off the opening trade of its first traded hour from 08:00 to 19:59")


def days() -> pd.DatetimeIndex:
    return pd.date_range(START, LAST_DAY, freq="D", tz="UTC")


def entry_days() -> pd.DatetimeIndex:
    return pd.date_range(FIRST_ENTRY, LAST_ENTRY, freq="W-FRI", tz="UTC")


# ------------------------------------------------------------------ data
def download(coins=DO.COINS) -> None:
    s_dec = {c: DO.decision_prices(c) for c in coins}          # loaded before the threads start
    threads = [threading.Thread(target=lambda c=c: print(
        DO.build_monthly(c, FIRST_ENTRY, LAST_ENTRY, s_dec=s_dec[c]), flush=True)) for c in coins]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def load() -> dict:
    """rows: the sales with the round-27 fills (first traded hour within 12 hours); rows_1h: the same sales with the
    minute fills of 08:00-08:59 kept by `build_monthly` (facts only)."""
    rows, rows_1h, hours, perp, funding, delivery = {}, {}, {}, {}, {}, {}
    paths = []
    for c in DO.COINS:
        df = DO.load_monthly(c)
        rows_1h[c] = df[(df["day"] >= START) & (df["day"] <= pd.Timestamp(LAST_ENTRY, tz="UTC"))].set_index("day")
        hours[c] = DO.load_hours(c)
        k = deribit.load_candles(f"{c}-PERPETUAL").set_index("open_time")[["open", "close"]].astype(float)
        perp[c] = k
        rows[c] = HS.fills_from_hours(rows_1h[c], hours[c], k["open"], c)
        f = deribit.load_funding(f"{c}-PERPETUAL")
        funding[c] = pd.Series(f["rate"].to_numpy(dtype=float), index=pd.DatetimeIndex(f["funding_time"]))
        dl = DO.load_delivery(c, dataset=DATASET_DELIVERY)
        delivery[c] = dl[dl.index <= LAST_DAY + pd.Timedelta(hours=DO.EXPIRY_HOUR)]
        paths += [store.parquet_path(DO.MARKET, DO.DATASET_MONTHLY, c),
                  store.parquet_path(DO.MARKET, DO.DATASET_HOURS, c),
                  store.parquet_path(DO.MARKET, DATASET_DELIVERY, DO.INDEX[c]),
                  store.parquet_path(deribit.MARKET, store.KLINES, f"{c}-PERPETUAL", "1h"),
                  store.parquet_path(deribit.MARKET, store.FUNDING, f"{c}-PERPETUAL")]
    btc = store.load_klines("BTCUSDT", "1d").set_index("open_time")["close"]
    return {"rows": rows, "rows_1h": rows_1h, "hours": hours, "perp": perp, "funding": funding, "delivery": delivery,
            "rf": R7.rf_daily(days()), "btc": btc, "fingerprint": store.data_fingerprint(paths)}


def _leg_iv(row, cp: str) -> float:
    leg = "call" if cp == "C" else "put"
    s = float(row[f"s_{leg}"])
    return HS.implied_vol(float(row[f"{leg}_price"]) * s, s, float(row["strike"]),
                          HS.years(pd.Timestamp(row[f"{leg}_minute"]), pd.Timestamp(row["expiry"])), cp)


def hourly_coverage(coin: str, rows: pd.DataFrame, hours: pd.DataFrame) -> dict:
    """For the straddles that would be sold: the share of their daily 08:00 marks at which each leg traded in the 24
    hours before (otherwise the mark keeps the leg's previous volatility)."""
    traded = hours[hours["volume"] > 0]
    ends = {n: (pd.DatetimeIndex(g["open_time"]).as_unit("ns") + HS.HOUR).asi8 for n, g in traded.groupby("instrument")}
    hit = tot = 0
    for d, row in rows.iterrows():
        if not SS.traded(row):
            continue
        t0, expiry = d + pd.Timedelta(hours=DO.EXPIRY_HOUR), pd.Timestamp(row["expiry"])
        marks = pd.date_range(t0 + HS.DAY, expiry - HS.DAY, freq="D")
        for cp in HS.LEGS:
            e = ends.get(DO.option_name(coin, expiry, int(row["strike"]), cp), np.array([]))
            for m in marks:
                tot += 1
                m_ns = m.as_unit("ns").value
                lo = np.searchsorted(e, m_ns - HS.DAY.value, side="right")
                hi = np.searchsorted(e, m_ns, side="right")
                hit += int(hi > lo)
    return {"marks": tot, "share_with_trade_in_24h": hit / tot if tot else None}


ROUND_STRIKES = {"BTC": 1000, "ETH": 100}       # the strikes that trade most (facts only)


def _traded(df: pd.DataFrame) -> pd.Series:
    return df.apply(SS.traded, axis=1).astype(bool) if len(df) else pd.Series(dtype=bool)


def facts(d: dict) -> dict:
    """Facts checked before the pre-registration: sales possible by year with the 12-hour fills and with the first
    hour only, strike roundness, tenors, strike distance, fill hours, hourly trades over the straddles' lives, price
    levels and implied volatility at the sale. No delivery price is compared with a strike, no return is computed."""
    out = {"entry_days": int(len(entry_days())), "fill_hours": HS.FILL_HOURS, "coins": {}}
    first_hour = d.get("rows_1h") or d["rows"]
    for c, df in d["rows"].items():
        ok, ok1 = _traded(df), _traded(first_hour[c])
        listed = df["listed"].astype(bool)
        mon = (df["strike"] / df["s_dec"] - 1.0).abs()
        t0 = df.index + pd.Timedelta(hours=DO.EXPIRY_HOUR)
        lag = pd.concat([(df["call_minute"] - t0).dt.total_seconds() / 3600,
                         (df["put_minute"] - t0).dt.total_seconds() / 3600]).dropna()
        rnd = listed & ((df["strike"] % ROUND_STRIKES[c]) == 0)
        frac = (df["call_price"] + df["put_price"])[ok]
        iv = pd.Series([np.nanmean([_leg_iv(r, "C"), _leg_iv(r, "P")]) for _, r in df[ok].iterrows()],
                       index=df.index[ok], dtype=float)
        yr = df.index.year
        out["coins"][c] = {
            "rows": int(len(df)), "listed": int(listed.sum()), "both_legs_traded": int(ok.sum()),
            "share_traded": float(ok.mean()) if len(df) else None,
            "both_legs_traded_first_hour_only": int(ok1.sum()),
            "traded_by_year": {str(y): int(v) for y, v in ok.groupby(yr).sum().items()},
            "rows_by_year": {str(y): int(v) for y, v in ok.groupby(yr).size().items()},
            "call_only_traded": int((df["call_minute"].notna() & df["put_minute"].isna()).sum()),
            "put_only_traded": int((df["call_minute"].isna() & df["put_minute"].notna()).sum()),
            "round_strikes": {"multiple_of": ROUND_STRIKES[c], "share_of_listed": float(rnd[listed].mean()),
                              "share_traded_round": float(ok[rnd].mean()) if rnd.any() else None,
                              "share_traded_other": float(ok[listed & ~rnd].mean()) if (listed & ~rnd).any()
                              else None},
            "tenor_days": {"min": float(df["tenor_days"].min()), "median": float(df["tenor_days"].median()),
                           "max": float(df["tenor_days"].max())},
            "probes": {str(k): int(v) for k, v in df["probes"].value_counts().sort_index().items()},
            "strike_distance_median": float(mon[listed].median()) if listed.any() else None,
            "strike_distance_p90": float(mon[listed].quantile(0.9)) if listed.any() else None,
            "fill_hour_after_08": {"median": float(lag.median()) if len(lag) else None,
                                   "p90": float(lag.quantile(0.9)) if len(lag) else None,
                                   "share_first_hour": float((lag < 1).mean()) if len(lag) else None},
            "straddle_price_coin_median_by_year": {str(y): float(v) for y, v in
                                                   frac.groupby(frac.index.year).median().items()},
            "implied_vol_at_sale_median_by_year": {str(y): float(v) for y, v in
                                                   iv.groupby(iv.index.year).median().items()},
            "hourly_marks": hourly_coverage(c, df, d["hours"][c]),
        }
    need = sorted({pd.Timestamp(e) for df in d["rows"].values() for e in df["expiry"]})
    out["expiries"] = len(need)
    out["delivery_missing"] = {c: int(sum(1 for e in need if e not in s.index)) for c, s in d["delivery"].items()}
    out["rf_missing_days"] = int(d["rf"].reindex(days()).isna().sum())
    t = days() + pd.Timedelta(hours=DO.EXPIRY_HOUR)
    out["perp_bars_missing"] = {c: int((~t.isin(p.index)).sum() + (~(t - HS.HOUR).isin(p.index)).sum())
                                for c, p in d["perp"].items()}
    out["funding_hours"] = {c: int(((f.index > t[0]) & (f.index <= t[-1])).sum()) for c, f in d["funding"].items()}
    return out


# ------------------------------------------------------------------ run
def simulate(d: dict, ticks: int = SS.TICKS, fee_mult: float = 1.0, coins=None, hedge: bool = True,
             cost=HS.HEDGE_COST) -> tuple[pd.DataFrame, list]:
    cs = list(coins or DO.COINS)
    return HS.simulate({c: d["rows"][c] for c in cs}, {c: d["hours"][c] for c in cs}, {c: d["perp"][c] for c in cs},
                       {c: d["funding"][c] for c in cs}, {c: d["delivery"][c] for c in cs}, d["rf"], days(),
                       ticks=ticks, fee_mult=fee_mult, cost=cost, hedge=hedge)


def realized_vol(perp: pd.DataFrame, a: pd.Timestamp, b: pd.Timestamp) -> float:
    """Annualised close-to-close volatility of the perpetual's 08:00 prices (07:00 hourly closes) from a to b."""
    x = perp["close"]
    x = x[(x.index >= a - HS.HOUR) & (x.index <= b - HS.HOUR) & (x.index.hour == DO.EXPIRY_HOUR - 1)]
    r = np.log(x).diff().dropna()
    return float(np.sqrt(365.0 * (r ** 2).mean())) if len(r) else np.nan


def diagnostics(d: dict, path: pd.DataFrame, closed: list) -> dict:
    """Post-test diagnostics (not checks): payoff against premium, implied against realized volatility, the P&L by
    source, years, the worst straddles and days, and the same sales without the hedge."""
    st = pd.DataFrame(closed)
    out = {"coins": {}}
    for c in DO.COINS:
        s = st[st["coin"] == c].copy()
        s["rv"] = [realized_vol(d["perp"][c], a, b) for a, b in zip(s["entry"], s["expiry"])]
        s["payoff_over_premium"] = s["payoff"] / s["premium"]
        parts = {k: float(path[f"{c}_{k}"].sum()) for k in ("option_pnl", "hedge_pnl", "funding", "hedge_cost",
                                                            "entry_cost", "delivery_fee")}
        out["coins"][c] = {
            "straddles": int(len(s)), "contribution_sum": float(path[f"{c}_contrib"].sum()),
            "pnl_parts_over_equity": parts,
            "payoff_over_premium": float(s["payoff"].sum() / s["premium"].sum()) if len(s) else None,
            "iv_entry_mean": float(s["iv_entry"].mean()) if len(s) else None,
            "rv_over_life_mean": float(s["rv"].mean()) if len(s) else None,
            "share_iv_above_rv": float((s["iv_entry"] > s["rv"]).mean()) if len(s) else None,
            "by_year": {str(y): {"straddles": int(len(g)), "iv_entry_mean": float(g["iv_entry"].mean()),
                                 "rv_mean": float(g["rv"].mean()),
                                 "contribution": float(path.loc[path.index.year == y, f"{c}_contrib"].sum())}
                        for y, g in s.groupby(s["expiry"].dt.year)},
            "worst_straddles": [{"entry": str(r["entry"].date()), "expiry": str(r["expiry"].date()),
                                 "iv_entry": float(r["iv_entry"]), "rv": float(r["rv"]),
                                 "pnl_option_plus_hedge_over_notional":
                                     float((r["pnl_option"] + r["pnl_hedge"]) / (r["n"] * r["s_entry"]))}
                                for _, r in s.assign(tot=(s["pnl_option"] + s["pnl_hedge"]) / (s["n"] * s["s_entry"]))
                                .nsmallest(5, "tot").iterrows()],
        }
    x = path["excess"]
    out["worst_days"] = {str(k.date()): float(v) for k, v in x.nsmallest(10).items()}
    out["best_days"] = {str(k.date()): float(v) for k, v in x.nlargest(10).items()}
    out["share_days_positive"] = float((x > 0).mean())
    out["skew"] = float(x.skew())
    out["excess_kurtosis"] = float(x.kurt())
    unhedged, _ = simulate(d, hedge=False)
    out["same_sales_unhedged"] = walkforward.summary(unhedged["excess"])
    out["correlation_with_leads"] = lead_correlations(x)
    return out


LEADS = {"R9A": "R9A_oos.csv", "R21A": "R21A_daily.csv", "R24A": "R24A_daily.csv"}


def lead_correlations(x: pd.Series) -> dict:
    """Correlation of the daily excess returns with the earlier leads on their common days (they start in 2022)."""
    out = {}
    for name, f in LEADS.items():
        p = RESULTS_DIR / f
        if not p.exists():
            continue
        y = pd.read_csv(p, index_col=0).iloc[:, 0]
        y.index = pd.to_datetime(y.index, utc=True).floor("D")
        j = pd.concat([x.rename("a"), y.rename("b")], axis=1, join="inner").dropna()
        out[name] = {"days": int(len(j)), "corr": float(j["a"].corr(j["b"])) if len(j) > 30 else None}
    return out


def verdict(sharpe, straddles: int, candidate: bool) -> str:
    if straddles < MIN_STRADDLES:
        return "too_few_straddles"
    if sharpe is None or not np.isfinite(sharpe) or sharpe <= 0:
        return "negative"
    return "candidate" if candidate else "positive_no_candidate"


def checks(out: dict) -> dict:
    """Pre-registered candidate checks of round 27 (all must hold)."""
    ex, x2 = out["excess"] or {}, out["excess_costs_x2"] or {}
    reg = out.get("regimes") or {}
    best = max((v["sharpe"] for v in (out.get("benchmarks_same_window") or {}).values()
                if v.get("sharpe") is not None and np.isfinite(v["sharpe"])), default=np.nan)
    sr = ex.get("sharpe")
    ok = R22._ok
    return {
        "straddles_ge_300": out["decisions"]["straddles"] >= MIN_STRADDLES,
        "sharpe_ge_1": ok(sr, lambda x: x >= SHARPE_MIN),
        "dsr_ge_0_95": ok(out.get("dsr_program_null_variance"), lambda x: x >= DSR_MIN),
        "both_halves_positive": all(ok(h, lambda x: x > 0) for h in out["sharpe_halves"]),
        "max_dd_within_25pct": ok(ex.get("max_drawdown"), lambda x: x >= DD_MIN),
        "positive_at_costs_x2": ok(x2.get("total_return"), lambda x: x > 0),
        "sharpe_ge_0_bull_bear_range": all(ok((reg.get(k) or {}).get("sharpe"), lambda x: x >= 0)
                                           for k in ("bull", "bear", "range")),
        "beats_benchmarks": ok(sr, lambda x: np.isfinite(best) and x > best),
        "both_coins_positive": all(ok(v, lambda x: x > 0) for v in out["decisions"]["contribution_by_coin"].values()),
    }


def run(d: dict, log: bool = True) -> tuple[dict, pd.Series, pd.DataFrame, list]:
    """Computes the trial, checks that the report serialises, then logs it (when `log`)."""
    path, closed = simulate(d)
    path2, _ = simulate(d, ticks=2 * SS.TICKS, fee_mult=2.0, cost=HS.HEDGE_COST.scaled(2.0))
    r, r2 = path["excess"], path2["excess"]
    raw = path["ret"]
    eq = (1 + raw).cumprod()
    straddles = int(sum(path[f"{c}_sold"].sum() for c in DO.COINS))
    m = {"sharpe": walkforward.ann_sharpe(raw), "cagr": float(eq.iloc[-1] ** (365 / len(raw)) - 1),
         "max_drawdown": float((eq / eq.cummax() - 1).min()), "n_trades": 2 * straddles,
         "exposure": float((path["tied"] > 0).mean()), "sharpe_excess": walkforward.ann_sharpe(r),
         "total_excess_return": float((1 + r).prod() - 1)}
    period = (str(r.index[0].date()), str(r.index[-1].date()))
    n_prog = R22._n_program() + (1 if log else 0)
    arr = r.to_numpy()
    psr = stats.probabilistic_sharpe(arr, 0.0)
    dsr = stats.deflated_sharpe(arr, n_prog, 1.0 / R5.T_DAYS)
    dsr_w = stats.deflated_sharpe(arr, n_prog, 1.0 / len(arr))
    reg = walkforward.regimes(d["btc"])
    per_coin = {c: walkforward.summary(simulate(d, coins=[c])[0]["excess"]) for c in DO.COINS}
    ex, ex2 = walkforward.summary(r), walkforward.summary(r2)
    out = {"family": FAMILY, "variant": NAME, "market": LABEL, "data": d["fingerprint"], "period": period,
           "measure": "excess over T-bills on the capital tied (50% of the gross underlying notional of the open "
                      "straddles, at most the equity)",
           "costs": {"ticks": SS.TICKS, "fee_rate": SS.FEE_RATE, "fee_cap": SS.FEE_CAP,
                     "delivery_fee": HS.DELIVERY_FEE, "delivery_cap": HS.DELIVERY_CAP,
                     "hedge_taker_fee": HS.HEDGE_COST.taker_fee,
                     "hedge_slippage_bps": HS.HEDGE_COST.default_slippage_bps},
           "facts": facts(d),
           "decisions": {"straddles": straddles,
                         "by_coin": {c: int(path[f"{c}_sold"].sum()) for c in DO.COINS},
                         "contribution_by_coin": {c: float(path[f"{c}_contrib"].sum()) for c in DO.COINS},
                         "open_straddles_mean": {c: float(path[f"{c}_open"].mean()) for c in DO.COINS}},
           "excess": ex, "excess_costs_x2": ex2,
           "by_year": R13.by_year(r), "sharpe_halves": R22.halves(r),
           "regimes": R7._regime_ok(walkforward.by_regime(r, reg)),
           "psr_vs_0": psr, "dsr_program_null_variance": dsr, "dsr_null_variance_1_over_window": dsr_w,
           "n_trials_program": n_prog,
           "benchmarks_same_window": metrics_window.benchmarks_in_window(period[0], period[1], BENCH_COSTS),
           "single_coin_runs": per_coin,
           "tbill_mean_window": float(d["rf"].mean()),
           "raw_return_metrics": m,
           "diagnostics": diagnostics(d, path, closed)}
    out["checks"] = checks(out)
    out["candidate"] = all(out["checks"].values())
    out["verdict"] = verdict(ex.get("sharpe"), straddles, out["candidate"])
    json.dumps(registry._clean(out))                  # must serialise before anything is logged
    if log:
        registry.log_experiment(FAMILY, NAME, PARAMS | {"market": LABEL}, m, d["fingerprint"], period,
                                sharpe_per_period=stats.sharpe_per_period(arr))
        if R22._n_program() != n_prog:
            raise SystemExit(f"registry count {R22._n_program()} differs from the {n_prog} used for the DSR")
    return out, r, path, closed


# ------------------------------------------------------------------ main
def preregistered() -> bool:
    p = RESULTS_DIR.parent / "preregistration.md"
    committed = registry._git("status", "--porcelain", "--", str(p)) == ""
    return committed and "## Runda 27" in p.read_text(encoding="utf-8")


def _done() -> bool:
    return registry.trial_count(FAMILY) > 0


def write_outputs(out: dict, r: pd.Series, path: pd.DataFrame, closed: list) -> dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    r.rename(FAMILY).to_csv(RESULTS_DIR / f"{FAMILY}_daily.csv")
    path.to_csv(RESULTS_DIR / f"{FAMILY}_path.csv")
    pd.DataFrame(closed).to_csv(RESULTS_DIR / f"{FAMILY}_straddles.csv", index=False)
    (RESULTS_DIR / f"{FAMILY}.json").write_text(json.dumps(registry._clean(out), indent=1, ensure_ascii=False))
    summ = {"family": FAMILY, "verdict": out["verdict"], "candidate": out["candidate"], "checks": out["checks"],
            "excess": out["excess"], "excess_costs_x2": out["excess_costs_x2"], "psr_vs_0": out["psr_vs_0"],
            "dsr_program_null_variance": out["dsr_program_null_variance"], "n_trials_program": out["n_trials_program"],
            "straddles": out["decisions"]["straddles"], "candidates": [FAMILY] if out["candidate"] else []}
    (RESULTS_DIR / "R27_summary.json").write_text(json.dumps(registry._clean(summ), indent=1, ensure_ascii=False))
    return summ


def main(argv=None) -> int:
    argv = list(argv or [])
    if argv[:1] == ["download"]:
        download(argv[1].split(",") if len(argv) > 1 else DO.COINS)
        return 0
    if argv[:1] == ["report"]:
        print(json.dumps(registry._clean(facts(load())), indent=1))
        return 0
    if not preregistered():
        raise SystemExit("round 27 is not pre-registered in a committed research/preregistration.md")
    if _done():
        print(FAMILY, "already in the registry: kept, not rerun", flush=True)
        return 0
    t0 = time.time()
    d = load()
    out, r, path, closed = run(d)
    summ = write_outputs(out, r, path, closed)
    registry.log_event("round27_summary", {"verdict": out["verdict"], "candidates": summ["candidates"],
                                           "n_trials_program": out["n_trials_program"]})
    print(FAMILY, f"{time.time() - t0:.0f}s", "verdict:", out["verdict"], "candidate:", out["candidate"],
          "excess:", out["excess"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
