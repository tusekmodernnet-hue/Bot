"""Round 26 (research/preregistration.md, "Runda 26"): the weekend calendar of Deribit daily options, tested on
2020-2021 option data that no earlier round loaded.

R26A  BTC and ETH: on Saturday at 08:00 UTC sell the next-day at-the-money straddle (expiry Sunday 08:00), on
      Sunday at 08:00 buy the next-day straddle (expiry Monday 08:00); nothing on other days
      (`cqs.strategies.weekend_straddle`). Strike, size (0.25 of equity in underlying notional per coin and leg),
      first-trade fills one tick off, fees and settlement as in round 25. One trial.
The rule comes from the post-test diagnostic of round 25 (2022-2025: Sunday expiries paid out 72-86% of the
premium, Monday expiries 128%), so it is tested only on the earlier, unseen option data: expiry days from START to
2021-12-27. Measured in excess of T-bills on the capital tied (50% of the gross underlying notional of a sold
straddle, the premium of a bought one).

Run: python -m cqs.research.run_round26 download   (1-minute candles of the Saturday and Sunday options, delivery
                                                    prices; into their own datasets)
     python -m cqs.research.run_round26 report     (facts checked before the pre-registration: coverage, strikes,
                                                    fill minutes and price levels; no delivery price is compared
                                                    with a strike and no return is computed)
     python -m cqs.research.run_round26            -> research/results/R26A.json, R26A_daily.csv, R26A_path.csv,
                                                    R26_summary.json
The family is never rerun once in the registry. The runner refuses to start unless the round-26 section of the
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
from cqs.strategies import short_straddle as SS
from cqs.strategies import weekend_straddle as WS

FAMILY = "R26A"
DATASET_ATM = "options_atm_weekend"             # kept apart from round 25's rows and delivery prices
DATASET_DELIVERY = "delivery_prices_from_2020"
GRID = {"BTC": 250, "ETH": 5}                   # finer than round 25 (500, 25): 2020 prices were far lower
STEPS = 8
WEEKDAYS = (5, 6)                               # entries on Saturday and Sunday (expiries Sunday and Monday)
DOWNLOAD_FIRST = "2020-01-04"
DOWNLOAD_LAST = "2021-12-26"                    # round 25's first entry is 2021-12-31
START = pd.Timestamp("2020-03-02", tz="UTC")    # first expiry day: entries from March 2020, the first month with
#                                                 a listed pair on every Saturday and Sunday for both coins
LAST_DAY = pd.Timestamp("2021-12-27", tz="UTC")  # Monday expiry of the last Sunday entry before round 25's window
MIN_STRADDLES = 150
PSR_MIN = 0.90
SHARPE_MIN = 1.0
DSR_MIN = 0.95
DD_MIN = -0.25
PARAMS = dict(leg=SS.LEG, ticks=SS.TICKS, fee_rate=SS.FEE_RATE, fee_cap=SS.FEE_CAP, margin=SS.MARGIN, grid=GRID,
              search_steps=STEPS, window_minutes=DO.WINDOW_MINUTES, sides="sell Saturday entries, buy Sunday entries")
NAME = _name("r26a_weekend_option_calendar", dict(leg=SS.LEG))
LABEL = ("BTC+ETH Deribit daily options, 2020-2021: on Saturday at 08:00 UTC sell the next-day straddle at the listed "
         "strike nearest to the perpetual, on Sunday at 08:00 buy it, 0.25 of equity in underlying notional per coin "
         "and leg, unhedged, held to the delivery price; fills one tick off the first trade of 08:00-08:59")


def expiry_days() -> pd.DatetimeIndex:
    return pd.date_range(START, LAST_DAY, freq="D", tz="UTC")


def entry_days() -> pd.DatetimeIndex:
    d = expiry_days() - pd.Timedelta(days=1)
    return d[d.dayofweek.isin(list(WEEKDAYS))]


# ------------------------------------------------------------------ data
def download(coins=DO.COINS) -> None:
    for c in coins:
        print(DO.build_delivery(c, "2020-01-01", dataset=DATASET_DELIVERY), flush=True)
    s_dec = {c: DO.decision_prices(c) for c in coins}          # loaded before the threads start
    threads = [threading.Thread(target=lambda c=c: print(
        DO.build_atm(c, DOWNLOAD_FIRST, DOWNLOAD_LAST, log_every=40, s_dec=s_dec[c], weekdays=WEEKDAYS,
                     grid=GRID[c], steps=STEPS, dataset=DATASET_ATM), flush=True)) for c in coins]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def load() -> dict:
    rows, delivery = {}, {}
    first, last = START - pd.Timedelta(days=1), LAST_DAY - pd.Timedelta(days=1)
    for c in DO.COINS:
        df = DO.load_atm(c, dataset=DATASET_ATM)
        df = df[(df["day"] >= first) & (df["day"] <= last)]
        rows[c] = df.set_index("day").sort_index()
        dl = DO.load_delivery(c, dataset=DATASET_DELIVERY)
        delivery[c] = dl[dl.index <= LAST_DAY + pd.Timedelta(hours=8)]
    paths = (DO.paths(DATASET_ATM, DATASET_DELIVERY)
             + [store.parquet_path(deribit.MARKET, store.KLINES, f"{c}-PERPETUAL", "1h") for c in DO.COINS])
    btc = store.load_klines("BTCUSDT", "1d").set_index("open_time")["close"]
    return {"rows": rows, "delivery": delivery, "rf": R7.rf_daily(expiry_days()), "btc": btc,
            "fingerprint": store.data_fingerprint(paths)}


def facts(d: dict) -> dict:
    """Facts checked before the pre-registration: listed pairs and trades in both legs by month and weekday, strike
    distance, fill minutes, volumes and price levels. No delivery price is compared with a strike, no return."""
    out = {"entry_days": int(len(entry_days())), "coins": {}}
    for c, df in d["rows"].items():
        ok = df.apply(SS.traded, axis=1).astype(bool) if len(df) else pd.Series(dtype=bool)
        listed = df["listed"].astype(bool)
        mon = (df["strike"] / df["s_dec"] - 1.0).abs()
        lag = pd.concat([(df["call_minute"] - (df.index + pd.Timedelta(hours=8))).dt.total_seconds() / 60,
                         (df["put_minute"] - (df.index + pd.Timedelta(hours=8))).dt.total_seconds() / 60])
        price = (df["call_price"] + df["put_price"])[ok]
        month = df.index.strftime("%Y-%m")
        out["coins"][c] = {
            "rows": int(len(df)), "listed": int(listed.sum()), "both_legs_traded": int(ok.sum()),
            "share_traded": float(ok.mean()) if len(df) else None,
            "listed_by_month": {m: int(v) for m, v in listed.groupby(month).sum().items()},
            "traded_by_month": {m: int(v) for m, v in ok.groupby(month).sum().items()},
            "rows_by_month": {m: int(v) for m, v in listed.groupby(month).size().items()},
            "traded_by_entry_weekday": {("Sat" if k == 5 else "Sun"): int(v)
                                        for k, v in ok.groupby(df.index.dayofweek).sum().items()},
            "probes": {str(k): int(v) for k, v in df["probes"].value_counts().sort_index().items()},
            "strike_distance_median": float(mon[listed].median()) if listed.any() else None,
            "strike_distance_p90": float(mon[listed].quantile(0.9)) if listed.any() else None,
            "fill_minute_median": float(lag.dropna().median()) if lag.notna().any() else None,
            "fill_minute_p90": float(lag.dropna().quantile(0.9)) if lag.notna().any() else None,
            "fill_within_5_minutes": float((lag.dropna() < 5).mean()) if lag.notna().any() else None,
            "straddle_price_frac_median_by_year": {str(y): float(v) for y, v in
                                                   price.groupby(price.index.year).median().items()},
            "window_volume_median": {"call": float(df.loc[ok, "call_window_volume"].median()),
                                     "put": float(df.loc[ok, "put_window_volume"].median())},
        }
    days = expiry_days()
    need = days[(days - pd.Timedelta(days=1)).dayofweek.isin(list(WEEKDAYS))]
    out["delivery_missing"] = {c: int(len(need.difference(s.index.floor("D")))) for c, s in d["delivery"].items()}
    out["rf_missing_days"] = int(d["rf"].reindex(days).isna().sum())
    return out


# ------------------------------------------------------------------ run
def simulate(d: dict, ticks: int = SS.TICKS, fee_mult: float = 1.0, coins=None, sides=None) -> pd.DataFrame:
    rows = {c: d["rows"][c] for c in (coins or DO.COINS)}
    return WS.simulate(rows, d["delivery"], d["rf"], expiry_days(), sides=sides or WS.SIDES, ticks=ticks,
                       fee_mult=fee_mult)


def _ratio(a: pd.Series, b: pd.Series):
    return float(a.sum() / b.sum()) if b.sum() > 0 else None


def diagnostics(d: dict, path: pd.DataFrame) -> dict:
    """Post-test diagnostics (not checks): payoff against premium by coin and side, costs, implied vol, years and
    the worst days."""
    out = {"coins": {}}
    sell = (path["side"] == WS.SELL).to_numpy()
    buy = (path["side"] == WS.BUY).to_numpy()
    for c in DO.COINS:
        t = path[f"{c}_traded"].to_numpy(dtype=bool)
        prem, pay, fee, con = (path[f"{c}_{k}"] for k in ("premium", "payoff", "fee", "contrib"))
        rows = d["rows"][c]
        tick_cost, ivs = [], []
        for tau in path.index[t]:
            row = rows.loc[tau - SS.DAY]
            tick_cost.append((DO.tick(row["call_price"]) + DO.tick(row["put_price"])) /
                             (row["call_price"] + row["put_price"]))
            hours = (row["expiry"] - row["call_minute"]).total_seconds() / 3600.0
            ivs.append(SS.implied_vol(float(row["call_price"] + row["put_price"]), hours))
        ivs = pd.Series(ivs, index=path.index[t])
        sides = {}
        for name, m in (("sell_saturday", sell), ("buy_sunday", buy)):
            mm = m & t
            sides[name] = {"straddles": int(mm.sum()), "payoff_over_premium": _ratio(pay[mm], prem[mm]),
                           "fees_over_premium": _ratio(fee[mm], prem[mm]), "contribution": float(con[mm].sum()),
                           "by_year": {str(y): float(con[mm & (path.index.year == y)].sum())
                                       for y in sorted(set(path.index.year))}}
        out["coins"][c] = {"straddles": int(t.sum()), "contribution_sum": float(con.sum()), "sides": sides,
                           "tick_over_price_mean": float(np.mean(tick_cost)) if tick_cost else None,
                           "implied_vol_mean": float(ivs.mean()) if len(ivs) else None,
                           "implied_vol_mean_by_entry_weekday": {
                               ("Sat" if k == 6 else "Sun"): float(v)
                               for k, v in ivs.groupby(ivs.index.dayofweek).mean().items()}}
    x = path["excess"]
    act = x[path["side"] != 0]
    out["contribution_by_side"] = {"sell_saturday": float(x[sell].sum()), "buy_sunday": float(x[buy].sum())}
    out["worst_days"] = {str(k.date()): float(v) for k, v in x.nsmallest(10).items()}
    out["best_days"] = {str(k.date()): float(v) for k, v in x.nlargest(10).items()}
    out["share_active_days_positive"] = float((act > 0).mean()) if len(act) else None
    out["skew"] = float(x.skew())
    out["excess_kurtosis"] = float(x.kurt())
    out["skew_active_days"] = float(act.skew()) if len(act) > 2 else None
    return out


def verdict(sharpe, psr, total_x2, straddles: int, by_side: dict) -> str:
    """Pre-registered replication verdict of the round-25 observation."""
    if straddles < MIN_STRADDLES:
        return "too_few_straddles"
    if sharpe is None or not np.isfinite(sharpe) or sharpe <= 0:
        return "not_replicated"
    if (psr is not None and psr >= PSR_MIN and total_x2 is not None and total_x2 > 0
            and all(v > 0 for v in by_side.values())):
        return "replicated"
    return "inconclusive"


def checks(out: dict) -> dict:
    """Pre-registered candidate checks of round 26 (all must hold)."""
    ex, x2 = out["excess"] or {}, out["excess_costs_x2"] or {}
    reg = out.get("regimes") or {}
    best = max((v["sharpe"] for v in (out.get("benchmarks_same_window") or {}).values()
                if v.get("sharpe") is not None and np.isfinite(v["sharpe"])), default=np.nan)
    sr = ex.get("sharpe")
    ok = R22._ok
    return {
        "straddles_ge_150": out["decisions"]["straddles"] >= MIN_STRADDLES,
        "sharpe_ge_1": ok(sr, lambda x: x >= SHARPE_MIN),
        "dsr_ge_0_95": ok(out.get("dsr_program_null_variance"), lambda x: x >= DSR_MIN),
        "both_halves_positive": all(ok(h, lambda x: x > 0) for h in out["sharpe_halves"]),
        "max_dd_within_25pct": ok(ex.get("max_drawdown"), lambda x: x >= DD_MIN),
        "positive_at_costs_x2": ok(x2.get("total_return"), lambda x: x > 0),
        "sharpe_ge_0_bull_bear_range": all(ok((reg.get(k) or {}).get("sharpe"), lambda x: x >= 0)
                                           for k in ("bull", "bear", "range")),
        "beats_benchmarks": ok(sr, lambda x: np.isfinite(best) and x > best),
        "both_coins_positive": all(ok(v, lambda x: x > 0) for v in out["decisions"]["contribution_by_coin"].values()),
        "both_sides_positive": all(ok(v, lambda x: x > 0) for v in out["decisions"]["contribution_by_side"].values()),
    }


def run(d: dict, log: bool = True) -> tuple[dict, pd.Series, pd.DataFrame]:
    """Computes the trial, checks that the report serialises, then logs it (when `log`)."""
    path = simulate(d)
    path2 = simulate(d, ticks=2 * SS.TICKS, fee_mult=2.0)
    r, r2 = path["excess"], path2["excess"]
    raw = path["ret"]
    eq = (1 + raw).cumprod()
    straddles = int(sum(path[f"{c}_traded"].sum() for c in DO.COINS))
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
    per_coin = {c: walkforward.summary(simulate(d, coins=[c])["excess"]) for c in DO.COINS}
    per_side = {"sell_saturday_only": walkforward.summary(simulate(d, sides={5: WS.SELL})["excess"]),
                "buy_sunday_only": walkforward.summary(simulate(d, sides={6: WS.BUY})["excess"])}
    by_side = {"sell_saturday": float(r[path["side"] == WS.SELL].sum()),
               "buy_sunday": float(r[path["side"] == WS.BUY].sum())}
    ex, ex2 = walkforward.summary(r), walkforward.summary(r2)
    out = {"family": FAMILY, "variant": NAME, "market": LABEL, "data": d["fingerprint"], "period": period,
           "measure": "excess over T-bills on the capital tied (50% of the gross underlying notional of a sold "
                      "straddle, the premium of a bought one, at most the equity)",
           "costs": {"ticks": SS.TICKS, "fee_rate": SS.FEE_RATE, "fee_cap": SS.FEE_CAP, "delivery_fee": 0.0},
           "facts": facts(d),
           "decisions": {"straddles": straddles,
                         "by_coin": {c: int(path[f"{c}_traded"].sum()) for c in DO.COINS},
                         "by_side": {k: int(sum(path.loc[path["side"] == s, f"{c}_traded"].sum() for c in DO.COINS))
                                     for k, s in (("sell_saturday", WS.SELL), ("buy_sunday", WS.BUY))},
                         "contribution_by_coin": {c: float(path[f"{c}_contrib"].sum()) for c in DO.COINS},
                         "contribution_by_side": by_side},
           "excess": ex, "excess_costs_x2": ex2,
           "by_year": R13.by_year(r), "sharpe_halves": R22.halves(r),
           "regimes": R7._regime_ok(walkforward.by_regime(r, reg)),
           "psr_vs_0": psr, "dsr_program_null_variance": dsr, "dsr_null_variance_1_over_window": dsr_w,
           "n_trials_program": n_prog,
           "benchmarks_same_window": metrics_window.benchmarks_in_window(period[0], period[1], BENCH_COSTS),
           "single_coin_runs": per_coin, "single_side_runs": per_side,
           "tbill_mean_window": float(d["rf"].mean()),
           "raw_return_metrics": m,
           "diagnostics": diagnostics(d, path)}
    out["verdict"] = verdict(ex.get("sharpe"), psr, ex2.get("total_return"), straddles, by_side)
    out["checks"] = checks(out)
    out["candidate"] = all(out["checks"].values())
    json.dumps(registry._clean(out))                  # must serialise before anything is logged
    if log:
        registry.log_experiment(FAMILY, NAME, PARAMS | {"market": LABEL}, m, d["fingerprint"], period,
                                sharpe_per_period=stats.sharpe_per_period(arr))
        if R22._n_program() != n_prog:
            raise SystemExit(f"registry count {R22._n_program()} differs from the {n_prog} used for the DSR")
    return out, r, path


# ------------------------------------------------------------------ main
def preregistered() -> bool:
    p = RESULTS_DIR.parent / "preregistration.md"
    committed = registry._git("status", "--porcelain", "--", str(p)) == ""
    return committed and "## Runda 26" in p.read_text(encoding="utf-8")


def _done() -> bool:
    return registry.trial_count(FAMILY) > 0


def write_outputs(out: dict, r: pd.Series, path: pd.DataFrame) -> dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    r.rename(FAMILY).to_csv(RESULTS_DIR / f"{FAMILY}_daily.csv")
    path.to_csv(RESULTS_DIR / f"{FAMILY}_path.csv")
    (RESULTS_DIR / f"{FAMILY}.json").write_text(json.dumps(registry._clean(out), indent=1, ensure_ascii=False))
    summ = {"family": FAMILY, "verdict": out["verdict"], "candidate": out["candidate"], "checks": out["checks"],
            "excess": out["excess"], "excess_costs_x2": out["excess_costs_x2"], "psr_vs_0": out["psr_vs_0"],
            "dsr_program_null_variance": out["dsr_program_null_variance"], "n_trials_program": out["n_trials_program"],
            "straddles": out["decisions"]["straddles"], "candidates": [FAMILY] if out["candidate"] else []}
    (RESULTS_DIR / "R26_summary.json").write_text(json.dumps(registry._clean(summ), indent=1, ensure_ascii=False))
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
        raise SystemExit("round 26 is not pre-registered in a committed research/preregistration.md")
    if _done():
        print(FAMILY, "already in the registry: kept, not rerun", flush=True)
        return 0
    t0 = time.time()
    d = load()
    out, r, path = run(d)
    summ = write_outputs(out, r, path)
    registry.log_event("round26_summary", {"verdict": out["verdict"], "candidates": summ["candidates"],
                                           "n_trials_program": out["n_trials_program"]})
    print(FAMILY, f"{time.time() - t0:.0f}s", "verdict:", out["verdict"], "candidate:", out["candidate"],
          "excess:", out["excess"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
