"""Round 25 (research/preregistration.md, "Runda 25"): sell the next-day at-the-money straddle on Deribit, daily.

R25A  BTC and ETH: every day at 08:00 UTC sell one call and one put of the daily option expiring the next day at
      08:00, at the listed strike nearest to the perpetual's price, 0.25 of equity in underlying notional per coin,
      held to the delivery price (`cqs.strategies.short_straddle`). One trial.
Measured in excess of T-bills on the margin (50% of the gross underlying notional of both legs, at most the
equity) from 2022-01-01 to 2025-05-31 (expiry days). Fills one tick below the first traded price from 08:00 to
08:59; fees 0.03% of the underlying, at most 12.5% of the option price; no delivery fee on daily options.

Run: python -m cqs.data.deribit_options               (download: 1-minute candles, delivery prices)
     python -m cqs.research.run_round25 report         (facts checked before the pre-registration: coverage,
                                                        strikes, fill minutes and option price levels; no
                                                        settlement price is compared with a strike, no return)
     python -m cqs.research.run_round25                -> research/results/R25A.json, R25A_daily.csv,
                                                        R25A_path.csv, R25_summary.json
The family is never rerun once in the registry. The runner refuses to start unless the round-25 section of the
pre-registration is committed. The report is checked to serialise before the trial is logged.
"""

from __future__ import annotations

import json
import sys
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

FAMILY = "R25A"
PARAMS = dict(leg=SS.LEG, ticks=SS.TICKS, fee_rate=SS.FEE_RATE, fee_cap=SS.FEE_CAP, margin=SS.MARGIN,
              grid=DO.GRID, search_steps=DO.SEARCH_STEPS, window_minutes=DO.WINDOW_MINUTES)
NAME = _name("r25a_short_daily_straddle", dict(leg=SS.LEG))
FIRST_ENTRY = pd.Timestamp("2021-12-31", tz="UTC")
LAST_ENTRY = pd.Timestamp("2025-05-30", tz="UTC")
START = pd.Timestamp("2022-01-01", tz="UTC")      # first expiry day
LAST_DAY = pd.Timestamp("2025-05-31", tz="UTC")   # last expiry day
MIN_STRADDLES = 1000
SHARPE_MIN = 1.0
DSR_MIN = 0.95
DD_MIN = -0.25
COMPARE = ("R9A_oos.csv", "R14A_oos.csv", "R21A_daily.csv", "R22A_daily.csv", "R23A_daily.csv", "R24A_daily.csv")
LABEL = ("BTC+ETH Deribit daily options: every day at 08:00 UTC sell the next-day call and put at the listed strike "
         "nearest to the perpetual, 0.25 of equity in underlying notional per coin, unhedged, held to the delivery "
         "price; fills one tick below the first trade of 08:00-08:59")


def expiry_days() -> pd.DatetimeIndex:
    return pd.date_range(START, LAST_DAY, freq="D", tz="UTC")


# ------------------------------------------------------------------ data
def load() -> dict:
    rows, delivery = {}, {}
    for c in DO.COINS:
        df = DO.load_atm(c)
        df = df[(df["day"] >= FIRST_ENTRY) & (df["day"] <= LAST_ENTRY)]
        rows[c] = df.set_index("day").sort_index()
        delivery[c] = DO.load_delivery(c)
    paths = DO.paths() + [store.parquet_path(deribit.MARKET, store.KLINES, f"{c}-PERPETUAL", "1h") for c in DO.COINS]
    btc = store.load_klines("BTCUSDT", "1d").set_index("open_time")["close"]
    return {"rows": rows, "delivery": delivery, "rf": R7.rf_daily(expiry_days()), "btc": btc,
            "fingerprint": store.data_fingerprint(paths)}


def facts(d: dict) -> dict:
    """Facts checked before the pre-registration: how many entry days have a listed pair, how many have a trade
    in both legs in the entry hour, how far the strike is from the perpetual, when the first trades come and the
    option price levels. No delivery price is compared with a strike and no return is computed."""
    out = {"entry_days": int(len(pd.date_range(FIRST_ENTRY, LAST_ENTRY, freq="D"))), "coins": {}}
    for c, df in d["rows"].items():
        ok = df.apply(SS.traded, axis=1) if len(df) else pd.Series(dtype=bool)
        listed = df["listed"].astype(bool)
        call_t, put_t = df["call_minute"].notna(), df["put_minute"].notna()
        mon = (df["strike"] / df["s_dec"] - 1.0).abs()
        lag = pd.concat([(df["call_minute"] - (df.index + pd.Timedelta(hours=8))).dt.total_seconds() / 60,
                         (df["put_minute"] - (df.index + pd.Timedelta(hours=8))).dt.total_seconds() / 60])
        price = (df["call_price"] + df["put_price"])[ok]
        out["coins"][c] = {
            "rows": int(len(df)), "listed": int(listed.sum()), "both_legs_traded": int(ok.sum()),
            "share_traded": float(ok.mean()) if len(df) else None,
            "not_listed": int((~listed).sum()), "listed_call_without_trade": int((listed & ~call_t).sum()),
            "listed_put_without_trade": int((listed & ~put_t).sum()),
            "traded_by_year": {str(y): int(v) for y, v in ok.groupby(df.index.year).sum().items()},
            "weekend_entries_traded": int(ok[df.index.dayofweek >= 5].sum()),
            "probes": {str(k): int(v) for k, v in df["probes"].value_counts().sort_index().items()},
            "strike_distance_median": float(mon[listed].median()), "strike_distance_p90": float(mon[listed].quantile(0.9)),
            "fill_minute_median": float(lag.dropna().median()), "fill_minute_p90": float(lag.dropna().quantile(0.9)),
            "fill_within_5_minutes": float((lag.dropna() < 5).mean()),
            "straddle_price_frac_median_by_year": {str(y): float(v) for y, v in
                                                   price.groupby(price.index.year).median().items()},
            "window_volume_median": {"call": float(df.loc[ok, "call_window_volume"].median()),
                                     "put": float(df.loc[ok, "put_window_volume"].median())},
        }
    days = expiry_days()
    out["delivery_missing"] = {c: int(len(days.difference(s.index.floor("D")))) for c, s in d["delivery"].items()}
    out["rf_missing_days"] = int(d["rf"].reindex(days).isna().sum())
    return out


# ------------------------------------------------------------------ run
def simulate(d: dict, ticks: int = SS.TICKS, fee_mult: float = 1.0, coins=None) -> pd.DataFrame:
    rows = {c: d["rows"][c] for c in (coins or DO.COINS)}
    return SS.simulate(rows, d["delivery"], d["rf"], expiry_days(), ticks=ticks, fee_mult=fee_mult)


def diagnostics(d: dict, path: pd.DataFrame) -> dict:
    """Post-test diagnostics (not checks): premium against payoff, costs, implied vol, weekdays, worst days."""
    out = {"coins": {}}
    for c in DO.COINS:
        t = path[f"{c}_traded"]
        prem, pay, fee = path[f"{c}_premium"], path[f"{c}_payoff"], path[f"{c}_fee"]
        rows = d["rows"][c]
        tick_cost = []
        ivs = []
        for tau in path.index[t]:
            row = rows.loc[tau - SS.DAY]
            tick_cost.append((DO.tick(row["call_price"]) + DO.tick(row["put_price"])) /
                             (row["call_price"] + row["put_price"]))
            hours = ((row["expiry"] - row["call_minute"]).total_seconds() / 3600.0)
            ivs.append(SS.implied_vol(float(row["call_price"] + row["put_price"]), hours))
        ivs = pd.Series(ivs, index=path.index[t])
        by_year = {}
        for y in sorted(set(path.index.year)):
            m = (path.index.year == y) & t.to_numpy()
            by_year[str(y)] = {"straddles": int(m.sum()),
                               "payoff_over_premium": float(pay[m].sum() / prem[m].sum()) if prem[m].sum() > 0 else None,
                               "contribution": float(path.loc[m, f"{c}_contrib"].sum()),
                               "implied_vol_mean": float(ivs[ivs.index.year == y].mean()) if m.any() else None}
        out["coins"][c] = {"straddles": int(t.sum()),
                           "payoff_over_premium": float(pay[t].sum() / prem[t].sum()) if prem[t].sum() > 0 else None,
                           "fees_over_premium": float(fee[t].sum() / prem[t].sum()) if prem[t].sum() > 0 else None,
                           "tick_haircut_over_price_mean": float(np.mean(tick_cost)) if tick_cost else None,
                           "implied_vol_mean": float(ivs.mean()) if len(ivs) else None,
                           "contribution_sum": float(path[f"{c}_contrib"].sum()), "by_year": by_year}
    x = path["excess"]
    wk = x.index.dayofweek
    out["by_expiry_weekday"] = {name: {"days": int((wk == i).sum()), "mean_excess": float(x[wk == i].mean())}
                                for i, name in enumerate(("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"))}
    out["worst_days"] = {str(k.date()): float(v) for k, v in x.nsmallest(10).items()}
    out["best_days"] = {str(k.date()): float(v) for k, v in x.nlargest(5).items()}
    out["share_days_positive"] = float((x > 0).mean())
    out["skew"] = float(x.skew())
    out["excess_kurtosis"] = float(x.kurt())
    return out


def _correlations(r: pd.Series) -> dict:
    out = {}
    for fname in COMPARE:
        p = RESULTS_DIR / fname
        if not p.exists():
            continue
        s = pd.read_csv(p, index_col=0).iloc[:, 0]
        s.index = pd.to_datetime(s.index, utc=True).normalize()
        a = pd.concat([r.rename("a"), s.rename("b")], axis=1, join="inner").dropna()
        out[fname.split("_")[0]] = {"common_days": int(len(a)),
                                    "correlation": float(a["a"].corr(a["b"])) if len(a) > 30 else None}
    return out


def checks(out: dict) -> dict:
    """Pre-registered candidate checks of round 25 (all must hold)."""
    ex, x2 = out["excess"] or {}, out["excess_costs_x2"] or {}
    reg = out.get("regimes") or {}
    best = max((v["sharpe"] for v in (out.get("benchmarks_same_window") or {}).values()
                if v.get("sharpe") is not None and np.isfinite(v["sharpe"])), default=np.nan)
    sr = ex.get("sharpe")
    ok = R22._ok
    return {
        "straddles_ge_1000": out["decisions"]["straddles"] >= MIN_STRADDLES,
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
    out = {"family": FAMILY, "variant": NAME, "market": LABEL, "data": d["fingerprint"], "period": period,
           "measure": "excess over T-bills on margin (50% of the gross underlying notional of both legs, at most "
                      "the equity)",
           "costs": {"ticks": SS.TICKS, "fee_rate": SS.FEE_RATE, "fee_cap": SS.FEE_CAP, "delivery_fee": 0.0},
           "facts": facts(d),
           "decisions": {"straddles": straddles,
                         "by_coin": {c: int(path[f"{c}_traded"].sum()) for c in DO.COINS},
                         "contribution_by_coin": {c: float(path[f"{c}_contrib"].sum()) for c in DO.COINS}},
           "excess": walkforward.summary(r), "excess_costs_x2": walkforward.summary(r2),
           "by_year": R13.by_year(r), "sharpe_halves": R22.halves(r),
           "regimes": R7._regime_ok(walkforward.by_regime(r, reg)),
           "psr_vs_0": psr, "dsr_program_null_variance": dsr, "dsr_null_variance_1_over_window": dsr_w,
           "n_trials_program": n_prog,
           "benchmarks_same_window": metrics_window.benchmarks_in_window(period[0], period[1], BENCH_COSTS),
           "single_coin_runs": per_coin,
           "tbill_mean_window": float(d["rf"].mean()),
           "raw_return_metrics": m,
           "diagnostics": diagnostics(d, path),
           "correlation": _correlations(r)}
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
    return committed and "## Runda 25" in p.read_text(encoding="utf-8")


def _done() -> bool:
    return registry.trial_count(FAMILY) > 0


def write_outputs(out: dict, r: pd.Series, path: pd.DataFrame) -> dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    r.rename(FAMILY).to_csv(RESULTS_DIR / f"{FAMILY}_daily.csv")
    path.to_csv(RESULTS_DIR / f"{FAMILY}_path.csv")
    (RESULTS_DIR / f"{FAMILY}.json").write_text(json.dumps(registry._clean(out), indent=1, ensure_ascii=False))
    summ = {"family": FAMILY, "candidate": out["candidate"], "checks": out["checks"], "excess": out["excess"],
            "excess_costs_x2": out["excess_costs_x2"], "psr_vs_0": out["psr_vs_0"],
            "dsr_program_null_variance": out["dsr_program_null_variance"], "n_trials_program": out["n_trials_program"],
            "straddles": out["decisions"]["straddles"], "candidates": [FAMILY] if out["candidate"] else []}
    (RESULTS_DIR / "R25_summary.json").write_text(json.dumps(registry._clean(summ), indent=1, ensure_ascii=False))
    return summ


def main(argv=None) -> int:
    argv = list(argv or [])
    if argv[:1] == ["report"]:
        print(json.dumps(registry._clean(facts(load())), indent=1))
        return 0
    if not preregistered():
        raise SystemExit("round 25 is not pre-registered in a committed research/preregistration.md")
    if _done():
        print(FAMILY, "already in the registry: kept, not rerun", flush=True)
        return 0
    t0 = time.time()
    d = load()
    out, r, path = run(d)
    summ = write_outputs(out, r, path)
    registry.log_event("round25_summary", {"candidates": summ["candidates"], "n_trials_program": out["n_trials_program"]})
    print(FAMILY, f"{time.time() - t0:.0f}s", "candidate:", out["candidate"], "excess:", out["excess"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
