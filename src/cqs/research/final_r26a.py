"""Final test of R26A on the holdout (research/preregistration.md, "Test końcowy R26A").

R26A (round 26): BTC and ETH Deribit daily options, sell the next-day ATM straddle on Saturday 08:00 UTC, buy it on
Sunday 08:00, nothing on other days. Its research window was 2020-03-02..2021-12-27 (Sharpe 0.99, DSR 0.37). The
owner chose on 2026-12-14 to open the holdout once for it (card "Otworzyć jednorazowo holdout 06.2025–11.2026 dla
R26A (weekendowe straddle Deribit)?" -> "Tak, test końcowy R26A"). The rule, its constants (strike grid 250 / 5,
8 search steps, one tick off the first trade, fees, size 0.25, capital tied) and its code (`run_round26.simulate`)
are unchanged; only the window moves to the expiry days of the holdout.

Two steps:
  python -m cqs.research.final_r26a reproduce
      holdout closed: rebuilds the 2020-2021 series from freshly downloaded data and compares it with
      research/results/R26A_daily.csv -> FINAL_R26A_reproduction.json. The final test refuses to run unless it
      reproduces (correlation >= 0.999 and Sharpe within 0.02).
  CQS_ALLOW_HOLDOUT=1 python -m cqs.research.final_r26a run --approval "<the owner's words and date>"
      downloads the holdout's option rows, delivery prices and perpetual candles inside `guard.final_test`, then
      -> FINAL_R26A.json, FINAL_R26A_holdout.csv and a "final_test_r26a" event. Never repeated.
Pass (pre-registered): on expiry days 2025-06-01..2026-11-23 the excess Sharpe >= 1.0, max drawdown no worse than
-25% and Sharpe at costs x2 (two ticks, double fees) > 0.
"""

from __future__ import annotations

import argparse
import contextvars
import json
import sys
import threading

import pandas as pd

from cqs import config
from cqs.data import deribit, guard, store
from cqs.data import deribit_options as DO
from cqs.research import registry, stats, walkforward
from cqs.research import run_round26 as R26
from cqs.research.final_r34a import patched
from cqs.research.run_family import RESULTS_DIR
from cqs.strategies import short_straddle as SS
from cqs.strategies import weekend_straddle as WS

HEADING = "## Test końcowy R26A"
EVENT = "final_test_r26a"
SHARPE_MIN, MAX_DD = 1.0, -0.25
REPRO_CORR, REPRO_SHARPE = 0.999, 0.02
REPRO_FILE = "FINAL_R26A_reproduction.json"
HOLD_START = config.HOLDOUT_START                       # first expiry day: Sunday 2025-06-01
HOLD_END = config.HOLDOUT_END.normalize()               # last expiry day: Monday 2026-11-23
DATASET_ATM = "options_atm_weekend_holdout"
DATASET_DELIVERY = "delivery_prices_holdout"
FIRST_ENTRY = (HOLD_START - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
LAST_ENTRY = (HOLD_END - pd.Timedelta(days=1)).strftime("%Y-%m-%d")


def _stored() -> pd.Series:
    s = pd.read_csv(RESULTS_DIR / "R26A_daily.csv", index_col=0).iloc[:, 0]
    s.index = pd.to_datetime(s.index, utc=True)
    return s


def reproduce() -> dict:
    if guard.holdout_open():
        raise SystemExit("the reproduction runs with the holdout closed")
    d = R26.load()
    r = R26.simulate(d)["excess"]
    s = _stored()
    a = pd.concat([r.rename("new"), s.rename("old")], axis=1, join="inner").dropna()
    corr = float(a["new"].corr(a["old"]))
    sh_new, sh_old = walkforward.ann_sharpe(a["new"]), walkforward.ann_sharpe(a["old"])
    out = {"days": int(len(a)), "stored_days": int(len(s)), "correlation": corr, "sharpe_new": sh_new,
           "sharpe_stored": sh_old, "total_new": float((1 + a["new"]).prod() - 1),
           "total_stored": float((1 + a["old"]).prod() - 1),
           "ok": bool(len(a) == len(s) and corr >= REPRO_CORR and abs(sh_new - sh_old) <= REPRO_SHARPE)}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / REPRO_FILE).write_text(json.dumps(registry._clean(out), indent=1))
    return out


def download_holdout() -> dict:
    """Inside the final test only: perpetual candles, delivery prices and the weekend ATM rows of the holdout."""
    if not guard.holdout_open():
        raise SystemExit("the holdout data are downloaded only inside the declared final test")
    end = config.HOLDOUT_END
    out = {}
    for c in DO.COINS:
        out[f"{c}-PERPETUAL"] = str(deribit.build_candles(f"{c}-PERPETUAL", pd.Timestamp("2019-12-01", tz="UTC"),
                                                          end))
        out[f"{c}_delivery"] = str(DO.build_delivery(c, "2025-05-01", dataset=DATASET_DELIVERY))
    s_dec = {c: DO.decision_prices(c) for c in DO.COINS}
    threads = []
    for c in DO.COINS:
        fn = (lambda c=c: out.__setitem__(f"{c}_atm", str(DO.build_atm(
            c, FIRST_ENTRY, LAST_ENTRY, log_every=40, s_dec=s_dec[c], weekdays=R26.WEEKDAYS, grid=R26.GRID[c],
            steps=R26.STEPS, dataset=DATASET_ATM))))
        threads.append(threading.Thread(target=contextvars.copy_context().run, args=(fn,)))
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for s in ("BTCUSDT", "ETHUSDT"):                    # hourly bars for the benchmarks of the same window
        store.build("futures/um", store.KLINES, s, "1h", 16, HOLD_END.strftime("%Y-%m"), True)
    missing = [k for k in (f"{c}_atm" for c in DO.COINS) if k not in out]
    if missing:
        raise SystemExit(f"option rows not built: {missing}")
    return out


def verdict(r: pd.Series, r2: pd.Series) -> dict:
    ex, ex2 = walkforward.summary(r), walkforward.summary(r2)
    checks = {"sharpe_ge_1": ex["sharpe"] >= SHARPE_MIN, "max_dd_within_25pct": ex["max_drawdown"] >= MAX_DD,
              "positive_sharpe_at_costs_x2": ex2["sharpe"] > 0}
    return {"holdout": ex, "holdout_costs_x2": ex2, "sharpe_costs_x2": ex2["sharpe"], "checks": checks,
            "passed": all(checks.values())}


def by_month(r: pd.Series) -> dict:
    g = (1 + r).groupby(r.index.tz_localize(None).to_period("M")).prod() - 1
    return {str(k): float(v) for k, v in g.items()}


def preregistered() -> bool:
    p = RESULTS_DIR.parent / "preregistration.md"
    committed = registry._git("status", "--porcelain", "--", str(p)) == ""
    return committed and HEADING in p.read_text(encoding="utf-8")


def _already_run() -> bool:
    return any(x.get("event") == EVENT for x in registry.read())


def run_final(approval: str) -> dict:
    if not preregistered():
        raise SystemExit("the final test of R26A is not pre-registered in a committed research/preregistration.md")
    if registry._code_version().get("dirty"):
        raise SystemExit("commit the code first: the registry must record the exact version")
    if _already_run():
        raise SystemExit("the final test of R26A already ran: it is never repeated")
    rep = json.loads((RESULTS_DIR / REPRO_FILE).read_text()) if (RESULTS_DIR / REPRO_FILE).exists() else {}
    if not rep.get("ok"):
        raise SystemExit("R26A did not reproduce on research data: the final test does not run")
    with guard.final_test(f"R26A final test, approved by the owner: {approval}"):
        sources = download_holdout()
        with patched(R26, START=HOLD_START, LAST_DAY=HOLD_END, DATASET_ATM=DATASET_ATM,
                     DATASET_DELIVERY=DATASET_DELIVERY):
            d = R26.load()
            rep_out, r, path = R26.run(d, log=False)
            path2 = R26.simulate(d, ticks=2 * SS.TICKS, fee_mult=2.0)
        r2 = path2["excess"]
        out = verdict(r, r2)
        keep = ("facts", "decisions", "by_year", "sharpe_halves", "regimes", "single_coin_runs", "single_side_runs",
                "tbill_mean_window", "raw_return_metrics", "diagnostics", "benchmarks_same_window", "psr_vs_0",
                "verdict", "checks", "data")
        out |= {"strategy": R26.NAME, "approval": approval,
                "window_expiry_days": [str(HOLD_START.date()), str(HOLD_END.date())],
                "measure": "excess over T-bills on the capital tied (round 26's measure)",
                "rule": {"sharpe_min": SHARPE_MIN, "max_dd": MAX_DD, "costs_x2_sharpe_gt": 0.0},
                "by_month": by_month(r), "research_window_reproduction": rep,
                "round26_report_on_holdout": {k: rep_out.get(k) for k in keep}, "sources": sources}
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        path.to_csv(RESULTS_DIR / "FINAL_R26A_holdout.csv")
        (RESULTS_DIR / "FINAL_R26A.json").write_text(json.dumps(registry._clean(out), indent=1, ensure_ascii=False))
        registry.log_event(EVENT, registry._clean({k: out[k] for k in ("strategy", "holdout", "sharpe_costs_x2",
                                                                       "checks", "passed", "approval")}))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["reproduce", "run"])
    ap.add_argument("--approval", default="")
    a = ap.parse_args(argv)
    if a.step == "reproduce":
        print(json.dumps(reproduce(), indent=1))
        return 0
    if len(a.approval.strip()) < 10:
        raise SystemExit("--approval needs the owner's words and date")
    out = run_final(a.approval)
    print(json.dumps(registry._clean({k: out[k] for k in ("holdout", "holdout_costs_x2", "checks", "passed")}),
                     indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
