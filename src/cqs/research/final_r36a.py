"""Final test of R36A on the holdout (research/preregistration.md, "Test końcowy R36A").

R36A (round 36): long BTCUSDT and ETHUSDT perpetuals, 0.5 of equity each, for the week after a Sunday whose 7-day
USDT + USDC net issuance (Coin Metrics SplyCur, usable one day after its stamp) is positive; flat otherwise. Research
window 2020-07-20..2025-05-31: Sharpe 1.26, max drawdown -52.7%, DSR 0.53 (6 of 8 checks). The owner chose on
2026-12-14 to open the holdout once for it (card "Jak potwierdzić R36A (napływ stablecoinów), skoro przeszedł 6 z 8
progów?" -> "Holdout raz + paper trading"). Rule, constants and code (`run_round36.simulate`) are unchanged; the
simulation runs continuously from the research start to the holdout's last day, and only 2025-06-01..2026-11-23 is
scored.

  python -m cqs.research.final_r36a reproduce
      holdout closed: recomputes the research series and compares it with research/results/R36A_daily.csv ->
      FINAL_R36A_reproduction.json (correlation >= 0.999 and Sharpe within 0.02, or the final test does not run).
  CQS_ALLOW_HOLDOUT=1 python -m cqs.research.final_r36a run --approval "<the owner's words and date>"
      downloads USDT and USDC supply through the holdout inside `guard.final_test` (its own file), then
      -> FINAL_R36A.json, FINAL_R36A_holdout.csv and a "final_test_r36a" event. Never repeated.
Pass (pre-registered, as R34A and R26A): on 2025-06-01..2026-11-23 excess Sharpe >= 1.0, max drawdown no worse than
-25% and Sharpe at costs x2 > 0.
"""

from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from cqs import config
from cqs.data import coinmetrics as CM
from cqs.data import guard
from cqs.research import metrics_window, registry, walkforward
from cqs.research import run_round36 as R36
from cqs.research.final_r34a import patched
from cqs.research.run_family import COSTS, RESULTS_DIR
from cqs.strategies import stablecoin_flow as SF

HEADING = "## Test końcowy R36A"
EVENT = "final_test_r36a"
FAMILY = "R36A"
SHARPE_MIN, MAX_DD = 1.0, -0.25
REPRO_CORR, REPRO_SHARPE = 0.999, 0.02
REPRO_FILE = "FINAL_R36A_reproduction.json"
HOLD_START = config.HOLDOUT_START
HOLD_END = config.HOLDOUT_END.normalize()


def holdout_supply_path():
    return config.DATA_DIR / "coinmetrics" / "stablecoin_supply_holdout.parquet"


def _stored() -> pd.Series:
    s = pd.read_csv(RESULTS_DIR / f"{FAMILY}_daily.csv", index_col=0).iloc[:, 0]
    s.index = pd.to_datetime(s.index, utc=True)
    return s


def reproduce() -> dict:
    if guard.holdout_open():
        raise SystemExit("the reproduction runs with the holdout closed")
    d = R36.load()
    _, _, r, _ = R36.simulate(d, FAMILY)
    s = _stored()
    a = pd.concat([r.rename("new"), s.rename("old")], axis=1, join="inner").dropna()
    corr = float(a["new"].corr(a["old"]))
    sh_new, sh_old = walkforward.ann_sharpe(a["new"]), walkforward.ann_sharpe(a["old"])
    out = {"days": int(len(a)), "stored_days": int(len(s)), "correlation": corr, "sharpe_new": sh_new,
           "sharpe_stored": sh_old,
           "ok": bool(len(a) == len(s) and corr >= REPRO_CORR and abs(sh_new - sh_old) <= REPRO_SHARPE)}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / REPRO_FILE).write_text(json.dumps(registry._clean(out), indent=1))
    return out


def download_holdout() -> dict:
    if not guard.holdout_open():
        raise SystemExit("the holdout supply is downloaded only inside the declared final test")
    sources: dict = {}
    df = CM.fetch_metric(list(SF.ASSETS), "SplyCur", sources)
    path = holdout_supply_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    man = {"rows": int(len(df)), "first": str(df["day"].min()), "last": str(df["day"].max()), "sources": sources}
    path.with_suffix(".manifest.json").write_text(json.dumps(man, indent=0))
    return {k: v for k, v in man.items() if k != "sources"}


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
        raise SystemExit("the final test of R36A is not pre-registered in a committed research/preregistration.md")
    if registry._code_version().get("dirty"):
        raise SystemExit("commit the code first: the registry must record the exact version")
    if _already_run():
        raise SystemExit("the final test of R36A already ran: it is never repeated")
    rep = json.loads((RESULTS_DIR / REPRO_FILE).read_text()) if (RESULTS_DIR / REPRO_FILE).exists() else {}
    if not rep.get("ok"):
        raise SystemExit("R36A did not reproduce on research data: the final test does not run")
    with guard.final_test(f"R36A final test, approved by the owner: {approval}"):
        supply = download_holdout()
        with patched(R36, LAST_DAY=HOLD_END):
            d = R36.load(holdout_supply_path())
            if d["missing_funding"]:
                raise SystemExit(f"no funding for {d['missing_funding']}")
            fund_last = d["p"].funding.index.max()
            if fund_last < HOLD_END:
                raise SystemExit(f"funding ends {fund_last}, before the holdout's last day")
            W, _, r_all, r2_all = R36.simulate(d, FAMILY)
            g = d["g"]
        r, r2 = r_all.loc[HOLD_START:HOLD_END], r2_all.loc[HOLD_START:HOLD_END]
        if len(r) != (HOLD_END - HOLD_START).days + 1:
            raise SystemExit(f"holdout days missing: {len(r)}")
        dev = r_all.loc[:config.HOLDOUT_START - pd.Timedelta(days=1)]
        stored = _stored()
        a = pd.concat([dev.rename("n"), stored.rename("o")], axis=1, join="inner").dropna()
        out = verdict(r, r2)
        Wh = W.loc[HOLD_START:HOLD_END]
        sun = Wh.index[Wh.index.dayofweek == 6]
        out |= {"strategy": FAMILY, "approval": approval,
                "window": [str(HOLD_START.date()), str(HOLD_END.date())],
                "measure": "excess over T-bills on margin (round 36's measure)",
                "rule": {"sharpe_min": SHARPE_MIN, "max_dd": MAX_DD, "costs_x2_sharpe_gt": 0.0},
                "by_month": by_month(r), "by_year": {str(y): float((1 + v).prod() - 1)
                                                     for y, v in r.groupby(r.index.year)},
                "share_days_long": float((Wh["BTCUSDT"] > 0).mean()),
                "share_sundays_inflow": float((g.reindex(sun) > 0).mean()),
                "conditional_returns": SF.conditional_returns(g, d["p"].open[list(SF.COINS)], sun),
                "research_window_in_this_run": {"days": int(len(a)), "correlation": float(a["n"].corr(a["o"]))},
                "research_window_reproduction": rep, "supply_download": supply,
                "funding_through": str(fund_last),
                "benchmarks_same_window": metrics_window.benchmarks_in_window(str(HOLD_START.date()),
                                                                              str(HOLD_END.date()), COSTS)}
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        pd.concat([r.rename("R36A"), r2.rename("R36A_x2")], axis=1).to_csv(RESULTS_DIR / "FINAL_R36A_holdout.csv")
        (RESULTS_DIR / "FINAL_R36A.json").write_text(json.dumps(registry._clean(out), indent=1, ensure_ascii=False))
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
