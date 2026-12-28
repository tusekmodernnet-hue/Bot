"""Paper trading (forward test) of R21A, R24A and R36A with their registered rules unchanged.

R36A (stablecoin inflow, round 36) joined on 2026-12-14 (owner's card "Jak potwierdzić R36A (napływ stablecoinów),
skoro przeszedł 6 z 8 progów?" -> "Holdout raz + paper trading"); its USDT + USDC supply is downloaded on every run
and the flow and position of the last Sunday are recorded in each snapshot.

Owner's decision 2026-12-14: "Tak, paper trading + rundy" (paper-trade the unchanged rules of R21A and R24A alongside
new research rounds) and "Tak, dodaj tryb paper" (the `guard.paper_trading` mode). Both strategies' holdout
(2025-06-01..2026-11-23) is consumed by the final test of R34A, so they run as one continuous simulation from their
research start; only days from config.PAPER_START (2026-11-24) count as forward evidence. No orders are sent anywhere.

Every run:
1. `download`: Binance archive files up to the latest published day (all USDT perpetuals 1d + funding, BTC/ETH spot
   1d, BTC/ETH quarterlies 1h; daily files fill the current month), Coin Metrics supply, FRED T-bills (on use).
2. `compute`: the components exactly as the final test of R34A recomputed them (`final_r34a.r21a`, `.r24a`), up to
   the last day with bars for BTC perp, BTC spot and ETH spot. R21A's shorts whose unlock is still ahead are included
   and marked to market (`r21a`); until 2026-12-28 they were added only after the unlock day, so reports were revised.
3. Writes paper/daily.csv (excess over T-bills, costs x1 and x2), paper/status.json (forward metrics, funding
   coverage, open positions, upcoming unlock events) and a snapshot paper/runs/<last day>.json. The snapshots are
   committed, so any later change of an input (Coin Metrics revisions, archive corrections) shows up as a difference
   between a decision recorded then and the same decision recomputed now (`changed_decisions`).

Funding: the archive publishes funding rates monthly, so the latest days of R21A miss funding until the month's file
appears; status.json names the last funding time and marks the days after it as provisional.

Run: CQS_PAPER=1 python -m cqs.paper.forward [--no-download]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys

import pandas as pd

from cqs import config
from cqs.data import archive, guard, quarterly, store
from cqs.data import coinmetrics as CM
from cqs.research import final_r9a as F9
from cqs.research import final_r34a as F34
from cqs.research import registry, walkforward
from cqs.research import run_round7 as R7
from cqs.research import run_round21 as R21
from cqs.research import run_round24 as R24
from cqs.research import run_round36 as R36
from cqs.strategies import stablecoin_flow as SF
from cqs.strategies import unlocks as U

REASON = ("paper trading of R21A, R24A and R36A, rules unchanged, forward evidence from 2026-11-24; owner's "
          "decisions 2026-12-14 ('Tak, paper trading + rundy', 'Tak, dodaj tryb paper', 'Holdout raz + paper trading')")
OUT = config.REPO_ROOT / "paper"
START = config.PAPER_START


def download(log=print) -> dict:
    jobs = []
    for s in [x for x in archive.list_symbols("futures/um") if x.endswith("USDT")]:
        jobs += [("futures/um", store.KLINES, s, "1d", True), ("futures/um", store.FUNDING, s, None, False)]
    for s in ("BTCUSDT", "ETHUSDT"):
        jobs.append(("spot", store.KLINES, s, "1d", True))
        for q in quarterly.archive_symbols(s, market="futures/um"):
            if quarterly.delivery(q) >= pd.Timestamp("2021-11-01", tz="UTC"):
                jobs.append(("futures/um", store.KLINES, q, "1h", True))
    fails = {}
    with cf.ThreadPoolExecutor(6) as ex:
        futs = {ex.submit(store.build, m, d, s, i, 8, None, fill): (m, d, s) for m, d, s, i, fill in jobs}
        for f in cf.as_completed(futs):
            try:
                f.result()
            except FileNotFoundError:
                pass                                   # listed in the archive index but no file of this kind
            except Exception as e:                     # listed, never hidden
                fails["/".join(futs[f])] = f"{type(e).__name__}: {e}"
    man = CM.download(F34.supply_symbols(), log=log)
    return {"jobs": len(jobs), "failed": fails, "coinmetrics_last_day": man.get("last_day"),
            "stablecoin_last_stamp": download_stable()}


def download_stable() -> str:
    """USDT + USDC supply (R36A's input) up to the allowed end, with a manifest of response hashes."""
    sources: dict = {}
    sc = CM.fetch_metric(list(SF.ASSETS), "SplyCur", sources)
    stable_path().parent.mkdir(parents=True, exist_ok=True)
    sc.to_parquet(stable_path(), index=False)
    last = str(sc["day"].max())
    stable_path().with_suffix(".manifest.json").write_text(json.dumps({"rows": int(len(sc)), "last": last,
                                                                       "sources": sources}, indent=0))
    return last


def stable_path():
    return config.DATA_DIR / "coinmetrics" / "stablecoin_supply_paper.parquet"


def r36a(last_day: pd.Timestamp) -> tuple[pd.Series, pd.Series, dict]:
    with F34.patched(R36, LAST_DAY=last_day):
        d = R36.load(stable_path())
        if d["missing_funding"]:
            raise SystemExit(f"R36A: no funding for {d['missing_funding']}")
        W, _, r, r2 = R36.simulate(d, "R36A")
    sun = W.index[(W.index.dayofweek == 6) & (W.index <= last_day)]
    t = sun.max()
    g = d["g"].reindex([t]).iloc[0]
    return r, r2, {"last_sunday": str(t.date()), "flow_last_sunday": None if pd.isna(g) else float(g),
                   "weights_from_next_monday": {c: float(W.at[t, c]) for c in W.columns},
                   "supply_last_stamp": str(d["total"].last_valid_index())}


def last_complete_day() -> pd.Timestamp:
    ends = [store.load_klines("BTCUSDT", "1d")["open_time"].max(),
            store.load_klines("BTCUSDT", "1d", market="spot")["open_time"].max(),
            store.load_klines("ETHUSDT", "1d", market="spot")["open_time"].max()]
    return pd.Timestamp(min(ends)).normalize()


def clamp_open_events(ev: pd.DataFrame, last_day: pd.Timestamp) -> pd.DataFrame:
    """Events decided by `last_day` whose unlock day E is still ahead, cut to a window that ends on the last row:
    `U.held_shorts` holds rows d .. E - 2 and drops an event whose last row is outside the data, so without this an
    open short would enter the report only after its unlock. The decision, size and eligibility stay as recorded, and
    nothing after `last_day` is used (E is the published schedule)."""
    ev = ev[ev["d"] <= last_day].reset_index(drop=True)
    ev["E"] = ev["E"].clip(upper=last_day + pd.Timedelta(days=2))
    return ev


def r21a(last_day: pd.Timestamp) -> tuple[pd.Series, pd.Series, dict]:
    """`final_r34a.r21a` with the shorts still open at `last_day` marked to market."""
    load = R21.load_r21a

    def load_with_open() -> dict:
        with F34.patched(R21, LAST_DAY=last_day + pd.Timedelta(days=U.LEAD)):
            d = load()
        return d | {"events": clamp_open_events(d["events"], last_day)}

    with F34.patched(R21, load_r21a=load_with_open):
        return F34.r21a(last_day)


def r21a_state(last_day: pd.Timestamp) -> dict:
    """Open shorts at the last day and eligible events around it (recorded in the snapshot)."""
    with F34.patched(R21, LAST_DAY=last_day + pd.Timedelta(days=60)), F34.patched(R7, _top50=F9.all_perps):
        d = R21.load_r21a()
    ev = d["events"]
    near = ev[(ev["E"] >= last_day - pd.Timedelta(days=U.LEAD)) & (ev["E"] <= last_day + pd.Timedelta(days=45))]
    near = near[near["eligible"] | (near["size"].fillna(0.0) >= U.MIN_SIZE / 2)]
    rows = [{"perp": r.perp, "E": str(r.E.date()), "decision_day": str(r.d.date()) if pd.notna(r.d) else None,
             "size": None if pd.isna(r.size) else float(r.size), "eligible": bool(r.eligible)}
            for r in near.sort_values(["E", "perp"]).itertuples()]
    return {"events_near": rows}


def changed_decisions(state: dict, last_day: pd.Timestamp) -> list:
    """Events recorded in earlier snapshots whose eligibility or size differs now, or that vanished although their
    day is still inside the window recomputed now."""
    now = {(e["perp"], e["E"]): e for e in state["events_near"]}
    lo = last_day - pd.Timedelta(days=U.LEAD)
    out = []
    for p in sorted((OUT / "runs").glob("*.json")):
        old = json.loads(p.read_text())
        for e in old.get("r21a", {}).get("events_near", []):
            n = now.get((e["perp"], e["E"]))
            if n is None:
                if pd.Timestamp(e["E"], tz="UTC") >= lo:
                    out.append({"snapshot": p.stem, "recorded": e, "now": None})
            elif n["eligible"] != e["eligible"] or abs((n["size"] or 0.0) - (e["size"] or 0.0)) > 1e-9:
                out.append({"snapshot": p.stem, "recorded": e, "now": n})
    return out


def summary(r: pd.Series) -> dict:
    r = r.loc[START:].dropna()
    if not len(r):
        return {"days": 0}
    s = walkforward.summary(r) if len(r) > 2 else {}
    return {"days": int(len(r)), "total_return": float((1 + r).prod() - 1), "sharpe": s.get("sharpe"),
            "max_drawdown": s.get("max_drawdown"), "by_month": {str(k)[:7]: float(v) for k, v in
                                                                 ((1 + r).groupby(r.index.tz_localize(None).to_period("M")).prod() - 1).items()}}


def compute() -> dict:
    last = last_complete_day()
    r21, r21x2, i21 = r21a(last)
    r24, r24x2, i24 = F34.r24a(last)
    r36, r36x2, i36 = r36a(last)
    idx = pd.date_range(START - pd.Timedelta(days=30), last, freq="D", tz="UTC")
    D = pd.DataFrame({"R21A": r21, "R24A": r24, "R21A_x2": r21x2, "R24A_x2": r24x2, "R36A": r36,
                      "R36A_x2": r36x2}).reindex(idx)
    D["equal_weight"] = D[["R21A", "R24A"]].mean(axis=1)
    fund_last = store.load_funding("BTCUSDT")["funding_time"].max()
    state = r21a_state(last)
    status = {"generated": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "paper_start": str(START.date()),
              "last_day": str(last.date()), "funding_through": str(fund_last),
              "provisional_days_after_funding": int((D.loc[START:].index > fund_last).sum()),
              "forward": {c: summary(D[c]) for c in D.columns},
              "r21a_info": i21, "r24a_info": i24, "r21a": state, "r36a": i36,
              "changed_decisions": changed_decisions(state, last),
              "note": "simulation on public data, no orders; days before paper_start are warm-up, not evidence"}
    OUT.mkdir(exist_ok=True)
    (OUT / "runs").mkdir(exist_ok=True)
    D.loc[START:].to_csv(OUT / "daily.csv", float_format="%.8f")
    clean = registry._clean(status)
    (OUT / "status.json").write_text(json.dumps(clean, indent=1, ensure_ascii=False))
    snap = OUT / "runs" / f"{last.date()}.json"
    if not snap.exists():
        snap.write_text(json.dumps({"last_day": str(last.date()), "r21a": clean["r21a"],
                                    "r24a": clean["r24a_info"], "r36a": clean["r36a"]}, indent=1,
                                   ensure_ascii=False))
    return clean


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-download", action="store_true")
    a = ap.parse_args(argv)
    with guard.paper_trading(REASON):
        if not a.no_download:
            print(json.dumps(registry._clean(download()), indent=1), flush=True)
        st = compute()
    print(json.dumps({k: st[k] for k in ("last_day", "funding_through", "forward")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
