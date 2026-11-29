"""Round 21 building blocks on cases with known answers, and the runner end to end on a synthetic panel
(R21A: shorts in the 14 days before large insider token unlocks)."""

from __future__ import annotations

import json
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cqs import config
from cqs.backtest import engine
from cqs.backtest.costs import CostModel
from cqs.data import unlocks as UL
from cqs.research import metrics_window
from cqs.strategies import supply
from cqs.strategies import unlocks as U

UTC = "UTC"


def ts(s):
    return pd.Timestamp(s, tz=UTC)


def days(n, start="2022-01-01"):
    return pd.date_range(start, periods=n, freq="1D", tz=UTC)


# ------------------------------------------------------------------ restricted evaluator
def num(t):
    return {"k": "num", "t": t}


def idn(t):
    return {"k": "id", "t": t}


def s_(t):
    return {"k": "str", "t": t}


def call(f, *a):
    return {"k": "call", "e": f, "args": list(a)}


def prop(e, n):
    return {"k": "prop", "e": e, "name": n}


def op(o, a, b):
    return {"k": "bin", "op": o, "l": a, "r": b}


def pa(name, v):
    return {"k": "pa", "name": name, "v": v}


def arr(*el):
    return {"k": "arr", "el": list(el)}


def obj(*props):
    return {"k": "obj", "props": list(props)}


START = 1700000000.0
YEAR, MONTH = 31556926.0, 2629743.0


def record():
    return {"file": "tok", "stmts": [
        {"k": "import", "from": "../adapters/manual", "names": ["manualCliff", "manualStep", "manualLinear"]},
        {"k": "import", "from": "../utils/time", "names": ["periodToSeconds"]},
        {"k": "import", "from": "../adapters/balance", "names": ["balance"]},
        {"k": "const", "name": "start", "v": num("1700000000")},
        {"k": "const", "name": "qty", "v": num("1_000_000")},
        {"k": "const", "name": "tok", "v": obj(
            pa("Team", arr(call(idn("manualCliff"), op("PlusToken", idn("start"), prop(idn("periodToSeconds"), "year")),
                                op("AsteriskToken", idn("qty"), num("0.1"))),
                           call(idn("manualStep"), idn("start"), prop(idn("periodToSeconds"), "month"), num("3"),
                                num("1000")))),
            pa("Investors", call(idn("manualCliff"), s_("2024-03-16"), num("500"))),
            pa("Treasury", {"k": "fn", "params": ["backfill"], "body": call(idn("balance"), num("1"))}),
            pa("Linear", call(idn("manualLinear"), idn("start"), op("PlusToken", idn("start"), num("86400")), num("7"))),
            pa("Advisors", {"k": "fn", "params": [], "body": arr(call(idn("manualCliff"), num("1710547200"),
                                                                       num("40")))}),
            pa("meta", obj(pa("token", {"k": "tpl", "head": "coingecko:", "spans": [{"e": s_("tok"), "lit": ""}]}))),
            pa("categories", obj(pa("insiders", arr(s_("Team"), s_("Linear"), s_("Advisors"))),
                                 pa("privateSale", arr(s_("Investors"))),
                                 pa("noncirculating", arr(s_("Treasury")))))),
         },
        {"k": "export", "v": idn("tok")}]}


def test_evaluator_reads_documented_entries_and_leaves_on_chain_sections_out():
    ev = UL.evaluate_file(record())
    assert ev["evaluated"] and ev["token"] == "coingecko:tok"
    team, un = ev["sections"]["Team"]
    assert un == 0 and team[0] == {"type": "cliff", "start": START + YEAR, "amount": 100000.0}
    assert team[1] == {"type": "step", "start": START, "stepDuration": MONTH, "steps": 3.0, "amount": 1000.0}
    assert ev["sections"]["Investors"][0] == [{"type": "cliff", "start": float(ts("2024-03-16").timestamp()),
                                               "amount": 500.0}]
    assert ev["sections"]["Treasury"] == ([], 1)                    # built on an on-chain adapter: unavailable
    assert ev["sections"]["Advisors"][0][0]["start"] == 1710547200.0  # a single-expression function is evaluated


def test_insider_days_sum_cliffs_and_steps_and_skip_linear_and_other_categories():
    d = UL.insider_days(UL.evaluate_file(record())).set_index("day")
    day = lambda t: pd.Timestamp(int(t), unit="s", tz=UTC).floor("D")
    steps = [day(START + k * MONTH) for k in (1, 2, 3)]                  # the i-th step at start + (i + 1) x duration
    assert day(START) not in d.index                                   # no step at the start itself
    assert all(d.loc[s, "amount"] == 1000.0 for s in steps)
    assert d.loc[day(START + YEAR), "amount"] == 100000.0
    assert d.loc[ts("2024-03-16"), "amount"] == 500.0 + 40.0           # Investors and Advisors on one day
    assert d.loc[ts("2024-03-16"), "entries"] == 2
    assert d["amount"].sum() == 100000.0 + 3000.0 + 540.0               # Linear (7) and Treasury are never events


def test_time_helpers_follow_the_adapter_semantics():
    assert UL.normalize_time("2023-04-17") == float(ts("2023-04-17").timestamp())
    assert UL.normalize_time("1679529600") == 1679529600.0             # 10 digits without separators: seconds
    assert UL.normalize_time("17/04/2023", "DD/MM/YYYY") == float(ts("2023-04-17").timestamp())
    assert UL.date_parse_ms("2024-03-16T01:00:00Z") == ts("2024-03-16 01:00").timestamp() * 1000
    with pytest.raises(UL.Unsupported):
        UL.date_parse_ms("March 16, 2024")


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_parse_only_dump_of_a_typescript_adapter(tmp_path):
    (tmp_path / "protocols").mkdir()
    (tmp_path / "protocols" / "tok.ts").write_text("""
import { manualCliff, manualStep } from "../adapters/manual";
import { periodToSeconds } from "../utils/time";
import { balance } from "../adapters/balance";
const start = 1_700_000_000;
const qty = 1e6;
const tok: Protocol = {
  Team: [manualCliff(start + periodToSeconds.year, qty * 0.1), manualStep(start, periodToSeconds.month, 3, 1000)],
  Investors: manualCliff("2024-03-16", 500),
  Treasury: (backfill: boolean) => balance(["0x1"], "0x2", "eth", "tok", 1, backfill),
  meta: { token: `coingecko:${"tok"}` },
  categories: { insiders: ["Team"], privateSale: ["Investors"], noncirculating: ["Treasury"] },
};
export default tok;
""")
    try:
        recs = UL.parse_repo(tmp_path)
    except subprocess.CalledProcessError as e:
        pytest.skip(f"TypeScript compiler unavailable: {e.stderr[:200]}")
    ev = UL.evaluate_file(recs[0])
    assert ev["sections"]["Team"][0][0] == {"type": "cliff", "start": START + YEAR, "amount": 100000.0}
    assert ev["sections"]["Investors"][0][0]["amount"] == 500.0
    assert ev["sections"]["Treasury"][1] == 1 and ev["token"] == "coingecko:tok"


# ------------------------------------------------------------------ events, size and eligibility
def test_events_map_tokens_to_perpetuals_with_prefixes_and_sum_a_day():
    dd = pd.DataFrame({"protocol": ["a", "a", "b", "c", "d"],
                       "day": [ts("2023-01-10"), ts("2023-02-10"), ts("2023-01-10"), ts("2023-01-10"), ts("2023-01-10")],
                       "amount": [1.0, 2.0, 3.0, 4.0, 5.0]})
    tmap = pd.Series({"a": "AAA", "b": "BBB", "c": "BTC", "d": "ZZZ"})
    ev = U.events(dd, tmap, ["AAAUSDT", "1000BBBUSDT", "BTCUSDT"], excluded={"BTCUSDT"})
    assert list(zip(ev["perp"], ev["E"], ev["amount"])) == [("1000BBBUSDT", ts("2023-01-10"), 3.0),
                                                            ("AAAUSDT", ts("2023-01-10"), 1.0),
                                                            ("AAAUSDT", ts("2023-02-10"), 2.0)]


def test_size_uses_the_supply_known_at_the_decision_close():
    idx = days(40)
    S = pd.DataFrame({"aaa": np.r_[np.full(20, 100.0), np.full(20, 200.0)]}, index=idx)
    ev = pd.DataFrame({"perp": ["AAAUSDT", "AAAUSDT"], "E": [idx[30], idx[38]], "amount": [5.0, 5.0]})
    out = U.sized(ev, S, {"AAAUSDT": "aaa"})
    assert list(out["d"]) == [idx[15], idx[23]]                        # d = E - 15 days
    assert list(out["size"]) == [0.05, 0.025]
    old = S.copy()
    old.loc[old.index > idx[10]] = np.nan
    stale = U.sized(ev, old, {"AAAUSDT": "aaa"})
    assert stale["S"].isna().all()                                     # a value older than 3 days is not carried
    assert U.sized(ev, S, {}).loc[:, "size"].isna().all()              # no Coin Metrics asset: no size


def test_eligibility_needs_size_30_bars_and_20m_volume():
    idx = days(60)
    close = pd.DataFrame({"AAAUSDT": 1.0}, index=idx)
    qv = pd.DataFrame({"AAAUSDT": 25e6}, index=idx)
    ev = pd.DataFrame({"perp": ["AAAUSDT"] * 4, "d": [idx[28], idx[29], idx[40], idx[40]],
                       "size": [0.02, 0.02, 0.02, 0.009]})
    assert list(U.eligible(ev, close, qv)) == [False, True, True, False]     # 30 bars first; size >= 1%
    thin = qv.copy()
    thin.iloc[30:41] = 1e6                                             # (19 x 25M + 11 x 1M) / 30 = 16.2M
    assert not U.eligible(ev.iloc[[2]], close, thin).iloc[0]            # 30-day mean below 20M
    thin.iloc[30:35] = 25e6                                            # (24 x 25M + 6 x 1M) / 30 = 20.2M
    assert U.eligible(ev.iloc[[2]], close, thin).iloc[0]
    gap = close.copy()
    gap.iloc[20] = np.nan
    assert not U.eligible(ev.iloc[[2]], gap, qv).iloc[0]                # a missing bar within the 30 days


# ------------------------------------------------------------------ positions
def frames(n=120, cols=("AAAUSDT", "BBBUSDT")):
    idx = days(n)
    px = pd.DataFrame(1.0, index=idx, columns=list(cols))
    return idx, px.copy(), px.copy()


def test_a_short_is_held_from_the_decision_close_to_the_day_before_the_unlock():
    idx, O, C = frames()
    ev = pd.DataFrame({"perp": ["AAAUSDT"], "d": [idx[45]], "E": [idx[60]], "size": [0.05]})
    held, stops, counts = U.held_shorts(O, C, ev)
    h = held["AAAUSDT"]
    assert not h.loc[idx[44]] and h.loc[idx[45]:idx[58]].all() and not h.loc[idx[59]]   # bars E-14 .. E-1
    assert int(h.sum()) == U.HOLD and counts["entries"] == 1 and not stops


def test_overlapping_windows_merge_and_capacity_skips_the_smaller_event():
    idx, O, C = frames()
    ev = pd.DataFrame({"perp": ["AAAUSDT", "AAAUSDT", "BBBUSDT"], "d": [idx[45], idx[55], idx[45]],
                       "E": [idx[60], idx[70], idx[60]], "size": [0.05, 0.02, 0.03]})
    held, _, counts = U.held_shorts(O, C, ev, max_shorts=1)
    assert held["AAAUSDT"].loc[idx[45]:idx[68]].all() and not held["AAAUSDT"].loc[idx[69]]
    assert not held["BBBUSDT"].any()                                   # the larger AAA event took the only slot
    assert counts == {"entries": 1, "merged": 1, "skipped_capacity": 1, "ended_no_bar": 0, "dropped_after_stop": 0}


def test_the_stop_ends_a_short_and_drops_the_events_decided_until_then():
    idx, O, C = frames()
    C.loc[idx[50], "AAAUSDT"] = 2.0                                    # entry open (idx[46]) is 1.0: stop at 2x
    ev = pd.DataFrame({"perp": ["AAAUSDT"] * 3, "d": [idx[45], idx[50], idx[51]],
                       "E": [idx[60], idx[65], idx[66]], "size": [0.05, 0.05, 0.05]})
    held, stops, counts = U.held_shorts(O, C, ev)
    h = held["AAAUSDT"]
    assert h.loc[idx[45]:idx[49]].all() and not h.loc[idx[50]]        # covered at the open after the stop close
    assert stops[0]["stopped"] == idx[50] and counts["dropped_after_stop"] == 1
    assert h.loc[idx[51]:idx[64]].all() and counts["entries"] == 2     # a later event enters again


def test_a_short_ends_when_the_contract_has_no_bar():
    idx, O, C = frames()
    C.loc[idx[50]:, "AAAUSDT"] = np.nan
    ev = pd.DataFrame({"perp": ["AAAUSDT"], "d": [idx[45]], "E": [idx[60]], "size": [0.05]})
    held, _, counts = U.held_shorts(O, C, ev)
    assert held["AAAUSDT"].loc[idx[45]:idx[49]].all() and not held["AAAUSDT"].loc[idx[50]:].any()
    assert counts["ended_no_bar"] == 1


def test_engine_holds_the_short_and_the_basket_during_bars_e_minus_14_to_e_minus_1():
    idx, O, C = frames(cols=("AAAUSDT", "BSKUSDT"))
    ev = pd.DataFrame({"perp": ["AAAUSDT"], "d": [idx[45]], "E": [idx[60]], "size": [0.05]})
    held, _, _ = U.held_shorts(O, C, ev)
    basket = pd.DataFrame({"BSKUSDT": True}, index=idx)
    W = supply.basket_weights(held, basket, C, U.SIZE)
    assert W.loc[idx[45], "AAAUSDT"] == -0.05 and W.loc[idx[45], "BSKUSDT"] == 0.05
    res = engine.run(O, O, O, C, W, CostModel(), rebalance_band_rel=0.2)
    pos = res.positions["AAAUSDT"]
    assert (pos.loc[idx[46]:idx[59]] < 0).all() and pos.loc[idx[45]] == 0 and pos.loc[idx[60]] == 0


def test_event_returns_compare_the_token_with_the_basket_over_the_window():
    idx, O, _ = frames(cols=("AAAUSDT", "BSKUSDT", "CCCUSDT"))
    O.loc[idx[60]:, "AAAUSDT"] = 0.9
    O.loc[idx[60]:, "BSKUSDT"] = 1.1
    O.loc[idx[60]:, "CCCUSDT"] = 0.7                                    # not a basket member that day
    ev = pd.DataFrame({"perp": ["AAAUSDT"], "d": [idx[45]], "E": [idx[60]], "size": [0.05]})
    basket = pd.DataFrame({"BSKUSDT": True, "CCCUSDT": False}, index=idx)
    held = pd.DataFrame({"AAAUSDT": idx.isin(idx[45:59])}, index=idx)
    er = U.event_returns(ev, held, O, basket)
    assert er.loc[0, "token"] == pytest.approx(-0.1) and er.loc[0, "basket"] == pytest.approx(0.1)
    assert er.loc[0, "abnormal"] == pytest.approx(-0.2) and bool(er.loc[0, "short"])


# ------------------------------------------------------------------ runner
from cqs.research import run_round21 as R21  # noqa: E402


def test_candidate_checks_need_every_condition():
    good = {"decisions": {"entries": 40}, "excess": {"sharpe": 2.5, "max_drawdown": -0.1},
            "excess_costs_x2": {"total_return": 0.1}, "dsr_program_null_variance": 0.97, "sharpe_halves": [1.0, 2.0],
            "regimes": {k: {"sharpe": 0.1} for k in ("bull", "bear", "range")},
            "benchmarks_same_window": {"btc_bh": {"sharpe": 0.6}}}
    assert all(R21.checks(good).values())
    for key, bad in (("decisions", {"entries": 29}), ("dsr_program_null_variance", 0.94),
                     ("sharpe_halves", [1.0, -0.1]), ("excess_costs_x2", {"total_return": -0.01}),
                     ("excess", {"sharpe": 2.5, "max_drawdown": -0.26})):
        assert not all(R21.checks(good | {key: bad}).values())


def test_preregistered_constants():
    assert (U.HOLD, U.LEAD, U.MIN_SIZE, U.MIN_QV, U.LIQ_DAYS, U.SIZE, U.MAX_SHORTS, U.STOP_K) == \
        (14, 15, 0.01, 20e6, 30, 0.05, 20, 1.0)
    assert R21.START == ts("2022-01-01") and R21.LAST_DAY == ts("2025-05-31") and R21.BAND_REL == 0.20
    assert UL.INSIDER_CATEGORIES == ("insiders", "privateSale")
    assert UL.SOURCE["commit"] == "dab77cb4af43dd51a3dbbda393fd8e8e2a072f84"


def synthetic_d():
    idx = days(500, "2021-10-01")
    rng = np.random.default_rng(7)
    cols = ["AAAUSDT", "BSKUSDT", "BTCUSDT"]
    C = pd.DataFrame(np.exp(np.cumsum(rng.normal(0, 0.02, (len(idx), 3)), axis=0)), index=idx, columns=cols)
    O = C.shift(1).fillna(C.iloc[0])
    p = SimpleNamespace(open=O, high=np.maximum(O, C), low=np.minimum(O, C), close=C,
                        quote_volume=pd.DataFrame(30e6, index=idx, columns=cols),
                        funding=pd.DataFrame(0.0001, index=idx[1:] + pd.Timedelta(hours=8), columns=cols))
    E = [idx[150], idx[200], idx[300]]
    ev = pd.DataFrame({"perp": "AAAUSDT", "E": E, "amount": 10.0, "protocols": "a"})
    ev = U.sized(ev, pd.DataFrame({"aaa": 100.0}, index=idx), {"AAAUSDT": "aaa"})
    ev["eligible"] = U.eligible(ev, C, p.quote_volume).to_numpy()
    basket = pd.DataFrame({"BSKUSDT": True}, index=idx).reindex(columns=cols, fill_value=False)
    return dict(p=p, events=ev, basket=basket, rf=pd.Series(0.02, index=idx), costs=CostModel(),
                btc=C["BTCUSDT"], fingerprint="test", missing_funding=[], unmapped_supply=[])


def test_round21_run_end_to_end_logs_one_trial(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    monkeypatch.setattr(R21, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(metrics_window, "benchmarks_in_window", lambda *a, **k: {})
    d = synthetic_d()
    out, r, er = R21.run(d)
    assert out["decisions"]["entries"] == 3 and out["decisions"]["tokens_traded"] == 1
    assert out["period"] == ("2022-01-01", "2023-02-12") and r.index[0] == ts("2022-01-01")
    assert len(er) == 3 and er["short"].all()
    assert set(out["checks"]) == {"entries_ge_30", "sharpe_ge_1", "dsr_ge_0_95", "both_halves_positive",
                                  "max_dd_within_25pct", "positive_at_costs_x2", "sharpe_ge_0_bull_bear_range",
                                  "beats_benchmarks"}
    assert not out["candidate"]                                        # 3 entries < 30
    lines = [json.loads(x) for x in (tmp_path / "registry.jsonl").read_text().splitlines()]
    assert [x["family"] for x in lines if x.get("type") == "experiment"] == ["R21A"]
    assert out["gross_split"]["short"]["funding_received"] > 0         # shorts receive positive funding


def test_round21_refuses_traded_contracts_without_funding(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    d = synthetic_d()
    d["p"].funding = d["p"].funding.drop(columns=["AAAUSDT"])
    with pytest.raises(SystemExit, match="no funding data"):
        R21.run(d, log=False)


def test_round21_refuses_to_run_without_preregistration(monkeypatch):
    monkeypatch.setattr(R21, "preregistered", lambda: False)
    with pytest.raises(SystemExit, match="not pre-registered"):
        R21.main([])


def test_round21_report_with_stops_is_serialisable_and_write_results_rebuilds_it(monkeypatch, tmp_path):
    from cqs.research import registry
    monkeypatch.setattr(config, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    monkeypatch.setattr(R21, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(R21, "preregistered", lambda: True)
    monkeypatch.setattr(metrics_window, "benchmarks_in_window", lambda *a, **k: {})
    d = synthetic_d()
    idx = d["p"].close.index
    jump = d["p"].close.index >= idx[140]                               # inside the first window (d = idx[135])
    for f in ("open", "high", "low", "close"):
        getattr(d["p"], f).loc[jump, "AAAUSDT"] *= 3.0
    out, r, er = R21.run(d)                                            # logs the trial
    assert out["decisions"]["stops"] == 1 and out["stops"][0]["stopped"] == str(idx[140].date())
    json.dumps(registry._clean(out))                                   # stop dates are plain strings
    monkeypatch.setattr(R21, "load_r21a", lambda: d)
    assert R21.main(["write-results"]) == 0                            # recomputed without logging, then written
    assert registry.trial_count("R21A") == 1
    saved = json.loads((tmp_path / "results" / "R21A.json").read_text())
    assert saved["excess"]["sharpe"] == pytest.approx(out["excess"]["sharpe"])
    events = [x for x in registry.read() if x.get("type") == "event"]
    assert events[-1]["event"] == "round21_summary" and "write-results" in events[-1]["note"]
    assert R21.main([]) == 0 and registry.trial_count("R21A") == 1      # never rerun
