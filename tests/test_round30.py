"""Round 30 building blocks on cases with known answers, and the runner end to end on a synthetic panel
(R30A: long-term reversal, the negative past 52-week return)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cqs import config
from cqs.backtest.costs import CostModel
from cqs.research import metrics_window
from cqs.research import run_round30 as R30
from cqs.strategies import lt_reversal as LTR

UTC = "UTC"


def ts(s):
    return pd.Timestamp(s, tz=UTC)


def days(n, start="2022-01-01"):
    return pd.date_range(start, periods=n, freq="1D", tz=UTC)


def test_value_is_minus_the_return_since_the_close_364_days_earlier():
    idx = days(400)
    c = pd.DataFrame({"a": np.arange(1.0, 401.0), "b": 2.0}, index=idx)
    v = LTR.value(c)
    assert v.iloc[:364].isna().all().all()
    assert v.loc[idx[364], "a"] == pytest.approx(-(365.0 / 1.0 - 1.0))
    assert v.loc[idx[399], "a"] == pytest.approx(-(400.0 / 36.0 - 1.0)) and v.loc[idx[399], "b"] == 0.0


def test_value_needs_both_closes_and_ignores_later_prices():
    idx = days(400)
    rng = np.random.default_rng(2)
    c = pd.DataFrame(np.exp(np.cumsum(rng.normal(0, 0.03, (400, 3)), axis=0)), index=idx, columns=list("abc"))
    c.loc[idx[0], "a"] = np.nan
    c.loc[idx[380], "b"] = np.nan
    v = LTR.value(c)
    assert np.isnan(v.loc[idx[364], "a"]) and np.isnan(v.loc[idx[380], "b"]) and np.isfinite(v.loc[idx[381], "b"])
    t = idx[390]
    c2 = c.copy()
    c2.loc[idx[391]:] = c2.loc[idx[391]:] * 3.0
    pd.testing.assert_frame_equal(LTR.value(c2).loc[:t], v.loc[:t])


def test_value_uses_calendar_days_when_the_index_has_gaps():
    idx = days(400).delete([100, 101])                                   # two missing days in the index
    c = pd.DataFrame({"a": np.linspace(1.0, 2.0, len(idx))}, index=idx)
    v = LTR.value(c)
    t = idx[-1]
    assert v.loc[t, "a"] == pytest.approx(-(c.loc[t, "a"] / c.loc[t - pd.Timedelta(days=364), "a"] - 1.0))


def test_legs_go_long_past_losers_and_short_past_winners_with_30_members():
    idx = pd.date_range("2022-01-02", periods=7, freq="1D", tz=UTC)    # Sunday .. Saturday
    cols = [f"C{i:02d}" for i in range(30)]
    past_ret = pd.DataFrame(np.tile(np.arange(30.0), (7, 1)), index=idx, columns=cols)   # C29 the largest winner
    val = -past_ret
    mem = pd.DataFrame(True, index=idx, columns=cols)
    lo, sh = LTR.legs(val, mem, idx)
    assert lo.iloc[0][cols[:9]].all() and lo.iloc[0].sum() == 9         # the 9 largest past losers
    assert sh.iloc[0][cols[21:]].all() and sh.iloc[0].sum() == 9        # the 9 largest past winners
    mem.loc[idx[0], "C00"] = False                                      # 29 members: no legs
    lo, sh = LTR.legs(val, mem, idx)
    assert not lo.any().any() and not sh.any().any()


def test_weights_need_five_names_a_leg():
    idx = days(1)
    cols = [f"C{i}" for i in range(10)]
    lo = pd.DataFrame(False, index=idx, columns=cols)
    sh = lo.copy()
    lo[cols[:5]] = True
    sh[cols[5:]] = True
    close = pd.DataFrame(1.0, index=idx, columns=cols)
    W = LTR.weights(lo, sh, close)
    assert W.iloc[0][cols[:5]].tolist() == [0.1] * 5 and W.iloc[0][cols[5:]].tolist() == [-0.1] * 5
    close.loc[idx[0], "C0"] = np.nan
    assert (LTR.weights(lo, sh, close).iloc[0] == 0).all()


def test_candidate_checks_need_every_condition():
    good = {"excess": {"sharpe": 2.5, "max_drawdown": -0.1}, "excess_costs_x2": {"total_return": 0.2},
            "regimes": {k: {"sharpe": 0.5} for k in ("bull", "bear", "range")},
            "benchmarks_same_window": {"b": {"sharpe": 1.0}}, "dsr_program_null_variance": 0.97,
            "sharpe_halves": [1.0, 2.0], "decisions": {"rebalances_with_positions": 180}}
    assert all(R30.checks(good).values())
    bad = json.loads(json.dumps(good))
    bad["decisions"]["rebalances_with_positions"] = 179
    assert not R30.checks(bad)["rebalances_ge_180"]
    bad = json.loads(json.dumps(good))
    bad["sharpe_halves"] = [1.0, -0.1]
    assert not R30.checks(bad)["both_halves_positive"]


def test_preregistered_constants():
    assert (LTR.LOOKBACK_DAYS, LTR.Q, LTR.LEG, LTR.MIN_MEMBERS, LTR.MIN_NAMES) == (364, 0.30, 0.5, 30, 5)
    assert (R30.FIRST_DECISION, R30.START, R30.LAST_DAY) == (ts("2021-07-11"), ts("2021-07-12"), ts("2025-05-31"))
    assert (R30.MIN_REBALANCES, R30.BAND_REL, R30.SHARPE_MIN, R30.DSR_MIN, R30.DD_MIN) == (180, 0.20, 1.0, 0.95, -0.25)


def synthetic_d(n_contracts=30, seed=11):
    idx = pd.date_range("2020-01-01", "2025-05-31", freq="1D", tz=UTC)
    rng = np.random.default_rng(seed)
    cols = [f"C{i:02d}USDT" for i in range(n_contracts)] + ["BTCUSDT"]
    C = pd.DataFrame(np.exp(np.cumsum(rng.normal(0, 0.03, (len(idx), len(cols))), axis=0)), index=idx, columns=cols)
    O = C.shift(1).fillna(C.iloc[0])
    wig = np.exp(np.abs(rng.normal(0, 0.01, C.shape)))
    V = pd.DataFrame(np.exp(rng.normal(17, 0.3, C.shape)), index=idx, columns=cols)
    p = SimpleNamespace(open=O, high=np.maximum(O, C) * wig, low=np.minimum(O, C) / wig, close=C, quote_volume=V,
                        funding=pd.DataFrame(0.0001, index=idx[1:] + pd.Timedelta(hours=8), columns=cols))
    uni = pd.DataFrame(True, index=idx, columns=cols)
    uni["BTCUSDT"] = False
    return dict(p=p, universe=uni, signal=LTR.value(C[cols[:-1]]), rf=pd.Series(0.02, index=idx), costs=CostModel(),
                btc=C["BTCUSDT"], fingerprint="test", members_all=cols[:-1], members_count=uni.sum(axis=1),
                missing_funding=[])


def test_round30_run_end_to_end_logs_one_trial(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    monkeypatch.setattr(R30, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(metrics_window, "benchmarks_in_window", lambda *a, **k: {})
    d = synthetic_d()
    out, r = R30.run(d)
    assert out["period"] == ("2021-07-12", "2025-05-31") and r.index[0] == R30.START
    dec = out["decisions"]
    assert dec["decision_sundays"] == 203 and dec["rebalances_with_positions"] == 203
    assert dec["mean_long_names"] == pytest.approx(9.0) and dec["mean_short_names"] == pytest.approx(9.0)
    assert out["facts"]["decision_sundays"] == 203 and out["facts"]["sundays_with_min_members"] == 203
    assert out["n_trials_program"] == 1
    assert set(out["checks"]) == {"rebalances_ge_180", "sharpe_ge_1", "dsr_ge_0_95", "both_halves_positive",
                                  "max_dd_within_25pct", "positive_at_costs_x2", "sharpe_ge_0_bull_bear_range",
                                  "beats_benchmarks"}
    lines = [json.loads(x) for x in (tmp_path / "registry.jsonl").read_text().splitlines()]
    assert [x["family"] for x in lines if x.get("type") == "experiment"] == ["R30A"]
    assert out["information_coefficient"]["weeks"] == 202              # the last week ends after 2025-05-31
    json.dumps(out, default=str)
    summ = R30.write_outputs(out, r)
    assert summ["family"] == "R30A" and (tmp_path / "results" / "R30_summary.json").exists()


def test_round30_weights_start_at_the_first_decision_and_use_no_later_prices():
    d = synthetic_d(seed=4)
    W = R30.build_weights(d)
    assert (W.loc[:R30.FIRST_DECISION - pd.Timedelta(days=1)] == 0).all().all()
    assert (W.loc[R30.FIRST_DECISION] != 0).any()
    t = ts("2023-03-05")                                                # a Sunday
    d2 = synthetic_d(seed=4)
    C2 = d2["p"].close.copy()
    C2.loc[t + pd.Timedelta(days=1):] = C2.loc[t + pd.Timedelta(days=1):] * 2.5
    d2["signal"] = LTR.value(C2[d2["members_all"]])
    d2["p"].close = C2
    pd.testing.assert_frame_equal(R30.build_weights(d2).loc[:t], W.loc[:t])


def test_round30_refuses_traded_contracts_without_funding(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    d = synthetic_d()
    d["p"].funding = d["p"].funding.drop(columns=["C00USDT"])
    with pytest.raises(SystemExit, match="no funding data"):
        R30.run(d, log=False)
    assert not (tmp_path / "registry.jsonl").exists()


def test_round30_refuses_to_run_without_preregistration_and_is_never_rerun(monkeypatch):
    monkeypatch.setattr(R30, "preregistered", lambda: False)
    with pytest.raises(SystemExit, match="not pre-registered"):
        R30.main([])
    monkeypatch.setattr(R30, "preregistered", lambda: True)
    monkeypatch.setattr(R30, "_done", lambda: True)
    monkeypatch.setattr(R30, "load_r30a", lambda: pytest.fail("a logged family must not load or run again"))
    assert R30.main([]) == 0
