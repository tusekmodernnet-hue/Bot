"""Round 32 building blocks on cases with known answers, and the runner end to end on a synthetic panel
(R32A: the long-only Donchian trend ensemble of Zarattini, Pagani and Barbon on USDT perpetuals)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from cqs import config
from cqs.backtest.costs import CostModel
from cqs.research import metrics_window
from cqs.research import run_round32 as R32
from cqs.strategies import donchian_trend as DT

UTC = "UTC"


def ts(s):
    return pd.Timestamp(s, tz=UTC)


def days(n, start="2022-01-01"):
    return pd.date_range(start, periods=n, freq="1D", tz=UTC)


def test_model_enters_at_a_new_high_and_exits_below_the_trailing_midline():
    c = pd.Series([10, 9, 8, 9, 11, 12, 11.5, 10, 13], index=days(9), dtype=float)
    # n = 3: day 3 closes at its 3-day high (9) -> long, stop = mid (9 + 8) / 2 = 8.5; the stop then rises to the
    # midlines 9.5, 10.5 and 11.5; day 7 closes at 10 < 11.5 -> flat; day 8 makes a new high (13) -> long again
    assert DT.model_state(c, 3).tolist() == [0, 0, 0, 1, 1, 1, 1, 0, 1]


def test_model_checks_the_exit_against_the_stop_before_raising_it():
    # day 3: long at the high 11, stop = (11 + 8) / 2 = 9.5; day 4 (14) raises it to (14 + 9) / 2 = 11.5; day 5
    # closes at 11.6 >= 11.5 -> still long, although its own midline (14 + 11) / 2 = 12.5 is above the close; the
    # stop becomes 12.5 and day 6 (12.0) exits
    c = pd.Series([10, 8, 9, 11, 14, 11.6, 12.0], index=days(7), dtype=float)
    assert DT.model_state(c, 3).tolist() == [0, 0, 0, 1, 1, 1, 0]
    tie = pd.Series([10, 10, 10], index=days(3), dtype=float)
    assert DT.model_state(tie, 3).tolist() == [0, 0, 1]               # a close equal to the n-day high enters


def test_model_keeps_its_state_on_a_day_without_a_close():
    c = pd.Series([10, 9, 8, 9, np.nan, 11, 12], index=days(7), dtype=float)
    s = DT.model_state(c, 3)
    assert s.iloc[3] == 1.0 and s.iloc[4] == 1.0
    flat = pd.Series([10, 11, 12, 13, 14], index=days(5), dtype=float)
    flat.iloc[3] = np.nan
    assert DT.model_state(flat, 3).iloc[3] == DT.model_state(flat, 3).iloc[2]


def test_ensemble_is_the_mean_of_the_models():
    c = pd.DataFrame({"a": [10, 9, 8, 9, 11, 12, 11.5, 10, 13.0], "b": np.arange(1.0, 10.0)}, index=days(9))
    e = DT.ensemble(c, lookbacks=(2, 3))
    for s in c.columns:
        exp = (DT.model_state(c[s], 2) + DT.model_state(c[s], 3)) / 2
        pd.testing.assert_series_equal(e[s], exp, check_names=False)
    assert e["b"].iloc[-1] == 1.0 and e["b"].iloc[0] == 0.0


def test_volatility_is_the_annualised_std_of_daily_returns_with_60_observations():
    idx = days(120)
    rng = np.random.default_rng(5)
    c = pd.DataFrame({"a": 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 120)))}, index=idx)
    v = DT.volatility(c)
    r = c["a"].pct_change()
    assert v["a"].iloc[:60].isna().all() and np.isfinite(v["a"].iloc[60])
    assert v["a"].iloc[-1] == pytest.approx(r.iloc[-90:].std() * np.sqrt(365.0))


def test_weights_scale_the_ensemble_by_capped_inverse_volatility_for_members_only():
    idx = days(2)
    close = pd.DataFrame(1.0, index=idx, columns=list("abcd"))
    vol = pd.DataFrame({"a": 0.5, "b": 0.05, "c": 0.5, "d": np.nan}, index=idx)
    ens = pd.DataFrame({"a": 1.0, "b": 0.5, "c": 1.0, "d": 1.0}, index=idx)
    mem = pd.DataFrame({"a": True, "b": True, "c": False, "d": True}, index=idx)
    w = DT.weights(close, mem, ens, vol)
    assert w["a"].iloc[0] == pytest.approx(0.25 / 0.5 / 20)
    assert w["b"].iloc[0] == pytest.approx(2.0 / 20 * 0.5)           # 0.25 / 0.05 = 5 capped at 2
    assert (w["c"] == 0).all() and (w["d"] == 0).all()                # not a member / no volatility


def test_month_ends_are_the_last_calendar_days():
    idx = pd.date_range("2021-01-30", "2021-03-02", freq="1D", tz=UTC)
    assert list(DT.month_ends(idx)) == [ts("2021-01-31"), ts("2021-02-28")]


def membership_panel():
    idx = days(400, start="2021-01-01")                               # 2021-01-01 .. 2022-02-04
    rng = np.random.default_rng(9)
    cols = ["A", "B", "C", "D", "S", "L", "N", "Z"]
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.03, (400, len(cols))), axis=0)), index=idx,
                         columns=cols)
    close["S"] = 1.0 + rng.normal(0, 1e-4, 400)                       # pegged: median |change| far below 0.5%
    close.loc[idx[:100], "N"] = np.nan                                # listed on day 100: too young
    qv = pd.DataFrame({"A": 50e6, "B": 40e6, "C": 30e6, "D": 20e6, "S": 100e6, "L": 1e6, "N": 90e6, "Z": 200e6},
                      index=idx)
    qv.loc[idx[:100], "N"] = np.nan
    vol = qv / close
    vol.loc[ts("2022-01-31"), "Z"] = 0.0                              # no trading on that month-end
    return close, qv, vol


def test_membership_takes_the_top_b_eligible_contracts_at_month_ends():
    close, qv, vol = membership_panel()
    top = DT.membership(close, qv, vol, b=3)
    assert not top.loc[:ts("2021-11-30")].any().any()                # fewer than 365 daily bars
    assert set(top.columns[top.loc[ts("2021-12-31")]]) == {"Z", "A", "B"}
    assert set(top.columns[top.loc[ts("2022-01-31")]]) == {"A", "B", "C"}
    ok = DT.eligibility(close, qv, vol)
    assert not ok["S"].any() and not ok["L"].any() and not ok["N"].any()
    members = DT.daily_members(top, close.index)
    assert not members.loc[:ts("2021-12-30")].any().any()
    assert set(members.columns[members.loc[ts("2022-01-30")]]) == {"Z", "A", "B"}
    assert set(members.columns[members.loc[ts("2022-02-04")]]) == {"A", "B", "C"}


def bars15(day, n=96):
    t = pd.date_range(day, periods=n, freq="15min", tz=UTC)
    o = 10 + 0.01 * np.arange(n)
    return pd.DataFrame({"open_time": t, "open": o, "high": o + 0.02, "low": o - 0.02, "close": o + 0.005,
                         "volume": 1.0, "quote_volume": 10.0})


def test_fill_missing_days_rebuilds_only_complete_days_before_the_limit():
    have = [ts("2021-01-01"), ts("2021-01-02"), ts("2021-01-05"), ts("2021-01-07")]
    daily = pd.DataFrame({"open_time": have, "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0,
                          "quote_volume": 1.0})
    b = pd.concat([bars15("2021-01-03"), bars15("2021-01-04", n=95), bars15("2021-01-06")], ignore_index=True)
    out, added = DT.fill_missing_days(daily, b, before=ts("2021-01-06"))
    assert added == [ts("2021-01-03")]                                # 01-04 incomplete, 01-06 not before the limit
    row = out[out["open_time"] == ts("2021-01-03")].iloc[0]
    assert (row["open"], row["high"], row["low"]) == pytest.approx((10.0, 10.97, 9.98))
    assert (row["close"], row["volume"], row["quote_volume"]) == pytest.approx((10.955, 96.0, 960.0))
    assert out["open_time"].is_monotonic_increasing and len(out) == 5
    same, none = DT.fill_missing_days(daily, None, before=ts("2021-01-06"))
    assert none == [] and same is daily


def test_entries_count_moves_from_flat_to_a_position():
    idx = days(6)
    W = pd.DataFrame({"a": [0, 0.1, 0.2, 0, 0.1, 0.1], "b": [0.1, 0.1, 0, 0, 0, 0.3]}, index=idx, dtype=float)
    assert R32.entries(W, start=idx[0], end=idx[-1]) == 4
    assert R32.entries(W, start=idx[2], end=idx[-1]) == 2


def test_beta_on_btc_recovers_a_known_beta():
    idx = days(200)
    rng = np.random.default_rng(1)
    btc = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.03, 200))), index=idx)
    r = 0.4 * btc.pct_change().fillna(0.0)
    assert R32.beta_on_btc(r, btc) == pytest.approx(0.4)


def test_candidate_checks_need_every_condition():
    good = {"excess": {"sharpe": 2.5, "max_drawdown": -0.1}, "excess_costs_x2": {"total_return": 0.2},
            "regimes": {k: {"sharpe": 0.5} for k in ("bull", "bear", "range")},
            "benchmarks_same_window": {"b": {"sharpe": 1.0}}, "dsr_program_null_variance": 0.97,
            "sharpe_halves": [1.0, 2.0], "decisions": {"entries": 100}}
    assert all(R32.checks(good).values())
    bad = json.loads(json.dumps(good))
    bad["decisions"]["entries"] = 99
    assert not R32.checks(bad)["entries_ge_100"]
    bad = json.loads(json.dumps(good))
    bad["regimes"]["bear"]["sharpe"] = -0.1
    assert not R32.checks(bad)["sharpe_ge_0_bull_bear_range"]


def test_preregistered_constants():
    assert DT.LOOKBACKS == (5, 10, 20, 30, 60, 90, 150, 250, 360)
    assert (DT.TARGET_VOL, DT.MAX_LEV, DT.B, DT.VOL_DAYS, DT.VOL_MIN_OBS) == (0.25, 2.0, 20, 90, 60)
    assert (DT.MIN_AGE_DAYS, DT.LIQ_DAYS, DT.LIQ_MIN_OBS, DT.MIN_MEDIAN_QV, DT.MIN_MEDIAN_ABS_CHANGE) == \
        (365, 30, 25, 2e6, 0.005)
    assert (R32.FIRST_DECISION, R32.START, R32.LAST_DAY) == (ts("2021-02-28"), ts("2021-03-01"), ts("2025-05-31"))
    assert (R32.MIN_ENTRIES, R32.BAND_REL, R32.SHARPE_MIN, R32.DSR_MIN, R32.DD_MIN) == (100, 0.20, 1.0, 0.95, -0.25)


def synthetic_frames(n_contracts=24, seed=3, shift_after=None):
    idx = pd.date_range("2020-01-01", "2025-05-31", freq="1D", tz=UTC)
    rng = np.random.default_rng(seed)
    cols = [f"C{i:02d}USDT" for i in range(n_contracts)] + ["BTCUSDT"]
    trend = 0.004 * np.sign(np.sin(np.arange(len(idx)) / 60.0))[:, None]   # alternating up and down trends
    ret = rng.normal(0, 0.03, (len(idx), len(cols))) + trend
    C = pd.DataFrame(100 * np.exp(np.cumsum(ret, axis=0)), index=idx, columns=cols)
    if shift_after is not None:
        C.loc[shift_after + pd.Timedelta(days=1):] *= 2.5
    O = C.shift(1).fillna(C.iloc[0])
    wig = np.exp(np.abs(rng.normal(0, 0.01, C.shape)))
    QV = pd.DataFrame(np.exp(rng.normal(17, 0.3, C.shape)), index=idx, columns=cols)
    return dict(open=O, high=np.maximum(O, C) * wig, low=np.minimum(O, C) / wig, close=C, quote_volume=QV,
                volume=QV / C)


def synthetic_d(**kw):
    fr = synthetic_frames(**kw)
    idx = fr["close"].index

    def funding_for(symbols):
        return pd.DataFrame(0.0001, index=idx[1:] + pd.Timedelta(hours=8), columns=list(symbols))

    d = R32.assemble(fr, funding_for, pd.Series(0.02, index=idx), CostModel())
    d.update(candidates=fr["close"].shape[1], with_daily=fr["close"].shape[1], filled={}, remaining_gaps={},
             fingerprint="test")
    return d


def test_round32_run_end_to_end_logs_one_trial(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    monkeypatch.setattr(R32, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(metrics_window, "benchmarks_in_window", lambda *a, **k: {})
    d = synthetic_d()
    out, r = R32.run(d)
    assert out["period"] == ("2021-03-01", "2025-05-31") and r.index[0] == R32.START
    f = out["facts"]
    assert f["first_month_end_with_b_eligible"] == "2020-12-31" and f["decision_month_ends"] == 52
    assert f["members_per_month_end_min"] == 20 and f["missing_funding"] == []
    dec = out["decisions"]
    assert dec["entries"] >= 100 and 0 < dec["mean_positions"] <= 20 and dec["max_gross_exposure"] <= 2.0 + 1e-9
    assert 0 < dec["mean_ensemble_of_members"] < 1 and dec["episodes"] > 0 and dec["mean_episode_bars"] > 0
    assert out["n_trials_program"] == 1
    assert set(out["checks"]) == {"entries_ge_100", "sharpe_ge_1", "dsr_ge_0_95", "both_halves_positive",
                                  "max_dd_within_25pct", "positive_at_costs_x2", "sharpe_ge_0_bull_bear_range",
                                  "beats_benchmarks"}
    lines = [json.loads(x) for x in (tmp_path / "registry.jsonl").read_text().splitlines()]
    assert [x["family"] for x in lines if x.get("type") == "experiment"] == ["R32A"]
    json.dumps(out, default=str)
    summ = R32.write_outputs(out, r)
    assert summ["family"] == "R32A" and (tmp_path / "results" / "R32_summary.json").exists()


def test_round32_weights_start_at_the_first_decision_and_use_no_later_prices():
    d = synthetic_d(seed=4)
    W = R32.build_weights(d)
    assert (W.loc[:R32.FIRST_DECISION - pd.Timedelta(days=1)] == 0).all().all()
    assert (W.loc[R32.FIRST_DECISION] != 0).any()
    assert (W >= 0).all().all()                                       # long only
    t = ts("2023-03-31")                                              # a month-end
    W2 = R32.build_weights(synthetic_d(seed=4, shift_after=t))
    common = [c for c in W.columns if c in W2.columns]
    pd.testing.assert_frame_equal(W2.loc[:t, common], W.loc[:t, common])
    for X, Y in ((W, W2), (W2, W)):
        assert (X.loc[:t, [c for c in X.columns if c not in Y.columns]] == 0).all().all()


def test_round32_refuses_traded_contracts_without_funding(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    d = synthetic_d()
    d["p"].funding = d["p"].funding.drop(columns=[d["ever"][0]])
    with pytest.raises(SystemExit, match="no funding data"):
        R32.run(d, log=False)
    assert not (tmp_path / "registry.jsonl").exists()


def test_round32_refuses_to_run_without_preregistration_and_is_never_rerun(monkeypatch):
    monkeypatch.setattr(R32, "preregistered", lambda: False)
    with pytest.raises(SystemExit, match="not pre-registered"):
        R32.main([])
    monkeypatch.setattr(R32, "preregistered", lambda: True)
    monkeypatch.setattr(R32, "_done", lambda: True)
    monkeypatch.setattr(R32, "load_r32a", lambda: pytest.fail("a logged family must not load or run again"))
    assert R32.main([]) == 0
