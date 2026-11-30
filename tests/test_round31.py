"""Round 31 building blocks on cases with known answers, and the runner end to end on a synthetic panel
(R31A: realized variance from 15-minute closes, Lee and Wang 2024)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cqs import config
from cqs.backtest.costs import CostModel
from cqs.research import metrics_window
from cqs.research import run_round31 as R31
from cqs.strategies import realized_var as RVM

UTC = "UTC"
Q15 = pd.Timedelta(minutes=15)


def ts(s):
    return pd.Timestamp(s, tz=UTC)


def bars15(start, end, close):
    """15-minute bars opening in [start, end) with the given closes (array or callable of the bar index)."""
    t = pd.date_range(ts(start), ts(end), freq="15min", inclusive="left")
    c = close(np.arange(len(t))) if callable(close) else np.asarray(close, dtype=float)
    return pd.DataFrame({"open_time": t, "close": c})


def test_variance_is_the_mean_squared_log_return_inside_the_window():
    sunday = ts("2024-03-03")                                           # close: Monday 2024-03-04 00:00
    x = 0.01
    b = bars15("2024-01-20", "2024-03-10", lambda i: np.exp(x * (i % 2)))   # returns +x, -x, +x, ...
    v = RVM.sunday_variance(b, pd.DatetimeIndex([sunday]))
    assert v.loc[sunday] == pytest.approx(x * x)


def test_variance_window_edges_and_no_later_bars():
    sunday = ts("2024-03-03")
    end = sunday + pd.Timedelta(days=1)
    start = end - pd.Timedelta(days=28)
    b = bars15("2024-01-20", "2024-03-10", lambda i: np.ones_like(i, dtype=float))
    t = b["open_time"]
    # a jump between the bar before the window and its first bar is outside; so is any bar from `end` on
    b.loc[t >= start, "close"] = 2.0
    b.loc[t >= end, "close"] = 50.0
    days = pd.DatetimeIndex([sunday])
    assert RVM.sunday_variance(b, days).loc[sunday] == 0.0
    # the last bar of the window (opens at end - 15 min, closes at end) counts
    b2 = b.copy()
    b2.loc[b2["open_time"] == end - Q15, "close"] = 2.0 * np.e
    n = 28 * 96 - 1
    assert RVM.sunday_variance(b2, days).loc[sunday] == pytest.approx(1.0 / n)
    # prices after the close never change the value
    b3 = b2.copy()
    b3.loc[b3["open_time"] >= end, "close"] = 0.001
    assert RVM.sunday_variance(b3, days).loc[sunday] == RVM.sunday_variance(b2, days).loc[sunday]


def test_variance_needs_ninety_percent_of_the_returns_and_skips_gaps():
    sunday = ts("2024-03-03")
    end = sunday + pd.Timedelta(days=1)
    b = bars15("2024-01-20", "2024-03-10", lambda i: np.exp(0.01 * (i % 2)))
    t = b["open_time"]
    n = 28 * 96 - 1
    gap = (t >= end - pd.Timedelta(days=2)) & (t < end - pd.Timedelta(days=1))   # one day missing: 96 bars
    v = RVM.sunday_variance(b[~gap], pd.DatetimeIndex([sunday])).loc[sunday]
    assert v == pytest.approx(1e-4)                                     # no return spans the gap
    big = (t >= end - pd.Timedelta(days=4)) & (t < end - pd.Timedelta(days=1))   # three days: 288 bars, > 10%
    assert np.isnan(RVM.sunday_variance(b[~big], pd.DatetimeIndex([sunday])).loc[sunday])
    assert (n - 97) >= 0.9 * n and (n - 289) < 0.9 * n
    # a jump across the gap is ignored
    b2 = b[~gap].copy()
    b2.loc[b2["open_time"] >= end - pd.Timedelta(days=1), "close"] *= 10.0
    assert RVM.sunday_variance(b2, pd.DatetimeIndex([sunday])).loc[sunday] == pytest.approx(1e-4)


def test_variance_panel_leaves_contracts_without_bars_empty():
    days = pd.DatetimeIndex([ts("2024-03-03")])
    good = bars15("2024-01-20", "2024-03-10", lambda i: np.exp(0.02 * (i % 2)))

    def load(s):
        if s == "B":
            raise FileNotFoundError("no bars")
        return good

    v = RVM.variance_panel(["A", "B"], days, load)
    assert v.loc[days[0], "A"] == pytest.approx(4e-4) and np.isnan(v.loc[days[0], "B"])


def test_legs_go_long_the_lowest_and_short_the_highest_tercile_with_30_members():
    idx = pd.date_range("2022-01-02", periods=7, freq="1D", tz=UTC)    # Sunday .. Saturday
    cols = [f"C{i:02d}" for i in range(30)]
    var = pd.DataFrame(np.tile(np.arange(1.0, 31.0), (7, 1)), index=idx, columns=cols)   # C29 the most volatile
    mem = pd.DataFrame(True, index=idx, columns=cols)
    lo, sh = RVM.legs(var, mem, idx)
    assert lo.iloc[0][cols[:10]].all() and lo.iloc[0].sum() == 10      # the 10 lowest variances
    assert sh.iloc[0][cols[20:]].all() and sh.iloc[0].sum() == 10      # the 10 highest
    assert lo.iloc[6].sum() == 10 and sh.iloc[6].sum() == 10            # kept until the next Sunday
    mem.loc[idx[0], "C00"] = False                                      # 29 members: no legs
    lo, sh = RVM.legs(var, mem, idx)
    assert not lo.any().any() and not sh.any().any()


def test_weights_need_five_names_a_leg():
    idx = pd.date_range("2022-01-02", periods=1, freq="1D", tz=UTC)
    cols = [f"C{i}" for i in range(10)]
    lo = pd.DataFrame(False, index=idx, columns=cols)
    sh = lo.copy()
    lo[cols[:5]] = True
    sh[cols[5:]] = True
    close = pd.DataFrame(1.0, index=idx, columns=cols)
    W = RVM.weights(lo, sh, close)
    assert W.iloc[0][cols[:5]].tolist() == [0.1] * 5 and W.iloc[0][cols[5:]].tolist() == [-0.1] * 5
    close.loc[idx[0], "C0"] = np.nan
    assert (RVM.weights(lo, sh, close).iloc[0] == 0).all()


def test_candidate_checks_need_every_condition():
    good = {"excess": {"sharpe": 2.5, "max_drawdown": -0.1}, "excess_costs_x2": {"total_return": 0.2},
            "regimes": {k: {"sharpe": 0.5} for k in ("bull", "bear", "range")},
            "benchmarks_same_window": {"b": {"sharpe": 1.0}}, "dsr_program_null_variance": 0.97,
            "sharpe_halves": [1.0, 2.0], "decisions": {"rebalances_with_positions": R31.MIN_REBALANCES}}
    assert all(R31.checks(good).values())
    key = f"rebalances_ge_{R31.MIN_REBALANCES}"
    bad = json.loads(json.dumps(good))
    bad["decisions"]["rebalances_with_positions"] = R31.MIN_REBALANCES - 1
    assert not R31.checks(bad)[key]
    bad = json.loads(json.dumps(good))
    bad["regimes"]["bear"]["sharpe"] = -0.1
    assert not R31.checks(bad)["sharpe_ge_0_bull_bear_range"]


def test_preregistered_constants():
    assert (RVM.WINDOW_DAYS, RVM.BAR, RVM.MIN_COVERAGE, RVM.LEG, RVM.MIN_MEMBERS, RVM.MIN_NAMES) == \
        (28, Q15, 0.90, 0.5, 30, 5)
    assert RVM.Q == pytest.approx(1.0 / 3.0)
    assert (R31.FIRST_DECISION, R31.START, R31.LAST_DAY) == (ts("2020-12-06"), ts("2020-12-07"), ts("2025-05-31"))
    assert (R31.MIN_REBALANCES, R31.BAND_REL, R31.SHARPE_MIN, R31.DSR_MIN, R31.DD_MIN) == (210, 0.20, 1.0, 0.95, -0.25)
    assert (R31.INTERVAL, R31.UNTIL) == ("15m", "2025-05")


def synthetic_d(n_contracts=30, seed=11):
    idx = pd.date_range("2020-06-01", "2025-05-31", freq="1D", tz=UTC)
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
    members = cols[:-1]
    sun = idx[(idx.dayofweek == 6) & (idx >= R31.FIRST_DECISION) & (idx <= R31.LAST_DAY)]
    var = pd.DataFrame(np.nan, index=idx, columns=members)
    var.loc[sun] = rng.lognormal(-8, 1, (len(sun), len(members)))
    return dict(p=p, universe=uni, variance=var, signal=-var, rf=pd.Series(0.02, index=idx), costs=CostModel(),
                btc=C["BTCUSDT"], fingerprint="test", members_all=members, members_count=uni.sum(axis=1),
                missing_bars=[], missing_funding=[])


def test_round31_run_end_to_end_logs_one_trial(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    monkeypatch.setattr(R31, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(metrics_window, "benchmarks_in_window", lambda *a, **k: {})
    d = synthetic_d()
    out, r = R31.run(d)
    assert out["period"] == ("2020-12-07", "2025-05-31") and r.index[0] == R31.START
    dec = out["decisions"]
    assert dec["decision_sundays"] == 234 and dec["rebalances_with_positions"] == 234
    assert dec["mean_long_names"] == pytest.approx(10.0) and dec["mean_short_names"] == pytest.approx(10.0)
    assert out["facts"]["decision_sundays"] == 234 and out["facts"]["sundays_with_min_members"] == 234
    assert out["facts"]["first_sunday_with_min_members"] == "2020-12-06"
    assert out["n_trials_program"] == 1
    assert set(out["checks"]) == {f"rebalances_ge_{R31.MIN_REBALANCES}", "sharpe_ge_1", "dsr_ge_0_95",
                                  "both_halves_positive", "max_dd_within_25pct", "positive_at_costs_x2",
                                  "sharpe_ge_0_bull_bear_range", "beats_benchmarks"}
    assert set(out["leg_betas_on_btc"]) == {"long", "short", "both"}
    lines = [json.loads(x) for x in (tmp_path / "registry.jsonl").read_text().splitlines()]
    assert [x["family"] for x in lines if x.get("type") == "experiment"] == ["R31A"]
    assert out["information_coefficient"]["weeks"] == 233               # the last week ends after 2025-05-31
    json.dumps(out, default=str)
    summ = R31.write_outputs(out, r)
    assert summ["family"] == "R31A" and (tmp_path / "results" / "R31_summary.json").exists()


def test_round31_weights_start_at_the_first_decision_and_use_no_later_prices():
    d = synthetic_d(seed=4)
    W = R31.build_weights(d)
    assert (W.loc[:R31.FIRST_DECISION - pd.Timedelta(days=1)] == 0).all().all()
    assert (W.loc[R31.FIRST_DECISION] != 0).any()
    assert (W.loc[R31.FIRST_DECISION] > 0).sum() == 10 and (W.loc[R31.FIRST_DECISION] < 0).sum() == 10
    t = ts("2023-03-05")                                                # a Sunday
    d2 = synthetic_d(seed=4)
    C2 = d2["p"].close.copy()
    C2.loc[t + pd.Timedelta(days=1):] = C2.loc[t + pd.Timedelta(days=1):] * 2.5
    d2["p"].close = C2
    d2["variance"].loc[t + pd.Timedelta(days=1):] *= 7.0
    d2["signal"] = -d2["variance"]
    pd.testing.assert_frame_equal(R31.build_weights(d2).loc[:t], W.loc[:t])


def test_leg_betas_recover_known_exposures():
    idx = pd.date_range("2021-01-01", periods=400, freq="1D", tz=UTC)
    rng = np.random.default_rng(3)
    b = np.exp(np.cumsum(rng.normal(0, 0.03, len(idx))))
    btc = pd.Series(b, index=idx)
    rb = btc.shift(-1) / btc - 1.0
    a = pd.Series(np.cumprod(np.concatenate([[1.0], 1 + 2.0 * rb.to_numpy()[:-1]])), index=idx)   # beta 2 asset
    O = pd.DataFrame({"A": a, "B": btc})
    W = pd.DataFrame({"A": 0.5, "B": -0.5}, index=idx)
    out = R31.leg_betas(W, O, btc, start=idx[1], end=idx[-2])
    assert out["long"] == pytest.approx(1.0, rel=1e-6) and out["short"] == pytest.approx(-0.5, rel=1e-6)
    assert out["both"] == pytest.approx(0.5, rel=1e-6)


def test_round31_refuses_traded_contracts_without_funding(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    d = synthetic_d()
    d["p"].funding = d["p"].funding.drop(columns=["C00USDT"])
    with pytest.raises(SystemExit, match="no funding data"):
        R31.run(d, log=False)
    assert not (tmp_path / "registry.jsonl").exists()


def test_round31_refuses_to_run_without_preregistration_and_is_never_rerun(monkeypatch):
    monkeypatch.setattr(R31, "preregistered", lambda: False)
    with pytest.raises(SystemExit, match="not pre-registered"):
        R31.main([])
    monkeypatch.setattr(R31, "preregistered", lambda: True)
    monkeypatch.setattr(R31, "_done", lambda: True)
    monkeypatch.setattr(R31, "load_r31a", lambda: pytest.fail("a logged family must not load or run again"))
    assert R31.main([]) == 0


def test_leg_tails_separate_the_typical_contract_from_the_largest_winners():
    t1, t2 = ts("2024-03-03"), ts("2024-03-10")
    idx = pd.DatetimeIndex([t1, t2])
    cols = ["L1", "L2", "S1", "S2", "S3"]
    long_ = pd.DataFrame(False, index=idx, columns=cols)
    short = pd.DataFrame(False, index=idx, columns=cols)
    long_[["L1", "L2"]] = True
    short[["S1", "S2", "S3"]] = True
    fwd = pd.DataFrame({"L1": [0.01, 0.00], "L2": [0.03, 0.02], "S1": [-0.02, -0.04], "S2": [-0.02, -0.04],
                        "S3": [1.00, -0.04]}, index=idx)
    out = R31.leg_tails(long_, short, fwd, [t1, t2], top_share=1 / 6)
    assert out["weeks"] == 2
    # week 1: long mean 0.02, short mean 0.32, medians 0.02 and -0.02; week 2: 0.01 vs -0.04 both ways
    assert out["mean_weekly_spread_long_minus_short"] == pytest.approx(((0.02 - 0.32) + 0.05) / 2)
    assert out["mean_weekly_spread_of_leg_medians"] == pytest.approx((0.04 + 0.05) / 2)
    assert out["share_weeks_mean_spread_positive"] == pytest.approx(0.5)
    assert out["share_weeks_median_spread_positive"] == pytest.approx(1.0)
    assert out["short_leg_name_weeks"] == 6 and out["short_leg_top_name_weeks"] == 1
    assert out["short_leg_top_min_return"] == pytest.approx(1.0)
    assert out["short_leg_weighted_sum_top"] == pytest.approx(1.0 / 3)
    assert out["short_leg_weighted_sum_all"] == pytest.approx((0.96 / 3) + (-0.12 / 3))
    assert out["short_leg_top5"][0] == ["2024-03-03", "S3", 1.0]
    assert out["by_year_median_spread"] == {"2024": pytest.approx(0.045)}
