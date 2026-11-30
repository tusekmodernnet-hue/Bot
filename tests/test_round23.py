"""Round 23 building blocks on cases with known answers, and the runner end to end on a synthetic panel
(R23A: the CTREND combination of 28 technical indicators, Fieberg et al. 2025)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cqs import config
from cqs.backtest.costs import CostModel
from cqs.research import metrics_window
from cqs.research import run_round23 as R23
from cqs.strategies import ctrend as CT

UTC = "UTC"


def ts(s):
    return pd.Timestamp(s, tz=UTC)


def days(n, start="2022-01-01"):
    return pd.date_range(start, periods=n, freq="1D", tz=UTC)


def weeks(n, start="2021-01-03"):
    return pd.date_range(start, periods=n, freq="7D", tz=UTC)


def frame(values, idx, col="A"):
    return pd.DataFrame({col: np.asarray(values, dtype=float)}, index=idx)


# ------------------------------------------------------------------ indicators
def test_indicators_on_prices_with_known_values():
    n = 260
    idx = days(n)
    up = frame(100.0 + np.arange(n), idx)                              # rises every day: no loss
    flat = frame(np.full(n, 50.0), idx)
    vol = frame(np.full(n, 1e6), idx)
    ind = CT.indicators(up, up + 1.0, up - 1.0, up, vol)
    assert list(ind) == CT.NAMES and len(CT.NAMES) == 28
    assert np.isnan(ind["rsi"].iloc[13, 0]) and ind["rsi"].iloc[14, 0] == 100.0   # 14 changes need 15 closes
    assert ind["stoch_k"].iloc[20, 0] == pytest.approx(100.0 * 14 / 15)          # (C - L14) / (H14 - L14)
    assert ind["volsma_200"].iloc[-1, 0] == pytest.approx(1.0) and ind["volmacd"].iloc[-1, 0] == pytest.approx(0.0)
    assert np.isnan(ind["sma_200"].iloc[198, 0]) and ind["sma_200"].iloc[199, 0] == pytest.approx(199.5 / 299.0)
    # CCI of a linear trend: (TP - SMA20 TP) / (0.015 * mean absolute deviation) = 9.5 / (0.015 * 5)
    assert ind["cci"].iloc[30, 0] == pytest.approx(9.5 / 0.075)
    assert ind["chaikin"].iloc[30, 0] == pytest.approx(0.0)                     # close in the middle of the range
    f = CT.indicators(flat, flat, flat, flat, vol)
    assert f["rsi"]["A"].isna().all() and f["macd"].iloc[-1, 0] == pytest.approx(0.0)
    for j in ("sma_3", "sma_200", "boll_low", "boll_mid", "boll_high"):
        assert f[j].iloc[-1, 0] == pytest.approx(1.0)
    assert f["boll_width"].iloc[-1, 0] == pytest.approx(0.0) and f["macd_diff_signal"].iloc[-1, 0] == pytest.approx(0.0)
    hi = CT.indicators(up, up, up - 1.0, up, vol)                       # closes at the high every day
    assert hi["chaikin"].iloc[30, 0] == pytest.approx(1.0)
    lo = CT.indicators(up, up + 1.0, up, up, vol)                       # closes at the low every day
    assert lo["chaikin"].iloc[30, 0] == pytest.approx(-1.0)


def test_rsi_uses_simple_averages_of_gains_and_losses():
    c = np.array([10.0, 11, 10, 12, 11, 13, 12, 14, 13, 15, 14, 16, 15, 17, 16])   # +1, -1, +2, -1, ...
    r = CT.rsi(frame(c, days(len(c))))
    d = np.diff(c)
    g, l_ = d.clip(min=0).mean(), (-d).clip(min=0).mean()
    assert r.iloc[-1, 0] == pytest.approx(100 - 100 / (1 + g / l_))


# ------------------------------------------------------------------ cross sections
def test_rank_scale_maps_member_ranks_into_minus_half_half():
    idx = weeks(2)
    z = pd.DataFrame({"A": [1.0, 5.0], "B": [2.0, np.nan], "C": [3.0, np.nan], "D": [np.nan, 1.0], "E": [9.0, 9.0]},
                     index=idx)
    mem = pd.DataFrame({"A": [True, True], "B": [True, True], "C": [True, True], "D": [True, False],
                        "E": [False, False]}, index=idx)
    s = CT.rank_scale(z, mem)
    assert list(s.iloc[0, :4]) == [-0.5, 0.0, 0.5, 0.0] and np.isnan(s.iloc[0, 4])  # D has no value: middle rank
    assert list(s.iloc[1, :3]) == [0.0, 0.0, 0.0] and s.iloc[1, 3:].isna().all()     # one value only: middle rank
    t = CT.rank_scale(pd.DataFrame({"A": [1.0], "B": [1.0], "C": [2.0]}, index=idx[:1]),
                      pd.DataFrame(True, index=idx[:1], columns=list("ABC")))
    assert list(t.iloc[0]) == [-0.25, -0.25, 0.5]                                     # ties share their rank


def test_estimation_target_uses_previous_members_truncates_and_demeans():
    idx = weeks(1)
    cols = [f"C{i:03d}" for i in range(201)]
    ret = pd.DataFrame([np.r_[np.linspace(-0.1, 0.1, 200), 50.0]], index=idx, columns=cols)
    mem = pd.DataFrame(True, index=idx, columns=cols)
    mem["C000"] = False
    y = CT.estimation_target(ret, mem)
    assert np.isnan(y.iloc[0, 0]) and y.iloc[0].mean() == pytest.approx(0.0, abs=1e-12)
    raw = ret.iloc[0, 1:]                                             # the members: C001..C200
    lo, hi = raw.quantile(0.005), raw.quantile(0.995)
    assert hi < 1.0 and y.iloc[0, -1] == pytest.approx(hi - raw.clip(lower=lo, upper=hi).mean())  # 50.0 is cut


def test_weekly_slopes_recover_a_known_line_and_need_enough_members():
    idx = weeks(3)
    cols = [f"C{i:02d}" for i in range(30)]
    x = pd.DataFrame(np.tile(np.linspace(-0.5, 0.5, 30), (3, 1)), index=idx, columns=cols)
    y = 0.02 + 0.1 * x
    y.iloc[2, 6:] = np.nan                                            # only 6 members with a return in week 3
    a, b = CT.weekly_slopes(y, {"j": x}, min_obs=25)
    assert b.iloc[0, 0] == pytest.approx(0.1) and a.iloc[0, 0] == pytest.approx(0.02)
    assert np.isnan(b.iloc[2, 0]) and np.isnan(a.iloc[2, 0])
    a0, b0 = CT.weekly_slopes(y, {"j": x * 0.0}, min_obs=25)          # no spread in the regressor: no slope
    assert b0.iloc[:2, 0].isna().all()


# ------------------------------------------------------------------ elastic net
def _kkt(G, c, th, lam, alpha):
    grad = G @ th - c + lam * alpha + lam * (1 - alpha) * th
    pos = th > 0
    return np.allclose(grad[pos], 0.0, atol=1e-9) and bool((grad[~pos] >= -1e-9).all())


def test_enet_nonneg_meets_the_optimality_conditions():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 6))
    X[:, 5] = X[:, 4]                                                   # two identical columns
    X = (X - X.mean(0)) / X.std(0)
    y = X @ np.array([0.5, -0.4, 0.0, 0.2, 0.3, 0.0]) + rng.normal(size=400)
    y = (y - y.mean()) / y.std()
    G, c = X.T @ X / 400, X.T @ y / 400
    for lam in (0.5 * c.max(), 0.05, 1e-4):
        th = CT.enet_nonneg(G, c, lam, 0.5)
        assert (th >= 0).all() and _kkt(G, c, th, lam, 0.5)
    th = CT.enet_nonneg(G, c, 1e-4, 0.5)
    assert th[1] == 0.0 and th[4] == pytest.approx(th[5]) and th[4] > 0   # negative effect excluded, twins share
    assert not CT.enet_nonneg(G, c, c.max() / 0.5 * 1.0001, 0.5).any()    # above lambda_max: every coefficient 0


def test_enet_select_keeps_positive_forecasts_and_can_select_nothing():
    rng = np.random.default_rng(1)
    n = 3000
    s = rng.normal(size=n)
    y = 0.3 * s + rng.normal(size=n)
    B = np.column_stack([np.ones(n), s, y])
    e = rng.normal(size=n)
    e_orth = e - B @ np.linalg.lstsq(B, e, rcond=None)[0]             # unrelated to the return and to s
    F = np.column_stack([s, -s, e_orth, np.full(n, 2.0)])
    assert list(CT.enet_select(F, y)) == [0]                           # constant column 3 is ignored
    Fo = rng.normal(size=(n, 3))
    A = np.column_stack([np.ones(n), Fo])
    e = rng.normal(size=n)
    yo = e - A @ np.linalg.lstsq(A, e, rcond=None)[0]                  # exactly uncorrelated with every forecast
    assert len(CT.enet_select(Fo, yo)) == 0
    assert list(CT.enet_select(-F[:, :2], y)) == [1]                   # -(-s) is positively related again
    assert len(CT.enet_select(F[:5], y[:5])) == 0                      # too few rows


# ------------------------------------------------------------------ CTREND
def synthetic_weekly(n_weeks=70, n_names=40, seed=5, planted="j0"):
    rng = np.random.default_rng(seed)
    idx = weeks(n_weeks)
    cols = [f"C{i:02d}" for i in range(n_names)]
    names = ["j0", "j1", "j2"]
    raw = {j: pd.DataFrame(rng.normal(size=(n_weeks, n_names)), index=idx, columns=cols) for j in names}
    mem = pd.DataFrame(True, index=idx, columns=cols)
    z = {j: CT.rank_scale(f, mem) for j, f in raw.items()}
    noise = pd.DataFrame(rng.normal(0, 0.05, (n_weeks, n_names)), index=idx, columns=cols)
    ret = 0.08 * z[planted].shift(1) + noise if planted else noise
    target = CT.estimation_target(ret, mem.shift(1, fill_value=False))
    return z, target, mem


def test_ctrend_recovers_a_planted_indicator():
    z, target, mem = synthetic_weekly()
    fc, sel = CT.ctrend_forecasts(z, target, window=52, min_obs=25)
    # week 0 has no previous rank, so the first 52 regressions are weeks 1..52 and the first forecast is week 52
    assert fc.iloc[:52].isna().all().all() and fc.iloc[52:].notna().all().all()
    assert sel.loc[sel.index[52]:, "j0"].all()
    t = fc.index[-1]
    assert fc.loc[t].rank().corr(z["j0"].loc[t].rank()) > 0.9           # the forecast follows the planted rank


def test_ctrend_forecasts_use_no_future_data():
    z, target, _ = synthetic_weekly(seed=7)
    fc, sel = CT.ctrend_forecasts(z, target, window=52, min_obs=25)
    t0 = fc.index[58]
    z2 = {j: f.copy() for j, f in z.items()}
    t2 = target.copy()
    rng = np.random.default_rng(99)
    late = target.index > t0
    for f in z2.values():
        f.loc[late] = rng.permutation(f.loc[late].to_numpy().ravel()).reshape(f.loc[late].shape)
    t2.loc[late] = rng.normal(0, 1.0, t2.loc[late].shape)
    fc2, sel2 = CT.ctrend_forecasts(z2, t2, window=52, min_obs=25)
    pd.testing.assert_frame_equal(fc.loc[:t0], fc2.loc[:t0])
    pd.testing.assert_frame_equal(sel.loc[:t0], sel2.loc[:t0])
    assert not fc.loc[late].equals(fc2.loc[late])
    t3 = target.copy()
    t3.loc[t0] = -t3.loc[t0]                                           # the week ending at t0 is known at t0 ...
    fc3, _ = CT.ctrend_forecasts(z, t3, window=52, min_obs=25)
    assert not np.allclose(fc3.loc[t0], fc.loc[t0])                    # ... and is in the window at t0
    pd.testing.assert_frame_equal(fc3.loc[:fc.index[57]], fc.loc[:fc.index[57]])


def test_ctrend_skips_weeks_before_from_week_and_refuses_gaps():
    z, target, _ = synthetic_weekly(n_weeks=60)
    fc, _ = CT.ctrend_forecasts(z, target, window=52, min_obs=25, from_week=target.index[55])
    assert fc.iloc[:55].isna().all().all() and fc.iloc[55:].notna().all().all()
    gap = target.drop(target.index[30])
    with pytest.raises(ValueError, match="consecutive"):
        CT.ctrend_forecasts({j: f.drop(f.index[30]) for j, f in z.items()}, gap)
    thin = target.copy()
    thin.iloc[40, 20:] = np.nan                                         # 20 returns < 25: no regression that week
    fc_thin, _ = CT.ctrend_forecasts(z, thin, window=52, min_obs=25)
    assert fc_thin.isna().all().all()                                  # every window up to week 59 contains it


def test_legs_rank_at_sunday_closes_and_hold_for_a_week():
    idx = days(14, "2024-01-01")                                       # Monday; Sundays are the 7th and 14th
    cols = [f"C{i}USDT" for i in range(10)]
    sun = idx[idx.dayofweek == 6]
    fc = pd.DataFrame(np.tile(np.arange(10.0), (2, 1)), index=sun, columns=cols)
    mem = pd.DataFrame(True, index=sun, columns=cols)
    mem.loc[sun[1], "C9USDT"] = False                                  # not a member on the second Sunday
    long_, short = CT.legs(fc, mem, idx)
    assert long_.loc[sun[0]].sum() == 2 and long_.loc[sun[0], ["C8USDT", "C9USDT"]].all()
    assert short.loc[sun[0], ["C0USDT", "C1USDT"]].all() and short.loc[sun[0]].sum() == 2
    assert not long_.loc[: ts("2024-01-06")].any().any()               # nothing before the first Sunday
    assert long_.loc[ts("2024-01-10"), "C9USDT"] and not long_.loc[sun[1], "C9USDT"]
    assert long_.loc[sun[1], ["C7USDT", "C8USDT"]].all() and long_.loc[sun[1]].sum() == 2   # 9 members ranked
    close = pd.DataFrame(1.0, index=idx, columns=cols)
    W = CT.weights(long_, short, close, min_names=2)
    assert W.loc[sun[0], "C9USDT"] == pytest.approx(0.25) and W.loc[sun[0], "C0USDT"] == pytest.approx(-0.25)
    assert CT.weights(long_, short, close).loc[sun[0]].abs().sum() == 0   # fewer than 5 names per leg: flat


# ------------------------------------------------------------------ checks and runner
def test_candidate_checks_need_every_condition():
    good = {"excess": {"sharpe": 2.5, "max_drawdown": -0.1}, "excess_costs_x2": {"total_return": 0.2},
            "regimes": {k: {"sharpe": 0.5} for k in ("bull", "bear", "range")},
            "benchmarks_same_window": {"b": {"sharpe": 1.0}}, "dsr_program_null_variance": 0.97,
            "sharpe_halves": [1.0, 2.0], "decisions": {"rebalances_with_positions": 130}}
    assert all(R23.checks(good).values())
    bad = json.loads(json.dumps(good))
    bad["decisions"]["rebalances_with_positions"] = 129
    assert not R23.checks(bad)["rebalances_ge_130"]
    bad = json.loads(json.dumps(good))
    bad["regimes"]["bear"]["sharpe"] = -0.01
    assert not R23.checks(bad)["sharpe_ge_0_bull_bear_range"]


def test_preregistered_constants():
    assert (CT.WINDOW, CT.MIN_OBS, CT.TRUNC, CT.ALPHA, CT.N_LAMBDA, CT.LAMBDA_RATIO) == (
        52, 25, (0.005, 0.995), 0.5, 100, 1e-4)
    assert (CT.Q, CT.LEG, CT.MIN_NAMES, CT.SMA) == (0.2, 0.5, 5, (3, 5, 10, 20, 50, 100, 200))
    assert (R23.TRAIN_START, R23.FIRST_DECISION, R23.START, R23.LAST_DAY) == (
        ts("2020-01-01"), ts("2022-06-05"), ts("2022-06-06"), ts("2025-05-31"))
    assert (R23.MIN_REBALANCES, R23.BAND_REL) == (130, 0.20)


def synthetic_d(n_contracts=30, seed=11):
    idx = pd.date_range("2019-09-01", "2025-05-31", freq="1D", tz=UTC)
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
    sun = CT.sundays(idx[(idx >= R23.TRAIN_START) & (idx <= R23.LAST_DAY)])
    return dict(p=p, universe=uni, sundays=sun, rf=pd.Series(0.02, index=idx), costs=CostModel(), btc=C["BTCUSDT"],
                fingerprint="test", members=cols[:-1], missing_funding=[])


def test_round23_run_end_to_end_logs_one_trial(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    monkeypatch.setattr(R23, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(metrics_window, "benchmarks_in_window", lambda *a, **k: {})
    d = synthetic_d()
    out, r = R23.run(d)
    assert out["period"] == ("2022-06-06", "2025-05-31") and r.index[0] == R23.START
    assert out["decisions"]["decision_sundays"] == 156 and out["decisions"]["mean_long_names"] == pytest.approx(6.0)
    assert out["facts"]["sundays_in_window"] == 156 and out["facts"]["first_sunday_model_estimable"] == "2021-01-03"
    assert out["n_trials_program"] == 1 and out["selection"]["decision_weeks"] == 156
    assert set(out["checks"]) == {"rebalances_ge_130", "sharpe_ge_1", "dsr_ge_0_95", "both_halves_positive",
                                  "max_dd_within_25pct", "positive_at_costs_x2", "sharpe_ge_0_bull_bear_range",
                                  "beats_benchmarks"}
    lines = [json.loads(x) for x in (tmp_path / "registry.jsonl").read_text().splitlines()]
    assert [x["family"] for x in lines if x.get("type") == "experiment"] == ["R23A"]
    sel, dec = out["selection"], out["decisions"]
    assert sel["weeks_with_empty_selection"] + dec["rebalances_with_positions"] == 156   # no selection: no position
    assert 50 <= out["information_coefficient"]["weeks"] <= dec["rebalances_with_positions"]
    assert out["gross_split"]["short"]["funding_received"] > 0         # shorts receive positive funding
    json.dumps(out, default=str)
    summ = R23.write_outputs(out, r)
    assert summ["family"] == "R23A" and (tmp_path / "results" / "R23A_daily.csv").exists()


def test_round23_refuses_traded_contracts_without_funding(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    d = synthetic_d()
    d["p"].funding = d["p"].funding.drop(columns=["C00USDT"])
    with pytest.raises(SystemExit, match="no funding data"):
        R23.run(d, log=False)
    assert not (tmp_path / "registry.jsonl").exists()


def test_round23_refuses_to_run_without_preregistration_and_is_never_rerun(monkeypatch, tmp_path):
    monkeypatch.setattr(R23, "preregistered", lambda: False)
    with pytest.raises(SystemExit, match="not pre-registered"):
        R23.main([])
    monkeypatch.setattr(R23, "preregistered", lambda: True)
    monkeypatch.setattr(R23, "_done", lambda: True)
    monkeypatch.setattr(R23, "load_r23a", lambda: pytest.fail("a logged family must not load or run again"))
    assert R23.main([]) == 0
