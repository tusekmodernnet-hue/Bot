"""Round 29 building blocks on cases with known answers, and the runner end to end on a synthetic panel
(R29A: the network adoption factor NET, growth of addresses with a balance)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cqs import config
from cqs.backtest.costs import CostModel
from cqs.data import coinmetrics as CM
from cqs.data import guard
from cqs.research import metrics_window
from cqs.research import run_round29 as R29
from cqs.strategies import network as NET

UTC = "UTC"


def ts(s):
    return pd.Timestamp(s, tz=UTC)


def days(n, start="2022-01-01"):
    return pd.date_range(start, periods=n, freq="1D", tz=UTC)


# ------------------------------------------------------------------ data
def test_metric_rows_parse_values_and_drop_the_holdout():
    rows = [{"asset": "eth", "time": "2025-05-31T00:00:00.000000000Z", "AdrBalCnt": "100"},
            {"asset": "eth", "time": "2025-06-01T00:00:00.000000000Z", "AdrBalCnt": "101"},
            {"asset": "ada", "time": "2025-05-30T00:00:00.000000000Z", "AdrBalCnt": ""},
            {"asset": "ada", "time": "2025-05-29T00:00:00.000000000Z"}]
    df = CM.metric_rows(rows, CM.ADR_BAL)
    assert list(df["day"]) == [ts("2025-05-31"), ts("2025-05-30"), ts("2025-05-29")]
    assert df["value"].iloc[0] == 100.0 and df["value"].iloc[1:].isna().all()


def test_fetch_metric_never_asks_past_the_last_research_day(monkeypatch):
    asked = []

    def fake_pages(url, sources):
        asked.append(url)
        return iter([{"asset": "eth", "time": "2025-05-31T00:00:00Z", "AdrBalCnt": "5"}])

    monkeypatch.setattr(CM, "_pages", fake_pages)
    df = CM.fetch_metric([f"a{i}" for i in range(CM.BATCH + 1)], CM.ADR_BAL)
    assert len(asked) == 2 and all("end_time=2025-05-31" in u and "metrics=AdrBalCnt" in u for u in asked)
    assert len(df) == 2
    with pytest.raises(guard.HoldoutAccessError):
        CM.fetch_metric(["eth"], CM.ADR_BAL, end="2025-07-01")


def test_download_asks_only_for_assets_in_the_community_catalog(monkeypatch, tmp_path):
    monkeypatch.setattr(CM, "root", lambda: tmp_path)
    monkeypatch.setattr(CM, "catalog_assets", lambda metric, sources=None: ["ada", "eth"])
    got = {}

    def fake_fetch(assets, metric, sources=None, start=CM.FIRST_DAY, end=None):
        got["assets"] = assets
        return pd.DataFrame({"asset": ["eth"], "day": [ts("2025-05-31")], "value": [7.0]})

    monkeypatch.setattr(CM, "fetch_metric", fake_fetch)
    man = CM.download_addresses(["sol", "eth", "ada", "eth"], log=lambda *_: None)
    assert got["assets"] == ["ada", "eth"] and man["assets_asked"] == 3 and man["assets_with_data"] == 1
    assert CM.load_addresses()["value"].tolist() == [7.0]


# ------------------------------------------------------------------ signal
def test_counts_wide_fills_missing_days_with_nan():
    rows = pd.DataFrame({"asset": ["a", "a", "b"], "day": [ts("2022-01-01"), ts("2022-01-03"), ts("2022-01-02")],
                         "value": [1.0, 3.0, 2.0]})
    w = NET.counts_wide(rows, ["a", "b", "c"])
    assert list(w.index) == list(days(3)) and list(w.columns) == ["a", "b", "c"]
    assert np.isnan(w.loc[ts("2022-01-02"), "a"]) and w["c"].isna().all()


def test_growth_uses_the_counts_of_t_minus_1_and_t_minus_8():
    idx = days(20)
    c = pd.DataFrame({"a": np.arange(1.0, 21.0)}, index=idx)          # count stamped day i = i + 1
    g = NET.growth(c)
    t = idx[10]                                                         # usable: stamps 9 (10) and 2 (3)
    assert g.loc[t, "a"] == pytest.approx(10.0 / 3.0 - 1.0)
    assert g.iloc[:8]["a"].isna().all() and np.isfinite(g.iloc[8]["a"])


def test_growth_is_nan_for_missing_non_positive_or_frozen_counts():
    idx = days(20)
    c = pd.DataFrame({"miss": np.arange(1.0, 21.0), "zero": np.arange(1.0, 21.0), "flat": 5.0,
                      "flat_then_up": [5.0] * 12 + [6.0] * 8}, index=idx)
    c.loc[idx[2], "miss"] = np.nan
    c.loc[idx[9], "zero"] = 0.0
    g = NET.growth(c)
    t = idx[10]
    assert np.isnan(g.loc[t, "miss"]) and np.isnan(g.loc[t, "zero"])
    assert g["flat"].isna().all()                                       # never changes: always frozen
    assert np.isnan(g.loc[idx[12], "flat_then_up"])                     # stamps 4..11 all equal
    assert g.loc[idx[13], "flat_then_up"] == pytest.approx(0.2)         # stamp 12 = 6 vs stamp 5 = 5


def test_growth_at_t_ignores_counts_stamped_t_or_later():
    rng = np.random.default_rng(3)
    idx = days(60)
    c = pd.DataFrame(np.exp(np.cumsum(rng.normal(0, 0.01, (60, 4)), axis=0)) * 1000, index=idx,
                     columns=list("abcd"))
    g = NET.growth(c)
    t = idx[40]
    c2 = c.copy()
    c2.loc[t:] = c2.loc[t:] * rng.uniform(0.5, 2.0, c2.loc[t:].shape)
    g2 = NET.growth(c2)
    pd.testing.assert_frame_equal(g.loc[:t], g2.loc[:t])


def test_contract_signal_maps_each_contract_to_its_asset():
    idx = days(3)
    sa = pd.DataFrame({"eth": [0.1, 0.2, 0.3]}, index=idx)
    s = NET.contract_signal(sa, {"ETHUSDT": "eth", "XUSDT": "x"}, idx)
    assert s["ETHUSDT"].tolist() == [0.1, 0.2, 0.3] and s["XUSDT"].isna().all()


def test_legs_take_the_top_and_bottom_30pct_at_sunday_closes_and_hold_a_week():
    idx = pd.date_range("2022-01-02", periods=14, freq="1D", tz=UTC)    # Sunday 2022-01-02 .. Saturday 01-15
    cols = [f"C{i:02d}" for i in range(20)]
    sig = pd.DataFrame(np.tile(np.arange(20.0), (14, 1)), index=idx, columns=cols)
    sig.iloc[7] = sig.iloc[7].to_numpy()[::-1]                          # second Sunday: order reversed
    mem = pd.DataFrame(True, index=idx, columns=cols)
    lo, sh = NET.legs(sig, mem, idx)
    assert lo.iloc[0].sum() == 6 and sh.iloc[0].sum() == 6              # pct > 0.7: ranks 15..20; <= 0.3: 1..6
    assert lo.iloc[0][cols[14:]].all() and sh.iloc[0][cols[:6]].all()
    pd.testing.assert_series_equal(lo.iloc[6], lo.iloc[0], check_names=False)   # held until Saturday
    assert lo.iloc[7][cols[:6]].all() and sh.iloc[7][cols[14:]].all()   # the next Sunday re-ranks
    mem.loc[idx[7], cols[:6]] = False                                   # 14 members with a signal: no legs
    lo, sh = NET.legs(sig, mem, idx)
    assert not lo.iloc[7:].any().any() and not sh.iloc[7:].any().any()


def test_weights_are_equal_within_each_leg_and_need_min_names():
    idx = days(2)
    cols = list("abcdefghij")
    lo = pd.DataFrame(False, index=idx, columns=cols)
    sh = lo.copy()
    lo[list("abcd")] = True
    sh[list("ghij")] = True
    close = pd.DataFrame(1.0, index=idx, columns=cols)
    W = NET.weights(lo, sh, close)
    assert W.loc[idx[0], list("abcd")].tolist() == [0.125] * 4 and W.loc[idx[0], list("ghij")].tolist() == [-0.125] * 4
    close.loc[idx[1], "a"] = np.nan                                     # only 3 long names with a bar
    assert (NET.weights(lo, sh, close).loc[idx[1]] == 0).all()


# ------------------------------------------------------------------ runner
def test_candidate_checks_need_every_condition():
    good = {"excess": {"sharpe": 2.5, "max_drawdown": -0.1}, "excess_costs_x2": {"total_return": 0.2},
            "regimes": {k: {"sharpe": 0.5} for k in ("bull", "bear", "range")},
            "benchmarks_same_window": {"b": {"sharpe": 1.0}}, "dsr_program_null_variance": 0.97,
            "sharpe_halves": [1.0, 2.0], "decisions": {"rebalances_with_positions": 200}}
    assert all(R29.checks(good).values())
    bad = json.loads(json.dumps(good))
    bad["decisions"]["rebalances_with_positions"] = 199
    assert not R29.checks(bad)["rebalances_ge_200"]
    bad = json.loads(json.dumps(good))
    bad["dsr_program_null_variance"] = 0.94
    assert not R29.checks(bad)["dsr_ge_0_95"]
    bad = json.loads(json.dumps(good))
    bad["benchmarks_same_window"]["b"]["sharpe"] = 2.6
    assert not R29.checks(bad)["beats_benchmarks"]


def test_preregistered_constants():
    assert (NET.Q, NET.LEG, NET.MIN_MEMBERS, NET.MIN_NAMES, NET.LOOKBACK, NET.DELAY) == (0.30, 0.5, 15, 4, 7, 1)
    assert (R29.FIRST_DECISION, R29.START, R29.LAST_DAY) == (ts("2021-01-10"), ts("2021-01-11"), ts("2025-05-31"))
    assert (R29.MIN_REBALANCES, R29.BAND_REL, R29.SHARPE_MIN, R29.DSR_MIN, R29.DD_MIN) == (200, 0.20, 1.0, 0.95, -0.25)
    assert CM.ADR_BAL == "AdrBalCnt"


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
    assets = [c[:-4].lower() for c in cols[:-1]]
    counts = pd.DataFrame(np.exp(np.cumsum(rng.normal(0.001, 0.01, (len(idx), len(assets))), axis=0)) * 1e5,
                          index=idx, columns=assets)
    asset_of = dict(zip(cols[:-1], assets))
    sig = NET.contract_signal(NET.growth(counts), asset_of, idx)
    return dict(p=p, universe=uni, signal=sig, counts=counts, asset_of=asset_of, rf=pd.Series(0.02, index=idx),
                costs=CostModel(), btc=C["BTCUSDT"], fingerprint="test", members_all=cols[:-1], mapped=asset_of,
                members_count=uni.sum(axis=1), missing_funding=[])


def test_round29_run_end_to_end_logs_one_trial(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    monkeypatch.setattr(R29, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(metrics_window, "benchmarks_in_window", lambda *a, **k: {})
    d = synthetic_d()
    out, r = R29.run(d)
    assert out["period"] == ("2021-01-11", "2025-05-31") and r.index[0] == R29.START
    dec = out["decisions"]
    assert dec["decision_sundays"] == 229 and dec["rebalances_with_positions"] == 229
    assert dec["mean_long_names"] == pytest.approx(9.0) and dec["mean_short_names"] == pytest.approx(9.0)
    assert out["facts"]["decision_sundays"] == 229 and out["facts"]["sundays_with_min_members"] == 229
    assert out["n_trials_program"] == 1
    assert set(out["checks"]) == {"rebalances_ge_200", "sharpe_ge_1", "dsr_ge_0_95", "both_halves_positive",
                                  "max_dd_within_25pct", "positive_at_costs_x2", "sharpe_ge_0_bull_bear_range",
                                  "beats_benchmarks"}
    lines = [json.loads(x) for x in (tmp_path / "registry.jsonl").read_text().splitlines()]
    assert [x["family"] for x in lines if x.get("type") == "experiment"] == ["R29A"]
    assert out["information_coefficient"]["weeks"] == 228              # the last week ends after 2025-05-31
    assert out["gross_split"]["short"]["funding_received"] > 0         # shorts receive positive funding
    json.dumps(out, default=str)
    summ = R29.write_outputs(out, r)
    assert summ["family"] == "R29A" and (tmp_path / "results" / "R29A_daily.csv").exists()


def test_round29_weights_start_at_the_first_decision_and_use_no_later_counts(monkeypatch):
    d = synthetic_d(seed=4)
    W = R29.build_weights(d)
    assert (W.loc[:R29.FIRST_DECISION - pd.Timedelta(days=1)] == 0).all().all()
    assert (W.loc[R29.FIRST_DECISION] != 0).any()
    t = pd.Timestamp("2023-03-05", tz=UTC)                              # a Sunday
    d2 = synthetic_d(seed=4)
    rng = np.random.default_rng(1)
    c2 = d2["counts"].copy()
    c2.loc[t:] = c2.loc[t:] * rng.uniform(0.5, 2.0, c2.loc[t:].shape)   # counts stamped t or later change
    d2["signal"] = NET.contract_signal(NET.growth(c2), d2["asset_of"], d2["p"].close.index)
    W2 = R29.build_weights(d2)
    pd.testing.assert_frame_equal(W.loc[:t], W2.loc[:t])


def test_round29_refuses_traded_contracts_without_funding(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    d = synthetic_d()
    d["p"].funding = d["p"].funding.drop(columns=["C00USDT"])
    with pytest.raises(SystemExit, match="no funding data"):
        R29.run(d, log=False)
    assert not (tmp_path / "registry.jsonl").exists()


def test_round29_refuses_to_run_without_preregistration_and_is_never_rerun(monkeypatch):
    monkeypatch.setattr(R29, "preregistered", lambda: False)
    with pytest.raises(SystemExit, match="not pre-registered"):
        R29.main([])
    monkeypatch.setattr(R29, "preregistered", lambda: True)
    monkeypatch.setattr(R29, "_done", lambda: True)
    monkeypatch.setattr(R29, "load_r29a", lambda: pytest.fail("a logged family must not load or run again"))
    assert R29.main([]) == 0
