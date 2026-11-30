"""Round 22 building blocks on cases with known answers, and the runner end to end on a synthetic panel
(R22A: following the positions of Binance's top traders)."""

from __future__ import annotations

import json
import zipfile
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cqs import config
from cqs.backtest.costs import CostModel
from cqs.data import archive, guard, store
from cqs.data import positioning as POS
from cqs.research import metrics_window
from cqs.research import run_round22 as R22
from cqs.strategies import top_traders as TT

UTC = "UTC"


def ts(s):
    return pd.Timestamp(s, tz=UTC)


def days(n, start="2022-01-01"):
    return pd.date_range(start, periods=n, freq="1D", tz=UTC)


# ------------------------------------------------------------------ data
def test_metrics_keys_are_kept_by_date_and_a_holdout_end_is_refused():
    k = "data/futures/um/daily/metrics/AUSDT/AUSDT-metrics-{}.zip"
    keys = [k.format(d) for d in ("2021-11-30", "2021-12-01", "2025-05-31", "2025-06-01")] + ["x.CHECKSUM"]
    assert POS.keys_between(keys, "2021-12-01", "2025-05-31") == [k.format("2021-12-01"), k.format("2025-05-31")]
    with pytest.raises(guard.HoldoutAccessError):
        POS.keys_between(keys, "2021-12-01", "2025-06-01")
    with pytest.raises(guard.HoldoutAccessError):
        POS.check_end("2026-01-01")


def _metrics_zip(path, rows):
    lines = ["create_time,symbol,sum_open_interest,sum_open_interest_value,count_toptrader_long_short_ratio,"
             "sum_toptrader_long_short_ratio,count_long_short_ratio,sum_taker_long_short_vol_ratio"]
    for t, ratio in rows:
        lines.append(f"{t},AUSDT,1,1,1.0,{ratio},2.0,1.0")
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(path.with_suffix(".csv").name, "\n".join(lines) + "\n")
    return path


def test_build_downloads_only_development_days_and_writes_the_store_file(monkeypatch, tmp_path):
    k = "data/futures/um/daily/metrics/AUSDT/AUSDT-metrics-{}.zip"
    keys = [k.format(d) for d in ("2025-05-30", "2025-05-31", "2025-06-01")]
    asked = []
    monkeypatch.setattr(archive, "list_files", lambda spec, sym, period: keys)

    def fake_download(ks, workers=12):
        asked.extend(ks)
        out = []
        for key in ks:
            day = key[-14:-4]
            rows = [(f"{day} 00:00:00", 1.5), (f"{day} 23:55:00", 2.5)]
            if day == "2025-05-31":
                rows.append(("2025-06-01 00:00:00", 9.9))              # a stray holdout row is dropped
            out.append(_metrics_zip(tmp_path / "raw" / key, rows))
        return out
    monkeypatch.setattr(archive, "download_many", fake_download)
    monkeypatch.setattr(store, "parquet_path", lambda market, ds, sym, interval=None: tmp_path / "pq" / sym / "all.parquet")
    path = POS.build("AUSDT", "2025-05-01", "2025-05-31")
    assert asked == keys[:2]                                            # the holdout file is never requested
    df = pd.read_parquet(path)
    assert len(df) == 4 and df["create_time"].max() < config.HOLDOUT_START
    man = json.loads(path.with_suffix(".manifest.json").read_text())
    assert man["requested"] == ["2025-05-01", "2025-05-31"] and len(man["sources"]) == 2
    asked.clear()
    assert POS.build("AUSDT", "2025-05-01", "2025-05-31") == path and asked == []   # an existing file is kept


def test_daily_means_and_snapshot_counts(monkeypatch):
    t = pd.to_datetime(["2024-01-01 00:00", "2024-01-01 12:00", "2024-01-01 23:55", "2024-01-02 00:00"], utc=True)
    m = pd.DataFrame({"create_time": t, "sum_toptrader_long_short_ratio": [1.0, np.nan, 3.0, np.nan],
                      "count_long_short_ratio": [2.0, 2.0, 2.0, 4.0], "count_toptrader_long_short_ratio": 1.0,
                      "sum_taker_long_short_vol_ratio": 1.0})
    monkeypatch.setattr(store, "load_metrics", lambda sym, start=None, end=None: m)
    d = POS.daily("AUSDT")
    assert d.loc[ts("2024-01-01"), "sum_toptrader_long_short_ratio"] == 2.0          # mean of the values only
    assert list(d["snapshots"]) == [3, 1] and d.loc[ts("2024-01-02"), "count_long_short_ratio"] == 4.0
    n = d[POS.count_column("sum_toptrader_long_short_ratio")]
    assert list(n) == [2, 0] and np.isnan(d.loc[ts("2024-01-02"), "sum_toptrader_long_short_ratio"])
    assert list(d[POS.count_column("count_long_short_ratio")]) == [3, 1]


# ------------------------------------------------------------------ signal and legs
def test_log_ratio_drops_thin_days_and_non_positive_ratios():
    # day 2 has 288 rows but only 100 with a value of the ratio (the archive's empty fields): not a valid day
    dd = pd.DataFrame({TT.COLUMN: [2.0, 2.0, 0.0, 2.0], POS.count_column(TT.COLUMN): [288, 100, 288, 144],
                       "snapshots": [288, 288, 288, 288]}, index=days(4))
    x = TT.log_ratio(dd)
    assert x.iloc[0] == pytest.approx(np.log(2.0)) and np.isnan(x.iloc[1]) and np.isnan(x.iloc[2])
    assert x.iloc[3] == pytest.approx(np.log(2.0))


def test_sentiment_index_is_the_z_score_of_the_weekly_mean():
    x = pd.DataFrame({"A": [0.0, 1.0, 2.0, 3.0, 1.0, 0.0]}, index=days(6))
    si = TT.sentiment_index(x, week=2, min_week=2, lookback=3, min_lookback=3)
    # weekly means: nan, .5, 1.5, 2.5, 2.0, .5
    assert np.isnan(si.iloc[2, 0])                                     # only 2 weekly values so far
    assert si.iloc[3, 0] == pytest.approx(1.0)                         # (2.5 - 1.5) / 1
    assert si.iloc[4, 0] == pytest.approx(0.0)                         # 2.0 is the mean of (1.5, 2.5, 2.0)
    w = np.array([2.5, 2.0, 0.5])
    assert si.iloc[5, 0] == pytest.approx((0.5 - w.mean()) / w.std(ddof=1))
    flat = TT.sentiment_index(pd.DataFrame({"A": [1.0] * 6}, index=days(6)), 2, 2, 3, 3)
    assert flat["A"].isna().all()                                      # no deviation gives no signal


def test_legs_rank_at_sunday_closes_and_hold_for_a_week():
    idx = days(14, "2024-01-01")                                       # Monday; Sundays are the 7th and 14th
    cols = [f"C{i}USDT" for i in range(10)]
    si = pd.DataFrame(np.tile(np.arange(10) / 9.0, (14, 1)), index=idx, columns=cols)
    uni = pd.DataFrame(True, index=idx, columns=cols)
    long_, short = TT.legs(uni, si)
    sun = ts("2024-01-07")
    assert long_.loc[sun].sum() == 2 and long_.loc[sun, ["C8USDT", "C9USDT"]].all()
    assert short.loc[sun, ["C0USDT", "C1USDT"]].all() and short.loc[sun].sum() == 2
    assert not long_.loc[: ts("2024-01-06")].any().any()               # nothing before the first Sunday
    assert long_.loc[ts("2024-01-10"), "C9USDT"]                       # kept until the next Sunday
    close = pd.DataFrame(1.0, index=idx, columns=cols)
    W = TT.weights(long_, short, close, min_names=2)
    assert W.loc[sun, "C9USDT"] == pytest.approx(0.25) and W.loc[sun, "C0USDT"] == pytest.approx(-0.25)
    assert TT.weights(long_, short, close).loc[sun].abs().sum() == 0  # fewer than 5 names per leg: flat


def test_windows_start_100_days_before_the_first_membership():
    idx = days(1300, "2021-12-01")
    uni = pd.DataFrame(False, index=idx, columns=["AUSDT", "BUSDT", "CUSDT"])
    uni.loc[ts("2023-06-01"):ts("2023-07-01"), "AUSDT"] = True
    uni.loc[ts("2022-01-05"):, "BUSDT"] = True
    uni.loc[ts("2022-01-05"):ts("2022-12-31"), "CUSDT"] = True           # a member only before START
    w = R22.windows(uni).set_index("symbol")
    assert w.loc["AUSDT", "start"] == "2023-02-21" and w.loc["AUSDT", "end"] == "2023-07-09"
    assert w.loc["BUSDT", "start"] == "2022-12-03" and w.loc["BUSDT", "end"] == "2025-05-31"
    assert "CUSDT" not in w.index


def test_sunday_correlations_use_the_right_weeks():
    idx = days(70, "2023-03-01")
    cols = [f"C{i:02d}USDT" for i in range(12)]
    rng = np.random.default_rng(3)
    O = pd.DataFrame(np.exp(rng.normal(0, 0.05, (len(idx), len(cols))).cumsum(axis=0)), index=idx, columns=cols)
    C = O * np.exp(rng.normal(0, 0.02, O.shape))
    uni = pd.DataFrame(True, index=idx, columns=cols)
    fwd = O.shift(-8) / O.shift(-1) - 1.0                                # Monday open -> next Monday open
    past = C / O.shift(6) - 1.0                                          # Monday open -> Sunday close
    ic = R22.information_coefficient(fwd.copy(), uni, O)                 # SI equal to the forward return: IC 1
    pw = R22.past_week_correlation(-past, uni, O, C)                     # SI opposite to the past week: -1
    sundays = int(((idx >= R22.START) & (idx.dayofweek == 6) & fwd.notna().all(axis=1).to_numpy()).sum())
    assert ic["weeks"] == sundays and ic["mean"] == pytest.approx(1.0)
    assert pw["mean"] == pytest.approx(-1.0) and pw["share_positive"] == 0.0


# ------------------------------------------------------------------ checks and runner
def test_candidate_checks_need_every_condition():
    good = {"excess": {"sharpe": 2.5, "max_drawdown": -0.1}, "excess_costs_x2": {"total_return": 0.2},
            "regimes": {k: {"sharpe": 0.5} for k in ("bull", "bear", "range")},
            "benchmarks_same_window": {"b": {"sharpe": 1.0}}, "dsr_program_null_variance": 0.97,
            "sharpe_halves": [1.0, 2.0], "decisions": {"rebalances_with_positions": 100}}
    assert all(R22.checks(good).values())
    bad = json.loads(json.dumps(good))
    bad["decisions"]["rebalances_with_positions"] = 99
    assert not R22.checks(bad)["rebalances_ge_100"]
    bad = json.loads(json.dumps(good))
    bad["sharpe_halves"] = [1.0, -0.1]
    assert not R22.checks(bad)["both_halves_positive"]


def test_preregistered_constants():
    assert (TT.COLUMN, TT.WEEK, TT.MIN_WEEK, TT.LOOKBACK, TT.MIN_LOOKBACK) == (
        "sum_toptrader_long_short_ratio", 7, 5, 90, 80)
    assert (TT.Q, TT.LEG, TT.MIN_NAMES, TT.MIN_SNAPSHOTS) == (0.2, 0.5, 5, 144)
    assert (R22.START, R22.LAST_DAY, R22.DATA_START) == (ts("2023-03-13"), ts("2025-05-31"), ts("2021-12-01"))
    assert (R22.MIN_REBALANCES, R22.MIN_COVERAGE, R22.BAND_REL) == (100, 0.70, 0.20)


def synthetic_d(n_contracts=30):
    idx = days(1000, "2022-09-01")
    rng = np.random.default_rng(11)
    cols = [f"C{i:02d}USDT" for i in range(n_contracts)] + ["BTCUSDT"]
    C = pd.DataFrame(np.exp(np.cumsum(rng.normal(0, 0.02, (len(idx), len(cols))), axis=0)), index=idx, columns=cols)
    O = C.shift(1).fillna(C.iloc[0])
    p = SimpleNamespace(open=O, high=np.maximum(O, C), low=np.minimum(O, C), close=C,
                        quote_volume=pd.DataFrame(30e6, index=idx, columns=cols),
                        funding=pd.DataFrame(0.0001, index=idx[1:] + pd.Timedelta(hours=8), columns=cols))
    members = cols[:-1]
    x = pd.DataFrame(rng.normal(0, 0.1, (len(idx), n_contracts)).cumsum(axis=0), index=idx, columns=members)
    si = TT.sentiment_index(x)
    uni = pd.DataFrame(True, index=idx, columns=cols)
    uni["BTCUSDT"] = False
    return dict(p=p, universe=uni, x=x, si=si, rf=pd.Series(0.02, index=idx), costs=CostModel(),
                btc=C["BTCUSDT"], fingerprint="test", members=members, missing_metrics=[], missing_funding=[])


def test_round22_run_end_to_end_logs_one_trial(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    monkeypatch.setattr(R22, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(metrics_window, "benchmarks_in_window", lambda *a, **k: {})
    d = synthetic_d()
    out, r = R22.run(d)
    assert out["period"][0] == "2023-03-13" and r.index[0] == R22.START
    assert out["decisions"]["mean_long_names"] == pytest.approx(6.0) and out["decisions"]["mean_short_names"] == pytest.approx(6.0)
    assert out["facts"]["coverage"] > 0.8 and out["n_trials_program"] == 1
    assert set(out["checks"]) == {"rebalances_ge_100", "sharpe_ge_1", "dsr_ge_0_95", "both_halves_positive",
                                  "max_dd_within_25pct", "positive_at_costs_x2", "sharpe_ge_0_bull_bear_range",
                                  "beats_benchmarks"}
    lines = [json.loads(x) for x in (tmp_path / "registry.jsonl").read_text().splitlines()]
    assert [x["family"] for x in lines if x.get("type") == "experiment"] == ["R22A"]
    assert out["information_coefficient"]["weeks"] > 50 and out["si_vs_past_week_return"]["weeks"] > 50
    assert out["gross_split"]["short"]["funding_received"] > 0         # shorts receive positive funding
    json.dumps(out, default=str)


def test_round22_refuses_traded_contracts_without_funding(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    d = synthetic_d()
    d["p"].funding = d["p"].funding.drop(columns=["C00USDT"])
    with pytest.raises(SystemExit, match="no funding data"):
        R22.run(d, log=False)
    assert not (tmp_path / "registry.jsonl").exists()


def test_round22_refuses_to_run_without_preregistration(monkeypatch):
    monkeypatch.setattr(R22, "preregistered", lambda: False)
    with pytest.raises(SystemExit, match="not pre-registered"):
        R22.main([])


def test_round22_refuses_a_thin_signal(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    monkeypatch.setattr(R22, "preregistered", lambda: True)
    d = synthetic_d()
    d["si"].loc[:, d["si"].columns[15:]] = np.nan                     # half of the members without a signal
    monkeypatch.setattr(R22, "load_r22a", lambda: d)
    with pytest.raises(SystemExit, match="coverage"):
        R22.main([])
    assert not (tmp_path / "registry.jsonl").exists()
