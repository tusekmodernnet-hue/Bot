"""Round 15 building blocks on cases with known answers, a look-ahead mutation test and the runner end to end on
synthetic data (R15A: the funding spread between Binance USDT-M and Deribit perpetuals, BTC and ETH)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from cqs import config
from cqs.strategies import funding_spread as FS

UTC = "UTC"
BINANCE = [b for b, _ in FS.PAIRS.values()]
DERIBIT = [d for _, d in FS.PAIRS.values()]
COLS = BINANCE + DERIBIT


def ts(s):
    return pd.Timestamp(s, tz=UTC)


def days(n, start="2022-01-01"):
    return pd.date_range(start, periods=n, freq="1D", tz=UTC)


# ------------------------------------------------------------------ signal timing
def test_a_rate_is_usable_at_the_first_close_five_minutes_after_it_settled():
    t = pd.DatetimeIndex([ts("2024-01-01 00:00"), ts("2024-01-01 08:00"), ts("2024-01-01 23:55"),
                          ts("2024-01-01 23:56"), ts("2024-01-02 00:00:00.004")])
    # bar 2024-01-01 closes at 2024-01-02 00:00: it knows rates settled up to 23:55; a rate settled at the close
    # itself (or a few ms after it) waits for the next close
    assert list(FS.usable_day(t)) == [ts("2024-01-01")] * 3 + [ts("2024-01-02")] * 2


def test_daily_known_sums_the_rates_known_at_each_close():
    r = pd.Series([1.0, 2.0, 4.0, np.nan, 8.0], index=[ts("2024-01-01 00:00"), ts("2024-01-01 16:00"),
                                                      ts("2024-01-01 23:58"), ts("2024-01-02 08:00"),
                                                      ts("2024-01-04 08:00")])
    k = FS.daily_known(r, days(4, "2024-01-01"))
    assert k.iloc[:2].tolist() == [3.0, 4.0] and np.isnan(k.iloc[2]) and k.iloc[3] == 8.0


def _binance_rates(day_rates: dict, start="2024-01-01") -> pd.Series:
    """Settlements at 00:00, 08:00 and 16:00 (+3 ms, as Binance stamps them) of day k with rate day_rates[k]."""
    t, v = [], []
    for k, rate in day_rates.items():
        for h in (0, 8, 16):
            t.append(ts(start) + pd.Timedelta(days=k, hours=h, milliseconds=3))
            v.append(rate)
    return pd.Series(v, index=pd.DatetimeIndex(t))


def _deribit_rates(n_days: int, rate: float, start="2024-01-01") -> pd.Series:
    t = pd.date_range(start, periods=24 * n_days, freq="1h", tz=UTC)
    return pd.Series(rate, index=t)


def test_spread_is_the_annualised_three_day_mean_and_needs_a_full_window():
    idx = days(7, "2024-01-01")
    b = _binance_rates({k: (k + 1) * 1e-4 for k in range(7) if k != 3})      # no Binance rate known on day 3
    d = _deribit_rates(7, 1e-6)
    s = FS.spread(b, d, idx)
    # day k: Binance 3 x (k + 1) x 1e-4, Deribit 24 x 1e-6
    exp2 = (3e-4 * np.mean([1, 2, 3]) - 24e-6) * 365
    exp6 = (3e-4 * np.mean([5, 6, 7]) - 24e-6) * 365
    assert s.iloc[2] == pytest.approx(exp2) and s.iloc[6] == pytest.approx(exp6)
    assert s.iloc[[0, 1, 3, 4, 5]].isna().all()


# ------------------------------------------------------------------ states and weights
def test_states_enter_above_the_margin_hold_to_half_of_it_and_switch_directly():
    idx = days(12)
    s = pd.Series([np.nan, 0.08, 0.06, 0.046, 0.044, 0.06, -0.08, -0.05, 0.10, np.nan, 0.06, 0.071], index=idx)
    st = FS.states(s, pd.Series(0.02, index=idx), 0.05)
    assert st.tolist() == [0, 1, 1, 1, 0, 0, -1, -1, 1, 0, 0, 1]


def test_states_compare_with_the_t_bill_yield_usable_that_day():
    idx = days(5)
    rf = pd.Series([0.0, 0.05, 0.06], index=idx[[0, 2, 4]])                   # carried forward to the days between
    st = FS.states(pd.Series(0.08, index=idx), rf, 0.05)
    assert st.tolist() == [1, 1, 1, 1, 0]                                     # excess 0.08, 0.08, 0.03, 0.03, 0.02


def test_weights_short_one_venue_long_the_other_and_need_both_bars():
    idx = days(3)
    st = {"BTC": pd.Series([1.0, -1.0, 1.0], index=idx), "ETH": pd.Series([0.0, 1.0, 1.0], index=idx)}
    close = pd.DataFrame(1.0, index=idx, columns=COLS)
    close.loc[idx[2], "BTC-PERPETUAL"] = np.nan
    W = FS.weights(st, close)
    assert W.loc[idx[0]].tolist() == [-0.5, 0.0, 0.5, 0.0]
    assert W.loc[idx[1]].tolist() == [0.5, -0.5, -0.5, 0.5]
    assert W.loc[idx[2]].tolist() == [0.0, -0.5, 0.0, 0.5]
    assert (W.sum(axis=1) == 0).all()


def test_daily_bars_aggregate_hourly_candles_by_utc_day():
    t = pd.date_range("2024-01-01", periods=48, freq="1h", tz=UTC)
    o = np.arange(48.0)
    k = pd.DataFrame({"open_time": t, "open": o, "high": o + 1, "low": o - 1, "close": o + 0.5, "volume": 1.0})
    k = k.drop(index=[5, 30])                                                 # missing hours
    d = FS.daily_bars(k, days(3, "2024-01-01"))
    assert d.iloc[0].tolist() == [0.0, 24.0, -1.0, 23.5, 23.0]
    assert d.iloc[1].tolist() == [24.0, 48.0, 23.0, 47.5, 23.0]
    assert d.iloc[2].isna().all()


def test_r15a_uses_no_future_data():
    rng = np.random.default_rng(5)
    n = 300
    idx = days(n)
    bt = pd.date_range(idx[0], periods=3 * n, freq="8h", tz=UTC) + pd.Timedelta(milliseconds=3)
    dt_ = pd.date_range(idx[0], periods=24 * n, freq="1h", tz=UTC)
    bf = {b: pd.Series(rng.normal(1e-4, 4e-4, len(bt)), index=bt) for b in BINANCE}
    df = {d: pd.Series(rng.normal(0.0, 2e-5, len(dt_)), index=dt_) for d in DERIBIT}
    close = pd.DataFrame(1.0 + rng.uniform(size=(n, len(COLS))), index=idx, columns=COLS)
    rf = pd.Series(rng.uniform(0.0, 0.05, n), index=idx)

    def weights(bf_, df_, close_, rf_):
        spreads = {coin: FS.spread(bf_[b], df_[d], idx) for coin, (b, d) in FS.PAIRS.items()}
        return FS.r15a(spreads, rf_, close_, 0.05)[0]
    base = weights(bf, df, close, rf)
    assert (base != 0).any().any() and (base > 0).any().any() and (base < 0).any().any()
    for cut in idx[10::40]:
        known = cut + pd.Timedelta(days=1) - config.METRICS_DELAY            # last settlement known at cut's close
        bf2 = {k: v.where(v.index <= known, v * rng.uniform(-5, 5, len(v))) for k, v in bf.items()}
        df2 = {k: v.where(v.index <= known, v * rng.uniform(-5, 5, len(v))) for k, v in df.items()}
        c2 = close.copy()
        later = idx > cut
        c2[later] = c2[later] * rng.uniform(0.5, 2.0, c2[later].shape)
        c2[later & (rng.uniform(size=n) < 0.1)] = np.nan
        rf2 = rf.where(~later, rng.uniform(0.0, 0.3, n))
        pd.testing.assert_frame_equal(base[~later], weights(bf2, df2, c2, rf2)[~later])


# ------------------------------------------------------------------ diagnostics
def test_gross_split_attributes_price_and_funding_to_the_position_held():
    from cqs.research import run_round15 as R15
    idx = days(4, "2021-12-31")
    W = pd.DataFrame(0.0, index=idx, columns=COLS)
    W.loc[idx[:3], "BTCUSDT"] = -0.5
    W.loc[idx[:3], "BTC-PERPETUAL"] = 0.5
    O = pd.DataFrame(1.0, index=idx, columns=COLS)
    O["BTCUSDT"] = [100.0, 110.0, 99.0, 99.0]
    O["BTC-PERPETUAL"] = [100.0, 111.0, 100.0, 100.0]
    f = pd.DataFrame({"BTCUSDT": pd.Series([0.01, 0.001, 0.002, 0.003, 0.5], index=[
        ts("2021-12-31 08:00"), ts("2022-01-01 08:00"), ts("2022-01-02 00:00"), ts("2022-01-02 08:00"),
        ts("2022-01-03 08:00")]),                                            # the last one is after the last open
                      "BTC-PERPETUAL": pd.Series([1e-4, 2e-4], index=[ts("2022-01-01 12:00"), ts("2022-01-03 00:00")])})
    g = R15.gross_split(W, O, f, start="2021-01-01", end="2023-01-01")
    assert g["price_binance"]["total"] == pytest.approx(-0.5 * (99 / 110 - 1))
    assert g["price_deribit"]["total"] == pytest.approx(0.5 * (100 / 111 - 1))
    assert g["funding_binance"]["total"] == pytest.approx(0.5 * (0.001 + 0.002 + 0.003))
    assert g["funding_deribit"]["total"] == pytest.approx(-0.5 * (1e-4 + 2e-4))
    assert g["price_binance"]["by_year"] == {"2021": 0.0, "2022": pytest.approx(0.05)}


def test_decision_stats_count_shares_and_entries_by_side():
    from cqs.research import run_round15 as R15
    idx = days(7, "2021-12-30")
    st = {"BTC": pd.Series([0, 1, 1, 0, -1, -1, 1], index=idx, dtype=float)}
    s = R15.decision_stats(st, start="2022-01-01", end="2022-01-04")
    b = s["BTC"]
    assert b["share_short_binance"] == pytest.approx(3 / 7) and b["share_long_binance"] == pytest.approx(2 / 7)
    assert b["share_short_binance_oos"] == pytest.approx(1 / 3) and b["share_long_binance_oos"] == pytest.approx(1 / 3)
    assert b["entries_short_binance"] == 2 and b["entries_long_binance"] == 1


# ------------------------------------------------------------------ runner end to end
@pytest.fixture
def synthetic(monkeypatch, tmp_path):
    from cqs.research import metrics_window
    from cqs.research import run_round15 as R15
    monkeypatch.setattr(metrics_window, "benchmarks_in_window", lambda *a, **k: {})
    monkeypatch.setattr(config, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    monkeypatch.setattr(R15, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(R15, "preregistered", lambda: True)
    rng = np.random.default_rng(0)
    idx = days(1000, "2020-01-01")
    path = {coin: 100 * np.exp(np.cumsum(rng.normal(0, 0.03, len(idx)))) for coin in FS.PAIRS}
    close = pd.DataFrame({**{b: path[c] for c, (b, _) in FS.PAIRS.items()},
                          **{d: path[c] * (1 + rng.normal(0, 1e-3, len(idx))) for c, (_, d) in FS.PAIRS.items()}},
                         index=idx)[COLS]
    close.loc[idx[700]:idx[702], "ETH-PERPETUAL"] = np.nan                  # a gap on one venue
    open_ = close.shift(1).fillna(close).where(close.notna())
    bars = (open_, np.maximum(open_, close) * 1.001, np.minimum(open_, close) * 0.999, close)
    bt = pd.date_range(idx[0], periods=3 * len(idx), freq="8h", tz=UTC)
    dt_ = pd.date_range(idx[0], periods=24 * len(idx), freq="1h", tz=UTC)
    regime = np.where((np.arange(len(bt)) // 180) % 2 == 0, 2e-4, -2e-4)    # 60-day regimes of the spread sign
    bf = {b: pd.Series(regime + rng.normal(0, 1e-4, len(bt)), index=bt) for b in BINANCE}
    df = {d: pd.Series(rng.normal(0, 5e-6, len(dt_)), index=dt_) for d in DERIBIT}
    funding = pd.concat([pd.DataFrame(bf), pd.DataFrame(df)], axis=1, sort=True)
    spreads = {coin: FS.spread(bf[b], df[d], idx) for coin, (b, d) in FS.PAIRS.items()}
    d = dict(bars=bars, funding=funding, spreads=spreads, rf=pd.Series(0.02, index=idx), costs=R15._costs(),
             fingerprint="synthetic", missing_funding=[])
    monkeypatch.setattr(R15, "LOADERS", {"R15A": (lambda: d, R15.LOADERS["R15A"][1])})
    return R15, d


def test_round15_runs_end_to_end_logs_three_trials_and_never_reruns(synthetic, tmp_path):
    from cqs.research import registry
    R15, d = synthetic
    assert R15.main([]) == 0
    out = json.loads((tmp_path / "results" / "R15A.json").read_text())
    names = {f"r15a_funding_spread(margin={m})" for m in (0.025, 0.05, 0.1)}
    assert set(out["variants"]) == names and set(out["decisions"]) == names
    for name, pv in out["variants"].items():
        assert "ruined" not in pv and pv["n_trades"] > 0, name
        dec = out["decisions"][name]
        assert 1.0 <= dec["mean_gross_when_on"] <= 2.0
        for coin in FS.PAIRS:
            assert dec["states"][coin]["entries_short_binance"] > 0 and dec["states"][coin]["entries_long_binance"] > 0
        g = dec["gross_split_oos"]
        assert set(g) == {"price_binance", "price_deribit", "funding_binance", "funding_deribit"}
        assert g["funding_binance"]["total"] > 0                             # it collects the high-funding side
    assert out["walk_forward"]["oos"]["start"] == "2022-01-01" and out["measure"] == "excess over T-bills on margin"
    summ = json.loads((tmp_path / "results" / "R15_summary.json").read_text())
    assert summ["n_trials_program"] == 3 and set(summ["families"]) == {"R15A"}
    assert [r["family"] for r in registry.read() if r.get("type") == "experiment"] == ["R15A"] * 3
    assert R15.main([]) == 0
    assert len([r for r in registry.read() if r.get("type") == "experiment"]) == 3


def test_round15_refuses_a_leg_without_funding(synthetic, monkeypatch):
    R15, d = synthetic
    bad = d | {"missing_funding": ["ETH-PERPETUAL"]}
    monkeypatch.setattr(R15, "LOADERS", {"R15A": (lambda: bad, R15.LOADERS["R15A"][1])})
    with pytest.raises(SystemExit, match="no funding data"):
        R15.main([])
