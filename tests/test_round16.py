"""Round 16 building blocks on cases with known answers, a look-ahead mutation test, the minute-window store without
network and the runner end to end on synthetic data (R16A: funding capture around the settlement)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from cqs import config
from cqs.backtest.costs import CostModel
from cqs.data import guard
from cqs.data import minute_windows as MW
from cqs.strategies import funding_capture as FC

UTC = "UTC"
MIN = pd.Timedelta(minutes=1)


def ts(s):
    return pd.Timestamp(s, tz=UTC)


def days(n, start="2022-01-01"):
    return pd.date_range(start, periods=n, freq="1D", tz=UTC)


def funding_frame(times, rates):
    return pd.DataFrame({"funding_time": pd.DatetimeIndex([ts(t) for t in times]), "rate": rates})


# ------------------------------------------------------------------ candidates and data windows
def test_candidates_need_a_large_previous_rate_and_a_regular_interval():
    f = funding_frame(["2024-01-01 00:00", "2024-01-01 08:00", "2024-01-01 12:00", "2024-01-01 18:00",
                       "2024-01-02 02:00", "2024-01-02 03:00"], [-0.01, -0.002, -0.004, -0.02, -0.03, 0.0])
    c = FC.candidates({"AUSDT": f}, 0.0025, ts("2024-01-02 03:00"))
    # 08:00 (prev -1%, 8 h), 12:00 (prev -0.2%: no), 18:00 (prev -0.4%, 6 h: no), 02:00 (prev -2%, 8 h);
    # 03:00 is not before the end
    assert c["T"].tolist() == [ts("2024-01-01 08:00"), ts("2024-01-02 02:00")]
    assert c["prev_rate"].tolist() == [-0.01, -0.02] and c["interval_h"].tolist() == [8.0, 8.0]
    assert c["t_prev"].tolist() == [ts("2024-01-01 00:00"), ts("2024-01-01 18:00")]


def test_liquidity_is_judged_on_the_last_complete_day_before_the_decision():
    assert list(FC.liquidity_day(pd.Series([ts("2024-01-03 00:00"), ts("2024-01-03 08:00")]))) == \
        [ts("2024-01-01"), ts("2024-01-02")]
    c = pd.DataFrame({"symbol": ["A", "A", "B"], "T": [ts("2024-01-03 00:00"), ts("2024-01-03 08:00"),
                                                       ts("2024-01-03 08:00")]})
    qv = {"A": pd.Series([30e6, 10e6], index=[ts("2024-01-01"), ts("2024-01-02")])}
    out = FC.liquid(c, qv)
    assert out["T"].tolist() == [ts("2024-01-03 00:00")] and out["quote_volume"].tolist() == [30e6]


def test_data_days_cover_the_trade_window_and_the_premium_since_the_previous_settlement():
    c = pd.DataFrame({"symbol": ["A"], "T": [ts("2024-01-02 23:00")], "t_prev": [ts("2024-01-02 15:00")]})
    d = FC.data_days(c)
    assert sorted(d["klines"]["A"]) == [ts("2024-01-02"), ts("2024-01-03")]      # exit window crosses midnight
    assert sorted(d["premiumIndexKlines"]["A"]) == [ts("2024-01-02")]
    c2 = pd.DataFrame({"symbol": ["A"], "T": [ts("2024-01-03 00:00")], "t_prev": [ts("2024-01-02 16:00")]})
    d2 = FC.data_days(c2)
    assert sorted(d2["klines"]["A"]) == [ts("2024-01-02"), ts("2024-01-03")]
    assert sorted(d2["premiumIndexKlines"]["A"]) == [ts("2024-01-02")]            # last premium bar 23:53


# ------------------------------------------------------------------ predicted rate
def _premium(t_prev, n, values):
    idx = pd.date_range(t_prev, periods=n, freq="1min", tz=UTC)
    return pd.Series(values, index=idx)


def test_predicted_rate_is_the_weighted_average_premium_with_the_clamp():
    t0 = ts("2024-01-01 00:00")
    tau = t0 + pd.Timedelta(minutes=16)                  # bars opened up to tau - 6 min = 00:10 are known
    p = _premium(t0, 30, np.arange(1, 31) * 1e-4)
    # known bars 1..11: P = sum(k^2)/sum(k) x 1e-4 = 506/66 x 1e-4; I - P < -0.05%, so F = P - 0.05%
    P = (np.arange(1, 12) ** 2).sum() / np.arange(1, 12).sum() * 1e-4
    assert FC.predicted_rate(p, t0, tau, 8) == pytest.approx(P - 0.0005)
    flat = _premium(t0, 30, np.full(30, -0.01))
    assert FC.predicted_rate(flat, t0, tau, 8) == pytest.approx(-0.0095)
    small = _premium(t0, 30, np.full(30, 0.0002))
    assert FC.predicted_rate(small, t0, tau, 8) == pytest.approx(0.0001)          # within the clamp: the interest
    assert FC.predicted_rate(small, t0, tau, 4) == pytest.approx(0.00005)
    assert np.isnan(FC.predicted_rate(flat, t0, t0 + pd.Timedelta(minutes=14), 8))   # 9 bars known: too few


def test_predicted_rate_weights_follow_the_minute_position_across_a_gap():
    t0 = ts("2024-01-01 00:00")
    tau = t0 + pd.Timedelta(minutes=26)                  # bars opened up to 00:20 are known: minutes 1..21
    full = _premium(t0, 30, np.arange(1, 31) * 1e-3)
    gap = full.drop(full.index[3:8])                     # minutes 4..8 missing
    k = np.r_[1:4, 9:22].astype(float)                   # positions of the remaining known bars
    P = (k * k).sum() / k.sum() * 1e-3
    assert FC.predicted_rate(gap, t0, tau, 8) == pytest.approx(P - 0.0005)
    assert FC.predicted_rate(gap, t0 + pd.Timedelta(seconds=20), tau, 8) == pytest.approx(P - 0.0005)


def test_predicted_rate_ignores_bars_inside_the_metrics_delay_and_before_the_previous_settlement():
    t0 = ts("2024-01-01 08:00")
    tau = t0 + pd.Timedelta(minutes=30)
    p = _premium(t0 - pd.Timedelta(minutes=60), 120, np.full(120, -0.01))
    base = FC.predicted_rate(p, t0, tau, 8)
    q = p.copy()
    q[q.index > tau - pd.Timedelta(minutes=6)] = 0.5           # not yet known at tau
    q[q.index < t0] = 0.5                                      # the previous funding period
    assert FC.predicted_rate(q, t0, tau, 8) == pytest.approx(base)
    q[tau - pd.Timedelta(minutes=6)] = 0.5                     # the last known bar counts
    assert FC.predicted_rate(q, t0, tau, 8) != pytest.approx(base)


def test_decide_takes_the_receiving_side_only_with_a_large_previous_and_predicted_rate():
    t_prev = ts("2024-01-01 00:00")
    c = pd.DataFrame({"symbol": ["A", "B", "C", "D"], "T": [ts("2024-01-01 08:00")] * 4, "t_prev": [t_prev] * 4,
                      "rate": [-0.011, 0.012, -0.02, -0.03], "prev_rate": [-0.012, 0.011, -0.004, 0.02],
                      "interval_h": [8.0] * 4})
    prem = {"A": _premium(t_prev, 480, np.full(480, -0.012)), "B": _premium(t_prev, 480, np.full(480, 0.012)),
            "C": _premium(t_prev, 480, np.full(480, -0.02)), "D": _premium(t_prev, 480, np.full(480, -0.03))}
    t, skipped = FC.decide(c, prem, 0.01, 30)
    # A long (negative rate), B short; C's previous rate is below x/2; D's prediction has the other sign
    assert t["symbol"].tolist() == ["A", "B"] and t["side"].tolist() == [1.0, -1.0]
    assert t["entry_time"].tolist() == [ts("2024-01-01 07:30")] * 2 and skipped == {"without_premium": 0}
    t2, s2 = FC.decide(c, {"A": prem["A"]}, 0.01, 1)
    assert t2["symbol"].tolist() == ["A"] and t2["entry_time"].iloc[0] == ts("2024-01-01 07:59")
    assert s2 == {"without_premium": 2}                        # B and D have no premium data (C fails x/2 first)


def test_decisions_use_no_future_data():
    rng = np.random.default_rng(1)
    t_prev = ts("2024-01-01 00:00")
    T = ts("2024-01-01 08:00")
    syms = [f"S{i}" for i in range(40)]
    levels = rng.uniform(-0.03, 0.03, len(syms))
    c = pd.DataFrame({"symbol": syms, "T": [T] * len(syms), "t_prev": [t_prev] * len(syms),
                      "rate": levels, "prev_rate": levels * rng.uniform(0.5, 1.5, len(syms)),
                      "interval_h": [8.0] * len(syms)})
    prem = {s: _premium(t_prev, 540, lv + rng.normal(0, 0.002, 540)) for s, lv in zip(syms, levels)}
    for h in (1, 30):
        base, _ = FC.decide(c, prem, 0.01, h)
        assert len(base) > 5
        tau = T - pd.Timedelta(minutes=h)
        prem2 = {s: p.where(p.index <= tau - pd.Timedelta(minutes=6), rng.uniform(-0.05, 0.05, len(p)))
                 for s, p in prem.items()}
        c2 = c.assign(rate=rng.uniform(-0.05, 0.05, len(c)))          # the settled rate is not known yet
        alt, _ = FC.decide(c2, prem2, 0.01, h)
        cols = ["symbol", "T", "entry_time", "side", "predicted"]
        pd.testing.assert_frame_equal(base[cols], alt[cols])


# ------------------------------------------------------------------ simulation and sizing
COSTS = CostModel(taker_fee=0.0005, default_slippage_bps=10.0)


def _bars(start, prices):
    idx = pd.date_range(start, periods=len(prices), freq="1min", tz=UTC)
    p = np.asarray(prices, dtype=float)
    return pd.DataFrame({"open": p, "close": p}, index=idx)


def _trade(**kw):
    base = dict(symbol="A", T=ts("2024-01-01 08:00"), entry_time=ts("2024-01-01 07:59"), side=1.0,
                predicted=-0.01, rate=-0.01, prev_rate=-0.01, interval_h=8.0)
    return pd.DataFrame([base | kw])


def test_simulate_charges_price_funding_and_costs_on_both_legs():
    b = _bars("2024-01-01 07:58", [99.0, 100.0, 101.0, 99.0, 98.0])  # 07:58 .. 08:02
    p = FC.simulate(_trade(), {"A": b}, COSTS).iloc[0]
    assert p["entry"] == ts("2024-01-01 07:59") and p["exit"] == ts("2024-01-01 08:01") and not p["forced"]
    assert p["price_pre"] == pytest.approx(0.01) and p["price_post"] == pytest.approx(-0.02)
    assert p["funding"] == pytest.approx(0.0101)                       # long receives 1% on 101/100 of the notional
    assert p["cost"] == pytest.approx(0.0015 + 0.0015 * 0.99)
    assert p["r"] == pytest.approx(0.01 - 0.02 + 0.0101 - 0.0015 * 1.99)
    s = FC.simulate(_trade(side=-1.0, rate=0.01, predicted=0.01), {"A": b}, COSTS).iloc[0]
    assert s["funding"] == pytest.approx(0.0101) and s["price_pre"] == pytest.approx(-0.01)


def test_simulate_skips_a_trade_without_an_entry_bar_and_forces_a_late_exit():
    b = _bars("2024-01-01 07:30", np.full(200, 100.0))
    gap = b.drop(b.loc[ts("2024-01-01 08:01"):ts("2024-01-01 09:01")].index)
    p = FC.simulate(_trade(), {"A": gap}, COSTS).iloc[0]
    assert p["forced"] and p["exit"] == ts("2024-01-01 09:02")
    assert p["cost"] == pytest.approx(0.0015 + COSTS.forced_rate())
    none = b.drop(b.loc[ts("2024-01-01 07:59"):ts("2024-01-01 07:59")].index)
    assert FC.simulate(_trade(), {"A": none}, COSTS).empty
    at = b.drop(b.loc[ts("2024-01-01 08:00"):ts("2024-01-01 08:00")].index)
    at.loc[ts("2024-01-01 07:59"), "close"] = 102.0                    # no bar at T: last close before it
    q = FC.simulate(_trade(), {"A": at}, COSTS).iloc[0]
    assert q["funding"] == pytest.approx(0.0102)


def test_sizing_caps_the_gross_per_settlement_and_daily_sums_by_settlement_day():
    T1, T2 = ts("2024-01-01 08:00"), ts("2024-01-02 00:00")
    pnl = pd.DataFrame({"T": [T1] * 12 + [T2] * 2, "r": [0.01] * 12 + [0.02, -0.01],
                        "entry": [T1 - MIN] * 12 + [T2 - 30 * MIN] * 2, "exit": [T1 + MIN] * 12 + [T2 + MIN] * 2})
    w = FC.sized(pnl)
    assert w.iloc[:12].tolist() == pytest.approx([1 / 12] * 12) and w.iloc[12:].tolist() == [0.1, 0.1]
    idx = days(3, "2024-01-01")
    r, tb = FC.daily(pnl, idx, pd.Series(0.0365, index=idx))
    assert r.tolist() == pytest.approx([0.01, 0.001, 0.0])
    held1, held2 = 2 / 1440, 31 / 1440
    assert tb.tolist() == pytest.approx([0.5 * 1.0 * held1 * 0.0001, 0.5 * 0.2 * held2 * 0.0001, 0.0])


# ------------------------------------------------------------------ minute-window store
def test_minute_windows_refuse_holdout_days_fill_from_monthly_files_and_record_missing_days(monkeypatch, tmp_path):
    import zipfile
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "PARQUET_DIR", tmp_path / "parquet")
    with pytest.raises(guard.HoldoutAccessError):
        MW.build(MW.PREMIUM, "AUSDT", [ts("2025-05-31"), ts("2025-06-01")])
    assert MW.key("klines", "AUSDT", ts("2024-03-01")) == \
        "data/futures/um/daily/klines/AUSDT/1m/AUSDT-1m-2024-03-01.zip"
    assert MW.month_key("klines", "AUSDT", ts("2024-03-05")) == \
        "data/futures/um/monthly/klines/AUSDT/1m/AUSDT-1m-2024-03.zip"

    def ms(day):
        return int(ts(day).timestamp() * 1000)

    def write(k, starts):
        p = tmp_path / "raw" / k
        p.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(p, "w") as z:
            z.writestr(p.name.replace(".zip", ".csv"),
                       "\n".join(f"{t},1,2,0.5,1.5,10,{t + 59999},15,3,4,6,0" for t in starts))
        return p

    def fake(k):
        if "/daily/" in k:
            if k.endswith(("2024-03-02.zip", "2024-03-03.zip", "2024-04-02.zip")):
                return None
            return write(k, [ms(k[-14:-4]) + 60000 * i for i in range(3)])
        if k.endswith("AUSDT-1m-2024-03.zip"):      # the month has 03-01 and 03-02, not 03-03
            return write(k, [ms("2024-03-01") + 60000 * i for i in range(3)] +
                         [ms("2024-03-02") + 60000 * i for i in range(2)])
        return None                                  # no file for 2024-04
    monkeypatch.setattr(MW, "_fetch", fake)
    MW.build("klines", "AUSDT", [ts("2024-03-01"), ts("2024-03-02"), ts("2024-03-03"), ts("2024-04-01"),
                                 ts("2024-04-02")])
    m = MW.manifest("klines", "AUSDT")
    assert m["days_requested"] == ["2024-03-01", "2024-03-02", "2024-03-03", "2024-04-01", "2024-04-02"]
    assert m["days_from_monthly"] == ["2024-03-02"] and m["days_missing"] == ["2024-03-03", "2024-04-02"]
    assert MW.month_key("klines", "AUSDT", ts("2024-03-01")) in m["sources"]
    df = MW.load("klines", "AUSDT")
    # 3 bars of 03-01 (daily file; the month's copies are not taken), 2 of 03-02 from the month, 3 of 04-01
    assert len(df) == 8 and df.index[0] == ts("2024-03-01") and df["close"].iloc[0] == 1.5
    assert int((df.index.floor("1D") == ts("2024-03-02")).sum()) == 2
    monkeypatch.setattr(MW, "_fetch", lambda k: None)     # nothing at all: an empty typed file that still loads
    MW.build(MW.PREMIUM, "BUSDT", [ts("2024-03-01")])
    assert MW.manifest(MW.PREMIUM, "BUSDT")["days_missing"] == ["2024-03-01"]
    assert MW.load(MW.PREMIUM, "BUSDT").empty


# ------------------------------------------------------------------ runner end to end
@pytest.fixture
def synthetic(monkeypatch, tmp_path):
    from cqs.research import metrics_window
    from cqs.research import run_round8 as R8
    from cqs.research import run_round16 as R16
    monkeypatch.setattr(metrics_window, "benchmarks_in_window", lambda *a, **k: {})
    monkeypatch.setattr(config, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    monkeypatch.setattr(R16, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(R16, "preregistered", lambda: True)
    rng = np.random.default_rng(0)
    index = days(1000, "2020-01-01")
    rows, premium, bars = [], {}, {}
    for sym in ("AUSDT", "BUSDT"):
        prem_parts, bar_parts = [], []
        for day in index[::2]:
            t_prev, T = day, day + pd.Timedelta(hours=8)
            level = float(rng.choice([-0.025, -0.012, -0.006]))
            rows.append(dict(symbol=sym, T=T, t_prev=t_prev, rate=level * rng.uniform(0.8, 1.1), prev_rate=level,
                             interval_h=8.0, quote_volume=5e7))
            pm = pd.date_range(t_prev, T - MIN, freq="1min")
            prem_parts.append(pd.Series(level + rng.normal(0, 1e-4, len(pm)), index=pm))
            bm = pd.date_range(T - 40 * MIN, T + 70 * MIN, freq="1min")
            px = 10 * np.exp(np.cumsum(rng.normal(0, 0.002, len(bm))))
            bar_parts.append(pd.DataFrame({"open": px, "close": px * (1 + rng.normal(0, 5e-4, len(bm)))}, index=bm))
        premium[sym] = pd.concat(prem_parts).sort_index()
        bars[sym] = pd.concat(bar_parts).sort_index()
    cands = pd.DataFrame(rows).sort_values(["T", "symbol"]).reset_index(drop=True)
    d = dict(candidates=cands, candidates_all=cands, premium=premium, bars=bars, index=index,
             btc_close=pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.03, len(index)))), index=index),
             rf=pd.Series(0.02, index=index), costs=R8._costs(), fingerprint="synthetic", missing_data=[],
             days_missing={"klines": 0, "premiumIndexKlines": 0})
    monkeypatch.setattr(R16, "LOADERS", {"R16A": lambda: d})
    return R16, d


def test_round16_runs_end_to_end_logs_six_trials_and_never_reruns(synthetic, tmp_path):
    from cqs.research import registry
    R16, d = synthetic
    assert R16.main([]) == 0
    out = json.loads((tmp_path / "results" / "R16A.json").read_text())
    names = {f"r16a_funding_capture(x={x}, h={h})" for x in (0.005, 0.01, 0.02) for h in (1, 30)}
    assert set(out["variants"]) == names and set(out["decisions"]) == names
    for name, pv in out["variants"].items():
        assert pv["n_trades"] > 0 and pv["funding_received"] > 0, name
        dec = out["decisions"][name]
        assert dec["all"]["share_long"] == 1.0 and dec["oos"]["n"] > 0
        assert set(dec["all"]["mean"]) == {"funding", "price_pre", "price_post", "cost", "r"}
    assert out["variants"]["r16a_funding_capture(x=0.02, h=1)"]["n_trades"] < \
        out["variants"]["r16a_funding_capture(x=0.005, h=1)"]["n_trades"]
    assert out["data_report"]["trades"]["r16a_funding_capture(x=0.01, h=30)"]["trades"] > 0
    assert out["walk_forward"]["oos"]["start"] == "2022-01-01" and out["measure"] == "excess over T-bills on margin"
    summ = json.loads((tmp_path / "results" / "R16_summary.json").read_text())
    assert summ["n_trials_program"] == 6 and set(summ["families"]) == {"R16A"}
    assert [r["family"] for r in registry.read() if r.get("type") == "experiment"] == ["R16A"] * 6
    assert R16.main([]) == 0
    assert len([r for r in registry.read() if r.get("type") == "experiment"]) == 6


def test_round16_refuses_contracts_without_minute_data(synthetic, monkeypatch):
    R16, d = synthetic
    bad = d | {"missing_data": ["AUSDT"]}
    monkeypatch.setattr(R16, "LOADERS", {"R16A": lambda: bad})
    with pytest.raises(SystemExit, match="no 1-minute data"):
        R16.main([])
