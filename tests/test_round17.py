"""Round 17 building blocks on cases with known answers, a look-ahead mutation test, the trade-window store without
network and the runner end to end on synthetic data (R17A: the paying side in the seconds after the settlement)."""

from __future__ import annotations

import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from cqs import config
from cqs.backtest.costs import CostModel
from cqs.data import agg_windows as AW
from cqs.data import guard
from cqs.strategies import ex_funding as EF

UTC = "UTC"
SEC = pd.Timedelta(seconds=1)
COSTS = CostModel(default_slippage_bps=10.0, slippage_bps={"BTCUSDT": 2.0})     # 0.15% a leg on alts


def ts(s):
    return pd.Timestamp(s, tz=UTC)


def days(n, start="2022-01-01"):
    return pd.date_range(start, periods=n, freq="1D", tz=UTC)


def tape(T, rows):
    """Window trades: (seconds after T, price, buyer_maker)."""
    return pd.DataFrame({"anchor": T, "trade_time": [T + pd.Timedelta(seconds=s) for s, _, _ in rows],
                         "price": [p for _, p, _ in rows], "quantity": 1.0, "buyer_maker": [b for _, _, b in rows]})


def event(T, side, sym="AUSDT", rate=-0.012):
    return pd.DataFrame({"symbol": [sym], "T": [T], "side": [float(side)], "predicted": [rate], "rate": [rate],
                         "prev_rate": [rate], "interval_h": [8.0]})


# ------------------------------------------------------------------ events and windows
def test_events_take_the_paying_side_of_r16a_at_one_minute():
    t_prev, T = ts("2024-01-01 00:00"), ts("2024-01-01 08:00")
    c = pd.DataFrame({"symbol": ["A", "B"], "T": [T, T], "t_prev": [t_prev] * 2, "rate": [-0.011, 0.012],
                      "prev_rate": [-0.012, 0.011], "interval_h": [8.0, 8.0]})
    idx = pd.date_range(t_prev, periods=480, freq="1min", tz=UTC)
    prem = {"A": pd.Series(-0.012, index=idx), "B": pd.Series(0.012, index=idx)}
    ev, skipped = EF.events(c, prem, 0.01)
    # A: negative rate, longs receive, so the paying side is short; B the reverse
    assert ev["symbol"].tolist() == ["A", "B"] and ev["side"].tolist() == [-1.0, 1.0]
    assert "entry_time" not in ev.columns and skipped == {"without_premium": 0}
    w = EF.windows(ev)
    assert w["A"] == [(T, T - pd.Timedelta(minutes=2), T + pd.Timedelta(minutes=10))]


# ------------------------------------------------------------------ fills and P&L
def test_short_sells_at_the_bid_after_d_seconds_and_buys_back_at_the_ask_after_60_seconds():
    T = ts("2024-01-01 08:00")
    tr = tape(T, [(-5, 100.0, False), (0.2, 100.0, False), (1.5, 99.5, True), (2.0, 99.6, False),
                  (12.0, 99.0, True), (61.0, 98.0, True), (62.0, 98.2, False), (70.0, 97.0, False)])
    trades = {"AUSDT": EF.by_anchor(tr)}
    p1, sk = EF.simulate(event(T, -1), trades, COSTS, 1)
    r = p1.iloc[0]
    assert sk == {"no_trades": 0, "no_entry_fill": 0}
    assert r["entry"] == T + 1.5 * SEC and r["p_entry"] == 99.5 and r["exit"] == T + 62 * SEC and r["p_exit"] == 98.2
    assert r["price"] == pytest.approx(-(98.2 / 99.5 - 1)) and not r["forced"]
    assert r["cost"] == pytest.approx(0.0015 + 0.0015 * 98.2 / 99.5)
    assert r["r"] == pytest.approx(r["price"] - r["cost"])
    assert r["p_before"] == 100.0 and r["p_first"] == 100.0 and r["first_delay_s"] == pytest.approx(0.2)
    p10, _ = EF.simulate(event(T, -1), trades, COSTS, 10)
    assert p10["p_entry"].iloc[0] == 99.0 and p10["price"].iloc[0] == pytest.approx(-(98.2 / 99.0 - 1))


def test_long_buys_at_the_ask_and_sells_at_the_bid():
    T = ts("2024-01-01 08:00")
    tr = tape(T, [(0.5, 50.0, True), (1.2, 50.1, False), (60.5, 50.9, False), (61.0, 50.8, True)])
    p, _ = EF.simulate(event(T, 1, rate=0.012), {"AUSDT": EF.by_anchor(tr)}, COSTS, 1)
    assert p["p_entry"].iloc[0] == 50.1 and p["p_exit"].iloc[0] == 50.8
    assert p["price"].iloc[0] == pytest.approx(50.8 / 50.1 - 1)


def test_skips_without_trades_or_entry_fill_and_forces_the_exit_without_a_closing_fill():
    T = ts("2024-01-01 08:00")
    ev = pd.concat([event(T, -1, "AUSDT"), event(T, -1, "BUSDT"), event(T, -1, "CUSDT")], ignore_index=True)
    trades = {"AUSDT": EF.by_anchor(tape(T, [(0.5, 10.0, True), (40.0, 9.0, True)])),       # entry only at 0.5 s
              "CUSDT": EF.by_anchor(tape(T, [(2.0, 10.0, True), (65.0, 9.5, True), (300.0, 9.0, True)]))}
    p, sk = EF.simulate(ev, trades, COSTS, 1)
    # A: no sell in [1 s, 31 s]; B: no trades at all; C: no buy in [60 s, 120 s], forced at the last stored trade
    assert sk == {"no_trades": 1, "no_entry_fill": 1} and p["symbol"].tolist() == ["CUSDT"]
    c = p.iloc[0]
    assert c["forced"] and c["p_exit"] == 9.0 and c["exit"] == T + 300 * SEC
    assert c["cost"] == pytest.approx(0.0015 + COSTS.forced_rate() * 9.0 / 10.0)


def test_the_result_uses_no_trades_before_the_entry_or_after_the_exit():
    rng = np.random.default_rng(3)
    T = ts("2024-03-01 16:00")
    secs = np.sort(rng.uniform(-110, 590, 400))
    tr = tape(T, [(s, 10 * (1 + rng.normal(0, 0.003)), bool(rng.integers(0, 2))) for s in secs])
    base, _ = EF.simulate(event(T, -1), {"AUSDT": EF.by_anchor(tr)}, COSTS, 10)
    t0, t1 = base["entry"].iloc[0], base["exit"].iloc[0]
    m = tr.copy()
    early = m["trade_time"] < T + 10 * SEC
    late = m["trade_time"] > t1
    m.loc[early | late, "price"] = m.loc[early | late, "price"] * 3.0
    mut, _ = EF.simulate(event(T, -1), {"AUSDT": EF.by_anchor(m)}, COSTS, 10)
    assert mut["r"].iloc[0] == pytest.approx(base["r"].iloc[0]) and mut["entry"].iloc[0] == t0


# ------------------------------------------------------------------ trade-window store
def _zip(path, rows, header=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    head = "agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker\n" if header else ""
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(path.name.replace(".zip", ".csv"), head + "\n".join(rows))
    return path


def test_trade_windows_refuse_the_holdout_and_cut_windows_across_midnight(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "PARQUET_DIR", tmp_path / "parquet")
    assert AW.key("AUSDT", ts("2024-03-01")) == "data/futures/um/daily/aggTrades/AUSDT/AUSDT-aggTrades-2024-03-01.zip"
    with pytest.raises(guard.HoldoutAccessError):
        AW.build("AUSDT", [(ts("2025-05-31 23:55"), ts("2025-05-31 23:50"), ts("2025-06-01 00:05"))])

    def ms(t):
        return int(ts(t).timestamp() * 1000)

    def fake(k):
        p = tmp_path / "raw" / k
        if k.endswith("2024-02-29.zip"):          # old format: no header, milliseconds
            return _zip(p, [f"1,10.0,1,1,1,{ms('2024-02-29 23:58:30')},true",
                            f"2,10.1,1,2,2,{ms('2024-02-29 23:59:50')},false"])
        if k.endswith("2024-03-01.zip"):          # new format: header, microseconds
            return _zip(p, [f"3,9.9,2,3,3,{ms('2024-03-01 00:00:00.5') * 1000},True",
                            f"4,9.8,1,4,4,{ms('2024-03-01 00:05:00') * 1000},False",
                            f"5,9.7,1,5,5,{ms('2024-03-01 00:20:00') * 1000},False"], header=True)
        return None
    monkeypatch.setattr(AW, "_fetch", fake)
    T = ts("2024-03-01 00:00")
    T2 = ts("2024-03-02 08:00")                      # its day is missing from the archive
    AW.build("AUSDT", [(T, T - pd.Timedelta(minutes=2), T + pd.Timedelta(minutes=10)),
                       (T2, T2 - pd.Timedelta(minutes=2), T2 + pd.Timedelta(minutes=10))])
    m = AW.manifest("AUSDT")
    assert m["days_requested"] == ["2024-02-29", "2024-03-01", "2024-03-02"] and m["days_missing"] == ["2024-03-02"]
    assert len(m["sources"]) == 2 and len(m["windows"]) == 2
    df = AW.load("AUSDT")
    # 23:58:30 and 23:59:50 are inside the window [23:58, 00:10], 00:20 is after it
    assert df["price"].tolist() == [10.0, 10.1, 9.9, 9.8]
    assert df["buyer_maker"].tolist() == [True, False, True, False]
    assert df["trade_time"].iloc[2] == ts("2024-03-01 00:00:00.5") and (df["anchor"] == T).all()
    monkeypatch.setattr(AW, "_fetch", lambda k: None)
    AW.build("BUSDT", [(T, T - pd.Timedelta(minutes=2), T + pd.Timedelta(minutes=10))])
    assert AW.manifest("BUSDT")["days_missing"] == ["2024-02-29", "2024-03-01"] and AW.load("BUSDT").empty


# ------------------------------------------------------------------ runner end to end
@pytest.fixture
def synthetic(monkeypatch, tmp_path):
    from cqs.research import metrics_window
    from cqs.research import run_round8 as R8
    from cqs.research import run_round17 as R17
    monkeypatch.setattr(metrics_window, "benchmarks_in_window", lambda *a, **k: {})
    monkeypatch.setattr(config, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    monkeypatch.setattr(R17, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(R17, "preregistered", lambda: True)
    rng = np.random.default_rng(0)
    index = days(1000, "2020-01-01")
    rows, premium, trades = [], {}, {}
    for sym in ("AUSDT", "BUSDT"):
        prem_parts, tapes = [], []
        for day in index[::2]:
            t_prev, T = day, day + pd.Timedelta(hours=8)
            level = float(rng.choice([-0.025, -0.012, -0.006]))
            rows.append(dict(symbol=sym, T=T, t_prev=t_prev, rate=level * rng.uniform(0.8, 1.1), prev_rate=level,
                             interval_h=8.0, quote_volume=5e7))
            pm = pd.date_range(t_prev, T - pd.Timedelta(minutes=1), freq="1min")
            prem_parts.append(pd.Series(level + rng.normal(0, 1e-4, len(pm)), index=pm))
            secs = np.sort(rng.uniform(-100, 580, 120))
            drift = np.where(secs > 0, level * np.minimum(secs, 60) / 60, 0.0)    # the receiving side falls
            px = 10 * (1 + drift + rng.normal(0, 5e-4, len(secs)))
            tapes.append(tape(T, [(s, p, bool(rng.integers(0, 2))) for s, p in zip(secs, px)]))
        premium[sym] = pd.concat(prem_parts).sort_index()
        trades[sym] = EF.by_anchor(pd.concat(tapes, ignore_index=True))
    cands = pd.DataFrame(rows).sort_values(["T", "symbol"]).reset_index(drop=True)
    ev, _ = EF.events(cands, premium, R17.X_MIN)
    d = dict(candidates=cands, premium=premium, events=ev, trades=trades, index=index,
             btc_close=pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.03, len(index)))), index=index),
             rf=pd.Series(0.02, index=index), costs=R8._costs(), fingerprint="synthetic", missing_data=[],
             days_missing=0)
    monkeypatch.setattr(R17, "LOADERS", {"R17A": lambda: d})
    return R17, d


def test_round17_runs_end_to_end_logs_six_trials_and_never_reruns(synthetic, tmp_path):
    from cqs.research import registry
    R17, d = synthetic
    assert R17.main([]) == 0
    out = json.loads((tmp_path / "results" / "R17A.json").read_text())
    names = {f"r17a_ex_funding(x={x}, d={s})" for x in (0.005, 0.01, 0.02) for s in (1, 10)}
    assert set(out["variants"]) == names and set(out["decisions"]) == names
    for name, pv in out["variants"].items():
        assert pv["n_trades"] > 0, name
        dec = out["decisions"][name]
        assert dec["all"]["share_long"] == 0.0 and dec["oos"]["n"] > 0
        assert set(dec["all"]["path_mean"]) == {"before_to_first", "first_to_entry", "entry_to_exit"}
    assert out["variants"]["r17a_ex_funding(x=0.02, d=1)"]["n_trades"] < \
        out["variants"]["r17a_ex_funding(x=0.005, d=1)"]["n_trades"]
    cov = out["data_report"]["coverage"]
    assert cov["with_trades"] == out["data_report"]["events_x_min"] and cov["entry_fill_d1"] > 0
    assert out["walk_forward"]["oos"]["start"] == "2022-01-01" and out["measure"] == "excess over T-bills on margin"
    summ = json.loads((tmp_path / "results" / "R17_summary.json").read_text())
    assert summ["n_trials_program"] == 6 and set(summ["families"]) == {"R17A"}
    assert [r["family"] for r in registry.read() if r.get("type") == "experiment"] == ["R17A"] * 6
    assert R17.main([]) == 0
    assert len([r for r in registry.read() if r.get("type") == "experiment"]) == 6


def test_round17_refuses_contracts_without_trade_windows(synthetic, monkeypatch):
    R17, d = synthetic
    monkeypatch.setattr(R17, "LOADERS", {"R17A": lambda: d | {"missing_data": ["AUSDT"]}})
    with pytest.raises(SystemExit, match="no trade windows"):
        R17.main([])
