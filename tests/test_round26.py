"""Round 26: the weekend calendar of Deribit daily options (cqs.strategies.weekend_straddle,
cqs.research.run_round26, and the weekday / grid / dataset options of cqs.data.deribit_options)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from cqs import config
from cqs.data import deribit_options as DO
from cqs.research import run_round26 as R26
from cqs.strategies import short_straddle as SS
from cqs.strategies import weekend_straddle as WS

U = "UTC"


def test_constants():
    assert R26.GRID == {"BTC": 250, "ETH": 5} and R26.STEPS == 8 and R26.WEEKDAYS == (5, 6)
    assert WS.SIDES == {5: WS.SELL, 6: WS.BUY} and (WS.SELL, WS.BUY) == (-1, 1)
    assert R26.LAST_DAY == pd.Timestamp("2021-12-27", tz=U) and R26.MIN_STRADDLES == 150
    assert (R26.DATASET_ATM, R26.DATASET_DELIVERY) != (DO.DATASET_ATM, DO.DATASET_DELIVERY)
    e = R26.entry_days()
    assert set(e.dayofweek) == {5, 6} and e[-1] == pd.Timestamp("2021-12-26", tz=U)
    assert e[0] == R26.START - pd.Timedelta(days=1) or e[0] > R26.START - pd.Timedelta(days=1)
    assert (R26.LAST_DAY - pd.Timedelta(days=1)) < pd.Timestamp("2021-12-31", tz=U)   # round 25's first entry


def test_build_atm_weekdays_grid_and_dataset(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "PARQUET_DIR", tmp_path / "parquet")
    seen = []

    def fake_row(coin, day, s_dec, cache, sources, grid=None, steps=DO.SEARCH_STEPS):
        seen.append((day, grid, steps))
        return {"day": day, "expiry": day + pd.Timedelta(days=1, hours=8), "s_dec": s_dec, "listed": False,
                "call_minute": pd.NaT, "put_minute": pd.NaT}

    monkeypatch.setattr(DO, "atm_row", fake_row)
    s = pd.Series(100.0, index=pd.date_range("2021-03-01", "2021-03-14", freq="D", tz=U))
    p = DO.build_atm("ETH", "2021-03-01", "2021-03-14", log_every=0, s_dec=s, weekdays=(5, 6), grid=5, steps=8,
                     dataset="options_atm_weekend")
    assert [d.dayofweek for d, _, _ in seen] == [5, 6, 5, 6]
    assert {(g, k) for _, g, k in seen} == {(5, 8)}
    assert "options_atm_weekend" in str(p) and DO.load_atm("ETH", dataset="options_atm_weekend").shape[0] == 4


def test_atm_row_searches_the_given_grid(monkeypatch):
    day = pd.Timestamp("2020-06-13", tz=U)
    calls = []

    def fake(instrument, start, cache, sources, n=60):
        calls.append(instrument)
        return None                                              # nothing listed

    monkeypatch.setattr(DO, "minutes", fake)
    row = DO.atm_row("BTC", day, 9420.0, None, {}, grid=250, steps=8)
    assert not row["listed"] and row["probes"] == 17
    assert calls[0] == "BTC-14JUN20-9500-C" and calls[1] == "BTC-14JUN20-9250-C"


def test_fill_prices():
    assert WS.fill_price(0.0105, WS.BUY) == pytest.approx(0.0110)
    assert WS.fill_price(0.0049, WS.BUY) == pytest.approx(0.0050)
    assert WS.fill_price(0.0105, WS.SELL) == pytest.approx(0.0100) and WS.fill_price(0.0001, WS.SELL, 3) == 0.0
    assert WS.fill_price(0.0105, WS.BUY, 2) == pytest.approx(0.0115) and np.isnan(WS.fill_price(np.nan, WS.BUY))


def _row(day, k=40000.0, c=0.0105, p=0.0095, s=40000.0, traded=True):
    t0 = day + pd.Timedelta(hours=8)
    return {"day": day, "expiry": t0 + pd.Timedelta(days=1), "s_dec": s, "listed": True, "strike": k, "probes": 1,
            "call_minute": t0 if traded else pd.NaT, "call_price": c if traded else np.nan, "call_window_volume": 1.0,
            "put_minute": t0, "put_price": p, "put_window_volume": 1.0, "s_call": s if traded else np.nan,
            "s_put": s}


def test_straddle_both_sides_known_case():
    row = pd.Series(_row(pd.Timestamp("2023-01-07", tz=U)))
    short = WS.straddle(row, 41000.0, WS.SELL)
    assert short["premium"] == pytest.approx(760.0) and short["fee"] == pytest.approx(24.0)
    assert short["pnl"] == pytest.approx(SS.straddle(row, 41000.0)["pnl"]) == pytest.approx(-264.0)
    long = WS.straddle(row, 41000.0, WS.BUY)
    assert long["premium"] == pytest.approx(840.0)               # (0.0110 + 0.0100) x 40,000
    assert long["fee"] == pytest.approx(24.0) and long["payoff"] == pytest.approx(1000.0)
    assert long["pnl"] == pytest.approx(136.0)
    assert WS.straddle(row, 40000.0, WS.BUY)["pnl"] == pytest.approx(-864.0)


def _three_days():
    fri = pd.Timestamp("2023-01-06", tz=U)
    rows = pd.DataFrame([_row(fri), _row(fri + pd.Timedelta(days=1)), _row(fri + pd.Timedelta(days=2))]).set_index("day")
    dates = pd.date_range(fri + pd.Timedelta(days=1), periods=3, freq="D", tz=U)        # Sat, Sun, Mon expiries
    deliv = pd.Series([45000.0, 41000.0, 41000.0], index=dates + pd.Timedelta(hours=8))
    return rows, dates, deliv


def test_simulate_sides_sizing_and_tbill():
    rows, dates, deliv = _three_days()
    rf = pd.Series(0.0365, index=dates)
    path = WS.simulate({"BTC": rows}, {"BTC": deliv}, rf, dates)
    assert list(path["side"]) == [0, WS.SELL, WS.BUY]
    assert path["ret"].iloc[0] == 0.0 and path["tied"].iloc[0] == 0.0 and not path["BTC_traded"].iloc[0]
    n = 0.25 / 40000.0
    r1 = n * -264.0                                              # Saturday entry, sold, settles on Sunday
    assert path["ret"].iloc[1] == pytest.approx(r1) and path["tied"].iloc[1] == pytest.approx(0.25)
    assert path["excess"].iloc[1] == pytest.approx(r1 - 0.25 * 0.0001)
    e2 = 1 + r1                                                  # Sunday entry, bought, sized on the new equity
    assert path["equity_start"].iloc[2] == pytest.approx(e2)
    assert path["ret"].iloc[2] == pytest.approx(n * 136.0)
    assert path["tied"].iloc[2] == pytest.approx(n * 840.0)       # the premium paid
    assert path["excess"].iloc[2] == pytest.approx(n * 136.0 - n * 840.0 * 0.0001)
    assert path["BTC_contrib"].sum() == pytest.approx(path["excess"].sum())
    only_sell = WS.simulate({"BTC": rows}, {"BTC": deliv}, rf, dates, sides={5: WS.SELL})
    assert list(only_sell["side"]) == [0, WS.SELL, 0] and only_sell["ret"].iloc[2] == 0.0


def test_simulate_needs_the_delivery_price():
    rows, dates, _ = _three_days()
    with pytest.raises(RuntimeError):
        WS.simulate({"BTC": rows}, {"BTC": pd.Series(dtype=float)}, pd.Series(0.0, index=dates), dates)


def test_no_look_ahead():
    rows, dates, deliv = _three_days()
    rf = pd.Series(0.0, index=dates)
    a = WS.simulate({"BTC": rows}, {"BTC": deliv}, rf, dates)
    deliv2 = deliv.copy()
    deliv2.iloc[2] = 30000.0                                     # the Monday settlement cannot change Sunday
    b = WS.simulate({"BTC": rows}, {"BTC": deliv2}, rf, dates)
    assert a["ret"].iloc[1] == b["ret"].iloc[1] and a["ret"].iloc[2] != b["ret"].iloc[2]


def test_verdict():
    sides = {"sell_saturday": 0.1, "buy_sunday": 0.05}
    assert R26.verdict(1.2, 0.95, 0.02, 300, sides) == "replicated"
    assert R26.verdict(1.2, 0.95, 0.02, 149, sides) == "too_few_straddles"
    assert R26.verdict(-0.1, 0.3, -0.2, 300, sides) == "not_replicated"
    assert R26.verdict(0.0, 0.5, 0.0, 300, sides) == "not_replicated"
    assert R26.verdict(0.6, 0.85, 0.02, 300, sides) == "inconclusive"
    assert R26.verdict(1.2, 0.95, -0.01, 300, sides) == "inconclusive"
    assert R26.verdict(1.2, 0.95, 0.02, 300, {"sell_saturday": 0.2, "buy_sunday": -0.01}) == "inconclusive"


def _out(**kw):
    base = {"excess": {"sharpe": 2.5, "max_drawdown": -0.1}, "excess_costs_x2": {"total_return": 0.1},
            "regimes": {"bull": {"sharpe": 1.0}, "bear": {"sharpe": 0.5}, "range": {"sharpe": 2.0}},
            "benchmarks_same_window": {"b": {"sharpe": 0.9}}, "dsr_program_null_variance": 0.97,
            "sharpe_halves": [1.0, 3.0],
            "decisions": {"straddles": 300, "contribution_by_coin": {"BTC": 0.2, "ETH": 0.1},
                          "contribution_by_side": {"sell_saturday": 0.2, "buy_sunday": 0.1}}}
    base.update(kw)
    return base


def test_checks():
    c = R26.checks(_out())
    assert len(c) == 10 and all(c.values())
    dec = {"straddles": 149, "contribution_by_coin": {"BTC": 1, "ETH": 1},
           "contribution_by_side": {"sell_saturday": 1, "buy_sunday": 1}}
    assert not R26.checks(_out(decisions=dec))["straddles_ge_150"]
    dec = dict(dec, straddles=300, contribution_by_side={"sell_saturday": 1, "buy_sunday": -0.01})
    assert not R26.checks(_out(decisions=dec))["both_sides_positive"]
    assert not R26.checks(_out(dsr_program_null_variance=0.9))["dsr_ge_0_95"]
    assert not R26.checks(_out(benchmarks_same_window={"b": {"sharpe": 2.6}}))["beats_benchmarks"]
    assert not R26.checks(_out(sharpe_halves=[1.0, -0.1]))["both_halves_positive"]


def test_runner_refuses_without_preregistration(monkeypatch):
    monkeypatch.setattr(R26, "preregistered", lambda: False)
    with pytest.raises(SystemExit):
        R26.main([])


def test_runner_keeps_a_logged_family(monkeypatch, capsys):
    monkeypatch.setattr(R26, "preregistered", lambda: True)
    monkeypatch.setattr(R26, "_done", lambda: True)
    assert R26.main([]) == 0
    assert "not rerun" in capsys.readouterr().out


# ------------------------------------------------------------------ end to end on synthetic options
def synthetic(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    days = R26.expiry_days()
    entry = R26.entry_days()
    rows, delivery = {}, {}
    for c in DO.COINS:
        s = (9000.0 if c == "BTC" else 200.0) * np.exp(np.cumsum(rng.normal(0, 0.03, len(days) + 1)))
        s = pd.Series(s[1:], index=days - pd.Timedelta(days=1))
        recs = []
        for i, d in enumerate(entry):
            kk = round(s.loc[d] / R26.GRID[c]) * R26.GRID[c]
            prem = 0.8 * 0.03 / 2
            recs.append(_row(d, k=kk, c=prem, p=prem, s=s.loc[d], traded=(i % 11 != 0)))
        rows[c] = pd.DataFrame(recs).set_index("day")
        delivery[c] = pd.Series(s.shift(-1).ffill().to_numpy() * np.exp(rng.normal(0, 0.03, len(s))),
                                index=days + pd.Timedelta(hours=8))
    btc = pd.Series(9000.0 * np.exp(np.cumsum(rng.normal(0, 0.02, 1200))),
                    index=pd.date_range("2019-01-01", periods=1200, freq="D", tz=U))
    return {"rows": rows, "delivery": delivery, "rf": pd.Series(0.001, index=days), "btc": btc,
            "fingerprint": "synthetic"}


def test_round26_run_end_to_end_logs_one_trial(monkeypatch, tmp_path):
    from cqs.research import metrics_window, registry
    monkeypatch.setattr(config, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    monkeypatch.setattr(R26, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(metrics_window, "benchmarks_in_window", lambda *a, **k: {})
    d = synthetic(5)
    out, r, path = R26.run(d)
    assert out["period"] == (str(R26.START.date()), "2021-12-27") and len(r) == len(R26.expiry_days())
    assert out["n_trials_program"] == 1 and out["verdict"] in {"replicated", "not_replicated", "inconclusive"}
    n_entry = len(R26.entry_days())
    n_traded = sum(1 for i in range(n_entry) if i % 11 != 0)
    assert out["decisions"]["by_coin"] == {"BTC": n_traded, "ETH": n_traded}
    assert sum(out["decisions"]["by_side"].values()) == 2 * n_traded
    assert set(path.loc[path["side"] != 0].index.dayofweek) == {0, 6}               # Sunday and Monday expiries
    assert (path.loc[path["side"] == 0, "ret"] == 0).all()
    assert out["checks"]["beats_benchmarks"] is False and out["candidate"] is False
    assert out["facts"]["coins"]["BTC"]["both_legs_traded"] == n_traded
    assert out["excess_costs_x2"]["total_return"] < out["excess"]["total_return"]
    lines = [json.loads(x) for x in (tmp_path / "registry.jsonl").read_text().splitlines()]
    assert [x["family"] for x in lines if x.get("type") == "experiment"] == ["R26A"]
    summ = R26.write_outputs(out, r, path)
    assert summ["family"] == "R26A" and summ["verdict"] == out["verdict"]
    assert (tmp_path / "results" / "R26A_path.csv").exists()
    json.dumps(registry._clean(out))
