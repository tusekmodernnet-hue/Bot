"""Round 25: short next-day ATM straddles on Deribit (cqs.data.deribit_options, cqs.strategies.short_straddle,
cqs.research.run_round25)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from cqs import config
from cqs.data import deribit_options as DO
from cqs.research import run_round25 as R25
from cqs.strategies import short_straddle as SS

U = "UTC"


def test_constants():
    assert (SS.LEG, SS.TICKS, SS.FEE_RATE, SS.FEE_CAP, SS.MARGIN) == (0.25, 1, 0.0003, 0.125, 0.5)
    assert DO.GRID == {"BTC": 500, "ETH": 25} and DO.SEARCH_STEPS == 4 and DO.WINDOW_MINUTES == 60
    assert DO.tick(0.0049) == 0.0001 and DO.tick(0.005) == 0.0005 and DO.tick(0.03) == 0.0005
    assert (R25.START, R25.LAST_DAY) == (pd.Timestamp("2022-01-01", tz=U), pd.Timestamp("2025-05-31", tz=U))
    assert len(R25.expiry_days()) == 1247 and R25.MIN_STRADDLES == 1000


def test_option_name_and_strike_candidates():
    exp = pd.Timestamp("2022-03-05 08:00", tz=U)
    assert DO.option_name("BTC", exp, 42000, "C") == "BTC-5MAR22-42000-C"
    assert DO.option_name("ETH", pd.Timestamp("2023-12-31 08:00", tz=U), 2275.0, "P") == "ETH-31DEC23-2275-P"
    assert DO.strike_candidates(41462.5, 500)[:3] == [41500, 41000, 42000]
    assert DO.strike_candidates(41250.0, 500)[:2] == [41000, 41500]          # a tie goes to the lower strike
    assert len(DO.strike_candidates(2735.9, 25)) == 9 and DO.strike_candidates(2735.9, 25)[0] == 2725


def _minutes(start, vols, prices):
    t = pd.date_range(start, periods=len(vols), freq="min", tz=U)
    return pd.DataFrame({"open_time": t, "open": prices, "close": prices, "volume": vols})


def test_first_trade():
    t0 = pd.Timestamp("2022-03-04 08:00", tz=U)
    m, p, v = DO.first_trade(_minutes(t0, [0, 0, 2.0, 1.0], [0.01, 0.01, 0.012, 0.013]))
    assert m == t0 + pd.Timedelta(minutes=2) and p == 0.012 and v == 3.0
    m, p, v = DO.first_trade(_minutes(t0, [0, 0], [0.01, 0.01]))
    assert pd.isna(m) and np.isnan(p) and v == 0.0
    assert pd.isna(DO.first_trade(None)[0])


def test_atm_row_takes_the_nearest_listed_strike(monkeypatch):
    day = pd.Timestamp("2022-03-04", tz=U)
    t0 = day + pd.Timedelta(hours=8)
    calls = []

    def fake(instrument, start, cache, sources, n=60):
        calls.append(instrument)
        assert start == t0
        if instrument == "BTC-PERPETUAL":
            return _minutes(t0, [5.0] * 4, [41400.0, 41410.0, 41420.0, 41430.0])
        if "-41500-" in instrument:
            return None                                          # never listed
        if instrument.endswith("-C"):
            return _minutes(t0, [0, 3.0, 0, 0], [0.02, 0.021, 0.021, 0.021])
        return _minutes(t0, [0, 0, 0, 1.0], [0.01, 0.01, 0.01, 0.0105])

    monkeypatch.setattr(DO, "minutes", fake)
    row = DO.atm_row("BTC", day, 41462.5, None, {})
    assert calls[:3] == ["BTC-5MAR22-41500-C", "BTC-5MAR22-41000-C", "BTC-5MAR22-41000-P"]
    assert row["listed"] and row["strike"] == 41000 and row["probes"] == 2
    assert row["call_minute"] == t0 + pd.Timedelta(minutes=1) and row["call_price"] == 0.021
    assert row["put_minute"] == t0 + pd.Timedelta(minutes=3) and row["put_price"] == 0.0105
    assert (row["s_call"], row["s_put"]) == (41410.0, 41430.0)
    assert row["expiry"] == pd.Timestamp("2022-03-05 08:00", tz=U)


def test_atm_row_without_trades_skips_the_perpetual(monkeypatch):
    day = pd.Timestamp("2022-03-04", tz=U)
    seen = []

    def fake(instrument, start, cache, sources, n=60):
        seen.append(instrument)
        return _minutes(start, [0, 0], [0.01, 0.01])

    monkeypatch.setattr(DO, "minutes", fake)
    row = DO.atm_row("ETH", day, 2735.9, None, {})
    assert row["listed"] and row["strike"] == 2725 and "ETH-PERPETUAL" not in seen
    assert pd.isna(row["call_minute"]) and not SS.traded(pd.Series(row))


def test_minutes_refuse_the_holdout():
    with pytest.raises(PermissionError):
        DO.minutes("BTC-1JUN25-100000-C", pd.Timestamp("2025-05-31 23:30", tz=U), None, {})
    with pytest.raises(PermissionError):
        DO.build_atm("BTC", "2025-05-30", "2025-05-31")


def test_decision_price_is_the_close_of_the_0700_bar(monkeypatch):
    from cqs.data import deribit
    t = pd.date_range("2022-03-04 00:00", periods=48, freq="h", tz=U)
    k = pd.DataFrame({"open_time": t, "open": np.arange(48.0), "close": np.arange(48.0) + 0.5})
    monkeypatch.setattr(deribit, "load_candles", lambda name: k)
    s = DO.decision_prices("BTC")
    assert s.loc[pd.Timestamp("2022-03-04", tz=U)] == 7.5 and s.loc[pd.Timestamp("2022-03-05", tz=U)] == 31.5


def test_delivery_prices_drop_holdout_records(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "PARQUET_DIR", tmp_path / "parquet")
    pages = {
        0: [{"date": "2025-06-02", "delivery_price": 9.0}, {"date": "2025-06-01", "delivery_price": 9.0},
            {"date": "2025-05-31", "delivery_price": 3.0}, {"date": "2025-05-30", "delivery_price": 2.0}],
        100: [{"date": "2025-05-29", "delivery_price": 1.0}, {"date": "2021-12-29", "delivery_price": 0.5}],
    }

    def fake(url, retries=6, pause=0.05):
        off = int(url.split("offset=")[1].split("&")[0])
        return "ok", json.dumps({"result": {"data": pages.get(off, [])}})

    monkeypatch.setattr(DO, "_request", fake)
    monkeypatch.setattr(DO, "_delivery_start_offset", lambda today=None, margin=10: 0)
    DO.build_delivery("BTC", "2021-12-30")
    s = DO.load_delivery("BTC")
    assert list(s.to_numpy()) == [1.0, 2.0, 3.0] and s.index.max() == pd.Timestamp("2025-05-31 08:00", tz=U)
    man = json.loads(config.PARQUET_DIR.joinpath("deribit/delivery_prices/btc_usd/all.manifest.json").read_text())
    assert man["rows"] == 3 and man["last"].startswith("2025-05-31")
    pages[0] = pages[0][:2]                                      # first page entirely inside the holdout
    with pytest.raises(RuntimeError):
        DO.build_delivery("BTC", "2021-12-30")
    pages[0] = [{"date": "2025-05-20", "delivery_price": 1.0}]   # first page starts below it: records skipped
    with pytest.raises(RuntimeError):
        DO.build_delivery("BTC", "2021-12-30")


def test_fill_and_fees():
    assert SS.fill_price(0.0105) == pytest.approx(0.0100) and SS.fill_price(0.0045) == pytest.approx(0.0044)
    assert SS.fill_price(0.0105, 2) == pytest.approx(0.0095) and SS.fill_price(0.0001, 3) == 0.0
    assert SS.fee_usd(0.001, 40000.0) == pytest.approx(5.0)       # capped at 12.5% of the option price
    assert SS.fee_usd(0.01, 40000.0) == pytest.approx(12.0)       # 0.03% of the underlying
    assert SS.fee_usd(0.01, 40000.0, 2.0) == pytest.approx(24.0)


def _row(day, k=40000.0, c=0.0105, p=0.0095, s=40000.0, traded=True):
    t0 = day + pd.Timedelta(hours=8)
    return {"day": day, "expiry": t0 + pd.Timedelta(days=1), "s_dec": s, "listed": True, "strike": k, "probes": 1,
            "call_minute": t0 if traded else pd.NaT, "call_price": c if traded else np.nan, "call_window_volume": 1.0,
            "put_minute": t0, "put_price": p, "put_window_volume": 1.0, "s_call": s if traded else np.nan,
            "s_put": s}


def test_straddle_pnl_known_case():
    x = SS.straddle(pd.Series(_row(pd.Timestamp("2023-01-01", tz=U))), 41000.0)
    assert x["premium"] == pytest.approx(760.0)                    # (0.0100 + 0.0090) x 40,000
    assert x["fee"] == pytest.approx(24.0) and x["payoff"] == pytest.approx(1000.0)
    assert x["pnl"] == pytest.approx(-264.0)
    y = SS.straddle(pd.Series(_row(pd.Timestamp("2023-01-01", tz=U))), 40000.0)
    assert y["payoff"] == 0.0 and y["pnl"] == pytest.approx(736.0)


def test_simulate_sizing_compounding_and_tbill_on_margin():
    d0 = pd.Timestamp("2023-01-01", tz=U)
    rows = pd.DataFrame([_row(d0), _row(d0 + pd.Timedelta(days=1), traded=False), _row(d0 + pd.Timedelta(days=2))])
    rows = rows.set_index("day")
    dates = pd.date_range(d0 + pd.Timedelta(days=1), periods=3, freq="D", tz=U)
    deliv = pd.Series([41000.0, 40000.0, 40000.0], index=dates + pd.Timedelta(hours=8))
    rf = pd.Series(0.0365, index=dates)
    path = SS.simulate({"BTC": rows}, {"BTC": deliv}, rf, dates)
    n = 0.25 / 40000.0                                             # coins per unit of equity
    r1 = n * -264.0
    assert path["ret"].iloc[0] == pytest.approx(r1)
    assert path["tied"].iloc[0] == pytest.approx(0.25)              # 0.5 x (call + put notional = 0.5)
    assert path["excess"].iloc[0] == pytest.approx(r1 - 0.25 * 0.0001)
    assert path["ret"].iloc[1] == 0.0 and path["tied"].iloc[1] == 0.0 and not path["BTC_traded"].iloc[1]
    e2 = 1 + r1                                                    # day 3 is sized on the compounded equity
    assert path["equity_start"].iloc[2] == pytest.approx(e2)
    assert path["ret"].iloc[2] == pytest.approx(0.25 * e2 / 40000.0 * 736.0 / e2)
    assert path["BTC_contrib"].sum() == pytest.approx(path["excess"].sum())


def test_simulate_needs_the_delivery_price():
    d0 = pd.Timestamp("2023-01-01", tz=U)
    rows = pd.DataFrame([_row(d0)]).set_index("day")
    dates = pd.DatetimeIndex([d0 + pd.Timedelta(days=1)])
    with pytest.raises(RuntimeError):
        SS.simulate({"BTC": rows}, {"BTC": pd.Series(dtype=float)}, pd.Series(0.0, index=dates), dates)


def test_no_look_ahead_in_the_row():
    """The straddle sold on day d settles on the delivery of d + 1 and is sized on the equity known at 08:00 of d."""
    d0 = pd.Timestamp("2023-01-01", tz=U)
    rows = pd.DataFrame([_row(d0), _row(d0 + pd.Timedelta(days=1))]).set_index("day")
    dates = pd.date_range(d0 + pd.Timedelta(days=1), periods=2, freq="D", tz=U)
    deliv = pd.Series([40000.0, 40000.0], index=dates + pd.Timedelta(hours=8))
    a = SS.simulate({"BTC": rows}, {"BTC": deliv}, pd.Series(0.0, index=dates), dates)
    deliv2 = deliv.copy()
    deliv2.iloc[1] = 50000.0                                       # a later settlement cannot change the first day
    b = SS.simulate({"BTC": rows}, {"BTC": deliv2}, pd.Series(0.0, index=dates), dates)
    assert a["ret"].iloc[0] == b["ret"].iloc[0] and a["ret"].iloc[1] != b["ret"].iloc[1]


def _out(**kw):
    base = {"excess": {"sharpe": 2.5, "max_drawdown": -0.1}, "excess_costs_x2": {"total_return": 0.1},
            "regimes": {"bull": {"sharpe": 1.0}, "bear": {"sharpe": 0.5}, "range": {"sharpe": 2.0}},
            "benchmarks_same_window": {"b": {"sharpe": 0.9}}, "dsr_program_null_variance": 0.97,
            "sharpe_halves": [1.0, 3.0],
            "decisions": {"straddles": 2400, "contribution_by_coin": {"BTC": 0.2, "ETH": 0.1}}}
    base.update(kw)
    return base


def test_checks():
    c = R25.checks(_out())
    assert len(c) == 9 and all(c.values())
    assert not R25.checks(_out(decisions={"straddles": 999, "contribution_by_coin": {"BTC": 1, "ETH": 1}}))[
        "straddles_ge_1000"]
    assert not R25.checks(_out(decisions={"straddles": 2400, "contribution_by_coin": {"BTC": 0.2, "ETH": -0.01}}))[
        "both_coins_positive"]
    assert not R25.checks(_out(dsr_program_null_variance=0.9))["dsr_ge_0_95"]
    assert not R25.checks(_out(excess={"sharpe": 2.5, "max_drawdown": -0.3}))["max_dd_within_25pct"]
    assert not R25.checks(_out(excess_costs_x2={"total_return": -0.01}))["positive_at_costs_x2"]
    reg = {"bull": {"sharpe": -0.1}, "bear": {"sharpe": 0.0}, "range": {"sharpe": 2.0}}
    assert not R25.checks(_out(regimes=reg))["sharpe_ge_0_bull_bear_range"]
    assert not R25.checks(_out(excess={"sharpe": 0.8, "max_drawdown": -0.02}))["beats_benchmarks"]


def test_runner_refuses_without_preregistration(monkeypatch):
    monkeypatch.setattr(R25, "preregistered", lambda: False)
    with pytest.raises(SystemExit):
        R25.main([])


def test_runner_keeps_a_logged_family(monkeypatch, capsys):
    monkeypatch.setattr(R25, "preregistered", lambda: True)
    monkeypatch.setattr(R25, "_done", lambda: True)
    assert R25.main([]) == 0
    assert "not rerun" in capsys.readouterr().out


# ------------------------------------------------------------------ end to end on synthetic options
def synthetic(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    entry = pd.date_range(R25.FIRST_ENTRY, R25.LAST_ENTRY, freq="D", tz=U)
    rows, delivery = {}, {}
    for k, c in enumerate(DO.COINS):
        s = (30000.0 if c == "BTC" else 2000.0) * np.exp(np.cumsum(rng.normal(0, 0.03, len(entry) + 1)))
        grid = DO.GRID[c]
        recs = []
        for i, d in enumerate(entry):
            kk = round(s[i] / grid) * grid
            prem = 0.8 * 0.03 * 1.1 / 2                             # implied 10% above the simulated move
            r = _row(d, k=kk, c=prem, p=prem, s=s[i], traded=(i % 17 != 0))
            recs.append(r)
        rows[c] = pd.DataFrame(recs).set_index("day")
        delivery[c] = pd.Series(s[1:], index=entry + pd.Timedelta(days=1, hours=8))
    btc = pd.Series(30000.0 * np.exp(np.cumsum(rng.normal(0, 0.02, 1700))),
                    index=pd.date_range("2020-12-01", periods=1700, freq="D", tz=U))
    return {"rows": rows, "delivery": delivery, "rf": pd.Series(0.03, index=R25.expiry_days()), "btc": btc,
            "fingerprint": "synthetic"}


def test_round25_run_end_to_end_logs_one_trial(monkeypatch, tmp_path):
    from cqs.research import metrics_window
    monkeypatch.setattr(config, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    monkeypatch.setattr(R25, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(metrics_window, "benchmarks_in_window", lambda *a, **k: {})
    d = synthetic(3)
    out, r, path = R25.run(d)
    assert out["period"] == ("2022-01-01", "2025-05-31") and len(r) == 1247 and r.index[0] == R25.START
    assert out["n_trials_program"] == 1
    n_entry = len(pd.date_range(R25.FIRST_ENTRY, R25.LAST_ENTRY))
    n_skip = sum(1 for i in range(n_entry) if i % 17 == 0)
    assert n_entry == 1247 and out["decisions"]["by_coin"] == {"BTC": n_entry - n_skip, "ETH": n_entry - n_skip}
    assert set(out["checks"]) == {"straddles_ge_1000", "sharpe_ge_1", "dsr_ge_0_95", "both_halves_positive",
                                  "max_dd_within_25pct", "positive_at_costs_x2", "sharpe_ge_0_bull_bear_range",
                                  "beats_benchmarks", "both_coins_positive"}
    assert out["checks"]["beats_benchmarks"] is False and out["candidate"] is False   # no benchmark: never passes
    assert out["facts"]["coins"]["BTC"]["both_legs_traded"] == n_entry - n_skip
    assert out["facts"]["entry_days"] == 1247 and out["facts"]["delivery_missing"] == {"BTC": 0, "ETH": 0}
    assert path["tied"].max() == pytest.approx(0.5)
    assert out["excess_costs_x2"]["total_return"] < out["excess"]["total_return"]
    lines = [json.loads(x) for x in (tmp_path / "registry.jsonl").read_text().splitlines()]
    assert [x["family"] for x in lines if x.get("type") == "experiment"] == ["R25A"]
    summ = R25.write_outputs(out, r, path)
    assert summ["family"] == "R25A" and (tmp_path / "results" / "R25A_path.csv").exists()
    json.dumps(registry_clean(out))


def registry_clean(x):
    from cqs.research import registry
    return registry._clean(x)
