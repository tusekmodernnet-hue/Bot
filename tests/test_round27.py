"""Round 27: delta-hedged short straddles on Deribit monthly options (cqs.strategies.hedged_straddle,
cqs.research.run_round27, and the monthly functions of cqs.data.deribit_options)."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from cqs import config
from cqs.data import deribit_options as DO
from cqs.research import run_round27 as R27
from cqs.strategies import hedged_straddle as HS
from cqs.strategies import short_straddle as SS

U = "UTC"
H = pd.Timedelta(hours=1)
FRI = pd.Timestamp("2024-01-05", tz=U)
EXP = pd.Timestamp("2024-01-26 08:00", tz=U)


def test_constants():
    assert R27.FAMILY == "R27A" and HS.LEG == 0.05 and R27.MIN_STRADDLES == 300
    assert DO.GRID_MONTHLY == {"BTC": 500, "ETH": 10} and DO.STEPS_MONTHLY == 20 and DO.MIN_TENOR_DAYS == 21
    assert (HS.DELIVERY_FEE, HS.DELIVERY_CAP) == (0.00015, 0.125)
    assert HS.HEDGE_COST.taker_fee == 0.0005 and HS.HEDGE_COST.default_slippage_bps == 2.0 and HS.FILL_HOURS == 12
    assert R27.PARAMS["fill_hours"] == 12 and "window_minutes" not in R27.PARAMS
    e = R27.entry_days()
    assert set(e.dayofweek) == {4} and e[0] == pd.Timestamp("2020-01-03", tz=U) and e[-1] == pd.Timestamp("2025-05-09", tz=U)
    assert DO.target_monthly(e[-1]) == pd.Timestamp("2025-05-30 08:00", tz=U) == R27.LAST_DAY + pd.Timedelta(hours=8)
    assert R27.LAST_DAY + pd.Timedelta(hours=8) < config.HOLDOUT_START
    assert R27.days()[0] == R27.START and R27.days()[-1] == R27.LAST_DAY


def test_monthly_expiries():
    assert DO.monthly_expiry(2024, 6) == pd.Timestamp("2024-06-28 08:00", tz=U)
    assert DO.monthly_expiry(2020, 2) == pd.Timestamp("2020-02-28 08:00", tz=U)
    cases = {"2020-03-06": ("2020-03-27", 21), "2020-03-13": ("2020-04-24", 42), "2020-03-27": ("2020-04-24", 28),
             "2020-12-11": ("2021-01-29", 49), "2025-05-02": ("2025-05-30", 28)}
    for day, (exp, tenor) in cases.items():
        e = DO.target_monthly(pd.Timestamp(day, tz=U))
        assert e == pd.Timestamp(exp + " 08:00", tz=U)
        assert (e - pd.Timestamp(day, tz=U) - pd.Timedelta(hours=8)) / pd.Timedelta(days=1) == tenor


def test_build_monthly_rows_hours_and_holdout(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "PARQUET_DIR", tmp_path / "parquet")
    monkeypatch.setattr(config, "RAW_DIR", tmp_path / "raw")
    seen, asked = [], []

    def fake_row(coin, day, expiry, s_dec, cache, sources, grid=None, steps=DO.SEARCH_STEPS):
        seen.append((day, expiry, grid, steps))
        t0 = day + pd.Timedelta(hours=8)
        return {"day": day, "expiry": expiry, "s_dec": s_dec, "listed": True, "strike": 3000.0, "probes": 1,
                "call_minute": t0, "call_price": 0.1, "call_window_volume": 1.0, "put_minute": t0,
                "put_price": 0.1, "put_window_volume": 1.0, "s_call": s_dec, "s_put": s_dec}

    def fake_hours(name, start, end, cache, sources):
        asked.append((name, start, end))
        return pd.DataFrame({"open_time": [start], "open": [0.1], "close": [0.1], "volume": [1.0]})

    monkeypatch.setattr(DO, "option_row", fake_row)
    monkeypatch.setattr(DO, "hours", fake_hours)
    s = pd.Series(3000.0, index=pd.date_range("2024-01-01", "2024-02-29", freq="D", tz=U))
    p1, p2 = DO.build_monthly("ETH", "2024-01-01", "2024-02-09", log_every=0, s_dec=s)
    assert [d.day for d, *_ in seen] == [5, 12, 19, 26, 2, 9]
    assert {(g, k) for *_, g, k in seen} == {(10, 20)}
    assert [e.day for _, e, *_ in seen] == [26, 23, 23, 23, 23, 29]
    names = sorted(n for n, *_ in asked)
    assert names == sorted(["ETH-26JAN24-3000-C", "ETH-26JAN24-3000-P", "ETH-23FEB24-3000-C", "ETH-23FEB24-3000-P",
                            "ETH-29MAR24-3000-C", "ETH-29MAR24-3000-P"])          # one request per instrument
    starts = {n: a for n, a, _ in asked}
    assert starts["ETH-23FEB24-3000-C"] == pd.Timestamp("2024-01-12 08:00", tz=U)   # its first sale
    assert all(b == pd.Timestamp(n.split("-")[1], tz=U) + pd.Timedelta(hours=7) for n, _, b in asked)
    rows = DO.load_monthly("ETH")
    assert len(rows) == 6 and rows["tenor_days"].tolist() == [21.0, 42.0, 35.0, 28.0, 21.0, 49.0]
    assert len(DO.load_hours("ETH")) == 6 and "options_monthly_hours" in str(p2)
    with pytest.raises(PermissionError):
        DO.build_monthly("ETH", "2025-05-09", "2025-05-16", log_every=0, s_dec=s)


def test_black_scholes_and_implied_vol():
    c, p = HS.bs(100, 95, 0.1, 0.6, "C"), HS.bs(100, 95, 0.1, 0.6, "P")
    assert c - p == pytest.approx(5.0)
    assert HS.bs(100, 100, 0.25, 0.4, "C") == pytest.approx(100 * (2 * HS.ncdf(0.1) - 1))
    assert HS.implied_vol(c, 100, 95, 0.1, "C") == pytest.approx(0.6, abs=1e-5)
    assert HS.implied_vol(p, 100, 95, 0.1, "P") == pytest.approx(0.6, abs=1e-5)
    assert np.isnan(HS.implied_vol(4.9, 100, 95, 0.1, "C"))           # below intrinsic
    assert np.isnan(HS.implied_vol(1.0, 100, 95, 0.0, "C")) and np.isnan(HS.implied_vol(np.nan, 100, 95, 0.1, "C"))
    assert HS.bs(100, 95, 0.0, 0.6, "C") == 5.0 and HS.bs(100, 95, 0.1, 0.0, "P") == 0.0
    assert HS.delta(100, 100, 0.1, 0.6, "C") + HS.delta(100, 100, 0.1, 0.6, "P") == pytest.approx(
        2 * HS.ncdf(0.5 * 0.6 * math.sqrt(0.1)) - 1)
    assert HS.delta(150, 100, 0.0, 0.6, "C") == 1.0 and HS.delta(50, 100, 0.0, 0.6, "P") == -1.0


def test_settlement_fee():
    assert HS.settle_fee(110.0, 100.0, 1.0) == pytest.approx(0.0165)               # 0.015% of 110
    assert HS.settle_fee(100.1, 100.0, 1.0) == pytest.approx(0.0125)               # capped at 12.5% of 0.1
    assert HS.settle_fee(100.0, 100.0, 1.0) == 0.0 and HS.settle_fee(90.0, 100.0, 2.0) == pytest.approx(0.027)


# ------------------------------------------------------------------ the daily path on hand-made data
def _mrow(day, expiry=EXP, k=100.0, c=0.05, p=0.05, s=100.0, traded=True):
    t0 = day + pd.Timedelta(hours=8)
    return {"day": day, "expiry": expiry, "s_dec": s, "listed": True, "strike": k, "probes": 1,
            "call_minute": t0 + pd.Timedelta(minutes=1) if traded else pd.NaT, "call_price": c if traded else np.nan,
            "call_window_volume": 1.0, "put_minute": t0 + pd.Timedelta(minutes=2), "put_price": p,
            "put_window_volume": 1.0, "s_call": s if traded else np.nan, "s_put": s,
            "tenor_days": (expiry - t0) / pd.Timedelta(days=1)}


def _perp(jump_at=None, to=110.0):
    idx = pd.date_range("2024-01-04", "2024-01-27", freq="h", tz=U)
    px = np.where(idx >= jump_at, to, 100.0) if jump_at is not None else np.full(len(idx), 100.0)
    return pd.DataFrame({"open": px, "close": px}, index=idx)


def _case(perp=None, rows=None, hours=None, delivery=100.0, funding=0.0, **kw):
    days = pd.date_range(FRI, EXP.floor("D"), freq="D", tz=U)
    perp = _perp() if perp is None else perp
    rows = pd.DataFrame([_mrow(FRI)]).set_index("day") if rows is None else rows
    hours = pd.DataFrame(columns=["instrument", "open_time", "open", "close", "volume"]) if hours is None else hours
    fund = pd.Series(funding, index=perp.index + H)
    return HS.simulate({"BTC": rows}, {"BTC": hours}, {"BTC": perp}, {"BTC": fund},
                       {"BTC": pd.Series([delivery], index=[EXP])}, pd.Series(0.0, index=days), days, **kw)


def test_fills_from_hours():
    """Each leg fills at the opening trade of its first traded hour from 08:00 to 19:59, converted at the perpetual's
    open of that hour; trades before 08:00, hours without volume and hours from 20:00 do not count."""
    w2 = FRI + pd.Timedelta(days=7)
    rows = pd.DataFrame([_mrow(FRI), _mrow(w2), _mrow(w2 + pd.Timedelta(days=7))]).set_index("day")
    rows.loc[w2 + pd.Timedelta(days=7), "listed"] = False
    t0, t2 = FRI + pd.Timedelta(hours=8), w2 + pd.Timedelta(hours=8)
    perp = _perp(jump_at=t0 + 3 * H, to=110.0)
    c, p = DO.option_name("BTC", EXP, 100, "C"), DO.option_name("BTC", EXP, 100, "P")
    hrs = pd.DataFrame([
        (c, t0 - H, 0.07, 0.07, 2.0),            # before 08:00
        (c, t0, 0.08, 0.08, 0.0),                # no trade
        (c, t0 + 3 * H, 0.06, 0.065, 1.0),       # the call's fill: 11:00, perpetual 110
        (c, t0 + 4 * H, 0.05, 0.05, 1.0),
        (p, t0, 0.04, 0.045, 3.0),               # the put's fill: 08:00, perpetual 100
        (c, t2 + 11 * H, 0.03, 0.03, 1.0),       # week 2: the call trades at 19:00 ...
        (p, t2 + 12 * H, 0.05, 0.05, 1.0),       # ... the put only at 20:00
    ], columns=["instrument", "open_time", "open", "close", "volume"])
    out = HS.fills_from_hours(rows, hrs, perp["open"], "BTC")
    a, b, z = out.iloc[0], out.iloc[1], out.iloc[2]
    assert (a["call_minute"], a["call_price"], a["s_call"]) == (t0 + 3 * H, 0.06, 110.0)
    assert (a["put_minute"], a["put_price"], a["s_put"]) == (t0, 0.04, 100.0)
    assert SS.traded(a)
    assert (b["call_minute"], b["call_price"], b["s_call"]) == (t2 + 11 * H, 0.03, 110.0)
    assert pd.isna(b["put_minute"]) and np.isnan(b["put_price"]) and np.isnan(b["s_put"]) and not SS.traded(b)
    assert pd.isna(z["call_minute"]) and pd.isna(z["put_minute"]) and not SS.traded(z)
    assert HS.fills_from_hours(rows, hrs, perp["open"], "BTC", window=13).iloc[1]["put_minute"] == t2 + 12 * H
    assert rows["call_minute"].iloc[0] == t0 + pd.Timedelta(minutes=1)        # the input is not changed
    path, _ = _case(rows=out.iloc[:1], hedge=False)
    n = 0.05 / 100.0
    v0, prem = 0.06 * 110.0 + 0.04 * 100.0, 0.0595 * 110.0 + 0.0395 * 100.0
    fee = min(0.0003 * 110.0, 0.125 * 0.0595 * 110.0) + min(0.0003 * 100.0, 0.125 * 0.0395 * 100.0)
    assert path["BTC_entry_cost"].iloc[0] == pytest.approx(n * (prem - v0 - fee))


def test_unhedged_known_case():
    path, closed = _case(hedge=False)
    n = 0.05 / 100.0
    assert path["BTC_sold"].iloc[0] and not path["BTC_sold"].iloc[1:].any()
    assert path["BTC_entry_cost"].iloc[0] == pytest.approx(n * (9.9 - 10.0 - 0.06))   # one tick and the fees
    assert path["BTC_premium"].iloc[0] == pytest.approx(n * 9.9)
    assert len(closed) == 1 and closed[0]["payoff"] == 0.0 and closed[0]["delivery_fee"] == 0.0
    assert closed[0]["premium"] == pytest.approx(9.9) and closed[0]["fee"] == pytest.approx(0.06)
    assert closed[0]["pnl_option"] == pytest.approx(n * 9.84)
    final = path["equity_start"].iloc[-1] * (1 + path["ret"].iloc[-1])
    assert final == pytest.approx(1 + n * 9.84)
    assert (path["BTC_option_pnl"].iloc[1:] > 0).all()                 # time decay at a fixed volatility
    assert (path["BTC_hedge"] == 0).all() and path["BTC_open"].iloc[-1] == 0
    assert path["tied"].iloc[0] == 0.0
    assert path["tied"].iloc[1] == pytest.approx(0.5 * 2 * n * 100.0 / path["equity_start"].iloc[1])


def test_hedge_costs_and_attribution():
    path, closed = _case()
    n = 0.05 / 100.0
    assert path["BTC_hedge"].iloc[0] == 0.0 and path["BTC_hedge"].iloc[1] > 0         # joins the hedge next day
    usd = lambda col: float((path[col] * path["equity_start"]).sum())
    assert usd("BTC_hedge_pnl") == pytest.approx(0.0, abs=1e-15) and usd("BTC_hedge_cost") < 0
    final = path["equity_start"].iloc[-1] * (1 + path["ret"].iloc[-1])
    assert final == pytest.approx(1 + n * 9.84 + usd("BTC_hedge_cost"))
    q = path["BTC_hedge"].iloc[1] * path["equity_start"].iloc[1] / 100.0          # coins bought on day 2
    assert -path["BTC_hedge_cost"].iloc[1] * path["equity_start"].iloc[1] == pytest.approx(q * 100.0 * 0.0007)


def test_hedge_gains_on_a_move_and_settlement_fee():
    jump = pd.Timestamp("2024-01-10 12:00", tz=U)
    path, closed = _case(perp=_perp(jump), delivery=110.0)
    n = 0.05 / 100.0
    usd = lambda col: float((path[col] * path["equity_start"]).sum())
    day = jump.floor("D") + pd.Timedelta(days=1)
    assert path.loc[day, "BTC_hedge_pnl"] > 0 and path.loc[day, "BTC_option_pnl"] < 0
    assert closed[0]["pnl_hedge"] == pytest.approx(usd("BTC_hedge_pnl"))
    assert closed[0]["payoff"] == pytest.approx(10.0) and closed[0]["delivery_fee"] == pytest.approx(0.0165)
    assert closed[0]["pnl_option"] == pytest.approx(n * (9.9 - 0.06 - 10.0 - 0.0165))
    unhedged, _ = _case(perp=_perp(jump), delivery=110.0, hedge=False)
    assert unhedged["BTC_hedge_pnl"].sum() == 0.0


def test_funding_on_the_hedge():
    path, _ = _case(funding=1e-4)
    paid = path["BTC_funding"]
    assert paid.iloc[0] == 0.0 and paid.iloc[1] == 0.0 and (paid.iloc[2:-1] < 0).all()
    h = path["BTC_hedge"].iloc[1] * path["equity_start"].iloc[1] / 100.0
    assert -paid.iloc[2] * path["equity_start"].iloc[2] == pytest.approx(h * 100.0 * 1e-4 * 24)


def test_marks_use_the_last_traded_hour():
    name = "BTC-26JAN24-100-C"
    t1, t2 = pd.Timestamp("2024-01-08 05:00", tz=U), pd.Timestamp("2024-01-08 06:00", tz=U)
    tau = HS.years(t2 + H, EXP)
    price = HS.bs(100.0, 100.0, tau, 0.9, "C") / 100.0
    hours = pd.DataFrame({"instrument": [name, name, name], "open_time": [t1, t2, t2 + 3 * H],
                          "open": [0.04, price, 0.01], "close": [0.04, price, 0.01], "volume": [1.0, 2.0, 0.0]})
    m = HS.Marks(hours, _perp()["close"])
    iv = m.latest_iv(name, 100.0, EXP, "C", pd.Timestamp("2024-01-07 08:00", tz=U), pd.Timestamp("2024-01-08 08:00", tz=U))
    assert iv == pytest.approx(0.9, abs=1e-5)                          # the 06:00 hour; the 09:00 one had no trade
    assert np.isnan(m.latest_iv(name, 100.0, EXP, "C", t2 + H, t2 + 2 * H))
    path, _ = _case(hours=hours)
    flat, _ = _case()
    d = pd.Timestamp("2024-01-08", tz=U)
    assert path.loc[d, "BTC_option_pnl"] < flat.loc[d, "BTC_option_pnl"]   # a higher volatility marks the short down


def test_no_look_ahead():
    later = pd.DataFrame({"instrument": ["BTC-26JAN24-100-C"], "open_time": [pd.Timestamp("2024-01-15 10:00", tz=U)],
                          "open": [0.2], "close": [0.2], "volume": [1.0]})
    a, _ = _case()
    b, _ = _case(hours=later)
    cut = pd.Timestamp("2024-01-15", tz=U)
    pd.testing.assert_frame_equal(a.loc[:cut], b.loc[:cut])
    assert not a.loc[cut + pd.Timedelta(days=1):].equals(b.loc[cut + pd.Timedelta(days=1):])
    late = pd.DataFrame([_mrow(FRI)]).set_index("day")
    late["call_minute"] = FRI + pd.Timedelta(hours=8, minutes=55)
    c, _ = _case(rows=late)
    assert c["BTC_hedge"].iloc[0] == 0.0                               # the sale is not known at 08:00


def test_skips_a_week_without_both_trades_and_needs_delivery():
    rows = pd.DataFrame([_mrow(FRI, traded=False)]).set_index("day")
    path, closed = _case(rows=rows)
    assert not path["BTC_sold"].any() and closed == [] and (path["ret"] == 0).all()
    with pytest.raises(RuntimeError):
        _case(delivery=np.nan)


def test_verdict():
    assert R27.verdict(2.0, 100, True) == "too_few_straddles"
    assert R27.verdict(-0.1, 400, False) == "negative" and R27.verdict(np.nan, 400, False) == "negative"
    assert R27.verdict(0.5, 400, False) == "positive_no_candidate" and R27.verdict(2.5, 400, True) == "candidate"


def test_checks():
    out = {"excess": {"sharpe": 2.5, "max_drawdown": -0.1}, "excess_costs_x2": {"total_return": 0.3},
           "regimes": {"bull": {"sharpe": 1.0}, "bear": {"sharpe": 0.5}, "range": {"sharpe": 0.1}},
           "benchmarks_same_window": {"b": {"sharpe": 1.2}}, "dsr_program_null_variance": 0.97,
           "sharpe_halves": [2.0, 3.0], "decisions": {"straddles": 400, "contribution_by_coin": {"BTC": 0.2, "ETH": 0.1}}}
    assert all(R27.checks(out).values()) and len(R27.checks(out)) == 9
    out["decisions"]["contribution_by_coin"]["ETH"] = -0.01
    out["regimes"]["bear"]["sharpe"] = -0.2
    failed = {k for k, v in R27.checks(out).items() if not v}
    assert failed == {"both_coins_positive", "sharpe_ge_0_bull_bear_range"}


def test_runner_refuses_without_preregistration(monkeypatch):
    monkeypatch.setattr(R27, "preregistered", lambda: False)
    with pytest.raises(SystemExit):
        R27.main([])


def test_runner_keeps_a_logged_family(monkeypatch, capsys):
    monkeypatch.setattr(R27, "preregistered", lambda: True)
    monkeypatch.setattr(R27, "_done", lambda: True)
    assert R27.main([]) == 0
    assert "not rerun" in capsys.readouterr().out


# ------------------------------------------------------------------ end to end on synthetic options
def synthetic(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(R27.START - pd.Timedelta(days=2), R27.LAST_DAY + pd.Timedelta(days=1), freq="h", tz=U)
    rows, hours, perp, funding, delivery = {}, {}, {}, {}, {}
    for c in DO.COINS:
        px = (9000.0 if c == "BTC" else 200.0) * np.exp(np.cumsum(rng.normal(0, 0.6 / math.sqrt(8760), len(idx))))
        perp[c] = pd.DataFrame({"open": px, "close": px}, index=idx)
        close = perp[c]["close"]
        recs = []
        for i, d in enumerate(R27.entry_days()):
            e = DO.target_monthly(d)
            s = float(close.loc[d + pd.Timedelta(hours=7)])
            k = round(s / DO.GRID_MONTHLY[c]) * DO.GRID_MONTHLY[c]
            tau = HS.years(d + pd.Timedelta(hours=8), e)
            r = _mrow(d, e, k=k, c=HS.bs(s, k, tau, 0.65, "C") / s, p=HS.bs(s, k, tau, 0.65, "P") / s, s=s,
                      traded=(i % 7 != 0))
            recs.append(r)
        rows[c] = pd.DataFrame(recs).set_index("day")
        hours[c] = pd.DataFrame(columns=["instrument", "open_time", "open", "close", "volume"])
        funding[c] = pd.Series(2e-6, index=idx + H)
        exp = sorted({pd.Timestamp(x) for x in rows[c]["expiry"]})
        delivery[c] = pd.Series([float(close.loc[x - H]) for x in exp], index=pd.DatetimeIndex(exp))
    btc = pd.Series(9000.0 * np.exp(np.cumsum(rng.normal(0, 0.02, 2400))),
                    index=pd.date_range("2019-01-01", periods=2400, freq="D", tz=U))
    return {"rows": rows, "rows_1h": rows, "hours": hours, "perp": perp, "funding": funding, "delivery": delivery,
            "rf": pd.Series(0.03, index=R27.days()), "btc": btc, "fingerprint": "synthetic"}


def test_round27_run_end_to_end_logs_one_trial(monkeypatch, tmp_path):
    from cqs.research import metrics_window, registry
    monkeypatch.setattr(config, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    monkeypatch.setattr(R27, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(metrics_window, "benchmarks_in_window", lambda *a, **k: {})
    d = synthetic(7)
    out, r, path, closed = R27.run(d)
    assert out["period"] == ("2020-01-03", "2025-05-30") and len(r) == len(R27.days())
    n_sold = sum(1 for i in range(len(R27.entry_days())) if i % 7 != 0)
    assert out["decisions"]["by_coin"] == {"BTC": n_sold, "ETH": n_sold} and len(closed) == 2 * n_sold
    assert out["n_trials_program"] == 1 and out["verdict"] in {"negative", "positive_no_candidate", "candidate"}
    assert out["checks"]["beats_benchmarks"] is False and out["candidate"] is False
    assert out["facts"]["coins"]["BTC"]["both_legs_traded"] == n_sold and out["facts"]["delivery_missing"] == {
        "BTC": 0, "ETH": 0}
    assert out["excess_costs_x2"]["total_return"] < out["excess"]["total_return"]
    assert 3.0 < out["decisions"]["open_straddles_mean"]["BTC"] < 7.0
    assert "same_sales_unhedged" in out["diagnostics"]
    lines = [json.loads(x) for x in (tmp_path / "registry.jsonl").read_text().splitlines()]
    assert [x["family"] for x in lines if x.get("type") == "experiment"] == ["R27A"]
    summ = R27.write_outputs(out, r, path, closed)
    assert summ["family"] == "R27A" and (tmp_path / "results" / "R27A_straddles.csv").exists()
    json.dumps(registry._clean(out))
