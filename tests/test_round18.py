"""Round 18 building blocks on cases with known answers, look-ahead mutation tests and the separate minute store
(R18A: short a new perpetual in the hours after its launch, until a day after the launch)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cqs.backtest.costs import CostModel
from cqs.data import minute_windows as MW
from cqs.data import store
from cqs.research import run_round18 as R18
from cqs.strategies import listing_day as LD

UTC = "UTC"
MIN = pd.Timedelta(minutes=1)
COSTS = CostModel(default_slippage_bps=20.0)            # 0.25% a leg
C = 0.0025


def ts(s):
    return pd.Timestamp(s, tz=UTC)


def bars(t0, n, price=100.0, qv=1e5, start=None, trades=10):
    """n one-minute bars from t0 at a flat price; bars before t0 from `start` have no trades."""
    idx = pd.date_range(t0, periods=n, freq="1min", tz=UTC)
    b = pd.DataFrame({"open": price, "high": price, "low": price, "close": price, "volume": 1.0,
                      "quote_volume": qv, "trades": trades}, index=idx)
    if start is not None:
        pre = pd.date_range(start, t0 - MIN, freq="1min", tz=UTC)
        b = pd.concat([pd.DataFrame({"open": price, "high": price, "low": price, "close": price, "volume": 0.0,
                                     "quote_volume": 0.0, "trades": 0}, index=pre), b])
    b.index.name = "open_time"
    return b


def set_price(b, t_from, price):
    m = b.index >= t_from
    b.loc[m, ["open", "high", "low", "close"]] = price
    return b


def one_event(sym, t0, kind="R7C"):
    return pd.DataFrame({"symbol": [sym], "d0": [t0.normalize()], "T0": [t0], "kind": [kind]})


def no_funding():
    return pd.DataFrame({"funding_time": pd.Series(dtype="datetime64[ns, UTC]"), "interval_hours": [], "rate": []})


def funding(*rows):
    return pd.DataFrame({"funding_time": [ts(t) for t, _ in rows], "interval_hours": 8, "rate": [r for _, r in rows]})


# ------------------------------------------------------------------ launch time and events
def test_launch_time_is_the_first_bar_with_trades_on_the_listing_day():
    b = bars(ts("2024-03-01 10:30"), 600, start=ts("2024-03-01 00:00"))
    assert LD.launch_time(b, ts("2024-03-01")) == ts("2024-03-01 10:30")
    assert LD.launch_time(b, ts("2024-03-05")) is None
    ev, skipped = LD.events(pd.Series({"AUSDT": ts("2024-03-01"), "BUSDT": ts("2024-03-02")}),
                            {"AUSDT": b}, {"AUSDT": "R8B"})
    assert ev.to_dict("records") == [{"symbol": "AUSDT", "d0": ts("2024-03-01"), "T0": ts("2024-03-01 10:30"),
                                      "kind": "R8B"}]
    assert skipped == {"no_bars": 1, "no_trades_on_d0": 0}


def test_volume_before_the_entry_counts_only_bars_closed_by_then():
    t0 = ts("2024-03-01 10:00")
    b = bars(t0, 60, qv=1e5)
    b.loc[t0 + 30 * MIN, "quote_volume"] = 1e9                 # the entry bar itself: not known at the decision
    assert LD.quote_volume_before(b, t0, t0 + 30 * MIN) == pytest.approx(30 * 1e5)


# ------------------------------------------------------------------ P&L
def test_short_opens_e_minutes_after_launch_and_closes_1435_minutes_after_it():
    t0 = ts("2024-03-01 10:00")
    b = set_price(bars(t0, 1500, qv=2e5), t0 + 600 * MIN, 90.0)
    pnl, skipped = LD.simulate(one_event("AUSDT", t0), {"AUSDT": b}, {"AUSDT": no_funding()}, COSTS, 30, None)
    t = pnl.iloc[0]
    assert t["entry"] == t0 + 30 * MIN and t["exit"] == t0 + 1435 * MIN
    assert t["p_entry"] == 100.0 and t["p_exit"] == 90.0
    assert t["price"] == pytest.approx(0.10)
    assert t["cost"] == pytest.approx(C + C * 0.9) and t["cost_in"] == pytest.approx(C)
    assert t["r"] == pytest.approx(0.10 - C - C * 0.9)
    assert not t["stop"] and not t["forced"] and t["funding"] == 0.0
    assert skipped == {"low_volume": 0, "no_entry_bar": 0, "capacity": 0, "past_research_end": 0}


def test_a_listing_with_less_than_2m_before_the_entry_is_skipped():
    t0 = ts("2024-03-01 10:00")
    b = bars(t0, 1500, qv=6e4)                                    # 30 x 60k = 1.8M < 2M
    pnl, skipped = LD.simulate(one_event("AUSDT", t0), {"AUSDT": b}, {"AUSDT": no_funding()}, COSTS, 30, None)
    assert pnl.empty and skipped["low_volume"] == 1
    pnl, _ = LD.simulate(one_event("AUSDT", t0), {"AUSDT": b}, {"AUSDT": no_funding()}, COSTS, 240, None)
    assert len(pnl) == 1                                          # 240 x 60k = 14.4M


def test_entry_takes_the_next_bar_within_30_minutes_when_the_target_minute_has_no_trades():
    t0 = ts("2024-03-01 10:00")
    b = bars(t0, 1500, qv=2e5)
    b = b.drop(index=[t0 + 30 * MIN, t0 + 31 * MIN])
    pnl, _ = LD.simulate(one_event("AUSDT", t0), {"AUSDT": b}, {"AUSDT": no_funding()}, COSTS, 30, None)
    assert pnl.iloc[0]["entry"] == t0 + 32 * MIN


def test_the_short_receives_positive_funding_and_pays_negative_funding_at_the_settlement_price():
    t0 = ts("2024-03-01 10:00")
    b = set_price(bars(t0, 1500, qv=2e5), ts("2024-03-01 16:00"), 80.0)
    f = funding(("2024-03-01 16:00", 0.001), ("2024-03-02 00:00", -0.003), ("2024-03-02 16:00", 0.5))
    pnl, _ = LD.simulate(one_event("AUSDT", t0), {"AUSDT": b}, {"AUSDT": f}, COSTS, 30, None)
    t = pnl.iloc[0]
    # 16:00 at 80 (+0.001 x 0.8), 00:00 at 80 (-0.003 x 0.8); the 16:00 settlement of the next day is after the exit
    assert t["settlements"] == 2
    assert t["funding"] == pytest.approx(0.001 * 0.8 - 0.003 * 0.8)
    assert t["r"] == pytest.approx(t["price"] + t["funding"] - t["cost"])


def test_a_settlement_at_or_just_before_an_entry_or_exit_counts_only_when_it_costs_the_short():
    t0 = ts("2024-03-01 07:30")                                   # entry at 08:00, the settlement minute
    b = bars(t0, 1500, qv=2e5)
    for rate, expect in ((0.002, 0.0), (-0.002, -0.002)):
        f = funding(("2024-03-01 08:00", rate))
        pnl, _ = LD.simulate(one_event("AUSDT", t0), {"AUSDT": b}, {"AUSDT": f}, COSTS, 30, None)
        assert pnl.iloc[0]["funding"] == pytest.approx(expect)
    t0 = ts("2024-03-01 08:05")                                   # exit at 08:00 the next day
    b = bars(t0, 1500, qv=2e5)
    for rate, expect in ((0.002, 0.0), (-0.002, -0.002)):
        f = funding(("2024-03-02 08:00", rate))
        pnl, _ = LD.simulate(one_event("AUSDT", t0), {"AUSDT": b}, {"AUSDT": f}, COSTS, 30, None)
        assert pnl.iloc[0]["exit"] == ts("2024-03-02 08:00")
        assert pnl.iloc[0]["funding"] == pytest.approx(expect)


def test_stop_closes_at_the_next_open_with_extra_slippage_doubled_in_the_stress_test():
    t0 = ts("2024-03-01 10:00")
    b = bars(t0, 1500, qv=2e5)
    hit = t0 + 100 * MIN
    b.loc[hit, "close"] = 151.0                                   # close >= 1.5 x 100
    b = set_price(b, hit + MIN, 160.0)
    pnl, _ = LD.simulate(one_event("AUSDT", t0), {"AUSDT": b}, {"AUSDT": no_funding()}, COSTS, 30, 0.5)
    t = pnl.iloc[0]
    assert t["stop"] and t["exit"] == hit + MIN and t["p_exit"] == 160.0
    assert t["cost"] == pytest.approx(C + (C + 0.01) * 1.6)
    pnl2, _ = LD.simulate(one_event("AUSDT", t0), {"AUSDT": b}, {"AUSDT": no_funding()}, COSTS.scaled(2), 30, 0.5,
                          extra_scale=2.0)
    assert pnl2.iloc[0]["cost"] == pytest.approx(2 * C + (2 * C + 0.02) * 1.6)
    pnl0, _ = LD.simulate(one_event("AUSDT", t0), {"AUSDT": b}, {"AUSDT": no_funding()}, COSTS, 30, None)
    assert not pnl0.iloc[0]["stop"] and pnl0.iloc[0]["p_exit"] == 160.0


def test_exit_without_a_bar_closes_at_the_last_close_at_the_forced_cost():
    t0 = ts("2024-03-01 10:00")
    b = bars(t0, 1300, qv=2e5)                                    # bars end 135 minutes before the exit
    b = set_price(b, t0 + 1200 * MIN, 70.0)
    pnl, _ = LD.simulate(one_event("AUSDT", t0), {"AUSDT": b}, {"AUSDT": no_funding()}, COSTS, 30, None)
    t = pnl.iloc[0]
    assert t["forced"] and t["p_exit"] == 70.0 and t["exit"] == b.index[-1] + MIN
    assert t["cost"] == pytest.approx(C + COSTS.forced_rate() * 0.7)


def test_shorts_beyond_the_cap_are_skipped():
    t0 = ts("2024-03-01 10:00")
    syms = ["AUSDT", "BUSDT", "CUSDT"]
    ev = pd.concat([one_event(s, t0 + i * 10 * MIN) for i, s in enumerate(syms)], ignore_index=True)
    b = {s: bars(t0 + i * 10 * MIN, 1500, qv=2e5) for i, s in enumerate(syms)}
    pnl, skipped = LD.simulate(ev, b, {s: no_funding() for s in syms}, COSTS, 30, None, cap=0.2)
    assert pnl["symbol"].tolist() == ["AUSDT", "BUSDT"] and skipped["capacity"] == 1


def test_a_listing_whose_exit_reaches_the_holdout_is_skipped():
    t0 = ts("2025-05-31 06:00")
    b = bars(t0, 1500, qv=2e5)
    pnl, skipped = LD.simulate(one_event("AUSDT", t0), {"AUSDT": b}, {"AUSDT": no_funding()}, COSTS, 30, None)
    assert pnl.empty and skipped["past_research_end"] == 1


# ------------------------------------------------------------------ daily returns
def test_daily_marks_each_short_at_utc_midnight_and_sums_to_the_trade():
    t0 = ts("2024-03-01 12:00")
    b = set_price(bars(t0, 1500, qv=2e5), ts("2024-03-02 00:00"), 95.0)
    b = set_price(b, ts("2024-03-02 06:00"), 90.0)
    f = funding(("2024-03-02 08:00", 0.001))
    pnl, _ = LD.simulate(one_event("AUSDT", t0), {"AUSDT": b}, {"AUSDT": f}, COSTS, 30, None)
    t = pnl.iloc[0]
    idx = pd.date_range("2024-02-29", "2024-03-04", freq="1D", tz=UTC)
    zero = pd.Series(0.0, index=idx)
    r = LD.daily(pnl, {"AUSDT": b}, idx, zero)
    # day 1: 100 -> 95 at midnight, minus the entry cost; day 2: 95 -> 90, funding at 90, exit cost
    assert r[ts("2024-03-01")] == pytest.approx(0.1 * (0.05 - C))
    assert r[ts("2024-03-02")] == pytest.approx(0.1 * (0.05 + 0.001 * 0.9 - C * 0.9))
    assert r.sum() == pytest.approx(0.1 * t["r"])
    rf = pd.Series(0.0365, index=idx)
    held = (t["exit"] - t["entry"]) / pd.Timedelta(days=1)
    assert (r - LD.daily(pnl, {"AUSDT": b}, idx, rf)).sum() == pytest.approx(0.5 * 0.1 * held * 0.0365 / 365)


# ------------------------------------------------------------------ look-ahead
def test_no_look_ahead_in_the_decision_or_the_result():
    t0 = ts("2024-03-01 10:00")
    b = bars(t0, 1500, qv=6e4)
    base, sk = LD.simulate(one_event("AUSDT", t0), {"AUSDT": b}, {"AUSDT": no_funding()}, COSTS, 30, None)
    assert base.empty and sk["low_volume"] == 1
    m = b.copy()
    m.loc[m.index >= t0 + 30 * MIN, "quote_volume"] = 1e12      # volume from the entry bar on: not known at T0 + e
    pnl, _ = LD.simulate(one_event("AUSDT", t0), {"AUSDT": m}, {"AUSDT": no_funding()}, COSTS, 30, None)
    assert pnl.empty
    b = bars(t0, 1600, qv=2e5)
    a, _ = LD.simulate(one_event("AUSDT", t0), {"AUSDT": b}, {"AUSDT": no_funding()}, COSTS, 30, 0.5)
    m = set_price(b.copy(), t0 + 1436 * MIN, 1000.0)               # prices after the exit
    z, _ = LD.simulate(one_event("AUSDT", t0), {"AUSDT": m}, {"AUSDT": no_funding()}, COSTS, 30, 0.5)
    assert z.iloc[0]["r"] == a.iloc[0]["r"]


# ------------------------------------------------------------------ store and runner
def test_listing_minutes_are_stored_apart_from_the_round16_minutes():
    assert MW.path(store.KLINES, "AUSDT") != MW.path(store.KLINES, "AUSDT", MW.LISTING)
    assert MW.path(store.KLINES, "AUSDT").name == "1m_days.parquet"
    assert MW.path(store.KLINES, "AUSDT", MW.LISTING).name == "1m_listing.parquet"


def test_runner_grid_and_guard(monkeypatch):
    fname, grid = R18.GRIDS["R18A"]
    assert len(grid) == 4 and {g["e"] for g in grid} == {30, 240} and {g["stop"] for g in grid} == {None, 0.5}
    assert R18.costs().rate("XUSDT") == pytest.approx(C)
    monkeypatch.setattr(R18, "preregistered", lambda: False)
    with pytest.raises(SystemExit):
        R18.main([])
