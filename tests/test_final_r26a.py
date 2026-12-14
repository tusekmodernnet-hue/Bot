import datetime as dt

import pandas as pd
import pytest

from cqs import config
from cqs.data import deribit_options as DO
from cqs.data import guard
from cqs.research import final_r26a as F


def test_keep_before_is_holdout_start_when_closed():
    assert DO._keep_before() == config.HOLDOUT_START.date()


def test_keep_before_moves_to_day_after_holdout_inside_final_test(monkeypatch):
    monkeypatch.setenv("CQS_ALLOW_HOLDOUT", "1")
    monkeypatch.setattr("cqs.research.registry.log_event", lambda *a, **k: None)
    with guard.final_test("unit test of the final-test window"):
        assert DO._keep_before() == dt.date(2026, 11, 24)
    assert DO._keep_before() == config.HOLDOUT_START.date()


def test_build_atm_refuses_holdout_when_closed():
    with pytest.raises(PermissionError):
        DO.build_atm("BTC", "2025-05-30", "2025-06-07", s_dec=pd.Series(dtype=float))


def test_window_constants():
    assert F.FIRST_ENTRY == "2025-05-31" and F.LAST_ENTRY == "2026-11-22"
    assert pd.Timestamp(F.FIRST_ENTRY).dayofweek == 5 and pd.Timestamp(F.LAST_ENTRY).dayofweek == 6


def test_download_refuses_outside_final_test():
    with pytest.raises(SystemExit):
        F.download_holdout()


def test_verdict_rule():
    idx = pd.date_range("2025-06-01", periods=200, freq="D", tz="UTC")
    r = pd.Series(0.0, index=idx)
    r.iloc[::7] = 0.004
    r.iloc[3::7] = -0.001
    v = F.verdict(r, r * 0.5)
    assert v["checks"]["max_dd_within_25pct"] and v["checks"]["positive_sharpe_at_costs_x2"]
    assert v["passed"] == (v["holdout"]["sharpe"] >= 1.0)


def test_minutes_refuses_holdout_when_closed():
    with pytest.raises(PermissionError):
        DO.minutes("BTC-1JUN25-100000-C", pd.Timestamp("2025-06-01 08:00", tz="UTC"), None, {})
