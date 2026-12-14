import pandas as pd
import pytest

from cqs.research import final_r36a as F


def test_window():
    assert str(F.HOLD_START.date()) == "2025-06-01" and str(F.HOLD_END.date()) == "2026-11-23"


def test_download_refuses_outside_final_test():
    with pytest.raises(SystemExit):
        F.download_holdout()


def test_verdict_needs_all_three():
    idx = pd.date_range("2025-06-01", periods=100, freq="D", tz="UTC")
    r = pd.Series(-0.001, index=idx)
    v = F.verdict(r, r)
    assert not v["passed"] and not v["checks"]["sharpe_ge_1"]
