import pandas as pd
import pytest

from cqs import config
from cqs.data import guard


def test_paper_needs_env(monkeypatch):
    monkeypatch.delenv("CQS_PAPER", raising=False)
    with pytest.raises(guard.HoldoutAccessError):
        with guard.paper_trading("paper trading test reason"):
            pass


def test_paper_opens_reads_and_closes(monkeypatch):
    monkeypatch.setenv("CQS_PAPER", "1")
    monkeypatch.setattr("cqs.research.registry.log_event", lambda *a, **k: None)
    assert not guard.paper_open()
    with guard.paper_trading("paper trading test reason"):
        assert guard.paper_open() and guard.holdout_open()
        assert guard.resolve_end(None) > config.HOLDOUT_END
    assert not guard.paper_open() and not guard.holdout_open()
    df = pd.DataFrame({"t": [config.HOLDOUT_START]})
    assert guard.enforce(df, "t").empty


def test_env_alone_opens_nothing(monkeypatch):
    monkeypatch.setenv("CQS_PAPER", "1")
    assert not guard.holdout_open()
    with pytest.raises(guard.HoldoutAccessError):
        guard.resolve_end(config.HOLDOUT_START)
