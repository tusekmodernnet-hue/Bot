import numpy as np
import pandas as pd

from cqs.strategies import stablecoin_flow as SF

IDX = pd.date_range("2024-01-01", "2024-03-31", freq="D", tz="UTC")


def test_aggregate_needs_every_asset():
    w = pd.DataFrame({"usdt": [1.0, 2.0, 3.0], "usdc": [1.0, np.nan, 1.0]}, index=IDX[:3])
    s = SF.aggregate(w)
    assert s.iloc[0] == 2.0 and np.isnan(s.iloc[1]) and s.iloc[2] == 4.0


def test_flow_uses_stamps_up_to_t_minus_one():
    total = pd.Series(np.arange(1.0, len(IDX) + 1), index=IDX)
    g = SF.flow(total)
    t = IDX[20]
    assert abs(g.loc[t] - (total.iloc[19] / total.iloc[12] - 1)) < 1e-12
    total2 = total.copy()
    total2.iloc[20:] = 1e9                               # stamps from t on do not change g(t)
    assert SF.flow(total2).loc[t] == g.loc[t]


def test_weights_weekly_and_trend_gate():
    close = pd.DataFrame({"BTCUSDT": 100.0, "ETHUSDT": 10.0}, index=IDX)
    g = pd.Series(-0.01, index=IDX)
    sun = IDX[IDX.dayofweek == 6]
    g.loc[sun[2]] = 0.02
    W = SF.weights(g, close)
    assert (W.loc[sun[2]] == 0.5).all() and (W.loc[sun[2] + pd.Timedelta(days=6)] == 0.5).all()
    assert (W.loc[sun[3]] == 0.0).all() and (W.loc[sun[1]] == 0.0).all()
    trend = pd.DataFrame({"BTCUSDT": True, "ETHUSDT": False}, index=IDX)
    Wb = SF.weights(g, close, trend)
    assert Wb.loc[sun[2], "BTCUSDT"] == 0.5 and Wb.loc[sun[2], "ETHUSDT"] == 0.0
    assert SF.entries(W) == 2


def test_sma_trend_needs_full_window():
    close = pd.DataFrame({"X": np.arange(1.0, 301)}, index=pd.date_range("2020-01-01", periods=300, tz="UTC"))
    t = SF.sma_trend(close)
    assert not t["X"].iloc[198] and t["X"].iloc[199]
