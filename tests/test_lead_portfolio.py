import numpy as np
import pandas as pd
import pytest

from cqs.strategies import lead_portfolio as LP


def _idx(n, start="2022-01-01"):
    return pd.date_range(start, periods=n, freq="D", tz="UTC")


def test_cap_weights_redistributes_excess_proportionally():
    w = LP.cap_weights(np.array([8.0, 1.0, 1.0]), cap=0.6)
    assert w == pytest.approx([0.6, 0.2, 0.2])
    assert LP.cap_weights(np.array([1.0, 1.0, 2.0]), cap=0.6) == pytest.approx([0.25, 0.25, 0.5])


def test_target_weights_equal_before_min_obs_and_inverse_vol_after():
    rng = np.random.default_rng(0)
    R = pd.DataFrame({"a": rng.normal(0, 0.01, 200), "b": rng.normal(0, 0.012, 200)}, index=_idx(200))
    assert LP.target_weights(R.iloc[:10]) == pytest.approx([0.5, 0.5])
    w = LP.target_weights(R)
    sa, sb = R["a"].iloc[-180:].std(), R["b"].iloc[-180:].std()
    assert w == pytest.approx(np.array([1 / sa, 1 / sb]) / (1 / sa + 1 / sb))


def test_zero_vol_component_hits_floor_and_cap():
    R = pd.DataFrame({"a": np.zeros(100), "b": np.r_[np.tile([0.01, -0.01], 50)]}, index=_idx(100))
    assert LP.target_weights(R) == pytest.approx([0.6, 0.4])


def test_weights_use_only_past_data():
    rng = np.random.default_rng(1)
    R = pd.DataFrame(rng.normal(0, 0.01, (150, 2)), columns=["a", "b"], index=_idx(150))
    W = LP.weights_path(R)
    R2 = R.copy()
    R2.iloc[100:] *= 50                       # changing the future must not change earlier weights
    W2 = LP.weights_path(R2)
    t = R.index[100]
    first_after = W.index[(W.index > t) & (W.index.day == 1)][0]
    pd.testing.assert_frame_equal(W.loc[:first_after - pd.Timedelta(days=1)],
                                  W2.loc[:first_after - pd.Timedelta(days=1)])
    assert W.loc[R.index[0]].tolist() == [0.5, 0.5]
    assert (W.index[W.diff().abs().sum(axis=1) > 0].day == 1).all()


def test_portfolio_return_and_rebalance_cost():
    R = pd.DataFrame({"a": [0.01, 0.02], "b": [0.03, -0.01]}, index=_idx(2))
    W = pd.DataFrame({"a": [0.5, 0.5], "b": [0.5, 0.5]}, index=R.index)
    p = LP.portfolio(R, W, rebal_cost=0.002)
    assert p.iloc[0] == pytest.approx(0.02 - 0.002)
    assert p.iloc[1] == pytest.approx(0.005)
