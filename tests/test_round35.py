import numpy as np
import pandas as pd

from cqs.strategies import composite as CP

IDX = pd.date_range("2024-01-01", "2024-04-30", freq="D", tz="UTC")


def test_oriented_ranks_low_value_gets_high_rank():
    sig = pd.DataFrame({"A": [1.0], "B": [2.0], "C": [3.0]}, index=IDX[:1])
    mem = pd.DataFrame(True, index=sig.index, columns=sig.columns)
    r = CP.oriented_ranks(sig, mem)
    assert r.loc[IDX[0], "A"] == 1.0 and r.loc[IDX[0], "C"] == 1 / 3


def test_oriented_ranks_ignore_non_members():
    sig = pd.DataFrame({"A": [1.0], "B": [2.0], "C": [3.0]}, index=IDX[:1])
    mem = pd.DataFrame({"A": [True], "B": [True], "C": [False]}, index=sig.index)
    r = CP.oriented_ranks(sig, mem)
    assert np.isnan(r.loc[IDX[0], "C"]) and r.loc[IDX[0], "B"] == 0.5


def test_composite_needs_min_signals():
    a = pd.DataFrame({"X": [1.0], "Y": [0.2]}, index=IDX[:1])
    b = pd.DataFrame({"X": [0.0], "Y": [np.nan]}, index=IDX[:1])
    c = pd.DataFrame({"X": [np.nan], "Y": [np.nan]}, index=IDX[:1])
    comp = CP.composite([a, b, c], min_signals=2)
    assert comp.loc[IDX[0], "X"] == 0.5 and np.isnan(comp.loc[IDX[0], "Y"])


def test_sunday_funding_window_excludes_settlement_at_b():
    sun = pd.DatetimeIndex([pd.Timestamp("2024-01-07", tz="UTC")])
    t = pd.date_range("2024-01-01", "2024-01-08", freq="8h", tz="UTC")
    f = pd.DataFrame({"A": 0.0001}, index=t)
    f.loc[pd.Timestamp("2024-01-08", tz="UTC"), "A"] = 1.0      # settles at b: not usable
    out = CP.sunday_funding(f, sun)
    assert abs(out.iloc[0, 0] - 0.0001) < 1e-12


def _comp(n=40):
    sun = IDX[IDX.dayofweek == 6]
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.random((len(sun), n)), index=sun, columns=[f"C{i}" for i in range(n)])


def test_long_members_top_third_weekly_and_min_members():
    comp = _comp()
    lm = CP.long_members(comp, IDX)
    t = comp.index[0]
    assert lm.loc[t].sum() == 14                         # ranks 27..40 of 40 are > 2/3
    assert (lm.loc[t + pd.Timedelta(days=3)] == lm.loc[t]).all()
    lm2 = CP.long_members(comp.iloc[:, :20], IDX)       # fewer than 30 members: nothing
    assert not lm2.any().any()


def test_weights_and_hedges():
    comp = _comp()
    close = pd.DataFrame(100.0, index=IDX, columns=list(comp.columns) + ["B1", "B2", "BTCUSDT"])
    lm = CP.long_members(comp, IDX)
    L = CP.long_weights(lm, close.reindex(columns=lm.columns))
    t = comp.index[1]
    assert abs(L.loc[t].sum() - 0.5) < 1e-12
    basket = pd.DataFrame(False, index=IDX, columns=["B1", "B2"])
    basket[:] = True
    W = CP.hedge_basket(L, basket, close)
    assert abs(W.loc[t].sum()) < 1e-12 and abs(W.loc[t, "B1"] + 0.25) < 1e-12
    beta = pd.Series(1.5, index=IDX)
    Wb = CP.hedge_btc(L, beta, "BTCUSDT", close)
    assert abs(Wb.loc[t, "BTCUSDT"] + 0.75) < 1e-12


def test_basket_beta_uses_no_future_prices():
    rng = np.random.default_rng(1)
    cols = [f"C{i}" for i in range(6)]
    btc = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, len(IDX)))), index=IDX)
    close = pd.DataFrame({c: 50 * np.exp(np.cumsum(1.3 * np.log(btc).diff().fillna(0).to_numpy()
                                                   + rng.normal(0, 0.01, len(IDX)))) for c in cols}, index=IDX)
    L = pd.DataFrame(0.0, index=IDX, columns=cols)
    L.loc[IDX >= IDX[100], cols[:5]] = 0.1
    b1 = CP.basket_beta(L, close, btc)
    t = IDX[IDX.dayofweek == 6][IDX[IDX.dayofweek == 6] >= IDX[100]][0]
    close2, btc2 = close.copy(), btc.copy()
    close2.loc[close2.index > t] *= 3.0
    btc2.loc[btc2.index > t] *= 0.2
    b2 = CP.basket_beta(L, close2, btc2)
    assert b1.loc[t] == b2.loc[t] and 1.0 < b1.loc[t] < 1.6
