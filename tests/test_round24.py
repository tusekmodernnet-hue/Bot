"""Round 24: cash-and-carry on the front quarterly (cqs.strategies.cash_carry, cqs.research.run_round24)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cqs.backtest import engine
from cqs.backtest.costs import CostModel
from cqs.data.quarterly import Contract
from cqs.research import run_round13 as R13
from cqs.research import run_round24 as R24
from cqs.strategies import cash_carry as CC

T0 = pd.Timestamp("2023-01-01", tz="UTC")


def days(n: int, start=T0) -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq="D", tz="UTC")


def contract(sym: str, listed_day: int, delivery_day: int) -> Contract:
    return Contract(sym, T0 + pd.Timedelta(days=listed_day), T0 + pd.Timedelta(days=delivery_day, hours=8))


def priced(idx, contracts, spot, basis):
    """Quarterly closes F = S * (1 + b * D / 365) with D measured from tau = day + 1, NaN outside each life."""
    Q = pd.DataFrame(np.nan, index=idx, columns=[c.symbol for c in contracts])
    for c in contracts:
        for t in idx:
            D = (c.delivery - (t + CC.DAY)) / CC.DAY
            if c.listed <= t and D > 0:
                b = basis[c.symbol] if isinstance(basis, dict) else basis
                Q.at[t, c.symbol] = spot.loc[t] * (1 + b * D / 365.0)
    return Q


def test_constants():
    assert CC.SPOT_SIDE == pytest.approx(0.0012)
    assert CC.FUTURES_SIDE == pytest.approx(0.0008)
    assert CC.C_RT == pytest.approx(0.0040)
    assert CC.C_ROLL == pytest.approx(0.0016)
    assert CC.MIN_DAYS == 7.0 and CC.LEG == 0.5
    c = R24.costs()
    assert c.rate("BTCUSDT_SPOT") == pytest.approx(CC.SPOT_SIDE)
    assert c.rate("BTCUSDT_220325") == pytest.approx(CC.FUTURES_SIDE)
    assert R24.START == pd.Timestamp("2022-01-01", tz="UTC") and R24.LAST_DAY == pd.Timestamp("2025-05-31", tz="UTC")


def test_daily_from_hourly():
    t = pd.date_range(T0, periods=48, freq="h", tz="UTC")
    h = pd.DataFrame({"open_time": t, "open": np.arange(48) + 100.0, "high": np.arange(48) + 101.0,
                      "low": np.arange(48) + 99.0, "close": np.arange(48) + 100.5, "volume": 1.0})
    h = h[h["open_time"] != T0 + pd.Timedelta(hours=47)]          # day 2 has no 23:00 bar
    d = CC.daily_from_hourly(h)
    assert list(d.index) == [T0, T0 + CC.DAY]
    assert d["open"].iloc[0] == 100.0 and d["close"].iloc[0] == 123.5
    assert d["high"].iloc[0] == 124.0 and d["low"].iloc[0] == 99.0 and d["volume"].iloc[0] == 24.0
    assert d["open"].iloc[1] == 124.0 and np.isnan(d["close"].iloc[1])


def test_front_rule():
    idx = days(30)
    A, B = contract("A", -50, 12), contract("B", 8, 100)
    S = pd.Series(100.0, index=idx)
    Q = priced(idx, [A, B], S, 0.1)
    fr = CC.front(idx, Q, [A, B])
    # A qualifies while D = 12 + 8h - (t + 1) >= 7, i.e. up to day 4; B is usable from tau >= day 9
    assert all(fr["front"].iloc[:5] == "A")
    assert fr["front"].iloc[5:8].isna().all()                     # A too close, B not listed a day before tau
    assert all(fr["front"].iloc[8:] == "B")
    assert fr["D"].iloc[0] == pytest.approx(11 + 8 / 24)


def test_front_skips_an_unpriced_contract():
    idx = days(5)
    A, B = contract("A", -50, 40), contract("B", -50, 130)
    S = pd.Series(100.0, index=idx)
    Q = priced(idx, [A, B], S, 0.1)
    Q.loc[idx[2], "A"] = np.nan
    fr = CC.front(idx, Q, [A, B])
    assert fr["front"].iloc[2] == "B"                             # round 6: the next priced contract
    assert fr["front"].iloc[3] == "A"
    Q.loc[idx[2], "B"] = np.nan
    assert not isinstance(CC.front(idx, Q, [A, B])["front"].iloc[2], str)


def _plan(basis, rf, n=60, contracts=None, spot=None):
    idx = days(n)
    cs = contracts or [contract("A", -50, 40), contract("B", -50, 130)]
    S = spot if spot is not None else pd.Series(100.0, index=idx)
    Q = priced(idx, cs, S, basis)
    R = rf if isinstance(rf, pd.Series) else pd.Series(rf, index=idx)
    return idx, cs, S, Q, CC.plan(idx, S, Q, cs, R)


def test_entry_threshold():
    # day 0: front A, D = 39 + 8/24 - 0... (b - rf) * (D - 7) / 365 must exceed 0.4%
    idx = days(1)
    A = contract("A", -50, 40)
    D = (A.delivery - (idx[0] + CC.DAY)) / CC.DAY
    need = CC.C_RT * 365 / (D - CC.MIN_DAYS)
    for b, enters in ((0.02 + need * 1.01, True), (0.02 + need * 0.99, False)):
        S = pd.Series(100.0, index=idx)
        Q = priced(idx, [A], S, b)
        pl = CC.plan(idx, S, Q, [A], pd.Series(0.02, index=idx))
        assert (pl["action"].iloc[0] == "enter") is enters
        assert pl["basis"].iloc[0] == pytest.approx(b)


def test_exit_when_basis_below_rf_and_hysteresis():
    idx = days(40)
    A = contract("A", -50, 120)
    S = pd.Series(100.0, index=idx)
    b = pd.Series(0.10, index=idx)
    b.iloc[10:20] = 0.015                    # below rf = 2%: exit on day 10
    b.iloc[20:] = 0.03                       # above rf but below the entry hurdle: stay flat
    Q = pd.DataFrame({"A": [S.loc[t] * (1 + b.loc[t] * ((A.delivery - (t + CC.DAY)) / CC.DAY) / 365)
                            for t in idx]}, index=idx)
    pl = CC.plan(idx, S, Q, [A], pd.Series(0.02, index=idx))
    assert pl["action"].iloc[0] == "enter"
    assert (pl["action"].iloc[1:10] == "").all()
    assert pl["action"].iloc[10] == "exit_yield"
    assert (pl["action"].iloc[11:] == "").all() and pl["held"].iloc[11:].isna().all()


def test_roll_or_exit_at_roll():
    A, B = contract("A", -50, 30), contract("B", -50, 120)
    # rolls when A's D < 7: day 23 (D = 30 + 8/24 - 24 = 6.33)
    idx, cs, S, Q, pl = _plan(0.10, 0.02, n=30, contracts=[A, B])
    acts = pl["action"]
    assert acts.iloc[0] == "enter" and pl["held"].iloc[0] == "A"
    k = int(np.flatnonzero(acts.to_numpy() == "roll")[0])
    assert idx[k] == T0 + pd.Timedelta(days=23) and pl["held"].iloc[k] == "B"
    # the next contract pays less than T-bills plus a futures round trip: exit at the roll
    idx, cs, S, Q, pl = _plan({"A": 0.10, "B": 0.02 + 0.5 * CC.C_ROLL * 365 / 90}, 0.02, n=30, contracts=[A, B])
    k = int(np.flatnonzero(pl["action"].to_numpy() != "")[1])
    assert pl["action"].iloc[k] == "exit_roll" and idx[k] == T0 + pd.Timedelta(days=23)
    # no next contract at all
    idx, cs, S, Q, pl = _plan(0.10, 0.02, n=30, contracts=[A])
    assert pl["action"].iloc[23] == "exit_roll" and pl["held"].iloc[23:].isna().all()


def test_missing_prices_change_nothing():
    idx = days(10)
    A = contract("A", -50, 120)
    S = pd.Series(100.0, index=idx)
    Q = priced(idx, [A], S, 0.10)
    S2 = S.copy()
    S2.iloc[3] = np.nan
    Q2 = Q.copy()
    Q2.iloc[4, 0] = np.nan
    R = pd.Series(0.02, index=idx)
    R.iloc[3:6] = 0.5                         # T-bills at 50%: the position would exit on any priced day
    pl = CC.plan(idx, S2, Q2, [A], R)
    assert pl["action"].iloc[0] == "enter"
    assert pl["action"].iloc[3] == "" and pl["action"].iloc[4] == ""   # no spot (day 3), no futures price (day 4)
    assert pl["held"].iloc[4] == "A"
    assert pl["action"].iloc[5] == "exit_yield"


def test_weights_coin_for_coin_and_nan_between():
    A, B = contract("A", -50, 30), contract("B", -50, 120)
    idx, cs, S, Q, pl = _plan(0.10, 0.02, n=30, contracts=[A, B])
    W = CC.weights(idx, pl, "X_SPOT", ["A", "B"])
    assert W.at[idx[0], "X_SPOT"] == 0.5
    assert W.at[idx[0], "A"] == pytest.approx(-0.5 * Q.at[idx[0], "A"] / 100.0)
    assert np.isnan(W.at[idx[0], "B"])
    assert W.iloc[1:23].isna().all().all()
    k = idx[23]
    assert W.at[k, "A"] == 0.0 and W.at[k, "X_SPOT"] == 0.5
    assert W.at[k, "B"] == pytest.approx(-0.5 * Q.at[k, "B"] / 100.0)
    pl2 = pl.copy()
    pl2.loc[idx[25], ["action", "held"]] = ["exit_yield", None]
    W2 = CC.weights(idx, pl2, "X_SPOT", ["A", "B"])
    assert W2.at[idx[25], "X_SPOT"] == 0.0 and W2.at[idx[25], "B"] == 0.0


def test_no_look_ahead():
    rng = np.random.default_rng(3)
    idx = days(200)
    A, B, C = contract("A", -50, 60), contract("B", -50, 150), contract("C", 40, 240)
    S = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.03, len(idx)))), index=idx)
    b = {"A": 0.08, "B": 0.09, "C": 0.12}
    Q = priced(idx, [A, B, C], S, b) * (1 + rng.normal(0, 0.002, (len(idx), 3)))
    R = pd.Series(0.03 + 0.01 * np.sin(np.arange(len(idx)) / 9), index=idx)
    full = CC.plan(idx, S, Q, [A, B, C], R)
    t0 = 120
    S2, Q2, R2 = S.copy(), Q.copy(), R.copy()
    S2.iloc[t0 + 1:] *= 3.0
    Q2.iloc[t0 + 1:] *= 0.5
    R2.iloc[t0 + 1:] = 0.4
    cut = CC.plan(idx, S2, Q2, [A, B, C], R2)
    pd.testing.assert_frame_equal(full.iloc[:t0 + 1], cut.iloc[:t0 + 1])
    assert not full.iloc[t0 + 1:].equals(cut.iloc[t0 + 1:])


def test_episodes():
    A, B = contract("A", -50, 30), contract("B", -50, 120)
    idx, cs, S, Q, pl = _plan(0.10, 0.02, n=60, contracts=[A, B])
    pl = pl.copy()
    pl.loc[idx[40], ["action", "held"]] = ["exit_yield", None]
    ep = CC.episodes(pl)
    assert len(ep) == 1 and ep["rolls"].iloc[0] == 1 and ep["contracts"].iloc[0] == ["A", "B"]
    assert ep["exit_reason"].iloc[0] == "exit_yield" and ep["days"].iloc[0] == 40
    assert ep["basis_at_entry"].iloc[0] == pytest.approx(0.10)


def _engine_run(basis: float, rf: float, n: int = 150):
    rng = np.random.default_rng(7)
    idx = days(n)
    A, B = contract("A", -50, 70), contract("B", -50, 160)
    S = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, n))), index=idx)
    Q = priced(idx, [A, B], S, basis)
    R = pd.Series(rf, index=idx)
    pl = CC.plan(idx, S, Q, [A, B], R)
    W = CC.weights(idx, pl, "X_SPOT", ["A", "B"])
    C = pd.concat([S.rename("X_SPOT"), Q], axis=1)
    O = C.shift(1).fillna(C)                      # open of day i = close of day i - 1 (24/7 market)
    cm = CostModel(taker_fee=CC.TAKER_FEE, default_slippage_bps=CC.FUTURES_SLIPPAGE_BPS,
                   slippage_bps={"X_SPOT": CC.SPOT_SLIPPAGE_BPS})
    res = engine.run(O, C.combine(O, np.maximum), C.combine(O, np.minimum), C, W, cm)
    return pl, res, R13.excess_daily(res, R)


def test_engine_carry_earns_basis_minus_rf():
    pl, res, r = _engine_run(0.12, 0.02)
    assert (pl["action"] == "enter").sum() == 1 and (pl["action"] == "roll").sum() >= 1
    # coin for coin: the price path cancels; what is left is the basis, the T-bills on the margin and costs
    total = float((1 + r).prod() - 1)
    days_in = int(pl["held"].map(lambda x: isinstance(x, str)).sum())
    approx = 0.5 * (0.12 - 0.02) * days_in / 365             # one coin: 0.5 of equity in the trade
    assert total > 0 and total == pytest.approx(approx, abs=0.004)
    gross = res.positions.abs().sum(axis=1) / res.equity
    assert gross.iloc[1] == pytest.approx(1.0, abs=0.05)


def test_engine_no_trade_below_rf():
    pl, res, r = _engine_run(0.015, 0.02)
    assert (pl["action"] != "").sum() == 0 and float(r.abs().sum()) == 0.0


def test_check_execution():
    idx = days(5)
    O = pd.DataFrame({"X_SPOT": 1.0, "A": 1.0}, index=idx)
    O.iloc[2, 1] = np.nan
    v = R24.Venue("t", (O, O, O, O), {}, "", {})
    W = pd.DataFrame(np.nan, index=idx, columns=O.columns)
    W.iloc[0] = [0.5, -0.5]
    R24.check_execution(v, W)
    W.iloc[1] = [0.5, -0.5]
    with pytest.raises(RuntimeError):
        R24.check_execution(v, W)


def _out(**kw):
    base = {"excess": {"sharpe": 2.5, "max_drawdown": -0.02}, "excess_costs_x2": {"total_return": 0.05},
            "regimes": {"bull": {"sharpe": 1.0}, "bear": {"sharpe": 0.0}, "range": {"sharpe": 2.0}},
            "benchmarks_same_window": {"b": {"sharpe": 0.9}}, "dsr_program_null_variance": 0.97,
            "sharpe_halves": [1.0, 3.0], "decisions": {"entries": 12},
            "deribit_confirmation": {"excess": {"total_return": 0.04}}}
    base.update(kw)
    return base


def test_checks():
    c = R24.checks(_out())
    assert len(c) == 9 and all(c.values())
    assert not R24.checks(_out(decisions={"entries": 9}))["entries_ge_10"]
    assert not R24.checks(_out(dsr_program_null_variance=0.9))["dsr_ge_0_95"]
    assert not R24.checks(_out(sharpe_halves=[-0.1, 3.0]))["both_halves_positive"]
    assert not R24.checks(_out(deribit_confirmation={"excess": {"total_return": -0.01}}))["deribit_positive"]
    reg = {"bull": {"sharpe": -0.1}, "bear": {"sharpe": 0.0}, "range": {"sharpe": 2.0}}
    assert not R24.checks(_out(regimes=reg))["sharpe_ge_0_bull_bear_range"]
    assert not R24.checks(_out(excess={"sharpe": 0.8, "max_drawdown": -0.02}))["beats_benchmarks"]


def test_runner_refuses_without_preregistration(monkeypatch):
    monkeypatch.setattr(R24, "preregistered", lambda: False)
    with pytest.raises(SystemExit):
        R24.main([])


def test_runner_keeps_a_logged_family(monkeypatch, capsys):
    monkeypatch.setattr(R24, "preregistered", lambda: True)
    monkeypatch.setattr(R24, "_done", lambda: True)
    assert R24.main([]) == 0
    assert "not rerun" in capsys.readouterr().out


# ------------------------------------------------------------------ end to end on synthetic venues
def synthetic_venue(name: str, seed: int) -> R24.Venue:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(R24.BARS_FROM, R24.LAST_DAY, freq="D", tz="UTC")
    deliveries = pd.date_range("2021-12-31", "2025-09-30", freq="QE-DEC", tz="UTC") + pd.Timedelta(hours=8)
    daily, legs = {}, {}
    for k, base in enumerate(R24.COINS.values()):
        S = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.03, len(idx)))), index=idx)
        daily[R24.spot_col(base)] = pd.DataFrame({"open": S.shift(1).fillna(S.iloc[0]), "high": S * 1.01,
                                                  "low": S * 0.99, "close": S})
        legs[base] = []
        b = pd.Series(0.06 + 0.05 * np.sin(np.arange(len(idx)) / (40 + 10 * k)), index=idx)   # 1%..11% a year
        for dlv in deliveries:
            c = Contract(f"{base}_{dlv:%y%m%d}", dlv - pd.Timedelta(days=180), dlv)
            D = ((c.delivery - (idx + CC.DAY)) / CC.DAY).to_numpy()
            live = (idx >= c.listed) & (D > 0)
            F = pd.Series(np.where(live, S * (1 + b * D / 365), np.nan), index=idx)
            daily[c.symbol] = pd.DataFrame({"open": F.shift(1).where(live), "high": F * 1.01, "low": F * 0.99,
                                            "close": F})
            legs[base].append(c)
    return R24.Venue(name, R24._frames(daily), legs, name, {})


def test_round24_run_end_to_end_logs_one_trial_and_one_event(monkeypatch, tmp_path):
    import json

    from cqs import config
    from cqs.research import metrics_window
    monkeypatch.setattr(config, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    monkeypatch.setattr(R24, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(metrics_window, "benchmarks_in_window", lambda *a, **k: {})
    vb, vd = synthetic_venue("binance", 1), synthetic_venue("deribit", 2)
    btc = vb.bars[3][R24.spot_col("BTCUSDT")]
    d = {"binance": vb, "deribit": vd, "btc": btc, "rf": pd.Series(0.03, index=vb.index)}
    out, r, r_d, ep = R24.run(d)
    assert out["period"] == ("2022-01-01", "2025-05-31") and r.index[0] == R24.START and len(r) == 1247
    assert out["n_trials_program"] == 1 and out["decisions"]["entries"] >= 2
    assert set(out["checks"]) == {"entries_ge_10", "sharpe_ge_1", "dsr_ge_0_95", "both_halves_positive",
                                  "max_dd_within_25pct", "positive_at_costs_x2", "sharpe_ge_0_bull_bear_range",
                                  "beats_benchmarks", "deribit_positive"}
    assert out["checks"]["beats_benchmarks"] is False and out["candidate"] is False   # no benchmark: never passes
    bc = out["decisions"]["by_coin"]["BTCUSDT"]
    assert bc["actions"]["enter"] == bc["episodes"] and 0 < bc["share_of_days_held"] < 1
    assert all(ep["basis_at_entry"] > 0.03)                       # entries only above T-bills plus costs
    assert out["facts"]["binance"]["decision_days"] == 1248
    lines = [json.loads(x) for x in (tmp_path / "registry.jsonl").read_text().splitlines()]
    assert [x["family"] for x in lines if x.get("type") == "experiment"] == ["R24A"]
    assert [x["event"] for x in lines if x.get("type") == "event"] == ["round24_deribit_confirmation"]
    summ = R24.write_outputs(out, r, r_d, ep)
    assert summ["family"] == "R24A" and (tmp_path / "results" / "R24A_episodes.csv").exists()
    json.dumps(out, default=str)
