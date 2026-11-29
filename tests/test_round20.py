"""Round 20 building blocks on cases with known answers and the runner end to end on synthetic Binance and OKX stores
(R20A: the funding spread between a Binance USDT-M perpetual and the OKX USDT swap of the same alt token)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from cqs import config
from cqs.backtest import engine
from cqs.backtest.costs import CostModel
from cqs.data import okx, store
from cqs.strategies import funding_arb as FA

UTC = "UTC"


def ts(s):
    return pd.Timestamp(s, tz=UTC)


def days(n, start="2022-01-01"):
    return pd.date_range(start, periods=n, freq="1D", tz=UTC)


# ------------------------------------------------------------------ pairs and eligibility
def test_pairs_match_prefixes_and_exclude_majors_and_stables():
    okx_c = ["PEPE-USDT-SWAP", "SOL-USDT-SWAP", "BTC-USDT-SWAP", "ETH-USDT-SWAP", "USDC-USDT-SWAP", "ZZZ-USDT-SWAP",
             "BABY-USDT-SWAP~2", "OLD-USDT-SWAP"]
    binance = {"1000PEPEUSDT", "SOLUSDT", "BTCUSDT", "ETHUSDT", "USDCUSDT", "1MBABYUSDT", "OLDUSDT", "1000OLDUSDT"}
    p = FA.pairs(okx_c, binance)
    assert list(p.index) == ["BABY-USDT-SWAP~2", "OLD-USDT-SWAP", "PEPE-USDT-SWAP", "SOL-USDT-SWAP"]
    assert p.loc["PEPE-USDT-SWAP", "binance"] == "1000PEPEUSDT" and p.loc["PEPE-USDT-SWAP", "factor"] == 1e3
    assert p.loc["BABY-USDT-SWAP~2", "binance"] == "1MBABYUSDT" and p.loc["BABY-USDT-SWAP~2", "factor"] == 1e6
    assert p.loc["OLD-USDT-SWAP", "binance"] == "OLDUSDT"           # the first match in the prefix order
    assert p.loc["SOL-USDT-SWAP", "factor"] == 1.0 and p.loc["SOL-USDT-SWAP", "token"] == "SOL"


def test_eligibility_needs_30_days_both_volumes_and_consistent_prices():
    idx = days(90)
    px = pd.Series(np.linspace(1.0, 2.0, 90), index=idx)
    ok = FA.eligible(px, px * 1000, pd.Series(7e6, index=idx), pd.Series(25e6, index=idx), 1000.0)
    assert not ok.iloc[28] and ok.iloc[29] and ok.iloc[29:].all()           # 30 bars of both legs first
    thin = FA.eligible(px, px * 1000, pd.Series(5e6, index=idx), pd.Series(25e6, index=idx), 1000.0)
    assert not thin.any()                                                  # OKX volume below 6M
    thin_b = FA.eligible(px, px * 1000, pd.Series(7e6, index=idx), pd.Series(19e6, index=idx), 1000.0)
    assert not thin_b.any()                                                # Binance volume below 20M
    other = FA.eligible(px, px * 1.05, pd.Series(7e6, index=idx), pd.Series(25e6, index=idx), 1.0)
    assert not other.any()                                                 # a 5% price gap: another asset
    gap = px.copy()
    gap.iloc[50] = np.nan
    g = FA.eligible(gap, px, pd.Series(7e6, index=idx), pd.Series(25e6, index=idx), 1.0)
    assert not g.iloc[50:80].any() and g.iloc[80]                         # a missing bar resets the 30 days


def test_daily_spread_uses_the_5_minute_delay_and_starts_on_the_first_signal_day():
    idx = days(6, "2022-01-15")
    b = pd.Series([0.001, 0.002, 0.004], index=pd.DatetimeIndex([ts("2022-01-17 00:00"), ts("2022-01-17 16:00"),
                                                                 ts("2022-01-17 23:57")]))
    o = pd.Series([0.0005, 0.0001, 0.003], index=pd.DatetimeIndex([ts("2022-01-16 16:00:04"),
                                                                   ts("2022-01-17 08:00:04"),
                                                                   ts("2022-01-18 00:00:04")]))
    d = FA.daily_spread(b, o, idx)
    assert np.isnan(d[ts("2022-01-16")])                                   # before the first signal day
    assert d[ts("2022-01-17")] == pytest.approx(0.003 - 0.0001)            # 23:57 is known only at the next close
    assert d[ts("2022-01-18")] == pytest.approx(0.004 - 0.003)
    assert np.isnan(d[ts("2022-01-19")])


def test_excess_subtracts_the_daily_t_bill_yield_from_each_side():
    idx = days(3)
    up, dn = FA.excess(pd.DataFrame({"p": [0.002, -0.002, np.nan]}, index=idx), pd.Series(0.0365, index=idx))
    assert up["p"].tolist()[:2] == pytest.approx([0.0019, -0.0021])
    assert dn["p"].tolist()[:2] == pytest.approx([-0.0021, 0.0019]) and np.isnan(up["p"].iloc[2])


# ------------------------------------------------------------------ decisions
def _frames(cols, n, val=0.0):
    idx = days(n)
    return pd.DataFrame(val, index=idx, columns=cols)


def test_entry_needs_three_days_above_m_and_exit_below_half_of_it():
    up = _frames(["p"], 12)
    up["p"] = [0.002, 0.002, 0.0005, 0.002, 0.002, 0.002, 0.0006, 0.0006, 0.0, 0.0, 0.0, 0.0]
    dn = -up - 0.0002
    ok = _frames(["p"], 12, True)
    s = FA.decide(up, dn, ok, ok)["p"].tolist()
    # days 3-5 are the first run of three; the 3-day mean falls below 0.0005 on day 8 (0.0006 + 0.0006 + 0) / 3
    assert s == [0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0]


def test_switch_capacity_ranking_and_eligibility():
    cols = ["a", "b", "c"]
    up = _frames(cols, 8)
    dn = _frames(cols, 8)
    up["a"] = 0.003
    up["b"] = 0.002
    up["c"] = 0.004
    ok = _frames(cols, 8, True)
    ok["c"] = False                                                        # never eligible, so it never enters
    live = _frames(cols, 8, True)
    st = FA.decide(up, dn, ok, live, max_pairs=1)
    assert st["a"].tolist() == [0, 0, 1, 1, 1, 1, 1, 1] and (st["b"] == 0).all() and (st["c"] == 0).all()
    # a held pair stays when it is no longer eligible; three days on the other side switch it
    ok2 = ok.copy()
    ok2.loc[ok2.index[3]:, "a"] = False
    up2, dn2 = up.copy(), dn.copy()
    up2["b"] = 0.0
    up2.loc[up2.index[5]:, "a"] = -0.003
    dn2.loc[dn2.index[5]:, "a"] = 0.003
    st2 = FA.decide(up2, dn2, ok2, live, max_pairs=1)
    assert st2["a"].tolist()[:7] == [0, 0, 1, 1, 1, 1, 0]                # exit at the mean < m / 2, ineligible: no switch
    ok2.loc[:, "a"] = True
    st3 = FA.decide(up2, dn2, ok2, live, max_pairs=1)
    assert st3["a"].tolist() == [0, 0, 1, 1, 1, 1, 0, -1]                 # day 7: third day on the other side
    assert (st3["b"] == 0).all()


def test_a_held_pair_exits_without_a_bar_or_without_a_known_rate():
    up = _frames(["p", "q"], 8, 0.003)
    dn = -up
    ok = _frames(["p", "q"], 8, True)
    live = ok.copy()
    live.loc[live.index[4], "p"] = False
    up.loc[up.index[5], "q"] = np.nan
    st = FA.decide(up, dn, ok, live)
    # here eligibility is always true; in the runner a missing bar makes the pair ineligible for 30 days
    assert st["p"].tolist() == [0, 0, 1, 1, 0, 1, 1, 1]
    assert st["q"].tolist() == [0, 0, 1, 1, 1, 0, 0, 0]


def test_weights_short_the_binance_leg_for_state_plus_one():
    idx = days(3)
    prs = pd.DataFrame({"okx": ["X-USDT-SWAP"], "binance": ["XUSDT"], "factor": [1.0], "token": ["X"]},
                       index=["X-USDT-SWAP"])
    st = pd.DataFrame({"X-USDT-SWAP": [0, 1, -1]}, index=idx)
    W = FA.weights(st, prs, ["XUSDT", "X-USDT-SWAP"])
    assert W["XUSDT"].tolist() == [0.0, -0.1, 0.1] and W["X-USDT-SWAP"].tolist() == [0.0, 0.1, -0.1]


# ------------------------------------------------------------------ funding at the bar open
def test_funding_at_the_open_goes_to_the_position_that_pays_more():
    idx = days(6)
    W = pd.DataFrame({"S": [0.0, -0.1, -0.1, 0.0, 0.0, 0.0]}, index=idx)   # short during bars 2-3 (01-03, 01-04)
    st = pd.DataFrame({"asset": "S", "rate": [0.01, -0.01, 0.01, -0.01, 0.02],
                       "funding_time": [ts("2022-01-03 00:00:00"), ts("2022-01-03 00:00:30"),
                                        ts("2022-01-05 00:00:04"), ts("2022-01-05 00:00:00"),
                                        ts("2022-01-03 08:00:00")]})
    f = FA.charged_funding(st, W)
    # bar 2 open (01-03): flat before, short after. +1% pays shorts -> stamped at the open (flat side, not received);
    # -1% costs the short -> one second after the open (charged to the short).
    # bar 4 open (01-05): short before, flat after. +1% received by the short -> one second after (flat side);
    # -1% costs the short -> at the open (charged to the short). 08:00 keeps its time.
    assert f.loc[ts("2022-01-03 00:00:00"), "S"] == pytest.approx(0.01)
    assert f.loc[ts("2022-01-03 00:00:01"), "S"] == pytest.approx(-0.01)
    assert f.loc[ts("2022-01-05 00:00:01"), "S"] == pytest.approx(0.01)
    assert f.loc[ts("2022-01-05 00:00:00"), "S"] == pytest.approx(-0.01)
    assert f.loc[ts("2022-01-03 08:00:00"), "S"] == pytest.approx(0.02)
    px = pd.DataFrame({"S": 100.0}, index=idx)
    res = engine.run(px, px, px, px, W, CostModel(taker_fee=0.0, default_slippage_bps=0.0), funding=f,
                     rebalance_band_rel=0.2)
    # the short pays both adverse settlements (1% each) and receives the 2% at 08:00 of 01-03
    assert res.funding_paid == pytest.approx(0.1 * 0.01 + 0.1 * 0.01 - 0.1 * 0.02, abs=1e-9)


def test_venue_stress_values_shorts_at_the_high_and_longs_at_the_low():
    idx = days(3)
    pos = pd.DataFrame({"S": [0.0, -0.5, 0.0], "L": [0.0, 0.5, 0.0]}, index=idx)
    O = pd.DataFrame(100.0, index=idx, columns=["S", "L"])
    C = O.copy()
    H = pd.DataFrame({"S": [100.0, 160.0, 100.0], "L": [100.0, 100.0, 100.0]}, index=idx)
    L = pd.DataFrame({"S": [100.0, 100.0, 100.0], "L": [100.0, 80.0, 100.0]}, index=idx)
    eq = pd.Series(1.0, index=idx)
    out = FA.venue_stress(pos, O, H, L, C, {"binance": ["S"], "okx": ["L"]}, eq)
    assert out["binance"]["max"] == pytest.approx(0.5 * 0.6 / 0.5) and out["binance"]["day"] == "2022-01-02"
    assert out["okx"]["max"] == pytest.approx(0.5 * 0.2 / 0.5)


# ------------------------------------------------------------------ verdict and constants
def _out(**kw):
    base = {"excess": {"sharpe": 2.5, "max_drawdown": -0.05}, "excess_costs_x2": {"total_return": 0.1},
            "regimes": {k: {"sharpe": 1.0} for k in ("bull", "bear", "range")},
            "benchmarks_same_window": {"b": {"sharpe": 1.0}}, "venue_stress": {"binance": {"max": 0.1}},
            "decisions": {"entries": 40}, "sharpe_halves": [2.0, 3.0], "dsr_program_null_variance": 0.97}
    base.update(kw)
    return base


def test_candidate_checks_need_every_condition():
    from cqs.research import run_round20 as R20
    assert all(R20.checks(_out()).values())
    assert not R20.checks(_out(decisions={"entries": 29}))["entries_ge_30"]
    assert not R20.checks(_out(sharpe_halves=[2.0, -0.1]))["both_halves_positive"]
    assert not R20.checks(_out(dsr_program_null_variance=0.94))["dsr_ge_0_95"]
    assert not R20.checks(_out(venue_stress={"okx": {"max": 0.6}}))["venue_stress_le_50pct"]
    assert not R20.checks(_out(excess={"sharpe": 0.9, "max_drawdown": -0.05}))["sharpe_ge_1"]
    assert not R20.checks(_out(benchmarks_same_window={}))["beats_benchmarks"]
    assert not R20.checks(_out(excess={"sharpe": 2.5, "max_drawdown": -0.3}))["max_dd_within_25pct"]


def test_preregistered_constants():
    from cqs.research import run_round20 as R20
    assert FA.M == 0.001 and FA.EXIT == 0.0005 and FA.RUN == 3 and FA.PER_LEG == 0.10 and FA.MAX_PAIRS == 10
    assert FA.MIN_BINANCE_QV == 20e6 and FA.MIN_OKX_QV == 6e6 and FA.LIQ_DAYS == 30 and FA.MAX_LOG_DEV == 0.02
    assert FA.FIRST_SIGNAL_DAY == ts("2022-01-17") and FA.BOUNDARY == pd.Timedelta(minutes=1)
    assert {"BTC", "ETH", "USDC"} <= FA.EXCLUDED
    assert R20.COSTS.taker_fee == 0.0005 and R20.COSTS.default_slippage_bps == 10.0 and R20.BAND_REL == 0.20
    assert R20.EVAL_START == ts("2022-01-20") and R20.MIN_ENTRIES == 30


# ------------------------------------------------------------------ runner end to end
def _write(path, df, sources):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    path.with_suffix(".manifest.json").write_text(json.dumps({"sources": sources}))


def _stores(tmp_path, seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-09-01", "2024-03-31", freq="1D", tz=UTC)
    sw = ts("2023-08-20")
    # token -> (Binance symbol, Binance price / OKX price)
    spec = {"A0": ("A0USDT", 1.0), "A1": ("A1USDT", 1.0), "A2": ("A2USDT", 1.0), "P1": ("1000P1USDT", 1e3),
            "CX": ("CXUSDT", 10.0), "BTC": ("BTCUSDT", 1.0)}
    rows, ofund = [], []
    for tok, (bsym, f) in spec.items():
        px = 10 * np.exp(np.cumsum(rng.normal(0, 0.03, len(idx))))
        o_c = px * (1 + rng.normal(0, 5e-4, len(idx)))
        b_c = px * f * (1 + rng.normal(0, 5e-4, len(idx)))
        name = f"{tok}-USDT-SWAP"
        for k, t in enumerate(idx):
            p = o_c[k]
            op = o_c[k - 1] if k else p
            vol = 1e7 / p
            rows.append({"instrument": name, "open_time": t, "first_bar": t, "last_bar": t + pd.Timedelta("23h59min"),
                         "open": op, "high": max(op, p) * 1.01, "low": min(op, p) * 0.99, "close": p, "vol": vol,
                         "vol_ccy": vol if t > sw else np.nan, "vol_quote": 1e7 if t > sw else np.nan,
                         "vol_px": vol * p, "n_bars": 1440, "n_traded": 1440, "family": name, "type": "USDT"})
        bk = pd.DataFrame({"open_time": idx, "open": np.r_[b_c[0], b_c[:-1]], "close": b_c, "volume": 3e7 / b_c,
                           "quote_volume": 3e7})
        bk["high"] = np.maximum(bk["open"], bk["close"]) * 1.01
        bk["low"] = np.minimum(bk["open"], bk["close"]) * 0.99
        _write(store.parquet_path("futures/um", store.KLINES, bsym, "1d"), bk, {bsym: "k"})
        b_rate, o_rate = rng.normal(1e-4, 2e-5, (len(idx), 3)), rng.normal(1e-4, 2e-5, (len(idx), 3))
        if tok == "A1":
            b_rate[250:280] = 1e-3                                   # Binance funds 0.3% a day for a month
        if tok == "A2":
            o_rate[400:420] = 1e-3                                   # OKX funds 0.3% a day for 20 days
        bt = [t + pd.Timedelta(hours=h) for t in idx for h in (0, 8, 16)]
        _write(store.parquet_path("futures/um", store.FUNDING, bsym),
               pd.DataFrame({"funding_time": bt, "rate": b_rate.ravel()}), {bsym: "f"})
        for k, t in enumerate(idx):
            for h in range(3):
                ofund.append({"family": name, "funding_time": t + pd.Timedelta(hours=8 * h, seconds=4),
                              "rate": o_rate[k, h]})
    _write(okx.daily_path(), pd.DataFrame(rows), {"c": "1"})
    _write(okx.funding_path(), pd.DataFrame(ofund), {"f": "1"})
    okx.summary_path().write_text(json.dumps({"complete_utc_days": [str(idx[0].date()), str(idx[-1].date())],
                                              "candle_files_missing": [], "funding_files_missing": []}))
    return [(b, str(idx[0].date())) for b, _ in spec.values()]


@pytest.fixture
def synthetic(monkeypatch, tmp_path):
    from cqs.research import metrics_window
    from cqs.research import run_round20 as R20
    monkeypatch.setattr(config, "PARQUET_DIR", tmp_path / "parquet")
    monkeypatch.setattr(config, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    monkeypatch.setattr(R20, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(R20, "preregistered", lambda: True)
    monkeypatch.setattr(R20.R7, "rf_daily", lambda index: pd.Series(0.02, index=index))
    monkeypatch.setattr(R20.R19, "binance_quote_volume", lambda symbols: (pd.DataFrame(), []))
    monkeypatch.setattr(metrics_window, "benchmarks_in_window", lambda *a, **k: {})
    binance = _stores(tmp_path)
    bf = tmp_path / "binance_first.csv"
    pd.DataFrame(binance, columns=["symbol", "first_traded_day"]).to_csv(bf, index=False)
    monkeypatch.setattr(R20.R13, "BINANCE_FIRST", bf)
    return R20, tmp_path


def test_round20_runs_end_to_end_logs_one_trial_and_never_reruns(synthetic):
    from cqs.research import registry
    R20, tmp = synthetic
    assert R20.main([]) == 0
    out = json.loads((tmp / "results" / "R20A.json").read_text())
    assert out["pairs"] == 5                                              # BTC excluded
    assert set(out["pairs_traded"]) == {"A1-USDT-SWAP", "A2-USDT-SWAP"}   # CX never passes the price check
    dec = out["decisions"]
    assert dec["entries"] == 2 and dec["entries_by_year"]["short_binance"] == {"2022": 1}
    assert dec["entries_by_year"]["short_okx"] == {"2022": 1}
    assert out["excess"]["start"] == "2022-01-20" and out["n_trials_program"] == 1
    assert out["gross_split"]["funding_binance"]["total"] > 0 and out["gross_split"]["funding_okx"]["total"] > 0
    assert set(out["checks"]) >= {"entries_ge_30", "dsr_ge_0_95", "venue_stress_le_50pct"}
    assert out["candidate"] is False                                     # 2 entries, no benchmarks here
    summ = json.loads((tmp / "results" / "R20_summary.json").read_text())
    assert summ["candidates"] == [] and summ["entries"] == 2
    assert [r["family"] for r in registry.read() if r.get("type") == "experiment"] == ["R20A"]
    assert R20.main([]) == 0
    assert len([r for r in registry.read() if r.get("type") == "experiment"]) == 1


def test_round20_the_episodes_hold_while_the_spread_lasts(synthetic):
    R20, tmp = synthetic
    d = R20.load_r20a()
    sig = R20.signals(d)
    st = FA.decide(sig["up"], sig["dn"], sig["ok"], sig["live"])
    a1 = st["A1-USDT-SWAP"]
    on = a1[a1 != 0]
    # Binance funds 0.3% a day on days 250-279: the first run of three ends on day 252; on day 281 the 3-day mean
    # still holds day 279 (about 0.26% / 3 >= 0.05%), on day 282 it does not
    assert (on == 1).all() and on.index[0] == d["index"][252] and on.index[-1] == d["index"][281]
    assert (st["A2-USDT-SWAP"].loc[st["A2-USDT-SWAP"] != 0] == -1).all()


def test_round20_a_pair_without_funding_on_one_venue_never_trades(synthetic):
    R20, tmp = synthetic
    d = R20.load_r20a()
    d["okx_settlements"] = d["okx_settlements"][d["okx_settlements"]["asset"] != "A1-USDT-SWAP"]
    sig = R20.signals(d)
    st = FA.decide(sig["up"], sig["dn"], sig["ok"], sig["live"])
    assert (st["A1-USDT-SWAP"] == 0).all() and (st["A2-USDT-SWAP"] != 0).any()


def test_round20_refuses_traded_contracts_without_funding(synthetic, monkeypatch):
    R20, tmp = synthetic
    d = R20.load_r20a()
    sig = R20.signals(d)
    monkeypatch.setattr(R20, "signals", lambda _d: sig)
    d["okx_settlements"] = d["okx_settlements"][d["okx_settlements"]["asset"] != "A1-USDT-SWAP"]
    with pytest.raises(SystemExit, match="no funding data"):
        R20.run(d, log=False)


def test_round20_refuses_to_run_without_preregistration(monkeypatch):
    from cqs.research import run_round20 as R20
    monkeypatch.setattr(R20, "preregistered", lambda: False)
    with pytest.raises(SystemExit, match="not pre-registered"):
        R20.main([])
