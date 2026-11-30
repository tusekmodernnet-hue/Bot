"""Round 33: the cross-sectional basis factor of Chi, Hao, Hu and Ran (2023) on the Binance COIN-M quarterlies
(cqs.strategies.basis_xs, cqs.research.run_round33)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from cqs import config
from cqs.data import quarterly
from cqs.data.quarterly import Contract
from cqs.research import run_round13 as R13
from cqs.research import run_round24 as R24
from cqs.research import run_round33 as R33
from cqs.strategies import basis_xs as BX
from cqs.strategies import cash_carry as CC

U = "UTC"


# ------------------------------------------------------------------ basis_xs on known cases
def _days(n=3, start="2023-01-01"):
    return pd.date_range(start, periods=n, freq="D", tz=U)


def _contract(sym, days):
    return Contract(sym, days[0] - pd.Timedelta(days=30), pd.Timestamp("2023-03-31 08:00", tz=U))


def test_constants():
    assert R33.FIRST_DECISION == pd.Timestamp("2020-11-05", tz=U) and R33.START == pd.Timestamp("2020-11-06", tz=U)
    assert R33.LAST_DAY == pd.Timestamp("2025-05-31", tz=U) and R33.POST_START == pd.Timestamp("2021-04-01", tz=U)
    assert R33.MIN_BASES == BX.MIN_BASES == 6 and R33.LEG == BX.LEG == 0.5 and R33.BAND_REL == 0.20
    assert R33.BASES[:2] == ("BTCUSD", "ETHUSD") and set(R33.BASES[2:]) == set(quarterly.CM_ALT_BASES)
    assert len(R33.BASES) == 14 and R33.MIN_DAYS_WITH_LEGS == 730


def test_costs_by_contract():
    days = _days()
    legs = {"BTCUSD": [_contract("BTCUSD_230331", days)], "ADAUSD": [_contract("ADAUSD_230331", days)]}
    v = R24.Venue("x", (pd.DataFrame(),) * 4, legs, "x", {})
    cm = R33.costs(v)
    assert cm.rate("BTCUSD_230331") == pytest.approx(0.0005 + 0.0003)
    assert cm.rate("ADAUSD_230331") == pytest.approx(0.0005 + 0.0015)
    assert cm.scaled(2.0).rate("ADAUSD_230331") == pytest.approx(0.004)


def test_basis_panel_known_values():
    days = _days()
    cs = {b: [_contract(f"{b}_230331", days)] for b in ("A", "B", "C")}
    F = pd.DataFrame({"A_230331": [100.0, 101.0, 102.0], "B_230331": [50.0, 50.0, 50.0],
                      "C_230331": [10.0, 10.0, 10.0]}, index=days)
    spot = {"A": pd.Series([101.0, 101.0, 100.98], index=days), "B": pd.Series([49.5, 49.0, 50.5], index=days),
            "C": pd.Series([10.1, 10.2, np.nan], index=days)}
    fresh = {"A_230331": pd.Series(True, index=days), "B_230331": pd.Series([True, False, True], index=days),
             "C_230331": pd.Series(True, index=days)}
    bb, fr, D = BX.basis_panel(days, spot, F, F, cs, fresh)
    assert bb.loc[days[0], "A"] == pytest.approx(0.01) and bb.loc[days[2], "A"] == pytest.approx(-0.01)
    assert bb.loc[days[0], "B"] == pytest.approx(-0.01) and np.isnan(bb.loc[days[1], "B"])     # not traded at 23:00
    assert bb.loc[days[2], "B"] == pytest.approx(0.01)
    assert bb.loc[days[1], "C"] == pytest.approx(0.02) and np.isnan(bb.loc[days[2], "C"])      # no spot close
    assert fr.loc[days[0], "A"] == "A_230331" and fr.loc[days[1], "B"] is None and fr.loc[days[2], "C"] is None
    tau = days[0] + CC.DAY
    assert D.loc[days[0], "A"] == pytest.approx((pd.Timestamp("2023-03-31 08:00", tz=U) - tau) / CC.DAY)
    assert np.isnan(D.loc[days[1], "B"])


def test_basis_panel_needs_a_full_bar_and_the_roll_rule():
    days = _days(2, "2023-03-23")                     # 2023-03-24 00:00 is 7 days 8 hours before delivery
    cs = {"A": [_contract("A_230331", days),
                Contract("A_230630", days[0] - pd.Timedelta(days=30), pd.Timestamp("2023-06-30 08:00", tz=U))]}
    C = pd.DataFrame({"A_230331": [100.0, 100.0], "A_230630": [99.0, 98.0]}, index=days)
    O = C.copy()
    fresh = {s: pd.Series(True, index=days) for s in C}
    bb, fr, _ = BX.basis_panel(days, {"A": pd.Series(100.0, index=days)}, C, O, cs, fresh)
    assert list(fr["A"]) == ["A_230331", "A_230630"]          # under 7 days on the second day: the next one
    O.loc[days[0], "A_230331"] = np.nan                       # no open: not a full bar, the next contract is used
    bb, fr, _ = BX.basis_panel(days, {"A": pd.Series(100.0, index=days)}, C, O, cs, fresh)
    assert fr.loc[days[0], "A"] == "A_230630" and bb.loc[days[0], "A"] == pytest.approx(100 / 99 - 1)


def test_annualised():
    bb = pd.DataFrame({"A": [0.01, np.nan]})
    D = pd.DataFrame({"A": [36.5, 10.0]})
    a = BX.annualised(bb, D)
    assert a.loc[0, "A"] == pytest.approx(0.1) and np.isnan(a.loc[1, "A"])


def test_legs_terciles_ties_and_minimum():
    days = _days(3)
    basis = pd.DataFrame({"A": [0.05, 0.05, 0.03], "B": [0.04, 0.05, 0.02], "C": [0.03, 0.01, np.nan],
                          "D": [0.02, 0.0, 0.0], "E": [0.01, -0.01, np.nan], "F": [0.0, -0.02, np.nan],
                          "G": [-0.01, -0.02, np.nan]}, index=days)
    long_, short = BX.legs(basis)
    assert sorted(long_.columns[long_.iloc[0]]) == ["A", "B"] and sorted(short.columns[short.iloc[0]]) == ["F", "G"]
    assert sorted(long_.columns[long_.iloc[1]]) == ["A", "B"]                     # tie at the top: both in, k = 2
    assert sorted(short.columns[short.iloc[1]]) == ["F", "G"]
    assert not long_.iloc[2].any() and not short.iloc[2].any()                    # 3 valid bases < 6: no legs
    b9 = pd.DataFrame([[0.0] * 9], index=days[:1], columns=list("ABCDEFGHI"))
    lo, sh = BX.legs(b9)                                                            # all tied: k = 3 by name
    assert list(lo.columns[lo.iloc[0]]) == ["A", "B", "C"] and list(sh.columns[sh.iloc[0]]) == ["A", "B", "C"]
    b8 = pd.DataFrame([np.arange(8.0)], index=days[:1], columns=list("ABCDEFGH"))
    lo, sh = BX.legs(b8)
    assert list(lo.columns[lo.iloc[0]]) == ["G", "H"] and list(sh.columns[sh.iloc[0]]) == ["A", "B"]


def test_weights_split_each_side_equally():
    days = _days(2)
    long_ = pd.DataFrame({"A": [True, False], "B": [True, False], "C": [False, False]}, index=days)
    short = pd.DataFrame({"A": [False, False], "B": [False, False], "C": [True, False]}, index=days)
    front = pd.DataFrame({"A": ["A1", "A1"], "B": ["B1", None], "C": ["C1", "C1"]}, index=days, dtype=object)
    W = BX.weights(long_, short, front, ["A1", "B1", "C1", "A2"])
    assert W.iloc[0].to_dict() == {"A1": 0.25, "B1": 0.25, "C1": -0.5, "A2": 0.0}
    assert (W.iloc[1] == 0).all()                                                   # no legs: flat


# ------------------------------------------------------------------ synthetic venue
def synthetic(seed: int = 1, bases=R33.BASES[:7], signal: float = 0.0, stale: str | None = None) -> dict:
    """Spot S = F (1 + bb) with bb ~ N(0, 1%) by base and day, so BB = bb exactly; the futures' return from day t to
    t + 1 is signal x bb_t plus noise, and every contract of a base trades at the same price. The daily open is the
    previous close, so a position decided at the close of t earns signal x bb_t on average. `stale`: a base whose
    contracts never trade in the 23:00 bar."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(R33.BARS_FROM, R33.LAST_DAY, freq="D", tz=U)
    deliveries = pd.date_range("2020-09-30", "2025-09-30", freq="QE-DEC", tz=U) + pd.Timedelta(hours=8)
    daily, legs, hourly = {}, {}, {}
    for base in R33.BASES:
        legs[base] = []
        bb = rng.normal(0, 0.01, len(idx))
        ret = signal * np.r_[0.0, bb[:-1]] + rng.normal(0, 0.03, len(idx))
        Fp = pd.Series(10 * np.cumprod(1 + ret), index=idx)
        S = Fp * (1 + bb)
        daily[R33.spot_col(base)] = pd.DataFrame({"open": S.shift(1).fillna(S.iloc[0]), "high": S * 1.01,
                                                  "low": S * 0.99, "close": S})
        if base not in bases:
            continue
        for dlv in deliveries:
            c = Contract(f"{base}_{dlv:%y%m%d}", dlv - pd.Timedelta(days=180), dlv)
            D = ((c.delivery - (idx + CC.DAY)) / CC.DAY).to_numpy()
            live = (idx >= c.listed) & (D > 0)
            daily[c.symbol] = pd.DataFrame({"open": Fp.shift(1).where(live), "high": (Fp * 1.01).where(live),
                                            "low": (Fp * 0.99).where(live), "close": Fp.where(live)})
            legs[base].append(c)
            t = pd.date_range(c.listed.ceil("D"), c.delivery - pd.Timedelta(hours=1), freq="h", tz=U)
            t = t[(t.hour == 0) | (t.hour == 23)]
            vol = np.where((t.hour == 23) & (base == stale), 0.0, 5.0)
            hourly[c.symbol] = pd.DataFrame({"open_time": t, "volume": vol})
    v = R24.Venue("synthetic", R33._frames(daily), legs, "synthetic", {})
    btc = pd.Series(9000 * np.exp(np.cumsum(rng.normal(0, 0.03, len(idx) + 400))),
                    index=pd.date_range(R33.BARS_FROM - pd.Timedelta(days=400), periods=len(idx) + 400, freq="D",
                                        tz=U))
    return {"venue": v, "hourly": hourly, "btc": btc, "rf": pd.Series(0.02, index=idx)}


@pytest.fixture(scope="module")
def syn():
    return synthetic(signal=0.5)


def test_build_ranks_the_known_basis(syn):
    W, p = R33.build(syn["venue"], syn["hourly"])
    days = R33.decision_days(syn["venue"])
    assert p["bb"].columns.tolist() == list(R33.BASES[:7]) and p["bb"].notna().all().all()
    t = days[100]
    S = {b: syn["venue"].bars[3].at[t, R33.spot_col(b)] for b in R33.BASES[:7]}
    F = {b: syn["venue"].bars[3].at[t, p["front"].at[t, b]] for b in R33.BASES[:7]}
    bb = {b: (S[b] - F[b]) / F[b] for b in S}
    top = sorted(bb, key=lambda b: -bb[b])[:2]
    assert sorted(p["long"].columns[p["long"].loc[t]]) == sorted(top)
    row = W.loc[t]
    assert row[row > 0].round(12).tolist() == [0.25, 0.25] and row[row < 0].round(12).tolist() == [-0.25, -0.25]
    assert W.loc[:R33.FIRST_DECISION - CC.DAY].isna().all().all()                  # nothing before the first decision


def test_decisions_never_use_later_data(syn):
    v = syn["venue"]
    W, _ = R33.build(v, syn["hourly"])
    t0 = pd.Timestamp("2022-06-15", tz=U)
    rng = np.random.default_rng(7)
    later = v.index > t0
    bars = []
    for x in v.bars:
        y = x.copy()
        y.loc[later] = y.loc[later] * rng.uniform(0.5, 1.5, size=y.loc[later].shape)
        bars.append(y)
    bars[3].loc[later, bars[3].columns[::3]] = np.nan                 # and some later bars vanish
    hourly = {s: h[h["open_time"] <= t0 + pd.Timedelta(hours=23)] for s, h in syn["hourly"].items()}
    W2, _ = R33.build(R24.Venue(v.name, tuple(bars), v.legs, v.fingerprint, v.hourly_gaps), hourly)
    pd.testing.assert_frame_equal(W.loc[:t0], W2.loc[:t0])
    assert not W.loc[t0 + CC.DAY:].equals(W2.loc[t0 + CC.DAY:])


def test_stale_base_is_never_traded():
    d = synthetic(stale="BTCUSD")
    W, p = R33.build(d["venue"], d["hourly"])
    assert p["bb"]["BTCUSD"].isna().all() and not p["long"]["BTCUSD"].any() and not p["short"]["BTCUSD"].any()
    btc = [c.symbol for c in d["venue"].legs["BTCUSD"]]
    assert (W[btc].fillna(0.0) == 0).all().all()


def test_a_predictive_basis_earns_and_noise_loses_its_costs(syn):
    W, p, res, r = R33.simulate(syn["venue"], syn["hourly"], syn["rf"])
    assert float((1 + r).prod() - 1) > 1.0 and r.index[0] == R33.START
    ic = R33.rank_ic(p["ann"], p["front"], syn["venue"].bars[0])
    rho = 0.5 * 0.01 / np.hypot(0.5 * 0.01, 0.03)                    # Pearson of the return with bb: 0.164
    assert ic["mean"] == pytest.approx(6 / np.pi * np.arcsin(rho / 2), abs=0.03)   # its Spearman: 0.157
    assert ic["t"] > 10 and ic["days"] > 1600
    gross = (res.positions.abs().sum(axis=1) / res.equity).loc[R33.START:]
    assert gross.median() == pytest.approx(1.0, abs=0.1)
    d0 = synthetic(signal=0.0)
    _, p0, res0, r0 = R33.simulate(d0["venue"], d0["hourly"], d0["rf"])
    assert float((1 + r0).prod() - 1) < 0 and res0.costs_paid > 0
    assert abs(R33.rank_ic(p0["ann"], p0["front"], d0["venue"].bars[0])["mean"]) < 0.03


def test_splits_match_the_engine(syn):
    W, p, res, r = R33.simulate(syn["venue"], syn["hourly"], syn["rf"])
    s = R33.splits(res, syn["venue"])
    total = res.equity.iloc[-1] / res.initial_equity - 1.0
    assert sum(x["net"] for x in s["by_base"].values()) == pytest.approx(total, abs=1e-9)
    assert s["long_net"] + s["short_net"] == pytest.approx(total, abs=1e-9)
    assert sum(x["costs"] for x in s["by_base"].values()) == pytest.approx(s["costs_paid"])
    assert s["by_base"]["SOLUSD"] == {"net": 0.0, "costs": 0.0}


def test_execution_misses_need_a_full_next_bar(syn):
    v = syn["venue"]
    W, _ = R33.build(v, syn["hourly"])
    t = R33.decision_days(v)[200]
    sym = W.columns[(W.loc[t] > 0).to_numpy()][0]
    bars = [x.copy() for x in v.bars]
    bars[0].loc[t + CC.DAY, sym] = np.nan
    v2 = R24.Venue(v.name, tuple(bars), v.legs, v.fingerprint, v.hourly_gaps)
    assert R33.execution_misses(v2, W) == [(str(t.date()), sym)] and R33.execution_misses(v, W) == []


def test_facts_use_only_the_presence_of_prices():
    d = synthetic(stale="BCHUSD")
    v = d["venue"]
    f = R33.facts(v, d["hourly"], d["rf"])
    assert f["first"] == "2020-08-01" and f["first_day_with_min_bases"] == "2020-08-01"
    assert f["valid_bases_histogram"] == {6: f["days"]} and f["days_valid_fronts_with_mixed_deliveries"] == 0
    assert f["bases"]["BCHUSD"]["days_valid"] == 0 and f["bases"]["BCHUSD"]["days_front_without_trade_in_23h_bar"] == f[
        "days"]
    assert f["bases"]["SOLUSD"] == {"contracts_in_store": 0} and f["k_histogram_after_first"] == {2: f["days"]}
    assert f["bases"]["ADAUSD"]["front_usd_volume_median_by_year"]["2021"] == pytest.approx(2 * 5 * 10.0)
    rng = np.random.default_rng(3)
    bars = tuple(x * rng.uniform(0.5, 2.0, size=x.shape) for x in v.bars)          # other prices, same gaps
    f2 = R33.facts(R24.Venue(v.name, bars, v.legs, v.fingerprint, v.hourly_gaps), d["hourly"], d["rf"])
    assert f2 == f


def test_facts_count_next_day_opens_without_trades():
    d = synthetic()
    sym = "ADAUSD_210331"                                               # ADA's front in January 2021
    h = d["hourly"][sym].copy()
    quiet = pd.DatetimeIndex(["2021-01-05", "2021-01-09", "2021-03-28"], tz=U)   # 00:00 bars without trades
    h.loc[h["open_time"].isin(quiet), "volume"] = 0.0
    d["hourly"][sym] = h
    f = R33.facts(d["venue"], d["hourly"], d["rf"])
    ada = f["bases"]["ADAUSD"]
    # on 2021-03-27 the contract is under 7 days from delivery, so the next contract is the front
    assert ada["days_valid_next_00h_bar_without_trades"] == 2
    assert ada["days_valid_next_00h_bar_without_trades_by_year"] == {"2021": 2}
    assert f["bases"]["BTCUSD"]["days_valid_next_00h_bar_without_trades"] == 0


def test_facts_count_bases_below_the_minimum():
    d = synthetic(bases=R33.BASES[:6], stale="ETHUSD")
    f = R33.facts(d["venue"], d["hourly"], d["rf"])
    assert f["first_day_with_min_bases"] is None and f["valid_bases_histogram"] == {5: f["days"]}


def _out(**kw):
    base = {"excess": {"sharpe": 2.5, "max_drawdown": -0.02}, "excess_costs_x2": {"total_return": 0.05},
            "regimes": {"bull": {"sharpe": 1.0}, "bear": {"sharpe": 0.0}, "range": {"sharpe": 2.0}},
            "benchmarks_same_window": {"b": {"sharpe": 0.9}}, "dsr_program_null_variance": 0.97,
            "sharpe_halves": [1.0, 3.0], "after_paper_sample": {"sharpe": 0.4},
            "decisions": {"days_with_legs": 1600}}
    base.update(kw)
    return base


def test_checks():
    c = R33.checks(_out())
    assert len(c) == 9 and all(c.values())
    assert not R33.checks(_out(decisions={"days_with_legs": 729}))["days_with_legs_ge_730"]
    assert not R33.checks(_out(dsr_program_null_variance=0.9))["dsr_ge_0_95"]
    assert not R33.checks(_out(sharpe_halves=[-0.1, 3.0]))["both_halves_positive"]
    assert not R33.checks(_out(after_paper_sample={"sharpe": -0.1}))["positive_after_paper_sample"]
    assert not R33.checks(_out(after_paper_sample=None))["positive_after_paper_sample"]
    reg = {"bull": {"sharpe": -0.1}, "bear": {"sharpe": 0.0}, "range": {"sharpe": 2.0}}
    assert not R33.checks(_out(regimes=reg))["sharpe_ge_0_bull_bear_range"]
    assert not R33.checks(_out(excess={"sharpe": 0.8, "max_drawdown": -0.02}))["beats_benchmarks"]
    assert not R33.checks(_out(excess={"sharpe": 0.8, "max_drawdown": -0.02}))["sharpe_ge_1"]
    assert not R33.checks(_out(excess={"sharpe": 2.5, "max_drawdown": -0.3}))["max_dd_within_25pct"]
    assert not R33.checks(_out(excess_costs_x2={"total_return": -0.01}))["positive_at_costs_x2"]


def test_download_fetches_only_btc_and_eth(monkeypatch):
    seen = {}
    monkeypatch.setattr(quarterly, "build_cm", lambda bases, **k: seen.setdefault("bases", bases) and {})
    R33.download()
    assert seen["bases"] == ("BTCUSD", "ETHUSD")


def test_diagnostics_by_year(syn):
    out = R33.diagnostics(syn)
    W, p, res, r = R33.simulate(syn["venue"], syn["hourly"], syn["rf"])
    assert out["note"] == "post-run diagnostics, not a trial" and out["excess_by_year"] == R13.by_year(r)
    assert set(out["excess_zero_costs_by_year"]) == {"2020", "2021", "2022", "2023", "2024", "2025"}
    assert all(out["excess_zero_costs_by_year"][y] > out["excess_by_year"][y] for y in out["excess_by_year"])
    costs = sum(out["costs_share_of_mean_equity_by_year"].values())
    assert costs > 0 and all(x > 0 for x in out["turnover_x_mean_equity_annualised_by_year"].values())
    ic = R33.rank_ic_series(p["ann"], p["front"], syn["venue"].bars[0])
    assert sum(x["days"] for x in out["rank_ic_by_year"].values()) == len(ic)
    assert R33.rank_ic(p["ann"], p["front"], syn["venue"].bars[0])["mean"] == pytest.approx(ic.mean())
    assert 0 <= out["share_of_leg_members_kept_next_day"]["long"] <= 1


def test_diagnostics_need_the_logged_trial(monkeypatch):
    monkeypatch.setattr(R33, "_done", lambda: False)
    with pytest.raises(SystemExit):
        R33.main(["diagnostics"])


def test_runner_refuses_without_preregistration(monkeypatch):
    monkeypatch.setattr(R33, "preregistered", lambda: False)
    with pytest.raises(SystemExit):
        R33.main([])


def test_runner_keeps_a_logged_family(monkeypatch, capsys):
    monkeypatch.setattr(R33, "preregistered", lambda: True)
    monkeypatch.setattr(R33, "_done", lambda: True)
    assert R33.main([]) == 0
    assert "not rerun" in capsys.readouterr().out


def test_round33_run_end_to_end_logs_one_trial(monkeypatch, tmp_path, syn):
    from cqs.research import metrics_window, registry
    monkeypatch.setattr(config, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    monkeypatch.setattr(R33, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(metrics_window, "benchmarks_in_window", lambda *a, **k: {})
    out, r = R33.run(syn)
    assert out["period"] == ("2020-11-06", "2025-05-31") and r.index[0] == R33.START
    assert out["n_trials_program"] == 1 and out["decisions"]["days_with_legs"] == len(R33.decision_days(syn["venue"]))
    assert out["checks"]["beats_benchmarks"] is False and out["candidate"] is False
    assert out["after_paper_sample"]["start"] == "2021-04-01" and out["paper_sample_overlap"]["end"] == "2021-03-31"
    assert out["excess_zero_costs"]["sharpe"] > out["excess"]["sharpe"] > out["excess_costs_x2"]["sharpe"]
    assert out["decisions"]["execution_misses"] == [] and out["rank_ic"]["mean"] > 0.1
    lines = [json.loads(x) for x in (tmp_path / "registry.jsonl").read_text().splitlines()]
    assert [x["family"] for x in lines if x.get("type") == "experiment"] == ["R33A"]
    summ = R33.write_outputs(out, r)
    assert summ["family"] == "R33A" and (tmp_path / "results" / "R33A_daily.csv").exists()
    json.dumps(registry._clean(out))
