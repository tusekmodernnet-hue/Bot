"""Round 14 building blocks on cases with known answers, a look-ahead mutation test and the runner end to end on
synthetic data (R14A: supply dilution across the liquid universe), plus the Coin Metrics client without network."""

from __future__ import annotations

import json
import urllib.parse

import numpy as np
import pandas as pd
import pytest

from cqs import config
from cqs.backtest.costs import CostModel
from cqs.data import coinmetrics as CM
from cqs.data import guard
from cqs.research.panel import Panel
from cqs.strategies import dilution

UTC = "UTC"


def ts(s):
    return pd.Timestamp(s, tz=UTC)


def days(n, start="2022-01-01"):
    return pd.date_range(start, periods=n, freq="1D", tz=UTC)


# ------------------------------------------------------------------ Coin Metrics client
def row(asset, day, cap, price):
    return {"asset": asset, "time": f"{day}T00:00:00.000000000Z",
            **({} if cap is None else {"CapMrktEstUSD": str(cap)}), **({} if price is None else {"PriceUSD": str(price)})}


def test_supply_rows_parse_and_cut_the_holdout():
    df = CM.supply_rows([row("arb", "2025-05-30", 2e9, 2.0), row("arb", "2025-05-31", None, 2.0),
                         row("arb", "2025-06-01", 3e9, 3.0)])
    assert list(df["day"]) == [ts("2025-05-30"), ts("2025-05-31")]
    assert df["cap_est_usd"].iloc[0] == 2e9 and np.isnan(df["cap_est_usd"].iloc[1])


def test_estimated_supply_is_cap_over_price_and_nan_when_not_positive():
    df = CM.supply_rows([row("a", "2024-01-01", 100.0, 2.0), row("a", "2024-01-02", 0.0, 2.0),
                         row("b", "2024-01-01", 30.0, None), row("b", "2024-01-02", 30.0, 3.0)])
    s = CM.estimated_supply(df)
    assert s.loc[ts("2024-01-01"), "a"] == 50.0 and np.isnan(s.loc[ts("2024-01-02"), "a"])
    assert np.isnan(s.loc[ts("2024-01-01"), "b"]) and s.loc[ts("2024-01-02"), "b"] == 10.0


def test_a_value_is_usable_one_day_after_its_stamp():
    s = pd.DataFrame({"a": [1.0, 2.0]}, index=[ts("2024-01-01"), ts("2024-01-02")])
    assert list(CM.usable(s).index) == [ts("2024-01-02"), ts("2024-01-03")]


def test_futures_map_drops_symbols_with_two_bases():
    m = CM.futures_map([{"symbol": "1000PEPEUSDT", "base": "pepe"}, {"symbol": "XUSDT", "base": "x"},
                        {"symbol": "XUSDT", "base": "x_old"}, {"symbol": "AUSDT", "base": "a"},
                        {"symbol": "AUSDT", "base": "a"}])
    assert m == {"1000PEPEUSDT": "pepe", "AUSDT": "a"}


def test_requests_end_on_the_last_research_day():
    assert CM.last_day() == ts("2025-05-31")
    with pytest.raises(guard.HoldoutAccessError):
        CM.last_day("2025-06-02")


def test_fetch_supply_batches_assets_and_follows_pages(monkeypatch):
    calls = []

    def fake(url, sources):
        calls.append(url)
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        if "page2" in url:
            return {"data": [row("a1", "2024-01-02", 4.0, 2.0)]}
        assets = q["assets"][0].split(",")
        assert q["end_time"] == ["2025-05-31"] and q["ignore_unsupported_errors"] == ["true"]
        nxt = {"next_page_url": "https://x/page2"} if assets[0] == "a0" else {}
        return {"data": [row(a, "2024-01-01", 2.0, 1.0) for a in assets]} | nxt
    monkeypatch.setattr(CM, "_get", fake)
    monkeypatch.setattr(CM, "BATCH", 2)
    df = CM.fetch_supply(["a0", "a1", "a2"])
    assert len(calls) == 3 and len(df) == 4
    assert list(df.sort_values(["asset", "day"])["asset"]) == ["a0", "a1", "a1", "a2"]


def test_download_stores_rows_and_a_manifest_with_the_map(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)

    def fake(url, sources):
        sources[url] = "h"
        if "reference-data/markets" in url:
            return {"data": [{"symbol": "AUSDT", "base": "a", "contract_size": "1"},
                             {"symbol": "1000BUSDT", "base": "b", "contract_size": "1000"}]}
        return {"data": [row("a", "2024-01-01", 10.0, 1.0), row("b", "2024-01-01", None, 1.0)]}
    monkeypatch.setattr(CM, "_get", fake)
    man = CM.download(["AUSDT", "1000BUSDT", "ZUSDT"], log=lambda m: None)
    assert man["assets_requested"] == 2 and man["assets_with_supply"] == 1 and man["unmapped_symbols"] == ["ZUSDT"]
    assert any("reference-data/markets" in u for u in CM.manifest()["sources"])
    assert CM.load_map() == {"AUSDT": "a", "1000BUSDT": "b"}
    assert len(CM.load_supply()) == 2


# ------------------------------------------------------------------ signal
def test_growth_uses_the_value_usable_at_t_and_lookback_calendar_days_earlier():
    stamp = days(10, "2024-01-01")
    S = CM.usable(pd.DataFrame({"a": np.arange(1.0, 11.0), "b": [1.0, 0.0] + [2.0] * 8}, index=stamp))
    idx = days(12, "2024-01-01")
    g = dilution.supply_growth(S, idx, 3)
    # usable at the close of 2024-01-05: the value stamped 01-04 (4.0); three days earlier, stamped 01-01 (1.0)
    assert g.loc[ts("2024-01-05"), "a"] == pytest.approx(3.0)
    assert np.isnan(g.loc[ts("2024-01-04"), "a"])                       # 01-01 + 3 days: nothing usable 3 days before
    assert np.isnan(g.loc[ts("2024-01-06"), "b"])                       # the value 3 days earlier is 0
    assert g.loc[ts("2024-01-07"), "b"] == pytest.approx(0.0)


def test_contract_growth_goes_through_the_symbol_map():
    idx = days(5, "2024-01-01")
    S = pd.DataFrame({"pepe": [1.0, 1.0, 2.0, 2.0, 2.0]}, index=idx)
    g = dilution.contract_growth(S, {"1000PEPEUSDT": "pepe", "XUSDT": "x"}, ["1000PEPEUSDT", "XUSDT", "YUSDT"], idx, 2)
    assert g.loc[idx[2], "1000PEPEUSDT"] == pytest.approx(1.0)
    assert g["XUSDT"].isna().all() and g["YUSDT"].isna().all()


def test_coverage_counts_member_days_with_a_signal():
    idx = days(4, "2023-12-30")
    U = pd.DataFrame({"A": True, "B": [True, True, False, False]}, index=idx)
    G = pd.DataFrame({"A": [np.nan, 0.1, 0.1, 0.1], "B": 0.2}, index=idx)
    c = dilution.coverage(U, G)
    assert c["member_days"] == 6 and c["with_signal"] == pytest.approx(5 / 6)
    assert c["by_year"] == {"2023": pytest.approx(3 / 4), "2024": 1.0} and c["members_never_with_signal"] == []


# ------------------------------------------------------------------ portfolio
def test_legs_are_quintiles_of_members_with_a_signal_decided_on_sunday():
    idx = pd.date_range("2024-01-06", periods=9, freq="1D", tz=UTC)          # Saturday .. next Sunday
    names = [f"S{i}" for i in range(12)]
    G = pd.DataFrame({s: float(i) for i, s in enumerate(names)}, index=idx)
    G["S0"] = np.nan                                                        # no signal
    U = pd.DataFrame(True, index=idx, columns=names)
    U["S11"] = False                                                        # not a member
    high, low = dilution.dilution_legs(U, G)
    assert not high.iloc[0].any() and not low.iloc[0].any()                 # nothing before the first Sunday
    sun = ts("2024-01-07")
    # 10 ranked names S1..S10: rank > 8 is short (S9, S10), rank <= 2 is long (S1, S2)
    assert sorted(high.columns[high.loc[sun]]) == ["S10", "S9"]
    assert sorted(low.columns[low.loc[sun]]) == ["S1", "S2"]
    G2 = G.copy()
    G2.loc[ts("2024-01-08"):, "S1"] = 100.0                                # changes on Monday wait for Sunday
    h2, _ = dilution.dilution_legs(U, G2)
    pd.testing.assert_frame_equal(high.loc[:ts("2024-01-13")], h2.loc[:ts("2024-01-13")])
    assert h2.loc[ts("2024-01-14"), "S1"]


def test_tied_signals_share_the_average_rank():
    idx = pd.date_range("2024-01-07", periods=1, freq="1D", tz=UTC)
    G = pd.DataFrame({f"S{i}": (0.0 if i < 4 else float(i)) for i in range(10)}, index=idx)
    high, low = dilution.dilution_legs(pd.DataFrame(True, index=idx, columns=G.columns), G)
    assert low.iloc[0].sum() == 0                     # four ties at rank 2.5 = 0.25 > 0.2: no long name
    assert sorted(high.columns[high.iloc[0]]) == ["S8", "S9"]


def test_leg_weights_are_dollar_neutral_and_need_five_names_with_a_bar():
    idx = days(3)
    names = [f"S{i}" for i in range(12)]
    high = pd.DataFrame(False, index=idx, columns=names)
    low = high.copy()
    high[names[:6]] = True
    low[names[6:11]] = True
    close = pd.DataFrame(1.0, index=idx, columns=names)
    close.loc[idx[1], "S0"] = np.nan                                        # no bar: its leg shares the notional
    close.loc[idx[2], "S6"] = np.nan                                        # long leg drops to 4 names: flat
    w = dilution.leg_weights(high, low, close)
    assert w.loc[idx[0], names[:6]].tolist() == pytest.approx([-0.5 / 6] * 6)
    assert w.loc[idx[0], names[6:11]].tolist() == pytest.approx([0.1] * 5)
    assert w.loc[idx[1], "S0"] == 0 and w.loc[idx[1], names[1:6]].tolist() == pytest.approx([-0.1] * 5)
    assert w.iloc[:2].sum(axis=1).abs().max() < 1e-12
    assert (w.loc[idx[2]] == 0).all()


def test_r14a_uses_no_future_data():
    rng = np.random.default_rng(3)
    stamp = days(500, "2022-01-01")
    names = [f"S{i}USDT" for i in range(30)]
    assets = {s: s[:-4].lower() for s in names}
    raw = pd.DataFrame({a: np.cumprod(1 + rng.uniform(0, 0.01, len(stamp))) for a in assets.values()}, index=stamp)
    close = pd.DataFrame({s: np.exp(np.cumsum(rng.normal(0, 0.05, len(stamp)))) for s in names}, index=stamp)
    uni = pd.DataFrame(rng.uniform(size=close.shape) < 0.85, index=stamp, columns=names)

    def weights(raw_, close_, uni_):
        g = dilution.contract_growth(CM.usable(raw_), assets, names, stamp, 90)
        return dilution.r14a(uni_, g, close_)[0]
    base = weights(raw, close, uni)
    assert (base != 0).any().any()
    for cut in stamp[120::90]:
        later = stamp > cut
        r2, c2, u2 = raw.copy(), close.copy(), uni.copy()
        r2[stamp >= cut] = r2[stamp >= cut] * rng.uniform(0.2, 5.0, r2[stamp >= cut].shape)   # usable after cut
        c2[later] = c2[later] * np.exp(rng.normal(0, 0.3, c2[later].shape))
        c2[later & (rng.uniform(size=len(stamp)) < 0.1)] = np.nan
        u2[later] = rng.uniform(size=u2[later].shape) < 0.5
        pd.testing.assert_frame_equal(base[stamp <= cut], weights(r2, c2, u2)[stamp <= cut])


# ------------------------------------------------------------------ runner end to end
def _panel(close: pd.DataFrame, funding: pd.DataFrame) -> Panel:
    o = close.shift(1).fillna(close).where(close.notna())
    return Panel(o, np.maximum(o, close) * 1.001, np.minimum(o, close) * 0.999, close, close * 0 + 5e7, funding,
                 pd.DataFrame(True, index=close.index, columns=close.columns))


@pytest.fixture
def synthetic(monkeypatch, tmp_path):
    from cqs.research import metrics_window
    from cqs.research import run_round14 as R14
    monkeypatch.setattr(metrics_window, "benchmarks_in_window", lambda *a, **k: {})
    monkeypatch.setattr(config, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    monkeypatch.setattr(R14, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(R14, "preregistered", lambda: True)
    rng = np.random.default_rng(0)
    idx = days(1000, "2020-01-01")
    ft = pd.date_range(idx[0], idx[-1] + pd.Timedelta(days=1), freq="8h", tz=UTC)
    names = ["BTCUSDT"] + [f"A{i}USDT" for i in range(24)]
    close = pd.DataFrame({c: 100 * np.exp(np.cumsum(rng.normal(0, 0.03, len(idx)))) for c in names}, index=idx)
    close.loc[idx[600]:, "A3USDT"] = np.nan                                 # delisted
    fund = pd.DataFrame({s: rng.normal(0, 3e-4, len(ft)) for s in names}, index=ft)
    p = _panel(close, fund)
    uni = close.notna() & (close.notna().cumsum() >= 90)
    uni["BTCUSDT"] = False
    raw = pd.DataFrame({s: np.cumprod(1 + rng.uniform(0, 0.004 * (i % 5), len(idx)))
                        for i, s in enumerate(names[1:])}, index=idx)
    S = CM.usable(raw)
    growth = {L: dilution.contract_growth(S, {s: s for s in names[1:]}, names[1:], idx, L) for L in R14.LOOKBACKS}
    d = dict(p=p, bars=(p.open, p.high, p.low, p.close), universe=uni, growth=growth, age=None,
             rf=pd.Series(0.02, index=idx), costs=CostModel(default_slippage_bps=10.0), fingerprint="synthetic",
             missing_funding=[], coverage={"90": dilution.coverage(uni, growth[90])}, unmapped=[])
    monkeypatch.setattr(R14, "LOADERS", {"R14A": (lambda: d, R14.LOADERS["R14A"][1])})
    return R14, d


def test_round14_runs_end_to_end_logs_two_trials_and_never_reruns(synthetic, tmp_path):
    from cqs.research import registry
    R14, d = synthetic
    assert R14.main([]) == 0
    out = json.loads((tmp_path / "results" / "R14A.json").read_text())
    assert set(out["variants"]) == {"r14a_supply_dilution(lookback=90)", "r14a_supply_dilution(lookback=180)"}
    for name, pv in out["variants"].items():
        assert "ruined" not in pv and pv["n_trades"] > 0, name
        dec = out["decisions"][name]
        assert dec["mean_short_names"] >= 4 and dec["mean_long_names"] >= 4
        assert set(dec["gross_by_leg_oos"]) == {"short", "long"}
    assert out["walk_forward"]["oos"]["start"] == "2022-01-01" and out["coverage"]["90"]["with_signal"] > 0.5
    summ = json.loads((tmp_path / "results" / "R14_summary.json").read_text())
    assert summ["n_trials_program"] == 2 and set(summ["families"]) == {"R14A"}
    assert [r["family"] for r in registry.read() if r.get("type") == "experiment"] == ["R14A", "R14A"]
    assert R14.main([]) == 0
    assert len([r for r in registry.read() if r.get("type") == "experiment"]) == 2


def test_round14_refuses_contracts_without_funding(synthetic, monkeypatch):
    R14, d = synthetic
    bad = d | {"missing_funding": ["A1USDT"]}
    monkeypatch.setattr(R14, "LOADERS", {"R14A": (lambda: bad, R14.LOADERS["R14A"][1])})
    with pytest.raises(SystemExit, match="no funding data"):
        R14.main([])
