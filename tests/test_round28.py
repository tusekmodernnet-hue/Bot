"""Round 28: round 24's cash-and-carry rule on the Binance COIN-M alt quarterlies (cqs.research.run_round28, the
COIN-M functions of cqs.data.quarterly and the month cutoff of cqs.data.store.build)."""

from __future__ import annotations

import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from cqs import config
from cqs.backtest import engine
from cqs.data import archive, quarterly, store
from cqs.data.quarterly import Contract
from cqs.research import run_round24 as R24
from cqs.research import run_round28 as R28
from cqs.strategies import cash_carry as CC

U = "UTC"


def test_constants():
    assert R28.FAMILY == "R28A" and R28.LEG == 0.08 and R28.MIN_ENTRIES == 20
    assert R28.SPOT_SIDE == pytest.approx(0.0012) and R28.FUTURES_SIDE == pytest.approx(0.0020)
    assert R28.C_RT == pytest.approx(0.0064) and R28.C_ROLL == pytest.approx(0.0040)
    assert len(R28.BASES) == 12 and "BTCUSD" not in R28.BASES and "ETHUSD" not in R28.BASES
    assert R28.spot_symbol("ADAUSD") == "ADAUSDT" and R28.spot_col("ADAUSD") == "ADAUSDT_SPOT"
    assert R28.LAST_DAY + pd.Timedelta(days=1) == config.HOLDOUT_START
    assert R28.START == R28.FIRST_DECISION + pd.Timedelta(days=1)
    c = R28.costs()
    assert c.rate("ADAUSDT_SPOT") == pytest.approx(0.0012) and c.rate("ADAUSD_210326") == pytest.approx(0.0020)
    assert c.scaled(2.0).rate("ADAUSD_210326") == pytest.approx(0.0040)
    assert quarterly.CM_LAST_MONTH == "2025-05"


def test_coin_m_symbols_and_contract_size():
    assert quarterly.delivery("ADAUSD_210326") == pd.Timestamp("2021-03-26 08:00", tz=U)
    assert quarterly.delivery("BTCUSDT_210326") == pd.Timestamp("2021-03-26 08:00", tz=U)
    assert quarterly.cm_contract_usd("BTCUSD_210326") == 100.0 and quarterly.cm_contract_usd("ADAUSD_210326") == 10.0
    with pytest.raises(ValueError):
        quarterly.delivery("ADAUSD_PERP")


def _kline_zip(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = "\n".join(f"{t},1,1,1,1,{v},{t + 3599999},{v / 10},1,0,0,0" for t, v in rows)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(path.stem + ".csv", lines + "\n")
    return path


def test_build_until_never_downloads_later_months(monkeypatch, tmp_path):
    key = "data/futures/cm/monthly/klines/ADAUSD_250926/1h/ADAUSD_250926-1h-{}.zip"
    monthly = [key.format(m) for m in ("2025-04", "2025-05", "2025-06", "2025-07")]
    daily = ["data/futures/cm/daily/klines/ADAUSD_250926/1h/ADAUSD_250926-1h-2025-08-01.zip"]
    monkeypatch.setattr(archive, "list_files", lambda spec, sym, period: monthly if period == "monthly" else daily)
    asked = []

    def fake_download(keys, workers=16):
        asked.extend(keys)
        out = []
        for k in keys:
            t = int(pd.Timestamp(k[-11:-4] + "-01", tz=U).timestamp() * 1000)
            out.append(_kline_zip(tmp_path / "raw" / k, [(t, 3.0), (t + 3600000, 0.0)]))
        return out
    monkeypatch.setattr(archive, "download_many", fake_download)
    monkeypatch.setattr(config, "PARQUET_DIR", tmp_path / "parquet")
    path = store.build("futures/cm", store.KLINES, "ADAUSD_250926", "1h", until="2025-05")
    assert asked == monthly[:2]                                       # June on is never requested
    df = pd.read_parquet(path)
    assert len(df) == 4 and df["open_time"].max() < config.HOLDOUT_START
    man = json.loads(path.with_suffix(".manifest.json").read_text())
    assert man["until"] == "2025-05" and len(man["sources"]) == 2
    with pytest.raises(FileNotFoundError):
        monkeypatch.setattr(archive, "list_files", lambda spec, sym, period: monthly[2:] if period == "monthly" else [])
        store.build("futures/cm", store.KLINES, "ADAUSD_250926", "1h", until="2025-05")
    assert store._file_month(daily[0]) == "2025-08" and store._file_month(monthly[0]) == "2025-04"


def test_build_fill_days_adds_only_missing_bars(monkeypatch, tmp_path):
    """The 2023-08 monthly files of the COIN-M quarterlies lack 2023-08-28..31; the daily files hold them."""
    H = 3600000

    def ms(day):
        return int(pd.Timestamp(day, tz=U).timestamp() * 1000)
    mkey = "data/futures/cm/monthly/klines/ADAUSD_230929/1h/ADAUSD_230929-1h-2023-08.zip"
    dkey = "data/futures/cm/daily/klines/ADAUSD_230929/1h/ADAUSD_230929-1h-{}.zip"
    days = ("2023-08-26", "2023-08-27", "2023-08-28", "2025-06-02")
    daily = [dkey.format(x) for x in days]
    rows = {mkey: [(ms("2023-08-26") + i * H, 3.0) for i in range(24)] + [(ms("2023-08-27") + i * H, 3.0)
                                                                         for i in range(12)]}
    rows |= {dkey.format(x): [(ms(x) + i * H, 7.0) for i in range(24)] for x in days}
    monkeypatch.setattr(archive, "list_files", lambda spec, sym, period: [mkey] if period == "monthly" else daily)
    asked = []

    def fake_download(keys, workers=16):
        asked.append(list(keys))
        return [_kline_zip(tmp_path / "raw" / k, rows[k]) for k in keys]
    monkeypatch.setattr(archive, "download_many", fake_download)
    monkeypatch.setattr(config, "PARQUET_DIR", tmp_path / "parquet")
    path = store.build("futures/cm", store.KLINES, "ADAUSD_230929", "1h", until="2025-05", fill_days=True)
    assert asked == [[mkey], daily[1:3]]          # a complete day and a holdout day are never requested
    df = pd.read_parquet(path)
    assert len(df) == 72 and df["open_time"].is_monotonic_increasing and not df["open_time"].duplicated().any()
    day = df["open_time"].dt.strftime("%Y-%m-%d")
    assert (df.loc[day == "2023-08-26", "volume"] == 3.0).all()
    v27 = df.loc[day == "2023-08-27", "volume"].to_numpy()
    assert (v27[:12] == 3.0).all() and (v27[12:] == 7.0).all()       # a stored bar is never replaced
    assert (df.loc[day == "2023-08-28", "volume"] == 7.0).all() and df["open_time"].max() < config.HOLDOUT_START
    man = json.loads(path.with_suffix(".manifest.json").read_text())
    assert man["fill_days"] == {"daily_files": 2, "rows_added": 36} and len(man["sources"]) == 3
    asked.clear()
    path = store.build("futures/cm", store.KLINES, "ADAUSD_230929", "1h", until="2025-05")
    assert asked == [[mkey]] and len(pd.read_parquet(path)) == 36
    assert "fill_days" not in json.loads(path.with_suffix(".manifest.json").read_text())
    assert store._bars_per_day("1h") == 24 and store._bars_per_day("1d") == 1 and store._bars_per_day("15m") == 96
    for bad in ("7h", "3d", "1w", "1M"):
        with pytest.raises(ValueError):
            store._bars_per_day(bad)


def test_gaps_count_days_without_any_bar():
    c = Contract("ADAUSD_230929", pd.Timestamp("2023-08-20 07:00", tz=U), quarterly.delivery("ADAUSD_230929"))
    t = pd.date_range("2023-08-20 07:00", "2023-09-29 07:00", freq="h", tz=U)
    t = t[~((t >= pd.Timestamp("2023-08-28", tz=U)) & (t < pd.Timestamp("2023-09-01", tz=U)))]   # 4 empty days
    t = t[t != pd.Timestamp("2023-09-05 23:00", tz=U)]                                           # no 23:00 bar
    h = pd.DataFrame({"open_time": t, "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0})
    d = CC.daily_from_hourly(h)
    assert R28._gaps(d, c) == ["2023-08-28", "2023-08-29", "2023-08-30", "2023-08-31", "2023-09-05"]
    assert R24._gaps(d, c) == 1                                   # round 24's count saw only the partial day
    late = Contract("ADAUSD_250926", pd.Timestamp("2025-05-20 07:00", tz=U), quarterly.delivery("ADAUSD_250926"))
    t2 = pd.date_range("2025-05-20 07:00", "2025-05-31 23:00", freq="h", tz=U)
    h2 = pd.DataFrame({"open_time": t2, "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0})
    assert R28._gaps(CC.daily_from_hourly(h2), late) == []          # nothing after LAST_DAY is counted


def _gap_case(n=60):
    """Spot flat at 100, a rich basis; contract A stops trading on day 20 (delisted before its delivery)."""
    idx = pd.date_range("2023-01-01", periods=n, freq="D", tz=U)
    A = Contract("A", idx[0] - pd.Timedelta(days=30), idx[0] + pd.Timedelta(days=50, hours=8))
    B = Contract("B", idx[0] - pd.Timedelta(days=30), idx[0] + pd.Timedelta(days=140, hours=8))
    S = pd.Series(100.0, index=idx)
    Q = pd.DataFrame({c.symbol: S * (1 + 0.30 * ((c.delivery - (idx + CC.DAY)) / CC.DAY) / 365) for c in (A, B)},
                     index=idx)
    Q.loc[idx[20]:, "A"] = np.nan
    return idx, [A, B], S, Q, pd.Series(0.02, index=idx)


def test_missing_bar_closes_both_legs():
    idx, cs, S, Q, R = _gap_case()
    QO = Q.copy()
    QO.loc[idx[20], "A"] = 101.0                 # day 20 still has its 00:00 bar but no 23:00 bar
    pl = CC.plan(idx, S, Q, cs, R, c_rt=R28.C_RT, c_roll=R28.C_ROLL, spot_open=S, q_open=QO)
    assert pl["action"].iloc[0] == "enter" and pl["held"].iloc[19] == "A"
    assert pl["action"].iloc[20] == "exit_missing" and not isinstance(pl["held"].iloc[20], str)
    assert pl["action"].iloc[21] == "enter" and pl["held"].iloc[21] == "B"     # A is never the front again
    W = CC.weights(idx, pl, "S", ["A", "B"], leg=R28.LEG)
    assert W.at[idx[20], "S"] == 0.0 and W.at[idx[20], "A"] == 0.0
    assert W.at[idx[21], "S"] == R28.LEG and W.at[idx[21], "B"] < 0
    ep = CC.episodes(pl)
    assert ep["exit_reason"].iloc[0] == "exit_missing" and ep["days"].iloc[0] == 20
    # the engine closes A at its last close (forced exit) and sells the spot at the next open
    O = pd.concat([S.rename("S"), QO], axis=1)
    C = pd.concat([S.rename("S"), Q], axis=1)
    res = engine.run(O, C, C, C, W, R28.costs())
    f = res.fills
    forced = f[f["reason"] == "forced_exit"]
    assert list(forced["asset"]) == ["A"] and forced["time"].iloc[0] == idx[20]
    assert forced["price"].iloc[0] == pytest.approx(Q.at[idx[19], "A"])
    spot = f[f["asset"] == "S"]
    assert list(spot["time"]) == [idx[1], idx[21], idx[22]] and spot["notional"].iloc[1] < 0
    # round 24's rule (no opens given) is unchanged: it keeps holding A without a price
    p24 = CC.plan(idx, S, Q, cs, R, c_rt=R28.C_RT, c_roll=R28.C_ROLL)
    assert p24["action"].iloc[20] == "" and p24["held"].iloc[20] == "A"
    with pytest.raises(ValueError):
        CC.plan(idx, S, Q, cs, R, spot_open=S)


def test_execution_misses_need_a_full_next_bar():
    idx = pd.date_range("2021-01-01", periods=5, freq="D", tz=U)
    O = pd.DataFrame({"S": 1.0, "A": [1.0, 1.0, 1.0, np.nan, np.nan]}, index=idx)
    C = pd.DataFrame({"S": 1.0, "A": [1.0, 1.0, np.nan, np.nan, np.nan]}, index=idx)   # day 2: open, no close
    v = R24.Venue("x", (O, O, O, C), {"ADAUSD": []}, "x", {})
    W = pd.DataFrame(np.nan, index=idx, columns=["S", "A"])
    W.loc[idx[1]] = [0.08, -0.08]                  # executed on day 2, whose A bar has no close
    W.loc[idx[2], "S"] = 0.0
    assert R28.execution_misses(v, W) == [("2021-01-02", "A")]
    W.loc[idx[1]] = [0.08, np.nan]
    assert R28.execution_misses(v, W) == []


def test_missing_spot_bar_and_front_without_open():
    idx, cs, S, Q, R = _gap_case()
    Q["A"] = S * (1 + 0.30 * ((cs[0].delivery - (idx + CC.DAY)) / CC.DAY) / 365)     # A trades to its delivery
    SO = S.copy()
    SO.iloc[10] = np.nan                         # the spot misses its 00:00 bar on day 10
    QO = Q.copy()
    QO.loc[idx[0], "A"] = np.nan                 # A misses its open on day 0: B is that day's front
    fr = CC.front(idx, Q, cs, q_open=QO)
    assert fr["front"].iloc[0] == "B" and fr["front"].iloc[1] == "A"
    assert CC.front(idx, Q, cs)["front"].iloc[0] == "A"
    pl = CC.plan(idx, S, Q, cs, R, c_rt=R28.C_RT, c_roll=R28.C_ROLL, spot_open=SO, q_open=QO)
    assert pl["held"].iloc[0] == "B" and pl["action"].iloc[10] == "exit_missing"
    assert pl["action"].iloc[11] == "enter" and pl["held"].iloc[11] == "A"


def test_build_cm_skips_contracts_without_early_files(monkeypatch):
    monkeypatch.setattr(archive, "list_symbols", lambda market, dataset, period: [
        "ADAUSD_210326", "ADAUSD_PERP", "ADAUSD_260327", "ADAUSDT_210326", "BNBUSD_210326"])
    built = []

    def fake_build(market, dataset, sym, interval=None, workers=16, until=None, fill_days=False):
        built.append((market, sym, until, fill_days))
        if sym == "ADAUSD_260327":
            raise FileNotFoundError(sym)
        return f"/x/{sym}"
    monkeypatch.setattr(store, "build", fake_build)
    out = quarterly.build_cm(("ADAUSD",))
    assert out == {"ADAUSD_210326": "/x/ADAUSD_210326", "ADAUSD_260327": None}
    assert built == [("futures/cm", "ADAUSD_210326", "2025-05", True), ("futures/cm", "ADAUSD_260327", "2025-05", True)]


# ------------------------------------------------------------------ synthetic venue
def synthetic(seed: int = 1, bases=("ADAUSD", "BNBUSD", "XRPUSD"), level=0.10) -> dict:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(R28.BARS_FROM, R28.LAST_DAY, freq="D", tz=U)
    deliveries = pd.date_range("2020-09-30", "2025-09-30", freq="QE-DEC", tz=U) + pd.Timedelta(hours=8)
    daily, legs = {}, {}
    for k, base in enumerate(R28.BASES):
        legs[base] = []
        S = pd.Series(10 * np.exp(np.cumsum(rng.normal(0, 0.04, len(idx)))), index=idx)
        daily[R28.spot_col(base)] = pd.DataFrame({"open": S.shift(1).fillna(S.iloc[0]), "high": S * 1.01,
                                                  "low": S * 0.99, "close": S})
        if base not in bases:
            continue
        b = pd.Series(level + 0.08 * np.sin(np.arange(len(idx)) / (30 + 7 * k)), index=idx)
        for dlv in deliveries:
            c = Contract(f"{base}_{dlv:%y%m%d}", dlv - pd.Timedelta(days=180), dlv)
            D = ((c.delivery - (idx + CC.DAY)) / CC.DAY).to_numpy()
            live = (idx >= c.listed) & (D > 0)
            F = pd.Series(np.where(live, S * (1 + b * D / 365), np.nan), index=idx)
            daily[c.symbol] = pd.DataFrame({"open": F.shift(1).where(live), "high": F * 1.01, "low": F * 0.99,
                                            "close": F})
            legs[base].append(c)
    v = R24.Venue("synthetic", R28._frames(daily), legs, "synthetic", {})
    hourly = {}
    for base, cs in legs.items():
        for c in cs:
            t = pd.date_range(c.listed, c.delivery - pd.Timedelta(hours=1), freq="h", tz=U)
            hourly[c.symbol] = pd.DataFrame({"open_time": t, "volume": np.where(t.hour == 23, 0.0, 5.0)})
    btc = pd.Series(9000 * np.exp(np.cumsum(rng.normal(0, 0.03, len(idx) + 400))),
                    index=pd.date_range(R28.BARS_FROM - pd.Timedelta(days=400), periods=len(idx) + 400, freq="D",
                                        tz=U))
    return {"venue": v, "hourly": hourly, "btc": btc, "rf": pd.Series(0.02, index=idx)}


def test_build_trades_every_coin_with_its_own_spot():
    d = synthetic()
    W, plans = R28.build(d["venue"], d["rf"])
    assert set(plans) == {"ADAUSD", "BNBUSD", "XRPUSD"}
    for base in plans:
        s = W[R28.spot_col(base)].dropna()
        assert set(s.round(6)) <= {0.0, R28.LEG}
        enter = plans[base].index[plans[base]["action"] == "enter"]
        assert len(enter) >= 1 and all(W.at[t, R28.spot_col(base)] == R28.LEG for t in enter)
    assert W[[R28.spot_col(b) for b in R28.BASES if b not in plans]].isna().all().all()


def test_decisions_never_use_later_data():
    d = synthetic()
    v = d["venue"]
    W, _ = R28.build(v, d["rf"])
    t0 = pd.Timestamp("2022-06-15", tz=U)
    rng = np.random.default_rng(7)
    later = v.index > t0
    bars = []
    for x in v.bars:
        y = x.copy()
        y.loc[later] = y.loc[later] * rng.uniform(0.5, 1.5, size=y.loc[later].shape)
        bars.append(y)
    bars[3].loc[later, bars[3].columns[::3]] = np.nan                 # and some later bars vanish
    W2, _ = R28.build(R24.Venue(v.name, tuple(bars), v.legs, v.fingerprint, v.hourly_gaps), d["rf"])
    pd.testing.assert_frame_equal(W.loc[:t0], W2.loc[:t0])
    assert not W.loc[t0 + pd.Timedelta(days=1):].equals(W2.loc[t0 + pd.Timedelta(days=1):])


def test_entry_threshold_uses_the_alt_costs():
    """At the same basis, round 24's cheaper threshold enters where round 28's does not."""
    idx = pd.date_range("2023-01-01", periods=40, freq="D", tz=U)
    A = Contract("A", idx[0] - pd.Timedelta(days=30), idx[0] + pd.Timedelta(days=37, hours=8))
    S = pd.Series(100.0, index=idx)
    D0 = (A.delivery - (idx[0] + CC.DAY)) / CC.DAY
    rf = 0.02
    b = rf + 0.005 * 365 / (D0 - CC.MIN_DAYS)            # excess carry to the roll: 0.50%, between 0.40% and 0.64%
    Q = pd.DataFrame({"A": S * (1 + b * ((A.delivery - (idx + CC.DAY)) / CC.DAY) / 365)}, index=idx)
    R = pd.Series(rf, index=idx)
    p24 = CC.plan(idx, S, Q, [A], R)
    p28 = CC.plan(idx, S, Q, [A], R, c_rt=R28.C_RT, c_roll=R28.C_ROLL)
    assert p24["action"].iloc[0] == "enter" and p28["action"].iloc[0] == ""


def test_coin_split_matches_the_engine():
    d = synthetic()
    W, plans, res, r, cm = R28.simulate(d["venue"], d["rf"])
    split = R28.coin_split(res, d["venue"])
    total = sum(x["net"] for x in split["by_coin"].values())
    assert total == pytest.approx(res.equity.iloc[-1] / res.initial_equity - 1.0, abs=1e-9)
    assert sum(x["costs"] for x in split["by_coin"].values()) == pytest.approx(split["costs_paid"])
    assert split["spot_legs_net"] + split["futures_legs_net"] == pytest.approx(total)
    assert split["by_coin"]["SOLUSD"] == {"net": 0.0, "costs": 0.0}


def test_carry_earns_the_basis_coin_for_coin():
    d = synthetic(level=0.12)
    W, plans, res, r, cm = R28.simulate(d["venue"], d["rf"])
    assert float((1 + r).prod() - 1) > 0
    gross = (res.positions.abs().sum(axis=1) / res.equity).loc[R28.START:]
    held = sum(pl["held"].map(lambda x: isinstance(x, str)).astype(int) for pl in plans.values())
    first = held.index[held > 0][0] + CC.DAY                 # executed at the next open
    assert gross.loc[first] == pytest.approx(2 * R28.LEG * held.loc[first - CC.DAY], rel=0.1)
    assert gross.max() < 1.0                                   # legs drift with prices between actions


def test_no_trade_below_the_t_bill():
    d = synthetic(level=-0.2)
    W, plans, res, r, cm = R28.simulate(d["venue"], d["rf"])
    assert sum((pl["action"] == "enter").sum() for pl in plans.values()) == 0 and float(r.abs().sum()) == 0.0


def _out(**kw):
    base = {"excess": {"sharpe": 2.5, "max_drawdown": -0.02}, "excess_costs_x2": {"total_return": 0.05},
            "regimes": {"bull": {"sharpe": 1.0}, "bear": {"sharpe": 0.0}, "range": {"sharpe": 2.0}},
            "benchmarks_same_window": {"b": {"sharpe": 0.9}}, "dsr_program_null_variance": 0.97,
            "sharpe_halves": [1.0, 3.0], "sub_window_2022_2025": {"sharpe": 0.4},
            "decisions": {"entries": 25, "contribution_by_coin": {
                "A": {"entries": 3, "net": 0.01}, "B": {"entries": 2, "net": 0.02}, "C": {"entries": 1, "net": -0.01},
                "D": {"entries": 0, "net": 0.0}}}}
    base.update(kw)
    return base


def test_checks():
    c = R28.checks(_out())
    assert len(c) == 10 and all(c.values())
    assert not R28.checks(_out(decisions={"entries": 19, "contribution_by_coin": {"A": {"entries": 1, "net": 1}}}))[
        "entries_ge_20"]
    assert not R28.checks(_out(dsr_program_null_variance=0.9))["dsr_ge_0_95"]
    assert not R28.checks(_out(sharpe_halves=[-0.1, 3.0]))["both_halves_positive"]
    assert not R28.checks(_out(sub_window_2022_2025={"sharpe": -0.1}))["positive_2022_2025"]
    half = {"A": {"entries": 3, "net": 0.01}, "B": {"entries": 2, "net": -0.02}}
    assert not R28.checks(_out(decisions={"entries": 25, "contribution_by_coin": half}))["most_coins_positive"]
    reg = {"bull": {"sharpe": -0.1}, "bear": {"sharpe": 0.0}, "range": {"sharpe": 2.0}}
    assert not R28.checks(_out(regimes=reg))["sharpe_ge_0_bull_bear_range"]
    assert not R28.checks(_out(excess={"sharpe": 0.8, "max_drawdown": -0.02}))["beats_benchmarks"]
    assert not R28.checks(_out(excess={"sharpe": 2.5, "max_drawdown": -0.3}))["max_dd_within_25pct"]


def test_facts_count_fronts_and_liquidity_without_prices():
    d = synthetic()
    f = R28.facts(d["venue"], d["hourly"], d["rf"])
    ada = f["coins"]["ADAUSD"]
    assert ada["days_with_priced_front"] == f["decision_days"] and ada["days_without_listed_front"] == 0
    assert ada["share_front_days_23h_bar_without_trades"] == 1.0
    assert ada["share_front_days_next_00h_bar_without_trades"] == 0.0
    assert ada["front_usd_volume_median_by_year"]["2021"] == pytest.approx(23 * 5 * 10.0)
    assert f["coins"]["SOLUSD"] == {"contracts_in_store": 0}
    assert f["coins_with_a_priced_front_max"] == 3 and "_has" not in ada


def test_runner_refuses_without_preregistration(monkeypatch):
    monkeypatch.setattr(R28, "preregistered", lambda: False)
    with pytest.raises(SystemExit):
        R28.main([])


def test_runner_keeps_a_logged_family(monkeypatch, capsys):
    monkeypatch.setattr(R28, "preregistered", lambda: True)
    monkeypatch.setattr(R28, "_done", lambda: True)
    assert R28.main([]) == 0
    assert "not rerun" in capsys.readouterr().out


def test_round28_run_end_to_end_logs_one_trial(monkeypatch, tmp_path):
    from cqs.research import metrics_window, registry
    monkeypatch.setattr(config, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    monkeypatch.setattr(R28, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(metrics_window, "benchmarks_in_window", lambda *a, **k: {})
    d = synthetic()
    out, r, ep = R28.run(d)
    assert out["period"] == ("2020-09-01", "2025-05-31") and r.index[0] == R28.START
    assert out["n_trials_program"] == 1 and out["decisions"]["entries"] >= 3
    assert out["checks"]["beats_benchmarks"] is False and out["candidate"] is False
    assert set(out["decisions"]["contribution_by_coin"]) == set(R28.BASES)
    assert out["sub_window_2022_2025"]["start"] == "2022-01-01"
    assert all(ep["basis_at_entry"] > 0.02)
    lines = [json.loads(x) for x in (tmp_path / "registry.jsonl").read_text().splitlines()]
    assert [x["family"] for x in lines if x.get("type") == "experiment"] == ["R28A"]
    summ = R28.write_outputs(out, r, ep)
    assert summ["family"] == "R28A" and (tmp_path / "results" / "R28A_episodes.csv").exists()
    json.dumps(registry._clean(out))
