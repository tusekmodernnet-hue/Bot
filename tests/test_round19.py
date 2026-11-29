"""Round 19 building blocks on cases with known answers and the runner end to end on a synthetic OKX store
(R19A: R9A's rule on new OKX USDT swaps)."""

from __future__ import annotations

import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from cqs import config
from cqs.data import guard, okx
from cqs.strategies import listings, okx_listings as OL

UTC = "UTC"


def ts(s):
    return pd.Timestamp(s, tz=UTC)


def ms(s):
    return int(ts(s).timestamp() * 1000)


# ------------------------------------------------------------------ names, files, holdout
def test_names_families_types_and_tokens():
    assert okx.family("ANT-USDT-SWAP#OLD#1716451253696") == "ANT-USDT-SWAP"
    assert okx.family("LUNA-USDT-SWAP-OLD") == "LUNA-USDT-SWAP"
    assert okx.family("BTC-USDT-SWAP") == "BTC-USDT-SWAP"
    assert okx.inst_type("BTC-USDT-SWAP") == "USDT" and okx.inst_type("BTC-USD-SWAP") == "USD"
    assert okx.inst_type("BTC-USDC-SWAP") == "USDC" and okx.inst_type("BTC-USDT-250627") is None
    assert okx.token("PEPE-USDT-SWAP~2") == "PEPE"


def test_file_keys_and_no_file_with_holdout_hours():
    assert okx.key("candles", "2023-01-01") == "candlesticks/daily/20230101/allswap-candlesticks-2023-01-01.zip"
    assert okx.key("funding", "2023-01-01") == "swaprates/daily/20230101/allswap-fundingrates-2023-01-01.zip"
    days = okx.file_days()
    assert days[0] == pd.Timestamp("2021-09-01") and days[-1] == pd.Timestamp("2025-05-31")
    # file D covers [D - 8 h, D + 16 h) UTC: the last one ends exactly at 2025-05-31 16:00, before the holdout
    assert (days[-1] + okx.FILE_SHIFT).tz_localize(UTC) < config.HOLDOUT_START
    assert (days[-1] + pd.Timedelta(days=1) + okx.FILE_SHIFT).tz_localize(UTC) > config.HOLDOUT_START
    with pytest.raises(guard.HoldoutAccessError):
        okx.file_days(end="2025-06-02")


def _candle_zip(path, rows):
    cols = ["instrument_name", "open", "high", "low", "close", "vol", "vol_ccy", "vol_quote", "open_time", "confirm"]
    buf = io.StringIO()
    pd.DataFrame(rows, columns=cols).to_csv(buf, index=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(path.stem + ".csv", buf.getvalue())
    return path


def _minute_rows(name, start, n, price, vol, ccy=None):
    out = []
    for i in range(n):
        t = ms(start) + i * 60_000
        p = price + i
        out.append([name, p, p + 0.5, p - 0.5, p + 0.25, vol, None if ccy is None else vol * ccy,
                    None if ccy is None else vol * ccy * p, t, 1])
    return out


def test_a_utc_day_is_rebuilt_from_two_files(tmp_path):
    # file 2023-03-02 holds 2023-03-01 16:00 .. 2023-03-02 15:59; the UTC day 2023-03-01 needs files 03-01 and 03-02
    a = _candle_zip(tmp_path / "a.zip", _minute_rows("X-USDT-SWAP", "2023-03-01 14:00", 120, 10.0, 2.0) +
                    _minute_rows("X-USDT-SWAP", "2023-03-01 14:00", 120, 10.0, 2.0))   # exact copies
    b = _candle_zip(tmp_path / "b.zip", _minute_rows("X-USDT-SWAP", "2023-03-01 16:00", 60, 200.0, 3.0))
    pa, ca = okx.parse_candles(a)
    pb, cb = okx.parse_candles(b)
    assert len(pa) == 120 and ca == 0 and cb == 0
    day = okx.combine_parts(pd.concat([okx.day_parts(pa), okx.day_parts(pb)]))
    row = day[day["open_time"] == ts("2023-03-01")].iloc[0]
    assert row["open"] == 10.0 and row["close"] == 200.0 + 59 + 0.25          # first open, last close
    assert row["high"] == 200.0 + 59 + 0.5 and row["low"] == 9.5
    assert row["vol"] == 120 * 2.0 + 60 * 3.0 and row["n_bars"] == 180
    assert row["first_bar"] == ts("2023-03-01 14:00") and row["last_bar"] == ts("2023-03-01 16:59")
    px = [(p + p + 0.5 + p - 0.5 + p + 0.25) / 4 for p in [10.0 + i for i in range(120)]]
    px2 = [(p + p + 0.5 + p - 0.5 + p + 0.25) / 4 for p in [200.0 + i for i in range(60)]]
    assert row["vol_px"] == pytest.approx(2.0 * sum(px) + 3.0 * sum(px2))
    assert np.isnan(row["vol_ccy"]) and row["family"] == "X-USDT-SWAP" and row["type"] == "USDT"


def test_conflicting_minutes_are_counted_and_holdout_minutes_dropped(tmp_path):
    rows = _minute_rows("X-USDT-SWAP", "2025-05-31 23:58", 4, 10.0, 1.0)
    rows.append(["X-USDT-SWAP", 99.0, 99.0, 99.0, 99.0, 1.0, None, None, ms("2025-05-31 23:58"), 1])
    df, conflicts = okx.parse_candles(_candle_zip(tmp_path / "c.zip", rows))
    assert conflicts == 1
    parts = okx.day_parts(df)
    assert parts["day"].max() == ts("2025-05-31") and parts["last_bar"].max() < config.HOLDOUT_START


def test_complete_days_need_both_files():
    src = {okx.key("candles", d): "h" for d in ("2023-01-01", "2023-01-02", "2023-01-04", "2023-01-05")}
    src[okx.key("candles", "2023-01-03")] = None
    days = okx.complete_days(src)
    assert list(days) == [ts("2023-01-01"), ts("2023-01-04")]


# ------------------------------------------------------------------ contracts and contract values
def _daily(rows):
    """rows: (instrument, day, vol, vol_ccy, close, first_bar_hour, last_bar_hour)."""
    out = []
    for inst, day, vol, ccy, close, h0, h1 in rows:
        d = ts(day)
        out.append({"instrument": inst, "open_time": d, "first_bar": d + pd.Timedelta(hours=h0),
                    "last_bar": d + pd.Timedelta(hours=h1, minutes=59), "open": close, "high": close, "low": close,
                    "close": close, "vol": vol, "vol_ccy": ccy, "vol_quote": None if ccy is None else ccy * close,
                    "vol_px": vol * close, "n_bars": 60 * (h1 - h0 + 1), "n_traded": 1 if vol > 0 else 0,
                    "family": okx.family(inst), "type": okx.inst_type(okx.family(inst))})
    return pd.DataFrame(out)


def test_the_name_change_at_the_switch_is_one_contract_and_a_relisting_a_later_life():
    rows = [("A-USDT-SWAP#OLD#1700000000000", "2023-08-19", 10, None, 1.0, 0, 23),
            ("A-USDT-SWAP#OLD#1700000000000", "2023-08-20", 10, None, 1.0, 0, 15),
            ("A-USDT-SWAP", "2023-08-20", 5, 50.0, 1.0, 16, 23),
            ("A-USDT-SWAP", "2023-08-21", 10, 100.0, 1.0, 0, 23),
            ("A-USDT-SWAP", "2023-09-10", 10, 1.0, 1.0, 0, 23)]          # after a 20-day gap: relisted
    cd = okx.contract_daily(okx.lives(_daily(rows)))
    assert sorted(cd["contract"].unique()) == ["A-USDT-SWAP", "A-USDT-SWAP~2"]
    sw = cd[(cd["contract"] == "A-USDT-SWAP") & (cd["open_time"] == ts("2023-08-20"))]
    assert len(sw) == 1 and sw["vol"].iloc[0] == 15 and sw["n_bars"].iloc[0] == 24 * 60
    ct, rep = okx.contract_values(cd)
    assert rep["format_switch"] == "2023-08-20"
    assert ct["A-USDT-SWAP"] == 10.0 and ct["A-USDT-SWAP~2"] == 0.1      # each life its own ctVal, days after it
    q = okx.quote_volume(cd, ct)
    assert q[(cd["contract"] == "A-USDT-SWAP") & (cd["open_time"] == ts("2023-08-19"))].iloc[0] == 100.0


def test_contract_values_are_powers_of_ten_and_inconsistent_ones_dropped():
    rows = [("A-USDT-SWAP", "2023-08-20", 10, 2.0, 1.0, 0, 23),             # switch day: only part has vol_ccy
            ("A-USDT-SWAP", "2023-08-21", 10, 9.9, 1.0, 0, 23), ("A-USDT-SWAP", "2023-08-22", 10, 10.05, 1.0, 0, 23),
            ("B-USDT-SWAP", "2023-08-21", 10, 10.0, 1.0, 0, 23), ("B-USDT-SWAP", "2023-08-22", 10, 100.0, 1.0, 0, 23),
            ("C-USDT-SWAP", "2023-08-21", 10, 10.0, 1.0, 0, 23), ("C-USDT-SWAP", "2023-08-22", 10, 10.0, 1.0, 0, 23),
            ("C-USDT-SWAP", "2023-08-23", 10, 10.0, 1.0, 0, 23)]
    cd = okx.contract_daily(okx.lives(_daily(rows)))
    ct, rep = okx.contract_values(cd)
    assert ct["A-USDT-SWAP"] == 1.0 and "B-USDT-SWAP" not in ct and rep["inconsistent"] == ["B-USDT-SWAP"]


def test_contract_values_before_the_switch_come_from_binance_volume():
    idx = pd.date_range("2022-01-01", "2022-03-01", freq="1D", tz=UTC)
    rows = []
    # known contracts (they also trade after the switch): OKX quote volume = 0.2 x Binance
    for j, (name, c) in enumerate([("K1", 1.0), ("K2", 10.0), ("K3", 0.1), ("K4", 100.0), ("K5", 1.0)]):
        for d in pd.date_range("2022-01-01", "2023-08-19", freq="1D", tz=UTC):   # one life up to the switch
            rows.append((f"{name}-USDT-SWAP", str(d.date()), 0.2 * 1e6 * (j + 1) / c, None, 1.0, 0, 23))
        rows.append((f"{name}-USDT-SWAP", "2023-08-20", 1, 0.5 * c, 1.0, 0, 23))         # mixed switch day
        rows.append((f"{name}-USDT-SWAP", "2023-08-21", 1, c, 1.0, 0, 23))
    for d in idx:                       # dead before the switch, true ctVal 10: vol in contracts = 0.25 x 1e6 / 10
        rows.append(("D-USDT-SWAP", str(d.date()), 0.25 * 3e6 / 10.0, None, 1.0, 0, 23))
        rows.append(("E-USDT-SWAP", str(d.date()), 5.0, None, 1.0, 0, 23))   # no Binance match
    cd = okx.contract_daily(okx.lives(_daily(rows)))
    known, _ = okx.contract_values(cd)
    bq = pd.DataFrame({"K1USDT": 1e6, "K2USDT": 2e6, "K3USDT": 3e6, "K4USDT": 4e6, "K5USDT": 5e6, "DUSDT": 3e6},
                      index=idx)
    est, rep = okx.impute_contract_values(cd, known, bq, lambda t: f"{t}USDT" if f"{t}USDT" in bq else None)
    assert rep["venue_ratio"] == pytest.approx(0.2) and rep["accuracy_on_known"] == 1.0
    assert dict(est) == {"D-USDT-SWAP": 10.0} and rep["without_value"] == ["E-USDT-SWAP"]


# ------------------------------------------------------------------ events and basket
def _first(rows):
    """rows: family -> (d0, type, first_bar_day)."""
    return pd.DataFrame({"d0": [ts(v[0]) for v in rows.values()], "contract": list(rows),
                         "type": [v[1] for v in rows.values()],
                         "first_bar_day": [ts(v[2] if len(v) > 2 else v[0]) for v in rows.values()],
                         "token": [okx.token(f) for f in rows]}, index=list(rows))


def test_events_and_their_exclusions():
    first = _first({"OLDX-USDT-SWAP": ("2021-09-01", "USDT"), "TEST-USDT-SWAP": ("2022-06-01", "USDT", "2021-09-01"),
                    "EARLY-USDT-SWAP": ("2021-12-01", "USDT"), "LATE-USDT-SWAP": ("2025-05-29", "USDT"),
                    "BTC-USDT-SWAP": ("2022-03-01", "USDT"), "USDC-USDT-SWAP": ("2022-03-01", "USDT"),
                    "INV-USD-SWAP": ("2022-01-20", "USD"), "INV-USDT-SWAP": ("2022-03-01", "USDT"),
                    "INV2-USD-SWAP": ("2022-02-20", "USD"), "INV2-USDT-SWAP": ("2022-03-01", "USDT"),
                    "RENDER-USDT-SWAP": ("2023-01-01", "USDT"), "PEPE-USDT-SWAP": ("2023-06-01", "USDT"),
                    "NEW-USDT-SWAP": ("2023-06-01", "USDT"), "SOON-USDT-SWAP": ("2023-06-01", "USDT")})
    binance = {"1000PEPEUSDT": ts("2023-04-01"), "SOONUSDT": ts("2023-05-20"), "RENDERUSDT": ts("2024-07-01")}
    ev, why = OL.events(first, binance, ts("2021-09-01"))
    assert why["left_censored"] == ["OLDX-USDT-SWAP", "TEST-USDT-SWAP"]   # TEST: a bar on day one, trades later
    assert why["before_window"] == ["EARLY-USDT-SWAP"] and why["after_window"] == ["LATE-USDT-SWAP"]
    assert why["btc"] == ["BTC-USDT-SWAP"] and why["stable"] == ["USDC-USDT-SWAP"]
    assert why["other_margin"] == ["INV-USDT-SWAP"]                       # USD swap 40 days earlier; INV2 9 days
    assert why["renamed_token"] == ["RENDER-USDT-SWAP"] and "RENDERUSDT" in listings.RENAMES
    assert why["old_token"] == ["PEPE-USDT-SWAP"]                         # 1000PEPEUSDT 61 days earlier
    assert set(ev.index) == {"INV2-USDT-SWAP", "NEW-USDT-SWAP", "SOON-USDT-SWAP"}   # SOONUSDT only 12 days earlier
    assert ev["NEW-USDT-SWAP"] == ts("2023-06-01")


def test_old_token_uses_the_earliest_prefixed_binance_match():
    first = _first({"PEPE-USDT-SWAP": ("2023-06-01", "USDT")})
    ev, why = OL.events(first, {"PEPEUSDT": ts("2023-05-30"), "1000PEPEUSDT": ts("2023-04-01")}, ts("2021-09-01"))
    assert why["old_token"] == ["PEPE-USDT-SWAP"] and ev.empty
    ev, why = OL.events(first, {"1000PEPEUSDT": ts("2023-05-10")}, ts("2021-09-01"))
    assert list(ev.index) == ["PEPE-USDT-SWAP"]                           # 22 days earlier: still new
    assert OL.binance_matches("PEPE", {"1000PEPEUSDT", "1MPEPEUSDT", "XPEPEUSDT"}) == ["1000PEPEUSDT", "1MPEPEUSDT"]


def test_first_days_use_the_first_life_only():
    rows = [("A-USDT-SWAP", "2022-02-01", 0, None, 1.0, 0, 23), ("A-USDT-SWAP", "2022-02-02", 5, None, 1.0, 0, 23),
            ("A-USDT-SWAP", "2022-05-01", 5, None, 1.0, 0, 23)]
    fd = OL.first_days(okx.contract_daily(okx.lives(_daily(rows))))
    assert fd.loc["A-USDT-SWAP", "d0"] == ts("2022-02-02") and fd.loc["A-USDT-SWAP", "contract"] == "A-USDT-SWAP"
    assert fd.loc["A-USDT-SWAP", "first_bar_day"] == ts("2022-02-01")


def test_basket_ranks_with_btc_then_removes_btc_and_stables():
    idx = pd.date_range("2022-01-01", periods=120, freq="1D", tz=UTC)
    names = ["BTC-USDT-SWAP", "USDC-USDT-SWAP"] + [f"A{i}-USDT-SWAP" for i in range(20)]
    close = pd.DataFrame(1.0, index=idx, columns=names)
    qv = pd.DataFrame({n: (1e9 if i < 2 else 1e8 - i * 1e6) for i, n in enumerate(names)}, index=idx)
    b = OL.basket(close, qv, qv)
    assert "BTC-USDT-SWAP" not in b.columns and "USDC-USDT-SWAP" not in b.columns
    assert int(b.iloc[-1].sum()) == 18                                    # top 20 incl. BTC and USDC, then 18 left
    assert not b.iloc[88].any() and b.iloc[89].any()                     # 90 days of age


# ------------------------------------------------------------------ funding, verdict
def test_funding_goes_to_the_contract_trading_at_the_settlement():
    from cqs.research import run_round19 as R19
    rows = [("A-USDT-SWAP", "2022-02-01", 5, None, 1.0, 0, 23), ("A-USDT-SWAP", "2022-02-02", 5, None, 1.0, 0, 23),
            ("A-USDT-SWAP", "2022-03-01", 5, None, 1.0, 0, 23)]
    cd = okx.contract_daily(okx.lives(_daily(rows)))
    fund = pd.DataFrame({"family": "A-USDT-SWAP", "rate": [0.001, 0.002, 0.003, 0.004],
                         "funding_time": [ts("2022-02-02 08:00:03"), ts("2022-02-10 08:00:03"),
                                          ts("2022-03-01 16:00:04"), ts("2022-03-02 00:00:05")]})
    wide, unmatched = R19.contract_funding(fund, cd, ts("2022-03-01 23:59:59"))
    assert unmatched == 1                                                  # 02-10: no contract trading
    assert wide.loc[ts("2022-02-02 08:00:01"), "A-USDT-SWAP"] == 0.001
    assert wide.loc[ts("2022-03-01 16:00:01"), "A-USDT-SWAP~2"] == 0.003
    assert ts("2022-03-02 00:00:01") not in wide.index                     # after the end


def test_verdict_rule():
    from cqs.research import run_round19 as R19
    assert R19.verdict(1.2, 0.95, 0.8, 40, 0.0) == "replicated"
    assert R19.verdict(1.2, 0.85, 0.8, 40, 0.0) == "inconclusive"
    assert R19.verdict(1.2, 0.95, -0.1, 40, 0.0) == "inconclusive"
    assert R19.verdict(-0.1, 0.30, -0.5, 40, 0.0) == "not_replicated"
    assert R19.verdict(1.2, 0.95, 0.8, 29, 0.0) == "too_few_shorts"
    assert R19.verdict(1.2, 0.95, 0.8, 40, 0.11) == "data_risk"
    assert R19.verdict(1.2, 0.95, 0.8, 40, 0.0, missing_files=1) == "data_risk"
    assert R19.final_verdict("replicated", "replicated") == "replicated"
    assert R19.final_verdict("replicated", "inconclusive") == "data_risk"


def test_threshold_and_costs_are_the_preregistered_ones():
    from cqs.research import run_round19 as R19
    assert OL.MIN_QUOTE_VOLUME == 6e6 and OL.BASKET_RULES.min_avg_quote_volume == 6e6
    assert OL.BASKET_RULES.top_n == 20 and OL.BASKET_RULES.min_age_days == 90
    assert R19.COSTS.taker_fee == 0.0005 and R19.COSTS.default_slippage_bps == 20.0 and R19.STOP_K == 1.0
    assert OL.EVENTS_FROM == ts("2022-01-17") and OL.EVENTS_UNTIL == ts("2025-05-28")


# ------------------------------------------------------------------ runner end to end
def _store(tmp_path, n_new=36, seed=7):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-09-01", "2024-06-30", freq="1D", tz=UTC)
    sw = ts("2023-08-20")
    specs = {"BTC-USDT-SWAP": (0, 0.0, 5e8, 0.01)} | {f"A{i}-USDT-SWAP": (0, 0.0, 3e7, 1.0) for i in range(22)} | \
        {f"N{j}-USDT-SWAP": (150 + 20 * j, -0.004, 1e7, 10.0) for j in range(n_new)} | \
        {"OLDT-USDT-SWAP": (200, -0.004, 1e7, 1.0), "DEAD-USDT-SWAP": (180, -0.01, 1e7, 1.0)}
    rows, fund = [], []
    for name, (start, drift, qv, c) in specs.items():
        live = idx[start:] if name != "DEAD-USDT-SWAP" else idx[start:start + 120]
        px = 10 * np.exp(np.cumsum(rng.normal(drift, 0.04, len(live))))
        inst_old = name + "#OLD#1720000000000" if name == "A0-USDT-SWAP" else name
        for t, p in zip(live, px):
            vol = qv / (c * p)
            inst = inst_old if t < sw else name
            rows.append({"instrument": inst, "open_time": t, "first_bar": t, "last_bar": t + pd.Timedelta("23h59min"),
                         "open": p, "high": p * 1.01, "low": p * 0.99, "close": p, "vol": vol,
                         "vol_ccy": vol * c if t > sw else np.nan, "vol_quote": qv if t > sw else np.nan,
                         "vol_px": vol * p, "n_bars": 1440, "n_traded": 1440, "family": name, "type": "USDT"})
            for h in (0, 8, 16):
                fund.append({"family": name, "funding_time": t + pd.Timedelta(hours=h, seconds=4),
                             "rate": rng.normal(5e-5, 5e-5)})
    daily = pd.DataFrame(rows)
    p = okx.daily_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(p, index=False)
    p.with_suffix(".manifest.json").write_text(json.dumps({"sources": {"c": "1"}}))
    q = okx.funding_path()
    q.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(fund).to_parquet(q, index=False)
    q.with_suffix(".manifest.json").write_text(json.dumps({"sources": {"f": "1"}}))
    okx.summary_path().write_text(json.dumps({"complete_utc_days": [str(idx[0].date()), str(idx[-1].date())],
                                              "candle_files_missing": [], "funding_files_missing": []}))
    return [("OLDTUSDT", "2021-01-01")]


@pytest.fixture
def synthetic(monkeypatch, tmp_path):
    from cqs.research import run_round19 as R19
    monkeypatch.setattr(config, "PARQUET_DIR", tmp_path / "parquet")
    monkeypatch.setattr(config, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    monkeypatch.setattr(R19, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(R19, "preregistered", lambda: True)
    monkeypatch.setattr(R19.R7, "rf_daily", lambda index: pd.Series(0.02, index=index))
    monkeypatch.setattr(R19, "binance_quote_volume", lambda symbols: (pd.DataFrame(), []))
    binance = _store(tmp_path)
    bf = tmp_path / "binance_first.csv"
    pd.DataFrame(binance, columns=["symbol", "first_traded_day"]).to_csv(bf, index=False)
    monkeypatch.setattr(R19.R13, "BINANCE_FIRST", bf)
    return R19, tmp_path


def test_round19_runs_end_to_end_logs_one_trial_and_never_reruns(synthetic):
    from cqs.research import registry
    R19, tmp = synthetic
    assert R19.main([]) == 0
    out = json.loads((tmp / "results" / "R19A.json").read_text())
    # the 36 new contracts and DEAD are events; OLDT is an old token; BTC and the alts are left-censored
    assert out["events"] == 37 and out["excluded"]["old_token"] == 1 and out["excluded"]["left_censored"] == 23
    assert out["data_checks"]["events_without_ctval"] == ["DEAD-USDT-SWAP"]   # died before the switch
    assert out["shorts_traded"] > 0 and out["verdict"] in {"replicated", "inconclusive", "not_replicated",
                                                           "too_few_shorts", "data_risk"}
    sens = out["sensitivity_upper_bound_ctval"]
    assert sens["events"] == 37 and "DEAD-USDT-SWAP" in sens["upper_bound"]["values"]
    assert (tmp / "results" / "R19A_daily.csv").exists()
    summ = json.loads((tmp / "results" / "R19_summary.json").read_text())
    assert summ["candidate"] is False and summ["n_trials_program"] == 1
    ex = [r for r in registry.read() if r.get("type") == "experiment"]
    assert [r["family"] for r in ex] == ["R19A"]                           # the sensitivity run is not a trial
    assert R19.main([]) == 0
    assert len([r for r in registry.read() if r.get("type") == "experiment"]) == 1


def test_round19_merges_the_renamed_contract_across_the_switch(synthetic):
    R19, tmp = synthetic
    d = R19.load_r19a()
    assert "A0-USDT-SWAP" in d["fr"]["close"].columns
    assert not any("#OLD#" in c for c in d["fr"]["close"].columns)
    assert d["fr"]["close"]["A0-USDT-SWAP"].loc["2023-08-10":"2023-08-30"].notna().all()


def test_round19_refuses_traded_contracts_without_funding(synthetic):
    R19, tmp = synthetic
    f = pd.read_parquet(okx.funding_path())
    f[f["family"] != "N3-USDT-SWAP"].to_parquet(okx.funding_path(), index=False)
    with pytest.raises(SystemExit, match="no funding data"):
        R19.main([])


def test_round19_refuses_to_run_without_preregistration(monkeypatch, tmp_path):
    from cqs.research import run_round19 as R19
    monkeypatch.setattr(R19, "preregistered", lambda: False)
    with pytest.raises(SystemExit, match="not pre-registered"):
        R19.main([])
