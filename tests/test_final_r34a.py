import numpy as np
import pandas as pd

from cqs.research import final_r34a as F
from cqs.strategies import lead_portfolio as LP


def _frame(start, end, seed):
    idx = pd.date_range(start, end, freq="D", tz="UTC")
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(0, 0.01, (len(idx), 3)), index=idx, columns=["R9A", "R21A", "R24A"])


def test_holdout_portfolio_weights_first_month_from_research_data_only():
    stored = _frame("2022-01-01", "2025-05-31", 0)
    H = pd.concat([stored, _frame("2025-06-01", "2026-11-23", 1)])
    r, r2, W = F.portfolio_holdout(stored, H, H * 1.0, stored)
    assert r.index[0] == F.HOLD_START and r.index[-1] == F.HOLD_END
    assert np.allclose(W.iloc[0].to_numpy(), LP.target_weights(stored))
    H_alt = H.copy()
    H_alt.loc[F.HOLD_START:] *= 10            # holdout returns cannot change the first holdout month's weights
    _, _, W_alt = F.portfolio_holdout(stored, H_alt, H_alt, stored)
    assert np.allclose(W.loc[:"2025-06-30"].to_numpy(), W_alt.loc[:"2025-06-30"].to_numpy())


def test_compare_flags_mismatch():
    a = _frame("2022-01-01", "2025-05-31", 2)
    ok = F.compare(a, a)
    assert all(v["ok"] for v in ok.values())
    b = a.copy()
    b["R9A"] = _frame("2022-01-01", "2025-05-31", 3)["R9A"]
    assert not F.compare(b, a)["R9A"]["ok"]
