import pandas as pd

from cqs.paper import forward as F
from cqs.strategies import unlocks as U


def _day(s):
    return pd.Timestamp(s, tz="UTC")


def _held(ev, last):
    idx = pd.date_range(_day("2026-01-01"), last, freq="D")
    px = pd.DataFrame({"AUSDT": 1.0, "BUSDT": 1.0, "CUSDT": 1.0}, index=idx)
    return U.held_shorts(px, px, ev)[0]


def test_open_short_is_held_and_matches_the_later_recomputation():
    rows = [("AUSDT", "2026-01-05"), ("BUSDT", "2026-01-20"), ("CUSDT", "2026-02-01")]   # closed, open, not decided
    ev = pd.DataFrame([{"perp": p, "d": _day(d), "E": _day(d) + pd.Timedelta(days=U.LEAD), "size": 0.02}
                       for p, d in rows])
    last = _day("2026-01-25")
    assert not _held(ev, last)["BUSDT"].any()                     # the defect: dropped until its unlock day
    now = _held(F.clamp_open_events(ev, last), last)
    later = _held(ev, _day("2026-03-01"))
    assert list(now.columns) == ["AUSDT", "BUSDT"]
    assert now["BUSDT"].sum() == 6                                # rows 20 .. 25 January
    pd.testing.assert_frame_equal(now, later.loc[:last, now.columns], check_freq=False)
    assert ev["E"].max() == _day("2026-02-01") + pd.Timedelta(days=U.LEAD)      # input unchanged
