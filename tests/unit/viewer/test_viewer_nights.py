"""Night slots by hours after sunset and before sunrise."""
import numpy as np
import pandas as pd
import pytest

from ttu_tower.viewer import nights
from ttu_tower.viewer.timeaxis import slot_to_time, time_to_slot


def _period(start, end):
    return tuple(int(time_to_slot(pd.Timestamp(t, tz="Etc/GMT+6"))) for t in (start, end))


def _ends(slots):
    return [f"{slot_to_time(int(k)).tz_convert('Etc/GMT+6'):%H:%M}" for k in (slots[0], slots[-1])]


@pytest.mark.parametrize("day, after, whole, inner", [
    ("2013-06-10", "2013-06-11", ["20:00", "05:20"], ["22:00", "03:20"]),  # sunset 20:02, after 00:00 UTC
    ("2013-12-10", "2013-12-11", ["17:40", "07:30"], ["19:40", "05:30"]),  # sunset 17:44
])
def test_night_runs_from_sunset_to_sunrise_less_the_margins(day, after, whole, inner):
    period = _period(f"{day} 12:00", f"{after} 12:00")
    night = nights.night_slots(period)
    assert _ends(night) == whole and np.all(np.diff(night) == 1)
    deep = nights.night_slots(period, 2.0, 2.0)
    assert _ends(deep) == inner and np.all(np.diff(deep) == 1)


def test_a_period_may_start_mid_night_and_margins_may_leave_nothing():
    period = _period("2013-06-10 00:00", "2013-06-10 12:00")
    assert nights.night_slots(period)[0] == period[0]
    assert nights.night_slots(period, 6.0, 6.0).size == 0
    assert nights.night_slots((5, 5)).size == 0
