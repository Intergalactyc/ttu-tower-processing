import pandas as pd
import pytest

from ttu_tower.secondary.sun import slot_stats

_TZ = "Etc/GMT+6"


def _slots_df(timestamps):
    return pd.DataFrame({"slot": range(len(timestamps)), "slot_start": pd.DatetimeIndex(timestamps, tz=_TZ)})


def test_midday_is_not_night_and_has_positive_elevation():
    slots = _slots_df(["2024-06-21 12:00:00"])
    out = slot_stats(slots)
    assert out["night"].iloc[0] == False  # noqa: E712
    assert out["sun_elevation"].iloc[0] > 30.0


def test_midnight_is_night_and_has_negative_elevation():
    slots = _slots_df(["2024-06-21 00:00:00"])
    out = slot_stats(slots)
    assert out["night"].iloc[0] == True  # noqa: E712
    assert out["sun_elevation"].iloc[0] < 0.0


def test_summer_midday_elevation_higher_than_winter_midday():
    slots = _slots_df(["2024-06-21 12:00:00", "2024-12-21 12:00:00"])
    out = slot_stats(slots)
    summer, winter = out["sun_elevation"].iloc[0], out["sun_elevation"].iloc[1]
    assert summer > winter


def test_sunrise_sunset_cached_per_date_gives_consistent_night_flags():
    # Two slots on the same date, one clearly day and one clearly night.
    slots = _slots_df(["2024-03-15 13:00:00", "2024-03-15 02:00:00"])
    out = slot_stats(slots)
    assert out["night"].iloc[0] == False  # noqa: E712
    assert out["night"].iloc[1] == True  # noqa: E712


def test_output_has_one_row_per_slot_in_order():
    slots = _slots_df(["2024-01-01 00:00:00", "2024-01-01 00:10:00", "2024-01-01 00:20:00"])
    out = slot_stats(slots)
    assert list(out["slot"]) == [0, 1, 2]
    assert len(out) == 3


@pytest.mark.parametrize("tz", ["Etc/GMT+6", "UTC"])
@pytest.mark.parametrize("day, sunrise, sunset", [
    ("2013-06-10", "05:33", "20:02"),  # sunset after 00:00 UTC
    ("2013-12-10", "07:38", "17:44"),
])
def test_night_flips_at_sunrise_and_sunset_whatever_the_output_zone(tz, day, sunrise, sunset):
    start = pd.date_range(day, periods=144, freq="10min", tz=_TZ)
    out = slot_stats(pd.DataFrame({"slot": range(144), "slot_start": start.tz_convert(tz)}))
    centers = start + pd.Timedelta(minutes=5)
    rise, fall = (pd.Timestamp(f"{day} {t}", tz=_TZ) for t in (sunrise, sunset))
    assert list(out["night"]) == list((centers < rise) | (centers > fall))
