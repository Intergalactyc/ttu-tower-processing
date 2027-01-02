"""How deep into the night each slot is: hours since sunset and until sunrise at
its center. From the sun itself, not the stored `night` flag: runs made before
2026-12-30 start summer nights at 00:00 UTC, before sunset.
"""
import datetime as dt

import numpy as np
from astral.sun import sun

from ttu_tower.secondary.sun import OBSERVER, SITE_ZONE
from ttu_tower.viewer.timeaxis import slot_seconds, slot_to_unix


def hours_into_night(slots: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(hours since the last sunset, hours until the next sunrise); NaN by day."""
    centers = slot_to_unix(slots) + slot_seconds() / 2
    if centers.size == 0:
        return np.empty(0), np.empty(0)
    first, last = (dt.datetime.fromtimestamp(float(t), SITE_ZONE).date() for t in (centers.min(), centers.max()))
    days = [first + dt.timedelta(days=i) for i in range(-1, (last - first).days + 2)]
    events = [sun(OBSERVER, date=d, tzinfo=SITE_ZONE) for d in days]
    sunrise = np.array([e["sunrise"].timestamp() for e in events])
    sunset = np.array([e["sunset"].timestamp() for e in events])
    i = np.searchsorted(sunset, centers, side="right") - 1  # the evening before
    since, until = (centers - sunset[i]) / 3600, (sunrise[i + 1] - centers) / 3600
    day = until < 0
    return np.where(day, np.nan, since), np.where(day, np.nan, until)


def night_slots(period: tuple[int, int], after_sunset_h: float = 0.0, before_sunrise_h: float = 0.0) -> np.ndarray:
    """The slots of [first, last) centered at least these hours after sunset and before sunrise."""
    slots = np.arange(period[0], period[1], dtype=np.int64)
    since, until = hours_into_night(slots)
    return slots[(since >= after_sunset_h) & (until >= before_sunrise_h)]
