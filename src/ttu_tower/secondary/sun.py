"""Sun elevation and night/day classification at each slot's center."""
import datetime as dt

import pandas as pd
from astral import Observer
from astral.sun import elevation as astral_elevation
from astral.sun import sun

from ttu_tower.constants import SITE_ELEVATION, SITE_LATITUDE, SITE_LONGITUDE
from ttu_tower.timegrid import DEFAULT_CADENCE

OBSERVER = Observer(latitude=SITE_LATITUDE, longitude=SITE_LONGITUDE, elevation=SITE_ELEVATION)
SITE_ZONE = dt.timezone(dt.timedelta(hours=-6))  # its dates each hold one sunrise, then one sunset (UTC's don't)


def slot_stats(slots: pd.DataFrame, slot_s: float = DEFAULT_CADENCE.slot_s) -> pd.DataFrame:
    """The `slot_stats` table: sun elevation (deg) and night (bool) at each
    slot's center. `slots` needs `slot` and `slot_start` (tz-aware). Sunrise
    and sunset are found once per calendar date in the site's zone.
    """
    centers = slots["slot_start"] + pd.Timedelta(seconds=slot_s / 2)
    dates = centers.dt.tz_convert(SITE_ZONE).dt.date

    sunrise_by_date: dict = {}
    sunset_by_date: dict = {}
    for date in dates.unique():
        s = sun(OBSERVER, date=date, tzinfo=SITE_ZONE)
        sunrise_by_date[date] = s["sunrise"]
        sunset_by_date[date] = s["sunset"]

    sunrise = dates.map(sunrise_by_date)
    sunset = dates.map(sunset_by_date)
    night = ~((sunrise < centers) & (centers < sunset))
    elevation = [astral_elevation(OBSERVER, dateandtime=c) for c in centers]

    return pd.DataFrame({
        "slot": slots["slot"].to_numpy(), "sun_elevation": elevation, "night": night.to_numpy(),
    })
