import numpy as np
import pandas as pd
import pytest

from ttu_tower.constants import SITE_ELEVATION
from ttu_tower.vwp.quality import QualityFilter, agreement, scan_change, with_quality

T0 = pd.Timestamp("2014-05-01", tz="UTC")


def table(rows):
    """rows: (minutes, z_msl, u, v, rms)."""
    out = pd.DataFrame(rows, columns=["minutes", "z_msl", "u", "v", "rms"])
    out["time"] = T0 + pd.to_timedelta(out["minutes"], unit="min")
    out["ws"] = np.hypot(out["u"], out["v"])
    return out


def test_scan_change_averages_the_neighbours_at_the_same_level():
    t = table([(0, 1000.0, 3.0, 0.0, 1.0), (0, 2000.0, 50.0, 0.0, 1.0), (10, 1000.0, 3.0, 4.0, 1.0),
               (20, 1000.0, 3.0, 6.0, 1.0), (60, 1000.0, 0.0, 0.0, 1.0)])
    got = scan_change(t.iloc[::-1])  # any order in, the same rows out
    assert got.loc[[0, 2, 3]].tolist() == pytest.approx([4.0, 3.0, 2.0])
    assert got.loc[[1, 4]].isna().all()  # no neighbour, or only one 40 min away


def test_the_filter_applies_only_what_is_checked():
    t = pd.DataFrame({"rms": [1.0, 3.0, 1.0, 1.0], "change": [1.0, 1.0, 4.0, np.nan]})
    assert QualityFilter(apply=False).keep(t).all()
    assert QualityFilter(apply=True).keep(t).tolist() == [True, False, False, False]
    assert QualityFilter(apply=True, use_change=False).keep(t).tolist() == [True, False, True, True]
    assert QualityFilter(apply=True, use_rms=False).keep(t).tolist() == [True, True, False, False]
    assert QualityFilter(apply=True, max_rms=3.0, max_change=4.0).keep(t).tolist() == [True, True, True, False]


def test_with_quality_drops_volumes_without_winds():
    t = table([(0, 1000.0, 3.0, 0.0, 1.0), (5, np.nan, np.nan, np.nan, np.nan)])
    out = with_quality(t)
    assert len(out) == 1 and out["z"].iloc[0] == pytest.approx(1000.0 - SITE_ELEVATION)


def test_agreement_leaves_out_incomplete_pairs():
    got = agreement(vwp=[2.0, 3.0, 7.0, 9.0, np.nan], tower=[1.0, 5.0, 6.0, np.nan, 4.0])
    r = np.corrcoef([2, 3, 7], [1, 5, 6])[0, 1]
    assert got["n"] == 3
    assert [got[k] for k in ("R", "R²", "MAE", "RMSE", "ME")] == pytest.approx([r, r**2, 4 / 3, np.sqrt(2), 0.0])


def test_agreement_without_enough_pairs():
    assert agreement([], [])["n"] == 0 and np.isnan(agreement([], [])["ME"])
    one = agreement([5.0], [3.0])
    assert one["ME"] == 2.0 and np.isnan(one["R"])
