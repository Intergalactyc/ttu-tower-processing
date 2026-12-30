"""How far to trust each VWP wind: the product's own RMS (the misfit of the VAD's
sine fit) and the change between scans, and a filter on either or both; and how
well winds agree with the tower's.
"""
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from ttu_tower.constants import SITE_ELEVATION

MAX_SCAN_GAP = pd.Timedelta(minutes=25)


def scan_change(table: pd.DataFrame, max_gap: pd.Timedelta = MAX_SCAN_GAP) -> pd.Series:
    """Per wind, the magnitude (m/s) of its vector difference from the same level's
    previous and next winds, averaged; a neighbour further than `max_gap` away
    doesn't count. NaN with neither neighbour.
    """
    ordered = table.loc[table["ws"].notna(), ["time", "z_msl", "u", "v"]].sort_values(["z_msl", "time"])
    levels = ordered.groupby("z_msl")
    differences = []
    for step in (1, -1):
        other = levels[["time", "u", "v"]].shift(step)
        change = np.hypot(ordered["u"] - other["u"], ordered["v"] - other["v"])
        differences.append(change.where((ordered["time"] - other["time"]).abs() <= max_gap))
    return pd.concat(differences, axis=1).mean(axis=1).reindex(table.index)


@dataclass(frozen=True)
class QualityFilter:
    apply: bool = False
    use_rms: bool = True
    max_rms: float = 2.5  # m/s
    use_change: bool = True
    max_change: float = 1.5  # m/s

    def keep(self, table: pd.DataFrame) -> np.ndarray:
        """Which winds pass (`table` with `rms` and `change`). A wind without a value to test fails."""
        ok = np.ones(len(table), bool)
        if self.apply and self.use_rms:
            ok &= (table["rms"] <= self.max_rms).to_numpy()
        if self.apply and self.use_change:
            ok &= (table["change"] <= self.max_change).to_numpy()
        return ok

    def to_dict(self) -> dict:
        return asdict(self)


def agreement(vwp, tower) -> dict:
    """How VWP speeds agree with the tower's, pair by pair (pairs missing either
    are left out): n, Pearson's R and its square, and the mean absolute, root
    mean square and mean error of VWP - tower. NaN where undefined.
    """
    x, y = np.asarray(tower, dtype=float), np.asarray(vwp, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    error = y - x
    n = len(error)
    varied = n > 2 and np.ptp(x) > 0 and np.ptp(y) > 0
    r = float(np.corrcoef(x, y)[0, 1]) if varied else np.nan
    return {"n": n, "R": r, "R²": r**2, "MAE": float(np.abs(error).mean()) if n else np.nan,
            "RMSE": float(np.sqrt((error**2).mean())) if n else np.nan, "ME": float(error.mean()) if n else np.nan}


def with_quality(table: pd.DataFrame) -> pd.DataFrame:
    """`load_vwp`'s winds (volumes without any dropped) plus `z` (m above the tower base) and `change`."""
    out = table.assign(change=scan_change(table), z=table["z_msl"] - SITE_ELEVATION)
    return out[out["ws"].notna()].reset_index(drop=True)
