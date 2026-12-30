"""Multi-boom quantities (`pairs`): the bulk Richardson number for every boom
pair, and veer relative to a reference boom; and the surface-based bulk
Richardson number at each boom (`boom_final`). All read already-filtered
`variant="none"` values, so a filtered boom's NaN propagates automatically.
"""
import itertools

import numpy as np
import pandas as pd

from ttu_tower.constants import HEIGHTS, SITE_ELEVATION, SITE_LATITUDE
from ttu_tower.math.polar import series_signed_angular_distance
from ttu_tower.physics.earth import local_gravity
from ttu_tower.physics.richardson import bulk_richardson_number

_PAIRS_COLUMNS = ["slot", "boom", "boom2", "variant", "variable", "value"]
_BOOM_COLUMNS = ["slot", "boom", "variant", "variable", "stat", "value"]
SURFACE_BOOM = 1  # surface_rib's reference for θv


def _wide_none(boom_final: pd.DataFrame, variable: str, stat: str | None = None) -> pd.DataFrame:
    """slot x boom, for a `variant="none"` value (mean-stat `means` rows
    need `stat`; `slow` rows, with no `stat` column, pass `stat=None`).
    """
    mask = (boom_final["variant"] == "none") & (boom_final["variable"] == variable)
    mask &= boom_final["stat"].isna() if stat is None else boom_final["stat"] == stat
    series = boom_final[mask].set_index(["slot", "boom"])["value"]
    return series.unstack("boom")


def multiboom(boom_final: pd.DataFrame, booms: list[int], veer_reference_boom: int) -> pd.DataFrame:
    booms_sorted = sorted(booms)
    ue = _wide_none(boom_final, "ue", "mean").reindex(columns=booms_sorted)
    vn = _wide_none(boom_final, "vn", "mean").reindex(columns=booms_sorted)
    vpt = _wide_none(boom_final, "vpt").reindex(columns=booms_sorted)
    wd = _wide_none(boom_final, "wd", "mean").reindex(columns=booms_sorted)

    slots = ue.index.union(vn.index).union(vpt.index).union(wd.index)
    ue, vn, vpt, wd = (df.reindex(slots) for df in (ue, vn, vpt, wd))

    rows = []
    for b1, b2 in itertools.combinations(booms_sorted, 2):
        gravity = local_gravity(SITE_LATITUDE, SITE_ELEVATION + (HEIGHTS[b1] + HEIGHTS[b2]) / 2)
        rib = bulk_richardson_number(
            vpt[b1].to_numpy(), vpt[b2].to_numpy(), HEIGHTS[b1], HEIGHTS[b2],
            ue[b1].to_numpy(), ue[b2].to_numpy(), vn[b1].to_numpy(), vn[b2].to_numpy(),
            components=True, gravity=gravity,
        )
        for slot, rib_v in zip(slots, rib):
            rows.append((slot, b1, b2, "rib", float(rib_v)))

    # boom == boom2 for the reference boom's own row is deliberate: veer uses
    # boom2 as the reference, not as a pair partner, unlike rib's
    # boom < boom2 pairing. Every row (including the reference's own) goes
    # through the same call, so a filtered reference boom gives NaN veer
    # everywhere rather than a hardcoded 0.
    reference = wd[veer_reference_boom].to_numpy()
    for boom in booms_sorted:
        veer = series_signed_angular_distance(wd[boom].to_numpy(), reference)
        for slot, v in zip(slots, veer):
            rows.append((slot, boom, veer_reference_boom, "veer", float(v)))

    df = pd.DataFrame(rows, columns=["slot", "boom", "boom2", "variable", "value"])
    df["variant"] = "none"
    return df[_PAIRS_COLUMNS]


def surface_rib(boom_final: pd.DataFrame, booms: list[int]) -> pd.DataFrame:
    """`boom_final`-shaped `ribs` rows (stat null): at boom b,
    (g/θv) z_b (θv_b - θv_1) / U_b², θv the mean of the two booms' and U_b the
    vector-mean speed: a bulk Richardson number from the ground, where the wind
    is 0, with boom 1's θv as the surface's. Undefined at boom 1, whose rows are NaN.
    """
    booms_sorted = sorted(booms)
    ue, vn = (_wide_none(boom_final, v, "mean") for v in ("ue", "vn"))
    vpt = _wide_none(boom_final, "vpt")
    slots = ue.index.union(vn.index).union(vpt.index).rename("slot")
    ue, vn, vpt = (df.reindex(index=slots, columns=sorted({SURFACE_BOOM, *booms_sorted})) for df in (ue, vn, vpt))

    surface = vpt[SURFACE_BOOM].to_numpy(dtype=float)
    frames = []
    for boom in booms_sorted:
        if boom == SURFACE_BOOM:
            value = np.full(len(slots), np.nan)
        else:
            value = bulk_richardson_number(
                surface, vpt[boom].to_numpy(dtype=float), 0.0, HEIGHTS[boom],
                0.0, ue[boom].to_numpy(dtype=float), 0.0, vn[boom].to_numpy(dtype=float),
                components=True, gravity=local_gravity(SITE_LATITUDE, SITE_ELEVATION + HEIGHTS[boom]),
            )
        frames.append(pd.DataFrame({"slot": slots, "boom": boom, "value": value}))
    df = pd.concat(frames, ignore_index=True)
    df["variant"], df["variable"], df["stat"] = "none", "ribs", None
    return df[_BOOM_COLUMNS]
