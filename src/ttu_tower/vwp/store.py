"""The downloaded products as one table: built once, then read by time."""
import os
import struct
import zipfile

import pandas as pd

from ttu_tower.vwp import config as vwp_config
from ttu_tower.vwp import products
from ttu_tower.vwp.config import VWPConfig
from ttu_tower.vwp.download import day_path, days


def build(cfg: VWPConfig) -> pd.DataFrame:
    """Parse every stored product into `vwp.parquet`; returns the per-day report (`days.csv`)."""
    rows, report = [], []
    for day in days(cfg):
        path = day_path(cfg, day)
        n = bad = 0
        if path.exists():
            with zipfile.ZipFile(path) as z:
                for name in z.namelist():
                    n += 1
                    try:
                        rows += products.parse(z.read(name))
                    except (ValueError, struct.error):
                        bad += 1
        report.append({"day": day, "stored": path.exists(), "products": n, "unreadable": bad})
    table = pd.DataFrame(rows, columns=products.COLUMNS).drop_duplicates(["time", "z_msl"])
    table = table.sort_values(["time", "z_msl"], ignore_index=True)
    tmp = cfg.table_path.with_suffix(".parquet.tmp")
    table.to_parquet(tmp, index=False)
    os.replace(tmp, cfg.table_path)
    report = pd.DataFrame(report)
    report.to_csv(cfg.days_path, index=False)
    return report


def load_vwp(start: pd.Timestamp | None = None, end: pd.Timestamp | None = None,
             cfg: VWPConfig | None = None) -> pd.DataFrame:
    """Winds from volumes starting in [start, end] (tz-aware; default: all), one row
    per volume and level (`products.parse`). A volume without winds has one row, without a level.
    """
    cfg = cfg or vwp_config.load()
    if not cfg.table_path.exists():
        raise FileNotFoundError(f"{cfg.table_path} doesn't exist; run ttu-vwp-download first")
    filters = [("time", op, t.tz_convert("UTC")) for op, t in ((">=", start), ("<=", end)) if t is not None]
    return pd.read_parquet(cfg.table_path, filters=filters or None)
