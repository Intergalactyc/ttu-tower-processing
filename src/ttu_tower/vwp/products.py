"""Reading one NVW product (NEXRAD Level III, message code 48)."""
import re
import struct

import numpy as np
import pandas as pd

FT = 0.3048
KT = 1852 / 3600
NMI = 1.852  # km
_TABLE = ["alt_100ft", "u", "v", "w_cms", "wd", "ws_kt", "rms_kt", "div", "srng_nm", "elev"]
COLUMNS = ["time", "z_msl", "u", "v", "ws", "wd", "rms", "w", "div", "range_km", "elev", "vcp", "radar_z_msl"]


def parse(raw: bytes) -> list[dict]:
    """The newest profile in the product, from its "VAD Algorithm Output" table:
    one row per level, or a single row without a level if no wind was reported.

    `rms` is the misfit of the VAD's sine fit (m/s). Heights are MSL, rounded
    to 100 ft in the product. `w` (m/s) and `div` (1e-3 1/s) are present only at
    the levels analysed at the standard slant range.
    """
    start = raw.index(b"\x00\x30", raw.index(b"NVW"))
    radar_ft, code, _, vcp = struct.unpack_from(">4h", raw, start + 28)
    day, seconds = struct.unpack_from(">Hi", raw, start + 40)
    if code != 48:
        raise ValueError(f"product code {code}, not 48")
    volume = {"time": pd.Timestamp("1970-01-01", tz="UTC") + pd.Timedelta(days=day - 1, seconds=seconds),
              "vcp": vcp, "radar_z_msl": radar_ft * FT}
    rows = []
    in_table = False
    for line in re.findall(rb"\x00\x50([\x20-\x7e]{80})", raw):  # 80-character lines, each with its length
        text = line.decode("ascii")
        if "VAD Algorithm Output" in text:
            in_table = True
        elif "ADAPTABLE PARAMETERS" in text:
            in_table = False
        parts = text.split()
        if not in_table or len(parts) != len(_TABLE) or not parts[0].isdigit():
            continue
        r = {k: np.nan if p == "NA" else float(p) for k, p in zip(_TABLE, parts)}
        rows.append({**volume, "z_msl": r["alt_100ft"] * 100 * FT, "u": r["u"], "v": r["v"],
                     "ws": float(np.hypot(r["u"], r["v"])), "wd": r["wd"], "rms": r["rms_kt"] * KT,
                     "w": r["w_cms"] / 100, "div": r["div"], "range_km": r["srng_nm"] * NMI, "elev": r["elev"]})
    return rows or [volume]
