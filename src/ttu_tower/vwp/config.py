"""`vwp.toml` -> a frozen dataclass. Separate from the tower run config."""
import datetime as dt
import tomllib
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parents[3] / "configs" / "vwp.toml"

_KEYS = {"paths": {"data_dir"}, "radar": {"site"}, "period": {"start", "end"}, "download": {"parallel"}}


class VWPConfigError(ValueError):
    pass


@dataclass(frozen=True)
class VWPConfig:
    data_dir: Path
    site: str
    start: dt.date
    end: dt.date
    parallel: int

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def table_path(self) -> Path:
        return self.data_dir / "vwp.parquet"

    @property
    def days_path(self) -> Path:
        return self.data_dir / "days.csv"


def load(path=DEFAULT_PATH) -> VWPConfig:
    with open(path, "rb") as f:
        d = tomllib.load(f)
    for section in d.keys() | _KEYS.keys():
        if section not in _KEYS:
            raise VWPConfigError(f"{section}: unknown section")
        if section not in d:
            raise VWPConfigError(f"{section}: missing")
        for key in d[section].keys() ^ _KEYS[section]:
            raise VWPConfigError(f"{section}.{key}: {'unknown key' if key in d[section] else 'missing'}")
    start, end = (dt.date.fromisoformat(d["period"][k]) for k in ("start", "end"))
    if end < start:
        raise VWPConfigError("period.end: before period.start")
    return VWPConfig(Path(d["paths"]["data_dir"]), d["radar"]["site"], start, end, int(d["download"]["parallel"]))
