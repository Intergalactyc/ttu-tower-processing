"""One-time download of a radar's NVW products from Google Cloud's public NEXRAD
Level III archive. The archive holds one tarball per radar and UTC day with every
product (~100 MB); it is streamed, and only the NVW products are kept, as one zip per day.
"""
import datetime as dt
import os
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from ttu_tower.vwp.config import VWPConfig

URL = ("https://storage.googleapis.com/gcp-public-data-nexrad-l3/{d:%Y/%m/%d}/{site}/"
       "NWS_NEXRAD_NXL3_{site}_{d:%Y%m%d}000000_{d:%Y%m%d}235959.tar.gz")
ATTEMPTS = 3


def days(cfg: VWPConfig) -> list[dt.date]:
    return [cfg.start + dt.timedelta(days=i) for i in range((cfg.end - cfg.start).days + 1)]


def day_path(cfg: VWPConfig, day: dt.date) -> Path:
    return cfg.raw_dir / f"{cfg.site}_{day:%Y%m%d}.zip"


def fetch_day(cfg: VWPConfig, day: dt.date) -> int | None:
    """Keep one day's NVW products; their number, or None if the archive has nothing for the day."""
    target = day_path(cfg, day)
    tmp = target.with_name(target.name + ".part")
    n = 0
    try:
        with (urllib.request.urlopen(URL.format(d=day, site=cfg.site), timeout=120) as response,
              tarfile.open(fileobj=response, mode="r|gz") as tar,
              zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as out):
            for member in tar:
                if member.isfile() and f"NVW{cfg.site[1:]}" in member.name:
                    out.writestr(Path(member.name).name, tar.extractfile(member).read())
                    n += 1
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise
    os.replace(tmp, target)
    return n


def _fetch_retrying(cfg: VWPConfig, day: dt.date) -> int | None:
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return fetch_day(cfg, day)
        except (OSError, tarfile.TarError, EOFError):
            if attempt == ATTEMPTS:
                raise
            time.sleep(5 * attempt)


def run(cfg: VWPConfig) -> list[dt.date]:
    """Fetch every day not already on disk; return the days that failed."""
    todo = [d for d in days(cfg) if not day_path(cfg, d).exists()]
    print(f"{len(days(cfg)) - len(todo)} of {len(days(cfg))} days present; fetching {len(todo)}", flush=True)
    cfg.raw_dir.mkdir(parents=True, exist_ok=True)
    failed = []
    with ThreadPoolExecutor(max(1, cfg.parallel)) as pool:
        futures = {pool.submit(_fetch_retrying, cfg, d): d for d in todo}
        for i, future in enumerate(as_completed(futures), 1):
            day = futures[future]
            try:
                n = future.result()
                print(f"[{i}/{len(todo)}] {day}  {'not in the archive' if n is None else f'{n} profiles'}", flush=True)
            except Exception as e:
                failed.append(day)
                print(f"[{i}/{len(todo)}] {day}  FAILED: {e!r}", flush=True)
    return sorted(failed)
