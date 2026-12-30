import dataclasses
import datetime as dt
import io
import struct
import tarfile
import urllib.error
import zipfile

import numpy as np
import pandas as pd
import pytest

from ttu_tower.vwp import config as vwp_config
from ttu_tower.vwp import download, products, store

LINES = [
    "    037     4.4     0.4     NA    265   009   6.9      NA      5.67    0.5      ",
    "    045     3.4    -1.1    -5.7   288   007   7.8    0.1714   16.20    0.5      ",
]


def product(day=16050, seconds=24070, lines=LINES, code=48) -> bytes:
    """A minimal NVW product: text header, message header, description block, table pages."""
    message = bytearray(120)
    struct.pack_into(">h", message, 0, 48)
    struct.pack_into(">4h", message, 28, 3378, code, 2, 32)
    struct.pack_into(">Hi", message, 40, day, seconds)
    pages = ["                    VAD Algorithm Output  12/10/13  06:41", *lines,
             "   ADAPTABLE PARAMETERS - WIND PROFILE", "    100     1.0     1.0     NA    225   003   1.0      NA      5.67    0.5"]
    body = b"".join(b"\x00\x50" + p.ljust(80).encode() for p in pages)
    return b"SDUS34 KLUB 100641\r\r\nNVWLBB\r\r\n" + bytes(message) + body


@pytest.fixture
def cfg(tmp_path):
    return dataclasses.replace(vwp_config.load(), data_dir=tmp_path, start=dt.date(2013, 12, 10),
                               end=dt.date(2013, 12, 12), parallel=2)


def test_parse_reads_header_and_only_the_algorithm_table():
    rows = products.parse(product())
    assert len(rows) == 2
    low, high = rows
    assert low["time"] == pd.Timestamp("2013-12-10 06:41:10", tz="UTC")
    assert low["vcp"] == 32
    assert low["z_msl"] == pytest.approx(1127.76)
    assert low["ws"] == pytest.approx(np.hypot(4.4, 0.4))
    assert low["rms"] == pytest.approx(6.9 * 0.514444, abs=1e-4)
    assert np.isnan(low["w"]) and high["w"] == pytest.approx(-0.057)
    assert high["div"] == pytest.approx(0.1714)


def test_parse_keeps_a_volume_without_winds():
    rows = products.parse(product(lines=[]))
    assert len(rows) == 1 and "z_msl" not in rows[0]


def test_parse_rejects_other_products():
    with pytest.raises(ValueError, match="not 48"):
        products.parse(product(code=19))


def tarball(names) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, data in names:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def test_run_keeps_nvw_skips_present_and_reports_failures(cfg, monkeypatch):
    calls = []

    def urlopen(url, timeout):
        calls.append(url)
        if "20131211" in url:
            raise urllib.error.HTTPError(url, 404, "missing", None, None)
        if "20131212" in url:
            raise OSError("no network")
        return io.BytesIO(tarball([("KLUB_SDUS34_NVWLBB_201312100641", product()), ("KLUB_SDUS54_N0RLBB_201312100641", b"x")]))

    monkeypatch.setattr(download.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(download.time, "sleep", lambda s: None)
    assert download.run(cfg) == [dt.date(2013, 12, 12)]
    with zipfile.ZipFile(download.day_path(cfg, dt.date(2013, 12, 10))) as z:
        assert z.namelist() == ["KLUB_SDUS34_NVWLBB_201312100641"]
    assert not download.day_path(cfg, dt.date(2013, 12, 12)).exists()
    calls.clear()
    download.run(cfg)
    assert not any("20131210" in c for c in calls)


def test_build_then_load_by_time(cfg):
    cfg.raw_dir.mkdir()
    with zipfile.ZipFile(download.day_path(cfg, cfg.start), "w") as z:
        z.writestr("a", product())
        z.writestr("b", product(seconds=25000, lines=[]))
        z.writestr("repeat", product())
        z.writestr("broken", b"junk")
    report = store.build(cfg)
    assert report["products"].tolist() == [4, 0, 0] and report["unreadable"].tolist() == [1, 0, 0]
    assert len(store.load_vwp(cfg=cfg)) == 3
    late = store.load_vwp(start=pd.Timestamp("2013-12-10 00:50", tz="Etc/GMT+6"), cfg=cfg)
    assert len(late) == 1 and late["z_msl"].isna().all()


def test_load_without_a_download(cfg):
    with pytest.raises(FileNotFoundError, match="ttu-vwp-download"):
        store.load_vwp(cfg=cfg)
