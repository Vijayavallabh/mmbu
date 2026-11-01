"""RAR extraction in data_engine.download (EBHI-Seg ships as one RAR5 archive). No RAR writer is available here, so the
fixture is a minimal RAR5 archive assembled from the published format (https://www.rarlab.com/technote.htm): main
header, stored (uncompressed) file headers with header and data CRC32s, end-of-archive header."""
import copy
import struct
import zlib

import pytest

from data_engine import download as DL
from data_engine.guard import ComplianceError
from tests.test_download import _approved
from tests.test_registry import GOOD


def _vint(n: int) -> bytes:
    out = bytearray()
    while True:
        b, n = n & 0x7F, n >> 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def _block(body: bytes, data: bytes = b"") -> bytes:
    head = _vint(len(body)) + body                       # header size, then header type .. last field
    return struct.pack("<I", zlib.crc32(head)) + head + data


def rar5(members) -> bytes:
    """[(name, bytes, or None for a directory)] -> RAR5 archive with stored members, host OS Unix."""
    out = b"Rar!\x1a\x07\x01\x00" + _block(_vint(1) + _vint(0) + _vint(0))         # main archive header
    for name, data in members:
        n, d = name.encode(), data or b""
        body = (_vint(2) + _vint(0x2) + _vint(len(d))                             # file header with a data area
                + _vint((0x1 if data is None else 0) | 0x4) + _vint(len(d))       # flags (directory, CRC32), size
                + _vint(0o40755 if data is None else 0o100644) + struct.pack("<I", zlib.crc32(d))
                + _vint(0) + _vint(1) + _vint(len(n)) + n)                        # stored, host Unix, name
        out += _block(body, d)
    return out + _block(_vint(5) + _vint(0) + _vint(0))                           # end of archive


def test_rar_detected_by_content_and_extracted_with_excludes(tmp_path):
    arc = tmp_path / "38179080"                           # figshare-style name without an extension
    arc.write_bytes(rar5([("EBHI-SEG", None), ("EBHI-SEG/readme.md", b"readme"),
                          ("EBHI-SEG/Normal/image/GT1-1-400-001.png", b"p" * 70000),
                          ("EBHI-SEG/test/x.png", b"test"), ("/EBHI-SEG/rooted.txt", b"r")]))
    assert DL.is_rar(arc)
    assert DL.extract(arc, tmp_path / "ex", exclude=["EBHI-SEG/test/"])
    root = tmp_path / "ex" / "EBHI-SEG"
    assert (root / "readme.md").read_bytes() == b"readme"
    assert (root / "Normal" / "image" / "GT1-1-400-001.png").read_bytes() == b"p" * 70000
    assert (root / "rooted.txt").read_bytes() == b"r" and not (root / "test").exists()
    other = tmp_path / "plain.bin"
    other.write_bytes(b"Rar! is not enough")
    assert not DL.is_rar(other) and not DL.extract(other, tmp_path / "ex2")


def test_rar_path_traversal_refused_before_anything_is_written(tmp_path):
    arc = tmp_path / "evil.rar"
    arc.write_bytes(rar5([("ok.txt", b"fine"), ("../escape.txt", b"x")]))
    with pytest.raises(ComplianceError, match="unsafe path"):
        DL.extract(arc, tmp_path / "dest")
    assert not (tmp_path / "dest").exists() and not (tmp_path / "escape.txt").exists()


def test_downloaded_rar_is_extracted_then_deleted(tmp_path, monkeypatch):
    e = copy.deepcopy(GOOD)
    e["source"]["download"] = [{"method": "http", "ref": "https://example.org/files/38179080", "filename": "EBHI-SEG.rar",
                                "size_gb": 0.001}]
    payload = rar5([("EBHI-SEG/readme.md", b"readme")])
    monkeypatch.setattr(DL, "fetch_http", lambda url, out: (out.parent.mkdir(parents=True, exist_ok=True),
                                                            out.write_bytes(payload)))
    monkeypatch.setattr(DL, "check_budget", lambda gb, root: None)
    log = DL.download_dataset(e["id"], tmp_path, _approved(e), {e["id"]: e})
    assert (tmp_path / e["id"] / "EBHI-SEG" / "readme.md").read_bytes() == b"readme"
    assert log["files"][0]["extracted"] and log["files"][0]["archive_deleted"]
    assert not (tmp_path / e["id"] / "_downloads" / "EBHI-SEG.rar").exists()
