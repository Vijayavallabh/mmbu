"""data_engine.download: truncated streamed zips (fetch_config <group>.extract.truncated_zip), e.g. OSF's on-the-fly
project zip whose download stopped early: no central directory, data descriptors after each member. The local-header
walk lists the complete members (CRC-checked) and the cut one, --local lists them before any extraction, extracts only
the complete members the rules keep after the review, never writes the cut member, and refuses corrupt or unsafe
members before anything is written."""
import io
import random
import struct
import zipfile

import pytest

from data_engine import download as DL
from data_engine.guard import ComplianceError
from tests.test_download import _approved
from tests.test_download_local import GROUP, _entry, _members


class _Unseekable(io.RawIOBase):
    """A write-only stream: zipfile then writes a data descriptor after every member, as streaming zip servers do."""

    def __init__(self):
        self.buf = bytearray()

    def writable(self):
        return True

    def write(self, b):
        self.buf += b
        return len(b)


_RNG = random.Random(0)
MEMBERS = {"README.txt": b"readme " * 20, "images/": None, "images/a.png": bytes(range(256)) * 40,
           "images/test_b.png": b"held out " * 300, "images/c.png": _RNG.randbytes(8000),   # incompressible: a cut lands in it
           "segmentations/c.json": _RNG.randbytes(1800)}


def _stream_zip(members=MEMBERS, method=zipfile.ZIP_DEFLATED) -> bytes:
    s = _Unseekable()
    with zipfile.ZipFile(s, "w", compression=method) as z:
        for name, data in members.items():
            if data is None:
                z.writestr(zipfile.ZipInfo(name), b"")
            else:
                z.writestr(name, data)
    return bytes(s.buf)


def _offsets(blob: bytes) -> dict[str, int]:
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        return {i.filename: i.header_offset for i in z.infolist()}


def _cut_inside(blob: bytes, member: str, into: int = 40) -> bytes:
    """The bytes up to `into` bytes past the start of `member`'s data: that member is cut, the central directory gone."""
    off = _offsets(blob)[member]
    nlen, xlen = struct.unpack("<HH", blob[off + 26:off + 30])
    return blob[:off + 30 + nlen + xlen + into]


def test_streamed_zip_has_data_descriptors():
    blob = _stream_zip()
    flags = struct.unpack("<H", blob[6:8])[0]
    assert blob[:4] == DL.ZIP_LOCAL_HEADER and flags & 0x08


def test_walk_lists_complete_members_and_reports_the_cut_one(tmp_path):
    blob = _stream_zip()
    p = tmp_path / "x-osfstorage-archive.zip"
    p.write_bytes(_cut_inside(blob, "images/c.png"))
    assert DL.is_zip_stream(p) and not zipfile.is_zipfile(p)
    assert DL.archive_kind(p) is None and DL.archive_kind(p, stream_ok=True) == "zipstream"
    w = DL.zipstream_walk(p)
    assert [(n, s) for n, s, _ in w["members"]] == [("README.txt", 140), ("images/", 0), ("images/a.png", 10240),
                                                     ("images/test_b.png", 2700)]
    assert w["members"][1][2] is True and w["end"] == "cut"
    assert w["cut"] == {"name": "images/c.png", "offset": _offsets(blob)["images/c.png"]}
    full = tmp_path / "full.zip"                                       # a complete zip stays a plain 'zip'
    full.write_bytes(blob)
    assert DL.archive_kind(full, stream_ok=True) == "zip" and not DL.is_zip_stream(full)
    whole = DL.zipstream_walk(full)                                   # the walk also reads complete streamed zips
    assert whole["end"] == "central directory" and whole["cut"] is None and len(whole["members"]) == 6


def test_cut_inside_the_data_descriptor_or_header(tmp_path):
    blob = _stream_zip()
    off = _offsets(blob)
    p = tmp_path / "a.zip"
    p.write_bytes(blob[:off["images/c.png"] - 6])                     # the descriptor of images/test_b.png is cut
    w = DL.zipstream_walk(p)
    assert w["cut"]["name"] == "images/test_b.png" and len(w["members"]) == 3
    p.write_bytes(blob[:off["images/c.png"] + 12])                    # the local header of images/c.png is cut
    w = DL.zipstream_walk(p)
    assert w["cut"] == {"name": None, "offset": off["images/c.png"]} and len(w["members"]) == 4


def test_corrupt_unsafe_and_unsupported_members_are_refused(tmp_path):
    blob = bytearray(_stream_zip())
    off = _offsets(bytes(blob))["images/a.png"]
    blob[off + 30 + len("images/a.png") + 20] ^= 0xFF                 # damage the deflate data of images/a.png
    p = tmp_path / "bad.zip"
    p.write_bytes(bytes(blob))
    with pytest.raises(ComplianceError, match="images/a.png"):
        DL.zipstream_walk(p)
    p.write_bytes(_stream_zip({"../evil.txt": b"x" * 50, "ok.txt": b"y"}))
    with pytest.raises(ComplianceError, match="unsafe path"):
        DL.zipstream_walk(p)
    p.write_bytes(_stream_zip({"a.txt": b"x" * 50}, method=zipfile.ZIP_STORED))   # stored + data descriptor: no end marker
    with pytest.raises(ComplianceError, match="unsupported member"):
        DL.zipstream_walk(p)
    p.write_bytes(b"PK\x03\x04" + b"\x00" * 26 + b"junk")               # a header claiming an empty name
    with pytest.raises(ComplianceError):
        DL.zipstream_walk(p)


def test_crc_mismatch_in_the_descriptor_is_refused_and_nothing_is_left(tmp_path):
    blob = bytearray(_stream_zip())
    nxt = _offsets(bytes(blob))["images/test_b.png"]
    dd = nxt - 16                                                     # the data descriptor of images/a.png (with signature)
    assert bytes(blob[dd:dd + 4]) == DL.ZIP_DATA_DESCRIPTOR
    blob[dd + 4] ^= 0x01                                              # its CRC-32
    p = tmp_path / "crc.zip"
    p.write_bytes(bytes(blob))
    out = tmp_path / "out"
    with pytest.raises(ComplianceError, match="CRC-32"):
        DL.zipstream_walk(p, out, lambda name, is_dir: True)
    assert (out / "README.txt").exists() and not list(out.rglob("*.part")) and not (out / "images" / "a.png").exists()


def test_local_lists_first_then_extracts_complete_kept_members_only(tmp_path, monkeypatch):
    monkeypatch.setattr(DL, "check_budget", lambda gb, root: None)
    e = _entry([{"method": "manual", "ref": "https://example.org/x/", "filename": "x-osfstorage-archive.zip",
                 "size_gb": 0.001}])
    entries, ledger = {e["id"]: e}, _approved(e)
    drop = tmp_path / GROUP / "_downloads"
    drop.mkdir(parents=True)
    arc = drop / "x-osfstorage-archive.zip"
    arc.write_bytes(_cut_inside(_stream_zip(), "segmentations/c.json"))
    cfg = {GROUP: {"extract": {"manual_reviewed": False, "exclude": ["*test_*"]}}}
    log = DL.ingest_local(e["id"], tmp_path, ledger, entries, cfg)     # without truncated_zip: not an archive
    assert log["files"][0]["archive"] is False and not (drop / "x-osfstorage-archive.zip.members.txt").exists()

    cfg[GROUP]["extract"]["truncated_zip"] = True
    log = DL.ingest_local(e["id"], tmp_path, ledger, entries, cfg)
    f = log["files"][0]
    assert f["archive"] == "zipstream" and f["stream_end"] == "cut" and f["cut_member"]["name"] == "segmentations/c.json"
    lst = drop / "x-osfstorage-archive.zip.members.txt"
    assert sorted(_members(lst)) == [["keep", "10240", "images/a.png"], ["keep", "140", "README.txt"],
                                     ["keep", "8000", "images/c.png"], ["skip", "2700", "images/test_b.png"]]
    assert "ends inside member 'segmentations/c.json'" in lst.read_text().splitlines()[0]
    assert not (tmp_path / GROUP / "images").exists() and any("manual_reviewed" in h for h in log["human_actions"])

    cfg[GROUP]["extract"]["manual_reviewed"] = True
    log = DL.ingest_local(e["id"], tmp_path, ledger, entries, cfg)
    f = log["files"][0]
    assert f["extracted"] and f["written"] == 3 and not log["flags"]
    base = tmp_path / GROUP
    assert (base / "images" / "a.png").read_bytes() == MEMBERS["images/a.png"]
    assert (base / "README.txt").read_bytes() == MEMBERS["README.txt"]
    assert not (base / "images" / "test_b.png").exists() and not (base / "segmentations").exists()
    assert not list(base.rglob("*.part")) and arc.exists() and (drop / "x-osfstorage-archive.zip.done").exists()
    log = DL.ingest_local(e["id"], tmp_path, ledger, entries, cfg)     # the marker stops a second extraction
    assert log["files"][0]["extracted"] and not log["flags"]


def test_rules_hash_of_groups_without_truncated_zip_is_unchanged(tmp_path, monkeypatch):
    """A group's .done marker stores its rules hash; adding the truncated_zip key must not change other groups' hashes."""
    monkeypatch.setattr(DL, "check_budget", lambda gb, root: None)
    e = _entry()
    entries, ledger = {e["id"]: e}, _approved(e)
    drop = tmp_path / GROUP / "_downloads"
    drop.mkdir(parents=True)
    with zipfile.ZipFile(drop / "data.zip", "w") as z:
        z.writestr("set/a.png", b"a")
    cfg = {GROUP: {"extract": {"manual_reviewed": True, "exclude": ["*/test/*"]}}}
    DL.ingest_local(e["id"], tmp_path, ledger, entries, cfg)
    import hashlib
    import json
    rules = {"exclude": ["*/test/*"], "include_from": None, "into": None, "into_stem": None, "include_sha1": None}
    want = hashlib.sha1(json.dumps(rules, sort_keys=True, default=str).encode()).hexdigest()[:12]
    assert json.loads((drop / "data.zip.done").read_text())["rules"] == want
