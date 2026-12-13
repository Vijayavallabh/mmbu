"""data_engine.download --local with fetch_config <group>.extract.split_zip: one zip published as byte-split volumes
(7-Zip's name.zip.001, .002, ...). The parts are checked against their declared bytes and md5 / sha256, never opened on
their own, read in order as one archive through SplitReader (no joined copy is written), listed before any extraction,
extracted under the group's rules only after the member review, and the extraction is recorded with the parts' sha256."""
import hashlib
import io
import json
import random
import zipfile

import pytest

from data_engine import download as DL
from data_engine.registry.ledger import row_for
from tests.test_download import _approved
from tests.test_download_local import GROUP, _cfg, _entry, _members

ARCHIVE = "Data-v1.zip"


def _split_zip(drop, members: dict, cuts, compress=zipfile.ZIP_STORED):
    """Write a zip of `members` and cut its bytes at `cuts` (a list, or a function of the zip's size giving one) into
    ARCHIVE.001, .002, ...; returns (zip bytes, part specs)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compress) as z:
        for name, data in members.items():
            z.writestr(name, data)
    raw = buf.getvalue()
    drop.mkdir(parents=True, exist_ok=True)
    bounds = [0, *(cuts(len(raw)) if callable(cuts) else cuts), len(raw)]
    parts = []
    for i in range(len(bounds) - 1):
        chunk = raw[bounds[i]:bounds[i + 1]]
        name = f"{ARCHIVE}.{i + 1:03d}"
        (drop / name).write_bytes(chunk)
        parts.append({"name": name, "bytes": len(chunk), "md5": hashlib.md5(chunk).hexdigest()})
    return raw, parts


def _members_of_release():
    rng = random.Random(7)
    return {"Plasmodium/train/images/s001_01.jpg": bytes(rng.randrange(256) for _ in range(3000)),
            "Plasmodium/train/labels/s001_01.txt": b"1 0.5 0.5 0.1 0.1\n",
            "Plasmodium/val/images/s400_01.jpg": bytes(rng.randrange(256) for _ in range(2000)),
            "Plasmodium/test/images/t001_01.jpg": bytes(rng.randrange(256) for _ in range(2000)),
            "Plasmodium/data.yaml": b"names: [a, b]\n"}


def test_split_reader_is_the_joined_file(tmp_path):
    rng = random.Random(3)
    data = bytes(rng.randrange(256) for _ in range(10_000))
    cuts = [0, 1, 4096, 4097, 9000, 10_000]
    paths = []
    for i in range(len(cuts) - 1):
        p = tmp_path / f"x.{i:03d}"
        p.write_bytes(data[cuts[i]:cuts[i + 1]])
        paths.append(p)
    with DL.SplitReader(paths) as fh:
        assert fh.seek(0, io.SEEK_END) == len(data) and fh.tell() == len(data) and fh.read(10) == b""
        for _ in range(300):
            off, n = rng.randrange(len(data) + 5), rng.randrange(1, 6000)
            fh.seek(off)
            assert fh.read(n) == data[off:off + n]
        fh.seek(-22, io.SEEK_END)
        assert fh.read() == data[-22:]
        fh.seek(5000)
        fh.seek(-1000, io.SEEK_CUR)
        assert fh.tell() == 4000 and fh.read(200) == data[4000:4200]
        with pytest.raises(OSError):
            fh.seek(-1)


@pytest.mark.parametrize("compress", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_split_zip_listed_then_extracted_after_review_without_a_joined_copy(tmp_path, monkeypatch, compress):
    monkeypatch.setattr(DL, "check_budget", lambda gb, root: None)
    drop = tmp_path / GROUP / "_downloads"
    members = _members_of_release()
    raw, parts = _split_zip(drop, members, [1500, 5000], compress)
    assert len(parts) == 3 and parts[0]["bytes"] == 1500                       # cuts inside member data
    e = _entry([{"method": "manual", "ref": "https://example.org/record"}])
    entries, ledger = {e["id"]: e}, _approved(e)
    cfg = _cfg(exclude=["*test*", "*/val/*"], split_zip={"archive": ARCHIVE, "parts": parts})
    log = DL.ingest_local(e["id"], tmp_path, ledger, entries, cfg)
    by = {f["file"]: f for f in log["files"]}
    assert set(by) == {p["name"] for p in parts} | {ARCHIVE}
    for p in parts:
        part = (drop / p["name"]).read_bytes()
        f = by[p["name"]]
        assert f["md5"] == p["md5"] and f["sha256"] == hashlib.sha256(part).hexdigest() and f["bytes"] == p["bytes"]
        assert f["split_part_of"] == ARCHIVE and f["checked"] == ["bytes", "md5"] and "archive" not in f
    arc = by[ARCHIVE]
    assert arc["archive"] == "zip" and arc["bytes"] == len(raw) and arc["members"] == 5 and arc["members_passing"] == 3
    assert arc["parts_sha256"] == [by[p["name"]]["sha256"] for p in parts]
    rows = sorted(_members(drop / f"{ARCHIVE}.members.txt"))
    assert [r[0] for r in rows] == ["keep", "keep", "keep", "skip", "skip"]
    assert {r[2] for r in rows if r[0] == "skip"} == {"Plasmodium/test/images/t001_01.jpg",
                                                      "Plasmodium/val/images/s400_01.jpg"}
    assert not (tmp_path / GROUP / "Plasmodium").exists() and not log["flags"]    # nothing before the review
    assert any("manual_reviewed: true" in h for h in log["human_actions"])
    assert sorted(p.name for p in drop.iterdir()) == sorted([".manual_index.json", f"{ARCHIVE}.members.txt",
                                                             *(p["name"] for p in parts)])   # no joined copy anywhere
    assert sorted(p.name for p in (tmp_path / GROUP).iterdir()) == ["_downloads", "download_log.jsonl"]

    cfg[GROUP]["extract"]["manual_reviewed"] = True
    log = DL.ingest_local(e["id"], tmp_path, ledger, entries, cfg)
    out = tmp_path / GROUP / "Plasmodium"
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()) == [
        "data.yaml", "train/images/s001_01.jpg", "train/labels/s001_01.txt"]
    assert (out / "train/images/s001_01.jpg").read_bytes() == members["Plasmodium/train/images/s001_01.jpg"]
    arc = [f for f in log["files"] if f["file"] == ARCHIVE][0]
    assert arc["extracted"] and arc["written"] == 3 and arc["parts_kept"] and not log["flags"]
    assert all((drop / p["name"]).exists() for p in parts) and not (drop / ARCHIVE).exists()
    done = json.loads((drop / f"{ARCHIVE}.done").read_text())
    assert done["parts_sha256"] == arc["parts_sha256"] and done["written"] == 3

    (out / "data.yaml").unlink()                                               # rerun: the marker stops re-extraction
    log = DL.ingest_local(e["id"], tmp_path, ledger, entries, cfg)
    assert not (out / "data.yaml").exists() and [f for f in log["files"] if f["file"] == ARCHIVE][0]["extracted"]
    cfg[GROUP]["extract"]["exclude"] = ["*test*", "*/val/*", "*.yaml"]          # rules changed after the extraction
    log = DL.ingest_local(e["id"], tmp_path, ledger, entries, cfg)
    assert any("rules changed" in fl for fl in log["flags"]) and not (out / "data.yaml").exists()


def test_zip64_central_directory_cut_across_parts(tmp_path, monkeypatch):
    """More than 65,535 members: a ZIP64 end record; the cuts fall inside the central directory and its end records."""
    monkeypatch.setattr(DL, "check_budget", lambda gb, root: None)
    drop = tmp_path / GROUP / "_downloads"
    members = {f"set/{'test' if i % 10 == 0 else 'train'}/images/i{i:05d}.jpg": b"j" for i in range(66_000)}
    raw, parts = _split_zip(drop, members, lambda size: [size // 3, size - 3_000_000, size - 60])
    assert raw[-98:-94] == b"PK\x06\x06" and len(parts) == 4                     # ZIP64 end of central directory
    assert raw.rfind(b"PK\x01\x02", 0, len(raw) - 3_000_000) > len(raw) // 3       # a cut inside the central directory
    e = _entry([{"method": "manual", "ref": "https://example.org/record"}])
    cfg = _cfg(exclude=["*test*"], split_zip={"archive": ARCHIVE, "parts": parts})
    log = DL.ingest_local(e["id"], tmp_path, _approved(e), {e["id"]: e}, cfg)
    arc = [f for f in log["files"] if f["file"] == ARCHIVE][0]
    assert arc["members"] == 66_000 and arc["members_passing"] == 59_400 and not log["flags"]
    cfg[GROUP]["extract"]["manual_reviewed"] = True
    log = DL.ingest_local(e["id"], tmp_path, _approved(e), {e["id"]: e}, cfg)
    assert [f for f in log["files"] if f["file"] == ARCHIVE][0]["written"] == 59_400
    assert sum(1 for _ in (tmp_path / GROUP / "set" / "train" / "images").iterdir()) == 59_400
    assert not (tmp_path / GROUP / "set" / "test").exists()


def test_a_bad_or_missing_part_stops_the_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(DL, "check_budget", lambda gb, root: None)
    drop = tmp_path / GROUP / "_downloads"
    _, parts = _split_zip(drop, _members_of_release(), [2000, 6000])
    e = _entry([{"method": "manual", "ref": "https://example.org/record"}])
    entries, ledger = {e["id"]: e}, _approved(e)
    bad = [dict(p) for p in parts]
    bad[1]["md5"] = "0" * 32
    log = DL.ingest_local(e["id"], tmp_path, ledger, entries,
                          _cfg(manual_reviewed=True, split_zip={"archive": ARCHIVE, "parts": bad}))
    assert any(f"{ARCHIVE}.002" in fl and "md5" in fl for fl in log["flags"])
    assert ARCHIVE not in {f["file"] for f in log["files"]} and not (drop / f"{ARCHIVE}.members.txt").exists()
    assert not (tmp_path / GROUP / "Plasmodium").exists()

    (drop / f"{ARCHIVE}.003").unlink()
    log = DL.ingest_local(e["id"], tmp_path, ledger, entries,
                          _cfg(manual_reviewed=True, split_zip={"archive": ARCHIVE, "parts": parts}))
    assert any(d.startswith(f"{ARCHIVE}: 1 of its 3 parts not in _downloads yet") for d in log["deferred"])
    assert not (tmp_path / GROUP / "Plasmodium").exists() and not log["flags"]


def test_parts_that_are_not_one_zip_are_flagged(tmp_path, monkeypatch):
    monkeypatch.setattr(DL, "check_budget", lambda gb, root: None)
    drop = tmp_path / GROUP / "_downloads"
    raw, parts = _split_zip(drop, _members_of_release(), [3000])
    (drop / f"{ARCHIVE}.001").write_bytes(raw[3000:])                           # the volumes in the wrong order
    (drop / f"{ARCHIVE}.002").write_bytes(raw[:3000])
    swapped = [{"name": f"{ARCHIVE}.001", "bytes": len(raw) - 3000, "md5": hashlib.md5(raw[3000:]).hexdigest()},
               {"name": f"{ARCHIVE}.002", "bytes": 3000, "md5": hashlib.md5(raw[:3000]).hexdigest()}]
    e = _entry([{"method": "manual", "ref": "https://example.org/record"}])
    log = DL.ingest_local(e["id"], tmp_path, _approved(e), {e["id"]: e},
                          _cfg(manual_reviewed=True, split_zip={"archive": ARCHIVE, "parts": swapped}))
    assert any("not a zip archive" in fl for fl in log["flags"]) and not (tmp_path / GROUP / "Plasmodium").exists()


def test_split_zip_block_is_validated():
    good = {"archive": "a.zip", "parts": [{"name": "a.zip.001", "bytes": 5, "md5": "a" * 32},
                                         {"name": "a.zip.002", "bytes": 3, "sha256": "b" * 64}]}
    got = DL.split_zip_cfg({"split_zip": good})
    assert got["names"] == ["a.zip.001", "a.zip.002"] and got["parts"][1] == {"name": "a.zip.002", "bytes": 3,
                                                                              "md5": None, "sha256": "b" * 64}
    assert DL.split_zip_cfg({}) is None
    for broken in ({**good, "parts": good["parts"][:1]},
                   {**good, "archive": "../a.zip"},
                   {**good, "parts": [{"name": "x/a.zip.001", "bytes": 5, "md5": "a" * 32}, good["parts"][1]]},
                   {**good, "parts": [{"name": "a.zip.001", "bytes": 5}, good["parts"][1]]},
                   {**good, "parts": [{"name": "a.zip.001", "bytes": 5, "md5": "xyz"}, good["parts"][1]]},
                   {**good, "parts": [good["parts"][0], good["parts"][0]]}):
        with pytest.raises(ValueError):
            DL.split_zip_cfg({"split_zip": broken})


def test_approval_still_required(tmp_path):
    e = _entry([{"method": "manual", "ref": "https://example.org/record"}])
    with pytest.raises(Exception, match="human must approve"):
        DL.ingest_local(e["id"], tmp_path, {e["id"]: row_for(e)}, {e["id"]: e},
                        _cfg(split_zip={"archive": "a.zip", "parts": [{"name": "a.zip.001", "bytes": 1, "md5": "a" * 32},
                                                                      {"name": "a.zip.002", "bytes": 1, "md5": "b" * 32}]}))
