"""data_engine.download --local (manual drops in raw/<group>/_downloads/) and the hf allow-list route, on synthetic
archives: approval gate, member list before any extraction, extraction only after manual_reviewed, archives kept,
declared bytes/md5 checks, excluded loose files never read, tar/rar listing, include lists, and hf.allow_from."""
import copy
import hashlib
import io
import json
import tarfile
import zipfile

import pytest

from data_engine import download as DL
from data_engine.guard import ComplianceError
from data_engine.registry.ledger import row_for
from tests.test_download import _approved
from tests.test_download_rar import rar5
from tests.test_registry import GOOD

GROUP = "manualset"


def _entry(refs=None, eid="manual_entry"):
    e = copy.deepcopy(GOOD)
    e["id"] = eid
    e["source"]["download_group"] = GROUP
    e["source"]["download"] = refs or [{"method": "registration", "ref": "https://example.org/portal",
                                        "filename": "data.zip", "size_gb": 0.001}]
    return e


def _zip(path, members):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)
    return path


def _cfg(**extract):
    return {GROUP: {"extract": {"manual_reviewed": False, **extract}}}


def _members(path):
    return [line.split("\t") for line in path.read_text().splitlines() if not line.startswith("#")]


def test_member_list_first_then_extraction_after_review_and_archive_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(DL, "check_budget", lambda gb, root: None)
    e = _entry()
    entries, ledger = {e["id"]: e}, _approved(e)
    drop = tmp_path / GROUP / "_downloads"
    arc = _zip(drop / "data.zip", {"set/train/a.png": b"train", "set/test/b.png": b"test", "set/README.txt": b"r"})
    cfg = _cfg(exclude=["*/test/*"])
    log = DL.ingest_local(e["id"], tmp_path, ledger, entries, cfg)
    rows = _members(drop / "data.zip.members.txt")
    assert sorted(rows) == [["keep", "1", "set/README.txt"], ["keep", "5", "set/train/a.png"], ["skip", "4", "set/test/b.png"]]
    assert not (tmp_path / GROUP / "set").exists() and arc.exists()            # nothing extracted before review
    f = log["files"][0]
    assert f["sha256"] == hashlib.sha256(arc.read_bytes()).hexdigest() and f["bytes"] == arc.stat().st_size
    assert f["members"] == 3 and f["members_passing"] == 2 and f["archive"] == "zip" and f["entries"] == [e["id"]]
    assert any("manual_reviewed: true" in h for h in log["human_actions"]) and not log["flags"]
    lines = (tmp_path / GROUP / "download_log.jsonl").read_text().splitlines()
    assert json.loads(lines[-1])["method"] == "local"

    cfg[GROUP]["extract"]["manual_reviewed"] = True
    log = DL.ingest_local(e["id"], tmp_path, ledger, entries, cfg)
    assert (tmp_path / GROUP / "set" / "train" / "a.png").read_bytes() == b"train"
    assert not (tmp_path / GROUP / "set" / "test").exists()                   # test member never written
    assert arc.exists() and (drop / "data.zip.done").exists()                 # manual archives are never deleted
    assert log["files"][0]["written"] == 2 and log["files"][0]["archive_kept"]

    (tmp_path / GROUP / "set" / "train" / "a.png").unlink()                    # rerun: the marker stops re-extraction
    log = DL.ingest_local(e["id"], tmp_path, ledger, entries, cfg)
    assert not (tmp_path / GROUP / "set" / "train" / "a.png").exists() and log["files"][0]["extracted"]
    cfg[GROUP]["extract"]["exclude"] = ["*/test/*", "*README*"]               # rules changed after the extraction
    log = DL.ingest_local(e["id"], tmp_path, ledger, entries, cfg)
    assert any("rules changed" in fl for fl in log["flags"]) and not (tmp_path / GROUP / "set" / "train" / "a.png").exists()


def test_approval_required(tmp_path):
    e = _entry()
    with pytest.raises(ComplianceError, match="human must approve"):
        DL.ingest_local(e["id"], tmp_path, {e["id"]: row_for(e)}, {e["id"]: e}, _cfg())


def test_declared_bytes_and_md5_are_checked(tmp_path, monkeypatch):
    monkeypatch.setattr(DL, "check_budget", lambda gb, root: None)
    drop = tmp_path / GROUP / "_downloads"
    good = _zip(drop / "good.zip", {"train/x.png": b"x"})
    _zip(drop / "bad.zip", {"train/y.png": b"y"})
    refs = [{"method": "registration", "ref": "https://example.org/p", "filename": "good.zip",
             "bytes": good.stat().st_size, "md5": hashlib.md5(good.read_bytes()).hexdigest()},
            {"method": "registration", "ref": "https://example.org/p", "filename": "bad.zip", "bytes": 1,
             "md5": "0" * 32},
            {"method": "registration", "ref": "https://example.org/p", "filename": "Videos"}]
    e = _entry(refs)
    log = DL.ingest_local(e["id"], tmp_path, _approved(e), {e["id"]: e}, _cfg(manual_reviewed=True))
    by = {f["file"]: f for f in log["files"]}
    assert by["good.zip"]["checked"] == ["bytes", "md5"] and "mismatch" not in by["good.zip"] and by["good.zip"]["extracted"]
    assert len(by["bad.zip"]["mismatch"]) == 2 and "extracted" not in by["bad.zip"] and "members" not in by["bad.zip"]
    assert (tmp_path / GROUP / "train" / "x.png").exists() and not (tmp_path / GROUP / "train" / "y.png").exists()
    assert any("bad.zip" in fl and "not extracted" in fl for fl in log["flags"])
    assert any(d.startswith("Videos: not in _downloads yet") for d in log["deferred"])


def test_excluded_loose_files_stop_the_group_unread(tmp_path, monkeypatch):
    drop = tmp_path / GROUP / "_downloads"
    for rel in ("RoI/latest_version/train/a.png", "RoI/latest_version/test/b.png", "summary.xlsx"):
        (drop / rel).parent.mkdir(parents=True, exist_ok=True)
        (drop / rel).write_bytes(b"x")
    hashed = []
    monkeypatch.setattr(DL, "_hash", lambda p, algo: hashed.append(p) or "0" * 64)
    e = _entry()
    log = DL.ingest_local(e["id"], tmp_path, _approved(e), {e["id"]: e}, _cfg(exclude=["*/test/*", "*/val/*"]))
    assert not hashed and not log["files"] and "RoI/latest_version/test/b.png" in log["flags"][0]
    (drop / "RoI/latest_version/test/b.png").unlink()
    log = DL.ingest_local(e["id"], tmp_path, _approved(e), {e["id"]: e}, _cfg(exclude=["*/test/*", "*/val/*"]))
    assert sorted(f["file"] for f in log["files"]) == ["RoI/latest_version/train/a.png", "summary.xlsx"]
    assert all(f["archive"] is False for f in log["files"]) and not log["flags"]


def test_bookkeeping_is_not_a_drop_and_hashes_are_cached(tmp_path, monkeypatch):
    drop = tmp_path / GROUP / "_downloads"
    (drop / ".cache" / "huggingface").mkdir(parents=True)
    (drop / ".cache" / "huggingface" / "x.lock").write_text("")
    (drop / "old.zip.done").write_text("{}")
    (drop / "old.zip.members.txt").write_text("")
    (drop / "labels").mkdir()
    (drop / "labels" / "labels.txt").write_text("MR1 0\n")
    assert DL.manual_files(drop) == ["labels/labels.txt"]
    e = _entry()
    DL.ingest_local(e["id"], tmp_path, _approved(e), {e["id"]: e}, _cfg())
    calls = []
    real = DL._hash
    monkeypatch.setattr(DL, "_hash", lambda p, algo: calls.append(p) or real(p, algo))
    log = DL.ingest_local(e["id"], tmp_path, _approved(e), {e["id"]: e}, _cfg())
    assert not calls and log["files"][0]["sha256"] == hashlib.sha256(b"MR1 0\n").hexdigest()   # unchanged: from the index


def test_tar_and_rar_are_listed_and_unsafe_members_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(DL, "check_budget", lambda gb, root: None)
    drop = tmp_path / GROUP / "_downloads"
    drop.mkdir(parents=True)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for name, data in (("d/train/a.png", b"a"), ("d/test/b.png", b"bb")):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    (drop / "set.tar.gz").write_bytes(buf.getvalue())
    (drop / "set.rar").write_bytes(rar5([("r/train/c.png", b"c"), ("r/test/d.png", b"d")]))
    _zip(drop / "evil.zip", {"../escape.txt": b"x"})
    e = _entry()
    log = DL.ingest_local(e["id"], tmp_path, _approved(e), {e["id"]: e}, _cfg(exclude=["*/test/*"], manual_reviewed=True))
    by = {f["file"]: f for f in log["files"]}
    assert by["set.tar.gz"]["archive"] == "tar" and by["set.rar"]["archive"] == "rar"
    assert (tmp_path / GROUP / "d" / "train" / "a.png").exists() and (tmp_path / GROUP / "r" / "train" / "c.png").exists()
    assert not (tmp_path / GROUP / "d" / "test").exists() and not (tmp_path / GROUP / "r" / "test").exists()
    assert ["skip", "1", "r/test/d.png"] in _members(drop / "set.rar.members.txt")
    assert any("evil.zip" in fl and "refused" in fl for fl in log["flags"]) and not (tmp_path / "escape.txt").exists()


def test_include_list_into_and_unbuilt_list(tmp_path, monkeypatch):
    monkeypatch.setattr(DL, "check_budget", lambda gb, root: None)
    drop = tmp_path / GROUP / "_downloads"
    _zip(drop / "videos.zip", {"videos/VID01/1.png": b"1", "videos/VID05/1.png": b"5", "labels/VID01.json": b"{}"})
    lst = tmp_path / "members.json"                                            # absolute path for the test
    e = _entry()
    cfg = _cfg(include_from=str(lst), into="cholec", manual_reviewed=True)
    log = DL.ingest_local(e["id"], tmp_path, _approved(e), {e["id"]: e}, cfg)
    assert any("not built yet" in d for d in log["deferred"]) and not (tmp_path / GROUP / "cholec").exists()
    assert all(r[0] == "skip" for r in _members(drop / "videos.zip.members.txt"))
    lst.write_text(json.dumps(["videos/VID01/1.png", "labels/VID01.json"]))
    log = DL.ingest_local(e["id"], tmp_path, _approved(e), {e["id"]: e}, cfg)
    got = sorted(p.relative_to(tmp_path / GROUP / "cholec").as_posix() for p in (tmp_path / GROUP / "cholec").rglob("*")
                 if p.is_file())
    assert got == ["labels/VID01.json", "videos/VID01/1.png"] and log["files"][0]["extract_dest"] == "cholec"


def test_unapproved_owner_html_page_and_empty_drop(tmp_path):
    a, b = _entry(eid="entry_a"), _entry([{"method": "registration", "ref": "https://example.org/p",
                                           "filename": "other.zip"}], eid="entry_b")
    entries, ledger = {a["id"]: a, b["id"]: b}, {**_approved(a), b["id"]: row_for(b)}   # b is not approved
    log = DL.ingest_local(a["id"], tmp_path, ledger, entries, _cfg())
    assert any("nothing in" in h for h in log["human_actions"])
    assert not (tmp_path / GROUP / "download_log.jsonl").exists()             # an empty drop logs nothing
    drop = tmp_path / GROUP / "_downloads"
    _zip(drop / "other.zip", {"x.png": b"x"})
    (drop / "data.zip").write_bytes(b"<!DOCTYPE html><html>sign in</html>")
    log = DL.ingest_local(a["id"], tmp_path, ledger, entries, _cfg())
    assert any("other.zip" in fl and "entry_b" in fl for fl in log["flags"])
    assert any("data.zip" in fl and "HTML page" in fl for fl in log["flags"])
    assert [f["file"] for f in log["files"]] == ["data.zip"]


def test_http_route_points_manual_groups_to_local(tmp_path, monkeypatch):
    e = _entry([{"method": "http", "ref": "https://example.org/data.zip", "size_gb": 0.001}])
    calls = []
    monkeypatch.setattr(DL, "fetch_http", lambda url, out: calls.append(url))
    monkeypatch.setattr(DL, "_extract_cfg", lambda group: {"manual_reviewed": False})
    (tmp_path / GROUP / "_downloads").mkdir(parents=True)
    _zip(tmp_path / GROUP / "_downloads" / "data.zip", {"x.png": b"x"})
    log = DL.download_dataset(e["id"], tmp_path, _approved(e), {e["id"]: e})
    assert not calls and any("--local" in h for h in log["human_actions"])
    assert (tmp_path / GROUP / "_downloads" / "data.zip").exists() and not (tmp_path / GROUP / "x.png").exists()


def test_hf_allow_list_route(tmp_path, monkeypatch):
    import huggingface_hub

    import data_engine.fetchers as F
    e = _entry([{"method": "hf", "ref": "someorg/clean-dataset", "revision": "abc", "size_gb": 0.001}])
    hcfg = {"allow_from": "_fetch/hf/allow.json", "allow_templates": ["images/{id}_*", "labels/{id}_*"],
            "allow_patterns": ["README.md"]}
    monkeypatch.setattr(F, "load_config", lambda: {GROUP: {"hf": hcfg}})
    monkeypatch.setattr(DL, "check_budget", lambda gb, root: None)
    seen = []

    def fake_snapshot(repo, repo_type, local_dir, revision, **kw):
        seen.append(kw)
        (local_dir / "images").mkdir(parents=True, exist_ok=True)
        (local_dir / "images" / "MR1_0_DWI_0000.nii.gz").write_bytes(b"nii")
        return str(local_dir)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)
    log = DL.download_dataset(e["id"], tmp_path, _approved(e), {e["id"]: e})
    assert not seen and "not built yet" in log["deferred"][0]                  # no list: nothing requested
    (tmp_path / GROUP / "_fetch" / "hf").mkdir(parents=True)
    (tmp_path / GROUP / "_fetch" / "hf" / "allow.json").write_text(json.dumps({"ids": ["MR1", "MR-1"]}))
    log = DL.download_dataset(e["id"], tmp_path, _approved(e), {e["id"]: e})
    assert seen[0]["allow_patterns"] == ["README.md", "images/MR-1_*", "images/MR1_*", "labels/MR-1_*", "labels/MR1_*"]
    assert seen[0]["max_workers"] == 4 and log["files"][0]["files_on_disk"] == 1 and log["files"][0]["allow_patterns"] == 5
    for bad in ({"ids": []}, {"ids": ["MR*"]}, {"ids": ["a/b"]}):
        (tmp_path / GROUP / "_fetch" / "hf" / "allow.json").write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            DL.hf_allow_patterns(tmp_path / GROUP, hcfg)
    with pytest.raises(ComplianceError):
        DL.hf_allow_patterns(tmp_path / GROUP, {**hcfg, "allow_from": "../elsewhere.json"})


def test_main_local_ingests_each_group_once(monkeypatch, capsys):
    a, b = _entry(eid="entry_a"), _entry(eid="entry_b")
    monkeypatch.setattr(DL, "load_entries", lambda: {a["id"]: a, b["id"]: b})
    monkeypatch.setattr(DL, "assert_dataset_approved", lambda ds, ledger=None, entries=None: None)
    runs = []
    monkeypatch.setattr(DL, "ingest_local", lambda ds, entries=None: runs.append(ds) or
                        {"dataset_id": ds, "group": GROUP, "files": [], "flags": []})
    assert DL.main(["--local", "entry_a", "entry_b"]) == 0 and runs == ["entry_a"]
    out = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert out[1]["skipped"] and out[1]["group"] == GROUP
