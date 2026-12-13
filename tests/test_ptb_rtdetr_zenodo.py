"""fetch_lists/ptb_rtdetr_zenodo: the guarded direct placement of the five Plasmodium-v1.zip parts of Zenodo record
8358829 (route of 2026-12-13), on fakes: the record's file list and the URL rules (models.zip is never requested), the
gates (ledger approval, the entry's record, the live record), verification and logging, resume from a .part file, the
stop on an HTTP error (no retry and no other user agent: zenodo.org's 'unusual traffic' block), and, once placed, the
real placement lines."""
import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from data_engine.fetch_lists import ptb_rtdetr_zenodo as Z
from data_engine.guard import ComplianceError
from data_engine.registry.ledger import load_entries, load_ledger, row_for, terms_hash

E = load_entries()[Z.ENTRY]
P1, P2, P3 = "Plasmodium-v1.zip.001", "Plasmodium-v1.zip.002", "Plasmodium-v1.zip.003"


def test_record_list_and_urls():
    assert len(Z.PARTS) == 5 and sum(b for b, _ in Z.PARTS.values()) == 44_405_763_333
    assert "models.zip" not in Z.PARTS and "models.zip" in Z.RECORD_FILES and sorted(Z.ORDER) == sorted(Z.PARTS)
    assert Z.ORDER[0] == "Plasmodium-v1.zip.005"
    assert Z.url_for(P3) == "https://zenodo.org/records/8358829/files/Plasmodium-v1.zip.003?download=1"
    for bad in ("models.zip", "Plasmodium-v1.zip", "Plasmodium-v1.zip.006", "../Plasmodium-v1.zip.001"):
        with pytest.raises(ComplianceError):
            Z.url_for(bad)
    for url in ("http://zenodo.org/records/8358829/files/Plasmodium-v1.zip.001?download=1",
                "https://zenodo.org/records/8358828/files/Plasmodium-v1.zip.001?download=1",
                "https://zenodo.example.org/records/8358829/files/Plasmodium-v1.zip.001?download=1",
                "https://zenodo.org/records/8358829/files/models.zip?download=1",
                "https://zenodo.org/records/8358829/files/Plasmodium-v1.zip.001",
                "https://zenodo.org/api/records/8358829/files/Plasmodium-v1.zip.001/content"):
        with pytest.raises(ComplianceError):
            Z.check_url(url)
    assert Z.check_url(Z.url_for(P1)) == P1


def test_the_entry_names_the_record_and_its_stamp_holds():
    Z.check_entry(E)
    row = load_ledger()[Z.ENTRY]
    assert row["status"] == "approved" and row["terms_hash"] == terms_hash(E)      # the download refs were not edited
    other = {**E, "source": {**E["source"], "download": [{"method": "manual", "ref": "https://zenodo.org/records/1"}]}}
    with pytest.raises(ComplianceError):
        Z.check_entry(other)


def _api(files=None, **over):
    files = Z.RECORD_FILES if files is None else files
    rec = {"id": 8358829, "doi": "10.5281/zenodo.8358829", "status": "published",
           "metadata": {"version": "1.0", "license": {"id": "cc-by-4.0"}, "access_right": "open"},
           "files": [{"key": k, "size": b, "checksum": f"md5:{m}"} for k, (b, m) in files.items()]}
    rec.update(over)
    return rec


def test_check_record():
    assert Z.check_record(_api()) == []
    changed = dict(Z.RECORD_FILES)
    changed[P2] = (Z.RECORD_FILES[P2][0], "0" * 32)
    assert "files differ" in Z.check_record(_api(changed))[0]
    assert "files differ" in Z.check_record(_api({**Z.RECORD_FILES, "Plasmodium-v1.zip.006": (1, "0" * 32)}))[0]
    meta = {"version": "1.0", "license": {"id": "cc-by-nc-4.0"}, "access_right": "open"}
    assert "licence" in Z.check_record(_api(metadata=meta))[0]
    assert "version" in Z.check_record(_api(metadata={**meta, "license": {"id": "cc-by-4.0"}, "version": "2.0"}))[0]
    assert Z.check_record(_api(id=8358828))


@pytest.fixture
def tiny(monkeypatch):
    """Three tiny parts in place of the five real ones (the module reads its tables at call time)."""
    content = {P1: b"a" * 100, P2: b"b" * 100, P3: b"c" * 37}
    files = {"models.zip": (9, hashlib.md5(b"weights!!").hexdigest())}
    files.update({k: (len(v), hashlib.md5(v).hexdigest()) for k, v in content.items()})
    monkeypatch.setattr(Z, "RECORD_FILES", files)
    monkeypatch.setattr(Z, "PARTS", {k: v for k, v in files.items() if k != "models.zip"})
    monkeypatch.setattr(Z, "ORDER", [P3, P1, P2])
    monkeypatch.setattr("data_engine.download.check_budget", lambda gb, root: None)
    return content


def _ledger(approved=True):
    row = row_for(E)
    if approved:
        row.update(status="approved", approved_by="tester", approved_date="2026-12-07")
    return {Z.ENTRY: row}


def _fetcher(content, asked, corrupt=(), errors=None):
    """fetch_http's contract: writes <out>.part (appending to an existing one) and renames it to <out>."""
    def fetch(url, out):
        name = Z.check_url(url)
        asked.append(name)
        if errors and errors.get(name):
            raise subprocess.CalledProcessError(errors[name].pop(0), ["curl"])
        part = out.with_name(out.name + ".part")
        have = part.stat().st_size if part.exists() else 0
        data = content[name][:-1] + b"X" if name in corrupt else content[name]
        with open(part, "ab") as f:
            f.write(data[have:])
        part.rename(out)
    return fetch


def test_refuses_without_an_approved_row_or_with_a_changed_record(tmp_path, tiny):
    with pytest.raises(ComplianceError, match="human must approve"):
        Z.place(raw_root=tmp_path, ledger=_ledger(False), entries={Z.ENTRY: E}, api=lambda: pytest.fail("api"),
                fetch=lambda *a: pytest.fail("fetched"))
    bad = dict(Z.RECORD_FILES)
    bad[P1] = (100, "0" * 32)
    with pytest.raises(ComplianceError, match="differs from the registered file list"):
        Z.place(raw_root=tmp_path, ledger=_ledger(), entries={Z.ENTRY: E}, api=lambda: _api(bad),
                fetch=lambda *a: pytest.fail("fetched"))
    assert not (tmp_path / Z.GROUP).exists()


def test_places_verified_parts_logs_them_and_reruns_only_what_failed(tmp_path, tiny, monkeypatch):
    asked: list[str] = []
    dry = Z.place(raw_root=tmp_path, dry_run=True, ledger=_ledger(), entries={Z.ENTRY: E}, api=_api,
                  fetch=lambda *a: pytest.fail("fetched"))
    assert dry["to_fetch"] == [P3, P1, P2] and dry["bytes_to_fetch"] == 237 and not (tmp_path / Z.GROUP).exists()
    res = Z.place(raw_root=tmp_path, ledger=_ledger(), entries={Z.ENTRY: E}, api=_api,
                  fetch=_fetcher(tiny, asked, corrupt={P2}), workers=1)
    root = tmp_path / Z.GROUP
    drop = root / "_downloads"
    assert asked == [P3, P1, P2] and res["placed"] == [P3, P1] and list(res["rejected"]) == [P2]
    assert sorted(p.name for p in drop.iterdir()) == [P1, P3]                     # the corrupt copy is deleted
    assert (drop / P1).read_bytes() == tiny[P1]
    lines = [json.loads(x) for x in (root / "download_log.jsonl").read_text().splitlines()]
    by = {x["file"]: x for x in lines}
    for name in (P1, P3):
        x = by[name]
        assert x["method"] == "zenodo_direct_placement" and x["placed"] and not x["problems"]
        assert x["record_id"] == 8358829 and x["url"] == Z.url_for(name) and x["bytes"] == len(tiny[name])
        assert x["md5"] == x["md5_record"] == hashlib.md5(tiny[name]).hexdigest()
        assert x["sha256"] == hashlib.sha256(tiny[name]).hexdigest() and x["mtime_ns"] == (drop / name).stat().st_mtime_ns
    assert not by[P2]["placed"] and "md5" in by[P2]["problems"][0]

    hashed = []
    real = Z.hash_file
    monkeypatch.setattr(Z, "hash_file", lambda p, *a: hashed.append(Path(p).name) or real(p, *a))
    asked.clear()
    res = Z.place(raw_root=tmp_path, ledger=_ledger(), entries={Z.ENTRY: E}, api=_api, fetch=_fetcher(tiny, asked))
    assert asked == [P2] and hashed == [P2] and res["placed"] == [P2] and not res["rejected"]
    assert sorted(p.name for p in drop.iterdir()) == [P1, P2, P3]                 # staging folder removed
    again = Z.place(raw_root=tmp_path, ledger=_ledger(), entries={Z.ENTRY: E}, api=_api,
                    fetch=lambda *a: pytest.fail("fetched"))
    assert again["to_fetch"] == [] and again["placed"] == []


def test_resumes_from_part_files(tmp_path, tiny):
    stage = tmp_path / Z.GROUP / "_downloads" / Z.STAGE
    stage.mkdir(parents=True)
    (stage / f"{P3}.part").write_bytes(tiny[P3])                                 # complete before an interruption
    (stage / f"{P1}.part").write_bytes(tiny[P1][:40])                            # cut short
    asked: list[str] = []
    dry = Z.place(raw_root=tmp_path, dry_run=True, ledger=_ledger(), entries={Z.ENTRY: E}, api=_api)
    assert dry["resumable_bytes"] == {P3: 37, P1: 40} and dry["bytes_to_fetch"] == 237 - 77
    res = Z.place(raw_root=tmp_path, ledger=_ledger(), entries={Z.ENTRY: E}, api=_api, fetch=_fetcher(tiny, asked),
                  workers=1)
    assert asked == [P1, P2] and sorted(res["placed"]) == [P1, P2, P3]
    assert (tmp_path / Z.GROUP / "_downloads" / P1).read_bytes() == tiny[P1]


def test_an_http_error_stops_every_request_and_a_network_error_is_retried(tmp_path, tiny):
    asked: list[str] = []
    res = Z.place(raw_root=tmp_path, ledger=_ledger(), entries={Z.ENTRY: E}, api=_api, workers=1,
                  fetch=_fetcher(tiny, asked, errors={P3: [22]}))
    assert asked == [P3] and not res["placed"] and sorted(res["rejected"]) == [P1, P2, P3]
    assert all("HostBlocked" in v[0] for v in res["rejected"].values())
    lines = [json.loads(x) for x in (tmp_path / Z.GROUP / "download_log.jsonl").read_text().splitlines()]
    assert {x["file"]: x["placed"] for x in lines} == {P1: False, P2: False, P3: False}
    asked.clear()
    slept = []
    res = Z.place(raw_root=tmp_path, ledger=_ledger(), entries={Z.ENTRY: E}, api=_api, workers=1,
                  fetch=_fetcher(tiny, asked, errors={P1: [18, 56]}), sleep=slept.append)
    assert asked == [P3, P1, P1, P1, P2] and slept == [30, 60] and sorted(res["placed"]) == [P1, P2, P3]


def test_record_api_refusal_is_reported_not_worked_around(monkeypatch):
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, b"<html><p>restricted due to unusual traffic</p></html>\n403", b"")
    monkeypatch.setattr(Z.subprocess, "run", run)
    with pytest.raises(Z.HostBlocked, match="HTTP 403"):
        Z._record_api()
    assert len(calls) == 1 and not any(a in ("-A", "--user-agent", "-H") for a in calls[0])     # curl's own user agent


REV = "a" * 40


def _hf_setup(tiny, prefix="ptb/", wrong_lfs=()):
    meta = {f"{prefix}{n}": {"bytes": len(v), "lfs_sha256": "0" * 64 if n in wrong_lfs else hashlib.sha256(v).hexdigest()}
            for n, v in tiny.items()}
    asked: list[str] = []

    def fetch(path, stage):
        asked.append(path)
        out = Path(stage) / path
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(tiny[Path(path).name])
        return out
    return meta, asked, fetch


def test_place_hf_needs_a_pinned_revision_an_approved_row_and_the_record_sizes(tmp_path, tiny):
    meta, asked, fetch = _hf_setup(tiny)
    kw = dict(raw_root=tmp_path, entries={Z.ENTRY: E}, fetch=fetch, visibility=lambda: "private", prefix="ptb/")
    with pytest.raises(ComplianceError, match="pinned revision"):
        Z.place_hf("main", ledger=_ledger(), meta=lambda ps: meta, **kw)
    with pytest.raises(ComplianceError, match="human must approve"):
        Z.place_hf(REV, ledger=_ledger(False), meta=lambda ps: meta, **kw)
    short = {**meta, f"ptb/{P1}": {"bytes": 99, "lfs_sha256": "1" * 64}}
    with pytest.raises(ComplianceError, match="not the record's parts"):
        Z.place_hf(REV, ledger=_ledger(), meta=lambda ps: short, **kw)
    with pytest.raises(ComplianceError, match="prefix"):
        Z.place_hf(REV, ledger=_ledger(), meta=lambda ps: meta, **{**kw, "prefix": "../x/"})
    assert not asked and not (tmp_path / Z.GROUP).exists()


def test_place_hf_checks_md5_and_lfs_sha256_and_logs(tmp_path, tiny):
    meta, asked, fetch = _hf_setup(tiny, wrong_lfs={P1})
    res = Z.place_hf(REV, prefix="ptb/", raw_root=tmp_path, ledger=_ledger(), entries={Z.ENTRY: E}, meta=lambda ps: meta,
                     fetch=fetch, visibility=lambda: "private", workers=1)
    drop = tmp_path / Z.GROUP / "_downloads"
    assert asked == [f"ptb/{P3}", f"ptb/{P1}", f"ptb/{P2}"] and sorted(res["placed"]) == [P2, P3]
    assert list(res["rejected"]) == [P1] and "LFS sha256" in res["rejected"][P1][0]
    assert sorted(p.name for p in drop.iterdir()) == [Z.HF_STAGE, P2, P3]          # bad copy deleted, staging kept
    assert not [p for p in (drop / Z.HF_STAGE).rglob("*") if p.is_file()]
    lines = {x["file"]: x for x in map(json.loads, (tmp_path / Z.GROUP / "download_log.jsonl").read_text().splitlines())}
    x = lines[P2]
    assert x["method"] == "hf_mirror_placement" and x["revision"] == REV and x["repo"] == Z.HF_REPO and x["placed"]
    assert x["md5"] == x["md5_record"] and x["sha256"] == x["lfs_sha256"] and x["repo_visibility_at_placement"] == "private"
    meta, asked, fetch = _hf_setup(tiny)
    res = Z.place_hf(REV, prefix="ptb/", raw_root=tmp_path, ledger=_ledger(), entries={Z.ENTRY: E}, meta=lambda ps: meta,
                     fetch=fetch, visibility=lambda: "private")
    assert asked == [f"ptb/{P1}"] and res["placed"] == [P1]                       # placed parts are not fetched again
    assert sorted(p.name for p in drop.iterdir()) == [P1, P2, P3]                 # staging removed after a full run


# ---- the real placement (numbers only) -----------------------------------------------------------------------------------
RAW = Path("/home/prachh/work/mmbu/raw") / Z.GROUP


def test_real_placement_lines_match_the_record():
    """Every route the stamp allows counts: `place` (zenodo_direct_placement, only while zenodo.org answers the standard
    path), `place-hf` (hf_mirror_placement) and a person's copy into _downloads/ checked by `download --local` (its run
    line lists each part with split_part_of and, when a check fails, mismatch)."""
    log = RAW / "download_log.jsonl"
    lines = [json.loads(x) for x in log.read_text().splitlines() if x.strip()] if log.is_file() else []
    files = [f for x in lines for f in (x.get("files") or []) if isinstance(f, dict)]
    placed = {x["file"]: x for x in lines if x.get("method") in (Z.METHOD, Z.HF_METHOD) and x.get("placed")}
    placed |= {f["file"]: f for f in files if f.get("split_part_of") == "Plasmodium-v1.zip" and not f.get("mismatch")}
    if set(placed) != set(Z.PARTS):
        pytest.skip("the five parts are not placed on this machine")
    for name, (size, md5) in Z.PARTS.items():
        x = placed[name]
        assert x["bytes"] == size and x["md5"] == md5 and len(x["sha256"]) == 64
        assert x.get("method") != Z.METHOD or x["url"] == Z.url_for(name)
    assert not any(x.get("file") == "models.zip" for x in lines + files)
