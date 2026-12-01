import copy
import io
import zipfile

import pytest

from data_engine import download as DL
from data_engine.guard import ComplianceError
from data_engine.registry.ledger import row_for
from tests.test_registry import GOOD


def _approved(e):
    r = row_for(e)
    r.update(status="approved", approved_by="human", approved_date="2026-10-03")
    return {e["id"]: r}


def test_gate_human_methods_and_extraction(tmp_path, monkeypatch):
    e = copy.deepcopy(GOOD)
    e["source"]["download"] = [{"method": "http", "ref": "https://example.org/data.zip", "size_gb": 0.001},
                               {"method": "kaggle", "ref": "someone/some-dataset"}]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("train/a/x.png", b"png")
    monkeypatch.setattr(DL, "fetch_http", lambda url, out: (out.parent.mkdir(parents=True, exist_ok=True), out.write_bytes(buf.getvalue())))
    monkeypatch.setattr(DL, "check_budget", lambda gb, root: None)
    entries = {e["id"]: e}
    with pytest.raises(ComplianceError, match="human must approve"):
        DL.download_dataset(e["id"], tmp_path, {e["id"]: row_for(e)}, entries)
    log = DL.download_dataset(e["id"], tmp_path, _approved(e), entries)
    assert (tmp_path / e["id"] / "train" / "a" / "x.png").exists() and len(log["files"]) == 1
    assert log["human_actions"] and "kaggle" in log["human_actions"][0]


def test_hf_refs_need_approval_and_guard(tmp_path):
    e = copy.deepcopy(GOOD)
    e["source"]["download"] = [{"method": "hf", "ref": "nirschl-lab/acevedo_et_al_2020"}]
    with pytest.raises(ComplianceError):
        DL.download_dataset(e["id"], tmp_path, _approved(e), {e["id"]: e}, dry_run=True)
    e["source"]["download"] = [{"method": "hf", "ref": "someorg/clean-dataset"}]
    log = DL.download_dataset(e["id"], tmp_path, _approved(e), {e["id"]: e}, dry_run=True)
    assert log["files"][0]["dry_run"]


def test_budget_refuses_when_home_would_be_too_full(tmp_path, monkeypatch):
    import shutil
    monkeypatch.setattr(shutil, "disk_usage", lambda p: type("U", (), {"free": 301e9})())
    with pytest.raises(DL.BudgetError):
        DL.check_budget(5.0, tmp_path)


def test_zip_path_traversal_refused(tmp_path):
    buf = tmp_path / "evil.zip"
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("../escape.txt", b"x")
    with pytest.raises(ComplianceError):
        DL.extract(buf, tmp_path / "dest")


def test_split_entries_share_one_raw_dir(tmp_path):
    a, b = copy.deepcopy(GOOD), copy.deepcopy(GOOD)
    a["id"], b["id"] = "cbis_ddsm_pathology", "cbis_ddsm_density"
    for e in (a, b):
        e["source"]["download_group"] = "cbis_ddsm"
    assert DL.raw_dir(a, tmp_path) == DL.raw_dir(b, tmp_path) == tmp_path / "cbis_ddsm"
    assert DL.raw_dir(GOOD, tmp_path) == tmp_path / GOOD["id"]


def _zip_bytes(name="train/a/x.png"):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(name, b"png")
    return buf.getvalue()


def test_login_wall_alternatives_magic_extraction_checksum_and_resume(tmp_path, monkeypatch):
    e = copy.deepcopy(GOOD)
    e["source"]["download"] = [
        {"method": "http", "ref": "https://example.org/4", "size_gb": 0.001},                    # zip without suffix
        {"method": "http", "ref": "https://example.org/login.zip"},                              # returns HTML
        {"method": "http", "ref": "https://example.org/b.zip", "note": "optional alternative: same slides"},
        {"method": "http", "ref": "https://example.org/sum.csv", "md5": "0" * 32},               # checksum never matches
        {"method": "aspera", "ref": "https://faspex.example/pkg"}]
    calls = []

    def fake_fetch(url, out):
        calls.append(url)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"<!DOCTYPE html><html>sign in</html>" if "login" in url else
                        (b"a,b\n1,2\n" if url.endswith(".csv") else _zip_bytes()))
    monkeypatch.setattr(DL, "fetch_http", fake_fetch)
    monkeypatch.setattr(DL, "check_budget", lambda gb, root: None)
    log = DL.download_dataset(e["id"], tmp_path, _approved(e), {e["id"]: e})
    assert (tmp_path / e["id"] / "train" / "a" / "x.png").exists()                    # extracted by content
    assert not any(p.suffix == "" and p.name.endswith("_4") for p in (tmp_path / e["id"] / "_downloads").glob("*_4"))  # archive deleted
    assert any("login wall" in h for h in log["human_actions"])
    assert any("optional/alternative" in s for s in log["skipped"]) and any("aspera" in s for s in log["skipped"])
    assert any("md5 mismatch" in f for f in log["flags"]) and calls.count("https://example.org/sum.csv") == 2
    n = len(calls)
    DL.download_dataset(e["id"], tmp_path, _approved(e), {e["id"]: e})                  # resume: done markers
    assert sum(1 for c in calls[n:] if c.endswith("/4")) == 0


def test_zip_root_entry_and_directory_index_crawl(tmp_path, monkeypatch):
    zp = tmp_path / "rooted.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("/", b"")
        z.writestr("data/a.txt", b"x")
    assert DL.extract(zp, tmp_path / "ex") and (tmp_path / "ex" / "data" / "a.txt").exists()
    pages = {"https://h.org/d/": '<html>Index of /d<a href="../">up</a><a href="sub/">sub</a><a href="f1.tif">f</a></html>',
             "https://h.org/d/sub/": '<html>Index of /d/sub<a href="f2.tif">f</a><a href="?C=N;O=D">sort</a></html>'}
    monkeypatch.setattr(DL, "fetch_http", lambda url, out: (out.parent.mkdir(parents=True, exist_ok=True), out.write_bytes(b"tif")))
    got = DL.crawl_index("https://h.org/d/", tmp_path / "dl", max_bytes=1e6, fetch=pages.__getitem__)
    assert sorted(p.relative_to(tmp_path / "dl").as_posix() for p in got) == ["f1.tif", "sub/f2.tif"]
    pages["https://h.org/d/"] = pages["https://h.org/d/"].replace("</html>", '<a href="vol.am">am</a></html>')
    got = DL.crawl_index("https://h.org/d/", tmp_path / "dl2", max_bytes=1e6, fetch=pages.__getitem__, exclude=["*.am"])
    assert sorted(p.relative_to(tmp_path / "dl2").as_posix() for p in got) == ["f1.tif", "sub/f2.tif"]


def test_small_refs_first_and_over_budget_ref_deferred(tmp_path, monkeypatch):
    e = copy.deepcopy(GOOD)
    e["source"]["download"] = [{"method": "http", "ref": "https://example.org/huge.zip", "size_gb": 500},
                               {"method": "http", "ref": "https://example.org/meta.csv", "size_gb": 0.001}]
    order = []
    monkeypatch.setattr(DL, "fetch_http", lambda url, out: (order.append(url), out.parent.mkdir(parents=True, exist_ok=True), out.write_bytes(b"a,b\n")))

    def budget(gb, root):
        if gb > 100:
            raise DL.BudgetError("raw staging budget exceeded")
    monkeypatch.setattr(DL, "check_budget", budget)
    log = DL.download_dataset(e["id"], tmp_path, _approved(e), {e["id"]: e})
    assert order == ["https://example.org/meta.csv"] and len(log["deferred"]) == 1 and "huge.zip" in log["deferred"][0]


def test_released_group_is_not_refetched(tmp_path, monkeypatch):
    e = copy.deepcopy(GOOD)
    calls = []
    monkeypatch.setattr(DL, "fetch_http", lambda url, out: calls.append(url))
    (tmp_path / e["id"]).mkdir(parents=True)
    (tmp_path / e["id"] / "RAW_RELEASED").write_text("{}")
    log = DL.download_dataset(e["id"], tmp_path, _approved(e), {e["id"]: e})
    assert not calls and log["skipped"] and "released" in log["skipped"][0]


def test_extract_skips_excluded_members(tmp_path):
    zp = tmp_path / "images.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("images/livecell_train_val_images/a.tif", b"train")
        z.writestr("images/livecell_test_images/b.tif", b"test")
    assert DL.extract(zp, tmp_path / "ex", exclude=["images/livecell_test_images/"])
    assert (tmp_path / "ex" / "images" / "livecell_train_val_images" / "a.tif").exists()
    assert not (tmp_path / "ex" / "images" / "livecell_test_images").exists()


def test_zip_based_data_files_are_not_extracted(tmp_path):
    x = tmp_path / "labels.xlsx"
    with zipfile.ZipFile(x, "w") as z:
        z.writestr("[Content_Types].xml", "<Types/>")
        z.writestr("xl/workbook.xml", "<workbook/>")
    assert not DL.extract(x, tmp_path / "ex") and not (tmp_path / "ex").exists()
    renamed = tmp_path / "39419062"                       # figshare-style name without an extension
    renamed.write_bytes(x.read_bytes())
    assert not DL.extract(renamed, tmp_path / "ex2")


def test_extract_into_stem_and_resolved_needs_human():
    from pathlib import Path
    from data_engine.download import extract_dest, needs_human_resolved
    cfg = {"into_stem": True, "resolves": ["zip has no top-level folder"]}
    assert extract_dest(Path("/r/g"), "video_17_2.zip", cfg) == Path("/r/g/video_17_2")
    assert extract_dest(Path("/r/g"), "video_01.zip", {}) == Path("/r/g")
    assert needs_human_resolved("zip has no top-level folder: extract into video_01/", cfg)
    assert not needs_human_resolved("login required on the portal", cfg)
    assert not needs_human_resolved(None, cfg)


def test_extract_include_list_writes_only_listed_members(tmp_path):
    import tarfile
    zp = tmp_path / "Images_png_01.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("Images_png/000001_01_01/", b"")
        z.writestr("Images_png/000001_01_01/109.png", b"train key slice")
        z.writestr("Images_png/000001_01_01/110.png", b"context slice")
        z.writestr("Images_png/000002_01_01/162.png", b"slice of another split")
    counts = {}
    assert DL.extract(zp, tmp_path / "ex", include={"Images_png/000001_01_01/109.png"}, counts=counts)
    got = sorted(p.relative_to(tmp_path / "ex").as_posix() for p in (tmp_path / "ex").rglob("*") if p.is_file())
    assert got == ["Images_png/000001_01_01/109.png"] and counts == {"members": 3, "written": 1}
    # an exclude glob still wins over the include list; tar archives follow the same rule
    assert DL.extract(zp, tmp_path / "ex2", exclude=["Images_png/000001_01_01/"],
                      include={"Images_png/000001_01_01/109.png"}, counts=counts)
    assert not (tmp_path / "ex2").exists() and counts == {"members": 3, "written": 0}
    tp = tmp_path / "t.tar"
    src = tmp_path / "src"
    (src / "d").mkdir(parents=True)
    (src / "d" / "a.png").write_bytes(b"a")
    (src / "d" / "b.png").write_bytes(b"b")
    with tarfile.open(tp, "w") as t:
        t.add(src / "d", arcname="d")
    assert DL.extract(tp, tmp_path / "ex3", include={"d/b.png"}, counts=counts)
    assert [p.name for p in (tmp_path / "ex3").rglob("*.png")] == ["b.png"] and counts == {"members": 2, "written": 1}
    assert DL.include_names({}) is None


def test_include_from_defers_archives_until_built_and_stops_on_no_match(tmp_path, monkeypatch):
    import json
    e = copy.deepcopy(GOOD)
    e["source"]["download"] = [{"method": "http", "ref": "https://example.org/meta.csv", "size_gb": 0.001},
                               {"method": "http", "ref": "https://example.org/a.zip", "size_gb": 1},
                               {"method": "http", "ref": "https://example.org/b.zip", "size_gb": 2},
                               {"method": "http", "ref": "https://example.org/c.zip", "size_gb": 3}]
    lst = tmp_path / "members.json"
    monkeypatch.setattr(DL, "_extract_cfg", lambda group: {"include_from": str(lst)})   # absolute path for the test
    zips = {"a.zip": ["x/keep.png", "x/drop.png"], "b.zip": ["y/other.png"], "c.zip": ["x/keep2.png"]}
    calls = []

    def fake_fetch(url, out):
        calls.append(url.rsplit("/", 1)[-1])
        out.parent.mkdir(parents=True, exist_ok=True)
        if url.endswith(".csv"):
            out.write_bytes(b"a,b\n1,2\n")
            return
        with zipfile.ZipFile(out, "w") as z:
            for name in zips[url.rsplit("/", 1)[-1]]:
                z.writestr(name, b"png")
    monkeypatch.setattr(DL, "fetch_http", fake_fetch)
    monkeypatch.setattr(DL, "check_budget", lambda gb, root: None)
    raw = tmp_path / "raw"
    log = DL.download_dataset(e["id"], raw, _approved(e), {e["id"]: e})
    assert calls == ["meta.csv"] and len(log["deferred"]) == 3                  # no archive before the list exists
    assert all("not built yet" in d for d in log["deferred"])
    lst.write_text(json.dumps({"members": ["x/keep.png", "x/keep2.png"]}))
    log = DL.download_dataset(e["id"], raw, _approved(e), {e["id"]: e})
    assert calls == ["meta.csv", "a.zip", "b.zip"]                              # stopped at b.zip; c.zip not attempted
    assert (raw / e["id"] / "x" / "keep.png").exists() and not (raw / e["id"] / "x" / "drop.png").exists()
    assert not (raw / e["id"] / "_downloads" / "a.zip").exists()                # extracted, archive deleted
    assert (raw / e["id"] / "_downloads" / "b.zip").exists()                    # matched nothing: kept for review
    a = next(f for f in log["files"] if f.get("file") == "a.zip")
    assert (a["members"], a["written"], a["include_from"]) == (2, 1, str(lst))
    assert any("b.zip" in f and "kept for review" in f for f in log["flags"])
    assert len(log["deferred"]) == 1 and "c.zip" in log["deferred"][0]
    lines = [json.loads(x) for x in (raw / e["id"] / "download_log.jsonl").read_text().splitlines()]
    assert [x["event"] for x in lines] == ["start", "end", "start", "end"]           # a start and an end line per run
    assert lines[-1]["deferred"] == log["deferred"]                                    # the stop is logged too


def test_every_run_is_logged_a_failed_one_too(tmp_path, monkeypatch):
    import json
    import data_engine.fetchers as F
    e = copy.deepcopy(GOOD)
    e["source"]["download"] = [{"method": "osf", "ref": "abcde", "size_gb": 0.001}]

    def failing(method, ref, group, dest, size_gb, budget=None):
        raise F.FetchError("abcde: 3 file(s) failed (rerun to resume)")
    monkeypatch.setattr(F, "run_fetcher", failing)
    monkeypatch.setattr(DL, "check_budget", lambda gb, root: None)
    with pytest.raises(F.FetchError):
        DL.download_dataset(e["id"], tmp_path, _approved(e), {e["id"]: e})
    start, end = [json.loads(x) for x in (tmp_path / e["id"] / "download_log.jsonl").read_text().splitlines()]
    # the start line is written before the first ref is fetched, so a run that is killed leaves it as the last line
    # (compact.release_raw refuses after it); the end line records the error
    assert start["event"] == "start" and start["refs"] == ["osf:abcde"] and start["dataset_id"] == e["id"]
    assert isinstance(start["pid"], int) and start["time"]
    assert end["event"] == "end" and end["error"].startswith("FetchError: abcde: 3 file(s) failed") and end["time"]
    monkeypatch.setattr(F, "run_fetcher", lambda *a, **k: {"ref": "abcde", "method": "osf", "items": 2})
    log = DL.download_dataset(e["id"], tmp_path, _approved(e), {e["id"]: e})
    last = json.loads((tmp_path / e["id"] / "download_log.jsonl").read_text().splitlines()[-1])
    assert last == {**log, "event": "end", "time": last["time"]} and "error" not in last
    assert len((tmp_path / e["id"] / "download_log.jsonl").read_text().splitlines()) == 4
    DL.download_dataset(e["id"], tmp_path, _approved(e), {e["id"]: e}, dry_run=True)       # a dry run logs nothing
    assert len((tmp_path / e["id"] / "download_log.jsonl").read_text().splitlines()) == 4
    pending = copy.deepcopy(e)                         # a row that is not approved: refused, nothing written
    pending["source"]["download_group"] = "pending_group"
    with pytest.raises(ComplianceError, match="human must approve"):
        DL.download_dataset(pending["id"], tmp_path, {pending["id"]: row_for(pending)}, {pending["id"]: pending})
    assert not (tmp_path / "pending_group").exists()


def test_tcia_labelled_faspex_links_use_the_aspera_fetcher(tmp_path, monkeypatch):
    e = copy.deepcopy(GOOD)
    link = "https://faspex.cancerimagingarchive.net/aspera/faspex/public/package?context=abc"
    e["source"]["download"] = [{"method": "tcia", "ref": link, "size_gb": 0.001}]
    seen = []
    import data_engine.fetchers as F
    monkeypatch.setattr(F, "ASCLI", str(tmp_path / "ascli"))
    (tmp_path / "ascli").write_text("")
    monkeypatch.setattr(F, "run_fetcher", lambda method, ref, group, dest, size_gb, budget=None: seen.append(method) or
                        {"ref": ref, "method": method, "items": 1})
    monkeypatch.setattr(DL, "check_budget", lambda gb, root: None)
    DL.download_dataset(e["id"], tmp_path, _approved(e), {e["id"]: e})
    assert seen == ["aspera"]
