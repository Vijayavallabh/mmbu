"""Dataset for Fetus Framework adapter (fetus_framework_plane, fetus_framework_structures) on synthetic releases: the plane
label from the frame's folder range; the structures mode refuses until the member review has set the box table and the
class strings, joins box rows to frames by number, skips rows of test frames and of the never-fetched test copy unread
(counted against rows_outside_training), checks classes and box geometry; the layout checks (a test frame, the test copy,
a missing or unexpected file, a split-named folder); the identical-file rule; and the registry entries (refs = the
training frames only, every ref with its API sha256; the two entries share their download group, groups and holdout)."""
import copy
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import fetus_framework as m
from data_engine.registry.ledger import DATASETS

S = yaml.safe_load((DATASETS / "fetus_framework_structures.yaml").read_text())
P = yaml.safe_load((DATASETS / "fetus_framework_plane.yaml").read_text())

# synthetic release: frames 0-3 'Set1' Standard, 4-5 'Set2' Standard, 6-9 'Set2' Non-standard; 10-13 test frames;
# 8.png is the copy of a test frame (never fetched); 1.png = 3.png and 6.png = 7.png byte-identical
FOLDERS = [{"folder": "Set1/Standard", "first": 0, "last": 3, "plane": "Standard"},
           {"folder": "Set2/Standard", "first": 4, "last": 5, "plane": "Standard"},
           {"folder": "Set2/Non-standard", "first": 6, "last": 9, "plane": "Non-standard"}]
ARGS = {"folders": FOLDERS, "test_ranges": [[10, 13]], "not_fetched": {"8.png": "copy of test frame 12"},
        "expected_files": 9, "identical_groups": [["1.png", "3.png"], ["6.png", "7.png"]]}
COPIES = {3: 1, 7: 6}
BOX_TABLE = {"image": "filename", "label": "class", "x0": "xmin", "y0": "ymin", "x1": "xmax", "y1": "ymax",
             "format": "xyxy"}
VALUES = {"T": "thalami", "NT": "nuchal translucency", "NB": "nasal bone"}


def _xlsx(path: Path, rows: list[list]) -> None:
    """Minimal workbook with inline strings (the parts ram_common.read_xlsx reads)."""
    def ref(c, r):
        s = ""
        c += 1
        while c:
            c, k = divmod(c - 1, 26)
            s = chr(65 + k) + s
        return f"{s}{r}"
    body = "".join(f'<row r="{i + 1}">' + "".join(f'<c r="{ref(j, i + 1)}" t="inlineStr"><is><t>{v}</t></is></c>'
                                                  for j, v in enumerate(row)) + "</row>" for i, row in enumerate(rows))
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    r = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("[Content_Types].xml", "<Types/>")
        z.writestr("xl/workbook.xml", f'<workbook xmlns="{ns}" xmlns:r="{r}"><sheets><sheet name="Sheet1" sheetId="1" '
                                      f'r:id="rId1"/></sheets></workbook>')
        z.writestr("xl/_rels/workbook.xml.rels", '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/'
                                                 'relationships"><Relationship Id="rId1" Target="worksheets/sheet1.xml"/>'
                                                 '</Relationships>')
        z.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="{ns}"><sheetData>{body}</sheetData></worksheet>')


HEADER = ["filename", "width", "height", "class", "xmin", "ymin", "xmax", "ymax"]
ROWS = [["0.png", 40, 30, "T", 1, 2, 11, 12], ["0.png", 40, 30, "NT", 20, 5, 30, 9],
        ["1.png", 40, 30, "NB", 3, 3, 9, 8], ["3.png", 40, 30, "NB", 3, 3, 9, 8],
        ["6.png", 40, 30, "T", 5, 5, 15, 15], ["7.png", 40, 30, "NT", 5, 5, 15, 15],
        ["8.png", 40, 30, "UNREAD", 0, 0, 1, 1],                       # the test copy: skipped unread
        ["12.png", 40, 30, "UNREAD", 0, 0, 1, 1]]                      # a test frame: skipped unread


def make_raw(tmp: Path, rows=ROWS, frames=None) -> Path:
    raw = tmp / "raw"
    d = raw / "_downloads"
    d.mkdir(parents=True)
    for n in frames if frames is not None else [n for n in range(10) if n != 8]:
        src = COPIES.get(n, n)
        Image.fromarray(np.full((30, 40, 3), 10 + 20 * src, np.uint8)).save(d / f"{n}.png")
        (d / f"{n}.png.done").write_text("{}")
    _xlsx(d / m.XLSX, [HEADER] + rows)
    return raw


def entry(base: dict, **over) -> dict:
    e = copy.deepcopy(base)
    for k in ("box_table", "label_values", "rows_outside_training", "expected_kept_counts", "files_list",
              "text_blackout"):
        e["adapter_args"].pop(k, None)
    e["adapter_args"].update({**ARGS, **over})
    return e


def blackout_spec(path: Path, frames: dict) -> dict:
    """A status-bar list file ({'frames': {name: y1}}) at an absolute path and its text_blackout spec."""
    path.write_text(json.dumps({"frames": frames}))
    return {"list": str(path), "sha256": __import__("hashlib").sha256(path.read_bytes()).hexdigest()}


def run(base: dict, raw: Path, **over):
    stats = Counter()
    if "text_blackout" not in over:                       # the synthetic release has no status bar: an empty list
        over["text_blackout"] = blackout_spec(raw.parent / "no_bars.json", {})
    return list(iter_dataset(entry(base, **over), raw, raw.parent / "work", stats, source="raw")), stats


# ---- plane ----------------------------------------------------------------------------------------------------------
def test_plane_labels_come_from_the_folder_ranges(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = run(P, raw, expected_kept_counts={"Standard": 5, "Non-standard": 2})
    got = {r["relpath"]: r["labels"] for r in recs}
    assert got == {"_downloads/0.png": ["Standard"], "_downloads/1.png": ["Standard"], "_downloads/2.png": ["Standard"],
                   "_downloads/4.png": ["Standard"], "_downloads/5.png": ["Standard"],
                   "_downloads/6.png": ["Non-standard"], "_downloads/9.png": ["Non-standard"]}
    assert all(r["group"] == r["relpath"] and r["size"] == [40, 30] and r["official_split"] == "train" for r in recs)
    assert st["drop:identical_copy"] == 2 and st["identical_groups"] == 2


def test_plane_kept_counts_are_checked(tmp_path):
    raw = make_raw(tmp_path)
    with pytest.raises(AdapterError, match="expected_kept_counts"):
        run(P, raw, expected_kept_counts={"Standard": 6, "Non-standard": 2})


# ---- structures -----------------------------------------------------------------------------------------------------
def test_structures_refuse_until_the_member_review(tmp_path):
    raw = make_raw(tmp_path)
    for over in ({}, {"box_table": BOX_TABLE}, {"label_values": VALUES}):
        with pytest.raises(AdapterError, match="member review"):
            run(S, raw, **over)


def test_structures_join_boxes_and_skip_test_rows_unread(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = run(S, raw, box_table=BOX_TABLE, label_values=VALUES, rows_outside_training=2)
    by = {r["relpath"]: r for r in recs}
    # 1.png = 3.png carry the same label set: the first is kept; 6.png / 7.png differ: both dropped
    assert set(by) == {"_downloads/0.png", "_downloads/1.png"}
    r0 = by["_downloads/0.png"]
    assert r0["labels"] == ["nuchal translucency", "thalami"]
    assert r0["box_labels"] == ["nuchal translucency", "thalami"] and r0["boxes"] == [[20, 5, 10, 4], [1, 2, 10, 10]]
    assert r0["count"] == 2 and by["_downloads/1.png"]["boxes"] == [[3, 3, 6, 5]]
    assert st["rows_outside_training"] == 2 and st["drop:identical_label_conflict"] == 2
    assert st["frames_without_boxes"] == 9 - 5


@pytest.mark.parametrize("problem", ["outside_count", "unknown_class", "empty_box", "outside_box", "columns",
                                     "unknown_frame", "name"])
def test_structures_drift_raises(tmp_path, problem):
    rows, over = [list(r) for r in ROWS], {}
    if problem == "outside_count":
        over["rows_outside_training"] = 3
    elif problem == "unknown_class":
        rows[0][3] = "CM"
    elif problem == "empty_box":
        rows[0][6] = 1
    elif problem == "outside_box":
        rows[0][6] = 45
    elif problem == "unknown_frame":
        rows.append(["99.png", 40, 30, "T", 1, 1, 5, 5])
    elif problem == "name":
        rows.append(["frame_x.png", 40, 30, "T", 1, 1, 5, 5])
    raw = make_raw(tmp_path, rows=rows)
    table = dict(BOX_TABLE, x1="xmaxx") if problem == "columns" else BOX_TABLE
    with pytest.raises(AdapterError):
        run(S, raw, box_table=table, label_values=VALUES, **({"rows_outside_training": 2} | over))


def test_structures_clip_boxes_within_the_tolerance_and_read_xywh(tmp_path):
    rows = [["0.png", 40, 30, "T", -1, 0, 41, 30], ["2.png", 40, 30, "NB", 2, 2, 5, 6]]
    raw = make_raw(tmp_path, rows=rows)
    recs, st = run(S, raw, box_table=BOX_TABLE, label_values=VALUES, rows_outside_training=0)
    assert {r["relpath"]: r["boxes"] for r in recs}["_downloads/0.png"] == [[0, 0, 40, 30]] and st["clipped_box"] == 1
    xywh = dict(BOX_TABLE, format="xywh", w="xmax", h="ymax")
    del xywh["x1"], xywh["y1"]
    recs, _ = run(S, raw, box_table=xywh, label_values=VALUES, rows_outside_training=0)
    assert {r["relpath"]: r["boxes"] for r in recs}["_downloads/2.png"] == [[2, 2, 5, 6]]


# ---- layout ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("problem", ["test_frame", "test_copy", "missing", "unexpected", "split_dir", "outside_folders"])
def test_layout_drift_raises(tmp_path, problem):
    raw = make_raw(tmp_path)
    d = raw / "_downloads"
    if problem == "test_frame":
        Image.fromarray(np.zeros((30, 40, 3), np.uint8)).save(d / "11.png")
    elif problem == "test_copy":
        Image.fromarray(np.zeros((30, 40, 3), np.uint8)).save(d / "8.png")
    elif problem == "missing":
        (d / "5.png").unlink()
    elif problem == "unexpected":
        (d / "notes.txt").write_text("x")
    elif problem == "split_dir":
        (raw / "External Test Set").mkdir()
    else:
        Image.fromarray(np.zeros((30, 40, 3), np.uint8)).save(d / "20.png")
    with pytest.raises(AdapterError):
        run(P, raw)


def test_hidden_bookkeeping_files_are_skipped(tmp_path):
    """`download --local` writes _downloads/.manual_index.json and an interrupted placement leaves .mendeley_staging/:
    both are skipped (every release name is '<n>.png'), while a visible stray file still raises."""
    raw = make_raw(tmp_path)
    d = raw / "_downloads"
    (d / ".manual_index.json").write_text("{}")
    (d / ".mendeley_staging").mkdir()
    (d / ".mendeley_staging" / ".11.png.123.part").write_bytes(b"x")
    recs, _ = run(P, raw)
    assert len(recs) == 7
    (d / "manual_index.json").write_text("{}")
    with pytest.raises(AdapterError, match="unexpected file"):
        run(P, raw)


# ---- the burned-in status bar (adapter_args.text_blackout) ---------------------------------------------------------
def test_status_bar_rows_are_blacked_out_in_a_derived_copy(tmp_path):
    raw = make_raw(tmp_path)
    spec = blackout_spec(tmp_path / "bars.json", {"0.png": 5, "9.png": 3})
    recs, st = run(P, raw, text_blackout=spec)
    by = {r["relpath"]: r for r in recs}
    assert st["text_blackout_frames"] == 2
    r0 = by["_downloads/0.png"]
    assert Path(r0["image"]).parent == raw / "_derived" / "text_blackout" / spec["sha256"][:12]
    assert r0["group"] == "_downloads/0.png" and r0["size"] == [40, 30]   # relpath, group and size of the raw frame
    a = np.asarray(Image.open(r0["image"]))
    src = np.asarray(Image.open(raw / "_downloads" / "0.png").convert("RGB"))
    assert (a[:5] == 0).all() and np.array_equal(a[5:], src[5:])
    meta = json.loads(Image.open(r0["image"]).info[m.BLACKOUT_KEY])
    assert meta == {"v": m.BLACKOUT_VERSION, "src_sha256": m.sha256_file(raw / "_downloads" / "0.png"), "y1": 5}
    assert by["_downloads/2.png"]["image"] == str(raw / "_downloads" / "2.png")    # an unlisted frame: the raw file
    mtime = Path(r0["image"]).stat().st_mtime_ns
    recs, _ = run(P, raw, text_blackout=spec)                                      # an up-to-date copy is reused
    assert Path({r["relpath"]: r for r in recs}["_downloads/0.png"]["image"]).stat().st_mtime_ns == mtime


@pytest.mark.parametrize("problem", ["missing_spec", "sha256", "unknown_frame", "test_copy", "bad_height"])
def test_status_bar_list_drift_raises(tmp_path, problem):
    raw = make_raw(tmp_path)
    spec = blackout_spec(tmp_path / "bars.json", {"0.png": 5})
    if problem == "missing_spec":
        spec = None
    elif problem == "sha256":
        spec = dict(spec, sha256="0" * 64)
    elif problem == "unknown_frame":
        spec = blackout_spec(tmp_path / "bars.json", {"20.png": 5})
    elif problem == "test_copy":
        spec = blackout_spec(tmp_path / "bars.json", {"8.png": 5})
    else:
        spec = blackout_spec(tmp_path / "bars.json", {"0.png": 0})
    with pytest.raises(AdapterError, match="text_blackout"):
        run(P, raw, text_blackout=spec)


def test_a_box_starting_inside_a_band_raises(tmp_path):
    raw = make_raw(tmp_path)
    ok = blackout_spec(tmp_path / "ok.json", {"0.png": 2})          # 0.png's boxes start at rows 2 and 5
    recs, st = run(S, raw, box_table=BOX_TABLE, label_values=VALUES, rows_outside_training=2, text_blackout=ok)
    assert st["text_blackout_frames"] == 1 and len(recs) == 2
    bad = blackout_spec(tmp_path / "bad.json", {"0.png": 3})
    with pytest.raises(AdapterError, match="inside its text_blackout band"):
        run(S, raw, box_table=BOX_TABLE, label_values=VALUES, rows_outside_training=2, text_blackout=bad)


def test_committed_status_bar_list():
    """The reviewed list of 2026-12-07: 354 training frames (never a test frame or the test copy 1290.png), band heights
    within the bars' extent, the corrections of the review, and its sha256 pinned in both registry entries."""
    import hashlib
    path = Path(m.__file__).resolve().parents[2] / "fetch_lists" / "fetus_framework_text_blackout.json"
    data = json.loads(path.read_text())
    frames = data["frames"]
    assert data["n_frames"] == len(frames) == 354 and data["dataset"] == "n2rbrb9t4f"
    nums = [int(k[:-4]) for k in frames]
    assert all(k == f"{n}.png" for k, n in zip(frames, nums)) and len(set(nums)) == len(nums)
    assert all(0 <= n <= 1371 and n != 1290 for n in nums)                   # training frames only
    assert all(isinstance(v, int) and 12 <= v <= 64 for v in frames.values())
    assert frames["991.png"] == 14 and frames["695.png"] == 24 and frames["1283.png"] == 64 and "1117.png" not in frames
    assert sum(data["kinds"].values()) == 354
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    for e in (S, P):
        assert e["adapter_args"]["text_blackout"] == {"list": "fetch_lists/fetus_framework_text_blackout.json",
                                                      "sha256": digest}


def test_bad_ranges_raise(tmp_path):
    raw = make_raw(tmp_path)
    with pytest.raises(AdapterError, match="overlaps"):
        run(P, raw, test_ranges=[[9, 13]])
    with pytest.raises(AdapterError, match="test_ranges"):
        run(P, raw, test_ranges=[])
    with pytest.raises(AdapterError, match="two folders"):
        run(P, raw, folders=FOLDERS + [{"folder": "x", "first": 3, "last": 3, "plane": "Standard"}])


def test_no_usable_split_reads_nothing(tmp_path, monkeypatch):
    raw = make_raw(tmp_path)
    e = entry(P)
    e["split"]["use"] = ["val"]
    monkeypatch.setattr(m, "scan", lambda *a, **k: pytest.fail("the release was listed"))
    monkeypatch.setattr(m, "sha256_file", lambda p: pytest.fail("a frame was hashed"))
    assert list(iter_dataset(e, raw, tmp_path / "work", Counter(), source="raw")) == []


def test_mode_is_required(tmp_path):
    raw = make_raw(tmp_path)
    with pytest.raises(AdapterError, match="mode"):
        run(P, raw, mode="boxes")


# ---- the listed sha256 --------------------------------------------------------------------------------------------
def test_frames_must_carry_the_listed_sha256(tmp_path, monkeypatch):
    raw = make_raw(tmp_path)
    digests = {f.name: m.sha256_file(f) for f in (raw / "_downloads").glob("*.png")}
    monkeypatch.setattr(m, "listed_sha256", lambda a: dict(digests))
    recs, _ = run(P, raw, files_list="x.json")
    assert len(recs) == 7
    monkeypatch.setattr(m, "listed_sha256", lambda a: {**digests, "5.png": "0" * 64})
    with pytest.raises(AdapterError, match="files_list"):
        run(P, raw, files_list="x.json")


# ---- the file list and its placement (fetch_lists/fetus_framework_files.py) ---------------------------------------
from data_engine.download import _excluded, _extract_cfg                       # noqa: E402
from data_engine.fetch_lists import fetus_framework_files as ff                # noqa: E402
from data_engine.guard import ComplianceError                                  # noqa: E402

TRAIN = [n for n in range(1372) if n != 1290]
TEST_NAMES = [f"{n}.png" for n in range(1372, 1684)]


def fake_api(drop_test_copy_sha: bool = False):
    """A synthetic API record + folders listing with the release's layout (every frame of every folder)."""
    root = {"id": "r", "name": ff.ROOT}
    folders, fid = [root], {}
    for path in list(ff.TRAIN) + list(ff.TEST):
        parent = "r"
        for i, part in enumerate(path.split("/")):
            key = "/".join(path.split("/")[: i + 1])
            if key not in fid:
                fid[key] = f"f{len(fid)}"
                folders.append({"id": fid[key], "name": part, "parent_id": parent})
            parent = fid[key]
    files = [{"filename": ff.WORKBOOK, "id": "wb", "size": 10, "content_details": {"sha256_hash": "w" * 64}}]
    for path, (lo, hi) in list(ff.TRAIN.items()) + list(ff.TEST.items()):
        for n in range(lo, hi + 1):
            sha = f"{n:064d}"
            if n == 1660 and not drop_test_copy_sha:
                sha = f"{1290:064d}"
            files.append({"filename": f"{n}.png", "id": f"id{n}", "size": 100 + n, "folder_id": fid[path],
                          "content_details": {"sha256_hash": sha}})
    return {"id": ff.DATASET, "version": 1, "files": files, "data_licence": {"short_name": "CC BY 4.0"}}, folders


def test_select_lists_the_training_frames_and_the_workbook_only():
    data = ff.select(*fake_api())
    names = [f["name"] for f in data["files"]]
    assert names == [ff.WORKBOOK] + [f"{n}.png" for n in TRAIN] and data["n_files"] == 1372
    assert not set(names) & set(TEST_NAMES) and "1290.png" not in names
    assert ff.entries_of(ff.WORKBOOK) == [ff.STRUCTURES] and ff.entries_of("5.png") == [ff.PLANE, ff.STRUCTURES]
    assert ff.folder_of("1061.png").endswith("/Non-standard") and ff.folder_of(ff.WORKBOOK) == ""


@pytest.mark.parametrize("problem", ["copy_changed", "missing_frame", "moved_frame", "version", "extra_file"])
def test_select_refuses_layout_drift(problem):
    rec, folders = fake_api(drop_test_copy_sha=problem == "copy_changed")
    if problem == "missing_frame":
        rec["files"] = [f for f in rec["files"] if f["filename"] != "17.png"]
    elif problem == "moved_frame":
        f = next(f for f in rec["files"] if f["filename"] == "1400.png")
        f["folder_id"] = next(x["id"] for x in folders if x["name"] == "Standard")     # into a training folder
    elif problem == "version":
        rec["version"] = 2
    elif problem == "extra_file":
        rec["files"].append({"filename": "readme.txt", "id": "x", "size": 1, "content_details": {"sha256_hash": "x"}})
    with pytest.raises(ValueError):
        ff.select(rec, folders)


def test_committed_list_matches_the_registration():
    data = ff.load()
    names = [f["name"] for f in data["files"]]
    assert names == [ff.WORKBOOK] + [f"{n}.png" for n in TRAIN]
    assert data["n_files"] == 1372 and data["bytes"] == 312077834 and data["dataset"] == "n2rbrb9t4f"
    assert data["sha256_of_names"] == "97a3feb1e4c2057ec903c741a6abf70f386b6e9430e18a850fb6f6b11f269b97"
    assert all(re.fullmatch(r"[0-9a-f]{64}", f["sha256"]) and re.fullmatch(r"[0-9a-f-]{36}", f["file_id"])
               for f in data["files"])
    sha = {f["name"]: f["sha256"] for f in data["files"]}
    assert sha["134.png"] == sha["458.png"] and sha["1104.png"] == sha["1105.png"]
    assert len(set(sha.values())) == len(sha) - 2                     # no other identical pair among the listed files
    assert sha[ff.WORKBOOK] == "e0845ae267ae34b7e691da4796657f29588dae2bd610ab98ea20f194b7f06787"
    assert list(data["not_fetched"]) == ["1290.png"]


def test_fetch_config_globs_stop_test_frames_and_pass_the_listed_files():
    x = _extract_cfg("fetus_framework")
    assert x["manual_reviewed"] is True
    assert not [n for n in [ff.WORKBOOK] + [f"{n}.png" for n in TRAIN] if _excluded(n, x["exclude"])]
    assert all(_excluded(n, x["exclude"]) for n in TEST_NAMES + ["1290.png", "Internal Test Set/1600.png", "a.zip"])


def _ledger(approved: set[str], entries: dict) -> dict:
    from data_engine.registry.ledger import row_for
    rows = {}
    for eid in ff.ENTRIES:
        r = row_for(entries[eid])
        if eid in approved:
            r.update(status="approved", approved_by="tester", approved_date="2026-12-04")
        rows[eid] = r
    return rows


def _listing():
    data = ff.select(*fake_api())
    data["files"] = data["files"][:4]                                   # the workbook and frames 0-2
    return data


def test_place_refuses_without_an_approved_row(tmp_path):
    entries = {"fetus_framework_plane": P, "fetus_framework_structures": S}
    with pytest.raises(ComplianceError, match="nothing is placed"):
        ff.place(tmp_path, listing=_listing(), ledger=_ledger(set(), entries), entries=entries,
                 fetch=lambda rec, stage: pytest.fail("a file was requested"))


def test_place_fetches_the_files_of_approved_entries_and_checks_them(tmp_path):
    entries = {"fetus_framework_plane": P, "fetus_framework_structures": S}
    listing = _listing()
    body = {r["name"]: b"x" * r["bytes"] for r in listing["files"]}
    for r in listing["files"]:
        r["sha256"] = __import__("hashlib").sha256(body[r["name"]]).hexdigest()
    listing["files"][2]["sha256"] = "0" * 64                            # 1.png: a wrong checksum is rejected
    got = []

    def fetch(rec, stage):
        got.append(rec["name"])
        out = stage / ("." + rec["name"])
        out.write_bytes(body[rec["name"]])
        return out
    res = ff.place(tmp_path, listing=listing, ledger=_ledger({"fetus_framework_plane"}, entries), entries=entries,
                   fetch=fetch)
    assert res["approved_entries"] == ["fetus_framework_plane"] and sorted(got) == ["0.png", "1.png", "2.png"]
    assert res["placed"] == 2 and list(res["rejected"]) == ["1.png"]
    drop = tmp_path / "fetus_framework" / "_downloads"
    assert sorted(p.name for p in drop.iterdir()) == ["0.png", "2.png"]   # the workbook is the structures entry's
    log = [json.loads(x) for x in (tmp_path / "fetus_framework" / "download_log.jsonl").read_text().splitlines()]
    assert {x["file"] for x in log} == {"0.png", "1.png", "2.png"} and all(x["method"] == "mendeley_file_placement"
                                                                          for x in log)
    res = ff.place(tmp_path, listing=listing, ledger=_ledger({"fetus_framework_plane"}, entries), entries=entries,
                   fetch=fetch, dry_run=True)
    assert res["to_fetch"] == 1                                         # only the rejected file is left


def test_place_never_requests_a_test_frame_or_the_test_copy(tmp_path):
    entries = {"fetus_framework_plane": P, "fetus_framework_structures": S}
    for name in ("1400.png", "1290.png"):
        listing = _listing()
        listing["files"].append({"name": name, "file_id": "z", "bytes": 1, "sha256": "0" * 64})
        if name == "1290.png":
            listing["not_fetched"] = {"1290.png": "copy"}
        with pytest.raises(ComplianceError):
            ff.place(tmp_path, listing=listing, ledger=_ledger({"fetus_framework_plane"}, entries), entries=entries,
                     fetch=lambda rec, stage: pytest.fail("a file was requested"))


# ---- registry -----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("e", [S, P], ids=["structures", "plane"])
def test_registry_route_is_the_ledger_gated_list(e):
    (ref,) = e["source"]["download"]
    assert ref["method"] == "manual" and ref["ref"] == "https://data.mendeley.com/datasets/n2rbrb9t4f/1"
    assert "fetus_framework_files place" in ref["needs_human"] and "AFTER THE LEDGER STAMP ONLY" in ref["needs_human"]
    assert ref["bytes"] == (312077834 if e is S else 311731149)
    assert e["source"]["download_group"] == "fetus_framework" and e["split"]["use"] == ["train"]
    assert e["adapter_args"]["files_list"] == "fetch_lists/fetus_framework_files.json"
    assert e["license"]["tier"] == "A" and e["license"]["needs_human"].startswith("(0) LEDGER STAMP PENDING")
    assert "Stamp line:" in e["license"]["needs_human"]
    from data_engine.registry.ledger import _hosts, row_for
    assert _hosts(e) == ["data.mendeley.com"] and len(row_for(e)["download_refs"]) < 200


def test_registry_entries_share_layout_groups_and_holdout():
    for k in ("folders", "test_ranges", "not_fetched", "expected_files", "identical_groups", "files_dir", "files_list",
              "text_blackout"):
        assert S["adapter_args"][k] == P["adapter_args"][k], k
    assert "holdout_frac" not in S["adapter_args"] and "holdout_frac" not in P["adapter_args"]
    a = P["adapter_args"]
    assert a["mode"] == "plane" and S["adapter_args"]["mode"] == "structures"
    assert a["test_ranges"] == [[1372, 1683]] and list(a["not_fetched"]) == ["1290.png"] and a["expected_files"] == 1371
    assert {f["folder"]: (f["first"], f["last"]) for f in a["folders"]} == {k: tuple(v) for k, v in ff.TRAIN.items()}
    assert {f["folder"]: f["plane"] for f in a["folders"]} == {k: k.rsplit("/", 1)[1] for k in ff.TRAIN}
    assert a["identical_groups"] == [["134.png", "458.png"], ["1104.png", "1105.png"]]
    assert a["expected_kept_counts"] == {"Standard": 1060, "Non-standard": 309}
    assert {lab["native"] for lab in P["labels"]} == {"Standard", "Non-standard"}
    assert [lab["native"] for lab in S["labels"]] == ["thalami", "midbrain", "palate", "4th ventricle", "cisterna magna",
                                                      "nuchal translucency", "nasal tip", "nasal skin", "nasal bone"]
    assert {t["type"] for t in S["tasks"]} == {"grounded_box", "detection"}
    assert P["split"]["disclosure"] == S["split"]["disclosure"]


def test_member_review_of_the_workbook():
    """The member review of 2026-12-07: the workbook's columns (h = row, w = column), its nine class strings mapped to
    the registry's nine natives ('IT' the 4th ventricle), the 624 test-frame rows and the kept frames per structure."""
    a = S["adapter_args"]
    assert a["box_table"] == {"sheet": "ObjectDetection", "image": "fname", "label": "structure", "x0": "w_min",
                              "y0": "h_min", "x1": "w_max", "y1": "h_max", "format": "xyxy",
                              "image_pattern": "(?P<n>\\d+)\\.png"}
    assert sorted(a["label_values"].values()) == sorted(lab["native"] for lab in S["labels"])
    assert a["label_values"]["IT"] == "4th ventricle" and a["label_values"]["NT"] == "nuchal translucency"
    assert a["label_values"]["CM"] == "cisterna magna" and len(a["label_values"]) == 9
    assert a["rows_outside_training"] == 624
    assert set(a["expected_kept_counts"]) == {lab["native"] for lab in S["labels"]}
    assert a["expected_kept_counts"]["thalami"] == 1048 and a["expected_kept_counts"]["nasal skin"] == 780
    assert re.fullmatch(a["box_table"]["image_pattern"], "1371.png") and not re.fullmatch(a["box_table"]["image_pattern"], "1371")


# ---- the build of 2026-12-07: the compact caches (numbers only; no image is shown) ----------------------------------
@pytest.mark.parametrize("e", [S, P], ids=["structures", "plane"])
def test_real_cache_matches_verified_counts_and_carries_no_status_bar(e):
    import hashlib
    from collections import defaultdict
    from data_engine.adapters.core import compact_root
    cache = compact_root() / e["id"]
    if not (cache / "records.jsonl").is_file():
        pytest.skip("Fetus Framework cache not built")
    recs = [json.loads(x) for x in (cache / "records.jsonl").read_text().splitlines()]
    vc = e["adapter_args"]["verified_counts"]
    assert dict(Counter(r["split"] for r in recs)) == vc["records"]
    groups = defaultdict(set)
    for r in recs:
        groups[r["split"]].add(r["group"])
    assert {k: len(v) for k, v in groups.items()} == vc["groups"] and not groups["train"] & groups["holdout"]
    for lab in e["labels"]:                               # records holding each label, per split
        assert dict(Counter(r["split"] for r in recs if lab["native"] in r["labels"])) == vc[lab["native"]]
    assert {r["official_split"] for r in recs} == {"train"}
    nums = {int(Path(r["relpath"]).stem) for r in recs}
    assert all(0 <= n <= 1371 and n != 1290 for n in nums) and not nums & {458, 1105}
    if e is S:
        assert sum(len(r["boxes"]) for r in recs) == vc["boxes"] and not nums & {134, 1104}
    path = Path(m.__file__).resolve().parents[2] / e["adapter_args"]["text_blackout"]["list"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == e["adapter_args"]["text_blackout"]["sha256"]
    bands = json.loads(path.read_text())["frames"]
    banded = [r for r in recs if Path(r["relpath"]).name in bands]
    assert len(banded) == vc["text_blackout_frames"]
    for r in banded:                                      # the cached image is the copy with the bar rows at 0
        assert "/_derived/text_blackout/" in r["image_source"]
        a = np.asarray(Image.open(cache / r["image"]).convert("RGB"))
        assert not a[:bands[Path(r["relpath"]).name]].any()
    manifest = json.loads((cache / "manifest.json").read_text())
    assert manifest["verified"]["ok"] and manifest["n_errors"] == 0
