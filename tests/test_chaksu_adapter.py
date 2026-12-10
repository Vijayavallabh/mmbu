"""Chákṣu adapter (chaksu_glaucoma) and its member-list builder: the adapter refuses to run without the decision columns
and values of the member review; photographs join their majority decision on the case-insensitive stem, or on the stem
that adapter_args.image_name_pattern takes from the release's '<stem>.<ext>-<stem>-1.<ext>' names; rows naming no
training photograph are skipped unread and counted against rows_outside_training; the decision must be the experts'
majority; the layout checks; the identical-photograph rule (photographs hashed at build time; one copy kept when the two
decisions agree, none when they differ; the groups must match the registry's record); the text black-out (rectangles set
to 0 in a derived copy on every photograph of a listed device, guarded against the field of view); the builder keeps
only the photographs and the six decision tables of the training archive (checked on the real member names), refuses a
Test folder or count drift, and stops at the ledger gate before any request; the registry entry and the fetch_config
rules."""
import copy
import json
import csv
import io
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, compact_root, iter_dataset, raw_available
from data_engine.adapters.custom import chaksu as m
from data_engine.download import _excluded, _extract_cfg, names_sha256, raw_dir
from data_engine.fetch_lists import chaksu_members as cm
from data_engine.guard import ComplianceError
from data_engine.registry.ledger import DATASETS

E = yaml.safe_load((DATASETS / "chaksu_glaucoma.yaml").read_text())
COLS = {"image": "Images", "decision": "Majority Decision"}               # synthetic tables (the release: RELEASE_ARGS)
VALUES = {"GLAUCOMA SUSPECT": "Glaucoma suspect", "NORMAL": "Normal"}
PHOTOS = {"Bosch": ["Image1.JPG", "P7_Image2.JPG"], "Forus": ["13.png"], "Remidio": ["IMG_2459.JPG", "37749.jpg"]}
DECISIONS = {"Bosch": [("Image1.jpg", "NORMAL"), ("P7_Image2", "GLAUCOMA SUSPECT")], "Forus": [("13.png", "NORMAL")],
             "Remidio": [("img_2459.JPG", "GLAUCOMA SUSPECT"), ("37749.jpg", "NORMAL")]}


def write_table(path: Path, rows, header=("Images", "Expert 1", "Majority Decision")) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for name, dec in rows:
            w.writerow([name, dec, dec])


TABLES = {dev: f"6.0_Glaucoma_Decision/Majority/{dev}.csv" for dev in PHOTOS}   # synthetic table paths
BLACKOUT = {"frames": {"Bosch": {"7x5": [[0, 0, 1, 1]]}}, "guard_px": 0, "jpeg_quality": 95}   # no field of view here


def make_raw(tmp: Path, photos=PHOTOS, decisions=DECISIONS, copies=None) -> Path:
    """Distinct photographs per device and name; copies {'<device>/<name>': '<device>/<name>'} then copies the bytes."""
    raw = tmp / "raw"
    images = raw / "Train" / "1.0_Original_Fundus_Images"
    for k, (dev, names) in enumerate(photos.items()):
        d = images / dev
        d.mkdir(parents=True)
        for i, n in enumerate(names):
            Image.fromarray(np.full((5, 7, 3), 30 * (i + 1) + 7 * k, np.uint8)).save(
                d / n, format="PNG" if n.endswith("png") else "JPEG")
    for dst, src in (copies or {}).items():
        (images / dst).write_bytes((images / src).read_bytes())
    for dev, rows in decisions.items():
        write_table(raw / "Train" / TABLES[dev], rows)
    return raw


def entry(**over) -> dict:
    e = copy.deepcopy(E)
    e["adapter_args"].update({"devices": {k: len(v) for k, v in PHOTOS.items()}, "decision_columns": COLS,
                              "decision_files": TABLES, "label_values": VALUES, "expert_columns": None,
                              "image_name_pattern": None, "rows_outside_training": None, "expected_counts": None,
                              "identical_groups": [], "expected_kept_counts": None, "text_blackout": BLACKOUT, **over})
    return e


def run(raw: Path, **over):
    stats = Counter()
    return list(iter_dataset(entry(**over), raw, raw.parent / "work", stats, source="raw")), stats


def test_refuses_until_the_member_review(tmp_path):
    raw = make_raw(tmp_path)
    for over in ({"decision_columns": None}, {"label_values": None}):     # the registry before the member review
        with pytest.raises(AdapterError, match="member review"):
            list(iter_dataset(entry(**over), raw, tmp_path / "work", Counter(), source="raw"))


def test_records_join_on_the_case_insensitive_stem(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = run(raw)
    got = {r["relpath"].split("/", 2)[2]: r["labels"][0] for r in recs}
    assert got == {"Bosch/Image1.JPG": "Normal", "Bosch/P7_Image2.JPG": "Glaucoma suspect",
                   "Forus/13.png": "Normal", "Remidio/37749.jpg": "Normal",
                   "Remidio/IMG_2459.JPG": "Glaucoma suspect"}
    assert all(r["relpath"].startswith("Train/1.0_Original_Fundus_Images/") for r in recs)
    assert {r["split"] for r in recs} == {"train"} and all(r["group"] == r["relpath"] for r in recs)
    assert all(r["size"] == [7, 5] for r in recs) and st["device:Remidio"] == 2
    recs, _ = run(raw, expected_counts={"Glaucoma suspect": 2, "Normal": 3})
    assert len(recs) == 5


@pytest.mark.parametrize("problem", ["unknown_value", "missing_row", "extra_row", "duplicate_row", "stem_clash",
                                     "device_count", "columns", "testdir", "counts", "filetype", "devices"])
def test_drift_raises(tmp_path, problem):
    decisions = copy.deepcopy(DECISIONS)
    over = {}
    if problem == "unknown_value":
        decisions["Forus"] = [("13.png", "SUSPECT")]
    elif problem == "missing_row":
        decisions["Remidio"] = decisions["Remidio"][:1]
    elif problem == "extra_row":
        decisions["Forus"] = decisions["Forus"] + [("99.png", "NORMAL")]
    elif problem == "duplicate_row":
        decisions["Forus"] = decisions["Forus"] * 2
    raw = make_raw(tmp_path, decisions=decisions)
    tables = raw / "Train" / "6.0_Glaucoma_Decision" / "Majority"
    if problem == "stem_clash":
        d = raw / "Train" / "1.0_Original_Fundus_Images" / "Forus"
        (d / "13.jpg").write_bytes((d / "13.png").read_bytes())
    elif problem == "device_count":
        over = {"devices": {**{k: len(v) for k, v in PHOTOS.items()}, "Bosch": 3}}
    elif problem == "columns":
        write_table(tables / "Bosch.csv", DECISIONS["Bosch"], header=("Image", "Expert 1", "Decision"))
    elif problem == "testdir":
        (raw / "Test" / "1.0_Original_Fundus_Images").mkdir(parents=True)
    elif problem == "counts":
        over = {"expected_counts": {"Glaucoma suspect": 3, "Normal": 2}}
    elif problem == "filetype":
        (raw / "Train" / "1.0_Original_Fundus_Images" / "Forus" / "notes.xls").write_bytes(b"x")
    elif problem == "devices":
        over = {"decision_files": {"Bosch": "6.0_Glaucoma_Decision/Majority/Bosch.csv"}}
    with pytest.raises(AdapterError):
        run(raw, **over)


def test_no_usable_split_reads_nothing(tmp_path, monkeypatch):
    raw = make_raw(tmp_path)
    e = entry()
    e["split"]["use"] = ["val"]
    monkeypatch.setattr(m, "read_decisions", lambda *a, **k: pytest.fail("a decision table was read"))
    monkeypatch.setattr(m, "sha256_file", lambda p: pytest.fail("a photograph was hashed"))
    assert list(iter_dataset(e, raw, tmp_path / "work", Counter(), source="raw")) == []


# Two identical Bosch pairs as in the release: Image102 = Image120 with equal decisions (one copy kept) and
# Image107 = Image128 with different decisions (both dropped).
DUP_PHOTOS = {"Bosch": ["Image102.JPG", "Image120.JPG", "Image107.JPG", "Image128.JPG", "Image5.JPG"],
              "Forus": ["13.png"], "Remidio": ["IMG_2459.JPG"]}
DUP_DECISIONS = {"Bosch": [("Image102", "NORMAL"), ("Image120", "NORMAL"), ("Image107", "NORMAL"),
                           ("Image128", "GLAUCOMA SUSPECT"), ("Image5", "GLAUCOMA SUSPECT")],
                 "Forus": [("13.png", "NORMAL")], "Remidio": [("IMG_2459.JPG", "GLAUCOMA SUSPECT")]}
DUP_COPIES = {"Bosch/Image120.JPG": "Bosch/Image102.JPG", "Bosch/Image128.JPG": "Bosch/Image107.JPG"}
DUP_GROUPS = [["Bosch/Image102.JPG", "Bosch/Image120.JPG"], ["Bosch/Image107.JPG", "Bosch/Image128.JPG"]]
DUP_ARGS = {"devices": {k: len(v) for k, v in DUP_PHOTOS.items()}, "identical_groups": DUP_GROUPS,
            "expected_counts": {"Glaucoma suspect": 3, "Normal": 4}}


# ---- the decision tables as released (member review 2026-12-03) ----------------------------------------------------
PATTERN = r"(?P<stem>[^.]+)\.(?P<ext>[A-Za-z]+)-(?P=stem)-1\.(?P=ext)"
EXPERTS = ["Expert.1", "Expert.2", "Expert.3", "Expert.4", "Expert.5"]
RELEASE_VALUES = {"NORMAL": "Normal", "GLAUCOMA SUSPECT": "Glaucoma suspect", "GLAUCOMA  SUSUPECT": "Glaucoma suspect"}
N, S, T = "NORMAL", "GLAUCOMA SUSPECT", "GLAUCOMA  SUSUPECT"


def write_release_table(path: Path, rows) -> None:
    """rows: (name as in the release, five expert votes, majority decision)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\r\n")
        w.writerow(["Images", *EXPERTS, "Majority Decision"])
        for name, votes, dec in rows:
            w.writerow([name, *votes, dec])


RELEASE_ROWS = {"Bosch": [("Image1.jpg-Image1-1.jpg", [N, S, N, T, N], N),
                          ("P7_Image2.jpg-P7_Image2-1.jpg", [S, S, N, T, N], S),
                          ("P10_Image2.jpg-P10_Image2-1.jpg", [S, S, S, T, T], "NOT READ")],   # no training photograph
                "Forus": [("13.jpg-13-1.jpg", [N, N, N, N, N], N)],
                "Remidio": [("IMG_2459.tif-IMG_2459-1.tif", [S, S, S, N, N], S),
                            ("37749.tif-37749-1.tif", [N, S, N, N, T], N)]}
RELEASE_ARGS = {"decision_columns": {"image": "Images", "decision": "Majority Decision"}, "expert_columns": EXPERTS,
                "image_name_pattern": PATTERN, "label_values": RELEASE_VALUES, "rows_outside_training": {"Bosch": 1},
                "expected_counts": {"Glaucoma suspect": 2, "Normal": 3}}


def release_raw(tmp: Path, rows=RELEASE_ROWS) -> Path:
    raw = make_raw(tmp, decisions={})
    for dev, r in rows.items():
        write_release_table(raw / "Train" / TABLES[dev], r)
    return raw


def test_release_tables_join_on_the_pattern_stem_and_skip_rows_without_a_training_photograph(tmp_path):
    recs, st = run(release_raw(tmp_path), **RELEASE_ARGS)
    got = {r["relpath"].split("/", 2)[2]: r["labels"][0] for r in recs}
    assert got == {"Bosch/Image1.JPG": "Normal", "Bosch/P7_Image2.JPG": "Glaucoma suspect",
                   "Forus/13.png": "Normal", "Remidio/37749.jpg": "Normal",
                   "Remidio/IMG_2459.JPG": "Glaucoma suspect"}
    assert st["decision_rows_outside_training"] == 1                   # its decision 'NOT READ' is never checked


@pytest.mark.parametrize("problem", ["outside_count", "not_majority", "unknown_expert_value", "name_format", "missing"])
def test_release_tables_drift_raises(tmp_path, problem):
    rows, over = copy.deepcopy(RELEASE_ROWS), dict(RELEASE_ARGS)
    if problem == "outside_count":
        over["rows_outside_training"] = {"Bosch": 2}
    elif problem == "not_majority":
        rows["Remidio"][1] = ("37749.tif-37749-1.tif", [S, S, S, N, T], N)
    elif problem == "unknown_expert_value":
        rows["Forus"][0] = ("13.jpg-13-1.jpg", [N, N, N, N, "SUSPECT"], N)
    elif problem == "name_format":
        rows["Forus"][0] = ("13.jpg-14-1.jpg", [N, N, N, N, N], N)
    else:
        rows["Remidio"] = rows["Remidio"][:1]
    with pytest.raises(AdapterError):
        run(release_raw(tmp_path, rows), **over)


def test_read_decisions_does_not_check_rows_outside_training(tmp_path):
    path = tmp_path / "t.csv"
    write_release_table(path, RELEASE_ROWS["Bosch"])
    dec, outside = m.read_decisions(path, RELEASE_ARGS["decision_columns"], RELEASE_VALUES, {"image1", "p7_image2"},
                                    re.compile(PATTERN), EXPERTS)
    assert dec == {"image1": "Normal", "p7_image2": "Glaucoma suspect"} and outside == 1


# ---- the text black-out ---------------------------------------------------------------------------------------------
def fundus_like(path: Path, w=60, h=40, text=True) -> None:
    """A lit disc (the field of view) on black, with white 'text' pixels in the top-left corner."""
    a = np.zeros((h, w, 3), np.uint8)
    yy, xx = np.ogrid[:h, :w]
    a[(xx - 40) ** 2 + (yy - 20) ** 2 <= 15 ** 2] = (150, 60, 30)
    if text:
        a[2:6, 2:12] = 255
    Image.fromarray(a).save(path, format="JPEG", quality=95)


def blackout_raw(tmp: Path) -> Path:
    raw = make_raw(tmp)
    images = raw / "Train" / "1.0_Original_Fundus_Images"
    fundus_like(images / "Remidio" / "IMG_2459.JPG")
    fundus_like(images / "Remidio" / "37749.jpg", text=False)
    return raw


SPEC = {"frames": {"Remidio": {"60x40": [[0, 0, 14, 8]]}}, "guard_px": 4, "jpeg_quality": 95}   # Bosch, Forus: raw


def test_text_blackout_blacks_out_every_photograph_of_a_listed_device(tmp_path):
    raw = blackout_raw(tmp_path)
    recs, st = run(raw, text_blackout=SPEC)
    by = {r["relpath"].split("/")[-1]: r for r in recs}
    for name in ("IMG_2459.JPG", "37749.jpg"):
        r = by[name]
        assert "_derived/text_blackout/" in r["image"] and r["image"].endswith(".jpg") and r["size"] == [60, 40]
        a = np.asarray(Image.open(r["image"]).convert("RGB"))
        assert a[0:8, 0:14].max() <= 8 and a[20, 40].max() > 100       # corner black, field of view kept
    assert by["13.png"]["image"].endswith("Forus/13.png")                  # not listed: the raw file
    assert by["Image1.JPG"]["image"].endswith("Bosch/Image1.JPG")
    assert st["text_blackout_images"] == 2 and st["text_blackout_text_images"] == 1   # the 2 Remidio photographs
    assert {r["relpath"] for r in recs} == {r["relpath"] for r in run(raw, text_blackout=SPEC)[0]}   # reused copies
    raw_bytes = (raw / "Train" / "1.0_Original_Fundus_Images" / "Remidio" / "IMG_2459.JPG").read_bytes()
    assert np.asarray(Image.open(io.BytesIO(raw_bytes)).convert("RGB"))[2:6, 2:12].min() > 150   # raw untouched


@pytest.mark.parametrize("problem", ["guard", "frame", "missing", "outside"])
def test_text_blackout_guards(tmp_path, problem):
    raw = blackout_raw(tmp_path)
    spec = copy.deepcopy(SPEC)
    if problem == "guard":                                                 # a rectangle too close to the field of view
        spec["frames"]["Remidio"]["60x40"] = [[0, 0, 30, 8]]
    elif problem == "frame":                                               # a listed device's frame without rectangles
        spec["frames"]["Remidio"] = {"61x40": [[0, 0, 14, 8]]}
    elif problem == "missing":
        spec = None
    else:
        spec["frames"]["Remidio"]["60x40"] = [[0, 0, 61, 8]]
    with pytest.raises(AdapterError):
        run(raw, text_blackout=spec)


def test_identical_photographs_keep_one_copy_when_the_decisions_agree(tmp_path):
    raw = make_raw(tmp_path, DUP_PHOTOS, DUP_DECISIONS, DUP_COPIES)
    recs, st = run(raw, **DUP_ARGS, expected_kept_counts={"Glaucoma suspect": 2, "Normal": 2})
    got = {r["relpath"].split("/", 2)[2]: r["labels"][0] for r in recs}
    assert got == {"Bosch/Image102.JPG": "Normal", "Bosch/Image5.JPG": "Glaucoma suspect",
                   "Forus/13.png": "Normal", "Remidio/IMG_2459.JPG": "Glaucoma suspect"}
    assert st["identical_groups"] == 2 and st["identical_label_conflict_groups"] == 1
    assert st["drop:identical_copy"] == 1 and st["drop:identical_label_conflict"] == 2 and st["device:Bosch"] == 2


@pytest.mark.parametrize("problem", ["unrecorded", "not_found", "missing_record", "kept_counts"])
def test_identical_photographs_must_match_the_record(tmp_path, problem):
    raw = make_raw(tmp_path, DUP_PHOTOS, DUP_DECISIONS, DUP_COPIES)
    over = dict(DUP_ARGS)
    if problem == "unrecorded":
        over["identical_groups"] = DUP_GROUPS[:1]
    elif problem == "not_found":
        over["identical_groups"] = DUP_GROUPS + [["Bosch/Image5.JPG", "Forus/13.png"]]
    elif problem == "missing_record":
        over["identical_groups"] = None
    else:
        over["expected_kept_counts"] = {"Glaucoma suspect": 3, "Normal": 2}
    with pytest.raises(AdapterError):
        run(raw, **over)


# ---- the member list -------------------------------------------------------------------------------------------------
def real_like_names(counts=cm.DEVICES) -> list[str]:
    """Member names in the real archive's form (central directory read 2026-12-02), with fewer annotation files."""
    names = ["Train/", "Train/1.0_Original_Fundus_Images/", "Train/1.0_Original_Fundus_Images/.DS_Store"]
    stems = {"Bosch": lambda i: f"Image{i}.JPG" if i % 9 else f"P{i}_Image1.JPG",
             "Forus": lambda i: f"{i}.png", "Remidio": lambda i: f"IMG_{2000 + i}.JPG" if i % 50 else f"{30000 + i}.jpg"}
    for dev, n in counts.items():
        names.append(f"Train/1.0_Original_Fundus_Images/{dev}/")
        names += [f"Train/1.0_Original_Fundus_Images/{dev}/{stems[dev](i)}" for i in range(1, n + 1)]
        names += [f"Train/2.0_Doctors_Annotations/Expert 1/{dev}/x{dev}.jpg",
                  f"Train/5.0_OD_OC_Mean_Median_Majority_STAPLE/{dev}/Disc/STAPLE/x.png",
                  f"Train/6.0_Glaucoma_Decision/Expert 1/{dev}.csv", f"Train/6.0_Glaucoma_Decision/Mean/{dev}.csv",
                  f"__MACOSX/Train/1.0_Original_Fundus_Images/{dev}/._x.JPG"]
    names += list(cm.TABLES) + ["Train/6.0_Glaucoma_Decision/Expert 5/.Rhistory",
                                "Train/6.0_Glaucoma_Decision/Expert 2/MajorityVsMeanVsMedian.pdf"]
    return names


def test_select_keeps_only_photographs_and_decision_tables():
    keep, counts = cm.select(real_like_names())
    assert len(keep) == sum(cm.DEVICES.values()) + 6 and counts["decision_tables"] == 6
    assert all(k.startswith("Train/1.0_Original_Fundus_Images/") or k in cm.TABLES for k in keep)
    assert not any("Expert" in k or "STAPLE" in k or "MACOSX" in k or "DS_Store" in k for k in keep)
    assert {f"photographs_{d}": n for d, n in cm.DEVICES.items()}.items() <= counts.items()


@pytest.mark.parametrize("problem", ["test_member", "count", "table", "device", "filetype"])
def test_select_refuses_drift(problem):
    names = real_like_names()
    if problem == "test_member":
        names.append("Test/1.0_Original_Fundus_Images/Bosch/Image1.JPG")
    elif problem == "count":
        names.remove("Train/1.0_Original_Fundus_Images/Forus/1.png")
    elif problem == "table":
        names.remove(cm.TABLES[0])
    elif problem == "device":
        names.append("Train/1.0_Original_Fundus_Images/Zeiss/1.JPG")
    else:
        names.append("Train/1.0_Original_Fundus_Images/Forus/1.tif")
    with pytest.raises(ValueError):
        cm.select(names)


def _no_request(*a, **k):
    pytest.fail("a request was made before the ledger gate")


def test_build_calls_the_ledger_gate_before_any_request(monkeypatch):
    calls = []

    def gate(dataset_id, url, *a, **k):
        calls.append((dataset_id, url))
        raise ComplianceError(f"{dataset_id}: ledger row is pending")
    monkeypatch.setattr("data_engine.registry.ledger.assert_download_allowed", gate)
    monkeypatch.setattr("data_engine.fetchers.figshare_file_source", _no_request)
    with pytest.raises(ComplianceError):
        cm.build()
    assert calls == [("chaksu_glaucoma", "https://ndownloader.figshare.com/files/37875672")]


def test_unstamped_row_stops_the_build(monkeypatch):
    from data_engine.registry.ledger import load_ledger
    if (load_ledger().get("chaksu_glaucoma") or {}).get("status") == "approved":
        pytest.skip("the row is stamped: the gate lets the build through")
    monkeypatch.setattr("data_engine.fetchers.figshare_file_source", _no_request)
    with pytest.raises(ComplianceError):
        cm.build()


@pytest.mark.skipif(not cm.OUT.is_file(), reason="member list not built yet (after the stamp)")
def test_committed_member_list():
    """The list rebuilt through the ledger gate on 2026-12-07, after the stamp of chaksu_optic_disc and chaksu_optic_cup:
    the 1,009 training photographs and the six tables of 2026-12-03 (unchanged), plus each approved structure's 1,009
    STAPLE masks (one '<photograph stem>.png' per photograph and device); nothing of Test/, nothing else of folder 5.0,
    every member kept by the extract rules, its name hash recorded."""
    data = json.loads(cm.OUT.read_text())
    names = data["members"]
    assert data["archive_bytes"] == 8629271653 and data["archive_members"] == 49241 and data["n_members"] == len(names)
    assert data["mask_structures"] == ["Disc", "Cup"]
    assert len(names) == 1015 + 2 * 1009 == 3033
    # the 2026-12-03 members (1,150,479,838 bytes compressed) + the Disc (4,764,436) and Cup (3,185,789) STAPLE masks
    assert data["compressed_bytes"] == 1150479838 + 4764436 + 3185789 == 1158430063
    assert data["uncompressed_bytes"] == 1162466433 + 37072368 + 36065016
    assert data["counts"]["decision_tables"] == 6 and all(data["counts"][f"photographs_{d}"] == n
                                                          for d, n in cm.DEVICES.items())
    assert all(data["counts"][f"masks_{s}_{d}"] == n for s in ("Disc", "Cup") for d, n in cm.DEVICES.items())
    assert all(n.startswith("Train/") for n in names) and not [n for n in names if "/Test" in n or n.startswith("Test")]
    assert set(cm.TABLES) <= set(names) and data["sha256_of_names"] == names_sha256(names)
    photos = {(p["device"], p["name"].rsplit(".", 1)[0]) for p in map(cm.PHOTO.match, names) if p}
    assert len(photos) == 1009
    for s in ("Disc", "Cup"):                             # one STAPLE mask per photograph: same device, same stem
        masks = {(k["device"], k["name"][:-4]) for k in map(cm.MASK.match, names) if k and k["structure"] == s}
        assert masks == photos, s
    assert not [n for n in names if "5.0_OD_OC" in n and "/STAPLE/" not in n]
    exclude = _extract_cfg("chaksu")["exclude"]
    assert not [n for n in names if _excluded(n, exclude)]


def test_listed_members_pass_the_extract_rules():
    exclude = _extract_cfg("chaksu")["exclude"]
    keep, _ = cm.select(real_like_names())
    assert not [n for n in keep if _excluded(n, exclude)]
    for name in ("Test/1.0_Original_Fundus_Images/Bosch/Image1.JPG", "Train/2.0_Doctors_Annotations/Expert 1/a.jpg",
                 "Train/5.0_OD_OC_Mean_Median_Majority_STAPLE/Forus/Cup/Majority/1.tif", "__MACOSX/Train/x",
                 "Train/6.0_Glaucoma_Decision/.DS_Store", "Train/6.0_Glaucoma_Decision/Expert 5/.Rhistory"):
        assert _excluded(name, exclude), name


# ---- registry and fetch_config ---------------------------------------------------------------------------------------
def test_registry_entry_and_fetch_config():
    a = E["adapter_args"]
    assert E["adapter"] == "custom" and E["source"]["download_group"] == "chaksu" and E["split"]["use"] == ["train"]
    assert a["holdout_frac"] == 0 and E["split"]["group_key"] == "image" and a["root"] == "Train"
    assert a["devices"] == cm.DEVICES == {"Bosch": 104, "Forus": 95, "Remidio": 810}
    # member review of 2026-12-03: the comparison tables, their columns and value strings, the release's name format
    assert a["decision_columns"] == {"image": "Images", "decision": "Majority Decision"}
    assert a["expert_columns"] == EXPERTS
    assert a["label_values"] == RELEASE_VALUES and a["image_name_pattern"] == PATTERN
    assert a["decision_files"] == {d: f"6.0_Glaucoma_Decision/Glaucoma_Decision_Comparison_{d}_majority.csv"
                                   for d in a["devices"]}
    assert a["rows_outside_training"] == {"Bosch": 41}
    assert a["expected_counts"] == {"Glaucoma suspect": 137, "Normal": 872}
    assert a["expected_kept_counts"] == {"Glaucoma suspect": 136, "Normal": 867}
    assert a["text_blackout"]["frames"] == {"Remidio": {"2448x3264": [[0, 0, 600, 220], [0, 560, 200, 700]]},
                                            "Bosch": {"1920x1440": [[0, 1350, 120, 1440]]}}
    assert set(a["decision_files"]) == set(a["devices"])
    assert {f"Train/{p}" for p in a["decision_files"].values()} <= set(cm.TABLES)
    (ref,) = E["source"]["download"]
    assert ref["ref"] == "https://ndownloader.figshare.com/files/37875672" and ref["filename"] == "Train.zip"
    assert ref["bytes"] == 8629271653 and ref["md5"] == "116970c47a89d435523f5c371b8d74a6"
    assert "37875687" not in str(E["source"])                              # Test.zip (figshare file 37875687) is no ref
    assert E["license"]["tier"] == "A"
    assert E["license"]["needs_human"].startswith("(0) STAMPED by the user on 2026-12-02")
    cfg = _extract_cfg("chaksu")
    assert cfg["range_members"] is True and cfg["include_from"] == "fetch_lists/chaksu_members.json"
    assert {lab["native"] for lab in E["labels"]} == set(RELEASE_VALUES.values()) == {"Glaucoma suspect", "Normal"}
    # the 6 byte-identical pairs of the central directory, all in Bosch; kept counts follow the decisions (member review)
    pairs = [(102, 120), (107, 128), (108, 144), (109, 145), (156, 157), (168, 169)]
    assert a["identical_groups"] == [[f"Bosch/Image{x}.JPG", f"Bosch/Image{y}.JPG"] for x, y in pairs]


RAW = raw_dir(E)


@pytest.mark.skipif(not raw_available(RAW) or not (RAW / "Train").is_dir(), reason="Chaksu raw not on disk")
def test_real_layout():
    if not E["adapter_args"].get("decision_columns"):
        pytest.skip("decision columns not set yet (member review)")
    ctx = Context(E, RAW, RAW.parent / f"{RAW.name}__work", E["adapter_args"])
    items = m.scan(ctx)                                                    # checks the expert majority of every row
    assert len(items) == 1009 and ctx.stats["decision_rows_outside_training"] == 41
    kept = m.keep_distinct(ctx, items)                                     # raises unless exactly the 6 pairs are found
    assert ctx.stats["identical_groups"] == 6 and ctx.stats["identical_label_conflict_groups"] == 0
    assert Counter(n for _, _, n in kept) == Counter(E["adapter_args"]["expected_kept_counts"])


# ---- the compact cache of the build (numbers only; no image is shown) ---------------------------------------------------
CACHE = compact_root() / E["id"]


def cached_records() -> list[dict]:
    return [json.loads(x) for x in (CACHE / "records.jsonl").read_text().splitlines()]


def check_verified_counts(recs: list[dict]) -> dict:
    """The cache against adapter_args.verified_counts: records, groups and classes per split; returns the manifest's
    adapter stats."""
    vc = E["adapter_args"]["verified_counts"]
    assert dict(Counter(r["split"] for r in recs)) == vc["records"]
    groups = defaultdict(set)
    for r in recs:
        groups[r["split"]].add(r["group"])
    assert {k: len(v) for k, v in groups.items()} == vc["groups"]
    assert not set.intersection(*groups.values()) if len(groups) > 1 else True   # a group sits on one side only
    for lab in E["labels"]:
        assert dict(Counter(r["split"] for r in recs if r["labels"] == [lab["native"]])) == vc[lab["native"]]
    assert {r["official_split"] for r in recs} == {"train"} and all(len(r["labels"]) == 1 for r in recs)
    return json.loads((CACHE / "manifest.json").read_text())["adapter_stats"]


@pytest.mark.skipif(not (CACHE / "records.jsonl").is_file(), reason="Chaksu cache not built")
def test_real_cache_matches_verified_counts_and_carries_no_burned_in_text():
    recs = cached_records()
    stats = check_verified_counts(recs)
    a = E["adapter_args"]
    assert stats["drop:identical_copy"] == 6 and stats["decision_rows_outside_training"] == 41
    assert stats["text_blackout_images"] == 908 and stats["text_blackout_text_images"] == 835
    second = {g[1] for g in a["identical_groups"]}
    assert not {r["relpath"].split("1.0_Original_Fundus_Images/")[1] for r in recs} & second
    rects = a["text_blackout"]["frames"]
    for r in recs:                                        # every listed device's rectangles are black in the cache
        device = r["relpath"].split("/")[2]
        if device not in rects:
            continue
        w0, h0 = (int(v) for v in next(iter(rects[device])).split("x"))
        with Image.open(CACHE / r["image"]) as im:
            px = np.asarray(im.convert("L"))
        sx, sy = px.shape[1] / w0, px.shape[0] / h0
        for x0, y0, x1, y1 in next(iter(rects[device].values())):
            inner = px[int(y0 * sy) + 2:int(y1 * sy) - 2, int(x0 * sx) + 2:int(x1 * sx) - 2]
            assert inner.size and inner.max() <= 12, r["relpath"]
