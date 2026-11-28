"""EBTC (ebtc_tissue_type): the annotation-file parser, the row -> member mapping (NST rows stored as HLT), the case
groups of the three naming families, the val / test skip list (fetch_config ebtc.extract, fetch_lists/ebtc_members) on
real member names and on a synthetic archive, the adapter on a synthetic release (train rows only, byte copies,
near-duplicate links across cases, a conflicting-label cluster dropped and counted, the val / test guard and layout
drift), the registry entry and its ledger approval, and checks on the real extracted training rows when on disk."""
import copy
import csv
import hashlib
import io
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset, raw_available
from data_engine.adapters.custom import ebtc as m
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.fetch_lists import ebtc_members
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_ledger

ENTRY = yaml.safe_load((DATASETS / "ebtc_tissue_type.yaml").read_text())
R = m.ROOT


def _csv(rows) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(m.HEADER)
    w.writerows(rows)
    return buf.getvalue()


# ---- parser, row -> member, groups -------------------------------------------------------------------------------------
def test_read_annotations_and_structural_guards():
    rows = m.read_annotations(_csv([["case_002_pt_001_frame_0008.png", "WLI", "HGC", "train"]]))
    assert rows == [{"name": "case_002_pt_001_frame_0008.png", "imaging": "WLI", "tissue": "HGC", "split": "train"}]
    for bad in (["x.png", "WLI", "HGC", "training"], ["x.png", "XLI", "HGC", "train"], ["x.png", "WLI", "CIS", "train"],
                ["x.jpg", "WLI", "HGC", "train"], ["a/x.png", "WLI", "HGC", "train"], ["x.png", "WLI", "HGC"]):
        with pytest.raises(AdapterError):
            m.read_annotations(_csv([bad]))
    with pytest.raises(AdapterError, match="repeated"):
        m.read_annotations(_csv([["x.png", "WLI", "HGC", "train"], ["x.png", "NBI", "HGC", "val"]]))
    with pytest.raises(AdapterError, match="header"):
        m.read_annotations("name,imaging type,tissue type,sub_dataset\nx.png,WLI,HGC,train\n")


def test_member_for_maps_nst_rows_to_hlt_files():
    row = {"name": "case_025_pt_004_NST_frame_0000.png", "tissue": "NST", "split": "train"}
    hlt = f"{R}/NST/case_025_pt_004_HLT_frame_0000.png"
    assert m.member_for(row, {hlt}) == hlt
    row2 = {"name": "case_012_pt_001_NST__frame_0025.png", "tissue": "NST", "split": "train"}
    assert m.member_for(row2, {f"{R}/NST/case_012_pt_001_HLT__frame_0025.png"}).endswith("HLT__frame_0025.png")
    with pytest.raises(AdapterError, match="0 members"):
        m.member_for(row, {f"{R}/LGC/case_025_pt_004_HLT_frame_0000.png"})     # wrong tissue folder
    with pytest.raises(AdapterError, match="2 members"):
        m.member_for(row, {hlt, f"{R}/NST/case_025_pt_004_NST_frame_0000.png"})


def test_split_members_and_frames_without_rows():
    text = _csv([["case_002_pt_001_frame_0008.png", "WLI", "HGC", "train"], ["case_002_pt_001_frame_0009.png", "WLI", "HGC", "val"],
                 ["case_006_pt_001_frame_0037.png", "WLI", "HGC", "test"]])
    names = [f"{R}/HGC/case_002_pt_001_frame_0008.png", f"{R}/HGC/case_002_pt_001_frame_0009.png",
             f"{R}/HGC/case_006_pt_001_frame_0037.png", f"{R}/annotations.csv"]
    s = m.split_members(text, names)
    assert s == {"train": [names[0]], "val": [names[1]], "test": [names[2]]}
    with pytest.raises(AdapterError, match="without an annotation row"):
        m.split_members(text, names + [f"{R}/HGC/case_002_pt_001_frame_0010.png"])


@pytest.mark.parametrize("name, group, family", [
    ("case_002_pt_004_frame_0000.png", "case002", "case"), ("case_018_pt_01_frame_0005.png", "case018", "case"),
    ("case_012_pt_001_HLT__frame_0025.png", "case012", "case"), ("case_025_pt_004_NST_frame_0000.png", "case025", "case"),
    ("case_6_cys_pt1_0165.png", "case006", "cys"), ("cys_case_011_pt01_0274.png", "case011", "cys"),
    ("cys_case_10_pt1_1625 (copy).png", "case010", "cys"), ("cys_case_7_0026.png", "case007", "cys"),
    ("cys_case_1_pt1_frame_912.png", "case001", "cys"), ("cys_case_0_pt02_0115.png", "case000", "cys")])
def test_group_of_real_names(name, group, family):
    assert m.group_of(name) == (group, family)


def test_group_of_unknown_name_raises():
    for name in ("frame_0001.png", "case_2_frame_0001.png", "IMG_0001.png"):
        with pytest.raises(AdapterError, match="naming families"):
            m.group_of(name)


# ---- member review: fetch_config ebtc.extract and fetch_lists/ebtc_members ------------------------------------------------
TRAIN_MEMBERS = [   # verbatim 'keep' lines of baldder_tissue_classification.zip.members.txt (2026-11-28)
    f"{R}/annotations.csv", f"{R}/NST/case_012_pt_001_HLT__frame_0025.png", f"{R}/NST/case_017_pt_004_frame_0224.png",
    f"{R}/NST/case_025_pt_004_HLT_frame_0000.png", f"{R}/NST/case_6_cys_pt1_0165.png", f"{R}/NST/cys_case_011_pt01_0274.png",
    f"{R}/NST/cys_case_1_pt1_frame_912.png", f"{R}/NST/cys_case_7_0026.png", f"{R}/LGC/case_018_pt_01_frame_0005.png",
    f"{R}/NTL/cys_case_0_pt02_0115.png", f"{R}/NTL/cys_case_10_pt1_1625 (copy).png", f"{R}/NTL/cys_case_10_pt1_1712 (copy).png"]
SKIP_MEMBERS = [    # verbatim 'skip' lines: val / test frames (HLT-named val frames and '(copy)' val frames included)
    f"{R}/.~lock.annotations_all_images.csv#", f"{R}/HGC/case_017_pt_004_frame_0000.png",
    f"{R}/HGC/case_006_pt_001_frame_0037.png", f"{R}/LGC/case_011_pt_002_frame_0000.png",
    f"{R}/NST/case_012_pt_001_HLT__frame_0071.png", f"{R}/NST/case_025_pt_004_HLT_frame_0010.png",
    f"{R}/NTL/cys_case_10_pt1_1644 (copy).png", f"{R}/NTL/cys_case_10_pt1_1747 (copy).png",
    f"{R}/HGC/case_002_pt_004_frame_0000.png"]


def test_member_rules_skip_val_and_test_frames_by_name():
    cfg = _extract_cfg("ebtc")
    assert cfg["manual_reviewed"] is True and "include_from" not in cfg
    excl = cfg["exclude"]
    assert excl[:4] == ebtc_members.GUARDS and len(excl) == 4 + 308 + 189
    assert not [p for p in excl[4:] if not p.startswith(f"{R}/") or any(c in p for c in "*?[]")]
    assert not [n for n in TRAIN_MEMBERS if _excluded(n, excl)]
    assert [n for n in SKIP_MEMBERS if not _excluded(n, excl)] == []
    for name in ("baldder_tissue_classification.zip", f"{R}/HGC/case_002_pt_004_frame_0001.png"):   # the drop; an unknown frame
        assert not _excluded(name, excl), name
    for name in ("__MACOSX/x", f"{R}/.DS_Store", f"{R}/.~lock.annotations.csv#"):
        assert _excluded(name, excl), name


def test_skip_list_from_a_synthetic_archive(tmp_path):
    rows = [["case_002_pt_001_frame_0008.png", "WLI", "HGC", "train"], ["case_002_pt_001_frame_0009.png", "NBI", "HGC", "val"],
            ["case_025_pt_004_NST_frame_0010.png", "WLI", "NST", "val"], ["case_006_pt_001_frame_0037.png", "WLI", "HGC", "test"],
            ["cys_case_10_pt1_1644 (copy).png", "WLI", "NTL", "val"]]
    zpath = tmp_path / "baldder_tissue_classification.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        z.writestr(f"{R}/annotations.csv", _csv(rows))
        z.writestr(f"{R}/.~lock.annotations_all_images.csv#", ",x;")
        for name, _, tissue, _ in rows:
            z.writestr(f"{R}/{tissue}/{name.replace('_NST_', '_HLT_')}", b"png")
    splits = ebtc_members.from_zip(zpath)
    assert {k: len(v) for k, v in splits.items()} == {"train": 1, "val": 3, "test": 1}
    skip = ebtc_members.skip_list(splits)
    assert f"{R}/NST/case_025_pt_004_HLT_frame_0010.png" in skip and f"{R}/HGC/case_002_pt_001_frame_0008.png" not in skip
    block = ebtc_members.yaml_block(splits)
    parsed = yaml.safe_load("x:\n" + block)["x"]["exclude"]
    assert parsed == ebtc_members.GUARDS + skip
    with pytest.raises(ValueError, match="glob characters"):
        ebtc_members.skip_list({"val": [f"{R}/HGC/a[1].png"], "test": []})


# ---- adapter on a synthetic release -------------------------------------------------------------------------------------
def _frame(seed: int, size: int = 96) -> np.ndarray:
    small = np.random.default_rng(seed).integers(0, 256, (6, 6, 3), dtype=np.uint8)
    a = np.asarray(Image.fromarray(small).resize((size, size), Image.BICUBIC)).copy()
    yy, xx = np.mgrid[0:size, 0:size]
    a[np.hypot(yy - (size - 1) / 2, xx - (size - 1) / 2) > size / 2] = 0
    return a


def _bright(a: np.ndarray, delta: int = 25) -> np.ndarray:
    return np.clip(a.astype(int) + delta, 0, 255).astype(np.uint8)


ROWS = [  # name, imaging, tissue, split
    ("case_002_pt_001_frame_0001.png", "WLI", "HGC", "train"), ("case_002_pt_001_frame_0002.png", "NBI", "NTL", "train"),
    ("case_005_pt_001_frame_0001.png", "WLI", "LGC", "train"), ("case_005_pt_001_frame_0002.png", "WLI", "LGC", "train"),
    ("cys_case_5_pt1_0001.png", "WLI", "NST", "train"), ("case_025_pt_004_NST_frame_0000.png", "WLI", "NST", "train"),
    ("cys_case_10_pt1_1625 (copy).png", "WLI", "NTL", "train"), ("cys_case_1_pt1_frame_0001.png", "WLI", "NTL", "train"),
    ("case_6_cys_pt1_0165.png", "WLI", "NST", "train"), ("case_002_pt_001_frame_0003.png", "WLI", "HGC", "val"),
    ("case_025_pt_004_NST_frame_0010.png", "WLI", "NST", "val"), ("case_006_pt_001_frame_0001.png", "WLI", "HGC", "test")]


def make_raw(tmp: Path, rows=ROWS) -> Path:
    raw = tmp / "raw"
    root = raw / R
    for t in m.TISSUES:
        (root / t).mkdir(parents=True)
    (root / m.ANNOTATION).write_text(_csv(rows))
    for k, (name, _, tissue, split) in enumerate(rows):
        if split != "train":
            continue
        Image.fromarray(_frame(100 + k)).save(root / tissue / name.replace("_NST_", "_HLT_"))
    lgc = root / "LGC"
    (lgc / "case_005_pt_001_frame_0002.png").write_bytes((lgc / "case_005_pt_001_frame_0001.png").read_bytes())  # byte copy
    ntl = root / "NTL"
    src = np.asarray(Image.open(ntl / "cys_case_10_pt1_1625 (copy).png"))
    Image.fromarray(_bright(src)).save(ntl / "cys_case_1_pt1_frame_0001.png")         # same image under another case
    return raw


def _entry(rows=ROWS, **args) -> dict:
    e = copy.deepcopy(ENTRY)
    counts = Counter(t for _, _, t, s in rows if s == "train")
    e["adapter_args"].update({"expected_counts": dict(counts), "annotation_sha256": None, **args})
    return e


def _run(raw: Path, entry: dict | None = None):
    st = Counter()
    recs = list(iter_dataset(entry or _entry(), raw, raw.parent / "work", st, source="raw"))
    return {Path(r["relpath"]).name: r for r in recs}, st


def test_records_train_rows_only_with_groups_copies_and_links(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw)
    assert sorted(by) == sorted(n.replace("_NST_", "_HLT_") for n, _, _, s in ROWS if s == "train"
                                and n != "case_005_pt_001_frame_0002.png")
    assert st["skip:duplicate_image"] == 1 and st["skipped_split:val"] == 2 and st["skipped_split:test"] == 1
    assert st["conflicting_label_clusters"] == 0 and st["near_dup_cross_case_pairs"] == 1
    assert {r["official_split"] for r in by.values()} == {"train"} and not st.get("invalid_records")
    hlt = by["case_025_pt_004_HLT_frame_0000.png"]
    assert hlt["labels"] == ["NST"] and hlt["relpath"] == f"{R}/NST/case_025_pt_004_HLT_frame_0000.png"
    assert by["case_002_pt_001_frame_0002.png"]["labels"] == ["NTL"] and by["case_002_pt_001_frame_0001.png"]["labels"] == ["HGC"]
    assert by["case_002_pt_001_frame_0001.png"]["group"] == by["case_002_pt_001_frame_0002.png"]["group"] == "case002"
    assert by["cys_case_5_pt1_0001.png"]["group"] == by["case_005_pt_001_frame_0001.png"]["group"] == "case005"
    assert by["cys_case_1_pt1_frame_0001.png"]["group"] == by["cys_case_10_pt1_1625 (copy).png"]["group"] == "case001+case010"
    assert by["case_6_cys_pt1_0165.png"]["group"] == "case006" and by["case_6_cys_pt1_0165.png"]["name_family"] == "cys"
    for g in {r["group"] for r in by.values()}:
        assert len({r["split"] for r in by.values() if r["group"] == g}) == 1
    assert by["case_002_pt_001_frame_0001.png"]["metadata_overrides"] == {"submodality": "white-light endoscopy"}
    assert "metadata_overrides" not in by["case_002_pt_001_frame_0002.png"]           # NBI: no taxonomy value
    assert by["case_002_pt_001_frame_0002.png"]["imaging_type"] == "NBI" and by["cys_case_5_pt1_0001.png"]["size"] == [96, 96]
    assert st["groups"] == 5 and st["cases"] == 6 and (raw / "_derived" / "near_dup_pairs.json").exists()


def test_conflicting_label_cluster_is_dropped_and_counted(tmp_path):
    rows = ROWS + [("case_007_pt_001_frame_0001.png", "WLI", "NST", "train")]
    raw = make_raw(tmp_path, rows)
    src = np.asarray(Image.open(raw / R / "HGC" / "case_002_pt_001_frame_0001.png"))
    Image.fromarray(_bright(src, 20)).save(raw / R / "NST" / "case_007_pt_001_frame_0001.png")   # an HGC frame filed as NST
    by, st = _run(raw, _entry(rows))
    assert st["conflicting_label_clusters"] == 1 and st["skip:conflicting_label_cluster"] == 2
    assert "case_002_pt_001_frame_0001.png" not in by and "case_007_pt_001_frame_0001.png" not in by
    assert "case_002_pt_001_frame_0002.png" in by


@pytest.mark.parametrize("split_dir, name", [("HGC", "case_002_pt_001_frame_0003.png"), ("NST", "case_025_pt_004_HLT_frame_0010.png"),
                                             ("HGC", "case_006_pt_001_frame_0001.png")])
def test_val_or_test_frame_on_disk_raises_before_any_frame_is_read(tmp_path, split_dir, name):
    raw = make_raw(tmp_path)
    (raw / R / split_dir / name).write_bytes(b"not a png")             # never opened: the name check comes first
    with pytest.raises(AdapterError, match="must never be extracted"):
        _run(raw)


@pytest.mark.parametrize("damage, match", [
    ("extra_file", "not frames of 'train' rows"), ("missing", "matches 0 members"), ("lock", "expected annotations.csv"),
    ("counts", "expected_counts"), ("sha", "annotation_sha256"), ("name", "naming families"), ("label", "label_values")])
def test_layout_drift_raises(tmp_path, damage, match):
    rows, entry = ROWS, None
    if damage == "name":
        rows = ROWS + [("IMG_0001.png", "WLI", "LGC", "train")]
        entry = _entry(rows)
    raw = make_raw(tmp_path, rows)
    root = raw / R
    if damage == "extra_file":
        Image.fromarray(_frame(1)).save(root / "HGC" / "case_002_pt_001_frame_0099.png")
    elif damage == "missing":
        (root / "NST" / "cys_case_5_pt1_0001.png").unlink()
    elif damage == "lock":
        (root / ".~lock.annotations_all_images.csv#").write_text(",x;")
    elif damage == "counts":
        entry = _entry(expected_counts={"HGC": 2, "LGC": 2, "NST": 3, "NTL": 3})
    elif damage == "sha":
        entry = _entry(annotation_sha256="0" * 64)
    elif damage == "label":
        lv = dict(ENTRY["adapter_args"]["label_values"])
        del lv["NTL"]
        entry = _entry(label_values=lv)
    with pytest.raises(AdapterError, match=match):
        _run(raw, entry)


def test_no_usable_split_reads_nothing(tmp_path):
    e = _entry()
    e["split"]["use"] = ["val"]
    by, st = _run(tmp_path / "missing_raw", e)                     # the raw dir is never listed
    assert not by and st["skipped_split:train"] == 1


# ---- registry entry and ledger --------------------------------------------------------------------------------------------
def test_registry_entry():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "ebtc"
    assert ENTRY["split"]["use"] == ["train"] and ENTRY["split"]["group_key"] == "case_id"
    assert {lab["native"] for lab in ENTRY["labels"]} == set(a["label_values"]) == set(a["label_values"].values()) == set(m.TISSUES)
    assert a["expected_counts"] == {"HGC": 309, "LGC": 482, "NST": 379, "NTL": 87} and a["root"] == m.ROOT
    assert a["annotation"] == m.ANNOTATION and len(a["annotation_sha256"]) == 64
    assert a["near_dup_tiers"] == [[0.15, None], [0.20, 12.0], [0.30, 8.0]] and a["near_dup_thumb"] == 64
    assert a["status"].startswith("WRITTEN 2026-11-28") and "training_hold" not in ENTRY
    vc = a["verified_counts"]
    assert sum(vc["records"].values()) == 1256 == sum(sum(vc[t].values()) for t in m.TISSUES)
    ref = ENTRY["source"]["download"][0]
    assert ref["method"] == "manual" and ref["filename"] == "baldder_tissue_classification.zip"
    assert ref["bytes"] == 241162060 and ref["md5"] == "f507e28908fa73cb01fcfd48e1951675"
    assert ENTRY["license"]["tier"] == "A" and ENTRY["mmbu_source_risk"] == "possible_source"


def test_ledger_row_is_approved():
    row = load_ledger()["ebtc_tissue_type"]
    assert row["status"] == "approved" and row["approved_by"] == "Vijayavallabh"
    assert_dataset_approved("ebtc_tissue_type")


# ---- the real extracted training rows ---------------------------------------------------------------------------------------
RAW = raw_dir(ENTRY)
ZIP = RAW / "_downloads" / "baldder_tissue_classification.zip"


@pytest.mark.skipif(not raw_available(RAW) or not (RAW / R / m.ANNOTATION).is_file(), reason="EBTC raw not on disk")
def test_real_release_train_rows_only():
    root = RAW / R
    data = (root / m.ANNOTATION).read_bytes()
    assert hashlib.sha256(data).hexdigest() == ENTRY["adapter_args"]["annotation_sha256"]
    rows = m.read_annotations(data.decode())
    assert Counter(r["split"] for r in rows) == {"train": 1257, "val": 308, "test": 189}
    assert sorted(p.name for p in root.iterdir()) == sorted([m.ANNOTATION, *m.TISSUES])
    on_disk = Counter(t for t in m.TISSUES for _ in (root / t).iterdir())
    assert on_disk == {"HGC": 309, "LGC": 482, "NST": 379, "NTL": 87} == ENTRY["adapter_args"]["expected_counts"]
    for r in rows:                                                  # no frame of a val or test row is on disk
        if r["split"] != "train":
            assert not any((RAW / c).exists() for c in m.candidates(r)), r
    assert {f"{m.ROOT}/{t}/{p.name}" for t in m.TISSUES for p in (root / t).iterdir()} == \
        {m.member_for(r, {c for c in m.candidates(r) if (RAW / c).exists()}) for r in rows if r["split"] == "train"}
    groups = {m.group_of(Path(c).name)[0] for r in rows if r["split"] == "train" for c in m.candidates(r)[:1]}
    assert len(groups) == 21


@pytest.mark.skipif(not ZIP.is_file(), reason="EBTC archive not on disk")
def test_real_archive_skip_list_matches_fetch_config():
    splits = ebtc_members.from_zip(ZIP)
    assert {k: len(v) for k, v in splits.items()} == {"train": 1257, "val": 308, "test": 189}
    assert _extract_cfg("ebtc")["exclude"][4:] == ebtc_members.skip_list(splits)
    lst = ZIP.with_name(ZIP.name + ".members.txt")
    if lst.is_file():
        marks = Counter(line.split("\t")[0] for line in lst.read_text().splitlines() if not line.startswith("#"))
        assert marks == {"keep": 1258, "skip": 498}
