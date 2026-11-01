"""ISIC 2017 Parts 1/3 adapter (data_engine/adapters/custom/isic2017.py): one-hot rows with an implicit nevus class, the
table checks (header, counts, conflicting or duplicate rows), the registry's lesion groups against isic2018_task1_2, and
an end-to-end run over a tiny synthetic raw tree: validation / Test_v2 / unknown folders skipped unread (their files
are not images), the superpixel maps never matched, masks normalized to 'L' {0, 255}, classification-only records for
missing / wrongly sized / empty / whole-frame masks, one box for the largest component, lesion groups sharing one side
of the 'isic' holdout and exclude_id_files."""
import copy
import fnmatch
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import isic2017 as m

REG = Path(__file__).resolve().parents[1] / "data_engine/registry/datasets"
ENTRY = yaml.safe_load((REG / "isic2017_task1_3.yaml").read_text())
NATIVES = {lab["native"] for lab in ENTRY["labels"]}
COLS = {1: "melanoma", 2: "seborrheic keratosis"}
HEADER = "image_id,melanoma,seborrheic_keratosis"


def _side(group: str, frac: float = 0.08) -> str:
    """core.Context.assign under the shared 'isic' namespace (not the download group 'isic2017')."""
    h = int(hashlib.sha1(f"isic::{group}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "holdout" if h < frac else "train"


# ---- registry ------------------------------------------------------------------------------------------------------
def test_registry_args_fit_the_module():
    a = ENTRY["adapter_args"]
    assert m.onehot_columns(a["onehot_cols"], a["zero_label"], NATIVES) == COLS and a["zero_label"] == "nevus"
    assert a["table_header"] == HEADER.split(",")
    assert a["expected_counts"] == {"melanoma": 374, "seborrheic keratosis": 254, "nevus": 1372}
    assert set(a["expected_counts"]) == NATIVES and sum(a["expected_counts"].values()) == 2000
    assert ENTRY["split"]["use"] == ["train"] and a["split_map"]["ISIC-2017_Test_v2_Data"] == "test"
    assert fnmatch.fnmatch("ISIC-2017_Training_Data/ISIC_0000000.jpg", a["images"])
    assert not fnmatch.fnmatch("ISIC-2017_Training_Data/ISIC_0000000_superpixels.png", a["images"])
    lesions = m.lesion_map(a["lesion_groups"])
    assert len(lesions) == 25 and len(set(lesions.values())) == 14


def test_registry_lesion_groups_and_holdout_agree_with_the_other_isic_entries():
    other = yaml.safe_load((REG / "isic2018_task1_2.yaml").read_text())["adapter_args"]
    theirs = m.lesion_map(other["lesion_groups"])
    ours = m.lesion_map(ENTRY["adapter_args"]["lesion_groups"])
    shared = set(ours) & set(theirs)
    assert len(shared) == 23 and all(ours[i] == theirs[i] for i in shared)
    assert set(ours) - shared == {"ISIC_0014079", "ISIC_0013497"}      # not ISIC 2018 Task 1-2 images (registry note)
    for name in ("isic2016_task1_3", "isic2016_task2b", "isic2018_task1_2", "isic2018_task3", "isic2019"):
        args = yaml.safe_load((REG / f"{name}.yaml").read_text())["adapter_args"]
        assert (args["holdout_namespace"], args["holdout_frac"]) == ("isic", ENTRY["adapter_args"]["holdout_frac"])


# ---- pure helpers -------------------------------------------------------------------------------------------------
def test_onehot_columns_rejects_typos_and_reuse():
    for cols, zero in (({"1": "melanoma", "2": "seborrheic_keratosis"}, "nevus"),   # header spelling, not the native
                       ({"1": "melanoma", "2": "seborrheic keratosis"}, "nevi"),
                       ({"1": "melanoma", "2": "melanoma"}, "nevus"),
                       ({"1": "melanoma", "2": "nevus"}, "nevus"),
                       ({}, "nevus")):
        with pytest.raises(AdapterError):
            m.onehot_columns(cols, zero, NATIVES)


def test_row_label():
    assert m.row_label(["ISIC_0000000", "0.0", "0.0"], COLS, "nevus") == "nevus"
    assert m.row_label(["ISIC_0000002", "1.0", "0.0"], COLS, "nevus") == "melanoma"
    assert m.row_label(["ISIC_0000003", " 0 ", "1"], COLS, "nevus") == "seborrheic keratosis"
    for bad in (["ISIC_0000004", "1.0", "1.0"],          # both columns set: conflicting
                ["ISIC_0000005", "0.5", "0.0"],          # neither 0 nor 1
                ["ISIC_0000006", "", "0.0"],
                ["ISIC_0000007", "0.0"]):                # short row
        assert m.row_label(bad, COLS, "nevus") is None


def test_read_diagnoses_header_duplicates_and_counts(tmp_path):
    p = tmp_path / "gt.csv"
    p.write_bytes(("﻿" + HEADER + "\r\nISIC_0000001,1.0,0.0\r\nISIC_0000002,0.0,0.0\r\nISIC_0000002,0.0,0.0\r\n"
                   "ISIC_0000003,0.0,1.0\r\nISIC_0000003,0.0,0.0\r\nISIC_0000004,1.0,1.0\r\n\r\n").encode())
    d = m.read_diagnoses(p, 0, COLS, "nevus", HEADER.split(","))
    assert d == {"ISIC_0000001": ["melanoma"], "ISIC_0000002": ["nevus", "nevus"],
                 "ISIC_0000003": ["seborrheic keratosis", "nevus"], "ISIC_0000004": [None]}
    assert m.table_label(d["ISIC_0000002"]) == ("nevus", None)
    assert m.table_label(d["ISIC_0000003"]) == (None, "skip:conflicting_csv_rows")
    assert m.table_label(d["ISIC_0000004"]) == (None, "skip:bad_csv_row")
    assert m.check_counts(d, {"melanoma": 1, "nevus": 1}) == Counter({"melanoma": 1, "nevus": 1})
    with pytest.raises(AdapterError, match="expected_counts"):
        m.check_counts(d, {"melanoma": 1, "nevus": 2})
    with pytest.raises(AdapterError, match="header"):                # reordered columns stop the run
        m.read_diagnoses(p, 0, COLS, "nevus", ["image_id", "seborrheic_keratosis", "melanoma"])
    assert m.read_diagnoses(p, 0, COLS, "nevus", None) == d


def test_lesion_map():
    assert m.lesion_map({"MSK4_1": ["ISIC_0000001", "ISIC_0000002"], "MSK4_2": ["ISIC_0000003"]}) == {
        "ISIC_0000001": "MSK4_1", "ISIC_0000002": "MSK4_1", "ISIC_0000003": "MSK4_2"}
    assert m.lesion_map(None) == {} and m.lesion_map({"MSK4_1": ["ISIC_0000001", "ISIC_0000001"]}) == {
        "ISIC_0000001": "MSK4_1"}
    with pytest.raises(AdapterError):
        m.lesion_map({"MSK4_1": ["ISIC_0000001"], "MSK4_2": ["ISIC_0000001"]})


# ---- end to end ---------------------------------------------------------------------------------------------------
W, H = 40, 30


def _jpg(path: Path, rng, size=(W, H)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)).save(path, "JPEG")


def _mask(path: Path, arr: np.ndarray, mode: str = "L") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(arr.astype(np.uint8))
    if mode == "P":                                    # palette file: index 1 shown white, so convert('L') = 255
        im.putpalette([0, 0, 0, 255, 255, 255] + [0, 0, 0] * 254)
        assert im.mode == "P"
    im.save(path)


def _rect(x, y, w, h, value=255, shape=(H, W)) -> np.ndarray:
    a = np.zeros(shape, np.uint8)
    a[y:y + h, x:x + w] = value
    return a


ROWS = {"ISIC_0000001": "1.0,0.0", "ISIC_0000002": "0.0,0.0", "ISIC_0000003": "0.0,1.0", "ISIC_0000004": "0.0,0.0",
        "ISIC_0000005": "0.0,0.0", "ISIC_0000006": "1.0,0.0", "ISIC_0000007": "0.0,0.0", "ISIC_0000008": "0.0,1.0",
        "ISIC_0000009": "1.0,1.0", "ISIC_0000012": "0.0,0.0", "ISIC_0000013": "0.5,0.0", "ISIC_0000014": "0.0,1.0"}


def _tree(raw: Path) -> None:
    rng = np.random.default_rng(0)
    tr, gt = raw / "ISIC-2017_Training_Data", raw / "ISIC-2017_Training_Part1_GroundTruth"
    for n in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14):
        _jpg(tr / f"ISIC_{n:07d}.jpg", rng)
    two = _rect(5, 4, 10, 8)
    two[20:24, 30:35] = 255                            # a second, smaller component (20 px >= box_min_area)
    _mask(gt / "ISIC_0000001_segmentation.png", two)
    _mask(gt / "ISIC_0000002_segmentation.png", _rect(2, 3, 6, 5, value=1), mode="P")
    _mask(gt / "ISIC_0000003_segmentation.png", np.full((H, W), 255, np.uint8))      # whole frame
    _mask(gt / "ISIC_0000004_segmentation.png", np.zeros((H, W), np.uint8))          # empty
    _mask(gt / "ISIC_0000006_segmentation.png", _rect(1, 1, 5, 5, shape=(H + 1, W)))  # wrong size
    for n in (7, 8, 9, 10, 11, 13, 14):                                              # no mask for 5
        _mask(gt / f"ISIC_{n:07d}_segmentation.png", _rect(10, 10, 8, 6))
    (tr / "ISIC_0000001_superpixels.png").write_bytes(b"never matched by the image glob")
    (tr / "ISIC-2017_Training_Data_metadata.csv").write_text("image_id,age_approximate,sex\n")
    for folder, n in (("ISIC-2017_Test_v2_Data", 9999), ("ISIC-2017_Validation_Data", 9998),
                      ("ISIC-2017_Other_Data", 9997)):  # not images: opening any of them would raise
        (raw / folder).mkdir()
        (raw / folder / f"ISIC_{n:07d}.jpg").write_bytes(b"official test / validation / unknown: never opened")
    rows = [f"{i},{v}" for i, v in ROWS.items()] + ["ISIC_0000010,1.0,0.0", "ISIC_0000010,0.0,0.0",
                                                    "ISIC_0000014,0.0,1.0"]
    (raw / "_downloads").mkdir()
    (raw / "_downloads" / "ISIC-2017_Training_Part3_GroundTruth.csv").write_bytes(
        ("\r\n".join([HEADER] + rows) + "\r\n").encode())
    (raw / "exclude.txt").write_text("ISIC_0000008\n")


def _entry(**args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"expected_counts": {"melanoma": 2, "nevus": 5, "seborrheic keratosis": 3},
                              "lesion_groups": {"MSK4_0010099": ["ISIC_0000001", "ISIC_0000007", "ISIC_0000099"]},
                              "exclude_id_files": ["exclude.txt"], **args})
    return e


def test_end_to_end(tmp_path):
    _tree(tmp_path)
    st = Counter()
    recs = list(iter_dataset(_entry(), tmp_path, stats=st, source="raw"))
    by = {Path(r["relpath"]).stem: r for r in recs}
    assert sorted(by) == ["ISIC_0000001", "ISIC_0000002", "ISIC_0000003", "ISIC_0000004", "ISIC_0000005",
                          "ISIC_0000006", "ISIC_0000007", "ISIC_0000014"]
    assert st["skipped_split:test"] == st["skipped_split:val"] == st["skipped_split:unknown"] == 1
    assert st["skip:excluded_id"] == st["skip:conflicting_csv_rows"] == st["skip:no_csv_row"] == 1
    assert st["skip:bad_csv_row"] == 2 and st["table:rows_without_image"] == 1          # ISIC_0000012
    assert st["lesion_groups:ids_without_image"] == 1 and st["group:lesion_id"] == 2
    for k in ("mask:several_components", "mask:normalized_to_L", "mask:covers_image", "mask:empty", "mask:missing",
              "mask:size_mismatch"):
        assert st[k] == 1, k
    assert st["invalid_records"] == 0 and st["records"] == 8
    assert {r["official_split"] for r in recs} == {"train"} and all(r["size"] == [W, H] for r in recs)
    assert [by[f"ISIC_{n:07d}"]["labels"] for n in (1, 2, 3, 4, 14)] == [
        ["melanoma"], ["nevus"], ["seborrheic keratosis"], ["nevus"], ["seborrheic keratosis"]]

    r1 = by["ISIC_0000001"]                            # largest component boxed; the fragment stays in the mask
    assert r1["relpath"] == "ISIC-2017_Training_Data/ISIC_0000001.jpg"
    assert r1["mask"] == str(tmp_path / "ISIC-2017_Training_Part1_GroundTruth" / "ISIC_0000001_segmentation.png")
    assert r1["mask_values"] == {"255": "melanoma"} and r1["mask_labels"] == ["melanoma"]
    assert r1["boxes"] == [[5.0, 4.0, 10.0, 8.0]] and r1["box_labels"] == ["melanoma"]
    r2 = by["ISIC_0000002"]                            # palette mask rewritten as 'L' {0, 255}
    assert Path(r2["mask"]) == tmp_path / m.DERIVED_MASKS / "ISIC_0000002_segmentation.png"
    with Image.open(r2["mask"]) as im:
        lm = np.asarray(im)
        assert im.mode == "L" and set(np.unique(lm).tolist()) == {0, 255} and int((lm == 255).sum()) == 30
    assert r2["boxes"] == [[2.0, 3.0, 6.0, 5.0]] and r2["mask_values"] == {"255": "nevus"}
    for n in (3, 4, 5, 6):                             # whole-frame, empty, missing, wrongly sized: label only
        r = by[f"ISIC_{n:07d}"]
        assert r["mask"] is None and r["mask_labels"] == [] and r["boxes"] == [] and r["labels"]

    r7 = by["ISIC_0000007"]                            # one lesion, one group, one side of the shared holdout
    assert r1["group"] == r7["group"] == "MSK4_0010099" and r1["split"] == r7["split"] == _side("MSK4_0010099")
    assert by["ISIC_0000014"]["group"] == "ISIC_0000014" and by["ISIC_0000014"]["split"] == _side("ISIC_0000014")
    assert by["ISIC_0000005"]["split"] == _side("ISIC_0000005")

    st2 = Counter()                                    # second run: the derived mask is reused, records unchanged
    assert list(iter_dataset(_entry(), tmp_path, stats=st2, source="raw")) == recs


def test_end_to_end_stops_on_bad_tables(tmp_path):
    _tree(tmp_path)
    with pytest.raises(AdapterError, match="expected_counts"):
        list(iter_dataset(_entry(expected_counts={"melanoma": 374, "seborrheic keratosis": 254, "nevus": 1372}),
                          tmp_path, source="raw"))
    with pytest.raises(AdapterError, match="header"):
        list(iter_dataset(_entry(table_header=["image_id", "seborrheic_keratosis", "melanoma"]), tmp_path,
                          source="raw"))
    with pytest.raises(AdapterError, match="does not exist"):
        list(iter_dataset(_entry(exclude_id_files=["missing.txt"]), tmp_path, source="raw"))


def test_holdout_uses_the_namespace_not_the_download_group(tmp_path):
    ctx = Context(ENTRY, tmp_path, tmp_path, ENTRY["adapter_args"])
    other = Context({"id": "isic2019", "source": {"download_group": "isic2019"}}, tmp_path, tmp_path,
                    {"holdout_namespace": "isic", "holdout_frac": 0.08})
    for g in ("ISIC_0000000", "ISIC_0012930", "MSK4_0010029"):
        assert m.holdout_split(ctx, g) == m.holdout_split(other, g) == _side(g)
