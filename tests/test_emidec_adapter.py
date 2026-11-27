"""EMIDEC adapter: the training-release layout (exact names, case counts, clinical files), the short-axis slice display
(data[:, :, z].T), label maps with small components erased, per-component boxes, the integer upscale, official split
'train' for every record although split.use names val, the N/P-stratified case holdout in core's hash order, the
guards, and the registry entry. Real-data checks run only while the raw release is on disk."""
import copy
import hashlib
import zlib
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset, raw_available
from data_engine.adapters.custom import emidec as m
from data_engine.download import raw_dir
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "emidec_structures.yaml").read_text())
NATIVES = {1: "cavity", 2: "normal myocardium", 3: "myocardial infarction", 4: "no-reflow"}
SMALL = {"expected_cases": {"N": 2, "P": 3}, "display_min_side": 0, "box_min_area": 3, "min_area": 10}
X, Y, Z = 20, 16, 3


def _labels(kind: str) -> np.ndarray:
    """(X, Y, Z) label map in array index space. Slice 0 is empty; slices 1 and 2 hold a cavity block, a myocardium
    block split in two pieces and, for P cases, an infarction block with a no-reflow core; slice 1 also holds a 2-px
    stray myocardium piece (under box_min_area 3)."""
    lab = np.zeros((X, Y, Z), dtype=np.uint8)
    for z in (1, 2):
        lab[2:6, 10:14, z] = 1                      # cavity: display box [2, 10, 4, 4]
        lab[8:12, 2:5, z] = 2                       # myocardium piece A: 12 px, display box [8, 2, 4, 3]
        lab[14:16, 2:4, z] = 2                      # myocardium piece B: 4 px
        if kind == "P":
            lab[8:13, 8:12, z] = 3                  # infarction 5 x 4 minus the core
            lab[9:11, 9:11, z] = 4                  # no-reflow core 2 x 2 = 4 px
    lab[18, 14:16, 1] = 2                           # stray 2-px piece on slice 1
    return lab


def _write_case(root: Path, case: str, lab: np.ndarray | None = None, zooms=(1.5, 1.5, 10.0), img_shape=None) -> None:
    rng = np.random.default_rng(zlib.crc32(case.encode()))
    lab = _labels(case[5]) if lab is None else lab
    img = rng.uniform(1900, 2600, img_shape or lab.shape).astype(np.float64)
    for sub, arr, dtype in (("Images", img, np.float64), ("Contours", lab, np.uint8)):
        d = root / case / sub
        d.mkdir(parents=True, exist_ok=True)
        im = nib.Nifti1Image(arr.astype(dtype), np.diag([-1.0, -1.0, 1.0, 1.0]))
        im.header.set_zooms(zooms[:arr.ndim])
        nib.save(im, str(d / f"{case}.nii.gz"))
    (root / f"Case {case[5:]}.txt").write_text("Sex: M\nAge: 60\n")


CASES = ["Case_N001", "Case_N002", "Case_P003", "Case_P004", "Case_P005"]


def make_raw(tmp: Path) -> Path:
    raw = tmp / "raw"
    root = raw / m.ROOT
    root.mkdir(parents=True)
    (root / "Readme.txt").write_text("The datasets consist of 5 cases\n")
    for c in CASES:
        _write_case(root, c)
    return raw


def _entry(use=None, **args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({**SMALL, **args})
    if use is not None:
        e["split"]["use"] = list(use)
    return e


def _run(raw: Path, entry: dict | None = None):
    st = Counter()
    recs = list(iter_dataset(entry or _entry(), raw, raw.parent / "work", st, source="raw"))
    return recs, st


def _sha_order(cases):
    return sorted(cases, key=lambda c: int(hashlib.sha1(f"emidec::{c}".encode()).hexdigest()[:8], 16))


def test_records_display_masks_and_boxes(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = _run(raw)
    assert len(recs) == 10 and st["slices_skipped:small_or_unlabelled"] == 5     # slice 0 of each case is empty
    assert {r["official_split"] for r in recs} == {"train"}                    # split.use names val: never tagged
    assert ENTRY["split"]["use"] == ["train", "val"]
    by = {(r["group"], r["slice"]): r for r in recs}
    p1 = by[("Case_P003", 1)]
    assert p1["relpath"] == f"{m.ROOT}/Case_P003/Images/Case_P003.nii.gz#sax1" and p1["size"] == [X, Y]
    assert p1["labels"] == p1["mask_labels"] == sorted(NATIVES.values())
    assert p1["mask_values"] == {str(k): v for k, v in NATIVES.items()}
    assert p1["box_labels"] == ["cavity", "normal myocardium", "normal myocardium", "myocardial infarction",
                                "no-reflow"]
    assert p1["boxes"][0] == [2.0, 10.0, 4.0, 4.0]                             # x = array axis 0, y = axis 1 (.T)
    assert p1["boxes"][1] == [8.0, 2.0, 4.0, 3.0] and p1["boxes"][2] == [14.0, 2.0, 2.0, 2.0]   # largest piece first
    assert p1["boxes"][4] == [9.0, 9.0, 2.0, 2.0] and p1["detection_ok"] is True
    lm = np.asarray(Image.open(p1["mask"]))
    want = _labels("P")[:, :, 1].T.copy()
    want[14:16, 18] = 0                                                        # the stray piece is erased
    assert lm.shape == (Y, X) and np.array_equal(lm, want)
    img = Image.open(p1["image"])
    assert img.mode == "L" and img.size == (X, Y) and Path(p1["image"]).name == "Case_P003_sax01_x1.png"
    n1 = by[("Case_N001", 2)]
    assert n1["labels"] == ["cavity", "normal myocardium"] and set(n1["mask_values"]) == {"1", "2"}
    assert st["stray_components_removed"] == 5 and st["components:no-reflow"] == 6 and not st.get("invalid_records")


def test_upscale_by_integer_factor(tmp_path):
    raw = make_raw(tmp_path)
    recs, _ = _run(raw, _entry(display_min_side=40, display_max_side=48))      # longer side 20 -> x2 = 40 <= 48
    r = next(r for r in recs if r["group"] == "Case_P004" and r["slice"] == 2)
    assert r["size"] == [2 * X, 2 * Y] and r["boxes"][0] == [4.0, 20.0, 8.0, 8.0]
    lm = np.asarray(Image.open(r["mask"]))
    assert np.array_equal(lm, np.repeat(np.repeat(_labels("P")[:, :, 2].T, 2, axis=0), 2, axis=1))
    assert Image.open(r["image"]).size == (2 * X, 2 * Y) and r["image"].endswith("_sax02_x2.png")
    assert m.display_factor(16, 20, 40, 39) == 1 and m.display_factor(240, 139, 384, 512) == 2


def test_holdout_is_stratified_by_letter_in_core_hash_order(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = _run(raw)
    side = {}
    for r in recs:
        assert side.setdefault(r["group"], r["split"]) == r["split"]           # every slice of a case on one side
    held = {c for c, s in side.items() if s == "holdout"}
    want = {_sha_order(["Case_N001", "Case_N002"])[0], _sha_order(["Case_P003", "Case_P004", "Case_P005"])[0]}
    assert held == want == m.holdout_cases("emidec", CASES, 0.08)              # max(1, round(0.08 n)) per letter
    assert st["cases:holdout:N"] == 1 and st["cases:holdout:P"] == 1 and st["cases:train:P"] == 2
    assert m.holdout_cases("emidec", CASES, 0.0) == set()
    many = [f"Case_N{i:03d}" for i in range(1, 34)] + [f"Case_P{i:03d}" for i in range(34, 101)]
    h = m.holdout_cases("emidec", many, 0.08)
    assert Counter(c[5] for c in h) == Counter({"N": 3, "P": 5})
    assert m.case_order("emidec", CASES) == _sha_order(CASES)


@pytest.mark.parametrize("damage", ["test_folder", "other_case", "stray_file", "count", "no_clinical", "value",
                                    "shape", "pixels", "group_from"])
def test_guards(tmp_path, damage):
    raw = make_raw(tmp_path)
    root = raw / m.ROOT
    entry = _entry()
    if damage == "test_folder":
        (root / "test").mkdir()
    elif damage == "other_case":
        (root / "Case_T001").mkdir()                                       # not a training case name
    elif damage == "stray_file":
        (root / "notes.md").write_text("x")
    elif damage == "count":
        entry = _entry(expected_cases={"N": 3, "P": 3})
    elif damage == "no_clinical":
        (root / "Case P004.txt").unlink()
    elif damage == "value":
        lab = _labels("P")
        lab[0, 0, 1] = 5
        _write_case(root, "Case_P005", lab)
    elif damage == "shape":
        _write_case(root, "Case_P005", img_shape=(X, Y + 1, Z))
    elif damage == "pixels":
        _write_case(root, "Case_N002", zooms=(1.4, 1.5, 10.0))
    else:
        entry = _entry(group_from="re:(?P<g>Case_[NP])")
    with pytest.raises(AdapterError):
        _run(raw, entry)


def test_no_usable_split_reads_nothing(tmp_path):
    recs, st = _run(tmp_path / "missing_raw", _entry(use=["val"]))         # the raw dir is never listed
    assert not recs and st["skipped_split:train"] == 1


def test_unit_helpers():
    lm = np.zeros((6, 8), dtype=np.int32)
    lm[0:3, 0:3] = 2
    lm[5, 7] = 2
    lm[4, 0:2] = 4
    out, n = m.erase_small(lm, [2, 4], 3)
    assert n == 2 and out[5, 7] == 0 and not (out == 4).any() and (out == 2).sum() == 9
    assert m.evenly(list(range(12)), 10) == [0, 1, 2, 4, 5, 6, 7, 9, 10, 11] and m.evenly([3, 4], 10) == [3, 4]


# ---- registry --------------------------------------------------------------------------------------------------------
def test_registry_entry():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "emidec"
    assert {int(k): v for k, v in a["mask_values"].items()} == NATIVES
    assert {lab["native"] for lab in ENTRY["labels"]} == set(NATIVES.values())
    assert a["expected_cases"] == {"N": 33, "P": 67} and a["root"] == m.ROOT
    assert ENTRY["split"]["group_key"] == "case_id" and "train" in ENTRY["split"]["use"]
    assert "official" in ENTRY["split"] and "val" not in ENTRY["split"]["official"]   # no official validation split
    assert a["box_min_area"] >= 1 and a["max_slices"] >= 10 and "holdout_frac" not in a
    assert a["status"].startswith("WRITTEN 2026-11-27") and "images" not in a and "label_pair" not in a
    assert {t["type"] for t in ENTRY["tasks"]} == {"grounded_mask", "grounded_box", "detection"}


# ---- the real release (while it is on disk) --------------------------------------------------------------------------
REAL = raw_dir(ENTRY)


@pytest.mark.skipif(not raw_available(REAL) or not (REAL / m.ROOT).is_dir(), reason="EMIDEC raw release not on disk")
def test_real_release_layout():
    cases = m.list_cases(REAL / m.ROOT, ENTRY["adapter_args"]["expected_cases"])
    assert len(cases) == 100 and Counter(c[5] for c in cases) == Counter({"N": 33, "P": 67})
    assert sorted(int(c[6:]) for c in cases) == list(range(1, 101))
    assert sorted(m.holdout_cases("emidec", cases, 0.08)) == ["Case_N016", "Case_N024", "Case_N070", "Case_P004",
                                                               "Case_P009", "Case_P091", "Case_P092", "Case_P097"]
    case = "Case_P091"                                                     # one of the 14 uint16 label maps
    img = nib.load(str(REAL / m.ROOT / case / "Images" / f"{case}.nii.gz"))
    seg = nib.load(str(REAL / m.ROOT / case / "Contours" / f"{case}.nii.gz"))
    assert img.shape == seg.shape == (217, 262, 6) and str(seg.get_data_dtype()) == "uint16"
    assert set(np.unique(np.asanyarray(seg.dataobj)).tolist()) == {0, 1, 2, 3, 4}
