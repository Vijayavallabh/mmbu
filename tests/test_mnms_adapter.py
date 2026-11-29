"""M&Ms adapter on a synthetic release: the exact training layout and its guards, the information CSV read by External
code first (rows of other subjects are never parsed), the ED/ES frames of the CSV checked against the label maps,
uint8 label maps with scl_slope 1/85, the short-axis display (data[:, :, z, t].T), speck erasure, the structures slice
choice (unlabelled slices skipped, first and last labelled slices kept, partial label sets at the base and apex), the
per-frame-volume percentile window and the PNG shared by both entries, the pathology mid-ventricular slice rule with
label_values and exclude_pathologies, core's group-hash holdout identical in both entries, and both registry entries.
Real-data checks run only while the raw release is on disk."""
import copy
import csv
import hashlib
import random
import zlib
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset, raw_available
from data_engine.adapters.custom import mnms as m
from data_engine.download import raw_dir
from data_engine.registry.ledger import DATASETS, assert_dataset_approved

STRUCT = yaml.safe_load((DATASETS / "mnms_structures.yaml").read_text())
PATHO = yaml.safe_load((DATASETS / "mnms_pathology.yaml").read_text())
X, Y, Z, T = 20, 16, 6, 5
SMALL = {"expected_subjects": 4, "display_min_side": 0, "box_min_area": 3, "min_area": 10, "workers": 1}
# code: (VendorName, Vendor, Centre, ED, ES, Pathology, base at high z, uint8 label map)
SUBJECTS = {
    "A1B2C3": ("Siemens", "A", "1", 0, 2, "DCM", True, False),
    "D4E5F6": ("Philips", "B", "2", 4, 1, "NOR", False, True),
    "G7H8I9": ("Philips", "B", "3", 3, 0, "Other", True, False),
    "J1K2L3": ("Siemens", "A", "1", 1, 3, "HCM", True, False),
}


def _slice_labels(kind: str, frame: str) -> np.ndarray:
    """(X, Y) label slice in array index space. 'mid': myocardium ring around an enclosed LV, RV left of the ring (RV
    narrower at ES); 'base': ring with an LV that reaches the background (open ring), no RV; 'apex': a myocardium cap."""
    s = np.zeros((X, Y), dtype=np.float32)
    if kind in ("mid", "base"):
        s[4:12, 4:12] = 2                       # myocardium ring, display box [4, 4, 8, 8]
        s[6:10, 6:10] = 1                       # LV cavity 16 px, display box [6, 6, 4, 4]
        if kind == "base":
            s[6:10, 10:12] = 1                  # the cavity reaches y = 11, next to background at y = 12
    if kind == "mid":
        s[1:4, 5:11] = 3 if frame == "ED" else 0
        if frame == "ES":
            s[2:4, 5:11] = 3                    # RV 12 px at ES, 18 px at ED
    if kind == "apex":
        s[6:10, 6:10] = 2
    return s


def _labels(base_high: bool, ed: int, es: int) -> np.ndarray:
    """(X, Y, Z, T): labels at ED and ES only; slices 0 and 5 unlabelled, 1-4 run apex -> base (base_high) or
    base -> apex; slice 2 also holds a 2-px myocardium speck."""
    lab = np.zeros((X, Y, Z, T), dtype=np.float32)
    kinds = ["apex", "mid", "mid", "base"] if base_high else ["base", "mid", "mid", "apex"]
    for name, t in (("ED", ed), ("ES", es)):
        for z, kind in zip(range(1, 5), kinds):
            lab[:, :, z, t] = _slice_labels(kind, name)
        lab[18, 14:16, 2, t] = 2
    return lab


def _image(code: str, lab: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(zlib.crc32(code.encode()))
    img = rng.uniform(20, 60, lab.shape).astype(np.float32)
    img += np.isin(lab, (1, 3)) * 300.0 + (lab == 2) * 40.0
    img[:, 0, :, :] = 0.0                       # a zero border row: voxels at the volume minimum
    return img


def _affine(base_high: bool) -> np.ndarray:
    # RAS: slice axis +S (away from the apex: base at high z) or -S (toward the apex: base at low z)
    return np.diag([-1.5, -1.5, 10.0, 1.0]) if base_high else np.diag([1.5, 1.5, -10.0, 1.0])


def _write_nii(arr: np.ndarray, path: Path, affine: np.ndarray, dtype=np.float32, zooms=(1.5, 1.5, 10.0, 1.0)):
    im = nib.Nifti1Image(arr.astype(np.float32), affine)
    im.set_data_dtype(dtype)                    # uint8 from float labels: nibabel scales 0..3 -> 0/85/170/255
    im.header.set_zooms(zooms)
    nib.save(im, str(path))


def _write_subject(labeled: Path, code: str, lab: np.ndarray | None = None, img_shape=None, zooms=None,
                   img_affine=None) -> None:
    vn, v, c, ed, es, pat, base_high, u8 = SUBJECTS.get(code, ("Siemens", "A", "1", 0, 2, "DCM", True, False))
    d = labeled / code
    d.mkdir(parents=True, exist_ok=True)
    lab = _labels(base_high, ed, es) if lab is None else lab
    img = _image(code, lab)
    if img_shape is not None:
        img = np.zeros(img_shape, dtype=np.float32) + 30.0
    aff = _affine(base_high)
    zooms = zooms or (1.5, 1.5, 10.0, 1.0)
    _write_nii(img, d / f"{code}_sa.nii.gz", aff if img_affine is None else img_affine, zooms=zooms)
    _write_nii(lab, d / f"{code}_sa_gt.nii.gz", aff, np.uint8 if u8 else np.float32, zooms=zooms)


def _write_csv(path: Path, subjects: dict, extra_rows=()) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(m.COLUMNS)
        for i, (code, (vn, v, c, ed, es, pat, _, _)) in enumerate(subjects.items()):
            w.writerow([i, code, vn, v, c, ed, es, 50, pat, "M", "", 80])
        for row in extra_rows:
            w.writerow(row)


# rows of non-training subjects that would break any parser looking past the External code
OTHER_ROWS = [["90", "Z9Y8X7", "GE", "C", "4", "x", "y", "?", "XYZ", "?", "?", "?", "spill"],
              ["91", "Q1W2E3", "Canon"]]


def make_raw(tmp: Path, subjects=None) -> Path:
    subjects = subjects or SUBJECTS
    raw = tmp / "raw"
    labeled = raw / m.ROOT / "Training" / "Labeled"
    labeled.mkdir(parents=True)
    for code in subjects:
        _write_subject(labeled, code)
    _write_csv(raw / m.ROOT / m.INFO_CSV, subjects, OTHER_ROWS)
    return raw


def _entry(base: dict, use=None, **args) -> dict:
    e = copy.deepcopy(base)
    e["adapter_args"].update({**SMALL, **args})
    if use is not None:
        e["split"]["use"] = list(use)
    return e


def _run(raw: Path, entry: dict):
    st = Counter()
    recs = list(iter_dataset(entry, raw, raw.parent / "work", st, source="raw"))
    return recs, st


def _window(code: str, t: int, data3: np.ndarray, pct=((0.0, 1.0), (99.0, 99.9))):
    rng = random.Random(f"mnms::{code}::t{t}")
    sample = data3[data3 > data3.min()]
    lo = float(np.percentile(sample, rng.uniform(*pct[0])))
    hi = float(np.percentile(sample, rng.uniform(*pct[1])))
    return lo, hi


def test_structures_records_display_masks_and_boxes(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = _run(raw, _entry(STRUCT))
    assert len(recs) == 4 * 2 * 4 and not st.get("invalid_records")           # 4 subjects x 2 frames x 4 labelled
    assert st["slices_unlabelled"] == 4 * 2 * 2 and st["components_erased:MYO"] == 8   # the speck, every frame
    assert {r["official_split"] for r in recs} == {"train"} and {r["group"] for r in recs} == set(SUBJECTS)
    by = {(r["group"], r["frame"], r["slice"]): r for r in recs}
    mid = by[("A1B2C3", "ED", 2)]
    assert mid["relpath"] == f"{m.ROOT}/Training/Labeled/A1B2C3/A1B2C3_sa.nii.gz#t00_sax02" and mid["t"] == 0
    assert mid["labels"] == mid["mask_labels"] == ["LV", "MYO", "RV"] and mid["size"] == [X, Y]
    assert mid["mask_values"] == {"1": "LV", "2": "MYO", "3": "RV"} and mid["detection_ok"] is True
    assert mid["box_labels"] == ["LV", "MYO", "RV"]
    assert mid["boxes"] == [[6.0, 6.0, 4.0, 4.0], [4.0, 4.0, 8.0, 8.0], [1.0, 5.0, 3.0, 6.0]]   # x = array axis 0
    assert by[("A1B2C3", "ES", 2)]["t"] == 2 and by[("A1B2C3", "ES", 2)]["boxes"][2] == [2.0, 5.0, 2.0, 6.0]
    lm = np.asarray(Image.open(mid["mask"]))
    want = _slice_labels("mid", "ED").T.astype(np.uint8)                    # the speck at x = 18 is erased
    assert lm.shape == (Y, X) and np.array_equal(lm, want)
    assert Path(mid["image"]).name.startswith("A1B2C3_t00_sax02_x1_w") and Image.open(mid["image"]).mode == "L"
    base, apex = by[("A1B2C3", "ED", 4)], by[("A1B2C3", "ED", 1)]          # base at high z for A1B2C3
    assert base["labels"] == ["LV", "MYO"] and base["sax_from_base"] == 0.0
    assert apex["labels"] == ["MYO"] and apex["sax_from_base"] == 1.0 and mid["sax_from_base"] == round(2 / 3, 3)
    flipped = by[("D4E5F6", "ED", 1)]                                       # base at low z for D4E5F6
    assert flipped["labels"] == ["LV", "MYO"] and flipped["sax_from_base"] == 0.0 and flipped["t"] == 4
    assert mid["vendor"] == "Siemens" and mid["centre"] == 1 and by[("G7H8I9", "ED", 2)]["vendor"] == "Philips"
    assert st["records_with:LV+MYO+RV"] == 16 and st["records_with:LV+MYO"] == 8 and st["records_with:MYO"] == 8


def test_window_is_per_frame_volume_and_png_matches(tmp_path):
    raw = make_raw(tmp_path)
    recs, _ = _run(raw, _entry(STRUCT))
    r = next(r for r in recs if r["group"] == "J1K2L3" and r["frame"] == "ES" and r["slice"] == 3)
    img = nib.load(str(raw / m.ROOT / "Training" / "Labeled" / "J1K2L3" / "J1K2L3_sa.nii.gz"))
    data3 = np.asarray(img.dataobj[..., 3], dtype=np.float32)
    lo, hi = _window("J1K2L3", 3, data3)
    assert r["mri_window"] == [round(lo, 3), round(hi, 3)] and lo > 0                # the zero row is excluded
    want = (np.clip((data3[:, :, 3].T - lo) / (hi - lo), 0, 1) * 255).round().astype(np.uint8)
    assert np.array_equal(np.asarray(Image.open(r["image"])), want)
    same = [x for x in recs if x["group"] == "J1K2L3" and x["frame"] == "ES"]
    assert len({tuple(x["mri_window"]) for x in same}) == 1                           # one window per frame volume


def test_max_slices_keeps_basal_and_apical_slices(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = _run(raw, _entry(STRUCT, max_slices=2))
    assert len(recs) == 4 * 2 * 2 and st["slices_capped"] == 4 * 2 * 2
    assert {r["slice"] for r in recs} == {1, 4}                     # the basal-most and apical-most labelled slices
    assert m.evenly([1, 2, 3, 4], 3) == [1, 3, 4] and m.evenly([3], 8) == [3]


def test_upscale_by_integer_factor(tmp_path):
    raw = make_raw(tmp_path)
    recs, _ = _run(raw, _entry(STRUCT, display_min_side=40, display_max_side=48))     # longer side 20 -> x2 = 40
    r = next(r for r in recs if r["group"] == "A1B2C3" and r["frame"] == "ED" and r["slice"] == 2)
    assert r["size"] == [2 * X, 2 * Y] and r["boxes"][0] == [12.0, 12.0, 8.0, 8.0] and "_x2_" in r["image"]
    lm = np.asarray(Image.open(r["mask"]))
    assert np.array_equal(lm, np.repeat(np.repeat(_slice_labels("mid", "ED").T, 2, axis=0), 2, axis=1))
    assert m.display_factor(196, 240, 384, 512) == 2 and m.display_factor(320, 320, 384, 512) == 1


def test_pathology_mid_ventricular_slices_labels_and_exclusion(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = _run(raw, _entry(PATHO))
    assert st["skip:pathology_excluded:Other"] == 1 and "G7H8I9" not in {r["group"] for r in recs}
    assert len(recs) == 3 * 3 and Counter(r["frame"] for r in recs) == Counter({"ED": 6, "ES": 3})
    by = {r["group"]: r["labels"] for r in recs}
    assert by == {"A1B2C3": ["DCM"], "D4E5F6": ["Healthy vol."], "J1K2L3": ["HCM"]}       # NOR -> Healthy vol.
    a = sorted((r["frame"], r["slice"]) for r in recs if r["group"] == "A1B2C3")
    assert a == [("ED", 2), ("ED", 3), ("ES", 2)]          # mid candidates 2, 3 (middle 2.5; tie -> lower slice)
    assert all(not r.get("mask") and not r["boxes"] for r in recs)
    assert m.central([2, 3, 6], 1, 4.0) == [3] and m.central([1, 2, 3], 2, 2.0) == [1, 2]


def test_pathology_skips_excluded_centres(tmp_path):
    subjects = dict(SUBJECTS)
    subjects["D4E5F6"] = ("Philips", "B", "3", 4, 1, "NOR", False, True)          # a centre-3 subject with a real code
    raw = make_raw(tmp_path, subjects)
    recs, st = _run(raw, _entry(PATHO))
    assert st["skip:centre_excluded:3"] == 1 and st["skip:pathology_excluded:Other"] == 1
    assert {r["group"] for r in recs} == {"A1B2C3", "J1K2L3"}
    recs, st = _run(raw, _entry(PATHO, exclude_centres=[]))
    assert "D4E5F6" in {r["group"] for r in recs} and not st.get("skip:centre_excluded:3")
    recs, st = _run(raw, _entry(STRUCT))                                     # structures never reads the column
    assert "D4E5F6" in {r["group"] for r in recs}


def test_both_entries_share_slice_pngs(tmp_path):
    raw = make_raw(tmp_path)
    s_recs, _ = _run(raw, _entry(STRUCT))
    s_img = {r["relpath"]: r["image"] for r in s_recs}
    before = {p: Path(p).read_bytes() for p in s_img.values()}
    p_recs, _ = _run(raw, _entry(PATHO))
    assert p_recs and all(s_img[r["relpath"]] == r["image"] for r in p_recs)   # one PNG per slice ...
    assert all(Path(r["image"]).read_bytes() == before[r["image"]] for r in p_recs)   # ... rewritten identically


def test_holdout_is_core_group_hash_identical_in_both_entries(tmp_path):
    raw = make_raw(tmp_path)
    s_recs, _ = _run(raw, _entry(STRUCT, holdout_frac=0.5))
    p_recs, _ = _run(raw, _entry(PATHO, holdout_frac=0.5))
    want = {c: "holdout" if int(hashlib.sha1(f"mnms::{c}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < 0.5 else "train"
            for c in SUBJECTS}
    assert set(want.values()) == {"train", "holdout"}                           # the fixture covers both sides
    for recs in (s_recs, p_recs):
        side = {}
        for r in recs:
            assert side.setdefault(r["group"], r["split"]) == r["split"] == want[r["group"]]


def test_uint8_label_maps_are_decoded(tmp_path):
    raw = make_raw(tmp_path)
    gt = nib.load(str(raw / m.ROOT / "Training" / "Labeled" / "D4E5F6" / "D4E5F6_sa_gt.nii.gz"))
    assert str(gt.get_data_dtype()) == "uint8"
    assert set(np.unique(np.asanyarray(gt.dataobj.get_unscaled())).tolist()) == {0, 85, 170, 255}
    assert not np.array_equal(np.asanyarray(gt.dataobj), np.rint(np.asanyarray(gt.dataobj)))   # 1.00000002 ...
    recs, _ = _run(raw, _entry(STRUCT))
    r = next(r for r in recs if r["group"] == "D4E5F6" and r["slice"] == 2)
    assert r["labels"] == ["LV", "MYO", "RV"]


def test_parallel_run_matches_serial(tmp_path):
    raw = make_raw(tmp_path)
    serial, _ = _run(raw, _entry(STRUCT))
    parallel, _ = _run(raw, _entry(STRUCT, workers=2))
    assert serial == parallel


def test_csv_reader_reads_training_rows_only(tmp_path):
    raw = make_raw(tmp_path)
    rows = m.read_training_rows(raw / m.ROOT / m.INFO_CSV, list(SUBJECTS))
    assert set(rows) == set(SUBJECTS) and set(rows["A1B2C3"]) == set(m.KEEP)       # Age, Sex, ... never kept
    assert rows["D4E5F6"]["Pathology"] == "NOR" and rows["D4E5F6"]["ED"] == "4"
    with pytest.raises(AdapterError):                                            # a training subject without a row
        m.read_training_rows(raw / m.ROOT / m.INFO_CSV, list(SUBJECTS) + ["N0R0W0"])


@pytest.mark.parametrize("damage, reason", [("header", "header"), ("duplicate", "several rows"),
                                            ("bad_frame", "bad frame field"), ("short_training_row", "malformed")])
def test_csv_guards(tmp_path, damage, reason):
    raw = make_raw(tmp_path)
    path = raw / m.ROOT / m.INFO_CSV
    lines = path.read_text().splitlines()
    if damage == "header":
        lines[0] = lines[0].replace("Pathology", "Diagnosis")
    elif damage == "duplicate":
        lines.append(lines[1])
    elif damage == "bad_frame":
        lines[1] = lines[1].replace(",0,2,", ",x,2,", 1)
    else:
        lines[1] = ",".join(lines[1].split(",")[:6])
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(AdapterError, match=reason):
        _run(raw, _entry(STRUCT))


@pytest.mark.parametrize("damage, reason", [
    ("validation", "unexpected entries"), ("testing", "unexpected entries"), ("unlabeled", "unexpected entries"),
    ("stray_file", "unexpected entries"), ("subject_file", "cine and its ground truth only"),
    ("bad_name", "unexpected entry"), ("count", "expected 5"), ("frames", "labels at frames"),
    ("fraction", "non-integer"), ("value", "outside mask_values"), ("shape", "disagree"), ("pixels", "non-square"),
    ("affine", "different geometry")])
def test_guards(tmp_path, damage, reason):
    raw = make_raw(tmp_path)
    root, labeled = raw / m.ROOT, raw / m.ROOT / "Training" / "Labeled"
    entry = _entry(STRUCT)
    if damage == "validation":
        (root / "Validation").mkdir()
    elif damage == "testing":
        (root / "Testing").mkdir()
    elif damage == "unlabeled":
        (root / "Training" / "Unlabeled").mkdir()
    elif damage == "stray_file":
        (root / "notes.txt").write_text("x")
    elif damage == "subject_file":
        (labeled / "A1B2C3" / "A1B2C3_sa_es.nii.gz").write_bytes(b"x")
    elif damage == "bad_name":
        (labeled / "abc").mkdir()
    elif damage == "count":
        entry = _entry(STRUCT, expected_subjects=5)
    elif damage == "frames":                                                 # labels at a frame the CSV does not name
        lab = _labels(True, 0, 2)
        lab[:, :, 2, 4] = _slice_labels("mid", "ED")
        _write_subject(labeled, "A1B2C3", lab)
    elif damage == "fraction":
        lab = _labels(True, 0, 2)
        lab[0, 0, 0, 0] = 0.5
        _write_subject(labeled, "A1B2C3", lab)
    elif damage == "value":
        lab = _labels(True, 0, 2)
        lab[0, 0, 0, 0] = 4
        _write_subject(labeled, "A1B2C3", lab)
    elif damage == "shape":
        _write_subject(labeled, "A1B2C3", img_shape=(X, Y, Z, T + 1))
    elif damage == "pixels":
        _write_subject(labeled, "A1B2C3", zooms=(1.4, 1.5, 10.0, 1.0))
    else:
        _write_subject(labeled, "A1B2C3", img_affine=np.diag([1.5, 1.5, 10.0, 1.0]))
    with pytest.raises(AdapterError, match=reason):
        _run(raw, entry)


def test_unknown_pathology_code_raises(tmp_path):
    subjects = dict(SUBJECTS)
    subjects["J1K2L3"] = ("Siemens", "A", "1", 1, 3, "MINF", True, False)       # not a native, not mapped
    raw = make_raw(tmp_path, subjects)
    with pytest.raises(AdapterError, match="neither a native nor mapped"):
        _run(raw, _entry(PATHO))


def test_no_usable_split_reads_nothing(tmp_path):
    recs, st = _run(tmp_path / "missing_raw", _entry(STRUCT, use=["val"]))      # the raw dir is never listed
    assert not recs and st["skipped_split:train"] == 1


def test_unit_helpers():
    lm = np.zeros((6, 8), dtype=np.int32)
    lm[0:3, 0:3] = 2
    lm[5, 7] = 2
    lm[4, 0:2] = 1
    out, removed = m.erase_small(lm, [1, 2], 3)
    assert removed == Counter({1: 1, 2: 1}) and out[5, 7] == 0 and not (out == 1).any() and (out == 2).sum() == 9
    ring = np.zeros((7, 7), dtype=np.int32)
    ring[1:6, 1:6] = 2
    ring[2:5, 2:5] = 1
    assert m.lv_enclosed(ring, 1, 2)
    ring[3, 5] = 0                                                               # open the ring
    ring[3, 4] = 1
    assert not m.lv_enclosed(ring, 1, 2) and not m.lv_enclosed(np.zeros((3, 3), dtype=np.int32), 1, 2)
    assert m.base_is_high_z(_affine(True)) and not m.base_is_high_z(_affine(False))
    assert m.frames_of({"ED": "29", "ES": "9"}, ["ED", "ES"]) == {"ED": 29, "ES": 9}
    with pytest.raises(AdapterError):
        m.frames_of({"ED": "3", "ES": "3"}, ["ED", "ES"])


# ---- registry --------------------------------------------------------------------------------------------------------
def test_registry_entries():
    for e, mode in ((STRUCT, "structures"), (PATHO, "pathology")):
        a = e["adapter_args"]
        assert e["adapter"] == "custom" and e["source"]["download_group"] == "mnms" and a["mode"] == mode
        assert a["status"].startswith("WRITTEN 2026-11-28") and a["expected_subjects"] == 150
        assert e["split"]["use"] == ["train"] and a["root"] == m.ROOT and a["info_csv"] == m.INFO_CSV
        assert {int(k): v for k, v in a["mask_values"].items()} == {1: "LV", 2: "MYO", 3: "RV"}
        assert "holdout_frac" not in a and "group_from" not in a and "split_from" not in a
        assert_dataset_approved(e["id"])                       # license fields unchanged since the ledger approval
    render_args = ("display_min_side", "display_max_side", "mri_percentiles")
    assert all(STRUCT["adapter_args"][k] == PATHO["adapter_args"][k] for k in render_args)   # one PNG per slice
    assert {lab["native"] for lab in STRUCT["labels"]} == {"LV", "MYO", "RV"}
    assert {t["type"] for t in STRUCT["tasks"]} == {"grounded_mask", "grounded_box", "detection"}
    natives = {lab["native"]: lab for lab in PATHO["labels"]}
    assert "Other" not in natives and PATHO["adapter_args"]["exclude_pathologies"] == ["Other"]
    assert PATHO["adapter_args"]["exclude_centres"] == [3] and "exclude_centres" not in STRUCT["adapter_args"]
    assert PATHO["adapter_args"]["label_values"] == {"NOR": "Healthy vol."} and "NOR" in natives["Healthy vol."]["renderings"]
    assert {"DCM", "HCM", "HHD", "ARV"} <= set(natives) and PATHO["adapter_args"]["slices_per_frame"] == {"ED": 2, "ES": 1}
    assert [t["type"] for t in PATHO["tasks"]] == ["ungrounded_classification"]


# ---- the real release (while it is on disk) --------------------------------------------------------------------------
REAL = raw_dir(STRUCT)


@pytest.mark.skipif(not raw_available(REAL) or not (REAL / m.ROOT).is_dir(), reason="M&Ms raw release not on disk")
def test_real_release_layout_and_training_rows():
    codes = m.list_subjects(REAL / m.ROOT, 150)
    rows = m.read_training_rows(REAL / m.ROOT / m.INFO_CSV, codes)
    assert len(rows) == 150 and set(rows) == set(codes)
    assert Counter(r["Pathology"] for r in rows.values()) == Counter({"DCM": 54, "HCM": 49, "NOR": 38, "ARV": 8, "HHD": 1})
    assert Counter((r["VendorName"], r["Centre"]) for r in rows.values()) == \
        Counter({("Siemens", "1"): 75, ("Philips", "2"): 50, ("Philips", "3"): 25})
    held = sorted(c for c in codes if int(hashlib.sha1(f"mnms::{c}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < 0.08)
    assert held == ["A7D9L8", "A7M7P8", "B3P3R1", "B9E0Q1", "C1G5Q0", "C4R8T7", "C6J5P1", "D3F9H9", "E0M3U7", "E3T0Z2",
                    "F3G5K5", "G2J1M5", "H3U1Y1", "J6K6P5", "O0S9V7", "P0S5Y0", "S1S3Z7"]
    code = "A6B5G9"                                            # one of the six uint8 label maps (scl_slope 1/85)
    img, lab, _ = m.load_subject(REAL / m.ROOT / "Training" / "Labeled" / code / f"{code}_sa.nii.gz",
                                 REAL / m.ROOT / "Training" / "Labeled" / code / f"{code}_sa_gt.nii.gz", [1, 2, 3])
    frames = m.frames_of(rows[code], ["ED", "ES"])
    assert sorted(t for t in range(lab.shape[3]) if lab[..., t].any()) == sorted(frames.values())
    assert set(np.unique(lab).tolist()) == {0, 1, 2, 3} and img.shape == lab.shape
