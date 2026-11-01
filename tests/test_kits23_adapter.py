"""KiTS23 adapter: case-number split, slice selection, histology mapping, speck cleanup, instance boxes, and a tiny
synthetic end-to-end run (official test case present on disk but unreadable: it must never be opened)."""
from collections import Counter

import numpy as np
import pytest

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import kits23 as m

TRAIN = m.training_numbers({})


def test_case_split_from_number_only():
    assert len(TRAIN) == 489 and min(TRAIN) == 0 and max(TRAIN) == 588
    assert m.case_split("case_00000.nii.gz", TRAIN) == ("case_00000", "train")
    assert m.case_split("case_00299.nii.gz", TRAIN) == ("case_00299", "train")
    assert m.case_split("case_00300.nii.gz", TRAIN) == ("case_00300", "test")     # 300-399 never released
    assert m.case_split("case_00400.nii.gz", TRAIN) == ("case_00400", "train")
    assert m.case_split("case_00588.nii.gz", TRAIN) == ("case_00588", "train")
    assert m.case_split("case_00589.nii.gz", TRAIN) == ("case_00589", "test")     # official test 589-698
    assert m.case_split("case_00698.nii.gz", TRAIN) == ("case_00698", "test")
    assert m.case_split("case_589.nii.gz", TRAIN) == (None, "unknown")
    assert m.case_split("interpolated_case_00001.nii.gz", TRAIN) == (None, "unknown")


def test_training_cases_may_not_reach_test_numbers():
    assert m.training_numbers({"training_cases": [[0, 2], [400, 401]]}) == frozenset({0, 1, 2, 400, 401})
    with pytest.raises(AdapterError, match="overlap"):
        m.training_numbers({"training_cases": [[0, 299], [400, 600]]})
    with pytest.raises(AdapterError, match="bad case range"):
        m.case_numbers([[5, 1]])


def test_even_picks_centres_of_equal_parts():
    assert m.even_picks(list(range(10)), 3) == [1, 5, 8]
    assert m.even_picks([4, 7], 5) == [4, 7]
    assert m.even_picks([], 3) == [] and m.even_picks([1, 2], 0) == []
    assert m.even_picks(list(range(100, 112)), 4) == [101, 104, 107, 110]


def test_select_slices_priority_and_gap():
    kidney = np.zeros(40, int)
    kidney[5:35] = 500
    tumor = np.zeros(40, int)
    tumor[20:24] = 300
    cyst = np.zeros(40, int)
    cyst[30] = 80
    areas = {1: kidney, 2: tumor, 3: cyst}
    plan = [(3, 50, 2), (2, 100, 3), (1, 200, 3)]
    # cyst: its only slice 30; tumor: 3 of slices 20-23 -> 20, 22, 23, but 23 lies within gap 2 of the chosen tumor
    # slice 22 -> 20 and 22; kidney targets 10, 20, 30: 20 and 30 are chosen and show kidney, so only 10 is added
    assert m.select_slices(areas, plan, gap=2) == [10, 20, 22, 30]
    assert m.select_slices(areas, plan, gap=1) == [10, 20, 22, 23, 30]
    assert m.select_slices({1: kidney}, [(1, 600, 3)], gap=1) == []            # nothing reaches min px


def test_histology_slices_prefer_large_cross_sections():
    area = np.array([0, 10, 40, 90, 100, 95, 60, 20, 0], float)
    ok = np.ones(9, bool)
    # threshold max(30, 0.5 * 100) = 50 -> slices 3, 4, 5, 6; 2 picks at centres -> 4 and 6 (gap 1 keeps both)
    assert m.histology_slices(area, ok, n=2, frac=0.5, min_px=30, gap=1) == [4, 6]
    ok[4] = False                                                             # slice 4 has no single tumor box
    assert m.histology_slices(area, ok, n=5, frac=0.5, min_px=30, gap=1) == [3, 5, 6]
    assert m.histology_slices(area, ok, n=5, frac=0.5, min_px=30, gap=2.5) == [3, 6]
    assert m.histology_slices(np.zeros(4), np.ones(4, bool), 3, 0.5, 1, 1) == []


def test_histology_label_mapping_never_renames():
    natives = {"clear_cell_rcc", "papillary_rcc", "cyst", "other"}
    assert m.histology_label("clear_cell_rcc", natives, {"other"}) == ("clear_cell_rcc", "ok")
    assert m.histology_label(" papillary_rcc ", natives, {"other"}) == ("papillary_rcc", "ok")
    assert m.histology_label(None, natives, {"other"}) == (None, "null")
    assert m.histology_label("", natives, {"other"}) == (None, "null")
    assert m.histology_label("other", natives, {"other"}) == (None, "excluded:other")
    assert m.histology_label("Clear Cell RCC", natives, {"other"}) == (None, "unknown_label:Clear Cell RCC")


def test_instance_count_26_connectivity():
    v = np.zeros((6, 6, 6), bool)
    v[1, 1, 1] = v[2, 2, 2] = True                                            # diagonal neighbours: one component
    v[4:6, 4:6, 4:6] = True
    assert m.instance_count(v) == (2, [8, 2])
    assert m.instance_count(v, min_voxels=3) == (1, [8])
    assert m.instance_count(np.zeros((2, 2, 2), bool)) == (0, [])


def test_absorb_small_3d_specks_take_their_surroundings():
    v = np.zeros((9, 9, 9), np.uint8)
    v[1:6, 1:6, 1:6] = 2                                                      # tumor
    v[3, 3, 3] = 1                                                            # 1-voxel kidney island inside the tumor
    v[8, 8, 8] = 2                                                            # stray tumor voxel in background
    out, n = m.absorb_small_3d(v, {1: 2, 2: 2, 3: 2})
    assert out[3, 3, 3] == 2 and out[8, 8, 8] == 0 and n == Counter({1: 1, 2: 1})
    assert v[3, 3, 3] == 1                                                    # input untouched
    same, n0 = m.absorb_small_3d(v, {1: 1, 2: 1})
    assert same is v and not n0


def test_kidney_instances_fragments_join_nearest_kidney():
    region = np.zeros((10, 10, 40), bool)
    region[2:8, 2:8, 2:10] = True                                             # kidney A (patient right)
    region[2:8, 2:8, 28:36] = True                                            # kidney B
    region[4:5, 4:5, 12:13] = True                                            # fragment beside A
    region[4:5, 4:5, 25:26] = True                                            # fragment beside B
    ids, k = m.kidney_instances(region, [1.0, 1.0, 1.0], main_min_voxels=100)
    assert k == 2 and ids[4, 4, 12] == ids[4, 4, 5] and ids[4, 4, 25] == ids[4, 4, 30] != ids[4, 4, 5]
    ids1, k1 = m.kidney_instances(region, [1.0, 1.0, 1.0], main_min_voxels=10_000)   # none that big: no grouping
    assert k1 == 4 and len(np.unique(ids1[region])) == 4


def test_absorb_specks_merges_erases_and_fills_holes():
    lm = np.zeros((20, 20), np.int32)
    lm[2:12, 2:12] = 1                                                        # kidney
    lm[5, 5] = 2                                                              # 1-px tumor speck inside kidney
    lm[8, 8] = 0                                                              # pinhole
    lm[16, 16] = 3                                                            # isolated cyst speck
    lm[0, 18:20] = 0
    out, n = m.absorb_specks(lm, [1, 2, 3], speck_area=4)
    assert n == 3 and out[5, 5] == 1 and out[8, 8] == 1 and out[16, 16] == 0
    assert lm[5, 5] == 2                                                      # input untouched
    big = np.zeros((20, 20), np.int32)
    big[2:12, 2:12] = 1
    big[4:8, 4:8] = 0                                                         # 16-px hole = renal sinus, kept
    out2, n2 = m.absorb_specks(big, [1, 2, 3], speck_area=16)
    assert n2 == 0 and (out2[4:8, 4:8] == 0).all()
    corner = np.zeros((10, 10), np.int32)
    corner[0:3, 0:3] = 1
    corner[0, 0] = 0                                                          # background at the border is not a hole
    out3, _ = m.absorb_specks(corner, [1], speck_area=4)
    assert out3[0, 0] == 0


def test_instance_boxes_group_fragments_by_instance():
    lm = np.zeros((30, 40), np.int32)
    lm[5:25, 2:8] = 1                                                         # right kidney parenchyma, left part
    lm[5:25, 12:14] = 1                                                       # ... thin rim beyond the tumor
    lm[5:25, 8:12] = 2                                                        # tumor
    lm[8:22, 28:36] = 1                                                       # other kidney
    inst = np.zeros_like(lm)
    inst[5:25, 2:14] = 1                                                      # kidney region instance ids
    inst[8:22, 28:36] = 2
    boxes, why = m.instance_boxes(lm, 1, inst, min_area=4, max_outside=0.3)
    # first kidney: largest fragment 120 px of 160 (outside 25% <= 30%) -> boxed around the 6-px-wide fragment
    assert why == "ok" and boxes == [[2.0, 5.0, 6.0, 20.0], [28.0, 8.0, 8.0, 14.0]]
    boxes, why = m.instance_boxes(lm, 1, inst, min_area=4, max_outside=0.1)
    assert boxes is None and why == "split_instance"                         # no partial kidney boxes on the slice
    assert m.instance_boxes(lm, 3, inst, 4, 0.1) == ([], "absent")
    t, why = m.instance_boxes(lm, 2, (lm == 2).astype(np.int32), 4, 0.1)
    assert why == "ok" and t == [[8.0, 5.0, 4.0, 20.0]]
    # an 80-px tumor below box_min_area 100: no tumor box at all on the slice (never a tiny or partial box set)
    assert m.instance_boxes(lm, 2, (lm == 2).astype(np.int32), 100, 0.1) == (None, "small_instance")


# ---- synthetic end-to-end ----------------------------------------------------------------------------------------
AFF = np.array([[0, 0, -0.8, 0], [0, -0.8, 0, 0], [-2.5, 0, 0, 0], [0, 0, 0, 1]], float)    # axis codes I, P, L


def _case(nib, root, name, tumors, cyst=False):
    vol = np.full((12, 48, 64), -1000.0)
    vol[:, 6:42, 4:60] = 40.0                                                 # body
    lab = np.zeros((12, 48, 64), np.uint8)
    lab[2:10, 18:34, 8:22] = 1                                                # kidney on the patient's right (viewer left)
    lab[2:10, 18:34, 42:56] = 1                                               # kidney on the patient's left
    for z0, z1, x0 in tumors:
        lab[z0:z1, 18:34, x0:x0 + 6] = 2                                    # cuts the kidney in two
    if cyst:
        lab[4:7, 20:24, 48:52] = 3
    vol[lab == 1] = 180.0
    vol[lab == 2] = 90.0
    vol[lab == 3] = 10.0
    for sub, arr in (("images", vol), ("segmentations", lab)):
        (root / sub).mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(arr, AFF), root / sub / name)


def _entry(mode, labels, extra):
    args = {"mode": mode, "root": "hf", "mask_values": {1: "kidney", 2: "tumor", 3: "cyst"}, "ct_windows": [[40, 400]],
            "speck_area": 4, "box_min_area": 4, "max_outside_frac": 0.1, "min_gap_mm": 2.0, "workers": 1,
            "kidney_main_mm3": 1000, **extra}
    return {"id": f"toy_kits_{mode}", "source": {"download_group": "toy_kits"}, "adapter": "custom",
            "labels": [{"native": n, "target": n, "provenance": "x"} for n in labels],
            "split": {"use": ["train", "val"], "group_key": "case_id"},
            "adapter_args": {"module": "data_engine.adapters.custom.kits23", **args}}


def test_end_to_end_modes_and_unread_test_case(tmp_path):
    nib = pytest.importorskip("nibabel")
    import json
    root = tmp_path / "hf"
    _case(nib, root, "case_00001.nii.gz", tumors=[(3, 8, 14)], cyst=True)    # one tumor, inside the right kidney
    _case(nib, root, "case_00002.nii.gz", tumors=[(3, 8, 14), (3, 8, 44)])   # two tumors
    _case(nib, root, "case_00003.nii.gz", tumors=[(3, 8, 14)])               # subtype 'other'
    for sub in ("images", "segmentations"):                                  # official test case: corrupt, never read
        (root / sub / "case_00600.nii.gz").write_bytes(b"not a volume - must never be opened")
    (tmp_path / "_downloads").mkdir()
    (tmp_path / "_downloads" / "kits23.json").write_text(json.dumps([
        {"case_id": "case_00001", "tumor_histologic_subtype": "papillary_rcc"},
        {"case_id": "case_00002", "tumor_histologic_subtype": "clear_cell_rcc"},
        {"case_id": "case_00003", "tumor_histologic_subtype": "other"},
        {"case_id": "case_00600", "tumor_histologic_subtype": "clear_cell_rcc"}]))
    seg_args = {"class_priority": ["cyst", "tumor", "kidney"], "slices_per_class": {"cyst": 1, "tumor": 2, "kidney": 2},
                "class_min_mm2": {"cyst": 5, "tumor": 10, "kidney": 20}}
    st = Counter()
    seg = list(iter_dataset(_entry("segmentation", ["kidney", "tumor", "cyst"], seg_args), tmp_path, stats=st))
    assert st["skipped_split:test"] == 1 and st["invalid_records"] == 0 and st["cases:train"] == 3
    assert {r["group"] for r in seg} == {"case_00001", "case_00002", "case_00003"}
    r1 = [r for r in seg if r["group"] == "case_00001"]
    assert any("cyst" in r["mask_labels"] for r in r1) and all(r["count"] is None for r in seg)
    with_tumor = [r for r in r1 if "tumor" in r["mask_labels"]][0]
    # kidney on the viewer's left is cut by the tumor (columns 8-13 | tumor 14-19 | 20-21): split -> no kidney boxes
    assert "kidney" not in with_tumor["box_labels"] and with_tumor["box_labels"].count("tumor") == 1
    assert with_tumor["boxes"][with_tumor["box_labels"].index("tumor")] == [14.0, 18.0, 6.0, 16.0]
    plain = [r for r in seg if r["group"] == "case_00003" and r["mask_labels"] == ["kidney"]]
    assert plain and plain[0]["box_labels"] == ["kidney", "kidney"] and plain[0]["size"] == [64, 48]
    hist_args = {"labels_json": "_downloads/kits23.json", "label_field": "tumor_histologic_subtype",
                 "case_key": "case_id", "exclude_values": ["other", None], "max_slices": 3, "largest_frac": 0.5,
                 "tumor_min_mm2": 10}
    st2 = Counter()
    hist = list(iter_dataset(_entry("histology", ["clear_cell_rcc", "papillary_rcc", "other"], hist_args), tmp_path,
                             stats=st2))
    assert st2["skipped_split:test"] == 1 and st2["skip:not_single_tumor"] == 1 and st2["skip:subtype_excluded:other"] == 1
    assert hist and {r["group"] for r in hist} == {"case_00001"}
    assert all(r["labels"] == ["papillary_rcc"] and r["box_labels"] == ["papillary_rcc"] for r in hist)
    assert all(r["boxes"] == [[14.0, 18.0, 6.0, 16.0]] and r["mask"] is None for r in hist)
    assert len({r["relpath"] for r in hist}) == len(hist) <= 3
    # the same slice renders to the same PNG in both entries (window seeded by download group, case and slice)
    shared = {r["relpath"]: r["image"] for r in seg}
    assert all(shared[r["relpath"]] == r["image"] for r in hist if r["relpath"] in shared)
