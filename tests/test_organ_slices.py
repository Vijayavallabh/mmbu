"""Shared multi-structure slicer (data_engine.adapters.custom.organ_slices): box rules, region vote, slice choice,
laterality, label bands and an end-to-end case through slice_case on a synthetic LPS volume."""
from collections import Counter

import nibabel as nib
import numpy as np
import pytest
from PIL import Image

from data_engine.adapters.custom import organ_slices as o


def test_class_boxes_rules():
    m = np.zeros((40, 40), bool)
    m[2:6, 2:6] = True
    m[20:30, 25:35] = True
    assert o.class_boxes(m, "union", 16) == ([[2.0, 2.0, 33.0, 28.0]], "ok")
    assert o.class_boxes(m, "union", 200) == ([], "small")
    assert o.class_boxes(m, "mask", 1) == ([], "mask")
    assert o.class_boxes(m, "components", 16) == ([[2.0, 2.0, 4.0, 4.0], [25.0, 20.0, 10.0, 10.0]], "ok")
    assert o.class_boxes(m, "components", 17) == ([], "small")
    m2 = m.copy()
    m2[24:26, 36:39] = True                       # a third piece joins the nearer instance (the right one)
    boxes, st = o.class_boxes(m2, "instances:2", 16)
    assert st == "ok" and boxes == [[2.0, 2.0, 4.0, 4.0], [25.0, 20.0, 14.0, 10.0]]
    assert o.class_boxes(m, "instances:2", 17)[1] == "small"


def test_slice_region_and_picks():
    assert o.slice_region({"a": 10, "b": 5, "c": 50}, {"a": "pelvis", "b": "pelvis"}, "abdomen") == ("pelvis", "a")
    assert o.slice_region({"bone": 99}, {"x": "chest"}, None) == (None, None)
    assert o.even_picks([1, 2, 3], 5) == [1, 2, 3] and o.even_picks(list(range(10)), 3) == [0, 4, 9]
    area = {1: np.array([0, 5, 9, 5, 0, 0]), 2: np.array([0, 0, 0, 0, 7, 0]), 3: np.array([3, 3, 3, 3, 3, 3])}
    picks, firsts = o.per_class_picks(area, set(range(6)), per_class=1, max_slices=3)
    assert firsts == {4, 2, 0} and picks == [0, 2, 4]           # every class's largest section first, rarest first
    picks, firsts = o.per_class_picks(area, set(range(6)), per_class=1, max_slices=6)
    assert set(picks) >= {0, 2, 4} and len(picks) <= 6


def test_lateral_failures_and_bands():
    lab = np.zeros((20, 10, 30), np.int16)
    lab[15:18, 2:5, 5:10] = 1                     # value 1 at large x = patient's right in RAS
    lab[2:5, 2:5, 5:10] = 2
    assert o.lateral_failures(lab, [(1, 2)]) == [] and o.lateral_failures(lab, [(2, 1)]) == ["2/1"]
    lab[1, 1, 28] = 2                             # stray speck far above: ignored (largest piece decides the top)
    lab[15:18, 2:5, 3:9] = 1                      # right top z 8, left top z 9
    st = Counter()
    out = o.apply_label_bands(lab, {1: 3.0, 2: 3.0}, [[1, 2]], dz=1.0, stats=st)
    # limits: right 8 - 3 = 5, left 9 - 3 = 6 -> shared 6: both keep slices >= 6 only
    assert not (out[..., :6] == 1).any() and not (out[..., :6] == 2).any()
    assert (out[..., 6:10] == 1).any() and (out[..., 6:10] == 2).any() and st["band_voxels_cleared:1"] > 0


def _write_case(tmp, lab_lps, img_lps, zooms=(1.0, 1.0, 2.0)):
    aff = np.diag([-zooms[0], -zooms[1], zooms[2], 1.0])       # LPS storage (x flipped vs RAS)
    ip, lp = tmp / "img.nii.gz", tmp / "lab.nii.gz"
    nib.save(nib.Nifti1Image(img_lps.astype(np.int16), aff), ip)
    nib.save(nib.Nifti1Image(lab_lps.astype(np.uint8), aff), lp)
    return ip, lp


def test_slice_case_end_to_end(tmp_path):
    lab = np.zeros((48, 40, 12), np.uint8)
    img = np.full(lab.shape, -1000, np.int16)
    img[4:44, 4:36, :] = 40
    lab[8:20, 10:30, 2:10] = 1                    # stored x 8-20 = patient's right side in LPS (x grows to the left)
    lab[30:42, 10:30, 2:10] = 2
    lab[22:26, 5:9, 4:8] = 3                      # a small mask-only class
    ip, lp = _write_case(tmp_path, lab, img)
    params = {"values": {"1": "right_thing", "2": "left_thing", "3": "loops"}, "intensity": "ct",
              "ct_windows": [[40, 400]], "select": "even", "max_slices": 4, "min_area": 30, "min_px_default": 4,
              "box_min_area": 16, "box_rules": {"loops": "mask"}, "regions": {"loops": "pelvis"},
              "default_region": "abdomen", "lateral_pairs": [[1, 2]]}
    job = {"image": str(ip), "label": str(lp), "case": "c1", "out_dir": str(tmp_path / "out"), "seed": "t::c1",
           "params": params}
    recs, st = o.slice_case(job)
    assert st["cases_sliced"] == 1 and 1 <= len(recs) <= 4
    r = recs[0]
    lm = np.asarray(Image.open(r["mask"]))
    assert Image.open(r["image"]).size == (48, 40)
    xs_right = np.nonzero(lm == 1)[1]
    xs_left = np.nonzero(lm == 2)[1]
    assert xs_right.mean() < xs_left.mean()       # radiological display: patient right on the viewer's left
    assert set(r["box_labels"]) <= {"right_thing", "left_thing"} and r["detection_ok"]
    assert r["body_part"] in ("abdomen", "pelvis") and r["labels"][0] in r["mask_labels"]
    bad = dict(job, params=dict(params, lateral_pairs=[[2, 1]]))
    recs2, st2 = o.slice_case(bad)
    assert recs2 == [] and st2["skip:laterality"] == 1
    lab[0, 0, 0] = 9
    ip, lp = _write_case(tmp_path, lab, img)
    with pytest.raises(ValueError, match="not in mask_values"):
        o.slice_case(job)
