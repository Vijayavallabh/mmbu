"""RibFrac adapter: split from folder + public id, info-CSV filtering and checks, display orientation, slice picks,
instance boxes, ungrounded crops, and a tiny synthetic end-to-end run of both modes (official test files and a
misfiled volume are present on disk but unreadable: they must never be opened)."""
from collections import Counter

import numpy as np
import pytest

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import ribfrac as m

F, T = m.FOLDERS, m.TEST_IDS


# ---- splits and info tables ----------------------------------------------------------------------------------------
def test_split_from_folder_and_public_id_only():
    assert m.case_number("RibFrac12-image.nii.gz") == (12, "image")
    assert m.case_number("RibFrac12-label.nii.gz") == (12, "label")
    assert m.case_number("RibFrac12-image.nii") == (None, None)
    assert m.volume_split("Part1/RibFrac1-image.nii.gz", F, T) == ("RibFrac1", "train")
    assert m.volume_split("Part1/RibFrac300-label.nii.gz", F, T) == ("RibFrac300", "train")
    assert m.volume_split("Part2/RibFrac301-image.nii.gz", F, T) == ("RibFrac301", "train")
    assert m.volume_split("Part2/RibFrac420-image.nii.gz", F, T) == ("RibFrac420", "train")
    assert m.volume_split("ribfrac-val-images/RibFrac421-image.nii.gz", F, T) == ("RibFrac421", "val")
    assert m.volume_split("ribfrac-val-labels/RibFrac500-label.nii.gz", F, T) == ("RibFrac500", "val")
    # official test ids are test wherever they lie; ids outside their folder's range and unknown folders are unknown
    assert m.volume_split("ribfrac-val-images/RibFrac501-image.nii.gz", F, T) == ("RibFrac501", "test")
    assert m.volume_split("Part1/RibFrac660-image.nii.gz", F, T) == ("RibFrac660", "test")
    assert m.volume_split("Part1/RibFrac301-image.nii.gz", F, T) == ("RibFrac301", "unknown")
    assert m.volume_split("Part2/RibFrac421-image.nii.gz", F, T) == ("RibFrac421", "unknown")
    assert m.volume_split("ribfrac-test-images/RibFrac10-image.nii.gz", F, T) == ("RibFrac10", "unknown")
    assert m.volume_split("Part1/sub/RibFrac1-image.nii.gz", F, T) == (None, "unknown")
    assert m.volume_split("RibFrac1-image.nii.gz", F, T) == (None, "unknown")
    assert m.id_split(450, None, F, T) == "val" and m.id_split(5, None, F, T) == "train"
    assert m.id_split(700, None, F, T) == "unknown" and m.id_split(600, None, F, T) == "test"


def _csv(path, rows, header="public_id,label_id,label_code"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header + "\n" + "".join(f"{p},{l},{c}\n" for p, l, c in rows))


def test_read_info_filters_rows_by_split_rule(tmp_path):
    _csv(tmp_path / "t.csv", [("RibFrac1", 0, 0), ("RibFrac1", 1, 3), ("RibFrac421", 1, 2), ("RibFrac555", 1, 1)])
    _csv(tmp_path / "v.csv", [("RibFrac421", 0, 0), ("RibFrac421", 1, -1), ("RibFrac2", 1, 1)])
    st = Counter()
    info = m.read_info({"train": ["t.csv"], "val": ["v.csv"]}, tmp_path, F, T, {"train", "val"}, stats=st)
    assert info == {"RibFrac1": {0: 0, 1: 3}, "RibFrac421": {0: 0, 1: -1}}
    assert st["info_rows"] == 4 and st["info_rows_skipped:val"] == 1 and st["info_rows_skipped:test"] == 1
    assert st["info_rows_skipped:train"] == 1
    only_train = m.read_info({"train": ["t.csv"], "val": ["v.csv"]}, tmp_path, F, T, {"train"})
    assert set(only_train) == {"RibFrac1"}
    _csv(tmp_path / "bad.csv", [("RibFrac1", 0, 0)], header="pid,label_id,label_code")
    with pytest.raises(AdapterError, match="header"):
        m.read_info({"train": ["bad.csv"]}, tmp_path, F, T, {"train"})
    _csv(tmp_path / "dup.csv", [("RibFrac1", 1, 1), ("RibFrac1", 1, 2)])
    with pytest.raises(AdapterError, match="repeated"):
        m.read_info({"train": ["dup.csv"]}, tmp_path, F, T, {"train"})


def test_info_problem_checks_rows_against_the_volume():
    codes = set(m.INSTANCE_CODES)
    assert m.info_problem({0: 0, 1: 2, 2: -1}, {1, 2}, codes) is None
    assert m.info_problem({0: 0}, set(), codes) is None                         # fracture-free val CT
    assert m.info_problem(None, {1}, codes) == "no_info_rows"
    assert m.info_problem({1: 2}, {1}, codes) == "background_row_missing"
    assert m.info_problem({0: 3, 1: 2}, {1}, codes) == "background_row_missing"
    assert m.info_problem({0: 0, 1: 7}, {1}, codes) == "unknown_label_code_7"
    assert m.info_problem({0: 0, 1: 0}, {1}, codes) == "unknown_label_code_0"
    assert m.info_problem({0: 0, 1: 1}, {1, 2}, codes) == "label_ids_differ_from_info"
    assert m.info_problem({0: 0, 1: 1, 2: 1}, {1}, codes) == "label_ids_differ_from_info"


# ---- geometry ------------------------------------------------------------------------------------------------------
def test_display_plan_radiological_convention():
    assert m.display_plan(("L", "P", "S")) == (2, True, False, False)
    assert m.display_plan(("R", "A", "S")) == (2, True, True, True)
    assert m.display_plan(("I", "P", "L")) == (0, False, False, False)       # kits23-style layout
    with pytest.raises(AdapterError):
        m.display_plan(("L", "R", "S"))
    # volume[x, y] with x growing to the patient's left (L) and y to posterior (P): display rows = y, columns = x
    lps = np.arange(6).reshape(3, 2)                    # x = 0..2, y = 0..1
    assert m.to_display(lps, m.display_plan("LPS")).tolist() == [[0, 2, 4], [1, 3, 5]]
    # the same anatomy stored R,A,S (x reversed: grows to the right; y reversed: grows to anterior) displays identically
    ras = lps[::-1, ::-1]
    assert m.to_display(ras, m.display_plan("RAS")).tolist() == [[0, 2, 4], [1, 3, 5]]
    vol = np.arange(24).reshape(2, 3, 4)
    assert np.array_equal(m.take_slice(vol, 2, 2), vol[:, :, 2]) and np.array_equal(m.take_slice(vol, 1, 0), vol[1])


def test_square_shape_and_diagonal_affine():
    assert m.square_shape((100, 200), 0.8, 0.8) == (100, 200)
    assert m.square_shape((100, 100), 1.0, 0.5) == (200, 100)
    assert m.is_diagonal(np.diag([-0.8, -0.8, 1.25, 1.0]))
    rot = np.diag([1.0, 1.0, 1.0, 1.0])
    rot[0, 1] = 0.2
    assert not m.is_diagonal(rot)


# ---- instances, slices, crops --------------------------------------------------------------------------------------
def test_instance_picks_include_the_largest_cross_section():
    area = np.array([0, 5, 30, 40, 90, 60, 25, 21, 3, 0])
    picks, top = m.instance_picks(area, 20, 3)
    assert top == 4 and 4 in picks and len(picks) == 3
    assert all(area[z] >= 20 for z in picks)
    assert picks == [4, 5, 7]                                      # even picks [3, 5, 7]: 3 (nearest, first) -> 4
    late = np.array([0, 30, 30, 30, 30, 30, 30, 99, 0])
    assert m.instance_picks(late, 20, 3) == ([2, 4, 7], 7)          # even pick 6 (nearest to 7) replaced by 7
    assert m.instance_picks(np.array([0, 25, 25, 0]), 20, 3) == ([1, 2], 1)     # short extent: all; first on ties
    assert m.instance_picks(np.array([0, 19, 5]), 20, 3) == ([], None)
    assert m.instance_picks(late, 20, 1) == ([7], 7)
    assert m.even_picks(list(range(10)), 3) == [1, 5, 8] and m.even_picks([4, 7], 5) == [4, 7]


def test_instance_areas_per_slice():
    lab = np.zeros((6, 5, 4), np.int32)
    lab[1:3, 1:3, 1] = 1
    lab[1:2, 1:2, 2] = 1
    lab[4, 4, 0:4] = 3                                              # id 2 absent
    a = m.instance_areas(lab, 2)
    assert sorted(a) == [1, 3]
    assert a[1].tolist() == [0, 4, 1, 0] and a[3].tolist() == [1, 1, 1, 1]
    assert m.instance_areas(lab, 0)[1].tolist() == [0, 3, 2, 0, 0, 0]


def test_one_box_per_instance_even_when_split():
    lm = np.zeros((20, 20), np.int32)
    lm[2:5, 2:5] = 1
    lm[10:12, 8:10] = 1                                             # second fragment of the same fracture
    lm[15:18, 15:19] = 2
    assert m.instance_box(lm, 1) == [2.0, 2.0, 8.0, 10.0]
    assert m.instance_box(lm, 2) == [15.0, 15.0, 4.0, 3.0]
    assert m.instance_box(lm, 3) is None


def test_crop_window_centring_shift_and_exclusions():
    lm = np.zeros((40, 40), np.int32)
    lm[18:22, 18:22] = 1
    assert m.crop_window(lm, 1, 10) == ((15, 15), "ok")
    lm2 = np.zeros((40, 40), np.int32)
    lm2[0:3, 36:40] = 1                                             # at the corner: window shifted inside
    assert m.crop_window(lm2, 1, 10) == ((0, 30), "ok")
    lm[16, 16] = 2                                                  # one pixel of another instance inside the window
    assert m.crop_window(lm, 1, 10) == (None, "other_instance_in_crop")
    lm[16, 16] = 0
    lm[10, 10] = 2                                                  # outside the window: fine
    assert m.crop_window(lm, 1, 10)[1] == "ok"
    big = np.zeros((40, 40), np.int32)
    big[5:30, 5:8] = 1
    assert m.crop_window(big, 1, 10) == (None, "instance_exceeds_crop")
    assert m.crop_window(lm, 1, 50) == (None, "slice_smaller_than_crop")
    assert m.crop_window(lm, 9, 10) == (None, "instance_absent")


def test_upscale_factor():
    assert m.upscale_factor(82, 256, 512) == 4          # 328 px
    assert m.upscale_factor(143, 256, 512) == 2         # 286 px
    assert m.upscale_factor(100, 256, 512) == 3
    assert m.upscale_factor(300, 256, 512) == 1
    assert m.upscale_factor(200, 256, 300) == 1         # x2 would pass the maximum
    assert m.upscale_factor(20, 64, 128) == 4


def test_window_choice_windowing_and_png_names(tmp_path):
    wins = [[400, 1200], [450, 1500], [500, 2000]]
    picks = [m.window_for("ribfrac", "RibFrac7", z, wins) for z in range(60)]
    assert picks == [m.window_for("ribfrac", "RibFrac7", z, wins) for z in range(60)]     # seeded: reruns agree
    assert set(picks) == {(400.0, 1200.0), (450.0, 1500.0), (500.0, 2000.0)}
    assert m.window_for("ribfrac", "RibFrac7", 3, [[400, 1200]]) == (400.0, 1200.0)
    hu = np.array([-1000, -200, 400, 1000, 3000], np.int16)                               # window -200..1000 HU
    assert m.window_u8(hu, (400.0, 1200.0)).tolist() == [0, 0, 128, 255, 255]
    assert m.slice_png(tmp_path, "RibFrac7", 7, (400.0, 1200.0)) == tmp_path / "RibFrac7" / "RibFrac7_axi0007_c400_w1200.png"
    assert m.crop_png(tmp_path, "RibFrac7", 7, 3, (450.0, 1500.0), 80.0, 4).name == \
        "RibFrac7_axi0007_i03_c450_w1500_80mm_x4.png"


def test_folder_table_and_resize():
    assert m._folders({}) == m.FOLDERS
    assert m._folders({"folders": {"Part1": ["train", 1, 300]}}) == {"Part1": ("train", 1, 300)}
    for bad in ({"X": ["test", 501, 660]}, {"X": ["train", 9, 1]}):
        with pytest.raises(AdapterError, match="folders"):
            m._folders({"folders": bad})
    lab = np.array([[0, 3], [7, 0]], np.int32)
    up = m.resize(lab, (4, 4), nearest=True)
    assert up.shape == (4, 4) and set(np.unique(up)) == {0, 3, 7}                       # labels never blended
    assert m.resize(lab, (2, 2), nearest=True) is lab
    img = m.resize(np.array([[0, 255]], np.uint8), (1, 4), nearest=False)
    assert img.shape == (1, 4) and img.dtype == np.uint8 and img[0, 0] < img[0, 3]


# ---- synthetic end-to-end ------------------------------------------------------------------------------------------
AFF = np.diag([-0.8, -0.8, 1.0, 1.0])                   # axis codes L, P, S like the RibFrac volumes


def _box(lab, lid, x0, x1, y0, y1, zs):
    for z in zs:
        lab[x0:x1, y0:y1, z] = lid


def _save(nib, path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(arr, AFF), path)


def _toy(nib, tmp_path):
    lab = np.zeros((40, 48, 12), np.uint8)              # x (to the patient's left), y (to posterior), z (superior)
    _box(lab, 1, 4, 12, 6, 14, [2, 3, 5, 6])            # Displaced: 64 px, 100 px at z 4
    _box(lab, 1, 4, 14, 6, 16, [4])
    _box(lab, 2, 30, 36, 30, 36, [3, 4, 5])             # label_code -1: 36 px; 10 px (ambiguous) at z 6
    _box(lab, 2, 30, 35, 30, 32, [6])
    _box(lab, 3, 30, 36, 4, 10, [8, 9])                 # Buckle: 36 px; 10 px at z 10
    _box(lab, 3, 30, 35, 4, 6, [10])
    _box(lab, 4, 14, 18, 20, 26, [2, 3, 4])             # Segmental: 24 px, inside id 1's crop window at z 4
    _box(lab, 5, 20, 26, 40, 45, [9, 10, 11])           # Nondisplaced: 30 px; 10 px at z 8
    _box(lab, 5, 20, 25, 40, 42, [8])
    img = np.full(lab.shape, 40, np.int16)
    img[lab > 0] = 700
    _save(nib, tmp_path / "Part1" / "RibFrac1-image.nii.gz", img)
    _save(nib, tmp_path / "Part1" / "RibFrac1-label.nii.gz", lab)
    vlab = np.zeros((40, 48, 12), np.uint8)
    _box(vlab, 1, 10, 16, 10, 16, [5, 6])
    _save(nib, tmp_path / "ribfrac-val-images" / "RibFrac421-image.nii.gz", np.full(vlab.shape, 40, np.int16))
    _save(nib, tmp_path / "ribfrac-val-labels" / "RibFrac421-label.nii.gz", vlab)
    _save(nib, tmp_path / "ribfrac-val-images" / "RibFrac435-image.nii.gz", np.full(vlab.shape, 40, np.int16))
    _save(nib, tmp_path / "ribfrac-val-labels" / "RibFrac435-label.nii.gz", np.zeros(vlab.shape, np.uint8))
    for rel in ("ribfrac-val-images/RibFrac555-image.nii.gz", "ribfrac-val-labels/RibFrac555-label.nii.gz",
                "Part1/RibFrac350-image.nii.gz", "Part1/RibFrac350-label.nii.gz"):
        (tmp_path / rel).write_bytes(b"official test / misfiled volume - must never be opened")
    _csv(tmp_path / "_downloads" / "train.csv", [("RibFrac1", 0, 0), ("RibFrac1", 1, 1), ("RibFrac1", 2, -1),
                                                 ("RibFrac1", 3, 3), ("RibFrac1", 4, 4), ("RibFrac1", 5, 2)])
    _csv(tmp_path / "_downloads" / "val.csv", [("RibFrac421", 0, 0), ("RibFrac421", 1, 2), ("RibFrac435", 0, 0),
                                               ("RibFrac555", 0, 0), ("RibFrac555", 1, 1)])


def _entry(mode, labels, extra=None):
    args = {"module": "data_engine.adapters.custom.ribfrac", "mode": mode,
            "info_csv": {"train": ["_downloads/train.csv"], "val": ["_downloads/val.csv"]},
            "ct_windows": [[400, 1200]], "min_area": 20, "max_slices_per_instance": 3, "max_boxes": 10, "workers": 1,
            **(extra or {})}
    return {"id": f"toy_ribfrac_{mode}", "source": {"download_group": "toy_ribfrac"}, "adapter": "custom",
            "labels": [{"native": n, "target": n, "provenance": "x"} for n in labels],
            "split": {"use": ["train", "val"], "group_key": "patient_id"}, "adapter_args": args}


TYPE_ARGS = {"label_values": {"1": "Displaced", "2": "Nondisplaced", "3": "Buckle", "4": "Segmental", "0": None,
                              "-1": None},
             "crop_mm": 16, "display_min_side": 64, "display_max_side": 128, "crop_exclude": ["Segmental"]}


def test_end_to_end_both_modes(tmp_path):
    nib = pytest.importorskip("nibabel")
    _toy(nib, tmp_path)
    st = Counter()
    frac = list(iter_dataset(_entry("fracture", ["rib fracture"]), tmp_path, stats=st))
    assert st["skipped_split:test"] == 1 and st["skipped_split:unknown"] == 1 and st["invalid_records"] == 0
    assert st["info_rows_skipped:test"] == 2 and st["cases:train"] == 1 and st["cases:val"] == 2
    assert st["cases_without_fractures"] == 1
    one = {r["z"]: r for r in frac if r["group"] == "RibFrac1"}
    assert sorted(one) == [2, 3, 4, 5, 6, 8, 9, 10, 11]
    assert all(r["official_split"] == "train" and r["labels"] == ["rib fracture"] for r in one.values())
    assert one[2]["instances"] == [1, 4] and one[2]["count"] == 2 and one[2]["detection_ok"]
    assert one[2]["boxes"] == [[4.0, 6.0, 8.0, 8.0], [14.0, 20.0, 4.0, 6.0]] and one[2]["size"] == [40, 48]
    assert one[4]["instances"] == [1, 2, 4] and one[4]["count"] == 3 and one[4]["largest_section"]
    assert one[6]["count"] is None and not one[6]["detection_ok"]          # id 2 has 10 px there (ambiguous)
    assert one[8]["count"] is None and not one[8]["detection_ok"]          # id 5 ambiguous
    assert one[9]["count"] == 2 and one[9]["codes"] == [3, 2]
    assert one[3]["mask_values"] == {"1": "rib fracture", "2": "rib fracture", "4": "rib fracture"}
    val = [r for r in frac if r["group"] == "RibFrac421"]
    assert len(val) == 2 and all(r["official_split"] == "val" for r in val)
    assert {r["split"] for r in one.values()} | {r["split"] for r in val} <= {"train", "holdout"}
    st2 = Counter()
    typ = list(iter_dataset(_entry("type", ["Displaced", "Nondisplaced", "Buckle", "Segmental"], TYPE_ARGS), tmp_path,
                            stats=st2))
    assert st2["invalid_records"] == 0 and st2["skipped_split:test"] == 1
    slices = {r["z"]: r for r in typ if r["kind"] == "slice" and r["group"] == "RibFrac1"}
    crops = [r for r in typ if r["kind"] == "crop"]
    assert sorted(slices) == [2, 3, 4, 5, 6, 8, 9, 10, 11]
    assert all(r["labels"] == [] for r in slices.values())                # whole slices are never ungrounded items
    assert slices[2]["box_labels"] == ["Displaced", "Segmental"] and slices[2]["detection_ok"]
    assert not slices[2]["msv_ok"]                                         # Segmental on the slice
    assert not slices[3]["detection_ok"] and slices[3]["instances"] == [1, 4]   # the -1 instance is on z 3
    assert slices[5]["box_labels"] == ["Displaced"] and slices[5]["mask_values"] == {"1": "Displaced"}
    assert not slices[8]["detection_ok"] and slices[9]["detection_ok"] and not slices[10]["detection_ok"]
    assert slices[9]["box_labels"] == ["Buckle", "Nondisplaced"]
    assert sorted((r["labels"][0], r["z"]) for r in crops if r["group"] == "RibFrac1") == [
        ("Buckle", 8), ("Buckle", 9), ("Displaced", 2), ("Displaced", 6), ("Nondisplaced", 9), ("Nondisplaced", 10),
        ("Nondisplaced", 11)]                                               # Displaced z 4: Segmental pixel in the crop
    assert sorted(r["z"] for r in crops if r["group"] == "RibFrac421") == [5, 6]
    assert all(r["official_split"] == "val" for r in crops if r["group"] == "RibFrac421")
    assert st2["crop_skip:other_instance_in_crop"] == 1 and st2["crop_skip:excluded_label:Segmental"] == 3
    assert all(r["size"] == [80, 80] and not r["boxes"] and r["mask"] is None for r in crops)
    assert all(r["relpath"].endswith(f"#axial{r['z']}#i{r['instance']}") for r in crops)
    # the same slice renders to the same PNG in both entries and both entries hold out the same patients
    shared = {r["relpath"]: r for r in frac}
    for r in slices.values():
        assert shared[r["relpath"]]["image"] == r["image"] and shared[r["relpath"]]["split"] == r["split"]
    from PIL import Image
    png = np.asarray(Image.open(slices[2]["image"]))
    assert png.shape == (48, 40) and png[6:14, 4:12].min() == 191 and png[0, 0] == 51   # 700 / 40 HU in [-200, 1000]


def test_mode_and_label_checks(tmp_path):
    nib = pytest.importorskip("nibabel")
    _toy(nib, tmp_path)
    with pytest.raises(AdapterError, match="mode"):
        list(iter_dataset(_entry("organ", ["rib fracture"]), tmp_path))
    with pytest.raises(AdapterError, match="single native"):
        list(iter_dataset(_entry("fracture", ["rib fracture", "Buckle"]), tmp_path))
    with pytest.raises(AdapterError, match="label_values"):
        list(iter_dataset(_entry("type", ["Displaced", "Buckle"], TYPE_ARGS), tmp_path))
