"""HNTS-MRG 2024 adapter: the registry args against the module's guards, path-only split, train_ids guard, mask checks,
radiological display, slice selection, cleanup, instance boxes, the per-volume window, and a tiny synthetic end-to-end
run (a non-training patient and a registered volume are present on disk but unreadable: they must never be opened)."""
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import hntsmrg2024 as m

TRAIN = frozenset({2, 3, 201})


def test_scan_split_from_path_only():
    assert m.scan_split("HNTSMRG24_train/2/preRT/2_preRT_T2.nii.gz", TRAIN) == ("2", "preRT", "train")
    assert m.scan_split("HNTSMRG24_train/201/midRT/201_midRT_T2.nii.gz", TRAIN) == ("201", "midRT", "train")
    assert m.scan_split("HNTSMRG24_train/7/preRT/7_preRT_T2.nii.gz", TRAIN) == ("7", "preRT", "test")
    unknown = (None, None, "unknown")
    for rel in ("HNTSMRG24_train/2/midRT/2_preRT_T2_registered.nii.gz",   # registered pre-RT volume
                "HNTSMRG24_train/2/preRT/2_preRT_mask.nii.gz",           # a mask is never a scan
                "HNTSMRG24_train/02/preRT/02_preRT_T2.nii.gz",           # leading zero: not a released folder name
                "HNTSMRG24_train/2/midRT/2_preRT_T2.nii.gz",             # folder and file timepoint disagree
                "HNTSMRG24_train/3/preRT/2_preRT_T2.nii.gz",             # folder and file patient disagree
                "HNTSMRG24_test/2/preRT/2_preRT_T2.nii.gz",              # another archive layout
                "x/HNTSMRG24_train/2/preRT/2_preRT_T2.nii.gz"):
        assert m.scan_split(rel, TRAIN) == unknown, rel


def test_registry_entry_args_match_the_module():
    """The registry YAML's adapter_args pass the module's own guards; 'parts' (generic nifti_seg) would run the module
    once per part and duplicate every record, and split_from is retired (train_ids is the single source)."""
    import yaml

    from data_engine.adapters.core import Context
    from data_engine.registry.ledger import DATASETS
    entry = yaml.safe_load((DATASETS / "hntsmrg2024_gtv.yaml").read_text())
    a = entry["adapter_args"]
    assert entry["adapter"] == "custom" and entry["source"]["download_group"] == "hntsmrg2024"
    assert not {"parts", "split_from", "split_default", "module"} & set(a)
    ids = m.train_id_set(a)
    assert len(ids) == a["expected_patients"] == 150 and (min(ids), max(ids)) == (2, 201)
    ctx = Context(entry, Path("/nonexistent"), Path("/nonexistent"), a)
    p = m._params(ctx)
    assert p["names"] == {1: "GTVp", 2: "GTVn"} and sorted(p["class_priority"]) == ["GTVn", "GTVp"]
    assert {lab["native"] for lab in entry["labels"]} == {"GTVp", "GTVn"}
    for tp in m.TIMEPOINTS:
        rel = f"HNTSMRG24_train/42/{tp}/42_{tp}_T2.nii.gz"
        assert m.scan_split(rel, ids) == ("42", tp, "train") and ctx.group(rel) == "42"
    assert m.scan_split("HNTSMRG24_train/7/preRT/7_preRT_T2.nii.gz", ids)[2] == "test"   # 7 is not released
    assert tuple(a["timepoints"]) == m.TIMEPOINTS and int(a["workers"]) <= m.MAX_WORKERS


def test_train_ids_guard():
    assert m.train_id_set({"train_ids": [2, 3, 201], "expected_patients": 3}) == TRAIN
    with pytest.raises(AdapterError, match="required"):
        m.train_id_set({})
    with pytest.raises(AdapterError, match="distinct"):
        m.train_id_set({"train_ids": [2, 2, 3]})
    with pytest.raises(AdapterError, match="expected_patients"):
        m.train_id_set({"train_ids": [2, 3], "expected_patients": 150})


def test_label_volume_checks_values():
    lab, why = m.label_volume(np.array([[0.0, 1.0], [2.0, 0.0]], np.float32), [1, 2])
    assert why == "ok" and lab.dtype == np.uint8 and lab.tolist() == [[0, 1], [2, 0]]
    assert m.label_volume(np.array([0.0, 0.5]), [1, 2]) == (None, "non_integral_mask")
    assert m.label_volume(np.array([0, 1, 3], np.int16), [1, 2]) == (None, "unlisted_mask_values")
    assert m.label_volume(np.zeros(3, np.uint8), [1, 2])[1] == "ok"


def test_display_is_radiological():
    # RAS array: axis 0 toward the patient's right, axis 1 toward anterior
    s = np.zeros((4, 3), int)
    s[3, 2] = 1                                    # most right, most anterior
    s[0, 0] = 2                                    # most left, most posterior
    d = m.display(s)
    assert d.shape == (3, 4)
    assert d[0, 0] == 1                            # anterior up, patient right on the viewer's left
    assert d[2, 3] == 2


def test_canonical_zooms_follow_axis_reordering():
    ornt = np.array([[1, 1], [0, -1], [2, 1]])     # source axis 0 -> RAS axis 1, axis 1 -> axis 0
    assert m.canonical_zooms([0.5, 0.7, 2.0], ornt) == [0.7, 0.5, 2.0]
    assert m.square_shape((100, 200), 0.5, 1.0) == (100, 400)
    assert m.square_shape((100, 200), 0.5, 0.5) == (100, 200)


def test_even_picks_and_select_slices():
    assert m.even_picks(list(range(10)), 3) == [1, 5, 8]
    assert m.even_picks([4, 7], 5) == [4, 7]
    assert m.even_picks([], 3) == [] and m.even_picks([1, 2], 0) == []
    p = np.zeros(30, int)
    p[10:20] = 100                                 # GTVp on slices 10-19
    n = np.zeros(30, int)
    n[2:6] = 50                                    # GTVn on slices 2-5
    n[18] = 60
    plan = [(1, 80, 2), (2, 40, 3)]
    # GTVp: 2 picks of 10-19 -> 12, 17; GTVn candidates 2, 3, 4, 5, 18 -> picks 2, 4, 18 (18 shows no GTVp >= 80)
    assert m.select_slices({1: p, 2: n}, plan, gap=2) == [2, 4, 12, 17, 18]
    # gap 2.5: GTVn 4 lies within 2.5 slices of the chosen GTVn slice 2 -> dropped
    assert m.select_slices({1: p, 2: n}, plan, gap=2.5) == [2, 12, 17, 18]
    assert m.select_slices({1: p}, [(1, 500, 3)], gap=1) == []


def test_absorb_small_3d_and_specks():
    v = np.zeros((12, 12, 12), np.uint8)
    v[1:6, 1:6, 1:6] = 2
    v[3, 3, 3] = 1                                 # 1-voxel GTVp island inside a node
    v[8:11, 8:11, 8:11] = 1                        # the primary tumor (largest GTVp component)
    v[8, 1, 1] = 2                                 # stray node voxel in background
    out, n = m.absorb_small_3d(v, {1: 2, 2: 2})
    assert out[3, 3, 3] == 2 and out[8, 1, 1] == 0 and n == Counter({1: 1, 2: 1})
    assert v[3, 3, 3] == 1                         # input untouched
    same, n0 = m.absorb_small_3d(v, {1: 1, 2: 0})
    assert same is v and not n0
    tiny = np.zeros((6, 6, 6), np.uint8)
    tiny[2, 2, 2] = 1                              # a 1-voxel residual tumor is its label's largest component: kept
    kept, n1 = m.absorb_small_3d(tiny, {1: 100, 2: 100})
    assert kept is tiny and not n1
    lm = np.zeros((20, 20), np.int32)
    lm[2:12, 2:12] = 1
    lm[5, 5] = 2                                   # 1-px node speck inside the primary
    lm[8, 8] = 0                                   # pinhole
    lm[16, 16] = 2                                 # isolated speck
    out2, n2 = m.absorb_specks(lm, [1, 2], speck_area=4)
    assert n2 == 3 and out2[5, 5] == 1 and out2[8, 8] == 1 and out2[16, 16] == 0
    assert lm[5, 5] == 2


def test_instance_boxes_one_box_per_instance():
    lm = np.zeros((30, 40), np.int32)
    lm[5:15, 2:10] = 2                             # node A
    lm[18:26, 30:36] = 2                           # node B
    inst = np.zeros_like(lm)
    inst[5:15, 2:10] = 1
    inst[18:26, 30:36] = 2
    boxes, why = m.instance_boxes(lm, 2, inst, min_area=4, max_outside=0.1)
    assert why == "ok" and boxes == [[2.0, 5.0, 8.0, 10.0], [30.0, 18.0, 6.0, 8.0]]
    # one instance (a single GTVp) cut into two comparable pieces on the slice: no box for the label at all
    p = np.zeros((30, 40), np.int32)
    p[5:15, 2:10] = 1
    p[5:15, 14:20] = 1
    assert m.instance_boxes(p, 1, (p == 1).astype(np.int32), 4, 0.1) == (None, "split_instance")
    # a fragment of <= 10% of the instance's pixels is tolerated: boxed around the main piece
    p2 = np.zeros((30, 40), np.int32)
    p2[5:15, 2:12] = 1                             # 100 px
    p2[20:22, 30:34] = 1                           # 8 px
    assert m.instance_boxes(p2, 1, (p2 == 1).astype(np.int32), 4, 0.1) == ([[2.0, 5.0, 10.0, 10.0]], "ok")
    assert m.instance_boxes(p2, 1, (p2 == 1).astype(np.int32), 200, 0.1) == (None, "small_instance")
    assert m.instance_boxes(p2, 2, inst, 4, 0.1) == ([], "absent")


def test_crop_box_centres_on_the_neck_and_keeps_labels():
    core = np.zeros((100, 120), bool)
    core[20:60, 40:100] = True                    # neck column: rows 20-59, columns 40-99 -> centre (40, 70)
    core[90:95, 0:5] = True                       # a stray blob is ignored (largest component only)
    labels = np.zeros_like(core)
    labels[30:40, 50:60] = True
    (rs, cs), why = m.crop_box(core, labels, 50)
    assert why == "ok" and (rs.start, rs.stop, cs.start, cs.stop) == (15, 65, 45, 95)
    labels[66:71, 50:55] = True                   # below the centred window: the window moves down, same size
    (rs, cs), why = m.crop_box(core, labels, 50)
    assert why == "shifted_for_labels" and (rs.start, rs.stop) == (21, 71) and (cs.start, cs.stop) == (45, 95)
    labels[5:8, 50:52] = True                     # labels on rows 5-70 (66 px > 50): widened with a 5 px margin
    (rs, cs), why = m.crop_box(core, labels, 50)
    assert why == "widened_for_labels" and (rs.start, rs.stop) == (0, 76)
    (rs, cs), why = m.crop_box(np.zeros((100, 120), bool), np.zeros((100, 120), bool), 50)
    assert why == "no_body" and (rs.start, rs.stop, cs.start, cs.stop) == (25, 75, 35, 85)
    (rs, cs), why = m.crop_box(core, np.zeros_like(core), 200)          # window larger than the image
    assert why == "ok" and (rs.start, rs.stop, cs.start, cs.stop) == (0, 100, 0, 120)


def test_upscale_factor():
    assert m.upscale_factor(260, 260, 512, 1024) == 2                   # a 256 mm crop of a 0.98 mm scan
    assert m.upscale_factor(512, 512, 512, 1024) == 1
    assert m.upscale_factor(640, 640, 512, 1024) == 1
    assert m.upscale_factor(100, 120, 512, 1024) == 5
    assert m.upscale_factor(200, 200, 512, 500) == 2                    # 3 would pass max_side
    assert m.upscale_factor(260, 260, 0, 1024) == 1                     # off


def test_volume_window_is_seeded_and_ordered():
    import random
    data = np.arange(1000, dtype=np.float32).reshape(10, 10, 10)
    lo, hi = m.volume_window(data, random.Random("k"), [0.0, 1.0], [99.0, 99.9])
    assert 0 < lo < 12 and 985 < hi < 1000
    assert (lo, hi) == m.volume_window(data, random.Random("k"), [0.0, 1.0], [99.0, 99.9])
    flat = np.full((4, 4, 4), 7.0, np.float32)
    lo2, hi2 = m.volume_window(flat, random.Random(0), [0.0, 1.0], [99.0, 99.9])
    assert hi2 > lo2
    assert m.to_uint8(np.array([[lo, hi, lo - 5]]), lo, hi).tolist() == [[0, 255, 0]]


# ---- synthetic end-to-end ----------------------------------------------------------------------------------------
AFF = np.diag([-0.5, -0.5, 2.0, 1.0])          # axis codes L, P, S (as from a DICOM LPS grid)


def _scan(nib, raw, pid, tp, lab):
    d = raw / "HNTSMRG24_train" / pid / tp
    d.mkdir(parents=True, exist_ok=True)
    vol = (10.0 + np.random.default_rng(int(pid)).uniform(0, 5, lab.shape)).astype(np.float32)   # noisy air
    vol[4:36, 4:28, :] = 200.0                    # body
    vol[lab == 1] = 600.0
    vol[lab == 2] = 450.0
    nib.save(nib.Nifti1Image(vol, AFF), d / f"{pid}_{tp}_T2.nii.gz")
    nib.save(nib.Nifti1Image(lab.astype(np.float32), AFF), d / f"{pid}_{tp}_mask.nii.gz")   # float masks occur


def _entry(extra=None):
    args = {"module": "data_engine.adapters.custom.hntsmrg2024", "root": "HNTSMRG24_train",
            "train_ids": [2, 3], "expected_patients": 2, "group_from": "re:HNTSMRG24_train/(?P<g>\\d+)/",
            "mask_values": {1: "GTVp", 2: "GTVn"}, "class_priority": ["GTVp", "GTVn"],
            "slices_per_class": {"GTVp": 2, "GTVn": 2}, "class_min_mm2": {"GTVp": 2.0, "GTVn": 2.0},
            "instance_min_mm3": {"GTVp": 0, "GTVn": 0}, "speck_mm2": 1.0, "box_min_mm2": 1.0,
            "max_outside_frac": 0.1, "min_gap_mm": 2.0, "workers": 1, **(extra or {})}
    return {"id": "toy_hnts", "source": {"download_group": "toy_hnts"}, "adapter": "custom",
            "labels": [{"native": n, "target": n, "provenance": "x"} for n in ("GTVp", "GTVn")],
            "split": {"use": ["train", "val"], "group_key": "patient_id"}, "adapter_args": args}


def test_end_to_end_records_and_unread_files(tmp_path):
    nib = pytest.importorskip("nibabel")
    shape = (40, 32, 6)                            # x (toward the patient's left), y (toward posterior), z (superior)
    pre2 = np.zeros(shape, np.uint8)
    pre2[6:14, 6:12, 1:5] = 1                     # GTVp at the patient's right (low x), anterior (low y)
    pre2[26:32, 18:24, 2:4] = 2                   # one node at the patient's left, posterior
    _scan(nib, tmp_path, "2", "preRT", pre2)
    _scan(nib, tmp_path, "2", "midRT", np.zeros(shape, np.uint8))         # complete response: empty mask
    pre3 = np.zeros(shape, np.uint8)
    pre3[6:12, 20:26, 1:4] = 2                    # two separate nodes
    pre3[26:32, 6:12, 1:4] = 2
    _scan(nib, tmp_path, "3", "preRT", pre3)
    mid3 = np.zeros(shape, np.uint8)
    mid3[8:12, 20:24, 2:3] = 2
    _scan(nib, tmp_path, "3", "midRT", mid3)
    bad = b"not a volume - must never be opened"
    for rel in ("HNTSMRG24_train/7/preRT/7_preRT_T2.nii.gz", "HNTSMRG24_train/7/preRT/7_preRT_mask.nii.gz",
                "HNTSMRG24_train/2/midRT/2_preRT_T2_registered.nii.gz",
                "HNTSMRG24_train/2/midRT/2_preRT_mask_registered.nii.gz"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(bad)
    st = Counter()
    recs = list(iter_dataset(_entry(), tmp_path, stats=st))
    assert st["skipped_split:test"] == 1 and st["invalid_records"] == 0
    assert st["skip:empty_mask"] == 1 and st["scans:preRT"] == 2 and st["scans:midRT"] == 2
    assert {r["group"] for r in recs} == {"2", "3"} and all(r["official_split"] == "train" for r in recs)
    assert all(r["split"] in ("train", "holdout") for r in recs)
    assert len({r["relpath"] for r in recs}) == len(recs) == len({r["image"] for r in recs})
    assert all(r["relpath"].startswith(f"HNTSMRG24_train/{r['group']}/{r['timepoint']}/") for r in recs)
    assert all(r["count"] is None and r["size"] == [40, 32] for r in recs)    # 0.5 mm square pixels: no resampling
    r2 = [r for r in recs if r["group"] == "2"]
    both = [r for r in r2 if r["mask_labels"] == ["GTVn", "GTVp"]]
    assert both and both[0]["box_labels"] == ["GTVp", "GTVn"]
    # display: LPS grid -> anterior up, patient right on the viewer's left; GTVp x 6-13 -> columns 6-13 from the left
    assert both[0]["boxes"][0] == [6.0, 6.0, 8.0, 6.0] and both[0]["boxes"][1] == [26.0, 18.0, 6.0, 6.0]
    lm = np.asarray(Image.open(both[0]["mask"]))
    assert lm[6, 6] == 1 and lm[18, 26] == 2 and lm.shape == (32, 40)
    img = np.asarray(Image.open(both[0]["image"]))
    assert img.shape == (32, 40) and img[8, 8] > img[16, 16] > img[0, 0]
    r3 = [r for r in recs if r["group"] == "3" and r["timepoint"] == "preRT"]
    assert r3 and all(r["box_labels"] == ["GTVn", "GTVn"] for r in r3)
    # the same run twice renders identical files (window seeded by download group, patient and timepoint)
    again = list(iter_dataset(_entry(), tmp_path, stats=Counter()))
    assert [(r["relpath"], r["boxes"]) for r in again] == [(r["relpath"], r["boxes"]) for r in recs]


def test_end_to_end_crop_and_upscale(tmp_path):
    nib = pytest.importorskip("nibabel")
    lab = np.zeros((40, 32, 6), np.uint8)
    lab[6:14, 6:12, 1:5] = 1                      # display rows 6-11, columns 6-13
    lab[26:32, 18:24, 2:4] = 2                    # display rows 18-23, columns 26-31
    _scan(nib, tmp_path, "2", "preRT", lab)
    st = Counter()
    # a 12 mm field of view (24 px at 0.5 mm) is narrower than the 32 x 40 px scan: crop around the body (rows 4-27,
    # columns 4-35); the labels span 26 columns > 24, so the columns are widened to 26 + 2 x 2 px; then x2 to >= 48 px
    recs = list(iter_dataset(_entry({"crop_fov_mm": 12, "display_min_side": 48}), tmp_path, stats=st))
    assert st["crop:widened_for_labels"] == 1 and st["pixel_mm:0.50x2"] == 1
    assert recs and all(r["crop"] == [4, 4, 30, 24] and r["size"] == [60, 48] and r["pixel_mm"] == 0.25 for r in recs)
    both = [r for r in recs if r["mask_labels"] == ["GTVn", "GTVp"]][0]
    assert both["boxes"] == [[4.0, 4.0, 16.0, 12.0], [44.0, 28.0, 12.0, 12.0]]
    lm = np.asarray(Image.open(both["mask"]))
    img = np.asarray(Image.open(both["image"]))
    assert lm.shape == img.shape == (48, 60)
    assert (lm[4:16, 4:20] == 1).all() and (lm[28:40, 44:56] == 2).all() and lm.sum() == 16 * 12 * 1 + 12 * 12 * 2


def test_group_must_be_the_patient(tmp_path):
    nib = pytest.importorskip("nibabel")
    lab = np.zeros((40, 32, 6), np.uint8)
    lab[6:14, 6:12, 1:5] = 1
    _scan(nib, tmp_path, "2", "preRT", lab)
    with pytest.raises(AdapterError, match="group must be the patient"):
        list(iter_dataset(_entry({"group_from": "image"}), tmp_path, stats=Counter()))
    with pytest.raises(AdapterError, match="mask_values"):
        list(iter_dataset(_entry({"mask_values": {1: "GTVp", 2: "GTVn", 3: "x"}}), tmp_path, stats=Counter()))
