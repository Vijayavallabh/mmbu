"""MicroSegNet (microsegnet_prostate; download_group microsegnet): the member-review rules on the release's real member
names, the adapter on a synthetic release (frame orientation and grey scaling as the authors' preprocessing, evenly spaced
frames among those with enough prostate, one box per frame, multi-piece masks kept box-grounded only, patient groups, every
guard that raises) and, when the release is on disk, its verified counts."""
import copy
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import microsegnet as m
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "microsegnet_prostate.yaml").read_text())
R = "Micro_Ultrasound_Prostate_Segmentation_Dataset"
X, Y = 24, 16                      # nibabel axes (x, y): frames are Y rows x X columns


# ---- member review (fetch_config microsegnet.extract) -------------------------------------------------------------------
def test_member_rules_keep_train_scans_and_expert_masks_only():
    cfg = _extract_cfg("microsegnet")
    assert cfg["manual_reviewed"] is True
    for n in (f"{R}/train/micro_ultrasound_scans/microUS_train_01.nii.gz",
              f"{R}/train/expert_annotations/expert_annotation_train_55.nii.gz"):
        assert not _excluded(n, cfg["exclude"]), n
    for n in (f"{R}/test/micro_ultrasound_scans/microUS_test_01.nii.gz", f"{R}/test/expert_annotations/expert_annotation_test_20.nii.gz",
              f"{R}/test/clinician_annotations/clinician_annotation_test_03.nii.gz",
              f"{R}/test/master_student_annotations/master_student_annotation_test_04.nii.gz",
              f"{R}/test/medical_student_annotations/medical_student_annotation_test_05.nii.gz",
              f"{R}/train/non_expert_annotations/nonexpert_annotation_train_07.nii.gz"):
        assert _excluded(n, cfg["exclude"]), n


# ---- synthetic release ------------------------------------------------------------------------------------------------------
def _save(arr: np.ndarray, path: Path, z: float = 4.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(arr, np.diag([-1.0, -1.0, z, 1.0])), str(path))


def _volume(nn: str, raw: Path, masks: dict[int, list[tuple[int, int, int, int]]], z: int = 6, seed: int = 0,
            mask_dtype=np.uint8, value: int = 1) -> np.ndarray:
    """A scan (float64 0-254) and its expert mask; masks: {frame: [(x0, y0, x1, y1) rectangles in nibabel x/y]}."""
    vol = np.random.default_rng(seed).integers(0, 255, (X, Y, z)).astype(np.float64)
    vol[0, 0, :] = 254.0
    lab = np.zeros((X, Y, z), mask_dtype)
    for k, rects in masks.items():
        for x0, y0, x1, y1 in rects:
            lab[x0:x1, y0:y1, k] = value
    _save(vol, raw / R / "train" / "micro_ultrasound_scans" / f"microUS_train_{nn}.nii.gz")
    _save(lab, raw / R / "train" / "expert_annotations" / f"expert_annotation_train_{nn}.nii.gz")
    return vol


def _entry(**args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"expected_patients": 2, "min_area": 6, "box_min_area": 4, "max_frames": 3, **args})
    return e


def _run(raw: Path, **args):
    st = Counter()
    return list(iter_dataset(_entry(**args), raw, raw.parent / "work", st, source="raw")), st


def make_raw(tmp: Path) -> tuple[Path, np.ndarray]:
    raw = tmp / "raw"
    # patient 01: prostate on frames 1-5 (frame 0 has none, frame 1 too small), frame 4 holds a second 2 x 2 piece
    vol = _volume("01", raw, {1: [(2, 2, 4, 3)], 2: [(2, 2, 10, 8)], 3: [(3, 3, 12, 9)], 4: [(2, 2, 10, 8), (20, 12, 22, 14)],
                              5: [(4, 4, 9, 7)]}, seed=1)
    _volume("02", raw, {0: [(0, 0, 6, 6)], 5: [(10, 5, 20, 15)]}, seed=2)
    return raw, vol


def test_frames_follow_the_authors_orientation_and_scaling(tmp_path):
    raw, vol = make_raw(tmp_path)
    recs, st = _run(raw, max_frames=4)                                      # every qualifying frame
    by = {r["relpath"]: r for r in recs}
    rel = f"{R}/train/micro_ultrasound_scans/microUS_train_01.nii.gz"
    assert sorted(by) == sorted([f"{rel}#z02", f"{rel}#z03", f"{rel}#z04", f"{rel}#z05",
                                 f"{R}/train/micro_ultrasound_scans/microUS_train_02.nii.gz#z00",
                                 f"{R}/train/micro_ultrasound_scans/microUS_train_02.nii.gz#z05"])
    r = by[f"{rel}#z03"]
    img = np.asarray(Image.open(r["image"]))
    assert img.shape == (Y, X) and r["size"] == [X, Y]                     # rows = y, columns = x
    want = np.clip(np.rint(vol[:, :, 3].T * 255 / 254), 0, 255).astype(np.uint8)
    assert np.array_equal(img, want) and img[0, 0] == 255
    lm = np.asarray(Image.open(r["mask"]))
    assert lm.shape == (Y, X) and set(np.unique(lm)) == {0, 1} and lm[3:9, 3:12].all() and lm.sum() == 6 * 9
    assert r["boxes"] == [[3.0, 3.0, 9.0, 6.0]] and r["box_labels"] == ["prostate"] and r["mask_values"] == {"1": "prostate"}
    assert r["labels"] == r["mask_labels"] == ["prostate"] and r["detection_ok"] is True and r["official_split"] == "train"
    assert r["group"] == "patient_01" and r["frame_index"] == 3 and r["frames_in_volume"] == 6
    assert st["patients"] == 2 and st["frames_with_prostate"] == 4 + 2 and st["records"] == 6


def test_evenly_spaced_picks_and_multi_piece_frames(tmp_path):
    raw, _ = make_raw(tmp_path)
    recs, st = _run(raw)                                                    # max_frames 3 of patient 01's 4 frames 2-5
    by = {r["relpath"].split("#")[1]: r for r in recs if "train_01" in r["relpath"]}
    assert sorted(by) == ["z02", "z04", "z05"]                         # first, last and round(1.5) = 2 -> frame 4
    r4 = by["z04"]
    assert r4["detection_ok"] is False and r4["boxes"] == [[2.0, 2.0, 8.0, 6.0]]   # the box frames the main piece
    assert st["multi_component_frames"] == 1 and st["frames_with_extra_mask_pieces"] == 1
    assert m.even_picks(list(range(10)), 3) == [0, 4, 9] and m.even_picks([5, 6], 4) == [5, 6] and m.even_picks([1, 2, 3], 1) == [2]


def test_every_frame_of_a_patient_shares_one_group(tmp_path):
    raw, _ = make_raw(tmp_path)
    recs, _ = _run(raw)
    groups = {r["group"] for r in recs}
    assert groups == {"patient_01", "patient_02"}
    for g in groups:
        assert len({r["split"] for r in recs if r["group"] == g}) == 1


def test_guards_raise(tmp_path):
    raw, _ = make_raw(tmp_path)
    with pytest.raises(AdapterError, match="expected 3"):
        _run(raw, expected_patients=3)
    with pytest.raises(AdapterError, match="mask_values"):
        _run(raw, mask_values={1: "prostate", 2: "prostate"})
    bad = tmp_path / "bad"
    _volume("01", bad, {2: [(2, 2, 10, 8)]}, value=2)
    _volume("02", bad, {2: [(2, 2, 10, 8)]})
    with pytest.raises(AdapterError, match=r"values \[2\]"):
        _run(bad)
    (bad / R / "train" / "expert_annotations" / "expert_annotation_train_02.nii.gz").unlink()
    _volume("01", bad, {2: [(2, 2, 10, 8)]})
    with pytest.raises(AdapterError, match="no expert mask"):
        _run(bad)
    grid = tmp_path / "grid"
    _volume("01", grid, {2: [(2, 2, 10, 8)]})
    _volume("02", grid, {2: [(2, 2, 10, 8)]})
    _save(np.zeros((X, Y, 5), np.uint8), grid / R / "train" / "expert_annotations" / "expert_annotation_train_02.nii.gz")
    with pytest.raises(AdapterError, match="one grid"):
        _run(grid)


def test_an_unexpected_scan_name_raises_and_test_paths_are_never_read(tmp_path):
    raw, _ = make_raw(tmp_path)
    odd = raw / R / "train" / "micro_ultrasound_scans" / "microUS_train_7.nii.gz"
    odd.write_bytes(b"")
    with pytest.raises(AdapterError, match="unexpected scan name"):
        _run(raw, expected_patients=3)
    odd.unlink()
    test_scan = raw / R / "test" / "micro_ultrasound_scans" / "microUS_test_01.nii.gz"
    test_scan.parent.mkdir(parents=True)
    test_scan.write_bytes(b"never opened")              # outside the scans glob: never listed, never read
    recs, _ = _run(raw)
    assert all("/test/" not in r["relpath"] for r in recs) and len(recs) == 5


# ---- registry and real data ------------------------------------------------------------------------------------------------
def test_registry_adapter_args():
    a = ENTRY["adapter_args"]
    assert a["split_from"] == "dir" and a["mask_values"] == {1: "prostate"} and a["expected_patients"] == 55
    assert a["max_frames"] == 12 and a["holdout_frac"] == 0.08 and "train/" in a["scans"] and "/test" not in a["scans"]
    assert [t["type"] for t in ENTRY["tasks"]] == ["grounded_mask", "grounded_box", "detection"]


REAL = raw_dir(ENTRY)


@pytest.mark.skipif(not (REAL / R / "train" / "micro_ultrasound_scans").is_dir(), reason="MicroSegNet release not on disk")
def test_release_layout_is_the_reviewed_one():
    scans = sorted((REAL / R / "train" / "micro_ultrasound_scans").glob("*.nii.gz"))
    masks = sorted((REAL / R / "train" / "expert_annotations").glob("*.nii.gz"))
    assert len(scans) == len(masks) == 55
    assert not (REAL / R / "test").exists() and not (REAL / R / "train" / "non_expert_annotations").exists()
