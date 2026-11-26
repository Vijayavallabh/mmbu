"""MS3SEG adapter: the three binary masks become one label map on the FLAIR grid (overlap voxels unlabelled), T1 slices
carry only the ventricles, grid and binary-mask guards, groups per patient, and the registry entry."""
import copy
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import yaml

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import ms3seg as m
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "ms3seg_brain_wmh.yaml").read_text())
A = ENTRY["adapter_args"]
IMG, MSK = A["images_root"], A["masks_root"]
AFF = np.diag([-0.9, 0.9, 7.0, 1.0])


def _case(raw: Path, pid: str, off_grid: bool = False, scale_wmh: float = 255.0) -> None:
    shape = (40, 40, 8)
    vent = np.zeros(shape, np.int16)
    vent[15:25, 12:28, 2:7] = 1
    nwmh = np.zeros(shape, np.int16)
    nwmh[14:15, 12:28, 2:7] = 1                       # periventricular rim
    abwmh = np.zeros(shape, np.int16)
    abwmh[30:35, 5:10, 3:6] = 1                       # a lesion
    abwmh[14, 12, 2] = 1                              # one voxel also in nWMH: ambiguous, left unlabelled
    d = raw / IMG / pid
    d.mkdir(parents=True, exist_ok=True)
    for seq, val in (("FLAIR", 300), ("T1WI_reg", 200), ("T2WI_reg", 250)):
        img = np.full(shape, 100, np.int16)
        img[(vent + nwmh + abwmh) > 0] = val
        nib.save(nib.Nifti1Image(img, AFF), d / f"{pid}_{seq}.nii.gz")
    for kind, arr, scale in (("Vent", vent, 1.0), ("nWMH", nwmh, 255.0), ("abWMH", abwmh, scale_wmh)):
        p = raw / MSK / f"{kind}_Masks" / pid / f"{pid}_{kind}_Mask.nii.gz"
        p.parent.mkdir(parents=True, exist_ok=True)
        aff = np.diag([-0.9, 0.9, 6.0, 1.0]) if (off_grid and kind == "nWMH") else AFF
        nib.save(nib.Nifti1Image((arr * scale).astype(np.float32), aff), p)


def entry(**over) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"workers": 1, **over})
    return e


def test_label_map_and_sequences(tmp_path):
    raw = tmp_path / "raw"
    _case(raw, "001")
    _case(raw, "002")
    st = Counter()
    recs = list(iter_dataset(entry(), raw, tmp_path / "w", st, source="raw"))
    assert st["ambiguous_voxels_unlabelled"] == 2 and st["patients_with_ambiguous_voxels"] == 2
    assert st["cases:FLAIR"] == st["cases:T1"] == st["cases:T2"] == 2
    assert {r["group"] for r in recs} == {"001", "002"} and {r["official_split"] for r in recs} == {"train"}
    by_seq = {s: [r for r in recs if r["sequence"] == s] for s in ("FLAIR", "T1", "T2")}
    assert {lab for r in by_seq["T1"] for lab in r["mask_labels"]} == {"Ventricles"}
    assert {lab for r in by_seq["FLAIR"] for lab in r["mask_labels"]} == {"Ventricles", "Normal WMH", "Abnormal WMH"}
    assert by_seq["T2"] and all(len(r["mri_window"]) == 2 for r in recs)
    lab = nib.load(str(raw / "_derived" / "labels" / "001_FLAIR.nii.gz")).get_fdata()
    assert lab[14, 12, 2] == 0 and lab[20, 20, 4] == 1 and lab[14, 20, 4] == 2 and lab[32, 7, 4] == 3


def test_masks_must_be_binary_and_on_the_flair_grid(tmp_path):
    raw = tmp_path / "raw"
    _case(raw, "003", off_grid=True)
    with pytest.raises(AdapterError, match="not on the FLAIR grid"):
        list(iter_dataset(entry(), raw, tmp_path / "w", Counter(), source="raw"))
    raw2 = tmp_path / "raw2"
    _case(raw2, "004")
    p = raw2 / MSK / "abWMH_Masks" / "004" / "004_abWMH_Mask.nii.gz"
    arr = nib.load(str(p)).get_fdata()
    arr[0, 0, 0] = 7.0                                  # a third value
    nib.save(nib.Nifti1Image(arr.astype(np.float32), AFF), p)
    with pytest.raises(AdapterError, match="not a binary mask"):
        list(iter_dataset(entry(), raw2, tmp_path / "w2", Counter(), source="raw"))


def test_build_label_map():
    a = np.zeros((4, 4), bool)
    b = np.zeros((4, 4), bool)
    a[0, :2] = True
    b[0, 1:3] = True
    lab, amb = m.build_label_map({1: a, 3: b})
    assert amb == 1 and lab[0].tolist() == [1, 0, 3, 0]


def test_registry_entry_agrees_with_the_module():
    natives = {lab["native"] for lab in ENTRY["labels"]}
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "ms3seg"
    assert set(A["mask_values"].values()) == natives == {"Ventricles", "Normal WMH", "Abnormal WMH"}
    assert set(A["mask_files"].values()) == {int(k) for k in A["mask_values"]}
    assert set(A["sequences"]) == set(A["sequence_labels"]) == {"FLAIR", "T1", "T2"}
    assert A["sequence_labels"]["T1"] == ["Ventricles"] and set(A["sequence_labels"]["FLAIR"]) == natives
    assert A["mask_min_px"] >= A["box_min_area"]
