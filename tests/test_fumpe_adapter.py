"""FUMPE adapter: DICOM series + MAT mask pairing in InstanceNumber order, HU windows, per-piece boxes, the reviewed
spurious-slice erasure and the unreviewed-duplicate guard, the series checks, and the registry entry."""
import copy
from collections import Counter
from pathlib import Path

import numpy as np
import pydicom
import pytest
import scipy.io as sio
import yaml
from PIL import Image
from pydicom.dataset import FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import fumpe as m
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "fumpe.yaml").read_text())
A = ENTRY["adapter_args"]
N, S = 14, 48                                   # slices, rows = cols


def _dicom(path: Path, k: int, hu: np.ndarray, z: float, iop=(1, 0, 0, 0, 1, 0)) -> None:
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = pydicom.Dataset()
    ds.file_meta = meta
    ds.SOPClassUID, ds.SOPInstanceUID, ds.Modality = meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID, "CT"
    ds.InstanceNumber = k
    ds.ImagePositionPatient = [0.0, 0.0, z]
    ds.ImageOrientationPatient = list(iop)
    ds.PixelSpacing, ds.SliceThickness = [0.6, 0.6], 1.0
    ds.RescaleSlope, ds.RescaleIntercept = 1, -1024
    ds.Rows, ds.Columns = hu.shape
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
    ds.PixelData = (hu + 1024).astype(np.uint16).tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    pydicom.dcmwrite(path, ds, enforce_file_format=True)


def _case(raw: Path, case: str, mask: np.ndarray, reverse_z: bool = False, iop=(1, 0, 0, 0, 1, 0)) -> None:
    for k in range(1, mask.shape[2] + 1):
        hu = np.full((S, S), -1000.0)
        hu[8:40, 8:40] = 300.0                             # contrast-filled 'vessel'
        hu[mask[:, :, k - 1] > 0] = 40.0                   # clot
        _dicom(raw / case / case / f"D{k:04d}.dcm", k, hu, (-k if reverse_z else k) * 1.0, iop)
    (raw / "Ground Truth" / "label-edited").mkdir(parents=True, exist_ok=True)
    sio.savemat(raw / "Ground Truth" / "label-edited" / f"{case}.mat", {"Mask": mask.astype(np.uint8)})


def _mask() -> np.ndarray:
    mk = np.zeros((S, S, N), np.uint8)
    mk[10:16, 10:16, 4:10] = 1                             # one clot over slices 5-10 (instances)
    mk[30:34, 30:35, 6:8] = 1                              # a second clot on instances 7-8
    mk[20:22, 40:42, 6] = 1                                # a 4-px speck on instance 7: erased, never boxed
    return mk


def entry(**over) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"workers": 1, "expected_slices": None, "spurious_mask_slices": {}, **over})
    return e


def test_records_pair_masks_by_instance_number(tmp_path):
    raw = tmp_path / "raw"
    _case(raw, "PAT001", _mask())
    _case(raw, "PAT002", _mask(), reverse_z=True)          # craniocaudal: same pairing (InstanceNumber order)
    _case(raw, "PAT024", np.zeros((S, S, N), np.uint8))    # clot-free: no record
    st = Counter()
    recs = list(iter_dataset(entry(), raw, tmp_path / "w", st, source="raw"))
    assert st["cases_sliced"] == 2 and st["cases_without_embolus_slices"] == 1 and st["direction:craniocaudal"] == 1
    assert {r["group"] for r in recs} == {"PAT001", "PAT002"} and {r["official_split"] for r in recs} == {"train"}
    by = {(r["group"], r["instance"]): r for r in recs}
    assert {i for g, i in by if g == "PAT001"} == set(range(5, 11))      # every slice with >= min_area px (6 <= 16)
    r7 = by[("PAT001", 7)]
    assert r7["relpath"] == "PAT001/PAT001/D0007.dcm" and r7["labels"] == ["Pulmonary Embolism"]
    assert sorted(r7["boxes"]) == [[10.0, 10.0, 6.0, 6.0], [30.0, 30.0, 5.0, 4.0]] and r7["detection_ok"]
    lab = np.asarray(Image.open(r7["mask"]))
    assert lab.shape == (S, S) and lab[11, 11] == 1 and lab[20, 40] == 0           # speck erased
    img = np.asarray(Image.open(r7["image"]))
    c, w = r7["ct_window"]
    assert [c, w] in [list(map(float, x)) for x in A["ct_windows"]]
    assert img[12, 12] == round(np.clip((40 - (c - w / 2)) / w, 0, 1) * 255)       # the clot pixel, windowed from HU
    assert sum(r["msv_ok"] for r in recs if r["group"] == "PAT001") == 1


def test_spurious_slice_is_erased_and_an_unreviewed_copy_raises(tmp_path):
    raw = tmp_path / "raw"
    mk = _mask()
    mk[:, :, 0] = mk[:, :, 5]                              # instance 1: copy of instance 6, z-isolated
    _case(raw, "PAT003", mk)
    with pytest.raises(AdapterError, match="unreviewed duplicated mask slices"):
        list(iter_dataset(entry(dup_min_px=30), raw, tmp_path / "w", Counter(), source="raw"))
    st = Counter()
    recs = list(iter_dataset(entry(dup_min_px=30, spurious_mask_slices={"PAT003": [1]}), raw, tmp_path / "w2", st,
                             source="raw"))
    assert st["spurious_mask_slices_erased"] == 1 and 1 not in {r["instance"] for r in recs} and recs
    with pytest.raises(AdapterError, match="has no mask"):
        list(iter_dataset(entry(spurious_mask_slices={"PAT003": [2]}), raw, tmp_path / "w3", Counter(), source="raw"))


def test_find_duplicate_slices():
    mk = np.zeros((S, S, 30), bool)
    mk[10:20, 10:20, 12:16] = True
    mk[10:20, 10:21, 1] = True                             # isolated copy of slices 12-15
    mk[40:42, 40:42, 25] = True                            # isolated but tiny: not flagged
    assert m.find_duplicate_slices(mk, 30, 0.4) == [(1, 15, 0.909)]     # ties: the highest twin index


def test_series_checks_skip_bad_cases(tmp_path):
    raw = tmp_path / "raw"
    _case(raw, "PAT004", _mask(), iop=(0, 1, 0, 0, 0, -1))      # sagittal: refused
    _case(raw, "PAT005", _mask())
    sio.savemat(raw / "Ground Truth" / "label-edited" / "PAT005.mat", {"Mask": np.zeros((S, S, N + 1), np.uint8)})
    st = Counter()
    assert list(iter_dataset(entry(), raw, tmp_path / "w", st, source="raw")) == []
    assert st["skip:series_check"] == 1 and st["skip:mask_shape_mismatch"] == 1


def test_registry_entry_agrees_with_the_module():
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "fumpe"
    assert {lab["native"] for lab in ENTRY["labels"]} == {"Pulmonary Embolism"} == set(A["mask_values"].values())
    assert A["mat_var"] == "Mask" and A["expected_slices"] == 8792 and A["expected_cases"] == 35
    assert len(A["spurious_mask_slices"]) == 9 and all(len(v) == 1 for v in A["spurious_mask_slices"].values())
    assert A["speck_area"] <= A["box_min_area"] <= A["min_area"] and A["max_boxes"] == 10
    assert [100, 700] in A["ct_windows"] and ENTRY["split"]["use"] == ["train"]
