import csv
from collections import Counter

import numpy as np
import pytest

pydicom = pytest.importorskip("pydicom")

from data_engine.adapters.core import iter_dataset  # noqa: E402


def _dcm(path, arr):
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1.2"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.Rows, ds.Columns = arr.shape
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
    ds.PixelData = arr.astype(np.uint16).tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(str(path), enforce_file_format=True)


def _entry(eid, labels):
    return {"id": eid, "name": "CBIS-DDSM", "labels": [{"native": l, "target": l.lower(), "provenance": "x"} for l in labels],
            "source": {"download_group": "cbis_ddsm"}, "split": {"use": ["train", "val"], "group_key": "patient_id"},
            "adapter": "custom", "adapter_args": {"train_csvs": ["mass_case_description_train_set.csv"],
                                                 "exclude_participants": ["P_00016"], "multi_value_separator": "-"}}


def _make(raw):
    full = np.random.default_rng(0).integers(500, 3000, (300, 200)).astype(np.uint16)
    mask = np.zeros((300, 200), np.uint16)
    mask[100:160, 50:120] = 255
    for pid in ("P_00001", "P_00016"):
        _dcm(raw / "_fetch/tcia" / f"Mass-Training_{pid}_LEFT_CC" / "u1" / "1-1.dcm", full)
        _dcm(raw / "_fetch/tcia" / f"Mass-Training_{pid}_LEFT_CC_1" / "u2" / "1-1.dcm", mask)
        _dcm(raw / "_fetch/tcia" / f"Mass-Training_{pid}_LEFT_CC_1" / "u2" / "1-2.dcm", full[100:160, 50:120])   # crop
    (raw / "_downloads").mkdir(parents=True)
    cols = ["patient_id", "breast_density", "left or right breast", "image view", "abnormality id", "abnormality type",
            "mass shape", "mass margins", "assessment", "pathology", "subtlety"]
    with open(raw / "_downloads" / "mass_case_description_train_set.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for pid in ("P_00001", "P_00016"):
            w.writerow({"patient_id": pid, "breast_density": "3", "left or right breast": "LEFT", "image view": "CC",
                        "abnormality id": "1", "abnormality type": "mass", "mass shape": "IRREGULAR-ARCHITECTURAL_DISTORTION",
                        "mass margins": "SPICULATED", "assessment": "4", "pathology": "MALIGNANT", "subtlety": "3"})


def test_cbis_pathology_density_and_exclusions(tmp_path):
    raw = tmp_path / "cbis_ddsm"
    _make(raw)
    stats = Counter()
    recs = list(iter_dataset(_entry("cbis_ddsm_pathology", ["MALIGNANT", "BENIGN", "BENIGN_WITHOUT_CALLBACK"]), raw, stats=stats))
    assert len(recs) == 1 and stats["skip:participant_in_official_test"] == 1
    r = recs[0]
    assert r["labels"] == ["MALIGNANT"] and r["group"] == "P_00001" and r["mask_values"] == {"1": "MALIGNANT"}
    assert r["boxes"] == [[50.0, 100.0, 70.0, 60.0]] and r["size"] == [200, 300]
    dens = list(iter_dataset(_entry("cbis_ddsm_density", ["1", "2", "3", "4"]), raw))
    assert [d["labels"] for d in dens] == [["3"]] and not dens[0]["boxes"]
    stats2 = Counter()
    shape = list(iter_dataset(_entry("cbis_ddsm_mass_shape", ["IRREGULAR", "OVAL"]), raw, stats=stats2))
    assert shape == [] and stats2["skip:multi_or_empty_value"] == 1             # combined descriptor skipped
