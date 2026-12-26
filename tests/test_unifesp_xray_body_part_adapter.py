"""unifesp_xray_body_part adapter on synthetic DICOM files: single-label filter, inversion, study groups joined over
near-duplicates, conflicting copies dropped, no test material; and the fetch list holds training members only."""
import copy

import numpy as np
import pydicom
import pytest
import yaml
from PIL import Image
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom.unifesp_xray_body_part import to_uint8
from data_engine.download import include_names
from data_engine.fetchers import load_config
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "unifesp_xray_body_part.yaml").read_text())


def _dcm(path, seed, patient, photometric="MONOCHROME1"):
    a = np.random.default_rng(seed).integers(0, 255, (12, 12), dtype=np.uint8)
    a = np.asarray(Image.fromarray(a).resize((64, 64), Image.BICUBIC)).astype(np.uint16) * 100
    meta = FileMetaDataset()
    meta.TransferSyntaxUID, meta.MediaStorageSOPClassUID = ExplicitVRLittleEndian, "1.2.840.10008.5.1.4.1.1.1"
    meta.MediaStorageSOPInstanceUID = "1.2.3"
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.Rows, ds.Columns, ds.SamplesPerPixel, ds.PixelRepresentation = 64, 64, 1, 0
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PhotometricInterpretation = 16, 15, 14, photometric
    ds.PixelData, ds.PatientID = a.tobytes(), patient
    path.parent.mkdir(parents=True, exist_ok=True)
    pydicom.dcmwrite(path, ds, enforce_file_format=True)


@pytest.fixture
def release(tmp_path):
    base = tmp_path / "raw" / ENTRY["adapter_args"]["base"]
    #       sop: (study, seed, codes)
    items = {"1.1": ("9.1", 1, "3"), "1.2": ("9.2", 1, "3"), "1.3": ("9.2", 2, "0"), "1.4": ("9.3", 3, "13 20"),
             "1.5": ("9.4", 4, "14"), "1.6": ("9.5", 5, "5"), "1.7": ("9.6", 5, "9"), "1.8": ("9.7", 6, "11"),
             "1.9": ("9.8", 7, "11")}
    for i, (sop, (study, seed, _)) in enumerate(items.items()):
        _dcm(base / ENTRY["adapter_args"]["images_root"] / str(i) / study / "7.7" / f"{sop}-c.dcm", seed,
             "A" if sop in ("1.8", "1.9") else f"P{i}")
    (base / "train.csv").write_text("SOPInstanceUID,Target\n" + "".join(f"{s},{c} \n" for s, (_, _, c) in items.items()))
    e = copy.deepcopy(ENTRY)
    e["adapter_args"]["expected_images"] = len(items)
    return e, tmp_path / "raw", base


def test_records_and_groups(release):
    entry, raw, _ = release
    recs = {r["relpath"].rsplit("/", 1)[1][:3]: r for r in iter_dataset(entry, raw, source="raw")}
    assert set(recs) == {"1.1", "1.3", "1.8", "1.9"}     # 1.2 = 1.1; 1.4 two labels, 1.5 Others, 1.6/1.7 one image under two labels
    assert [recs[k]["labels"] for k in ("1.1", "1.3", "1.8")] == [["Chest"], ["Abdomen"], ["Knee"]]
    assert recs["1.1"]["group"] == recs["1.3"]["group"] != recs["1.8"]["group"]      # studies 9.1 and 9.2 share an image
    assert recs["1.8"]["group"] == recs["1.9"]["group"]                                 # one PatientID
    assert Image.open(recs["1.1"]["image"]).mode == "L"


def test_test_material_raises(release):
    entry, raw, base = release
    (base / "test").mkdir()
    with pytest.raises(AdapterError):
        list(iter_dataset(entry, raw, source="raw"))


def test_monochrome1_is_inverted():
    a = np.arange(100, dtype=np.uint16).reshape(10, 10)
    assert to_uint8(a, "MONOCHROME1")[0, 0] == 255 and to_uint8(a, "MONOCHROME2")[0, 0] == 0
    with pytest.raises(AdapterError):
        to_uint8(a, "RGB")


def test_fetch_list_holds_training_members_only():
    names = include_names(load_config()["unifesp_xray_body_part"]["kaggle"])
    assert len(names) == 1739 and "train.csv" in names
    assert all(n == "train.csv" or n.startswith("train/train/train/") for n in names)
