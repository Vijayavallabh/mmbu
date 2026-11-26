"""UMD adapter: the three label-map spellings, plain NIfTI behind a .gz name, default-header label maps placed on the T2
grid (and other header mismatches skipped), sagittal display (superior up, anterior left), per-piece boxes, the myoma
count, and the registry entry (counting objects)."""
import copy
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import umd_uterine_myoma as m
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "umd_uterine_myoma.yaml").read_text())
A = ENTRY["adapter_args"]
V = {v: int(k) for k, v in A["mask_values"].items()}
AFF = np.diag([5.0, 0.5, 0.5, 1.0])                     # RAS; axis 0 (right-left) is the thick slice axis


def _volumes(extra_value: int | None = None):
    lab = np.zeros((6, 64, 64), np.int16)               # (x: right-left, y: posterior->anterior, z: inferior->superior)
    lab[1:5, 20:44, 20:44] = V["uterine wall"]
    lab[1:5, 28:36, 28:36] = V["uterine cavity"]
    lab[2:4, 22:27, 22:27] = V["myoma"]                 # two myoma pieces on slices 2-3
    lab[2:4, 38:43, 38:43] = V["myoma"]
    lab[3, 10:16, 10:16] = V["nabothian cyst"]
    if extra_value is not None:
        lab[3, 0:6, 0:6] = extra_value
    img = np.full(lab.shape, 100, np.int16)
    img[lab > 0] = 300
    img[:, 60:, 60:] = 900                              # anterior-superior corner marker
    return img, lab


def _case(raw: Path, n: int, label_name: str, plain: bool = False, label_affine=None, extra_value=None) -> None:
    d = raw / "UMD" / f"UMD_221129_{n:03d}"
    d.mkdir(parents=True, exist_ok=True)
    img, lab = _volumes(extra_value)
    nib.save(nib.Nifti1Image(img, AFF), d / f"UMD_221129_{n:03d}_t2.nii.gz")
    li = nib.Nifti1Image(lab, AFF if label_affine is None else label_affine)
    if plain:
        (d / label_name).write_bytes(li.to_bytes())    # uncompressed NIfTI-1 behind a .gz name
    else:
        nib.save(li, d / label_name)


def entry(**over) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"workers": 1, **over})
    return e


def test_label_spellings_headers_and_records(tmp_path):
    raw = tmp_path / "raw"
    _case(raw, 1, "UMD_221129_001_seg.nii.gz")
    _case(raw, 2, "UMD_221129_002_seq.nii.gz", plain=True, label_affine=np.eye(4))   # default header: on the T2 grid
    _case(raw, 37, "UMD_2221129_037_seg.nii.gz", plain=True)
    _case(raw, 4, "UMD_221129_004_seg.nii.gz", label_affine=np.diag([1.0, 2.0, 2.0, 1.0]))   # other header: skipped
    st = Counter()
    recs = list(iter_dataset(entry(), raw, tmp_path / "w", st, source="raw"))
    assert st["cases_sliced"] == 3 and st["label_default_header_on_t2_grid"] == 1 and st["skip:label_header_mismatch"] == 1
    assert {r["group"] for r in recs} == {"UMD_221129_001", "UMD_221129_002", "UMD_221129_037"}
    r = next(r for r in recs if r["group"] == "UMD_221129_001" and r["x"] == 3)
    assert r["relpath"] == "UMD/UMD_221129_001/UMD_221129_001_t2.nii.gz#sagittal3"
    assert set(r["mask_labels"]) == {"uterine wall", "uterine cavity", "myoma", "nabothian cyst"}
    assert r["box_labels"].count("myoma") == 2 and r["count"] == 2 and r["detection_ok"]
    img = np.asarray(Image.open(r["image"]))
    assert img.shape == (64, 64) and img[:3, :3].min() == 255 and img[-3:, -3:].max() < 255   # superior up, anterior left
    assert {x["official_split"] for x in recs} == {"train"} and any(x["msv_ok"] for x in recs)
    no_myoma = [x for x in recs if "myoma" not in x["mask_labels"]]
    assert no_myoma and all(x["count"] is None for x in no_myoma)


def test_unknown_label_value_raises(tmp_path):
    raw = tmp_path / "raw"
    _case(raw, 5, "UMD_221129_005_seg.nii.gz", extra_value=7)
    with pytest.raises(AdapterError, match="not in mask_values"):
        list(iter_dataset(entry(), raw, tmp_path / "w", Counter(), source="raw"))


def test_load_nifti_reads_plain_files_named_gz(tmp_path):
    img, lab = _volumes()
    p = tmp_path / "x_seq.nii.gz"
    p.write_bytes(nib.Nifti1Image(lab, AFF).to_bytes())
    assert np.array_equal(np.asanyarray(m.load_nifti(p).dataobj), lab)


def test_registry_entry_agrees_with_the_module():
    natives = {lab["native"] for lab in ENTRY["labels"]}
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "umd_uterine_myoma"
    assert set(A["mask_values"].values()) == natives and A["count_label"] in natives
    counting = next(t for t in ENTRY["tasks"] if t["type"] == "counting")
    assert counting["singular"] == next(lab["target"] for lab in ENTRY["labels"] if lab["native"] == A["count_label"])
    assert counting["objects"] == counting["singular"] + "s"
    assert A["axes"] == ["sagittal"] and A["mask_min_px"] >= A["box_min_area"]
    for name in ("UMD_221129_001_seg.nii.gz", "UMD_221129_045_seq.nii.gz", "UMD_2221129_037_seg.nii.gz"):
        assert m.LABEL.match(name)
