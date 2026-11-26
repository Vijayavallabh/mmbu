"""ImageTBAD adapter: the split decided from the case id before any read (an id outside the release and an excluded case
are never opened), the spacing table must list exactly case_ids, the stored LPS arrays rewritten with their true affine
(radiological display: patient right on the viewer's left, anterior up; true pixel and slice size), the HU offset, the
per-class slices and boxes on a synthetic case through the core, the lung floor (no record below the lowest lung slice),
and the registry entry."""
import copy
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import imagetbad as m
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "imagetbad.yaml").read_text())
A = ENTRY["adapter_args"]
ROOT = A["root"]
V = {v: int(k) for k, v in A["mask_values"].items()}


def _case(raw: Path, cid: int, lung_top: bool = True) -> None:
    lab = np.zeros((64, 64, 24), np.float64)
    img = np.zeros(lab.shape, np.float64)                 # 0 = air in the HU + 1024 storage
    img[6:58, 6:58] = 1064                                # body, 40 HU
    if lung_top:
        img[10:28, 12:52, 12:] = 0                        # lungs (air inside the body) on the upper slices z >= 12
    img[30:44, 26:40] = 1300                              # contrast-filled aorta, 276 HU
    lab[30:37, 26:40, 2:22] = V["TL"]
    lab[37:44, 26:40, 2:22] = V["FL"]
    lab[40:44, 30:38, 4:9] = V["FLT"]
    lab[40:44, 30:38, 15:18] = V["FLT"]
    aff = np.diag([0.8, 0.8, 1.0, 1.0])
    for arr, name in ((img, f"{cid}_image.nii.gz"), (lab, f"{cid}_label.nii.gz")):
        (raw / ROOT).mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(arr, aff), raw / ROOT / name)


def make_raw(tmp: Path) -> Path:
    raw = tmp / "raw"
    _case(raw, 2)
    _case(raw, 3)
    (raw / ROOT / "999_image.nii.gz").write_bytes(b"not a release case: never opened")
    (raw / ROOT / "999_label.nii.gz").write_bytes(b"x")
    return raw


@pytest.fixture
def spacing(monkeypatch):
    table = {int(i): (0.7, 0.75) for i in A["case_ids"]}
    monkeypatch.setattr(m, "spacing_table", lambda path: table)
    return table


def entry(**over):
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update(workers=1, **over)
    return e


def test_case_split():
    assert m.case_split(int(A["case_ids"][0]), A) == "train"
    assert m.case_split(999, A) == "unknown" and m.case_split(1, A) == "unknown"


def test_records_boxes_and_guards(tmp_path, spacing):
    raw = make_raw(tmp_path)
    st = Counter()
    recs = list(iter_dataset(entry(lung_floor=None), raw, tmp_path / "w", st, source="raw"))
    assert st["skipped_split:unknown"] == 1 and st["cases:train"] == 2 and not st.get("invalid_records")
    assert recs and {r["group"] for r in recs} == {"TBAD_2", "TBAD_3"}
    labs = Counter(lab for r in recs for lab in r["mask_labels"])
    assert set(labs) == {"TL", "FL", "FLT"}
    for r in recs:
        assert r["official_split"] == "train" and r["pixel_mm"] == 0.7 and r["slice_mm"] == 0.75
        assert r["ct_window"] in [list(w) for w in A["ct_windows"]] and "body_part" not in r
        assert set(r["box_labels"]) <= set(r["mask_labels"]) and len(r["boxes"]) == len(r["box_labels"])
    assert any(r["msv_ok"] for r in recs) and any("FLT" in r["box_labels"] for r in recs)


def test_lung_floor_drops_slices_below_the_lungs(tmp_path, spacing):
    raw = make_raw(tmp_path)
    st = Counter()
    recs = list(iter_dataset(entry(lung_floor={"min_lung": 0.05}), raw, tmp_path / "w", st, source="raw"))
    assert recs and all(r["z"] >= 12 for r in recs) and st["lung_floor_cases"] == 2
    zs = [r["z"] for r in recs if "FLT" in r["mask_labels"]]
    assert zs and all(15 <= z <= 17 for z in zs)          # the lower thrombus (z 4-8) lies below the lung floor
    _case(raw, 3, lung_top=False)
    st = Counter()
    recs = list(iter_dataset(entry(lung_floor={"min_lung": 0.05}), raw, tmp_path / "w", st, source="raw"))
    assert st["skip:no_lung_slice"] == 1 and {r["group"] for r in recs} == {"TBAD_2"}


def test_excluded_case_is_never_opened_and_table_must_match(tmp_path, spacing, monkeypatch):
    raw = make_raw(tmp_path)
    (raw / ROOT / "3_image.nii.gz").write_bytes(b"defective case: never opened")
    st = Counter()
    recs = list(iter_dataset(entry(lung_floor=None, exclude_cases={"TBAD_3": "test"}), raw, tmp_path / "w", st,
                             source="raw"))
    assert st["skip:excluded_case"] == 1 and {r["group"] for r in recs} == {"TBAD_2"}
    monkeypatch.setattr(m, "spacing_table", lambda path: {2: (0.7, 0.75)})
    with pytest.raises(AdapterError, match="patient_index"):
        list(iter_dataset(entry(), raw, tmp_path / "w", Counter(), source="raw"))


def test_registry_entry_agrees_with_the_module():
    natives = {lab["native"] for lab in ENTRY["labels"]}
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "imagetbad"
    assert A["mask_values"] == {1: "TL", 2: "FL", 3: "FLT"} and set(A["mask_values"].values()) == natives
    assert A["hu_offset"] == -1024 and len(set(A["case_ids"])) == len(A["case_ids"]) == 100
    assert set(A.get("box_instances") or {}) | set(A.get("mask_only_labels") or []) <= natives
    assert ENTRY["split"]["use"] == ["train"] and ENTRY["license"]["tier"] == "B"
    p = m.params(Context(ENTRY, Path("/x"), Path("/x"), A))
    assert p["select"] == "per_class" and p["lateral_pairs"] == [] and p["hu_offset"] == -1024.0


def test_lps_arrays_are_shown_in_radiological_convention(tmp_path, spacing):
    """Stored LPS: i grows to the patient's left, j to posterior. A TL marker at low i / low j (patient right, anterior)
    must land in the rendered slice's top-left quadrant and an FL marker at high i / high j in the bottom-right one."""
    raw = tmp_path / "raw"
    lab = np.zeros((64, 64, 12), np.float64)
    img = np.zeros(lab.shape, np.float64)
    img[4:60, 4:60] = 1064
    img[20:44, 20:44, :] = 0                              # lung air on every slice (lung floor at z 0)
    lab[6:14, 6:14, 2:10] = V["TL"]                       # low i, low j: patient right, anterior
    lab[50:58, 50:58, 2:10] = V["FL"]                     # high i, high j: patient left, posterior
    for arr, name in ((img, "2_image.nii.gz"), (lab, "2_label.nii.gz")):
        (raw / ROOT).mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(arr, np.eye(4)), raw / ROOT / name)   # identity affine, as in the release
    recs = list(iter_dataset(entry(), raw, tmp_path / "w", Counter(), source="raw"))
    assert recs
    for r in recs:
        mask = np.asarray(Image.open(r["mask"]))
        h, w = mask.shape
        ty, tx = np.nonzero(mask == V["TL"])
        fy, fx = np.nonzero(mask == V["FL"])
        assert ty.mean() < h / 2 and tx.mean() < w / 2       # patient right-anterior: top-left
        assert fy.mean() > h / 2 and fx.mean() > w / 2       # patient left-posterior: bottom-right
        assert r["pixel_mm"] == 0.7 and r["slice_mm"] == 0.75 and (w, h) == (64, 64)
