"""ImageTAAD adapter: split guards decided before any read (a test id in imagesTr is never opened, absent/unknown ids are
skipped), the dataset.json short-form and list checks, the HU offset, per-class slice picks and box rules on a synthetic
case through the core, and the registry entry."""
import copy
import json
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import yaml

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import imagetaad as m
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "imagetaad.yaml").read_text())
A = ENTRY["adapter_args"]
ROOT = A["root"]
V = {v: int(k) for k, v in A["mask_values"].items()}


def _case(raw: Path, cid: int) -> None:
    lab = np.zeros((48, 48, 12), np.int8)
    img = np.zeros(lab.shape, np.int16)               # 0 = air in the HU + 1024 storage
    img[4:44, 4:44] = 1064
    lab[30:42, 10:30, 2:10] = V["Liver"]              # RAS x large = patient's right
    lab[6:18, 10:30, 2:10] = V["Spleen"]
    lab[21:27, 30:36, 1:11] = V["Descending aorta"]
    lab[20:28, 2:6, 3:9] = V["Bone"]
    lab[23:25, 20:22, 5:6] = V["Tear"]
    aff = np.diag([1.0, 1.0, 1.0, 1.0])
    for sub, arr, name in (("imagesTr", img, f"TAAD_{cid}_0000.nii.gz"), ("labelsTr", lab, f"TAAD_{cid}.nii.gz")):
        (raw / ROOT / sub).mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(arr, aff), raw / ROOT / sub / name)


def make_raw(tmp: Path, labels=None) -> Path:
    raw = tmp / "raw"
    _case(raw, 1)
    _case(raw, 2)
    for cid in (5, 3, 200):                            # test id, absent id, unknown id: never opened
        (raw / ROOT / "imagesTr" / f"TAAD_{cid}_0000.nii.gz").write_bytes(b"not a volume")
    ds = {"labels": labels or {"0": "Background", **{str(k): v for k, v in A["dataset_json_labels"].items()}},
          "training": [{"image": f"./imagesTr/TAAD_{i}.nii.gz", "label": f"./labelsTr/TAAD_{i}.nii.gz"} for i in (1, 2, 4)],
          "test": [f"./imagesTs/TAAD_{i}.nii.gz" for i in A["test_ids"]]}
    (raw / ROOT / "dataset.json").write_text(json.dumps(ds))
    return raw


def entry(**over):
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update(workers=1, **over)
    return e


def test_case_split():
    assert m.case_split("imagesTr", 1, A) == "train" and m.case_split("imagesTr", 5, A) == "test"
    assert m.case_split("imagesTs", 1, A) == "test" and m.case_split("labelsTs", 5, A) == "test"
    assert m.case_split("imagesTr", 3, A) == "unknown" and m.case_split("imagesTr", 124, A) == "unknown"
    assert m.case_split("imagesTr", 1, {**A, "val_ids": [1]}) == "val"


def test_records_and_guards(tmp_path):
    raw = make_raw(tmp_path)
    st = Counter()
    recs = list(iter_dataset(entry(), raw, tmp_path / "w", st, source="raw"))
    assert st["skipped_split:test"] == 1 and st["skipped_split:unknown"] == 2 and st["cases:train"] == 2
    assert recs and {r["group"] for r in recs} == {"TAAD_1", "TAAD_2"}
    labs = Counter(l for r in recs for l in r["mask_labels"])
    assert {"Liver", "Spleen", "Descending aorta", "Bone"} <= set(labs)
    for r in recs:
        assert "Bone" not in r["box_labels"] and r["labels"][0] != "Bone" and r["body_part"] in ("chest", "abdomen")
        assert r["ct_window"] in [list(w) for w in A["ct_windows"]]
    assert any(r["msv_ok"] for r in recs)


def test_dataset_json_must_match(tmp_path):
    raw = make_raw(tmp_path, labels={"0": "Background", "1": "ICA"})
    with pytest.raises(AdapterError, match="dataset.json labels"):
        list(iter_dataset(entry(), raw, tmp_path / "w", Counter(), source="raw"))


def test_excluded_case_is_never_opened(tmp_path):
    raw = make_raw(tmp_path)
    (raw / ROOT / "imagesTr" / "TAAD_2_0000.nii.gz").write_bytes(b"defective case: never opened")
    st = Counter()
    recs = list(iter_dataset(entry(exclude_cases={"TAAD_2": "painted labels"}), raw, tmp_path / "w", st, source="raw"))
    assert st["skip:excluded_case"] == 1 and {r["group"] for r in recs} == {"TAAD_1"}


def test_registry_entry_agrees_with_the_module():
    natives = {lab["native"] for lab in ENTRY["labels"]}
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "imagetaad"
    assert set(A["mask_values"].values()) == natives and len(natives) == 35
    assert set(A["dataset_json_labels"]) == set(A["mask_values"]) and A["dataset_json_labels"][21] == "Thorax"
    assert A["mask_values"][21] == "Bone" and A["hu_offset"] == -1024 and A["val_ids"] == []
    assert set(A["mask_only_labels"]) | set(A["box_instances"]) | set(A["component_boxes"]) <= natives
    assert set(ENTRY["metadata"]["per_class_overrides"]) == natives - {"Bone", "Tear"}
    assert len(A["test_ids"]) == 20 and not set(A["test_ids"]) & set(A["absent_ids"])
    p = m.params(Context(ENTRY, Path("/x"), Path("/x"), A))
    assert p["box_rules"]["Tear"] == "components" and p["box_rules"]["Kidney"] == "instances:2"
    assert p["box_rules"]["Bone"] == "mask" and p["min_px"] == {"2": 8} and p["require_region"]
    assert [V["Liver"], V["Spleen"]] in p["lateral_pairs"]
