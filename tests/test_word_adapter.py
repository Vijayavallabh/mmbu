"""WORD adapter: split guards decided before any read (a test id or a val id in imagesTr is never opened), the dataset.json
label and training-list checks, records through the core on a synthetic LPS case, and the registry entry."""
import copy
import json
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import yaml

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import word as m
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "word_organs.yaml").read_text())
ROOT = ENTRY["adapter_args"]["root"]


def _case(raw: Path, folder: str, labdir: str, cid: int, left_on_left: bool = True) -> None:
    lab = np.zeros((40, 40, 10), np.uint8)
    img = np.full(lab.shape, -1000, np.int16)
    img[2:38, 2:38] = 40
    lab[8:20, 8:30, 1:9] = 1                      # liver
    lx, rx = ((26, 36), (4, 14)) if left_on_left else ((4, 14), (26, 36))
    lab[lx[0]:lx[1], 12:20, 3:7] = 3              # left kidney: large stored x = patient's left (LPS)
    lab[rx[0]:rx[1], 22:30, 3:7] = 4
    lab[16:24, 30:36, 2:8] = 10                   # colon (mask only)
    aff = np.diag([-1.0, -1.0, 2.5, 1.0])
    d = raw / ROOT
    for sub, arr, dt in ((folder, img, np.int16), (labdir, lab, np.uint8)):
        (d / sub).mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(arr.astype(dt), aff), d / sub / f"word_{cid:04d}.nii.gz")


def make_raw(tmp: Path, labels=None) -> Path:
    raw = tmp / "raw"
    for cid in (2, 3):
        _case(raw, "imagesTr", "labelsTr", cid)
    _case(raw, "imagesTr", "labelsTr", 6, left_on_left=False)        # laterality failure: skipped whole
    for cid in (1, 14):                                                # val id / test id inside imagesTr: never opened
        (raw / ROOT / "imagesTr" / f"word_{cid:04d}.nii.gz").write_bytes(b"not a volume")
    vals = ENTRY["adapter_args"]["mask_values"]
    ds = {"labels": labels or {"0": "background", **{str(k): v for k, v in vals.items()}},
          "training": [{"image": f"./imagesTr/word_{c:04d}.nii.gz", "label": f"./labelsTr/word_{c:04d}.nii.gz"}
                       for c in (2, 3, 6, 96)]}
    (raw / ROOT / "dataset.json").write_text(json.dumps(ds))
    return raw


def entry(**over):
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update(workers=1, **over)
    return e


def test_case_split():
    a = ENTRY["adapter_args"]
    assert m.case_split("imagesTr", 2, a) == "train"
    assert m.case_split("imagesTr", 14, a) == "test" and m.case_split("imagesVal", 14, a) == "test"
    assert m.case_split("imagesTr", 1, a) == "unknown" and m.case_split("imagesVal", 1, a) == "val"
    assert m.case_split("imagesTs", 2, a) == "test"


def test_records_and_guards(tmp_path):
    raw = make_raw(tmp_path)
    st = Counter()
    recs = list(iter_dataset(entry(min_area=50, box_min_area=16), raw, tmp_path / "w", st, source="raw"))
    assert st["skipped_split:test"] == 1 and st["skipped_split:unknown"] == 1
    assert st["skip:laterality"] == 1 and st["cases:train"] == 3
    assert {r["group"] for r in recs} == {"word_0002", "word_0003"} and recs
    for r in recs:
        assert r["official_split"] == "train" and r["relpath"].startswith(f"{ROOT}/imagesTr/word_000")
        assert "colon" not in r["box_labels"] and set(r["box_labels"]) <= set(r["mask_labels"])
        assert r["ct_window"] in [list(w) for w in ENTRY["adapter_args"]["ct_windows"]]
        assert r["body_part"] == "abdomen" and r["labels"][0] in r["mask_labels"]


def test_dataset_json_must_match(tmp_path):
    raw = make_raw(tmp_path, labels={"0": "background", "1": "Liver"})
    with pytest.raises(AdapterError, match="dataset.json labels"):
        list(iter_dataset(entry(), raw, tmp_path / "w", Counter(), source="raw"))


def test_registry_entry_agrees_with_the_module():
    a = ENTRY["adapter_args"]
    natives = {lab["native"] for lab in ENTRY["labels"]}
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "word"
    assert set(a["mask_values"].values()) == natives and len(natives) == 16
    assert set(a["mask_only_labels"]) | set(a["box_instances"]) | set(a["label_band_mm"]) <= natives
    assert set(ENTRY["metadata"]["per_class_overrides"]) <= natives
    assert a["root"] == "_fetch/gdrive/WORD-V0.1.0" and ENTRY["split"]["use"] == ["train"]
    assert not set(a["val_ids"]) & set(a["test_ids"]) and len(a["val_ids"]) == 20 and len(a["test_ids"]) == 30
    assert "non-contrast" not in ENTRY["question"]["context"]
    ctx = Context(ENTRY, Path("/x"), Path("/x"), a)
    p = m.params(ctx)
    assert p["lateral_pairs"] == [[4, 3], [16, 15]] and p["box_rules"]["adrenal"] == "instances:2"
    assert p["label_band_mm"] == {"15": 50.0, "16": 50.0} and p["label_band_groups"] == [[15, 16]]
