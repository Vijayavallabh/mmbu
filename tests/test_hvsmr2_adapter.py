"""HVSMR-2.0 adapter: the HVSMR 2016 test cases are decided from hvsmr_technical.csv and never opened, cases missing from
the CSV are skipped, per-piece boxes (two aorta pieces = two boxes), severity from the clinical CSV, and the registry
entry (checklist item 4b)."""
import copy
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import yaml

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import hvsmr2 as m
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "hvsmr2_whole_heart.yaml").read_text())
A = ENTRY["adapter_args"]
V = {v: int(k) for k, v in A["mask_values"].items()}


def _case(raw: Path, n: int) -> None:
    lab = np.zeros((40, 40, 24), np.int16)
    img = np.full(lab.shape, 50.0)
    lab[5:15, 20:32, 4:14] = V["LV"]
    lab[18:30, 20:32, 4:14] = V["RV"]
    lab[5:10, 5:10, 8:20] = V["AO"]                   # ascending ...
    lab[30:35, 5:10, 8:20] = V["AO"]                  # ... and descending aorta: two pieces on each axial slice
    lab[20:24, 8:12, 18:23] = V["SVC"]                # superior
    lab[20:28, 8:14, 0:3] = V["IVC"]                  # inferior (48 px: a candidate slice on its own)
    img[lab > 0] = 400.0
    aff = np.diag([0.9, 0.9, 0.9, 1.0])
    (raw / "cropped").mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(img, aff), raw / "cropped" / f"pat{n}_cropped.nii.gz")
    nib.save(nib.Nifti1Image(lab, aff), raw / "cropped" / f"pat{n}_cropped_seg.nii.gz")


def make_raw(tmp: Path) -> Path:
    raw = tmp / "raw"
    _case(raw, 0)
    _case(raw, 20)
    for n in (10, 77):                                # HVSMR 2016 test case, case missing from the CSV: never opened
        (raw / "cropped" / f"pat{n}_cropped.nii.gz").write_bytes(b"not a volume")
        (raw / "cropped" / f"pat{n}_cropped_seg.nii.gz").write_bytes(b"not a volume")
    (raw / "_downloads").mkdir(parents=True)
    (raw / "_downloads" / "hvsmr_technical.csv").write_text(
        "﻿Pat,TE,TR,FA,BW,HVSMR2016,PaceMEDIA2022\n0,2.1,4.1,75,755,train,1\n10,2.0,4.1,99,785,test,4\n"
        "20,1.8,3.6,90,1320,no,test\n,,,,,,\n")
    (raw / "_downloads" / "hvsmr_clinical.csv").write_text("Pat,Age,Category\n0,10,moderate\n20,3,severe\n")
    return raw


def entry(**over) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"workers": 1, **over})
    return e


def test_case_split():
    tech = {0: {"HVSMR2016": "train"}, 10: {"HVSMR2016": "test"}, 20: {"HVSMR2016": "no"}}
    assert [m.case_split(n, tech, ["test"]) for n in (0, 10, 20, 5)] == ["train", "test", "train", "unknown"]
    with pytest.raises(AdapterError, match="unexpected HVSMR2016"):
        m.case_split(1, {1: {"HVSMR2016": "val"}}, ["test"])


def test_records_skip_hvsmr2016_test_cases(tmp_path):
    raw = make_raw(tmp_path)
    st = Counter()
    recs = list(iter_dataset(entry(), raw, tmp_path / "w", st, source="raw"))
    assert st["skipped_split:test"] == 1 and st["skipped_split:unknown"] == 1 and st["cases:train"] == 2
    assert {r["group"] for r in recs} == {"pat0", "pat20"} and {r["official_split"] for r in recs} == {"train"}
    assert {r["severity"] for r in recs} == {"moderate", "severe"}
    labs = Counter(lab for r in recs for lab in r["mask_labels"])
    assert {"LV", "RV", "AO", "SVC", "IVC"} <= set(labs)
    two_ao = [r for r in recs if r["box_labels"].count("AO") == 2]
    assert two_ao and all(r["detection_ok"] for r in two_ao)
    assert all(len(r["mri_window"]) == 2 and r["relpath"].startswith("cropped/pat") for r in recs)
    assert any(r["msv_ok"] for r in recs)


def test_registry_entry_agrees_with_the_module():
    natives = {lab["native"] for lab in ENTRY["labels"]}
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "hvsmr2"
    assert set(A["mask_values"].values()) == natives == {"LV", "RV", "LA", "RA", "AO", "PA", "SVC", "IVC"}
    assert A["skip_hvsmr2016"] == ["test"] and A["label_pair"] == {"from": "_cropped.nii.gz", "to": "_cropped_seg.nii.gz"}
    assert A["mask_min_px"] >= A["box_min_area"] and A["select"] == "per_class"
    p = m.params(m.Context(ENTRY, Path("/x"), Path("/x"), A))
    assert set(p["box_rules"].values()) == {"components"} and p["lateral_pairs"] == [] and p["intensity"] == "mri"
