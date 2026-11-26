"""FedBCa: the member-list builder (no split-named member), the spreadsheet join and label check against the T stage, the
image-stem groups (voxel-identical images merged), qform-precision affines, mixed-label cases and the registry entry."""
import copy
import zipfile
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import yaml

from data_engine.adapters.core import iter_dataset
from data_engine.adapters.custom import fedbca as m
from data_engine.fetch_lists import fedbca_members as FM
from data_engine.registry.ledger import DATASETS

E = yaml.safe_load((DATASETS / "fedbca_muscle_invasion.yaml").read_text())
NS = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
RNS = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'


def _xlsx(path: Path, rows: list[list[str]]) -> None:
    def cell(j, i, v):
        ref = f"{chr(65 + j)}{i + 1}"
        return f'<c r="{ref}" t="inlineStr"><is><t>{v}</t></is></c>' if v != "" else ""
    body = "".join(f'<row r="{i + 1}">' + "".join(cell(j, i, v) for j, v in enumerate(r)) + "</row>" for i, r in enumerate(rows))
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/workbook.xml", f'<workbook {NS} {RNS}><sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets></workbook>')
        z.writestr("xl/_rels/workbook.xml.rels", '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   '<Relationship Id="rId1" Target="worksheets/sheet1.xml" Type="x"/></Relationships>')
        z.writestr("xl/worksheets/sheet1.xml", f"<worksheet {NS}><sheetData>{body}</sheetData></worksheet>")


def _vol(path: Path, arr: np.ndarray, aff: np.ndarray, qform_only: bool = False) -> None:
    img = nib.Nifti1Image(arr, None)
    if qform_only:
        img.set_qform(aff, code=1)
        img.set_sform(None, code=0)
    else:
        img.set_sform(aff, code=2)
        img.set_qform(None, code=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(img, path)


def _centre(raw: Path) -> None:
    base = raw / "Center2" / "Center2"
    rng = np.random.default_rng(0)
    aff = np.array([[-0.7, 0.0, 0.0, 120.0], [0.0, -0.7, 0.0, 110.0], [0.0, 0.0, 4.0, -50.0], [0, 0, 0, 1]])
    aff[0, 1] = 1e-4                                                  # qform cannot store this exactly
    img = rng.integers(0, 900, (32, 32, 8)).astype(np.int16)
    for k, case in enumerate(("01", "02", "03")):
        _vol(base / "T2WI" / f"{case}.nii.gz", img + k, aff)
    _vol(base / "T2WI" / "04.nii.gz", img, aff)                        # voxel-identical to 01: merged into its group

    def mask(case, x0):
        a = np.zeros(img.shape, np.uint8)
        a[x0:x0 + 8, 10:18, 2:6] = 1
        _vol(base / "Annotation" / f"{case}.nii.gz", a, aff, qform_only=True)
    for case, x0 in (("01", 4), ("02", 4), ("03_1", 2), ("03_2", 18), ("04", 6)):
        mask(case, x0)
    _xlsx(base / "Center2_label.xlsx", [
        ["label", "image_name", "mask_name", "Age (years)", "Gender", "Pathological T stage"],
        ["0", "01.nii.gz", "01.nii.gz", "60", "Male", "T1"],
        ["1", "02.nii.gz", "02.nii.gz", "70", "Male", "Ta"],              # label disagrees with the T stage: dropped
        ["1", "03.nii.gz", "03_1.nii.gz", "71", "Female", "T3"],
        ["0", "03.nii.gz", "03_2.nii.gz", "71", "Female", "Ta"],
        ["1", "04.nii.gz", "04.nii.gz", "50", "Male", "T2"],
        [" ", "", "", "", "", ""]])                                    # a formatted but empty row


def test_member_builder_refuses_split_names():
    names = ["Center1/Center1/T2WI/001.nii.gz", "Center1/Center1/Annotation/001_2.nii.gz", "Center1/Center1/Center1_label.xlsx"]
    assert FM.build(names)["n_members"] == 3
    with pytest.raises(ValueError, match="split-named"):
        FM.build(names + ["Center1/Center1/test/002.nii.gz"])
    with pytest.raises(ValueError, match="unexpected"):
        FM.build(names + ["Center1/Center1/T2WI/notes.txt"])


def test_adapter_join_groups_and_labels(tmp_path):
    raw = tmp_path / "raw"
    _centre(raw)
    e = copy.deepcopy(E)
    e["adapter_args"].update(workers=1, centres=[2], min_area=8, min_px=8, box_min_area=8)
    st = Counter()
    recs = list(iter_dataset(e, raw, tmp_path / "w", st, source="raw"))
    assert st["skip_row:label_t_stage_mismatch"] == 1 and st["sheet_blank_rows"] == 1
    assert st["group_merged_identical"] == 1 and st["cases"] == 3 and not st["skip_tumour:grid_mismatch"]
    by_case = {}
    for r in recs:
        by_case.setdefault(r["case"], []).append(r)
    assert set(by_case) == {"Center2/01", "Center2/03", "Center2/04"}
    assert {r["group"] for r in by_case["Center2/04"]} == {"Center2/01"}           # identical voxels: one group
    assert all(r["labels"] == ["NMIBC"] for r in by_case["Center2/01"])
    assert all(r["labels"] == ["MIBC", "NMIBC"] for r in by_case["Center2/03"])    # mixed case: never ungrounded
    for r in recs:
        assert r["official_split"] == "train" and len(r["boxes"]) == len(r["box_labels"]) == r["tumours_on_slice"]
        assert set(r["box_labels"]) <= set(r["mask_labels"]) <= {"NMIBC", "MIBC"}
    assert any(sorted(r["box_labels"]) == ["MIBC", "NMIBC"] for r in by_case["Center2/03"])


def test_registry_entry_agrees_with_the_module():
    a = E["adapter_args"]
    natives = {lab["native"] for lab in E["labels"]}
    assert E["adapter"] == "custom" and E["source"]["download_group"] == "fedbca"
    assert {str(k): v for k, v in a["label_values"].items()} == {"0": "NMIBC", "1": "MIBC"}
    assert set(a["mask_values"].values()) == natives == {"NMIBC", "MIBC"} and int(a["workers"]) <= m.MAX_WORKERS
    assert [t["type"] for t in E["tasks"]] == ["ungrounded_classification", "grounded_mask", "grounded_box"]
