"""CDD-CESM adapter on a synthetic workbook and images: labels, image type, missing values, patient groups, guards."""
import copy

import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import cdd_cesm
from data_engine.registry.ledger import DATASETS

E = {k: yaml.safe_load((DATASETS / f"cdd_cesm_{k}.yaml").read_text()) for k in ("pathology", "density", "finding")}
D, P = "Breast density (ACR)", "Pathology Classification/ Follow up"
ROWS = [("P1_L_DM_CC", "C", "Benign", 10), ("P1_L_CM_CC", "_", "Benign", 20), ("P2_R_DM_MLO", "_", "Normal", 30),
        ("P3_R_DM_MLO", "B", "Malignant", 40), ("P4_L_DM_MLO_2", "B", "Malignant", 40)]


def _row(name, density, path):
    p, side, typ, view = name.split("_")[:4]
    return {"Image_name": name, "Patient_ID": p[1:], "Side": side, "Type": cdd_cesm.TYPES[typ], "View": view, D: density, P: path}


def _release(tmp_path, monkeypatch, kind):
    e = copy.deepcopy(E[kind])
    a = e["adapter_args"]
    a["expected_rows"] = len(ROWS)
    monkeypatch.setattr(cdd_cesm, "read_xlsx", lambda p: {"all": [_row(*r[:3]) for r in ROWS]})
    for f in a["image_folders"]:
        (tmp_path / a["image_root"] / f).mkdir(parents=True)
    for name, _, _, v in ROWS:
        folder = next(f for f in a["image_folders"] if f.startswith("Low" if "_DM_" in name else "Subtracted"))
        Image.new("L", (40, 60), v).save(tmp_path / a["image_root"] / folder / f"{name}{' ' if v == 30 else ''}.jpg")
    return e


def test_pathology(tmp_path, monkeypatch):
    recs = list(iter_dataset(_release(tmp_path, monkeypatch, "pathology"), tmp_path, source="raw"))
    assert [r["labels"][0] for r in recs] == ["Benign", "Benign", "Normal", "Malignant"]      # the byte copy is used once
    assert [r["group"] for r in recs] == ["P1", "P1", "P2", "P3"]                             # patients 3 and 4 are joined


def test_density_low_energy_with_a_value_only(tmp_path, monkeypatch):
    recs = list(iter_dataset(_release(tmp_path, monkeypatch, "density"), tmp_path, source="raw"))
    assert [(r["labels"][0], r["group"]) for r in recs] == [("C", "P1"), ("B", "P3")]


def test_table_and_files_must_agree(tmp_path, monkeypatch):
    e = _release(tmp_path, monkeypatch, "pathology")
    folder = tmp_path / e["adapter_args"]["image_root"] / e["adapter_args"]["image_folders"][0]
    Image.new("L", (4, 4)).save(folder / "P9_L_DM_CC.jpg")
    with pytest.raises(AdapterError):
        list(iter_dataset(e, tmp_path, source="raw"))


def test_finding_is_not_built(tmp_path):
    assert E["finding"]["training_hold"]
    with pytest.raises(AdapterError):
        list(iter_dataset(E["finding"], tmp_path, source="raw"))
