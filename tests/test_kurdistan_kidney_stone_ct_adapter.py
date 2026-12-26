"""Kurdistan kidney stone CT adapter on a synthetic release: labels, patient groups, copies, name and layout guards."""
import copy

import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.download import _excluded, _extract_cfg
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "kurdistan_kidney_stone_ct.yaml").read_text())
FILES = [("Stone", "P189_RA_F_S_I10.jpg", 10), ("Stone", "P189_RA_F_S_I11.jpg", 20), ("Stone", "P002_ME_M_S_I01.jpg", 20),
         ("Non-Stone", "P001_FA_M_NS_I01.jpg", 30), ("Non-Stone", "P003_FA_M_NS_I01.jpg", 40), ("Stone", "P004_FA_M_S_I01.jpg", 40)]


def _release(tmp_path):
    e = copy.deepcopy(ENTRY)
    e["adapter_args"]["expected_counts"] = {"Stone": 4, "Non-Stone": 2}
    root = tmp_path / e["adapter_args"]["root"]
    for folder, name, v in FILES:
        (root / folder).mkdir(parents=True, exist_ok=True)
        Image.new("L", (96, 54), v).save(root / folder / name)
    return e, root


def test_records(tmp_path):
    e, _ = _release(tmp_path)
    recs = list(iter_dataset(e, tmp_path, source="raw"))
    assert len(recs) == 3                                             # one copy used once, one image filed twice dropped
    assert sorted(r["labels"][0] for r in recs) == ["Non-Stone", "Stone", "Stone"]
    assert {r["group"] for r in recs} == {"P001", "P002"}             # P189 and P002 share an image


def test_guards(tmp_path):
    e, root = _release(tmp_path)
    (root / "Stone" / "P004_FA_M_S_I01.jpg").rename(root / "Stone" / "P004_FA_M_NS_I01.jpg")
    with pytest.raises(AdapterError):
        list(iter_dataset(e, tmp_path, source="raw"))
    (root / "Stone" / "P004_FA_M_NS_I01.jpg").rename(root / "Stone" / "12.jpg")
    with pytest.raises(AdapterError):
        list(iter_dataset(e, tmp_path, source="raw"))


def test_fetch_rules():
    excl = _extract_cfg("kurdistan_kidney_stone_ct")["exclude"]
    assert _excluded("Kindy Stone Dataset/Augmented Dataset/Stone/P189_RA_F_S_I10_Rot.jpg", excl)
    assert not _excluded("Kindy Stone Dataset/Original Dataset/Stone/P189_RA_F_S_I10.jpg", excl)
