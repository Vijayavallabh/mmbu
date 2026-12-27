"""tem_virus_type adapter on synthetic patches: micrograph groups, joined fields, dropped copy, ignored and non-training folders."""
import copy

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "tem_virus_type.yaml").read_text())
ROOT = "context_virus_1nm_256x256/train"


@pytest.fixture
def release(tmp_path):
    raw = tmp_path / "raw"
    for i, rel in enumerate(["Ebola/1_1.tif", "Ebola/1_2.tif", "Ebola/2_1.tif", "Ebola/3_1.tif", "_EXCLUDED/TBE/1_1.tif",
                             "_EXCLUDED/TBE/1_2.tif", "Marburg/1_1.tif", "Ebola/crop_outlines/1_original.tif"]):
        p = raw / ROOT / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.random.default_rng(i).integers(0, 255, (16, 16), dtype=np.uint8)).save(p)
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update(expected_counts={"Ebola": 4, "TBE": 2}, same_field=[["Ebola/1", "Ebola/2"]],
                             drop_files=[f"{ROOT}/_EXCLUDED/TBE/1_2.tif"])
    return e, raw


def test_records(release):
    entry, raw = release
    recs = {r["relpath"][len(ROOT) + 1:]: r for r in iter_dataset(entry, raw, source="raw")}
    assert set(recs) == {"Ebola/1_1.tif", "Ebola/1_2.tif", "Ebola/2_1.tif", "Ebola/3_1.tif", "_EXCLUDED/TBE/1_1.tif"}
    g = {k: r["group"] for k, r in recs.items()}
    assert g["Ebola/1_1.tif"] == g["Ebola/1_2.tif"] == g["Ebola/2_1.tif"] != g["Ebola/3_1.tif"]
    assert g["_EXCLUDED/TBE/1_1.tif"] == "TBE/1" and recs["_EXCLUDED/TBE/1_1.tif"]["labels"] == ["TBE"]
    assert {r["official_split"] for r in recs.values()} == {"train"}


@pytest.mark.parametrize("change", [{"expected_counts": {"Ebola": 5, "TBE": 2}}, {"same_field": [["Ebola/1", "Ebola/9"]]}])
def test_drift_raises(release, change):
    entry, raw = release
    entry["adapter_args"].update(change)
    with pytest.raises(AdapterError):
        list(iter_dataset(entry, raw, source="raw"))
