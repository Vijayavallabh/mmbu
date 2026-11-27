"""RAM-W600 allow list (fetch_config ram_w600.hf.allow_from): selection rule on a synthetic file listing (internal
segmentation-training ids minus erosion validation / test ids, erosion-training ids minus segmentation validation / test
ids, never an external-centre id), its checks against the registry drop lists, and the expansion into repo paths."""
import yaml

import pytest

from data_engine.fetch_lists import ram_w600_allow as m
from data_engine.registry.ledger import DATASETS


def _listing():
    f = ["README.md", "Metadata.xlsx", "JointLocationDetection/Joints.coco.json"]
    seg = {"train": ["0001_0001_L", "0002_0001_R", "0003_0001_L", "EXT_0001_0002_L"], "val": ["0004_0001_L"],
           "test": ["0005_0001_R"]}
    ero = {"train": ["0001_0001_L", "0004_0002_L", "0006_0001_R"], "val": ["0002_0001_R"], "test": ["0007_0001_L"]}
    for s, ids in seg.items():
        f += [f"BoneSegmentation/masks/{s}/{i}.npy" for i in ids] + [f"BoneSegmentation/images/{i}.bmp" for i in ids]
    for s, ids in ero.items():
        f += [f"SvdHBEScoreClassification/{s}/{i}/{j}.bmp" for i in ids for j in ("Lunate", "Trapzium")]
        f += [f"JointLocationDetection/images/{i}.bmp" for i in ids]
    return f


def test_select_rule(monkeypatch):
    monkeypatch.setattr(m, "EXPECTED", {"seg": 2, "ero": 3, "union": 4})
    files = _listing()
    data = m.select(files, drop_seg={"0002_0001_R"}, drop_ero=set())
    assert data["segmentation_ids"] == ["0001_0001_L", "0003_0001_L"]          # 0002_0001_R is erosion val; EXT never
    assert data["erosion_ids"] == ["0001_0001_L", "0004_0002_L", "0006_0001_R"]   # id rule: 0004_0001_L (seg val) differs
    assert data["ids"] == ["0001_0001_L", "0003_0001_L", "0004_0002_L", "0006_0001_R"]
    assert data["split_counts"]["seg"] == {"train": 4, "val": 1, "test": 1}


def test_select_counts_and_drop_lists_must_match(monkeypatch):
    files = _listing()
    monkeypatch.setattr(m, "EXPECTED", {"seg": 2, "ero": 3, "union": 4})
    with pytest.raises(ValueError, match="cross-task"):
        m.select(files, drop_seg=set(), drop_ero=set())
    monkeypatch.setattr(m, "EXPECTED", {"seg": 263, "ero": 460, "union": 554})
    with pytest.raises(ValueError, match="counts"):
        m.select(files, drop_seg={"0002_0001_R"}, drop_ero=set())


def test_patient_in_two_splits_raises(monkeypatch):
    files = _listing() + ["BoneSegmentation/masks/test/0001_0002_R.npy"]       # patient 0001 in train and test
    with pytest.raises(ValueError, match="two splits"):
        m.select(files, set(), set())


def test_expand_never_reaches_val_test_or_external():
    files = _listing()
    templates = ["BoneSegmentation/images/{id}.bmp", "BoneSegmentation/masks/train/{id}.npy",
                 "SvdHBEScoreClassification/train/{id}/*", "JointLocationDetection/images/{id}.bmp"]
    got = m.expand(["0001_0001_L", "0003_0001_L", "0006_0001_R"], files, templates)
    assert "BoneSegmentation/masks/train/0001_0001_L.npy" in got and "SvdHBEScoreClassification/train/0006_0001_R/Lunate.bmp" in got
    assert not [f for f in got if "/val/" in f or "/test/" in f or "EXT_" in f]
    assert "JointLocationDetection/images/0003_0001_L.bmp" not in got          # not an erosion image: nothing to match


def test_registry_and_config():
    from data_engine.fetchers import load_config
    cfg = load_config()["ram_w600"]["hf"]
    assert cfg["allow_from"] == "_fetch/hf/allow_ids.json" and all("{id}" in t for t in cfg["allow_templates"])
    assert not [t for t in cfg["allow_templates"] if "/val" in t or "/test" in t]
    b = yaml.safe_load((DATASETS / "ram_w600_wrist_bones.yaml").read_text())["adapter_args"]
    e = yaml.safe_load((DATASETS / "ram_w600_erosion_score.yaml").read_text())["adapter_args"]
    assert len(b["cross_task_drop"]) == 68 and len(e["cross_task_drop"]) == 99
    assert m.EXPECTED == {"seg": 263, "ero": 460, "union": 554}
