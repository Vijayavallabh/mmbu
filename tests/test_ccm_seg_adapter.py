"""CCM-Seg adapter: image/mask pairing, 0/255 masks used as label maps, participant groups from the SPPII name,
re-annotations and data.xlsx ignored, layout and count guards, and the registry entry."""
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset

NATIVE = "corneal nerve fibre"
GROUP_FROM = r"re:(?P<g>[12]\d{2})\d{2}\.png$"


def _png(path: Path, a: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(path)


def make_raw(tmp: Path) -> Path:
    raw = tmp / "raw"
    rng = np.random.default_rng(0)
    for name in ("10101.png", "10102.png", "25104.png"):
        g = rng.integers(0, 255, (32, 32), dtype=np.uint8)
        _png(raw / "Dataset" / "images" / name, np.stack([g] * 3, -1))
        m = np.zeros((32, 32), np.uint8)
        m[10:12, :] = 255
        _png(raw / "Dataset" / "annotations" / name, m)
    _png(raw / "Dataset" / "re-annotations" / "10101.png", np.zeros((32, 32), np.uint8))
    (raw / "Dataset" / "data.xlsx").write_bytes(b"PK")
    return raw


def entry(**args) -> dict:
    a = {"images_root": "Dataset/images", "masks_root": "Dataset/annotations", "mask_values": {"255": NATIVE},
         "group_from": GROUP_FROM, "expected_counts": {"images": 3, "participants": 2}}
    a.update(args)
    return {"id": "ccm_seg_nerve_plexus", "adapter": "custom", "adapter_args": a, "source": {"download_group": "ccm_seg"},
            "split": {"official": "none", "use": ["train"]}, "labels": [{"native": NATIVE}]}


def test_records(tmp_path):
    raw = make_raw(tmp_path)
    stats = Counter()
    recs = list(iter_dataset(entry(), raw, tmp_path / "w", stats, source="raw"))
    assert len(recs) == 3 and {r["official_split"] for r in recs} == {"train"}
    by = {Path(r["relpath"]).name: r for r in recs}
    assert by["10101.png"]["group"] == by["10102.png"]["group"] == "101" and by["25104.png"]["group"] == "251"
    r = by["25104.png"]
    assert r["mask"].endswith("Dataset/annotations/25104.png") and r["mask_values"] == {"255": NATIVE}
    assert r["mask_labels"] == [NATIVE] and r["labels"] == [] and r["size"] == [32, 32] and r["boxes"] == []
    assert not any("re-annotations" in x["relpath"] for x in recs)
    assert stats["images:set1"] == 2 and stats["images:set2"] == 1


@pytest.mark.parametrize("breakage", ["unpaired", "bad_name", "values", "size", "count", "participants"])
def test_guards(tmp_path, breakage):
    raw = make_raw(tmp_path)
    e = entry()
    if breakage == "unpaired":
        (raw / "Dataset" / "annotations" / "10102.png").unlink()
    elif breakage == "bad_name":
        _png(raw / "Dataset" / "images" / "x.png", np.zeros((32, 32, 3), np.uint8))
        _png(raw / "Dataset" / "annotations" / "x.png", np.zeros((32, 32), np.uint8))
    elif breakage == "values":
        _png(raw / "Dataset" / "annotations" / "10102.png", np.full((32, 32), 7, np.uint8))
    elif breakage == "size":
        _png(raw / "Dataset" / "annotations" / "10102.png", np.zeros((16, 32), np.uint8))
    elif breakage == "count":
        e = entry(expected_counts={"images": 410, "participants": 2})
    elif breakage == "participants":
        e = entry(expected_counts={"images": 3, "participants": 88})
    with pytest.raises(AdapterError):
        list(iter_dataset(e, raw, tmp_path / "w", Counter(), source="raw"))


def test_registry_entry_agrees_with_the_module():
    from data_engine.registry.ledger import DATASETS
    e = yaml.safe_load((DATASETS / "ccm_seg_nerve_plexus.yaml").read_text())
    a = e["adapter_args"]
    assert e["adapter"] == "custom" and e["source"]["download_group"] == "ccm_seg"
    assert [lab["native"] for lab in e["labels"]] == [NATIVE] and a["mask_values"] == {"255": NATIVE}
    assert a["group_from"] == GROUP_FROM and a["expected_counts"] == {"images": 410, "participants": 88}
    assert a["images_root"] == "Dataset/images" and a["masks_root"] == "Dataset/annotations"
    assert e["split"]["official"] == "none" and e["split"]["use"] == ["train"]
    assert [t["type"] for t in e["tasks"]] == ["grounded_mask"] and "PROPOSED" not in str(a["status"])
