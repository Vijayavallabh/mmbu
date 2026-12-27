"""HVDROPDB adapter on synthetic files (no real data)."""
import shutil
from collections import Counter

import numpy as np
import pytest
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.registry.ledger import load_entries


def photo(path, seed):
    a = np.random.default_rng(seed).integers(0, 255, (6, 8, 3), np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).resize((80, 60), Image.BICUBIC).save(path)


def setup(tmp_path, eid):
    entry = dict(load_entries()[eid])
    seg = entry["adapter_args"]["seg_root"]
    entry["adapter_args"] = {**entry["adapter_args"],
                             "expected_counts": {"Neo_Normal": 4, "Neo_ROP": 3, "Retcam_OpticDisc_images": 1, "Neo_Ridge_images": 1},
                             "extra_links": [["Neo_Normal/1.png", f"{seg}/HVDROPDB-OD/Retcam_OpticDisc_images/1.png"]]}
    raw = tmp_path / "hvdropdb"
    for i in range(1, 5):
        photo(raw / f"Neo_Normal/{i}.png", i)
    for i in (1, 2):
        photo(raw / f"Neo_ROP/{i}.png", 10 + i)
    shutil.copy(raw / "Neo_ROP/2.png", raw / "Neo_ROP/3.png")                       # copy inside a class
    shutil.copy(raw / "Neo_Normal/2.png", raw / "Neo_ROP/1.png")                    # conflict Normal / ROP
    photo(raw / seg / "HVDROPDB-OD/Retcam_OpticDisc_images/1.png", 20)
    (raw / seg / "HVDROPDB-RIDGE/Neo_Ridge_images").mkdir(parents=True)
    shutil.copy(raw / "Neo_Normal/3.png", raw / seg / "HVDROPDB-RIDGE/Neo_Ridge_images/1.png")   # conflict Normal / ridge
    for d in ("HVDROPDB-OD/Retcam_OpticDisc", "HVDROPDB-RIDGE/Neo_Ridge"):
        m = np.zeros((60, 80, 3), np.uint8)
        m[10:20, 30:50] = 255
        m[20, 30:50] = 100                                                          # soft edge below the threshold
        (raw / seg / f"{d}_masks").mkdir()
        Image.fromarray(m).save(raw / seg / f"{d}_masks/1.png")
    return entry, raw


def run(entry, raw, tmp_path):
    stats = Counter()
    return {r["relpath"]: r for r in iter_dataset(entry, raw, tmp_path / "work", stats, source="raw")}, stats


def test_classification_drops_conflicts_and_copies(tmp_path):
    recs, stats = run(*setup(tmp_path, "hvdropdb_rop"), tmp_path)
    assert {k: r["labels"] for k, r in recs.items()} == {"Neo_Normal/1.png": ["Normal"], "Neo_Normal/4.png": ["Normal"], "Neo_ROP/2.png": ["ROP"]}
    assert stats["skip:label_conflict"] == 3 and stats["skip:duplicate_image"] == 1


def test_segmentation_masks_and_shared_groups(tmp_path):
    entry, raw = setup(tmp_path, "hvdropdb_structures")
    recs, _ = run(entry, raw, tmp_path)
    assert sorted(r["mask_labels"][0] for r in recs.values()) == ["OpticDisc", "Ridge"]
    for r in recs.values():
        m = np.asarray(Image.open(r["mask"]))
        assert m.sum() == 200 and m.max() == 1 and r["boxes"] == [] and r["count"] is None
    groups = {r["mask_labels"][0]: r["group"] for r in recs.values()}
    cls, _ = run(*setup(tmp_path / "b", "hvdropdb_rop"), tmp_path / "b")
    assert groups["OpticDisc"] == cls["Neo_Normal/1.png"]["group"]                  # one eye, one group in both entries


def test_wrong_count_raises(tmp_path):
    entry, raw = setup(tmp_path, "hvdropdb_rop")
    (raw / "Neo_ROP/3.png").unlink()
    with pytest.raises(AdapterError):
        run(entry, raw, tmp_path)
