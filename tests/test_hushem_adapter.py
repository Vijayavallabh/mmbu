"""HuSHeM (hushem_head_shape): the class-folder adapter (crop_groups.class_folder_records) on a synthetic release (labels
from the folders, pinned counts, unknown folders and stray files raise, near-duplicate groups, cross-class copies dropped,
nothing read without a usable split), the registry entry, and the real crops when they are on disk."""
import copy
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset, raw_available
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "hushem_head_shape.yaml").read_text())
RAW = Path("/home/prachh/work/mmbu/raw/hushem")
FOLDERS = {"01_Normal": "Normal", "02_Tapered": "Tapered", "03_Pyriform": "Pyriform", "04_Amorphous": "Amorphous"}


def _head(rng, side=40) -> np.ndarray:
    yy, xx = np.mgrid[0:side + 4, 0:side + 4]
    cy, cx = rng.uniform(12, side - 8, 2)
    img = np.full((side + 4, side + 4, 3), (230, 170, 200), np.float32) + rng.normal(0, 6, (side + 4, side + 4, 3))
    m = ((yy - cy) / rng.uniform(4, 9)) ** 2 + ((xx - cx) / rng.uniform(3, 7)) ** 2 <= 1
    img[m] = (120, 40, 110)
    img[..., 1] += 30 * np.sin(xx / rng.uniform(2, 5) + rng.uniform(0, 6))
    return np.clip(img, 0, 255).astype(np.uint8)


def make_raw(tmp_path: Path) -> Path:
    """3 crops per class; Tapered image_002 is Tapered image_001 cut 1 px further right (same head)."""
    rng = np.random.default_rng(1)
    raw = tmp_path / "raw" / "hushem"
    for k, folder in enumerate(FOLDERS):
        d = raw / "HuSHem" / folder
        d.mkdir(parents=True)
        for n in range(1, 4):
            Image.fromarray(_head(rng)[2:42, 2:42]).save(d / f"image_{n:03d}.BMP")
    base = np.asarray(Image.open(raw / "HuSHem" / "02_Tapered" / "image_001.BMP"))
    canvas = np.pad(base, ((0, 0), (0, 1), (0, 0)), mode="edge")
    Image.fromarray(canvas[:, 1:]).save(raw / "HuSHem" / "02_Tapered" / "image_002.BMP")
    return raw


def _entry(**args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"expected_counts": {v: 3 for v in FOLDERS.values()},
                              "near_dup": {"res": 40, "max_shift": 4, "min_score": 0.9}, **args})
    return e


def _run(raw: Path, entry: dict | None = None):
    st = Counter()
    recs = list(iter_dataset(entry or _entry(), raw, raw.parent / "work", st, source="raw"))
    return {r["relpath"]: r for r in recs}, st


def test_records_labels_and_groups(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw)
    assert len(by) == 12 and Counter(r["labels"][0] for r in by.values()) == {v: 3 for v in FOLDERS.values()}
    r = by["HuSHem/03_Pyriform/image_002.BMP"]
    assert r["labels"] == ["Pyriform"] and r["official_split"] == "train" and r["size"] == [40, 40] and not r["boxes"]
    t1, t2 = by["HuSHem/02_Tapered/image_001.BMP"], by["HuSHem/02_Tapered/image_002.BMP"]
    assert t1["group"] == t2["group"] == t1["relpath"] and t1["split"] == t2["split"]
    assert st["near_dup_pairs"] == 1 and st["mode:RGB"] == 12
    assert (raw / "_derived" / "near_dup_xcorr.json").is_file()


def test_cross_class_copy_drops_the_cluster(tmp_path):
    raw = make_raw(tmp_path)
    src = raw / "HuSHem" / "01_Normal" / "image_003.BMP"
    (raw / "HuSHem" / "04_Amorphous" / "image_003.BMP").write_bytes(src.read_bytes())    # one head in two classes
    by, st = _run(raw)
    assert "HuSHem/01_Normal/image_003.BMP" not in by and "HuSHem/04_Amorphous/image_003.BMP" not in by
    assert st["skip:near_dup_label_conflict"] == 2 and st["near_dup_clusters_label_conflict"] == 1 and len(by) == 10


@pytest.mark.parametrize("damage", ["folder", "file", "count", "label"])
def test_layout_drift_raises(tmp_path, damage):
    raw = make_raw(tmp_path)
    kw = {}
    if damage == "folder":
        (raw / "HuSHem" / "05_Others").mkdir()
    elif damage == "file":
        (raw / "HuSHem" / "01_Normal" / "Thumbs.db").write_bytes(b"x")
    elif damage == "count":
        (raw / "HuSHem" / "03_Pyriform" / "image_003.BMP").unlink()
    else:
        kw["label_values"] = {**FOLDERS, "04_Amorphous": "amorphous head"}
    with pytest.raises(AdapterError):
        _run(raw, _entry(**kw))


def test_no_usable_split_reads_nothing(tmp_path):
    e = _entry()
    e["split"]["use"] = ["val"]
    by, st = _run(tmp_path / "missing_raw", e)                      # the raw dir is never listed
    assert not by and st["skipped_split:train"] == 1


def test_registry_entry():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "hushem"
    assert ENTRY["split"] == {**ENTRY["split"], "official": "none", "use": ["train"]}
    assert a["label_values"] == FOLDERS and a["root"] == "HuSHem" and a["status"].startswith("WRITTEN")
    assert {lab["native"] for lab in ENTRY["labels"]} == set(FOLDERS.values()) == set(a["expected_counts"])
    assert a["expected_counts"] == {"Normal": 54, "Tapered": 53, "Pyriform": 57, "Amorphous": 52}
    assert a["near_dup"] == {"res": 128, "max_shift": 16, "min_score": 0.94}


@pytest.mark.skipif(not raw_available(RAW) or not (RAW / "HuSHem").is_dir(), reason="HuSHeM raw not on disk")
def test_real_crops_counts_and_groups():
    by, st = _run(RAW, ENTRY)
    assert Counter(r["labels"][0] for r in by.values()) == ENTRY["adapter_args"]["expected_counts"]
    assert len({r["group"] for r in by.values()}) == 209 and st["near_dup_clusters_label_conflict"] == 0
    for folder, a, b in (("04_Amorphous", 42, 43), ("02_Tapered", 32, 33), ("03_Pyriform", 31, 32)):
        ra, rb = (by[f"HuSHem/{folder}/image_{n:03d}.BMP"] for n in (a, b))
        assert ra["group"] == rb["group"]                                   # one head cropped twice
    assert Counter(r["split"] for r in by.values()) == {"train": 202, "holdout": 14}
