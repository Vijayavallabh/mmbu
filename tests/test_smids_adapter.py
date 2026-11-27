"""SMIDS (smids_sperm_class) and the shared crop helpers (data_engine/adapters/custom/crop_groups.py): shift-tolerant
similarity, union-find groups and their cache, the class-folder adapter on a synthetic SMIDS-like release (folder names
mapped to natives, counts pinned before the label-conflict drop, cross-class copies dropped whole), the registry entry,
and the real patches when they are on disk."""
import copy
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset, raw_available
from data_engine.adapters.custom import crop_groups as CG
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "smids_sperm_class.yaml").read_text())
RAW = Path("/home/prachh/work/mmbu/raw/smids")
FOLDERS = {"Normal_Sperm": "normal", "Abnormal_Sperm": "abnormal", "Non-Sperm": "non-sperm"}


def _texture(rng, h: int, w: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    img = 140 + rng.normal(0, 10, (h, w)) + 30 * np.sin(xx / rng.uniform(2, 6) + yy / rng.uniform(3, 9))
    cy, cx = rng.uniform(0.3, 0.7) * h, rng.uniform(0.3, 0.7) * w
    img[((yy - cy) / (h / 6)) ** 2 + ((xx - cx) / (w / 9)) ** 2 <= 1] -= 80
    return np.clip(img, 0, 255).astype(np.float32)


# ---- crop_groups units ---------------------------------------------------------------------------------------------
def test_prepare_pads_to_a_square_with_the_mean():
    g = np.zeros((10, 20), np.float32)
    g[:, :10] = 100.0
    p = CG.prepare(g, 20)
    assert p.shape == (20, 20) and np.allclose(p[:5], 50.0) and np.allclose(p[15:], 50.0)   # mean-padded rows
    assert np.allclose(p[5:15, :10], 100.0) and np.allclose(p[5:15, 10:], 0.0)


def test_xcorr_finds_shifted_copies_and_ignores_unrelated_images():
    rng = np.random.default_rng(3)
    base = _texture(rng, 70, 70)
    imgs = [base[3:67, 3:67], base[3:67, 5:69], base[0:64, 3:67], _texture(rng, 64, 64), _texture(rng, 64, 64)]
    pairs = {(i, j): s for i, j, s in CG.xcorr_pairs(imgs, 64, 6, 0.5)}
    assert pairs[(0, 1)] >= 0.95 and pairs[(0, 2)] >= 0.95 and pairs[(1, 2)] >= 0.9    # 2 px / 3 px re-crops
    assert all(s < 0.5 or (i, j) in ((0, 1), (0, 2), (1, 2)) for (i, j), s in pairs.items())
    assert not CG.xcorr_pairs(imgs[:1], 64, 6, 0.5)
    with pytest.raises(AdapterError):
        CG.xcorr_pairs(imgs, 16, 16, 0.5)                    # max_shift must stay below res


def test_union_groups_names_clusters_by_their_smallest_key():
    g = CG.union_groups(["d", "c", "b", "a", "e"], [("d", "b", 1.0), ("b", "c", 0.99), ("e", "e", 1.0)])
    assert g == {"a": "a", "b": "b", "c": "b", "d": "b", "e": "e"}


@pytest.mark.parametrize("cfg", [{"res": 64, "max_shift": 8}, {"res": 64, "max_shift": 64, "min_score": 0.9},
                                 {"res": 64, "max_shift": 8, "min_score": 1.5}, {"res": 4, "max_shift": 1, "min_score": 0.9},
                                 {"res": 64, "max_shift": 8, "min_score": 0.9, "extra": 1}, None])
def test_check_near_dup_rejects_bad_settings(cfg):
    with pytest.raises(AdapterError):
        CG.check_near_dup(cfg)


def test_near_dup_cache_is_reused_and_invalidated(tmp_path, monkeypatch):
    rng = np.random.default_rng(5)
    base = _texture(rng, 40, 40)
    imgs = {"a": base[2:34, 2:34], "b": base[2:34, 4:36], "c": _texture(rng, 32, 32)}
    cache = tmp_path / "_derived" / "near_dup_xcorr.json"
    cfg = {"res": 32, "max_shift": 4, "min_score": 0.9}
    st = Counter()
    groups, pairs = CG.near_dup_groups(list(imgs), imgs.__getitem__, cfg, cache, st)
    assert groups == {"a": "a", "b": "a", "c": "c"} and [p[:2] for p in pairs] == [["a", "b"]]
    assert st["near_dup_clusters"] == 1 and st["near_dup_clustered_images"] == 2
    assert json.loads(cache.read_text())["clusters"] == {"a": ["a", "b"]}
    calls = []
    monkeypatch.setattr(CG, "xcorr_pairs", lambda *a, **k: calls.append(1) or [])
    assert CG.near_dup_groups(list(imgs), imgs.__getitem__, cfg, cache)[0] == groups and not calls    # cache hit
    CG.near_dup_groups(list(imgs), imgs.__getitem__, {**cfg, "min_score": 0.95}, cache)
    CG.near_dup_groups(["a", "c"], imgs.__getitem__, cfg, cache)
    assert len(calls) == 2                                                            # new setting, new image list


# ---- the class-folder adapter on a SMIDS-like release -----------------------------------------------------------------
def make_raw(tmp_path: Path) -> Path:
    """3 patches per class of varying size; Abnormal_Sperm (3) is a copy of Normal_Sperm (2) (one sperm in two classes)
    and Non-Sperm (2) a 2 px re-crop of Non-Sperm (1)."""
    rng = np.random.default_rng(7)
    raw = tmp_path / "raw" / "smids"
    for folder in FOLDERS:
        d = raw / "SMIDS" / folder
        d.mkdir(parents=True)
        for n in range(1, 4):
            h, w = int(rng.integers(40, 60)), int(rng.integers(40, 60))
            rgb = np.stack([_texture(rng, h, w)] * 3, axis=-1).astype(np.uint8)
            Image.fromarray(rgb).save(d / f"{folder} ({n}).bmp")
    src = raw / "SMIDS" / "Normal_Sperm" / "Normal_Sperm (2).bmp"
    (raw / "SMIDS" / "Abnormal_Sperm" / "Abnormal_Sperm (3).bmp").write_bytes(src.read_bytes())
    big = np.asarray(Image.open(raw / "SMIDS" / "Non-Sperm" / "Non-Sperm (1).bmp"))
    Image.fromarray(np.pad(big, ((0, 0), (0, 2), (0, 0)), mode="edge")[:, 2:]).save(
        raw / "SMIDS" / "Non-Sperm" / "Non-Sperm (2).bmp")
    return raw


def _entry(**args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"expected_counts": {v: 3 for v in FOLDERS.values()},
                              "near_dup": {"res": 48, "max_shift": 6, "min_score": 0.9}, **args})
    return e


def _run(raw: Path, entry: dict | None = None):
    st = Counter()
    recs = list(iter_dataset(entry or _entry(), raw, raw.parent / "work", st, source="raw"))
    return {r["relpath"]: r for r in recs}, st


def test_records_conflicts_and_groups(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw)
    gone = {"SMIDS/Normal_Sperm/Normal_Sperm (2).bmp", "SMIDS/Abnormal_Sperm/Abnormal_Sperm (3).bmp"}
    assert not gone & set(by) and len(by) == 7 and st["skip:near_dup_label_conflict"] == 2
    assert Counter(r["labels"][0] for r in by.values()) == {"normal": 2, "abnormal": 2, "non-sperm": 3}
    n1, n2 = by["SMIDS/Non-Sperm/Non-Sperm (1).bmp"], by["SMIDS/Non-Sperm/Non-Sperm (2).bmp"]
    assert n1["group"] == n2["group"] == n1["relpath"] and n1["split"] == n2["split"]
    r = by["SMIDS/Normal_Sperm/Normal_Sperm (1).bmp"]
    assert r["official_split"] == "train" and r["size"] == list(Image.open(r["image"]).size) and not r["boxes"]


def test_counts_are_checked_before_the_conflict_drop(tmp_path):
    raw = make_raw(tmp_path)
    with pytest.raises(AdapterError, match="expected_counts"):
        _run(raw, _entry(expected_counts={"normal": 2, "abnormal": 2, "non-sperm": 3}))


def test_null_label_value_drops_a_folder(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw, _entry(label_values={**FOLDERS, "Non-Sperm": None},
                              expected_counts={"normal": 3, "abnormal": 3}))
    assert st["skip:dropped_folder:Non-Sperm"] == 3 and not any("Non-Sperm" in k for k in by)


def test_registry_entry():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "smids"
    assert ENTRY["split"]["official"] == "none" and ENTRY["split"]["use"] == ["train"]
    assert a["label_values"] == FOLDERS and a["root"] == "SMIDS" and a["status"].startswith("WRITTEN")
    assert {lab["native"] for lab in ENTRY["labels"]} == set(FOLDERS.values()) == set(a["expected_counts"])
    assert a["expected_counts"] == {"normal": 1021, "abnormal": 1005, "non-sperm": 974}
    assert a["near_dup"] == {"res": 64, "max_shift": 8, "min_score": 0.97}


@pytest.mark.skipif(not raw_available(RAW) or not (RAW / "SMIDS").is_dir() or
                    not (RAW / "_derived" / "near_dup_xcorr.json").is_file(),
                    reason="SMIDS raw or its near-duplicate cache not on disk (an adapter run builds the cache)")
def test_real_patches_counts_conflicts_and_groups():
    by, st = _run(RAW, ENTRY)
    assert len(by) == 2974 and st["skip:near_dup_label_conflict"] == 26 and st["near_dup_clusters_label_conflict"] == 12
    assert Counter(r["labels"][0] for r in by.values()) == {"normal": 1010, "abnormal": 993, "non-sperm": 971}
    for gone in ("Abnormal_Sperm/Abnormal_Sperm (144).bmp", "Normal_Sperm/Normal_Sperm (933).bmp",
                 "Abnormal_Sperm/Abnormal_Sperm (9).bmp", "Non-Sperm/Non-Sperm (952).bmp"):
        assert f"SMIDS/{gone}" not in by                                    # pixel copies filed under two classes
    assert len({r["group"] for r in by.values()}) == 2815
    assert Counter(r["split"] for r in by.values()) == {"train": 2730, "holdout": 244}
