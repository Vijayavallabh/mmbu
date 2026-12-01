"""CORN-Pro adapter on a synthetic release: image/mask pairing per subset, the derived CN+LC label map (LC pixels win),
SC release masks used as they are, byte-identical copies collapsed or (with differing masks) dropped, training copies of
test images excluded, test folders refused, count guards, and the registry / fetch_config entries."""
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import corn_pro as C

REPO = Path(__file__).resolve().parents[1]
NATIVES = {"labels_CNs": "corneal nerves", "labels_LCs": "Langerhans cells", "labels_SCs": "stromal cells"}
A = "subsets_for_CNs_and_LCs_seg/train"
B = "subsets_for_SCs_seg/train"


def _save(path: Path, a: np.ndarray, fmt: str = "PNG") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(path, format=fmt)


def _img(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 255, (24, 24), dtype=np.uint8)


def _mask(rows: slice, cols: slice) -> np.ndarray:
    m = np.zeros((24, 24), np.uint8)
    m[rows, cols] = 255
    return m


def make_raw(tmp: Path) -> Path:
    raw = tmp / "raw"
    # CNsLCs: 0001 and 0002 distinct; 0003 = byte copy of 0001 with identical masks (collapsed);
    # 0004 = byte copy of 0005 with a different nerve mask (both dropped). Images are JPEG-encoded under .png names.
    for i, seed in ((1, 1), (2, 2), (4, 4)):
        _save(raw / A / "images_CNsLCs" / f"CORN_Pro(CNs+LCs)_{i:04d}.png", _img(seed), "JPEG")
    for copy, src in ((3, 1), (5, 4)):
        (raw / A / "images_CNsLCs" / f"CORN_Pro(CNs+LCs)_{copy:04d}.png").write_bytes(
            (raw / A / "images_CNsLCs" / f"CORN_Pro(CNs+LCs)_{src:04d}.png").read_bytes())
    for i in range(1, 6):
        name = f"CORN_Pro(CNs+LCs)_{i:04d}.png"
        _save(raw / A / "labels_CNs" / name, _mask(slice(5, 8), slice(0, 24)) if i != 5 else _mask(slice(5, 9), slice(0, 24)))
        _save(raw / A / "labels_LCs" / name, _mask(slice(4, 7), slice(10, 13)))     # overlaps the nerve rows 5-6
    # SCs: 0001, 0002 distinct; 0003 = test copy (training_exclude)
    for i in (1, 2, 3):
        name = f"CORN_Pro(SCs)_{i:04d}.png"
        _save(raw / B / "images_SCs" / name, _img(10 + i))
        _save(raw / B / "labels_SCs" / name, _mask(slice(2, 4), slice(2, 4)))
    return raw


def entry(**args) -> dict:
    a = {"natives": dict(NATIVES), "mask_priority": ["labels_CNs", "labels_LCs"],
         "training_exclude": ["CORN_Pro(SCs)_0003.png"], "holdout_frac": 0, "group_from": "image",
         "expected_counts": {"CNsLCs": {"images": 5, "distinct": 3, "test_copy_groups": 0, "conflict_groups": 1,
                                        "records": 2},
                             "SCs": {"images": 3, "distinct": 3, "test_copy_groups": 1, "conflict_groups": 0, "records": 2}}}
    a.update(args)
    return {"id": "corn_pro_ccm_cells", "adapter": "custom", "adapter_args": a, "source": {"download_group": "corn_pro"},
            "split": {"official": {"train": "x", "test": "y"}, "use": ["train"]},
            "labels": [{"native": v} for v in NATIVES.values()]}


def run(raw: Path, tmp: Path, **args):
    stats = Counter()
    return list(iter_dataset(entry(**args), raw, tmp / "w", stats, source="raw")), stats


def test_records(tmp_path):
    raw = make_raw(tmp_path)
    recs, stats = run(raw, tmp_path)
    by = {Path(r["relpath"]).name: r for r in recs}
    assert sorted(by) == ["CORN_Pro(CNs+LCs)_0001.png", "CORN_Pro(CNs+LCs)_0002.png", "CORN_Pro(SCs)_0001.png",
                          "CORN_Pro(SCs)_0002.png"]
    assert {r["official_split"] for r in recs} == {"train"} and {r["split"] for r in recs} == {"train"}
    r = by["CORN_Pro(CNs+LCs)_0001.png"]
    assert r["mask_values"] == {"1": "corneal nerves", "2": "Langerhans cells"}
    assert r["mask_labels"] == ["Langerhans cells", "corneal nerves"] and r["labels"] == [] and r["size"] == [24, 24]
    lm = np.asarray(Image.open(r["mask"]))
    assert Path(r["mask"]).parent == raw / "_derived" / f"labelmaps_v{C.MAP_VERSION}"
    assert lm[5, 11] == 2 and lm[6, 11] == 2 and lm[5, 0] == 1 and lm[4, 11] == 2 and lm[0, 0] == 0   # LC wins overlap
    assert r["group"] == r["relpath"]
    s = by["CORN_Pro(SCs)_0002.png"]
    assert s["mask"].endswith("labels_SCs/CORN_Pro(SCs)_0002.png") and s["mask_values"] == {"255": "stromal cells"}
    assert stats["dup_copies_collapsed"] == 1 and stats["skip:dup_mask_conflict_groups"] == 1
    assert stats["skip:test_copy_groups"] == 1 and stats["images:CNsLCs"] == 5 and stats["images:SCs"] == 3


def test_label_map_rewritten_only_on_change(tmp_path):
    raw = make_raw(tmp_path)
    run(raw, tmp_path)
    p = raw / "_derived" / f"labelmaps_v{C.MAP_VERSION}" / "CORN_Pro(CNs+LCs)_0001.png"
    t0 = p.stat().st_mtime_ns
    run(raw, tmp_path)
    assert p.stat().st_mtime_ns == t0


@pytest.mark.parametrize("breakage", ["test_folder", "unpaired", "values", "empty", "size", "count", "priority",
                                      "natives", "exclude_missing", "exclude_stray", "bad_name"])
def test_guards(tmp_path, breakage):
    raw = make_raw(tmp_path)
    args = {}
    if breakage == "test_folder":
        (raw / "subsets_for_SCs_seg" / "test").mkdir()
    elif breakage == "unpaired":
        (raw / B / "labels_SCs" / "CORN_Pro(SCs)_0002.png").unlink()
    elif breakage == "values":
        _save(raw / B / "labels_SCs" / "CORN_Pro(SCs)_0001.png", np.full((24, 24), 7, np.uint8))
    elif breakage == "empty":
        _save(raw / B / "labels_SCs" / "CORN_Pro(SCs)_0001.png", np.zeros((24, 24), np.uint8))
    elif breakage == "size":
        _save(raw / B / "labels_SCs" / "CORN_Pro(SCs)_0001.png", np.full((20, 24), 255, np.uint8))
    elif breakage == "count":
        args["expected_counts"] = {"SCs": {"records": 3}}
    elif breakage == "priority":
        args["mask_priority"] = ["labels_LCs", "labels_CNs"]
    elif breakage == "natives":
        args["natives"] = {"labels_CNs": "corneal nerves"}
    elif breakage == "exclude_missing":
        args["training_exclude"] = ["CORN_Pro(SCs)_0009.png"]
    elif breakage == "exclude_stray":
        args["training_exclude"] = ["something.png"]
    elif breakage == "bad_name":
        _save(raw / B / "images_SCs" / "extra.png", _img(99))
    with pytest.raises(AdapterError):
        run(raw, tmp_path, **args)


def test_pure_helpers():
    assert C.dup_groups({"b": "1", "a": "1", "c": "2"}) == [["a", "b"], ["c"]]
    m1, m2 = np.zeros((2, 2), np.uint8), np.zeros((2, 2), np.uint8)
    m1[0, :] = 255
    m2[:, 0] = 255
    assert C.label_map([m1, m2]).tolist() == [[2, 1], [2, 0]]
    assert C.name_ok("CORN_Pro(SCs)_0001.png", "CORN_Pro(SCs)_") and not C.name_ok("CORN_Pro(SCs)_1.png", "CORN_Pro(SCs)_")


def test_registry_and_fetch_config():
    e = yaml.safe_load((REPO / "data_engine/registry/datasets/corn_pro_ccm_cells.yaml").read_text())
    a = e["adapter_args"]
    assert e["adapter"] == "custom" and e["source"]["download_group"] == "corn_pro"
    assert set(a["natives"].values()) == {lab["native"] for lab in e["labels"]}
    assert a["holdout_frac"] == 0 and e["split"]["use"] == ["train"]
    # training_hold lifted 2026-12-01 (user decision): the official test images are the reference set corn_pro_test, and
    # build_shards drops the training records that match it
    from data_engine.decontam.build_reference_hashes import TEST_SPLIT_SETS
    assert "training_hold" not in e and TEST_SPLIT_SETS["corn_pro_test"][:2] == ("images", "corn_pro_ccm_cells")
    assert a["mask_priority"] == ["labels_CNs", "labels_LCs"] and len(a["training_exclude"]) == 4
    assert sum(v["records"] for v in a["expected_counts"].values()) == 718
    manual = [r for r in e["source"]["download"] if r.get("filename") == "CORN-Pro.zip"]
    assert len(manual) == 1 and manual[0]["bytes"] == 111926325 and len(manual[0]["sha256"]) == 64
    fc = yaml.safe_load((REPO / "data_engine/fetch_config.yaml").read_text())["corn_pro"]["extract"]
    assert fc["manual_reviewed"] is True and "*test*" in fc["exclude"]
    from data_engine.download import _excluded
    assert _excluded("subsets_for_SCs_seg/test/images_SCs/CORN_Pro(SCs)_0449.png", fc["exclude"])
    assert not _excluded("subsets_for_SCs_seg/train/images_SCs/CORN_Pro(SCs)_0001.png", fc["exclude"])
