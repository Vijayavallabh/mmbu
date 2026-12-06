import random
from collections import Counter

import numpy as np
import yaml
from PIL import Image

from data_engine.msv.build_msv import BANK, build_dataset_items, train_index
from eval.harness_replica.prompts import TaskKind, route_task
from tests.test_build_shards import _entry, _make_imagefolder
from tests.test_dedup import scan


def test_msv_items_holdout_only_balanced_with_label_sets(tmp_path):
    raw = tmp_path / "raw" / "toyset"
    _make_imagefolder(raw)
    entry = _entry({"split_from": "dir", "holdout_frac": 0.3}, [{"type": "ungrounded_classification"}],
                   ["class_a", "class_b", "class_c"])
    bank = yaml.safe_load(BANK.read_text())
    items, meta, stats = build_dataset_items(entry, raw, tmp_path / "msv", bank, random.Random(0), per_class=3)
    from data_engine.adapters.core import iter_dataset
    holdout = {r["group"] for r in iter_dataset(entry, raw) if r["split"] == "holdout"}
    assert items and all(i["group"] in holdout for i in items)
    assert max(Counter(i["answer"] for i in items).values()) <= 3
    for i in items:
        letters = [o.split(") ", 1)[1] for o in i["options"]]
        assert i["answer"] in letters and letters[-1] == "None of the above"
        assert i["question"].startswith("A synthetic scan of a phantom.") and "{" not in i["question"]
        assert route_task(i["task"]) == TaskKind.SINGLE and Image.open(i["image"]).format == "JPEG"
    assert meta and all("modality" in m["metadata_gt"] for m in meta)


def test_msv_drops_near_duplicates_of_training_images(tmp_path):
    raw = tmp_path / "raw" / "toyset"
    _make_imagefolder(raw)
    entry = _entry({"split_from": "dir", "holdout_frac": 0.3}, [{"type": "ungrounded_classification"}],
                   ["class_a", "class_b", "class_c"])
    from data_engine.adapters.core import iter_dataset
    hold = [r for r in iter_dataset(entry, raw) if r["split"] == "holdout"]
    train = [r for r in iter_dataset(entry, raw) if r["split"] == "train"]
    Image.open(train[0]["image"]).save(hold[0]["image"])            # a training image leaked into the holdout
    idx = train_index(entry, raw, tmp_path / "w")
    bank = yaml.safe_load(BANK.read_text())
    items, _, stats = build_dataset_items(entry, raw, tmp_path / "msv", bank, random.Random(0), per_class=50, train_idx=idx)
    assert stats["after_dedup"] == stats["holdout_records"] - 1
    assert all(hold[0]["group"] != i["group"] for i in items)


def test_msv_detection_and_mask_items(tmp_path):
    raw = tmp_path / "raw" / "toyset"
    (raw / "img").mkdir(parents=True)
    (raw / "msk").mkdir(parents=True)
    for i in range(20):
        scan(300 + i, size=(256, 192)).save(raw / "img" / f"s{i}.png")
        m = np.zeros((192, 256), np.uint8)
        m[20:60, 30:90] = 1
        m[100:150, 120:200] = 2
        Image.fromarray(m).save(raw / "msk" / f"s{i}.png")
    entry = _entry({"images_root": "img", "masks_root": "msk", "mask_values": {1: "liver", 2: "lesion_x"}, "min_area": 4,
                    "holdout_frac": 0.5}, [{"type": "detection"}, {"type": "grounded_mask"}], ["liver", "lesion_x"])
    entry["adapter"] = "image_mask"
    bank = yaml.safe_load(BANK.read_text())
    items, _, _ = build_dataset_items(entry, raw, tmp_path / "msv", bank, random.Random(1), per_class=5)
    det = [i for i in items if route_task(i["task"]) == TaskKind.DETECTION]
    seg = [i for i in items if route_task(i["task"]) == TaskKind.SEG_MULTI]
    assert det and all(i["gt_boxes"] in ([[30, 20, 60, 40]], [[120, 100, 80, 50]]) for i in det)
    # one outlined class, one label (organizer reply 2026-12-04), listed among the options: the class each record was
    # balanced on (every record holds both classes, equally frequent: the tie goes to the first name, lesion_x)
    assert seg and all(i["answer"] == "lesion x" and f") {i['answer']}" in " ".join(i["options"]) for i in seg)


def test_msv_max_per_group_caps_items_per_patient(tmp_path):
    raw = tmp_path / "raw" / "toyset"
    _make_imagefolder(raw)
    entry = _entry({"split_from": "dir", "holdout_frac": 1.0}, [{"type": "ungrounded_classification"}],
                   ["class_a", "class_b", "class_c"])
    bank = yaml.safe_load(BANK.read_text())
    free, _, _ = build_dataset_items(entry, raw, tmp_path / "a", bank, random.Random(0), per_class=50)
    capped, _, _ = build_dataset_items(entry, raw, tmp_path / "b", bank, random.Random(0), per_class=50, max_per_group=1)
    assert max(Counter(i["group"] for i in capped).values()) == 1
    assert len(capped) == len({i["group"] for i in free}) <= len(free)


def test_msv_skips_records_marked_not_msv_ok(tmp_path, monkeypatch):
    import data_engine.msv.build_msv as bm
    raw = tmp_path / "raw" / "toyset"
    _make_imagefolder(raw)
    entry = _entry({"split_from": "dir", "holdout_frac": 1.0}, [{"type": "ungrounded_classification"}],
                   ["class_a", "class_b", "class_c"])
    bank = yaml.safe_load(BANK.read_text())
    orig = bm.iter_dataset

    def marked(*a, **k):
        for r in orig(*a, **k):
            yield {**r, "msv_ok": "class_a" not in r["relpath"]}
    monkeypatch.setattr(bm, "iter_dataset", marked)
    items, _, stats = build_dataset_items(entry, raw, tmp_path / "msv", bank, random.Random(0), per_class=50)
    assert items and stats["msv_ok_excluded"] > 0
    assert "class_a" not in {i["answer"] for i in items}


def test_msv_ood_entries_use_every_record(tmp_path):
    raw = tmp_path / "raw" / "toyset"
    _make_imagefolder(raw)
    entry = _entry({"split_from": "dir", "holdout_frac": 0.0}, [{"type": "ungrounded_classification"}],
                   ["class_a", "class_b", "class_c"])
    bank = yaml.safe_load(BANK.read_text())
    none, _, _ = build_dataset_items(entry, raw, tmp_path / "a", bank, random.Random(0), per_class=50)
    assert not none                                   # no holdout records: an ID set gets nothing
    entry["role"] = "msv_ood"
    items, _, _ = build_dataset_items(entry, raw, tmp_path / "b", bank, random.Random(0), per_class=50)
    assert items and {i["msv_split"] for i in items} == {"ood"}


def test_msv_mask_items_outline_only_the_class_they_answer(tmp_path, monkeypatch):
    """A mask item outlines the one class it answers (organizer reply 2026-12-04: one label per mask item), never every
    class of its record: the drawn region of each item is exactly its answer's region (stored frame = raw frame here).
    Even records hold both classes (balanced on lesion_x, the rarer), odd records the liver only."""
    import data_engine.msv.build_msv as bm
    raw = tmp_path / "raw" / "toyset"
    (raw / "img").mkdir(parents=True)
    (raw / "msk").mkdir(parents=True)
    regions = {"liver": (slice(20, 60), slice(30, 90)), "lesion x": (slice(100, 150), slice(120, 200))}
    for i in range(24):
        scan(300 + i, size=(256, 192)).save(raw / "img" / f"s{i}.png")
        m = np.zeros((192, 256), np.uint8)
        m[regions["liver"]] = 1
        if i % 2 == 0:
            m[regions["lesion x"]] = 2
        Image.fromarray(m).save(raw / "msk" / f"s{i}.png")
    entry = _entry({"images_root": "img", "masks_root": "msk", "mask_values": {1: "liver", 2: "lesion_x"}, "min_area": 4,
                    "holdout_frac": 0.5}, [{"type": "grounded_mask"}], ["liver", "lesion_x"])
    entry["adapter"] = "image_mask"
    drawn, real = [], bm.draw_mask

    def spy(img, mask, style):
        drawn.append(np.asarray(mask, bool).copy())
        return real(img, mask, style)
    monkeypatch.setattr(bm, "draw_mask", spy)
    bank = yaml.safe_load(BANK.read_text())
    items, _, _ = build_dataset_items(entry, raw, tmp_path / "msv", bank, random.Random(1), per_class=5)
    seg = [i for i in items if route_task(i["task"]) == TaskKind.SEG_MULTI]
    assert {i["answer"] for i in seg} == {"liver", "lesion x"} and len(drawn) == len(seg)
    for item, mask in zip(seg, drawn):
        want = np.zeros((192, 256), bool)
        want[regions[item["answer"]]] = True
        assert np.array_equal(mask, want), item["answer"]
