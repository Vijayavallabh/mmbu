import json
from collections import Counter

import numpy as np
from PIL import Image

from data_engine.build_shards import MixConfig, build_dataset, plan_dataset
from data_engine.decontam.hashing import hash_image
from data_engine.decontam.index import Deduper, RefIndex
from data_engine.harness_view import ViewConfig
from tests.test_dedup import scan

PLAIN = ViewConfig(native_prob=0.0, pad_prob=0.5, pre_resize_prob=0.5, jpeg_prob=0.8)


def _entry(adapter_args, tasks, labels):
    return {"id": "toyset", "name": "Toy Set", "mmbu_source_risk": "possible_source",
            "license": {"tier": "A", "terms": "CC BY 4.0"},
            "labels": [{"native": l, "target": l.replace("_", " "), "provenance": "README"} for l in labels],
            "split": {"use": ["train", "val"], "group_key": "image"}, "tasks": tasks,
            "question": {"options_name": "finding", "context": "A synthetic scan of a phantom"},
            "metadata": {"medical_domain": ["radiology"], "modality": "ct", "submodality": "conventional ct",
                         "specimen": "none", "body_part": "abdomen", "stain": None, "provenance": "test"},
            "adapter": "imagefolder", "adapter_args": adapter_args}


def _make_imagefolder(root):
    sizes = {"class_a": 30, "class_b": 5, "class_c": 2}
    k = 0
    for split in ("train", "test"):
        for cls, n in sizes.items():
            for i in range(n if split == "train" else 2):
                p = root / split / cls / f"{cls}_{i}.png"
                p.parent.mkdir(parents=True, exist_ok=True)
                if split == "test":
                    p.write_bytes(b"never read")
                else:
                    scan(k, size=(160, 120), family=k % 3).save(p)
                k += 1
    return sizes


def test_class_balance_holdout_dedup_and_manifest(tmp_path):
    raw = tmp_path / "raw" / "toyset"
    _make_imagefolder(raw)
    entry = _entry({"split_from": "dir", "holdout_frac": 0.2}, [{"type": "ungrounded_classification"}],
                   ["class_a", "class_b", "class_c"])
    hit_img = Image.open(raw / "train" / "class_a" / "class_a_3.png")
    index = RefIndex.from_rows([("bench", "r0", v, p, d, lh) for v, p, d, lh in hash_image(hit_img, reference=True)])
    cfg = MixConfig(per_class={"ungrounded_classification": 10}, max_repeats=3, metadata_frac=0.15, workers=1, shard_size=7)
    m = build_dataset(entry, raw, tmp_path / "out", cfg, Deduper(index), PLAIN)

    shard_dir = tmp_path / "out" / "shards" / "toyset"
    rows = [json.loads(l) for p in sorted(shard_dir.glob("part-*.jsonl")) for l in p.read_text().splitlines()]
    assert len(rows) == m["samples"] and len(list(shard_dir.glob("part-*.jsonl"))) == -(-len(rows) // 7)
    assert m["adapter_stats"]["skipped_split:test"] == 6
    cls = Counter(r["source"]["relpath"].split("/")[1] for r in rows if r["task"] == "ungrounded_classification")
    assert cls["class_a"] == 10 and cls["class_b"] <= 10 and cls["class_c"] <= 6 and cls["class_c"] >= 1
    assert all(r["source"]["relpath"] != "train/class_a/class_a_3.png" for r in rows)             # dedup hit dropped
    assert m["dedup"]["groups_dropped"] == 1
    dd = Deduper(index)
    dd.stats["records_in"] = 1000                                                                   # earlier dataset
    m2 = build_dataset(entry, raw, tmp_path / "out2", cfg, dd, PLAIN)
    assert m2["dedup"]["records_in"] == m["dedup"]["records_in"] and m2["dedup"]["groups_dropped"] == 1
    n_un = sum(r["task"] == "ungrounded_classification" for r in rows)
    assert sum(r["task"] == "metadata" for r in rows) == round(0.15 * n_un)
    per_image = Counter((r["task"], r["source"]["relpath"]) for r in rows)
    assert max(per_image.values()) <= 3                                                             # repeat cap
    from data_engine.adapters.core import iter_dataset
    holdout = {r["relpath"] for r in iter_dataset(entry, raw) if r["split"] == "holdout"}
    assert holdout and not holdout & {r["source"]["relpath"] for r in rows}                       # MSV holdout never trained
    assert all(r["mmbu_source_risk"] == "possible_source" for r in rows)
    assert all((tmp_path / "out" / "processed" / "toyset").exists() and r["images"][0].startswith(str(tmp_path)) for r in rows)


def test_counting_capped_and_grounded_tasks(tmp_path):
    raw = tmp_path / "raw" / "toyset"
    (raw / "img").mkdir(parents=True)
    (raw / "msk").mkdir(parents=True)
    for i in range(12):
        scan(100 + i, size=(128, 96)).save(raw / "img" / f"s{i}.png")
        m = np.zeros((96, 128), np.uint8)
        m[10:30, 10:40] = 1
        m[50:80, 60:100] = 2 if i % 2 else 1
        Image.fromarray(m).save(raw / "msk" / f"s{i}.png")
    entry = _entry({"images_root": "img", "masks_root": "msk", "mask_values": {1: "liver", 2: "lesion_x"}, "min_area": 4,
                    "holdout_frac": 0.0},
                   [{"type": "grounded_mask"}, {"type": "detection"}, {"type": "grounded_box"},
                    {"type": "counting", "objects": "regions", "singular": "region"}], ["liver", "lesion_x"])
    entry["adapter"] = "image_mask"
    cfg = MixConfig(per_class={"grounded_mask": 20, "detection": 20, "grounded_box": 20, "counting": 50}, workers=1)
    m = build_dataset(entry, raw, tmp_path / "out", cfg, None, PLAIN)
    perception = sum(n for k, n in m["by_task"].items() if k != "metadata")
    assert m["by_task"].get("counting", 0) <= 0.02 * perception + 1
    assert {"grounded_mask", "detection", "grounded_box"} <= set(m["by_task"]) and not m["render_errors"]
    # every mask row outlines one class and answers its one label (organizer reply 2026-12-04), and that class is the
    # one the row was balanced on: the plan replayed as build_dataset makes it (class_key on the outlined class)
    import random

    from data_engine.adapters.core import iter_dataset
    from eval.harness_replica.parsers import extract_json, extract_tags, strip_think
    recs = [r for r in iter_dataset(entry, raw, tmp_path / "out" / "work" / "toyset") if r["split"] == "train"]
    plan = plan_dataset(entry, recs, cfg, random.Random(f"{cfg.seed}:{entry['id']}"))
    want = Counter(spec["target"].replace("_", " ") for _, kind, spec in plan if kind == "grounded_mask")
    rows = [json.loads(l) for p in sorted((tmp_path / "out" / "shards" / "toyset").glob("part-*.jsonl"))
            for l in p.read_text().splitlines()]

    def answer(r):
        body, c = strip_think(r["messages"][-1]["content"]), r["container"]
        return extract_tags(body).answer if c == "tags" else (
            extract_json(body).answer if c.startswith("json:") else body.rsplit("Answer:", 1)[1].strip())
    got = Counter(answer(r) for r in rows if r["task"] == "grounded_mask")
    assert got == want and set(got) == {"liver", "lesion x"}


def test_plan_is_deterministic():
    entry = _entry({}, [{"type": "ungrounded_classification"}], ["a", "b"])
    recs = [{"labels": ["a"]}] * 5 + [{"labels": ["b"]}] * 2
    import random
    cfg = MixConfig(per_class={"ungrounded_classification": 4})
    assert plan_dataset(entry, recs, cfg, random.Random(1)) == plan_dataset(entry, recs, cfg, random.Random(1))


def test_dataset_scale_lowers_quota():
    import random
    entry = _entry({}, [{"type": "ungrounded_classification"}], ["a", "b"])
    recs = [{"labels": ["a"]}] * 50 + [{"labels": ["b"]}] * 50
    full = plan_dataset(entry, recs, MixConfig(per_class={"ungrounded_classification": 40}, metadata_frac=0), random.Random(0))
    low = plan_dataset(entry, recs, MixConfig(per_class={"ungrounded_classification": 40}, metadata_frac=0,
                                              dataset_scale={"toyset": 0.25}), random.Random(0))
    assert len(full) == 80 and len(low) == 20


def test_prepare_data_refuses_partially_decontaminated_shards(tmp_path):
    import pytest
    from data_engine.build_shards import required_reference_sets
    from train.prepare_data import prepare
    img = tmp_path / "a.png"
    Image.new("RGB", (8, 8)).save(img)
    d = tmp_path / "shards" / "toyset"
    d.mkdir(parents=True)
    row = {"messages": [{"role": "user", "content": "q"}], "images": [str(img)], "task": "metadata", "dataset_id": "toyset"}
    (d / "part-00000.jsonl").write_text(json.dumps(row) + "\n")
    need = sorted(required_reference_sets())
    (d / "manifest.json").write_text(json.dumps({"reference_sets": need[:-1]}))
    with pytest.raises(SystemExit):
        prepare([d], tmp_path / "out.jsonl")
    assert prepare([d], tmp_path / "out.jsonl", allow_partial_refs=True)["_rows"] == 1
    (d / "manifest.json").write_text(json.dumps({"reference_sets": need}))
    assert prepare([d], tmp_path / "out.jsonl")["_rows"] == 1


def test_multilabel_records_balance_on_rarest_label():
    import random
    entry = _entry({}, [{"type": "grounded_box"}], ["liver", "spleen", "kidney", "pancreas"])
    recs = []
    for i in range(200):                       # many label combinations; pancreas is rare
        labs = ["liver", "spleen"] + (["kidney"] if i % 2 else []) + (["pancreas"] if i % 25 == 0 else [])
        recs.append({"labels": labs, "box_labels": labs, "boxes": [[0, 0, 5, 5]] * len(labs)})
    plan = plan_dataset(entry, recs, MixConfig(per_class={"grounded_box": 20}, metadata_frac=0), random.Random(0))
    targets = Counter(spec["target"] for _, _, spec in plan)
    assert len(plan) <= 4 * 20                                                  # quota per label, not per combination
    assert targets["pancreas"] == min(20, 8 * 3) and set(targets) <= {"liver", "spleen", "kidney", "pancreas"}
    assert all(spec["target"] in recs[i]["box_labels"] for i, _, spec in plan)  # rendered for the sampled class


def test_msv_ood_entries_never_enter_training(tmp_path):
    import pytest
    from data_engine.build_shards import MixConfig, build_dataset
    with pytest.raises(SystemExit, match="evaluation-only"):
        build_dataset({"id": "ood_x", "name": "OOD X", "role": "msv_ood"}, tmp_path, tmp_path, MixConfig())


def test_validate_rejects_unknown_role():
    from data_engine.registry.validate import ROLES
    assert ROLES == {"train", "msv_ood"}


def test_detection_ok_false_keeps_record_box_grounded_only():
    from data_engine.build_shards import eligible
    rec = {"boxes": [[1, 2, 3, 4]], "box_labels": ["tumor"], "detection_ok": False}
    assert eligible(rec, "grounded_box") and not eligible(rec, "detection")
    assert eligible({"boxes": [[1, 2, 3, 4]], "box_labels": ["tumor"]}, "detection")


def test_official_val_records_never_trained_by_default(tmp_path):
    raw = tmp_path / "raw" / "toyset"
    _make_imagefolder(raw)
    for i in range(6):                                    # an official validation split next to train/test
        p = raw / "val" / "class_b" / f"class_b_val_{i}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        scan(100 + i, size=(160, 120), family=1).save(p)
    entry = _entry({"split_from": "dir", "holdout_frac": 0.0}, [{"type": "ungrounded_classification"}],
                   ["class_a", "class_b", "class_c"])
    cfg = MixConfig(per_class={"ungrounded_classification": 50}, max_repeats=1, metadata_frac=0.0, workers=1)
    m = build_dataset(entry, raw, tmp_path / "out", cfg, None, PLAIN)
    rows = [json.loads(l) for p in sorted((tmp_path / "out" / "shards" / "toyset").glob("part-*.jsonl"))
            for l in p.read_text().splitlines()]
    assert rows and not any(r["source"]["relpath"].startswith("val/") for r in rows)
    assert m["adapter_stats"]["official_split_excluded"] == 6
    cfg2 = MixConfig(per_class={"ungrounded_classification": 50}, max_repeats=1, metadata_frac=0.0, workers=1,
                     train_official_splits=["train", "val"])
    build_dataset(entry, raw, tmp_path / "out2", cfg2, None, PLAIN)
    rows2 = [json.loads(l) for p in sorted((tmp_path / "out2" / "shards" / "toyset").glob("part-*.jsonl"))
             for l in p.read_text().splitlines()]
    assert sum(r["source"]["relpath"].startswith("val/") for r in rows2) == 6


def test_mixture_meta_style_weights_reach_the_shards(tmp_path):
    """MixConfig.meta_style_weights (mixture YAML) -> plan -> render -> tasks.build.metadata: official format only."""
    raw = tmp_path / "raw" / "toyset"
    _make_imagefolder(raw)
    entry = _entry({"split_from": "dir", "holdout_frac": 0.2}, [{"type": "ungrounded_classification"}],
                   ["class_a", "class_b", "class_c"])
    y = tmp_path / "mix.yaml"
    y.write_text("per_class: {ungrounded_classification: 10}\nmetadata_frac: 1.0\nworkers: 1\n"
                 "meta_style_weights: [1.0, 0, 0, 0]\n")
    cfg = MixConfig.load(y)
    assert cfg.meta_style_weights == [1.0, 0.0, 0.0, 0.0]
    m = build_dataset(entry, raw, tmp_path / "out", cfg, None, PLAIN)
    rows = [json.loads(l) for p in sorted((tmp_path / "out" / "shards" / "toyset").glob("part-*.jsonl"))
            for l in p.read_text().splitlines()]
    meta = [r for r in rows if r["task"] == "metadata"]
    assert len(meta) >= 10 and {r["container"] for r in meta} == {"json:metadata_official"}
    assert m["containers"]["json:metadata_official"] == len(meta)
    default = build_dataset(entry, raw, tmp_path / "out2", MixConfig(per_class={"ungrounded_classification": 10},
                                                                       metadata_frac=1.0, workers=1), None, PLAIN)
    assert {c for c in default["containers"] if "metadata" in c} - {"json:metadata_official"}   # default: other styles too
    perception = lambda d: sorted((r["source"]["relpath"], r["messages"][-1]["content"]) for r in (
        json.loads(l) for p in sorted((tmp_path / d / "shards" / "toyset").glob("part-*.jsonl"))
        for l in p.read_text().splitlines()) if r["task"] != "metadata")
    assert perception("out") == perception("out2")        # only the metadata rows change
