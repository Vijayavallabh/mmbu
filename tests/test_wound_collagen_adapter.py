"""Wound-healing collagen SHG adapter (wound_collagen_shg_timepoint, msv_ood): metadata/folder/fold guards, labels from
class_name, animal groups, the scale-bar flag, and the registry entry."""
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import wound_collagen as m

ROOT = "Wound_Healing_Collagen_Dataset/SHG_dataset"
LV = {"0day": "Day 0", "3day": "Day 3", "7day": "Day 7", "10day": "Day 10"}
PLAN = {"0day": {1: 2}, "3day": {1: 1, 2: 2}, "7day": {1: 1}, "10day": {3: 1}}       # class -> {mouse: images}


def make_raw(tmp: Path, bar_on=("0day/mice1/0day_mice1_image1.png",), extra_row=None, skip_fold=None) -> Path:
    raw = tmp / "raw"
    base = raw / ROOT
    rows = ["class_name,animal_id,image_name,relative_path,data_batch"]
    folds = {k: [] for k in range(1, 3)}
    k = 0
    for c, mice in PLAN.items():
        for n, cnt in mice.items():
            for i in range(1, cnt + 1):
                rel = f"{c}/mice{n}/{c}_mice{n}_image{i}.png"
                a = np.zeros((64, 64, 3), np.uint8)
                a[..., 1] = np.random.default_rng(k).integers(0, 255, (64, 64))
                if rel in bar_on:
                    a[50:53, 30:60] = (173, 216, 230)                         # light-blue bar
                (base / "SHG_images" / rel).parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(a).save(base / "SHG_images" / rel)
                rows.append(f"{c},{c}_mice{n},{c}_mice{n}_image{i}.png,{rel},batch1")
                if rel != skip_fold:
                    folds[1 + (n % 2)].append(f"{rel} {list(LV).index(c)}")
                k += 1
    if extra_row:
        rows.append(extra_row)
    (base / "SHG_image_metadata.csv").write_text("\n".join(rows) + "\n")
    fd = base / "SHG_animal_level_cross_validation_splits"
    fd.mkdir(parents=True, exist_ok=True)
    for f, lines in folds.items():
        (fd / f"fold{f}_test.txt").write_text("\n".join(lines) + "\n")
        (fd / f"fold{f}_train.txt").write_text("\n".join(l for g, ls in folds.items() if g != f for l in ls) + "\n")
    return raw


def entry(**args) -> dict:
    a = {"root": ROOT, "table": "SHG_image_metadata.csv", "images": "SHG_images",
         "folds": "SHG_animal_level_cross_validation_splits", "label_values": LV,
         "expected_counts": {"0day": 2, "3day": 3, "7day": 1, "10day": 1}, "expected_animals": 5,
         "group_from": r"re:/(?P<g>\d+day_mice\d+)_image\d+\.png$", "scale_bar_min_px": 50}
    a.update(args)
    return {"id": "wound_collagen_shg_timepoint", "role": "msv_ood", "adapter": "custom", "adapter_args": a,
            "source": {"download_group": "wound_collagen"}, "split": {"official": "none", "use": ["train"]},
            "labels": [{"native": v} for v in LV.values()]}


def test_records(tmp_path):
    raw = make_raw(tmp_path)
    st = Counter()
    recs = list(iter_dataset(entry(), raw, tmp_path / "w", st, source="raw"))
    assert len(recs) == 7 and {r["official_split"] for r in recs} == {"train"}
    assert Counter(r["labels"][0] for r in recs) == {"Day 0": 2, "Day 3": 3, "Day 7": 1, "Day 10": 1}
    by = {Path(r["relpath"]).name: r for r in recs}
    assert by["3day_mice2_image2.png"]["group"] == "3day_mice2" and by["3day_mice2_image2.png"]["size"] == [64, 64]
    assert by["0day_mice1_image1.png"]["scale_bar"] is True and st["scale_bar:True"] == 1
    assert st["fold_class_id:0day=0"] == 1 and st["fold_class_id:10day=3"] == 1


@pytest.mark.parametrize("breakage", ["bad_row", "count", "orphan_png", "fold_gap", "label"])
def test_guards(tmp_path, breakage):
    e = entry()
    if breakage == "bad_row":
        raw = make_raw(tmp_path, extra_row="3day,7day_mice1,3day_mice1_image9.png,3day/mice1/3day_mice1_image9.png,batch1")
    elif breakage == "fold_gap":
        raw = make_raw(tmp_path, skip_fold="7day/mice1/7day_mice1_image1.png")
    else:
        raw = make_raw(tmp_path)
    if breakage == "count":
        e = entry(expected_counts={"0day": 3, "3day": 3, "7day": 1, "10day": 1})
    elif breakage == "orphan_png":
        Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(raw / ROOT / "SHG_images/7day/mice1/7day_mice1_image7.png")
    elif breakage == "label":
        e = entry(label_values={"0day": "Day 0", "3day": "Day 3", "7day": "Day 7"})
    with pytest.raises(AdapterError):
        list(iter_dataset(e, raw, tmp_path / "w", Counter(), source="raw"))


def test_registry_entry_agrees_with_the_module():
    from data_engine.registry.ledger import DATASETS
    e = yaml.safe_load((DATASETS / "wound_collagen_shg_timepoint.yaml").read_text())
    a = e["adapter_args"]
    assert e["role"] == "msv_ood" and e["adapter"] == "custom" and e["source"]["download_group"] == "wound_collagen"
    assert set(a["label_values"].values()) == {lab["native"] for lab in e["labels"]}
    assert a["expected_counts"] == {"0day": 21, "3day": 67, "7day": 63, "10day": 37} and a["expected_animals"] == 38
    assert e["split"]["official"] == "none" and [t["type"] for t in e["tasks"]] == ["ungrounded_classification"]
    assert e["metadata"]["specimen"] == "mus musculus" and "holdout_frac" not in a
    ctx = Context(e, Path("/x"), Path("/x"), a)
    assert ctx.group(f"{a['root']}/SHG_images/10day/mice9/10day_mice9_image1.png") == "10day_mice9"
    assert m.HEADER == ["class_name", "animal_id", "image_name", "relative_path", "data_batch"]
