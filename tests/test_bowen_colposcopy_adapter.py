"""Bowen colposcopy adapter: class folders -> natives, participant groups, byte-identical duplicates dropped, cytology
text files ignored, layout and count guards, and the registry entry."""
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import bowen_colposcopy as m

ROOT = "Colposcopy_Data_In_Brief"
CLASS_DIRS = {"01_Normal": "Normal", "02_Abnormal": "Abnormal"}


def _jpg(path: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)).save(path, quality=90)


def make_raw(tmp: Path) -> Path:
    raw = tmp / "raw"
    seed = 0
    for cls, pids in (("01_Normal", ["buth_001", "buth_003"]), ("02_Abnormal", ["buth_002"])):
        for pid in pids:
            for name in ("p1.jpg", "po1.jpg", "p2b.jpg"):
                seed += 1
                _jpg(raw / ROOT / cls / pid / name, seed)
            (raw / ROOT / cls / pid / f"{pid}.txt").write_text("NILM" if cls == "01_Normal" else "LSIL")
    dup = raw / ROOT / "01_Normal" / "buth_001" / "p1(1).jpg"           # byte-identical copy of p1.jpg
    dup.write_bytes((raw / ROOT / "01_Normal" / "buth_001" / "p1.jpg").read_bytes())
    return raw


def entry(**args) -> dict:
    a = {"root": ROOT, "class_dirs": dict(CLASS_DIRS), "expected_counts": {"Normal": 7, "Abnormal": 3},
         "expected_participants": {"Normal": 2, "Abnormal": 1}}
    a.update(args)
    return {"id": "bowen_colposcopy", "adapter": "custom", "adapter_args": a,
            "source": {"download_group": "bowen_colposcopy"}, "split": {"official": "none", "use": ["train", "val"]},
            "labels": [{"native": "Normal"}, {"native": "Abnormal"}]}


def test_records_groups_and_duplicates(tmp_path):
    raw = make_raw(tmp_path)
    stats = Counter()
    recs = list(iter_dataset(entry(), raw, tmp_path / "w", stats, source="raw"))
    assert len(recs) == 9 and stats["skip:byte_identical_duplicate"] == 1
    assert Counter(r["labels"][0] for r in recs) == {"Normal": 6, "Abnormal": 3}
    assert {r["official_split"] for r in recs} == {"train"}
    assert {r["group"] for r in recs} == {"buth_001", "buth_002", "buth_003"}
    by_rel = {r["relpath"]: r for r in recs}
    assert f"{ROOT}/01_Normal/buth_001/p1.jpg" in by_rel and f"{ROOT}/01_Normal/buth_001/p1(1).jpg" not in by_rel
    assert by_rel[f"{ROOT}/02_Abnormal/buth_002/po1.jpg"]["group"] == "buth_002"
    assert all(r["size"] == [64, 48] for r in recs) and not any(r["relpath"].endswith(".txt") for r in recs)
    assert stats["participants:Normal"] == 2 and stats["participants:Abnormal"] == 1
    for r in recs:                                       # one side per participant
        assert r["split"] == Context(entry(), raw, raw, entry()["adapter_args"]).assign(r["group"])


@pytest.mark.parametrize("breakage", ["third_class", "both_classes", "odd_file", "odd_folder", "count", "participants"])
def test_guards(tmp_path, breakage):
    raw = make_raw(tmp_path)
    e = entry()
    if breakage == "third_class":
        (raw / ROOT / "03_Cancerous").mkdir()
    elif breakage == "both_classes":
        _jpg(raw / ROOT / "02_Abnormal" / "buth_001" / "p1.jpg", 99)
        e = entry(expected_counts={"Normal": 7, "Abnormal": 4}, expected_participants={"Normal": 2, "Abnormal": 2})
    elif breakage == "odd_file":
        (raw / ROOT / "01_Normal" / "buth_003" / "annotations.json").write_text("{}")
    elif breakage == "odd_folder":
        (raw / ROOT / "01_Normal" / "test").mkdir()
    elif breakage == "count":
        e = entry(expected_counts={"Normal": 2134, "Abnormal": 1222})
    elif breakage == "participants":
        e = entry(expected_participants={"Normal": 210, "Abnormal": 122})
    with pytest.raises(AdapterError):
        list(iter_dataset(e, raw, tmp_path / "w", Counter(), source="raw"))


def test_scan_reads_names_only(tmp_path):
    raw = make_raw(tmp_path)
    layout = m.scan(raw / ROOT, CLASS_DIRS)
    assert sorted(layout) == ["01_Normal", "02_Abnormal"]
    assert [p.name for p in layout["01_Normal"]["buth_001"]] == ["p1.jpg", "p2b.jpg", "po1.jpg", "p1(1).jpg"]
    assert m.keep_order(Path("p1(1).jpg")) > m.keep_order(Path("po4.jpg")) > m.keep_order(Path("p1.jpg"))


def test_registry_entry_agrees_with_the_module():
    from data_engine.registry.ledger import DATASETS
    e = yaml.safe_load((DATASETS / "bowen_colposcopy.yaml").read_text())
    a = e["adapter_args"]
    assert e["adapter"] == "custom" and e["source"]["download_group"] == "bowen_colposcopy"
    assert {lab["native"] for lab in e["labels"]} == set(a["class_dirs"].values()) == {"Normal", "Abnormal"}
    assert a["class_dirs"] == CLASS_DIRS and a["root"] == ROOT
    assert a["expected_counts"] == {"Normal": 2134, "Abnormal": 1222}
    assert a["expected_participants"] == {"Normal": 210, "Abnormal": 122}
    assert e["split"]["official"] == "none" and "train" in e["split"]["use"]
    assert [t["type"] for t in e["tasks"]] == ["ungrounded_classification"]
    assert "PROPOSED" not in str(a["status"])
