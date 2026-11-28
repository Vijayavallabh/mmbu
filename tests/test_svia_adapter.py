"""SVIA (svia_sperm_impurity): the Subset-A VOC adapter on a synthetic release (boxes, frame_step, the <path> check,
repeated annotations, detection_ok, video groups, layout drift), the registry entry, and the real release when it is on
disk."""
import copy
from collections import Counter
from pathlib import Path

import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset, raw_available
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "svia_sperm_impurity.yaml").read_text())
RAW = Path("/home/prachh/work/mmbu/raw/svia")
W, H = 64, 48


def _xml(name: str, objects, path: str | None = None, size=(W, H), difficult=()) -> str:
    objs = "".join(
        f"<object><name>{lab}</name><pose>Unspecified</pose><truncated>0</truncated>"
        f"<difficult>{1 if k in difficult else 0}</difficult><bndbox><xmin>{x0}</xmin><ymin>{y0}</ymin>"
        f"<xmax>{x1}</xmax><ymax>{y1}</ymax></bndbox></object>" for k, (lab, x0, y0, x1, y1) in enumerate(objects))
    return (f"<annotation><folder>{name[:6]}</folder><filename>{name}.xml</filename><path>{path or name + '.png'}</path>"
            f"<source><database>Unknown</database></source><size><width>{size[0]}</width><height>{size[1]}</height>"
            f"<depth>3</depth></size><segmented>0</segmented>{objs}</annotation>")


SPERM = [("S", 2 + 5 * k, 3, 6 + 5 * k, 9) for k in range(11)]
FRAMES = {   # name: (objects, xml <path> override, difficult indices)
    "S_0001_0001": ([("S", 4, 5, 14, 20), ("S", 30, 10, 38, 18), ("Impurity", 40, 30, 60, 46)], None, ()),
    "S_0001_0002": ([("S", 5, 5, 15, 20)], None, ()),
    "S_0001_0003": ([("S", 6, 6, 16, 21)], "S_0001_0004.png", ()),          # carries frame 4's boxes
    "S_0001_0004": ([("S", 6, 6, 16, 21)], None, ()),
    "S_0001_0005": ([("S", 4, 5, 14, 20), ("S", 30, 10, 38, 18), ("Impurity", 40, 30, 60, 46)], None, ()),   # = frame 1
    "S_0001_0006": ([("S", 1, 1, 9, 9)], None, ()),
    "S_0001_0007": (SPERM, None, ()),                                        # 11 sperm, no impurity
    "S_0002_0001": ([("S", 10, 10, 20, 20), ("S", 50, 2, 63, 12), ("S", 0, 40, 5, 48)], None, (2,)),
    "S_0002_0002": ([("S", 11, 10, 21, 20)], None, ()),
    "S_0002_0003": (SPERM + [("Impurity", 20, 20, 30, 40)], None, ()),       # 11 sperm and an impurity
}


def make_raw(tmp_path: Path) -> Path:
    raw = tmp_path / "raw" / "svia"
    root = raw / "Data Set"
    (root / "Subset-A").mkdir(parents=True)
    for name, (objs, path, diff) in FRAMES.items():
        (root / "Subset-A" / f"{name}.xml").write_text(_xml(name, objs, path, difficult=diff))
        d = root / "Frames from original videos" / name[:6]
        d.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (W, H), (120, 120, 120)).save(d / f"{name}.png")
    for sub in ("Subset-B/S_0001/S_0001_0001", "Subset-C", "original videos"):   # present, never read
        (root / sub).mkdir(parents=True, exist_ok=True)
    (root / "Subset-C" / "V0001-F0001-S0001.png").write_bytes(b"not an image")
    return raw


def _entry(**args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"frame_step": 2, **args})
    return e


def _run(raw: Path, entry: dict | None = None):
    st = Counter()
    recs = list(iter_dataset(entry or _entry(), raw, raw.parent / "work", st, source="raw"))
    return {Path(r["relpath"]).stem: r for r in recs}, st


def test_records_boxes_steps_and_groups(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw)
    # frame_step 2 keeps frames 1, 3, 5, 7: frame 3's XML names frame 4 and frame 5 repeats frame 1's boxes
    assert sorted(by) == ["S_0001_0001", "S_0001_0007", "S_0002_0001", "S_0002_0003"]
    assert st["skip:xml_path_names_other_frame"] == 1 and st["skip:repeated_annotation"] == 1
    assert st["skip:frame_step"] == 4 and st["skip_object:difficult"] == 1     # S_0001 frames 2, 4, 6 and S_0002 frame 2
    r = by["S_0001_0001"]
    assert r["relpath"] == "Data Set/Frames from original videos/S_0001/S_0001_0001.png"
    assert r["boxes"] == [[4.0, 5.0, 10.0, 15.0], [30.0, 10.0, 8.0, 8.0], [40.0, 30.0, 20.0, 16.0]]
    assert r["box_labels"] == ["S", "S", "Impurity"] and r["labels"] == ["Impurity", "S"]
    assert r["size"] == [W, H] and r["official_split"] == "train" and r["count"] is None
    assert r["group"] == "S_0001" and r["video"] == "S_0001" and r["frame"] == 1 and r["detection_ok"] is True
    assert by["S_0001_0007"]["detection_ok"] is False                      # 11 sperm, no impurity
    assert by["S_0002_0003"]["detection_ok"] is True                       # balanced on its one impurity
    assert by["S_0002_0001"]["box_labels"] == ["S", "S"]                   # the difficult object is skipped
    assert {r["group"] for r in by.values()} == {"S_0001", "S_0002"}
    assert len({r["split"] for r in by.values() if r["group"] == "S_0001"}) == 1


def test_frame_step_one_keeps_every_new_annotation(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw, _entry(frame_step=1))
    assert len(by) == 8 and "S_0001_0005" not in by and "S_0001_0003" not in by and "S_0001_0004" in by


@pytest.mark.parametrize("damage", ["missing_frame", "size", "name", "class", "xml_name", "step"])
def test_layout_drift_raises(tmp_path, damage):
    raw = make_raw(tmp_path)
    root = raw / "Data Set"
    kw = {}
    if damage == "missing_frame":
        (root / "Frames from original videos" / "S_0002" / "S_0002_0003.png").unlink()
    elif damage == "size":
        (root / "Subset-A" / "S_0002_0001.xml").write_text(_xml("S_0002_0001", [("S", 1, 1, 9, 9)], size=(W + 2, H)))
    elif damage == "name":
        (root / "Subset-A" / "S_0002_0001.xml").write_text(_xml("S_0002_0001", [("Sperm", 1, 1, 9, 9)]))
    elif damage == "class":
        kw["label_values"] = {"S": "sperm", "Impurity": "Impurity"}
    elif damage == "xml_name":
        (root / "Subset-A" / "notes.txt").write_text("x")
    else:
        kw["frame_step"] = 0
    with pytest.raises(AdapterError):
        _run(raw, _entry(**kw))


def test_no_usable_split_reads_nothing(tmp_path):
    e = _entry()
    e["split"]["use"] = ["val"]
    by, st = _run(tmp_path / "missing_raw", e)                      # the raw dir is never listed
    assert not by and st["skipped_split:train"] == 1


def test_registry_entry():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "svia"
    assert ENTRY["split"]["official"] == "none" and ENTRY["split"]["use"] == ["train"]
    assert ENTRY["split"]["group_key"] == "video_id" and a["status"].startswith("WRITTEN")
    assert a["label_values"] == {"S": "S", "Impurity": "Impurity"} == {lab["native"]: lab["native"] for lab in ENTRY["labels"]}
    assert a["root"] == "Data Set" and a["frame_step"] == 5 and a["detection_k"] == 10 and a["skip_difficult"] is True
    assert {t["type"] for t in ENTRY["tasks"]} == {"detection", "grounded_box"}


@pytest.mark.skipif(not raw_available(RAW) or not (RAW / "Data Set" / "Subset-A").is_dir(), reason="SVIA raw not on disk")
def test_real_release_counts():
    by, st = _run(RAW, ENTRY)
    assert len(by) == 763 and st["skip:frame_step"] == 2857
    assert st["skip:xml_path_names_other_frame"] == 1 and st["skip:repeated_annotation"] == 1
    assert "S_0068_0024" not in by and "S_0092_0071" not in by
    assert Counter(lab for r in by.values() for lab in r["box_labels"]) == {"S": 25412, "Impurity": 941}
    assert len({r["group"] for r in by.values()}) == 101
    assert Counter(r["split"] for r in by.values()) == {"train": 717, "holdout": 46}
    assert sum(r["detection_ok"] for r in by.values()) == 508
