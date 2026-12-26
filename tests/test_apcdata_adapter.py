"""apcdata adapter on synthetic files (no real data)."""
from collections import Counter

import pytest
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.build_shards import eligible
from data_engine.registry.ledger import load_entries

NAMES = "NILM\nASCUS\nASCH\nLSIL\nHSIL\nSCC\n"
FILES = {"0001-ASC-US-C314-19--1-_jpg.rf.aa": "0 0.5 0.5 0.2 0.2\n1 0.05 0.5 0.2 0.1\n",
         "0002-ASCUS-C-0314-19--2-_jpg.rf.bb": "2 0.5 0.5 0.1 0.1\n",
         "0003-L-SIL-K29728-19--2-_jpg.rf.cc": "3 0.5 0.5 0.1 0.1\n",
         "0004-L-SIL-K329728-19--1-_jpg.rf.dd": "4 0.5 0.5 0.1 0.1\n",
         "0005-Carcinoma-Escamoso-C-345-21--1-_jpg.rf.ee": "5 0.5 0.5 0.1 0.1\n",
         "0028-Image_258_jpg.rf.ff": "0 0.5 0.5 0.1 0.1\n"}


def build(tmp_path, names=NAMES, files=FILES):
    entry = load_entries()["apcdata_bethesda"]
    y = tmp_path / entry["adapter_args"]["root"] / "APCData_YOLO"
    (y / "images").mkdir(parents=True)
    (y / "labels").mkdir()
    (y / "classes.txt").write_text(names)
    for stem, text in files.items():
        Image.new("RGB", (200, 100)).save(y / "images" / f"{stem}.jpg")
        (y / "labels" / f"{stem}.txt").write_text(text)
    return entry


def run(entry, raw):
    stats = Counter()
    return list(iter_dataset(entry, raw, None, stats, source="raw")), stats


def test_records_groups_and_boxes(tmp_path):
    recs, stats = run(build(tmp_path), tmp_path)
    assert len(recs) == 5 and stats["skip:no_study_number"] == 1 and not stats["invalid_records"]
    assert [r["group"] for r in recs] == ["314", "314", "29728", "29728", "345"]
    assert recs[0]["box_labels"] == ["NILM", "ASCUS"]
    assert recs[0]["boxes"][0] == pytest.approx([80, 40, 40, 20])
    assert recs[0]["boxes"][1] == pytest.approx([0, 45, 30, 10])           # clipped at the image border
    assert [r["box_labels"][0] for r in recs[1:]] == ["ASCH", "LSIL", "HSIL", "SCC"]


def test_boxes_only_for_grounded_questions(tmp_path):
    entry = build(tmp_path)
    recs, _ = run(entry, tmp_path)
    assert [t["type"] for t in entry["tasks"]] == ["grounded_box"]
    assert all(r["detection_ok"] is False and r["count"] is None and r["labels"] == [] for r in recs)
    assert all(eligible(r, "grounded_box") for r in recs)
    assert not any(eligible(r, k) for r in recs for k in ("detection", "counting", "ungrounded_classification"))


def test_class_order_must_match(tmp_path):
    with pytest.raises(AdapterError, match="classes.txt"):
        run(build(tmp_path, names="ASCUS\nNILM\nASCH\nLSIL\nHSIL\nSCC\n"), tmp_path)


def test_unknown_name_raises(tmp_path):
    with pytest.raises(AdapterError, match="did not match"):
        run(build(tmp_path, files={"0099-Image_1_jpg.rf.aa": "0 0.5 0.5 0.1 0.1\n"}), tmp_path)
