"""dental_opg_xray_conditions adapter on synthetic files: class numbers only by equal image sets, guards, boxes, fetch rules."""
import copy
import json

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import dental_opg_xray_conditions as D
from data_engine.download import _excluded, _extract_cfg
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "dental_opg_xray_conditions.yaml").read_text())
BOX = [0.5, 0.5, 0.2, 0.4]


def test_class_names_needs_exactly_equal_sets():
    boxes = {1: [("0", BOX)], 2: [("1", BOX)], 3: [("0", BOX), ("1", BOX), ("1", BOX)], 5: [("0", BOX)]}
    folders = {"Caries": [1, 3, 5, 99], "Infection": [2, 3]}              # 99: not among the usable images
    assert D.class_names(boxes, folders) == {"0": "Caries", "1": "Infection"}
    with pytest.raises(AdapterError):
        D.class_names(boxes, {"Caries": [1, 3], "Infection": [2, 3]})      # one image differs
    with pytest.raises(AdapterError):
        D.class_names(boxes, {**folders, "Fractured Teeth": [5]})          # a folder without a class number


@pytest.fixture
def release(tmp_path, monkeypatch):
    root = tmp_path / "raw" / ENTRY["adapter_args"]["root"]
    root.mkdir(parents=True)
    lines = {1: ["0 0.5 0.5 0.2 0.4"], 2: ["1 0.1 0.5 0.4 0.4"], 3: ["0 0.5 0.5 0.2 0.4", "1 0.5 0.5 0.1 0.1"], 24: ["1 0.5 0.5 0.1 0.1"]}
    for n, ls in lines.items():
        a = np.random.default_rng(n).integers(0, 255, (10, 20), dtype=np.uint8)
        Image.fromarray(a).resize((200, 100), Image.BICUBIC).save(root / f"{n}.jpg")
        (root / f"{n}.txt").write_text("\n".join(ls) + "\n")
    (root / "178.jpg").write_bytes((root / "1.jpg").read_bytes())
    (tmp_path / "f.json").write_text(json.dumps({"training_numbers": {"Caries": [1, 3], "Infection": [2, 3]}}))
    monkeypatch.setattr(D, "DATA_ENGINE", tmp_path)
    e = copy.deepcopy(ENTRY)
    e["adapter_args"]["class_folders"] = "f.json"
    e["adapter_args"]["extra_links"] = []
    return e, tmp_path / "raw", root


def test_records(release):
    entry, raw, _ = release
    recs = {r["relpath"].rsplit("/", 1)[1]: r for r in iter_dataset(entry, raw, source="raw")}
    assert set(recs) == {"1.jpg", "2.jpg", "3.jpg"}                         # 24 dropped, 178 has no box file
    assert recs["1.jpg"]["boxes"][0] == pytest.approx([80, 30, 40, 40])
    assert recs["2.jpg"]["boxes"][0] == pytest.approx([0, 30, 60, 40])      # clipped at the left edge
    assert recs["3.jpg"]["box_labels"] == ["Caries", "Infection"]


def test_two_classes_on_one_place_and_a_conflicting_copy_are_left_out(release):
    entry, raw, root = release
    (root / "3.txt").write_text("0 0.5 0.5 0.2 0.4\n1 0.5 0.5 0.2 0.4\n1 0.2 0.2 0.1 0.1\n")
    recs = {r["relpath"].rsplit("/", 1)[1]: r for r in iter_dataset(entry, raw, source="raw")}
    assert recs["3.jpg"]["box_labels"] == ["Infection"]
    Image.open(root / "1.jpg").save(root / "2.jpg", quality=70)             # one radiograph, two readings
    (raw / "_derived" / "near_dup_pairs.json").unlink()                      # the pair cache is keyed by the file names
    assert [r["relpath"].rsplit("/", 1)[1] for r in iter_dataset(entry, raw, source="raw")] == ["3.jpg"]


def test_extra_links_join_and_drop(release):
    entry, raw, root = release
    (root / "3.txt").write_text("0 0.5 0.5 0.2 0.4\n")
    (raw.parent / "f.json").write_text(json.dumps({"training_numbers": {"Caries": [1, 3], "Infection": [2]}}))
    entry["adapter_args"]["extra_links"] = [[1, 3]]                          # same classes: one group
    recs = list(iter_dataset(entry, raw, source="raw"))
    assert len(recs) == 3 and len({r["group"] for r in recs}) == 2
    entry["adapter_args"]["extra_links"] = [[1, 2]]                          # different classes: both left out
    assert [r["relpath"].rsplit("/", 1)[1] for r in iter_dataset(entry, raw, source="raw")] == ["3.jpg"]
    entry["adapter_args"]["extra_links"] = [[1, 99]]
    with pytest.raises(AdapterError):
        list(iter_dataset(entry, raw, source="raw"))


def test_validation_or_test_number_on_disk_raises(release):
    entry, raw, root = release
    (root / "15.txt").write_text("")
    with pytest.raises(AdapterError):
        list(iter_dataset(entry, raw, source="raw"))


def test_fetch_rules_skip_every_validation_and_test_number():
    ex, base = _extract_cfg("dental_opg_xray_conditions")["exclude"], ENTRY["adapter_args"]["root"]
    held = [n for v in ENTRY["adapter_args"]["exclude_numbers"].values() for n in v]
    assert len(held) == 46
    assert all(_excluded(f"{base}/{n}.{s}", ex) for n in held for s in ("jpg", "txt"))
    assert not any(_excluded(f"{base}/{n}.jpg", ex) for n in range(1, 262) if n not in held)
    assert _excluded(base.replace("Original Dataset", "Augmented Dataset/train/images/1_jpg.rf.x.jpg"), ex)
