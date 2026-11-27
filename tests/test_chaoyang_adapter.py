"""Chaoyang adapter (chaoyang_colon): train.json + train/ parsing, label ids, case groups from the file names (both part
separators), the test-part guard decided before train.json is opened, layout drift, the registry entry and fetch config,
and checks on the real extracted training part when it is on disk."""
import copy
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset, raw_available
from data_engine.adapters.custom import chaoyang as m
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "chaoyang_colon.yaml").read_text())
# file name -> label: no part, '_' and '-' part separators (case 538897 mixes both in the release)
FILES = {"353042_4-IMG005x014-1.JPG": 1, "353042_4-IMG008x014-0.JPG": 0, "353042_5-IMG001x002-3.JPG": 3,
         "543716-IMG016x017-2.JPG": 2, "538897-1-IMG003x014-1.JPG": 1, "538897_2-IMG010x010-0.JPG": 0}


def make_raw(tmp: Path, files: dict = FILES, extra_items=()) -> Path:
    raw = tmp / "raw"
    root = raw / m.ROOT
    (root / m.IMAGE_DIR).mkdir(parents=True)
    rng = np.random.default_rng(0)
    for name in files:
        Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(root / m.IMAGE_DIR / name, format="JPEG")
    items = [{"label": lab, "name": f"train/{name}"} for name, lab in files.items()] + list(extra_items)
    (root / m.LABEL_FILE).write_text(json.dumps(items))
    (root / "README.md").write_text("## Dataset\n")
    return raw


def _entry(**args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"expected_counts": {"train": {"0": 2, "1": 2, "2": 1, "3": 1}}, **args})
    return e


def _run(raw: Path, entry: dict | None = None):
    st = Counter()
    recs = list(iter_dataset(entry or _entry(), raw, raw.parent / "work", st, source="raw"))
    return {Path(r["relpath"]).name: r for r in recs}, st


def test_records_labels_and_case_groups(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw)
    assert sorted(by) == sorted(FILES)
    for name, lab in FILES.items():
        r = by[name]
        assert r["labels"] == [str(lab)] and r["official_split"] == "train" and r["size"] == [32, 32]
        assert r["relpath"] == f"{m.ROOT}/{m.IMAGE_DIR}/{name}"
    assert by["353042_4-IMG005x014-1.JPG"]["group"] == by["353042_5-IMG001x002-3.JPG"]["group"] == "353042"
    assert by["538897-1-IMG003x014-1.JPG"]["group"] == by["538897_2-IMG010x010-0.JPG"]["group"] == "538897"
    assert by["543716-IMG016x017-2.JPG"]["slide"] == "543716" and by["538897-1-IMG003x014-1.JPG"]["slide"] == "538897-1"
    assert len({by[n]["split"] for n in FILES if n.startswith("353042")}) == 1
    assert (st["cases"], st["slides"], st["records"]) == (3, 5, 6) and st["label:0"] == 2


def test_test_part_on_disk_raises_before_train_json_is_read(tmp_path):
    raw = make_raw(tmp_path)
    (raw / m.ROOT / m.LABEL_FILE).write_text("not json")                 # proves the guard comes first
    (raw / m.ROOT / "test").mkdir()
    with pytest.raises(AdapterError, match="official test material"):
        _run(raw)
    (raw / m.ROOT / "test").rmdir()
    (raw / m.ROOT / "test.json").write_text("[]")
    with pytest.raises(AdapterError, match="official test material"):
        _run(raw)


@pytest.mark.parametrize("damage, match", [
    ("suffix", "ends in"), ("missing_file", "missing on disk"), ("extra_file", "without a train.json entry"),
    ("bad_item", "unexpected item"), ("outside", "outside train/"), ("counts", "expected_counts"),
    ("label", "not in adapter_args.label_values"), ("name", "release pattern"), ("duplicate", "twice")])
def test_layout_drift_raises(tmp_path, damage, match):
    files, extra, entry = dict(FILES), [], _entry()
    if damage == "suffix":
        files["543716-IMG016x017-2.JPG"] = 3                             # the name says 2
        entry = _entry(expected_counts=None)
    elif damage == "bad_item":
        extra = [{"label": "1", "name": "train/x.JPG"}]
    elif damage == "outside":
        extra = [{"label": 1, "name": "test/353042_4-IMG005x015-1.JPG"}]
    elif damage == "counts":
        entry = _entry(expected_counts={"train": {"0": 2, "1": 2, "2": 1, "3": 2}})
    elif damage == "label":
        files["543716-IMG016x018-4.JPG"] = 4
        entry = _entry(expected_counts=None)
    elif damage == "name":
        files["IMG016x018-2.JPG"] = 2
        entry = _entry(expected_counts=None)
    elif damage == "duplicate":
        extra = [{"label": 0, "name": "train/353042_4-IMG008x014-0.JPG"}]
    raw = make_raw(tmp_path, files, extra)
    if damage == "missing_file":
        (raw / m.ROOT / m.IMAGE_DIR / "543716-IMG016x017-2.JPG").unlink()
    elif damage == "extra_file":
        (raw / m.ROOT / m.IMAGE_DIR / "543716-IMG016x017-2.JPG.part").write_bytes(b"x")
    with pytest.raises(AdapterError, match=match):
        _run(raw, entry)


def test_no_usable_split_reads_nothing(tmp_path):
    e = _entry()
    e["split"]["use"] = ["val"]
    by, st = _run(tmp_path / "missing_raw", e)                            # the raw dir is never listed
    assert not by and st["skipped_split:train"] == 1


def test_registry_entry_and_fetch_config():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "chaoyang"
    assert ENTRY["split"]["use"] == ["train"] and ENTRY["split"]["group_key"] == "case_id"
    assert {lab["native"] for lab in ENTRY["labels"]} == set(a["label_values"].values()) == {"0", "1", "2", "3"}
    assert [lab["target"] for lab in ENTRY["labels"]] == ["normal", "serrated", "adenocarcinoma", "adenoma"]
    assert a["expected_counts"]["train"] == {"0": 1111, "1": 842, "2": 1404, "3": 664}
    assert a["root"] == m.ROOT and a["status"].startswith("WRITTEN 2026-11-27") and "training_hold" not in ENTRY
    cfg = _extract_cfg("chaoyang")
    assert cfg["manual_reviewed"] is True
    for name in ("chaoyang-data/test/353042_4-IMG005x014-1.JPG", "chaoyang-data/test.json"):
        assert _excluded(name, cfg["exclude"]), name
    for name in ("chaoyang-data/train/353042_4-IMG005x014-1.JPG", "chaoyang-data/train.json", "chaoyang-data/README.md"):
        assert not _excluded(name, cfg["exclude"]), name


# ---- the real extracted training part -------------------------------------------------------------------------------
RAW = raw_dir(ENTRY)


@pytest.mark.skipif(not raw_available(RAW) or not (RAW / m.ROOT / m.LABEL_FILE).is_file(), reason="Chaoyang raw not on disk")
def test_real_release():
    root = RAW / m.ROOT
    assert not (root / "test").exists() and not (root / "test.json").exists()
    labels = m.read_labels(root / m.LABEL_FILE)
    m.check_expected(labels, ENTRY["adapter_args"]["expected_counts"]["train"])
    assert {p.name for p in (root / m.IMAGE_DIR).iterdir()} == set(labels)
    names = {n: m.NAME.match(n) for n in labels}
    assert all(names.values()) and all(int(x["label"]) == labels[n] for n, x in names.items())
    assert len({x["case"] for x in names.values()}) == 68 and len({x["slide"] for x in names.values()}) == 102
    readme = (root / "README.md").read_text()
    assert "1111 normal, 842 serrated, 1404 adenocarcinoma, 664 adenoma" in readme       # the counts that fix the ids
