"""KEH adapter (keh_glaucoma): class folders -> labels, the layout checks (folders, names, counts, size, split-folder
guard), the registry entry and the fetch_config rules, on a synthetic release; a real-data check when the extracted
release is on disk."""
import copy
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset, raw_available
from data_engine.adapters.custom import keh as m
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.registry.ledger import DATASETS

E = yaml.safe_load((DATASETS / "keh_glaucoma.yaml").read_text())
COUNTS = {"normal_control": 3, "early_glaucoma": 1, "advanced_glaucoma": 2}
S = 8


def make_raw(tmp: Path, counts=COUNTS) -> Path:
    raw = tmp / "raw"
    for folder, n in counts.items():
        (raw / folder).mkdir(parents=True)
        for i in range(1, n + 1):
            Image.fromarray(np.full((S, S, 3), 20 * i, np.uint8)).save(raw / folder / f"{i}.png")
    (raw / "data_description.txt").write_text("# pre-processed version of raw_data\n")
    (raw / "_downloads").mkdir()                          # the downloader's staging folder is not part of the layout
    (raw / "download_log.jsonl").write_text("{}\n")
    return raw


def entry(**over) -> dict:
    e = copy.deepcopy(E)
    e["adapter_args"].update({"expected_counts": COUNTS, "expected_size": [S, S], **over})
    return e


def run(raw: Path, **over):
    stats = Counter()
    return list(iter_dataset(entry(**over), raw, raw.parent / "work", stats, source="raw")), stats


def test_records_labels_groups_and_sizes(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = run(raw)
    assert Counter(r["labels"][0] for r in recs) == Counter(COUNTS)
    assert {r["split"] for r in recs} == {"train"} and {r["official_split"] for r in recs} == {"train"}
    assert all(r["group"] == r["relpath"] for r in recs)                   # the image is the group, holdout_frac 0
    assert all(r["size"] == [S, S] for r in recs)
    assert sorted(r["relpath"] for r in recs if r["labels"] == ["early_glaucoma"]) == ["early_glaucoma/1.png"]
    assert st["class:normal_control"] == 3 and st["records"] == 6


@pytest.mark.parametrize("problem", ["folder", "name", "rootfile", "counts", "size", "testdir", "nolabels"])
def test_layout_drift_raises(tmp_path, problem):
    raw = make_raw(tmp_path)
    over = {}
    if problem == "folder":
        (raw / "suspect").mkdir()
    elif problem == "name":
        (raw / "early_glaucoma" / "1 (2).png").write_bytes((raw / "early_glaucoma" / "1.png").read_bytes())
    elif problem == "rootfile":
        (raw / "labels.csv").write_text("x\n")
    elif problem == "counts":
        over = {"expected_counts": {**COUNTS, "early_glaucoma": 2}}
    elif problem == "size":
        Image.fromarray(np.zeros((S, S + 1, 3), np.uint8)).save(raw / "normal_control" / "2.png")
    elif problem == "testdir":
        (raw / "normal_control" / "test").mkdir()
    else:
        over = {"label_values": {}}
    with pytest.raises(AdapterError):
        run(raw, **over)


def test_metadata_files_are_ignored(tmp_path):
    raw = make_raw(tmp_path)
    (raw / ".DS_Store").write_bytes(b"\0")
    (raw / "normal_control" / "._1.png").write_bytes(b"\0")
    recs, _ = run(raw)
    assert len(recs) == 6


def test_no_usable_split_reads_nothing(tmp_path):
    raw = make_raw(tmp_path)
    e = entry()
    e["split"]["use"] = ["val"]
    assert list(iter_dataset(e, raw, tmp_path / "work", Counter(), source="raw")) == []


def test_registry_entry():
    a = E["adapter_args"]
    assert E["adapter"] == "custom" and E["source"]["download_group"] == "keh" and E["split"]["use"] == ["train"]
    assert a["holdout_frac"] == 0 and E["split"]["group_key"] == "image" and a["root"] == "."
    assert a["expected_counts"] == {"normal_control": 788, "early_glaucoma": 289, "advanced_glaucoma": 467}
    assert a["expected_size"] == [240, 240]
    assert {lab["native"] for lab in E["labels"]} == set(a["label_values"].values()) == set(a["label_values"])
    (ref,) = E["source"]["download"]
    assert ref["ref"] == "https://dataverse.harvard.edu/api/access/datafile/3314942" and ref["bytes"] == 123981705
    assert ref["md5"] == "305f29a31a7db2c9bd5536b9c077a09e"
    assert E["license"]["tier"] == "A" and "CC0" in E["license"]["terms"]
    assert E["license"]["needs_human"].startswith("(0) LEDGER STAMP PENDING")
    assert E["split"]["disclosure"]["kind"] == "unpublished"


def test_fetch_config_keeps_every_real_member():
    cfg = _extract_cfg("keh")
    for name in ("data_description.txt", "normal_control/1.png", "early_glaucoma/289.png", "advanced_glaucoma/10.png"):
        assert not _excluded(name, cfg["exclude"]), name
    for name in ("__MACOSX/._x", "normal_control/.DS_Store"):
        assert _excluded(name, cfg["exclude"]), name


RAW = raw_dir(E)


@pytest.mark.skipif(not raw_available(RAW) or not (RAW / "normal_control").is_dir(), reason="KEH raw not on disk")
def test_real_layout():
    ctx = type("C", (), {})()
    ctx.raw, ctx.args = RAW, E["adapter_args"]
    items = m.scan(ctx)
    assert Counter(n for _, n in items) == Counter(E["adapter_args"]["expected_counts"])
