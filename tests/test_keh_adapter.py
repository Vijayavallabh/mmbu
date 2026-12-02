"""KEH adapter (keh_glaucoma): class folders -> labels, the layout checks (folders, names, counts, size, split-folder
guard), the identical-file rule (crops hashed at build time; a pair under two classes is dropped whole, a copy inside one
class keeps its first crop; the groups and kept counts must match the registry's record), the registry entry and the
fetch_config rules, on a synthetic release; a real-data check when the extracted release is on disk."""
import copy
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset, raw_available
from data_engine.adapters.custom import keh as m
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.registry.ledger import DATASETS

E = yaml.safe_load((DATASETS / "keh_glaucoma.yaml").read_text())
COUNTS = {"normal_control": 3, "early_glaucoma": 1, "advanced_glaucoma": 2}
S = 8


def make_raw(tmp: Path, counts=COUNTS, copies=None) -> Path:
    """Distinct crops per folder and number; copies {'<folder>/<n>.png': '<folder>/<n>.png'} then copies the bytes."""
    raw = tmp / "raw"
    for k, (folder, n) in enumerate(counts.items()):
        (raw / folder).mkdir(parents=True)
        for i in range(1, n + 1):
            Image.fromarray(np.full((S, S, 3), 20 * i + 7 * k, np.uint8)).save(raw / folder / f"{i}.png")
    for dst, src in (copies or {}).items():
        (raw / dst).write_bytes((raw / src).read_bytes())
    (raw / "data_description.txt").write_text("# pre-processed version of raw_data\n")
    (raw / "_downloads").mkdir()                          # the downloader's staging folder is not part of the layout
    (raw / "download_log.jsonl").write_text("{}\n")
    return raw


def entry(**over) -> dict:
    e = copy.deepcopy(E)
    e["adapter_args"].update({"expected_counts": COUNTS, "expected_size": [S, S], "identical_groups": [],
                              "expected_kept_counts": None, **over})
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


# byte copies: normal_control/3.png = early_glaucoma/1.png (two classes), advanced_glaucoma/2.png = advanced_glaucoma/1.png
COPIES = {"normal_control/3.png": "early_glaucoma/1.png", "advanced_glaucoma/2.png": "advanced_glaucoma/1.png"}
GROUPS = [["early_glaucoma/1.png", "normal_control/3.png"], ["advanced_glaucoma/1.png", "advanced_glaucoma/2.png"]]


def test_identical_crops_under_two_classes_are_dropped_and_copies_in_one_class_collapse(tmp_path):
    raw = make_raw(tmp_path, copies=COPIES)
    kept = {"normal_control": 2, "early_glaucoma": 0, "advanced_glaucoma": 1}
    recs, st = run(raw, identical_groups=GROUPS, expected_kept_counts={k: v for k, v in kept.items() if v})
    assert sorted(r["relpath"] for r in recs) == ["advanced_glaucoma/1.png", "normal_control/1.png", "normal_control/2.png"]
    assert st["identical_groups"] == 2 and st["identical_files"] == 4 and st["identical_label_conflict_groups"] == 1
    assert st["drop:identical_label_conflict"] == 2 and st["drop:identical_copy"] == 1 and st["records"] == 3
    recs, _ = run(raw, identical_groups=list(reversed([list(reversed(g)) for g in GROUPS])))   # order does not matter
    assert len(recs) == 3


@pytest.mark.parametrize("problem", ["unrecorded", "not_found", "missing_record", "one_member", "kept_counts"])
def test_identical_groups_must_match_the_record(tmp_path, problem):
    raw = make_raw(tmp_path, copies=COPIES)
    over = {"identical_groups": GROUPS}
    if problem == "unrecorded":                                            # a copy the registry does not list
        over["identical_groups"] = GROUPS[:1]
    elif problem == "not_found":                                           # a listed pair that is not identical
        over["identical_groups"] = GROUPS + [["normal_control/1.png", "normal_control/2.png"]]
    elif problem == "missing_record":
        over["identical_groups"] = None
    elif problem == "one_member":
        over["identical_groups"] = GROUPS + [["normal_control/1.png"]]
    else:
        over["expected_kept_counts"] = {"normal_control": 3, "advanced_glaucoma": 1}
    with pytest.raises(AdapterError):
        run(raw, **over)


def test_no_usable_split_reads_nothing(tmp_path, monkeypatch):
    raw = make_raw(tmp_path)
    e = entry()
    e["split"]["use"] = ["val"]
    monkeypatch.setattr(m, "sha256_file", lambda p: pytest.fail("a crop was hashed"))
    assert list(iter_dataset(e, raw, tmp_path / "work", Counter(), source="raw")) == []


def test_registry_entry():
    a = E["adapter_args"]
    assert E["adapter"] == "custom" and E["source"]["download_group"] == "keh" and E["split"]["use"] == ["train"]
    assert a["holdout_frac"] == 0 and E["split"]["group_key"] == "image" and a["root"] == "."
    assert a["expected_counts"] == {"normal_control": 788, "early_glaucoma": 289, "advanced_glaucoma": 467}
    assert a["expected_size"] == [240, 240]
    # the 4 byte-identical pairs of the central directory, each under two classes: both copies go
    assert a["identical_groups"] == [[f"early_glaucoma/{e}.png", f"normal_control/{n}.png"]
                                     for e, n in ((193, 706), (194, 707), (271, 781), (272, 782))]
    dropped = Counter(key.split("/")[0] for g in a["identical_groups"] for key in g)
    assert a["expected_kept_counts"] == {k: v - dropped[k] for k, v in a["expected_counts"].items()} == \
        {"normal_control": 784, "early_glaucoma": 285, "advanced_glaucoma": 467}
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
    ctx = Context(E, RAW, RAW.parent / f"{RAW.name}__work", E["adapter_args"])
    items = m.scan(ctx)
    assert Counter(n for _, n in items) == Counter(E["adapter_args"]["expected_counts"])
    kept = m.keep_distinct(ctx, items)                                     # hashes every crop; raises on any drift
    assert Counter(n for _, n in kept) == Counter(E["adapter_args"]["expected_kept_counts"])
