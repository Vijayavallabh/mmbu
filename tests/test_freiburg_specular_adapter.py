"""Freiburg specular adapter (freiburg_specular_gradability): label files -> gradable / ungradable, the member checks (sizes
and CRC-32 of the registered member record), the layout guards, the label-format tolerance and the registry / member-record
/ fetch_config consistency, on a synthetic release; a real-data check when the extracted release is on disk."""
import copy
import json
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset, raw_available
from data_engine.adapters.custom import freiburg_specular as m
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.registry.ledger import DATASETS

E = yaml.safe_load((DATASETS / "freiburg_specular_gradability.yaml").read_text())
MEMBERS = json.loads((m.FETCH_LISTS / E["adapter_args"]["members_file"]).read_text())
W, H = 26, 47
IDS = ["101", "102", "103", "104", "105", "106"]
EMPTY = ["103", "106"]
HEADER = "x\ty\n"


def label_text(i: str) -> str:
    if i in EMPTY:
        return HEADER
    k = int(i) % 7 + 2
    return HEADER + "".join(f"{3 * j + 1}\t{5 * j + 2}\n" for j in range(k))


def make_raw(tmp: Path, texts: dict | None = None, size=(W, H), fills: dict | None = None) -> tuple[Path, Path]:
    """A synthetic release and its member record (sizes and CRC-32 of the files as written). Image n is a flat grey
    10 * n + 5 unless fills gives its grey value (e.g. a near copy of another image)."""
    raw = tmp / "raw"
    root = raw / "images_and_labels"
    root.mkdir(parents=True)
    texts = {i: label_text(i) for i in IDS} | (texts or {})
    for n, i in enumerate(IDS):
        grey = (fills or {}).get(i, 10 * n + 5)
        Image.fromarray(np.full((size[1], size[0]), grey, np.uint8)).save(root / f"{i}.tiff")
        (root / f"{i}.txt").write_text(texts[i])
    members = {}
    for p in sorted(root.iterdir()):
        data = p.read_bytes()
        members[f"images_and_labels/{p.name}"] = {"bytes": len(data), "crc32": f"{zlib.crc32(data):08x}"}
    rec = tmp / "members.json"
    rec.write_text(json.dumps({"members": members}))
    (raw / "_downloads").mkdir()                          # the downloader's staging folder is not part of the layout
    (raw / "download_log.jsonl").write_text("{}\n")
    return raw, rec


def entry(rec: Path, **over) -> dict:
    e = copy.deepcopy(E)
    e["adapter_args"].update({"members_file": str(rec), "expected_images": len(IDS), "empty_label_ids": EMPTY,
                              "expected_counts": {"gradable": len(IDS) - len(EMPTY), "ungradable": len(EMPTY)},
                              "expected_size": [W, H], "near_copies": [], "expected_kept_counts": None,
                              "same_cornea": [], **over})
    return e


def run(raw: Path, rec: Path, **over):
    stats = Counter()
    return list(iter_dataset(entry(rec, **over), raw, raw.parent / "work", stats, source="raw")), stats


def test_records_labels_groups_and_sizes(tmp_path):
    raw, rec = make_raw(tmp_path)
    recs, st = run(raw, rec)
    assert [r["relpath"] for r in recs] == [f"images_and_labels/{i}.tiff" for i in IDS]
    assert {r["relpath"].split("/")[1][:3]: r["labels"] for r in recs} == \
        {i: ["ungradable" if i in EMPTY else "gradable"] for i in IDS}
    assert [r["group"] for r in recs] == IDS                               # the image is the patient
    assert {r["official_split"] for r in recs} == {"train"} and all(r["size"] == [W, H] for r in recs)
    assert st["class:gradable"] == 4 and st["class:ungradable"] == 2 and st["records"] == 6
    assert st["dots"] == sum(int(i) % 7 + 2 for i in IDS if i not in EMPTY) and not st["label_other_lines"]


@pytest.mark.parametrize("text,dots,header,other", [
    ("x\ty\n1\t2\n3\t4\n", 2, 1, 0),                       # header + tab rows
    ('"","x","y"\n"1",12.5,30\n"2",13,31.25\n', 2, 1, 0),  # R write.csv with row names
    ("12 30\n\n13 31\n", 2, 0, 0),                         # no header, blank line
    ("x;y\n1;2\nguttae\n", 1, 1, 1),                       # a later flag line is 'other', never a row
    ("", 0, 0, 0), ("x,y", 0, 1, 0), ("1e2,3.5E-1\n", 1, 0, 0), ("7\n", 0, 1, 0)])
def test_count_dots_formats(text, dots, header, other):
    assert m.count_dots(text) == (dots, header, other)


def test_other_lines_are_counted_for_the_member_review(tmp_path):
    raw, rec = make_raw(tmp_path, texts={"101": HEADER + "1\t2\nmultiple guttae\n"})
    recs, st = run(raw, rec)
    assert len(recs) == 6 and st["label_other_lines"] == 1 and st["files_with_other_lines"] == 1
    assert st["label_header_lines"] == 6


@pytest.mark.parametrize("text,tagged", [
    ("id\tx\ty\ttag\n1\t3\t4\t1\n2\t5\t6\t0\n3\t7\t8\t2\n", 2),   # the release's form: header 'id x y tag'
    ("id\tx\ty\ttag\n", 0),                                        # an empty (ungradable) file: header only
    ("x\ty\n1\t2\n", 0),                                           # no tag column
    ("1\t2\t3\t1\n", 0),                                           # no header: the column is unknown, nothing counted
    ("\nid,x,y,TAG\n\n1,2,3,1\n", 1)])                             # blank lines, comma separator, header case
def test_count_tagged(text, tagged):
    assert m.count_tagged(text) == tagged


def test_tag_column_is_counted_and_never_changes_the_label(tmp_path):
    tagged = "id\tx\ty\ttag\n1\t3\t4\t1\n2\t5\t6\t1\n3\t7\t8\t0\n"
    raw, rec = make_raw(tmp_path, texts={"101": tagged, "104": "id\tx\ty\ttag\n1\t3\t4\t0\n"})
    recs, st = run(raw, rec)
    assert st["dots_tag_nonzero"] == 2 and st["files_with_tagged_dots"] == 1
    assert {r["relpath"].split("/")[1][:3]: r["labels"] for r in recs}["101"] == ["gradable"]


def test_near_copies_keep_the_first_id(tmp_path):
    raw, rec = make_raw(tmp_path, fills={"104": 7})                     # 104 = 101 (grey 5) within 2 levels, both gradable
    recs, st = run(raw, rec, near_copies=[["104", "101"]], near_copy_max_abs=2,
                   expected_kept_counts={"gradable": 3, "ungradable": 2})
    assert [r["relpath"].split("/")[1][:3] for r in recs] == ["101", "102", "103", "105", "106"]
    assert st["near_copy_groups"] == 1 and st["drop:near_copy"] == 1 and st["records"] == 5


def test_near_copies_with_different_labels_drop_every_member(tmp_path):
    raw, rec = make_raw(tmp_path, fills={"103": 6})                     # 103 (ungradable) = 101 (gradable)
    recs, st = run(raw, rec, near_copies=[["101", "103"]], near_copy_max_abs=1,
                   expected_kept_counts={"gradable": 3, "ungradable": 1})
    assert [r["relpath"].split("/")[1][:3] for r in recs] == ["102", "104", "105", "106"]
    assert st["drop:near_copy_label_conflict"] == 2


@pytest.mark.parametrize("over", [
    {"near_copies": [["101", "102"]], "near_copy_max_abs": 2},           # grey 5 vs 15: not a pixel copy
    {"near_copies": [["101", "199"]], "near_copy_max_abs": 2},           # an id that is not in the release
    {"near_copies": [["101"]], "near_copy_max_abs": 2},                  # a group of one
    {"near_copies": [["101", "104"], ["104", "105"]], "near_copy_max_abs": 99},     # an id in two groups
    {"near_copies": [["101", "104"]], "near_copy_max_abs": 2,
     "expected_kept_counts": {"gradable": 4, "ungradable": 2}}])          # kept counts differ from the record
def test_near_copy_drift_raises(tmp_path, over):
    raw, rec = make_raw(tmp_path, fills={"104": 7})
    with pytest.raises(AdapterError):
        run(raw, rec, **over)


def test_same_cornea_shares_the_first_ids_group(tmp_path):
    """Re-captures of one cornea (shifted near-duplicate check 2026-12-04): both kept, one group (the first id's), so they
    sit on one side of the holdout; every other image keeps its own id as group."""
    raw, rec = make_raw(tmp_path)
    recs, st = run(raw, rec, same_cornea=[["105", "102"]])
    assert [r["group"] for r in recs] == ["101", "102", "103", "104", "102", "106"]
    assert len(recs) == 6 and st["same_cornea_groups"] == 1
    assert len({r["split"] for r in recs if r["group"] == "102"}) == 1


@pytest.mark.parametrize("over", [
    {"same_cornea": [["101"]]},                                            # a group of one
    {"same_cornea": [["101", "101"]]},                                     # an id twice
    {"same_cornea": [["101", "199"]]},                                     # an id that is not in the release
    {"same_cornea": [["101", "102"], ["102", "105"]]},                     # an id in two groups
    {"same_cornea": [["104", "102"]], "near_copies": [["101", "104"]], "near_copy_max_abs": 2,
     "expected_kept_counts": {"gradable": 3, "ungradable": 2}}])          # 104 is a dropped pixel copy
def test_same_cornea_drift_raises(tmp_path, over):
    raw, rec = make_raw(tmp_path, fills={"104": 7})
    with pytest.raises(AdapterError):
        run(raw, rec, **over)


@pytest.mark.parametrize("problem", ["extra", "missing", "crc", "size_bytes", "testdir", "imgsize", "counts", "empty_ids",
                                     "no_empty_ids", "natives", "images", "no_root", "no_record"])
def test_drift_raises(tmp_path, problem):
    raw, rec = make_raw(tmp_path)
    root, over = raw / "images_and_labels", {}
    if problem == "extra":
        (root / "107.tiff").write_bytes((root / "101.tiff").read_bytes())
    elif problem == "missing":
        (root / "102.txt").unlink()
    elif problem == "crc":                                                 # same size, other content
        t = (root / "101.txt").read_text()
        (root / "101.txt").write_text(t[:-2] + ("9" if t[-2] != "9" else "8") + "\n")
    elif problem == "size_bytes":
        (root / "101.txt").write_text(label_text("101") + "1\t1\n")
    elif problem == "testdir":
        (raw / "test").mkdir()
    elif problem == "imgsize":
        raw2, rec2 = make_raw(tmp_path / "b", size=(W + 1, H))
        raw, rec = raw2, rec2
    elif problem == "counts":
        over = {"expected_counts": {"gradable": 5, "ungradable": 1}}
    elif problem == "empty_ids":
        over = {"empty_label_ids": ["103", "105"]}
    elif problem == "no_empty_ids":
        over = {"empty_label_ids": None}
    elif problem == "natives":
        over = {"natives": {"gradable": "gradable"}}
    elif problem == "images":
        over = {"expected_images": 7}
    elif problem == "no_root":
        over = {"root": "elsewhere"}
    else:
        over = {"members_file": None}
    with pytest.raises(AdapterError):
        run(raw, rec, **over)


def test_metadata_files_are_ignored(tmp_path):
    raw, rec = make_raw(tmp_path)
    (raw / "images_and_labels" / ".DS_Store").write_bytes(b"\0")
    (raw / "images_and_labels" / "._101.tiff").write_bytes(b"\0")
    recs, _ = run(raw, rec)
    assert len(recs) == 6


def test_no_usable_split_reads_no_label_or_image(tmp_path, monkeypatch):
    raw, rec = make_raw(tmp_path)
    e = entry(rec)
    e["split"]["use"] = ["val"]
    monkeypatch.setattr(m, "labels_of", lambda *a: pytest.fail("a label file was read"))
    assert list(iter_dataset(e, raw, tmp_path / "work", Counter(), source="raw")) == []


def test_member_record_matches_the_registry():
    a = E["adapter_args"]
    names = sorted(MEMBERS["members"])
    assert len(names) == 770 and MEMBERS["n_images"] == a["expected_images"] == 385
    ids = Counter(n.rsplit("/", 1)[1].split(".")[0] for n in names)
    assert len(ids) == 385 and set(ids.values()) == {2}
    assert all(n.startswith("images_and_labels/") for n in names)
    assert MEMBERS["empty_label_ids"] == a["empty_label_ids"] and len(a["empty_label_ids"]) == 61
    assert all(MEMBERS["members"][f"images_and_labels/{i}.txt"] == {"bytes": 11, "crc32": "9880782c"}
               for i in a["empty_label_ids"])
    others = [v for n, v in MEMBERS["members"].items() if n.endswith(".txt") and n.split("/")[1][:-4] not in a["empty_label_ids"]]
    assert len(others) == 324 and min(v["bytes"] for v in others) > 11
    assert a["expected_counts"] == {"gradable": 385 - 61, "ungradable": 61}
    import hashlib
    assert hashlib.sha256("\n".join(names).encode()).hexdigest() == MEMBERS["sha256_of_names"]
    assert MEMBERS["sha256_of_names"] in E["version"]


def test_near_copy_record_matches_the_kept_counts():
    """The recorded pixel-copy groups (build 2026-12-03): ids of the release, each once, one label per group, and
    expected_kept_counts = expected_counts minus every group's later ids."""
    a = E["adapter_args"]
    groups = a["near_copies"]
    flat = [i for g in groups for i in g]
    assert len(groups) == 6 and len(flat) == 14 and len(set(flat)) == 14
    assert all(f"images_and_labels/{i}.tiff" in MEMBERS["members"] for i in flat)
    label = {i: "ungradable" if i in a["empty_label_ids"] else "gradable" for i in flat}
    assert all(len({label[i] for i in g}) == 1 for g in groups)
    dropped = Counter(label[i] for g in groups for i in sorted(g, key=int)[1:])
    assert dropped == Counter({"gradable": 7, "ungradable": 1})
    assert a["expected_kept_counts"] == {k: v - dropped[k] for k, v in a["expected_counts"].items()}
    assert a["expected_size"] == [260, 477] and a["near_copy_max_abs"] == 22


def test_same_cornea_record():
    """The re-captures found by the shifted near-duplicate check (2026-12-04): ids of the release, each once, none a
    pixel copy, and the verified group count = kept images minus the ids that join another id's group."""
    a = E["adapter_args"]
    flat = [i for g in a["same_cornea"] for i in g]
    assert a["same_cornea"] and len(flat) == len(set(flat)) and all(len(g) >= 2 for g in a["same_cornea"])
    assert all(f"images_and_labels/{i}.tiff" in MEMBERS["members"] for i in flat)
    assert not set(flat) & {i for g in a["near_copies"] for i in g}
    joined = sum(len(g) - 1 for g in a["same_cornea"])
    assert sum(a["verified_counts"]["groups"].values()) == sum(a["expected_kept_counts"].values()) - joined


def test_registry_entry():
    a = E["adapter_args"]
    assert E["adapter"] == "custom" and E["source"]["download_group"] == "freiburg_specular"
    assert E["split"]["use"] == ["train"] and E["split"]["group_key"] == "patient_id" and a["holdout_frac"] == 0.08
    assert E["split"]["disclosure"]["kind"] == "unpublished"
    (ref,) = E["source"]["download"]
    commit = "1f04db36917c5273b3aa9308c821c2879eff73ee"
    assert ref["ref"] == f"https://raw.githubusercontent.com/daboe01/SREP-18-33533B/{commit}/images_and_labels.zip"
    assert ref["bytes"] == MEMBERS["archive_bytes"] == 3088191 and MEMBERS["commit"] == commit
    assert "d63043a0ac1b25db20346c2d5c9f042b7bffdd58" in E["version"] == E["version"]
    assert {lab["native"] for lab in E["labels"]} == set(a["natives"].values()) == {"gradable", "ungradable"}
    lic = E["license"]
    assert lic["tier"] == "B" and lic["commercial_ok"] is False and lic["redistribution_ok"] is False
    assert lic["needs_human"].startswith("(0) STAMPED by the user on 2026-12-03") and "R2" in lic["needs_human"]
    assert "docs/ledger_decisions/2026-12-03j.json" in lic["needs_human"]
    assert a["status"].startswith("BUILT") and a["verified_counts"]["records"] == {"train": 347, "holdout": 30}
    assert E["mmbu_source_risk"] == "nc_hidden_only"
    assert E["metadata"]["submodality"] == "specular" and E["metadata"]["modality"] == "light microscopy"


def test_fetch_config_keeps_every_real_member():
    cfg = _extract_cfg("freiburg_specular")
    for name in MEMBERS["members"]:
        assert not _excluded(name, cfg["exclude"]), name
    for name in ("__MACOSX/images_and_labels/._71866.tiff", "__MACOSX/", "images_and_labels/.DS_Store"):
        assert _excluded(name, cfg["exclude"]), name


RAW = raw_dir(E)


@pytest.mark.skipif(not raw_available(RAW) or not (RAW / "images_and_labels").is_dir(), reason="Freiburg raw not on disk")
def test_real_layout():
    ctx = Context(E, RAW, RAW.parent / f"{RAW.name}__work", E["adapter_args"])
    ids = m.scan(ctx)                                                      # every member's size and CRC-32
    labels = m.labels_of(ctx, ids)                                         # raises on any format drift
    assert Counter(n for n, _ in labels.values()) == Counter(E["adapter_args"]["expected_counts"])


@pytest.mark.skipif(not raw_available(RAW) or not (RAW / "images_and_labels").is_dir(), reason="Freiburg raw not on disk")
def test_real_release_member_review(tmp_path):
    """The member review of 2026-12-03 on the release: header 'id x y tag' in all 385 label files, 42,147 dots, the tag
    column non-zero on 367 dots of 36 files (the article's 36 images with multiple guttae), 6 pixel-copy groups whose 8
    later ids are dropped, and 377 records of 260 x 477 px."""
    st = Counter()
    recs = list(iter_dataset(E, RAW, tmp_path / "work", st, source="raw"))
    assert st["label_header_lines"] == 385 and st["dots"] == 42147 and not st["label_other_lines"]
    assert st["dots_tag_nonzero"] == 367 and st["files_with_tagged_dots"] == 36
    assert st["near_copy_groups"] == 6 and st["drop:near_copy"] == 8 and not st["drop:near_copy_label_conflict"]
    assert Counter(r["labels"][0] for r in recs) == Counter(E["adapter_args"]["expected_kept_counts"])
    assert len(recs) == 377 and all(r["size"] == [260, 477] for r in recs)
    group = {r["relpath"].split("/")[1].removesuffix(".tiff"): r["group"] for r in recs}
    for g in E["adapter_args"]["same_cornea"]:                            # re-captures of one cornea share one group
        assert {group[i] for i in g} == {sorted(g, key=int)[0]}
    assert st["same_cornea_groups"] == len(E["adapter_args"]["same_cornea"])
    assert Counter(r["split"] for r in recs) == Counter({"train": 347, "holdout": 30})
