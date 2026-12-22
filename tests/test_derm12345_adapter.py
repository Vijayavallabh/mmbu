"""DERM12345 (derm12345_main_class): the registry entry and its pending ledger row, the adapter on a synthetic release
(column and label checks, training rows only, the version-1.0 exclusion, patient groups, no image opened), the version-1.0
comparison and the member list of data_engine/fetch_lists/derm12345_members.py on synthetic tables and zips (with the
downloader's own extract(): an empty list writes nothing, a list writes only its members), the training_exclude
pattern, and the fetch_config block once it is merged. Synthetic fixtures only; the real-data checks skip until the
release is on disk."""
import copy
import csv
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

import pytest
import yaml

from data_engine import build_shards as B
from data_engine.adapters import core
from data_engine.adapters.core import AdapterError, iter_dataset, raw_available
from data_engine.adapters.custom import derm12345 as m
from data_engine.download import _excluded, _extract_cfg, extract, include_names, raw_dir
from data_engine.fetch_lists import derm12345_members as f
from data_engine.registry.ledger import DATASETS, load_ledger, row_for, terms_hash
from data_engine.registry.validate import validate_entry
from package.model_card import split_phrase

EID = "derm12345_main_class"
E = yaml.safe_load((DATASETS / f"{EID}.yaml").read_text())
NATIVES = ["Melanocytic Benign", "Melanocytic Malignant", "Nonmelanocytic Benign", "Nonmelanocytic Indeterminate",
           "Nonmelanocytic Malignant"]
HEADER = ["Unique Image ID", "Patient ID", "Image Type", "Copyright License", "Split", "Super Class", "Malignancy",
          "Main Class 1", "Main Class 2", "Sub Class", "Label"]
# version-2.1 training rows: id, patient, super class as a file might spell it
V21 = [("d_0001", "P1", "Melanocytic Benign"), ("d_0002", "P1", "melanocytic_benign"),
       ("d_0003", "P2", "Melanocytic-Malignant"), ("d_0004", "P3", "NONMELANOCYTIC BENIGN"),
       ("d_0005", "P4", "Nonmelanocytic Indeterminate"), ("d_0006", "P5", "Nonmelanocytic Malignant"),
       ("d_0007", "P6", "Melanocytic Benign")]
NO_SUB = {"dfsp": 0, "mpd": 0}         # expected_sub_class_rows of a synthetic table without these two subclasses
MOVED = "d_0007"                       # a version-2.1 training id that was not a version-1.0 training id
DOWNLOAD_IDS = {"10736044", "10548176", "10737001", "10737002"}
NEVER = {"10736995", "10736043", "10548172", "10548175", "10548173", "10548174"}   # test files and v1.0 training zips


def write_table(path: Path, rows, header=HEADER, split="train", extra=(), sub=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for i, p, s in list(rows):
            w.writerow([i if h == header[0] else p if h == "Patient ID" else split if h == "Split" else s
                        if h == "Super Class" else (sub or {}).get(i, "x") if h == "Sub Class" else "x" for h in header])
        for row in extra:
            w.writerow(row)


def make_raw(tmp: Path, rows=V21, layout=("derm12345_train_part_1", "derm12345_train_part_2")) -> Path:
    raw = tmp / "raw" / "derm12345"
    write_table(raw / "_downloads" / "derm12345_metadata_train.csv", rows)
    for k, (i, _, _) in enumerate(rows):
        if i == MOVED:
            continue                     # never extracted (not on the member list)
        d = raw / layout[k % len(layout)]
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{i}.jpg").write_bytes(b"\xff\xd8\xff" + i.encode())   # never opened by the adapter
    (raw / "download_log.jsonl").write_text("{}\n")
    return raw


@pytest.fixture
def lists(tmp_path, monkeypatch):
    d = tmp_path / "fetch_lists"
    d.mkdir()
    monkeypatch.setattr(m, "FETCH_LISTS", d)
    (d / "derm12345_v1_nontrain.json").write_text(json.dumps({"ids": [MOVED], "count": 1}))
    return d


def entry(**over) -> dict:
    e = copy.deepcopy(E)
    e.pop("training_hold", None)
    e["adapter_args"].update({"expected_table_rows": len(V21), "expected_sub_class_rows": NO_SUB, "label_join": None, **over})
    return e


def run(raw: Path, **over):
    stats = Counter()
    return list(iter_dataset(entry(**over), raw, raw.parent / "work", stats, source="raw")), stats


# ---- the adapter --------------------------------------------------------------------------------------------------------
def test_records_labels_groups_and_exclusion(tmp_path, lists, monkeypatch):
    raw = make_raw(tmp_path)
    monkeypatch.setattr("PIL.Image.open", lambda *a, **k: pytest.fail("an image was opened"))
    recs, st = run(raw)
    assert [r["relpath"].split("/")[-1] for r in recs] == [f"{i}.jpg" for i, _, _ in V21 if i != MOVED]
    assert [r["labels"] for r in recs] == [[n] for n in ["Melanocytic Benign", "Melanocytic Benign",
                                                          "Melanocytic Malignant", "Nonmelanocytic Benign",
                                                          "Nonmelanocytic Indeterminate", "Nonmelanocytic Malignant"]]
    assert [r["group"] for r in recs] == ["P1", "P1", "P2", "P3", "P4", "P5"]
    assert {r["official_split"] for r in recs} == {"train"} and all(r["count"] is None for r in recs)
    assert st["skip:not_v1_training_id"] == 1 and st["records"] == 6 and st["image_without_kept_row"] == 0
    for r in recs:                                       # holdout = the core hash of the patient under the download group
        assert r["split"] == core.Context(E, raw, raw, {"holdout_frac": 0.08}).assign(r["group"])
    assert len({r["split"] for r in recs if r["group"] == "P1"}) == 1


def test_test_rows_are_skipped_before_any_lookup(tmp_path, lists, monkeypatch):
    raw = make_raw(tmp_path)
    write_table(raw / "_downloads" / "derm12345_metadata_train.csv", V21,
                extra=[["t_9001", "P9", "x", "x", "test", "Melanocytic Benign", "x", "x", "x", "x", "x"]])
    looked = []
    real = m.index_images
    monkeypatch.setattr(m, "index_images", lambda raw_dir: looked.append(1) or real(raw_dir))
    recs, st = run(raw, expected_table_rows=len(V21) + 1)
    assert "t_9001" not in {Path(r["relpath"]).stem for r in recs} and st["skipped_split:test"] == 1
    assert st.get("skip:missing_image", 0) == 0          # the test row's image (absent) was never looked for


@pytest.mark.parametrize("problem", ["no_label_col", "two_id_cols", "dup_id", "no_patient", "unknown_label", "row_count",
                                     "missing_image", "dup_stem", "no_exclusion_file", "bad_label_values"])
def test_drift_raises(tmp_path, lists, problem):
    raw = make_raw(tmp_path)
    table = raw / "_downloads" / "derm12345_metadata_train.csv"
    over = {}
    if problem == "no_label_col":
        write_table(table, V21, header=[h if h != "Super Class" else "Superclass Name" for h in HEADER])
    elif problem == "two_id_cols":
        write_table(table, V21, header=HEADER + ["Image ID"])
    elif problem == "dup_id":
        write_table(table, V21 + [V21[0]])
        over = {"expected_table_rows": len(V21) + 1}
    elif problem == "no_patient":
        write_table(table, [(i, "" if i == "d_0004" else p, s) for i, p, s in V21])
    elif problem == "unknown_label":
        write_table(table, [(i, p, "Benign Melanocytic" if i == "d_0001" else s) for i, p, s in V21])
    elif problem == "row_count":
        over = {"expected_table_rows": 9860}
    elif problem == "missing_image":
        next(raw.rglob("d_0003.jpg")).unlink()
    elif problem == "dup_stem":
        (raw / "derm12345_train_part_2" / "d_0001.jpg").write_bytes(b"\xff\xd8\xffcopy")
    elif problem == "no_exclusion_file":
        (lists / "derm12345_v1_nontrain.json").unlink()
    else:
        over = {"label_values": {"Benign Melanocytic": "benign melanocytic lesion"}}   # a target, not a native
    with pytest.raises(AdapterError):
        run(raw, **over)


def test_recorded_spellings_and_missing_images(tmp_path, lists):
    raw = make_raw(tmp_path)
    table = raw / "_downloads" / "derm12345_metadata_train.csv"
    write_table(table, [(i, p, "Benign Melanocytic" if i == "d_0001" else s) for i, p, s in V21])
    recs, _ = run(raw, label_values={"Benign Melanocytic": "Melanocytic Benign"})
    assert recs[0]["labels"] == ["Melanocytic Benign"]
    next(raw.rglob("d_0003.jpg")).unlink()
    recs, st = run(raw, label_values={"Benign Melanocytic": "Melanocytic Benign"}, allow_missing=["d_0003"])
    assert "d_0003" not in {Path(r["relpath"]).stem for r in recs} and st["skip:missing_image"] == 1
    with pytest.raises(AdapterError):                     # a listed id that has its image is stale
        run(raw, label_values={"Benign Melanocytic": "Melanocytic Benign"}, allow_missing=["d_0003", "d_0004"])


def test_one_folder_layout_and_ids_with_extensions(tmp_path, lists):
    rows = [(f"{i}.jpg", p, s) for i, p, s in V21]
    raw = make_raw(tmp_path, rows=[(i, p, s) for i, p, s in V21], layout=("all_train",))
    write_table(raw / "_downloads" / "derm12345_metadata_train.csv", rows)
    (lists / "derm12345_v1_nontrain.json").write_text(json.dumps({"ids": [f"{MOVED}.jpg"], "count": 1}))
    recs, st = run(raw)
    assert len(recs) == 6 and st["skip:not_v1_training_id"] == 1
    assert all(r["relpath"].startswith("all_train/") for r in recs)


def test_os_metadata_and_downloads_are_not_images(tmp_path, lists):
    raw = make_raw(tmp_path)
    (raw / "__MACOSX").mkdir()
    (raw / "__MACOSX" / "d_0001.jpg").write_bytes(b"x")
    (raw / "derm12345_train_part_1" / "._d_0001.jpg").write_bytes(b"x")
    (raw / "_downloads" / "d_0002.jpg").write_bytes(b"x")
    recs, _ = run(raw)
    assert len(recs) == 6


# ---- the version-1.0 comparison and the member list ---------------------------------------------------------------------
LOOSE = {"review_max_drop": 0.2, "label_join": None}      # 1 of 7 synthetic ids is dropped; the real limit is f.REVIEW_MAX_DROP


def tables(tmp: Path, v10=None, v10_header=None) -> tuple[Path, dict]:
    raw = tmp / "raw" / "derm12345"
    write_table(raw / "_downloads" / "derm12345_metadata_train.csv", V21)
    v10 = v10 if v10 is not None else [r for r in V21 if r[0] != MOVED] + [("d_0099", "P7", "Melanocytic Benign")]
    write_table(raw / "_downloads" / "derm12345_metadata_train_v1.0.csv", v10, header=v10_header or HEADER)
    return raw, {**E["adapter_args"], "expected_table_rows": len(V21), "expected_sub_class_rows": NO_SUB, **LOOSE}


def test_ids_step_writes_the_exclusion_and_an_empty_list(tmp_path):
    raw, args = tables(tmp_path)
    ex, mem = tmp_path / "ex.json", tmp_path / "mem.json"
    out = f.cmd_ids(raw, args, ex, mem, since="2026-12-22")
    data = json.loads(ex.read_text())
    assert data["ids"] == [MOVED] and data["count"] == 1 and out["n_keep"] == 6
    assert data["n_v21_train"] == 7 and data["n_v10_train"] == 7 and data["v10_train_not_v21_train"] == 1
    assert data["kept_label_changed"] == 0 and data["since"] == "2026-12-22" and data["pattern"] == f.EXCLUDE_PATTERN
    assert json.loads(mem.read_text())["members"] == [] and include_names({"include_from": str(mem)}) == frozenset()
    with pytest.raises(SystemExit):                       # read once (NA-10): no silent rebuild
        f.cmd_ids(raw, args, ex, mem)


def test_ids_step_needs_only_id_and_split_in_the_earlier_table(tmp_path):
    hdr = ["Unique Image ID", "Split"]
    raw, args = tables(tmp_path, v10_header=hdr)
    path = raw / "_downloads" / "derm12345_metadata_train_v1.0.csv"
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(hdr)
        w.writerows([[i, "train"] for i, _, _ in V21 if i != MOVED] + [["t_0500", "test"]])
    data, keep = f.compare(raw / args["table"], path, args)
    assert data["ids"] == [MOVED] and data["kept_label_changed"] is None and data["v10_split_values"] == {"train": 6,
                                                                                                         "test": 1}


def test_an_earlier_table_without_a_split_column_is_all_training(tmp_path):
    raw, args = tables(tmp_path, v10_header=[h for h in HEADER if h != "Split"])
    ex, mem = tmp_path / "ex.json", tmp_path / "mem.json"
    out = f.cmd_ids(raw, args, ex, mem)
    assert out["n_v10_train"] == 7 and out["count"] == 1 and out["v10_split_values"] == {"<no Split column>": 7}
    assert "split" not in out["v10_columns"] and out["kept_patient_changed"] == 0
    assert json.loads((tmp_path / f.FIRST_READ).read_text())["split_values"] is None
    raw, args = tables(tmp_path / "b", v10_header=HEADER + ["split"])          # two Split columns are not "none"
    with pytest.raises(AdapterError):
        f.cmd_ids(raw, args, tmp_path / "b" / "ex.json", mem)


def test_first_read_is_saved_before_a_check_raises_and_binds_later_runs(tmp_path):
    raw, args = tables(tmp_path, v10_header=["Picture"] + HEADER[1:])          # no id column: the comparison raises
    ex, mem = tmp_path / "ex.json", tmp_path / "mem.json"
    v10 = raw / "_downloads" / "derm12345_metadata_train_v1.0.csv"
    with pytest.raises(AdapterError):
        f.cmd_ids(raw, args, ex, mem)
    first = json.loads((tmp_path / f.FIRST_READ).read_text())
    assert first["sha256"] == f.sha256(v10) and first["n_rows"] == 7 and first["header"][0] == "Picture"
    assert first["ids"] is None and not ex.exists() and not mem.exists()
    args = {**args, "columns": {**args["columns"], "id": ["Unique Image ID", "Picture"]}}
    assert f.cmd_ids(raw, args, ex, mem)["count"] == 1                         # the same file, columns adjusted
    f.cmd_ids(raw, args, ex, mem, force=True)
    v10.write_text(v10.read_text() + "d_0007,P6,x,x,train,Melanocytic Benign,x,x,x,x,x\n")
    for force in (True, False):
        with pytest.raises(SystemExit):                                        # another file: refused, --force included
            f.cmd_ids(raw, args, ex, mem, force=force)
    ex.unlink()
    with pytest.raises(SystemExit, match="first read"):
        f.cmd_ids(raw, args, ex, mem)


@pytest.mark.parametrize("problem", ["patient", "drop"])
def test_stop_for_review_before_any_extraction(tmp_path, problem):
    keep = [r for r in V21 if r[0] != MOVED]
    v10 = [("d_0001", "P9", "Melanocytic Benign")] + keep[1:] if problem == "patient" else keep[:4]
    raw, args = tables(tmp_path, v10=v10)
    ex, mem = tmp_path / "ex.json", tmp_path / "mem.json"
    with pytest.raises(SystemExit, match="STOP for review"):
        f.cmd_ids(raw, args, ex, mem)
    assert json.loads(ex.read_text())["review_reasons"] and not mem.exists()   # counts recorded, both zips stay deferred
    with pytest.raises(SystemExit, match="STOP for review"):
        f.cmd_members(raw, args, ex, mem)
    assert f.REVIEW_MAX_DROP == 0.05 and "review_max_drop" not in E["adapter_args"]


def test_dfsp_and_mpd_rows_are_neither_listed_nor_read(tmp_path, lists):
    raw = make_raw(tmp_path)
    sub = {"d_0006": "Dermatofibrosarcoma Protuberans", "d_0005": "MPD", MOVED: "mpd"}
    write_table(raw / "_downloads" / "derm12345_metadata_train.csv", V21, sub=sub)
    recs, st = run(raw, expected_sub_class_rows=None)
    assert {Path(r["relpath"]).stem for r in recs} == {"d_0001", "d_0002", "d_0003", "d_0004"}
    assert st["skip:sub_class:dfsp"] == 1 and st["skip:sub_class:mpd"] == 1 and st["skip:not_v1_training_id"] == 1
    with pytest.raises(AdapterError):
        run(raw, expected_sub_class_rows={"dfsp": 1, "mpd": 1})                # the training table has mpd 2
    write_table(raw / "_downloads" / "derm12345_metadata_train.csv", V21)
    with pytest.raises(AdapterError):                                          # none found: a spelling is missing
        run(raw, expected_sub_class_rows=None)
    write_table(raw / "_downloads" / "derm12345_metadata_train.csv", V21, sub=sub)
    write_table(raw / "_downloads" / "derm12345_metadata_train_v1.0.csv", [r for r in V21 if r[0] != MOVED])
    args = {**E["adapter_args"], "expected_table_rows": len(V21), "expected_sub_class_rows": {"dfsp": 1, "mpd": 2}, **LOOSE}
    ex, mem = tmp_path / "ex.json", tmp_path / "mem.json"
    out = f.cmd_ids(raw, args, ex, mem)
    assert out["count"] == 1 and out["n_in_both"] == 6 and out["n_keep"] == 4
    assert json.loads(ex.read_text())["ids"] == [MOVED]                        # the NA-10 list holds the NA-10 ids only
    make_zip(raw / "_downloads" / "derm12345_train_part_1.zip", [f"a/{i}.jpg" for i, _, _ in V21])
    c = f.cmd_members(raw, args, ex, mem)["archives"]["derm12345_train_part_1.zip"]
    assert c["listed"] == 4 and c["sub_class_excluded_not_listed"] == 2 and c["v1_nontrain_not_listed"] == 1


def test_super_class_and_malignancy_columns_join_to_the_natives(tmp_path, lists):
    """The released file's layout: super_class 'melanocytic' + malignancy 'benign' is the paper's 'Melanocytic Benign'."""
    raw = make_raw(tmp_path)
    table = raw / "_downloads" / "derm12345_metadata_train.csv"
    hdr = ["image_id", "patient_id", "image_type", "copyright-license", "split", "super_class", "malignancy",
           "main_class_1", "main_class_2", "sub_class", "label"]
    two = {i: m.norm(s).replace("nonmelanocytic", "nonmelanocytic ").replace("melanocyticb", "melanocytic b").replace(
        "melanocyticm", "melanocytic m").split() for i, _, s in V21}

    def write(path, bad=None):
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(hdr)
            w.writerows([i, p, "dermoscopic", "CC-BY", "train", two[i][0], "unsure" if i == bad else two[i][1], "x", "x",
                         "x", "x"] for i, p, _ in V21)

    write(table)
    recs, _ = run(raw, label_join="malignancy")
    assert E["adapter_args"]["label_join"] == "malignancy"
    assert [r["labels"][0] for r in recs] == ["Melanocytic Benign", "Melanocytic Benign", "Melanocytic Malignant",
                                              "Nonmelanocytic Benign", "Nonmelanocytic Indeterminate",
                                              "Nonmelanocytic Malignant"]
    v10 = raw / "_downloads" / "derm12345_metadata_train_v1.0.csv"
    write(v10)
    v10.write_text(v10.read_text(encoding="utf-8-sig").replace("d_0002,P1,dermoscopic,CC-BY,train,melanocytic,benign",
                                                             "d_0002,P1,dermoscopic,CC-BY,train,melanocytic,malignant"))
    args = {**E["adapter_args"], "expected_table_rows": len(V21), "expected_sub_class_rows": NO_SUB}
    assert f.compare(table, v10, args)[0]["kept_label_changed"] == 1
    write(table, bad="d_0003")
    with pytest.raises(AdapterError):
        run(raw, label_join="malignancy")
    for join in (None, "sub_class"):
        with pytest.raises(AdapterError):
            run(raw, label_join=join)


def make_zip(path: Path, names):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        for n in names:
            z.writestr(n, b"\xff\xd8\xff" + n.encode())


def test_members_lists_only_kept_training_images_and_extract_obeys(tmp_path):
    raw, args = tables(tmp_path)
    ex, mem = tmp_path / "ex.json", tmp_path / "mem.json"
    f.cmd_ids(raw, args, ex, mem)
    p1 = raw / "_downloads" / "derm12345_train_part_1.zip"
    make_zip(p1, ["derm12345_train_part_1/d_0001.jpg", "derm12345_train_part_1/d_0002.jpg",
                  "derm12345_train_part_1/d_0003.jpg", f"derm12345_train_part_1/{MOVED}.jpg",
                  "derm12345_train_part_1/stray_9999.jpg", "__MACOSX/derm12345_train_part_1/._d_0001.jpg",
                  "derm12345_train_part_1/readme.txt"])
    dest = tmp_path / "out"
    counts = {}
    extract(p1, dest, (), include_names({"include_from": str(mem)}), counts)      # pass 2: empty list, nothing written
    assert counts == {"members": 7, "written": 0}
    assert not dest.exists() or not [p for p in dest.rglob("*") if p.is_file()]
    out = f.cmd_members(raw, args, ex, mem)
    c = out["archives"]["derm12345_train_part_1.zip"]
    assert c["listed"] == 3 and c["v1_nontrain_not_listed"] == 1 and c["not_in_training_table_not_listed"] == 1
    assert c["not_an_image"] == 2 and out["keep_without_member_so_far"] == 3
    extract(p1, dest, (), include_names({"include_from": str(mem)}), counts)      # pass 3: listed members only
    assert sorted(p.name for p in dest.rglob("*") if p.is_file()) == ["d_0001.jpg", "d_0002.jpg", "d_0003.jpg"]
    p1.unlink()                                          # the downloader deletes it after the listed members
    make_zip(raw / "_downloads" / "derm12345_train_part_2.zip",
             ["derm12345_train_part_2/d_0004.jpg", "derm12345_train_part_2/d_0005.jpg", "derm12345_train_part_2/d_0006.jpg"])
    out = f.cmd_members(raw, args, ex, mem)
    state = json.loads(mem.read_text())
    assert out["n_listed"] == 6 and out["keep_without_member_so_far"] == 0
    assert set(state["archives"]) == {"derm12345_train_part_1.zip", "derm12345_train_part_2.zip"}
    assert not any(MOVED in n or "stray" in n for n in state["members"])


def test_members_refuses_a_name_of_the_other_part_and_a_changed_table(tmp_path):
    raw, args = tables(tmp_path)
    ex, mem = tmp_path / "ex.json", tmp_path / "mem.json"
    f.cmd_ids(raw, args, ex, mem)
    make_zip(raw / "_downloads" / "derm12345_train_part_1.zip", ["train/d_0001.jpg"])
    f.cmd_members(raw, args, ex, mem)
    (raw / "_downloads" / "derm12345_train_part_1.zip").unlink()
    make_zip(raw / "_downloads" / "derm12345_train_part_2.zip", ["train/d_0001.jpg", "train/d_0004.jpg"])
    with pytest.raises(AdapterError):
        f.cmd_members(raw, args, ex, mem)
    write_table(raw / "_downloads" / "derm12345_metadata_train.csv", V21[:-2] + [("d_0042", "P8", "Melanocytic Benign")])
    with pytest.raises(AdapterError):
        f.cmd_members(raw, {**args, "expected_table_rows": 6}, ex, mem)


def _csv_bytes(rows, header=HEADER) -> bytes:
    import io
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(header)
    w.writerows([[i if h == header[0] else p if h == "Patient ID" else "train" if h == "Split" else s
                  if h == "Super Class" else "x" for h in header] for i, p, s in rows])
    return buf.getvalue().encode()


def _zip_bytes(names) -> bytes:
    import io
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for n in names:
            z.writestr(n, b"\xff\xd8\xff" + n.encode())
    return buf.getvalue()


def test_post_stamp_passes_with_the_real_downloader(tmp_path, monkeypatch, lists):
    """The four download passes of derm12345_members' docstring, run by data_engine.download on a synthetic release (the
    HTTP fetch replaced; an approved ledger row made for the test only): version-1.0 non-training ids and stray members
    are never written, every zip is deleted after its listed members, and the adapter then sees only kept images."""
    from data_engine import download as D
    from data_engine import fetchers as FX
    e = copy.deepcopy(E)
    for r in e["source"]["download"]:
        r.pop("md5", None)                               # synthetic bytes: the md5 check is not what this test is about
    v10 = [r for r in V21 if r[0] != MOVED] + [("d_0099", "P7", "Melanocytic Benign")]
    served = {"10736044": _csv_bytes(V21), "10548176": _csv_bytes(v10),
              "10737001": _zip_bytes([f"derm12345_train_part_1/{i}.jpg" for i in ("d_0001", "d_0002", "d_0003", MOVED)]
                                     + ["derm12345_train_part_1/stray_9999.jpg", "__MACOSX/derm12345_train_part_1/._x"]),
              "10737002": _zip_bytes([f"derm12345_train_part_2/{i}.jpg" for i in ("d_0004", "d_0005", "d_0006")])}
    fetched = []

    def fake_fetch(url, out):
        fid = re.search(r"/datafile/(\d+)", url).group(1)
        assert fid in DOWNLOAD_IDS and fid not in NEVER
        fetched.append(fid)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(served[fid])

    mem, ex = tmp_path / "members.json", lists / "derm12345_v1_nontrain.json"
    ex.unlink()                                          # written by the ids step below
    cfg = tmp_path / "fetch_config.yaml"
    cfg.write_text(yaml.safe_dump({"derm12345": {"extract": {**FETCH_BLOCK, "include_from": str(mem)}}}))
    monkeypatch.setattr(FX, "CONFIG", cfg)
    monkeypatch.setattr(D, "fetch_http", fake_fetch)
    monkeypatch.setattr(D, "check_budget", lambda *a, **k: None)
    row = {**row_for(e), "status": "approved", "approved_by": "test", "approved_date": "2026-12-22"}
    led, ents = {EID: row}, {EID: e}
    raw = tmp_path / "raw" / "derm12345"
    run_dl = lambda: D.download_dataset(EID, raw_root=tmp_path / "raw", ledger=led, entries=ents)  # noqa: E731
    e["adapter_args"].update(LOOSE, expected_sub_class_rows=NO_SUB)
    e["adapter_args"].pop("review_max_drop")
    args = {**e["adapter_args"], **LOOSE, "expected_table_rows": len(V21)}

    log = run_dl()                                       # pass 1: the tables; both zips deferred (no list yet)
    assert sorted(fetched) == ["10548176", "10736044"] and len(log["deferred"]) == 2
    f.cmd_ids(raw, args, ex, mem)
    log = run_dl()                                       # pass 2: part 1 fetched, nothing written, kept
    assert fetched[-1] == "10737001" and (raw / "_downloads" / "derm12345_train_part_1.zip").exists()
    assert not list(raw.glob("derm12345_train_part_*/*")) and any("not attempted" in d for d in log["deferred"])
    f.cmd_members(raw, args, ex, mem)
    run_dl()                                             # pass 3: part 1 written and deleted; part 2 fetched and kept
    assert not (raw / "_downloads" / "derm12345_train_part_1.zip").exists()
    assert (raw / "_downloads" / "derm12345_train_part_2.zip").exists()
    f.cmd_members(raw, args, ex, mem)
    run_dl()                                             # pass 4: part 2 written and deleted
    assert not list((raw / "_downloads").glob("*.zip"))
    written = sorted(p.relative_to(raw).as_posix() for p in raw.glob("derm12345_train_part_*/*"))
    assert written == [f"derm12345_train_part_1/{i}.jpg" for i in ("d_0001", "d_0002", "d_0003")] + \
        [f"derm12345_train_part_2/{i}.jpg" for i in ("d_0004", "d_0005", "d_0006")]
    assert fetched.count("10737001") == 1 and fetched.count("10737002") == 1    # each zip transferred once
    e.pop("training_hold", None)
    e["adapter_args"]["expected_table_rows"] = len(V21)
    recs = list(iter_dataset(e, raw, tmp_path / "work", Counter(), source="raw"))
    assert len(recs) == 6 and MOVED not in {Path(r["relpath"]).stem for r in recs}


def test_exclusion_pattern_drops_the_listed_groups_at_shard_build(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "FETCH_LISTS", tmp_path)
    (tmp_path / "x.json").write_text(json.dumps({"ids": [MOVED]}))
    recs = [{"group": "P1", "relpath": "derm12345_train_part_1/d_0001.jpg"},
            {"group": "P6", "relpath": f"derm12345_train_part_2/{MOVED}.jpg"},
            {"group": "P6", "relpath": "derm12345_train_part_2/d_0008.jpg"}]
    e = {"id": EID, "training_exclude": {"ids_file": "x.json", "pattern": f.EXCLUDE_PATTERN}}
    stats = Counter()
    kept = B.apply_exclusions(e, recs, stats)
    assert [r["relpath"] for r in kept] == ["derm12345_train_part_1/d_0001.jpg"]       # the whole patient group goes
    assert re.findall(f.EXCLUDE_PATTERN, f"P1 a/{MOVED}.jpg b/x.y.png ") == [MOVED, "x.y"]


# ---- the registry entry, its ledger row and the fetch_config block ------------------------------------------------------
def test_registry_entry():
    assert validate_entry(E, EID) == []
    a = E["adapter_args"]
    assert E["adapter"] == "custom" and E["source"]["download_group"] == "derm12345" and "role" not in E
    assert E["split"]["use"] == ["train"] and E["split"]["group_key"] == "patient_id" and a["holdout_frac"] == 0.08
    assert [lab["native"] for lab in E["labels"]] == NATIVES and a["columns"]["label"] == ["Super Class"]
    assert [t["type"] for t in E["tasks"]] == ["ungrounded_classification"]   # no counting task (E8 / READY 19)
    assert E["metadata"]["modality"] == "optical imaging" and E["metadata"]["submodality"] == "dermoscopy"
    assert E["license"]["tier"] == "A" and E["license"]["url"] == "https://creativecommons.org/licenses/by/4.0/"
    assert E["license"]["needs_human"].startswith("(0) LEDGER STAMP PENDING") and E["license"]["permission"] is None
    refs = E["source"]["download"]
    ids = [re.search(r"/datafile/(\d+)", r["ref"]).group(1) for r in refs]
    assert set(ids) == DOWNLOAD_IDS and not NEVER & set(ids) and all(r["method"] == "http" for r in refs)
    assert {r["filename"]: r.get("md5") for r in refs if r["filename"].endswith(".zip")} == {
        "derm12345_train_part_1.zip": "22678b59d31da37883159ab5e42679ac",
        "derm12345_train_part_2.zip": "83c043205737fc03f889ba3e65ea835f"}
    assert {r["filename"]: r["bytes"] for r in refs} == {
        "derm12345_metadata_train.csv": 1017351, "derm12345_metadata_train_v1.0.csv": 1018758,
        "derm12345_train_part_1.zip": 2546603585, "derm12345_train_part_2.zip": 2651572884}
    assert all(r["ref"].endswith("?format=original") for r in refs if r["filename"].endswith(".csv"))
    assert a["table"] == "_downloads/derm12345_metadata_train.csv"
    assert a["v1_table"] == "_downloads/derm12345_metadata_train_v1.0.csv"
    assert f.ENTRY_ID == EID and Path(f.ZIPS[0]).name in {r["filename"] for r in refs}


def test_ledger_row_pending_or_human_stamped():
    row = load_ledger()[EID]
    assert row["status"] in ("pending", "approved")
    assert bool(row["approved_by"]) == bool(row["approved_date"]) == (row["status"] == "approved")
    assert row["terms_hash"] == terms_hash(E) and row["host"] == "dataverse.harvard.edu doi.org"
    gen = row_for(E)
    stamp = {"notes", "status", "approved_by", "approved_date"} if row["status"] == "approved" else {"notes"}
    assert {k: row[k] for k in gen if k not in stamp} == {k: str(v) for k, v in gen.items() if k not in stamp}


def test_hold_until_the_version_1_list_is_in_place():
    """The training_hold stays until the comparison has run: then the list exists and training_exclude names it."""
    if (f.EXCLUDE_OUT).exists():
        te = E["training_exclude"]
        assert te["ids_file"] == f.EXCLUDE_OUT.name and te["pattern"] == f.EXCLUDE_PATTERN
    else:
        assert E.get("training_hold") and "training_exclude" not in E
        assert split_phrase(E) == "official training split; holdout by patient"


FETCH_BLOCK = {"include_from": "fetch_lists/derm12345_members.json",
               "exclude": ["__MACOSX", "*/.DS_Store", ".DS_Store", "*/._*", "._*", "*/Thumbs.db", "Thumbs.db"]}


@pytest.mark.skipif(not _extract_cfg("derm12345"), reason="fetch_config block derm12345 not merged yet (handed over at "
                    "/home/prachh/work/mmbu/scratch/v96_prep/fetch_blocks/derm12345_main_class.yaml)")
def test_fetch_config_block():
    cfg = _extract_cfg("derm12345")
    assert cfg == FETCH_BLOCK
    assert Path(f.MEMBERS_OUT).name == Path(cfg["include_from"]).name
    for name in ("__MACOSX/derm12345_train_part_1/._x.jpg", "derm12345_train_part_1/.DS_Store", "._x.jpg"):
        assert _excluded(name, cfg["exclude"]), name
    assert not _excluded("derm12345_train_part_1/d_0001.jpg", cfg["exclude"])


def test_fetch_block_rules_exclude_os_metadata_only():
    for name in ("__MACOSX/a/._x.jpg", "a/.DS_Store", "._x.jpg", "a/Thumbs.db"):
        assert _excluded(name, FETCH_BLOCK["exclude"]), name
    for name in ("derm12345_train_part_2/d_0001.jpg", "d_0001.jpg"):
        assert not _excluded(name, FETCH_BLOCK["exclude"]), name


# ---- real data (skips until the release is on disk) ---------------------------------------------------------------------
RAW = raw_dir(E)


@pytest.mark.skipif(not raw_available(RAW) or not f.EXCLUDE_OUT.exists() or "training_hold" in E,
                    reason="DERM12345 not downloaded and checked yet")
def test_real_release():
    stats = Counter()
    recs = list(iter_dataset(E, RAW, None, stats, source="raw"))
    assert recs and {r["official_split"] for r in recs} == {"train"}
    assert {lab for r in recs for lab in r["labels"]} <= set(NATIVES)
    excluded = set(json.loads(f.EXCLUDE_OUT.read_text())["ids"])
    assert not {Path(r["relpath"]).stem for r in recs} & excluded
