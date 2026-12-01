"""African fetal planes (african_fetal_planes): the member-list builder (CSV member -> training images only, layout and row
guards), the adapter on a synthetic release (split from the CSV before any image is opened, centre-scoped patient groups,
no holdout, guards) and the registry entry, fetch_config block and ledger row."""
import copy
import csv
import io
import json
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.fetch_lists import african_fetal_planes_members as M
from data_engine.fetchers import load_config
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_entries, load_ledger, terms_hash

E = yaml.safe_load((DATASETS / "african_fetal_planes.yaml").read_text())
PLANES = ["Fetal abdomen", "Fetal brain", "Fetal femur", "Fetal thorax"]
# (centre, patient, Train, planes): two training and two test patients; patient 1 exists in two centres
PLAN = [("Algeria", 1, "1", [0, 1, 2, 3]), ("Egypt", 1, "1", [0, 2]), ("Algeria", 4, "0", [0, 1]), ("Ghana", 9, "0", [3 - 1])]


def rows(plan=PLAN) -> list[list[str]]:
    out = [M.HEADER]
    for centre, n, train, ks in plan:
        for k in ks:
            out.append([str(n), PLANES[k], train, centre, f"patient{n:03d}_{M.CENTRES[centre]}_plane{k}"])
    return out


def table(rs) -> str:
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(rs)
    return buf.getvalue()


def make_raw(tmp: Path, rs=None, write_test_images=False, extra_image=None) -> Path:
    raw = tmp / "raw"
    rs = rs or rows()
    (raw / "Zenodo_dataset").mkdir(parents=True)
    (raw / "Zenodo_dataset" / "African_planes_database.csv").write_text(table(rs))
    for i, r in enumerate(rs[1:]):
        p = raw / "Zenodo_dataset" / r[3] / f"{r[4]}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        if r[2] == "1":
            Image.fromarray(np.random.default_rng(i).integers(0, 255, (40, 60), dtype=np.uint8)).save(p)
        elif write_test_images:                       # a test image on disk is a directory: opening it would raise
            p.mkdir()
    if extra_image:
        p = raw / "Zenodo_dataset" / extra_image
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.zeros((8, 8), np.uint8)).save(p)
    return raw


def entry(**args) -> dict:
    e = copy.deepcopy(E)
    e["adapter_args"]["expected_counts"] = {"train_images": 6, "train_patients": 2}
    e["adapter_args"]["workers"] = 1
    e["adapter_args"].update(args)
    return e


# ---- member list ---------------------------------------------------------------------------------------------------
def members(rs) -> list[tuple[str, int, bool]]:
    out = [("Zenodo_dataset/", 0, True)]
    for r in rs[1:]:
        out.append((f"Zenodo_dataset/{r[3]}/", 0, True))
        out.append((f"Zenodo_dataset/{r[3]}/{r[4]}.png", 10, False))
    out.append((M.CSV_MEMBER, 100, False))
    return out


def test_member_list_selects_the_csv_and_training_images_only():
    rs = rows()
    keep, counts = M.select(members(rs), table(rs))
    train = sorted(f"Zenodo_dataset/{r[3]}/{r[4]}.png" for r in rs[1:] if r[2] == "1")
    assert keep == sorted([M.CSV_MEMBER] + train) and counts["selected_images"] == 6
    assert counts["patients_train"] == 2 and counts["patients_test"] == 2 and counts["rows_train_0"] == 3


@pytest.mark.parametrize("breakage", ["header", "wrong_patient", "wrong_plane", "both_partitions", "no_row", "no_image",
                                      "odd_member", "odd_folder"])
def test_member_list_guards(breakage):
    rs = rows()
    ms = members(rs)
    if breakage == "header":
        rs[0] = ["Patient_num", "Plane", "Train ", "Center", "Filename"]
    elif breakage == "wrong_patient":
        rs[1][0] = "2"
    elif breakage == "wrong_plane":
        rs[1][1] = "Fetal brain"
    elif breakage == "both_partitions":
        rs[2][2] = "0"
    elif breakage == "no_row":
        rs.pop(1)
    elif breakage == "no_image":
        ms = [m for m in ms if not m[0].endswith(f"{rs[1][4]}.png")]
    elif breakage == "odd_member":
        ms.append(("Zenodo_dataset/Algeria/notes.txt", 5, False))
    elif breakage == "odd_folder":
        ms.append(("Zenodo_dataset/test/", 0, True))
    with pytest.raises(ValueError):
        M.select(ms, table(rs))


def test_member_list_reads_only_the_csv_from_a_streamed_tar(tmp_path):
    rs = rows()
    path = tmp_path / "Zenodo_dataset.tar.xz"
    with tarfile.open(path, "w:xz") as t:
        for name, _, is_dir in members(rs):
            info = tarfile.TarInfo(name.rstrip("/"))
            if is_dir:
                info.type = tarfile.DIRTYPE
                t.addfile(info)
            else:
                data = table(rs).encode() if name == M.CSV_MEMBER else b"\x89PNG not decoded"
                info.size = len(data)
                t.addfile(info, io.BytesIO(data))
    got, text = M.read_archive(path)
    assert text == table(rs) and len(got) == len(members(rs))
    keep, _ = M.select(got, text)
    assert all(r[2] == "1" for r in rs[1:] if f"Zenodo_dataset/{r[3]}/{r[4]}.png" in keep)


# ---- adapter -------------------------------------------------------------------------------------------------------
def test_records_groups_and_no_holdout(tmp_path):
    raw = make_raw(tmp_path, write_test_images=True)
    st = Counter()
    recs = list(iter_dataset(entry(), raw, tmp_path / "work", st, source="raw"))
    assert len(recs) == 6 and st["skipped_split:test"] == 3
    assert {r["official_split"] for r in recs} == {"train"} and {r["split"] for r in recs} == {"train"}
    assert Counter(r["group"] for r in recs) == {"Algeria:1": 4, "Egypt:1": 2}
    by = {r["relpath"]: r for r in recs}
    r = by["Zenodo_dataset/Algeria/patient001_DZA_plane3.png"]
    assert r["labels"] == ["Fetal thorax"] and r["size"] == [60, 40] and r["centre"] == "Algeria"
    assert not any("Ghana" in k or "patient004" in k for k in by)


def test_patients_filed_twice_share_a_group(tmp_path):
    plan = PLAN + [("Algeria", 3, "1", [0, 1]), ("Malawi", 12, "1", [0])]
    raw = make_raw(tmp_path, rows(plan))
    base = raw / "Zenodo_dataset"
    (base / "Algeria/patient003_DZA_plane0.png").write_bytes((base / "Algeria/patient001_DZA_plane0.png").read_bytes())
    st = Counter()
    recs = list(iter_dataset(entry(expected_counts={"train_images": 9, "train_patients": 4}), raw, tmp_path / "work", st,
                             source="raw"))
    g = {r["relpath"].rsplit("/", 1)[1]: r["group"] for r in recs}
    assert g["patient003_DZA_plane1.png"] == g["patient001_DZA_plane3.png"] == "Algeria:1"     # joined, smaller id names it
    assert g["patient012_MWI_plane0.png"] == "Malawi:12" and g["patient001_EGY_plane0.png"] == "Egypt:1"
    assert st["patients_joined"] == 1 and st["near_copy_pairs_across_patients"] == 1
    assert {r["split"] for r in recs} == {"train"}
    assert m_merge({"a": "Malawi:23", "b": "Malawi:12", "c": "Egypt:2"}, [("a", "b", 0.0)]) == \
        {"a": "Malawi:12", "b": "Malawi:12", "c": "Egypt:2"}


def m_merge(groups, pairs):
    from data_engine.adapters.custom.african_fetal_planes import merge_copies
    return merge_copies(groups, pairs)


@pytest.mark.parametrize("breakage", ["header", "plane_index", "missing_train_image", "extra_image", "counts", "partition"])
def test_adapter_guards(tmp_path, breakage):
    rs = rows()
    kw, args = {}, {}
    if breakage == "header":
        rs[0] = ["Patient_num", "Plane", "Train", "Centre", "Filename"]
    elif breakage == "plane_index":
        rs[1][1] = "Fetal brain"                      # file name says plane0 (abdomen)
    elif breakage == "extra_image":
        kw["extra_image"] = "Algeria/patient099_DZA_plane1.png"
    elif breakage == "counts":
        args["expected_counts"] = {"train_images": 7}
    elif breakage == "partition":
        rs[2][2] = "0"                                 # one patient in both partitions
    raw = make_raw(tmp_path, rs, **kw)
    if breakage == "missing_train_image":
        (raw / "Zenodo_dataset/Egypt/patient001_EGY_plane2.png").unlink()
    with pytest.raises(AdapterError):
        list(iter_dataset(entry(**args), raw, tmp_path / "work", Counter(), source="raw"))


# ---- registry, config, ledger --------------------------------------------------------------------------------------
def test_registry_entry_config_and_ledger():
    a = E["adapter_args"]
    assert E["adapter"] == "custom" and E["source"]["download_group"] == "african_fetal_planes"
    assert E["split"]["use"] == ["train"] and a["holdout_frac"] == 0 and a["split_from"] == "col:Train"
    assert a["split_map"] == {"1": "train", "0": "test"} and a["table"] == "Zenodo_dataset/African_planes_database.csv"
    assert {lab["native"] for lab in E["labels"]} == set(PLANES) and set(a["plane_index"].values()) == set(PLANES)
    assert a["expected_counts"] == {"train_images": 217, "train_patients": 61} and a["near_dup_max_dist"] == 0.10
    x = load_config()["african_fetal_planes"]["extract"]
    assert x["manual_reviewed"] is True and x["include_from"] == "fetch_lists/african_fetal_planes_members.json"
    data = json.loads((Path(M.__file__).with_name("african_fetal_planes_members.json")).read_text())
    assert data["n_members"] == len(data["members"]) == 218 and data["counts"]["selected_images"] == 217
    assert M.CSV_MEMBER in data["members"] and data["source"]["archive_md5"] == E["source"]["download"][0]["md5"]
    row = load_ledger()["african_fetal_planes"]
    assert row["status"] == "approved" and row["terms_hash"] == terms_hash(load_entries()["african_fetal_planes"])
    assert_dataset_approved("african_fetal_planes")
