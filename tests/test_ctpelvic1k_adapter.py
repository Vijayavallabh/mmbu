"""CTPelvic1K (ctpelvic1k_pelvic_bones): the member-review rules (only CTPelvic1K training cases that are also in the source's
own training split are written), the layout / never-open guard, the value-to-native mapping with its laterality and
anatomy checks, axial and coronal slicing in radiological display with one box per bone, the registry entry and its ledger
approval, and real-data checks while the release is on disk."""
import copy
import json
import re
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset, raw_available
from data_engine.adapters.custom import ctpelvic1k as m
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_ledger

ENTRY = yaml.safe_load((DATASETS / "ctpelvic1k_pelvic_bones.yaml").read_text())
TRAIN = ENTRY["adapter_args"]["train_cases"]
EXCL = _extract_cfg("ctpelvic1k")["exclude"]
ID_GLOB = re.compile(r"\*(CLINIC_\d{4}|colon_\d{3}|case_\d{5})\*")


# ---- member review (fetch_config ctpelvic1k.extract) ------------------------------------------------------------------
def _members(cid: str) -> list[str]:
    if cid.startswith("CLINIC"):
        return [f"CTPelvic1K_dataset6_data/dataset6_{cid}_data.nii.gz",
                f"ipcai2021_dataset6_Anonymized/dataset6_{cid}_mask_4label.nii.gz"]
    k = "3" if cid.startswith("colon") else "4"
    return [f"CTPelvic1K_dataset{k}_mask_mappingback/dataset{k}_{cid}_mask_4label.nii.gz"]


def test_member_rules_write_exactly_the_training_cases():
    assert _extract_cfg("ctpelvic1k")["manual_reviewed"] is True and _extract_cfg("ctpelvic1k")["into_stem"] is True
    globbed = {g.strip("*") for g in EXCL if ID_GLOB.fullmatch(g)}
    assert len(globbed) == 42 + 94 + 23 and not globbed & {c for v in TRAIN.values() for c in v}
    clinic = [f"CLINIC_{i:04d}" for i in range(1, 104)]
    kept = {c for c in clinic if not any(_excluded(n, EXCL) for n in _members(c))}
    assert kept == set(TRAIN["clinic"]) and len(kept) == 61
    for c in clinic:                                      # data and mask of a case go together
        assert len({_excluded(n, EXCL) for n in _members(c)}) == 1
    for c in TRAIN["msd_task10"] + TRAIN["kits19"]:
        assert not any(_excluded(n, EXCL) for n in _members(c)), c
    for c in sorted(globbed - set(clinic)):
        assert all(_excluded(n, EXCL) for n in _members(c)), c
    for drop in ("CTPelvic1K_dataset6_data.tar.gz", "CTPelvic1K_dataset6_Anonymized_mask.tar.gz",
                 "CTPelvic1K_dataset3_mask_mappingback.tar.gz", "CTPelvic1K_dataset4_mask_mappingback.tar.gz"):
        assert not _excluded(drop, EXCL), drop
    for other in ("CTPelvic1K_dataset7_data.tar.gz", "CTPelvic1K_dataset1_mask_mappingback.tar.gz",
                  "CTPelvic1K_Models.tar.gz", "x/CTPelvic1K_dataset5_mask_mappingback/a.nii.gz"):
        assert _excluded(other, EXCL), other


# ---- synthetic release ---------------------------------------------------------------------------------------------------
X, Y, Z = 48, 40, 36
LPS = np.diag([-1.0, -1.0, 1.0, 1.0])                 # voxel axis 0 grows toward the patient's left (CLINIC headers)


def _volumes(swap: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(image HU, mask) in LPS voxel order with the CLINIC value coding: 2 on the patient's LEFT (high axis-0 index), 3 on the
    right, 1 sacrum in the middle, 4 lumbar vertebrae above it. swap: values 2 and 3 exchanged (fails the side check)."""
    img = np.full((X, Y, Z), -1000, np.int16)
    img[4:44, 4:36, :] = 40
    lab = np.zeros((X, Y, Z), np.uint16)
    lab[20:28, 22:30, 26:35] = 4
    lab[19:29, 24:32, 14:24] = 1
    lab[32:42, 10:30, 4:20] = 3 if swap else 2
    lab[6:16, 10:30, 4:20] = 2 if swap else 3
    img[lab > 0] = 700
    return img, lab


def _save(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(arr, LPS), str(path))


def _paths(raw: Path, cid: str) -> tuple[Path, Path]:
    return (raw / "CTPelvic1K_dataset6_data" / "CTPelvic1K_dataset6_data" / f"dataset6_{cid}_data.nii.gz",
            raw / "CTPelvic1K_dataset6_Anonymized_mask" / "ipcai2021_dataset6_Anonymized" / f"dataset6_{cid}_mask_4label.nii.gz")


def make_raw(tmp: Path, cases=("CLINIC_0003", "CLINIC_0005"), swap=()) -> Path:
    raw = tmp / "raw"
    for cid in cases:
        img, lab = _volumes(cid in swap)
        ip, mp = _paths(raw, cid)
        _save(ip, img)
        _save(mp, lab)
    msd = raw / "CTPelvic1K_dataset3_mask_mappingback" / "CTPelvic1K_dataset3_mask_mappingback"
    _save(msd / "dataset3_colon_008_mask_4label.nii.gz", _volumes()[1])          # a training mask of dataset 3: unused
    (raw / "_downloads").mkdir()
    (raw / "download_log.jsonl").write_text("{}\n")
    return raw


SMALL = {"max_axial": 3, "max_coronal": 2, "min_area_axial": 50, "min_area_coronal": 50, "min_px": 5, "box_min_area": 5,
         "workers": 1}


def _entry(**args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({**SMALL, **args})
    return e


def _run(raw: Path, entry: dict | None = None):
    st = Counter()
    recs = list(iter_dataset(entry or _entry(), raw, raw.parent / "work", st, source="raw"))
    return recs, st


def _centre_x(r: dict, native: str) -> float:
    x, _, w, _ = r["boxes"][r["box_labels"].index(native)]
    return x + w / 2


def test_records_planes_sides_and_boxes(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = _run(raw)
    assert st["cases_sliced"] == 2 and st["unused_masks:msd_task10"] == 1 and not st.get("invalid_records")
    by_plane = Counter(r["plane"] for r in recs)
    assert by_plane == Counter({"axial": 6, "coronal": 4})
    for r in recs:
        assert r["official_split"] == "train" and r["group"] in ("CLINIC_0003", "CLINIC_0005") and r["source"] == "clinic"
        assert r["relpath"] == f"CTPelvic1K_dataset6_data/CTPelvic1K_dataset6_data/dataset6_{r['group']}_data.nii.gz" \
                               f"#{r['plane']}{r['index']}"
        assert r["count"] is None and r["detection_ok"] is True and sorted(r["box_labels"]) == r["mask_labels"] == r["labels"]
        lm = np.asarray(Image.open(r["mask"]))
        assert {r["mask_values"][str(v)] for v in np.unique(lm) if v} == set(r["mask_labels"])
        assert r["size"] == [lm.shape[1], lm.shape[0]] and Image.open(r["image"]).size == tuple(r["size"])
        if {"right_hip", "left_hip"} <= set(r["box_labels"]):          # radiological display: patient's right on the left
            assert _centre_x(r, "right_hip") < r["size"][0] / 2 < _centre_x(r, "left_hip")
    ax = [r for r in recs if r["plane"] == "axial"]
    assert max(r["index"] for r in ax) <= 23                            # nothing above the highest sacrum / hip slice
    assert st["axial_above_pelvis_dropped"] > 0
    cor = [r for r in recs if r["plane"] == "coronal" and {"lumbar_vertebra", "sacrum"} <= set(r["box_labels"])]
    for r in cor:                                                       # superior up
        assert r["boxes"][r["box_labels"].index("lumbar_vertebra")][1] < r["boxes"][r["box_labels"].index("sacrum")][1]
    assert {r["mask_values"].get("2") for r in recs} - {None} == {"left_hip"}
    assert {r["mask_values"].get("3") for r in recs} - {None} == {"right_hip"}


def test_a_case_with_swapped_sides_is_skipped(tmp_path):
    raw = make_raw(tmp_path, swap=("CLINIC_0005",))
    recs, st = _run(raw)
    assert st["skip:laterality"] == 1 and {r["group"] for r in recs} == {"CLINIC_0003"}


def test_unknown_mask_value_raises(tmp_path):
    raw = make_raw(tmp_path, cases=("CLINIC_0003",))
    img, lab = _volumes()
    lab[0:2, 0:2, 0:2] = 5
    _save(_paths(raw, "CLINIC_0003")[1], lab)
    with pytest.raises(ValueError):
        _run(raw)


@pytest.mark.parametrize("damage", ["validation_case", "test_case_mask", "msd_test_case", "loose_top", "loose_inner",
                                    "unpaired", "bad_name"])
def test_layout_and_never_open_guard(tmp_path, damage):
    raw = make_raw(tmp_path)
    img, lab = _volumes()
    if damage == "validation_case":                                    # CLINIC_0001 is a validation case
        ip, mp = _paths(raw, "CLINIC_0001")
        _save(ip, img)
        _save(mp, lab)
    elif damage == "test_case_mask":
        _save(_paths(raw, "CLINIC_0002")[1], lab)
    elif damage == "msd_test_case":                                    # colon_003: CTPelvic1K training, MSD imagesTs
        _save(raw / "CTPelvic1K_dataset3_mask_mappingback" / "CTPelvic1K_dataset3_mask_mappingback" /
              "dataset3_colon_003_mask_4label.nii.gz", lab)
    elif damage == "loose_top":
        (raw / "CTPelvic1K_dataset7_data").mkdir()
    elif damage == "loose_inner":
        (_paths(raw, "CLINIC_0003")[0].parent / "README.txt").write_text("x")
    elif damage == "unpaired":
        _paths(raw, "CLINIC_0005")[1].unlink()
    else:
        _paths(raw, "CLINIC_0005")[0].rename(_paths(raw, "CLINIC_0005")[0].with_name("CLINIC_0005.nii.gz"))
    with pytest.raises(AdapterError):
        _run(raw)


def test_only_the_clinic_source_is_implemented(tmp_path):
    raw = make_raw(tmp_path)
    with pytest.raises(AdapterError):
        _run(raw, _entry(sources=["clinic", "msd_task10"]))
    bad = _entry()
    bad["adapter_args"]["mask_values"] = {1: "sacrum", 2: "right_hip", 3: "right_hip", 4: "lumbar_vertebra"}
    with pytest.raises(AdapterError):
        _run(raw, bad)


# ---- registry entry and ledger --------------------------------------------------------------------------------------------
def test_registry_entry():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "ctpelvic1k"
    assert {int(k): v for k, v in a["mask_values"].items()} == {1: "sacrum", 2: "left_hip", 3: "right_hip",
                                                                 4: "lumbar_vertebra"}
    assert {lab["native"]: lab["target"] for lab in ENTRY["labels"]} == {
        "sacrum": "sacrum", "right_hip": "right hip bone", "left_hip": "left hip bone", "lumbar_vertebra": "lumbar vertebrae"}
    assert a["sources"] == ["clinic"] and not a["status"].startswith("PROPOSED")
    assert {k: len(v) for k, v in TRAIN.items()} == {"clinic": 61, "msd_task10": 61, "kits19": 21}
    assert all(int(c.split("_")[1]) <= 209 for c in TRAIN["kits19"])     # KiTS19 official training range
    assert a["max_axial"] == 12 and a["max_coronal"] == 6 and a["ct_windows"] == [[400, 1800], [500, 2000], [300, 1500]]
    assert ENTRY["split"]["use"] == ["train"] and ENTRY["split"]["group_key"] == "case_id"
    assert [t["type"] for t in ENTRY["tasks"]] == ["grounded_mask", "grounded_box", "detection"]
    lic = ENTRY["license"]
    assert lic["tier"] == "B" and lic["commercial_ok"] is False and "CC BY-NC-SA 4.0" in lic["terms"]


def test_ledger_row_is_approved():
    row = load_ledger()["ctpelvic1k_pelvic_bones"]
    assert row["status"] == "approved" and row["approved_by"] and row["approved_date"]
    assert_dataset_approved("ctpelvic1k_pelvic_bones")


# ---- the real release (while it is on disk) ---------------------------------------------------------------------------------
REAL = raw_dir(ENTRY)
ON_DISK = raw_available(REAL) and (REAL / "CTPelvic1K_dataset6_data").is_dir()


@pytest.mark.skipif(not ON_DISK, reason="CTPelvic1K raw release not on disk")
def test_real_release_holds_training_cases_only():
    files = m.scan_layout(REAL, TRAIN)
    assert {k: sorted(v) for k, v in files.items()} == {
        "clinic_data": sorted(TRAIN["clinic"]), "clinic_mask": sorted(TRAIN["clinic"]),
        "msd_mask": sorted(TRAIN["msd_task10"]), "kits_mask": sorted(TRAIN["kits19"])}
    on_disk = [p.relative_to(REAL).as_posix() for p in REAL.rglob("*.nii.gz") if "_downloads" not in p.parts
               and "_derived" not in p.parts]
    assert len(on_disk) == 61 + 61 + 61 + 21
    assert not [p for p in on_disk if _excluded(p, EXCL)]              # no validation / test / source-test case on disk
    lists = sorted((REAL / "_downloads").glob("*.members.txt"))
    for lst in lists:
        rows = [ln.split("\t") for ln in lst.read_text().splitlines() if not ln.startswith("#")]
        kept = Counter(r[0] for r in rows)["keep"]
        assert kept == {"dataset6": 61, "dataset3": 61, "dataset4": 21}[re.search(r"dataset\d", lst.name).group(0)], lst.name


@pytest.mark.skipif(not ON_DISK, reason="CTPelvic1K raw release not on disk")
def test_real_mask_value_two_lies_on_the_patients_left():
    _, mp = _paths(REAL, "CLINIC_0003")
    lab = np.asanyarray(nib.as_closest_canonical(nib.load(str(mp))).dataobj).astype(np.int16)
    xs = np.arange(lab.shape[0])
    mean_x = {v: float((xs * (lab == v).sum(axis=(1, 2))).sum() / (lab == v).sum()) for v in (2, 3)}
    assert mean_x[2] < mean_x[3]                                         # RAS +x = patient's right: value 2 is the LEFT hip
    assert m._side_checks(lab, {"sacrum": 1, "left_hip": 2, "right_hip": 3, "lumbar_vertebra": 4}) == []


CACHE = Path("/home/prachh/work/mmbu/compact/ctpelvic1k_pelvic_bones")


@pytest.mark.skipif(not (CACHE / "records.jsonl").exists(), reason="ctpelvic1k compact cache not built")
def test_cache_class_counts_and_holdout():
    recs = [json.loads(line) for line in (CACHE / "records.jsonl").read_text().splitlines()]
    assert len(recs) == 1098 and Counter(r["plane"] for r in recs) == Counter({"axial": 732, "coronal": 366})
    assert Counter(lab for r in recs for lab in r["mask_labels"]) == Counter(
        {"right_hip": 995, "left_hip": 985, "sacrum": 684, "lumbar_vertebra": 363})
    assert {r["group"] for r in recs} == set(TRAIN["clinic"]) and all(r["official_split"] == "train" for r in recs)
    held = {r["group"] for r in recs if r["split"] == "holdout"}
    assert held == {"CLINIC_0040", "CLINIC_0045", "CLINIC_0052", "CLINIC_0064", "CLINIC_0066", "CLINIC_0075"}
    assert Counter(r["split"] for r in recs) == Counter({"train": 990, "holdout": 108})
