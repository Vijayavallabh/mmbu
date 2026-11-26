"""DRAC 2022 adapter (lesions / quality / grading modes) and its member list: test-folder refusal, near-duplicate groups
shared by the three entries, the overlap-aware lesion label map, connected-component boxes and detection_ok, the table
checks, the training-only member selection of fetch_lists/drac2022_members, and the registry entries."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import drac2022 as m
from data_engine.fetch_lists import drac2022_members as fl

A, B, C = "A. Segmentation", "B. Image Quality Assessment", "C. Diabetic Retinopathy Grading"
TRAIN = "1. Original Images/a. Training Set"
IRMA, NPA, NV = "Intraretinal Microvascular Abnormalities", "Nonperfusion Areas", "Neovascularization"
QTABLE = "2. Groundtruths/a. DRAC2022_ Image Quality Assessment_Training Labels.csv"
GTABLE = "2. Groundtruths/a. DRAC2022_ Diabetic Retinopathy Grading_Training Labels.csv"
COMMON = {"cluster_roots": [A, B, C], "near_dup_max_dist": 0.39, "holdout_frac": 0.08,
          "split_from": r"re:/(?P<s>a\. Training Set|b\. Testing Set)/",
          "split_map": {"a. Training Set": "train", "b. Testing Set": "test"}}


def _img(path: Path, seed: int, base: np.ndarray | None = None) -> None:
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 255, (64, 64)).astype(np.uint8) if base is None else \
        np.clip(base.astype(int) + rng.integers(-3, 4, base.shape), 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(path)


def _mask(path: Path, boxes) -> None:
    a = np.zeros((64, 64), np.uint8)
    for x0, y0, x1, y1 in boxes:
        a[y0:y1, x0:x1] = 255
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(path)


def make_raw(tmp: Path) -> Path:
    raw = tmp / "raw"
    base = np.random.default_rng(100).integers(0, 255, (64, 64)).astype(np.uint8)
    for root, names in ((A, ["001", "002"]), (B, ["001", "002", "003", "004"]), (C, ["001", "003", "004"])):
        for n in names:
            p = raw / root / TRAIN / f"{n}.png"
            if n == "004":                               # a re-scan of 003 (near-duplicate)
                _img(p, 7, base=base)
            elif n == "003":
                _img(p, 6, base=base)
            else:
                _img(p, int(n))
    gt = raw / A / "2. Groundtruths" / "a. Training Set"
    _mask(gt / f"2. {NPA}" / "001.png", [(0, 0, 40, 40)])
    _mask(gt / f"1. {IRMA}" / "001.png", [(30, 30, 50, 50), (55, 55, 60, 60)])   # overlaps NPA; second part 25 px
    _mask(gt / f"3. {NV}" / "002.png", [(5, 5, 20, 20), (40, 40, 55, 55), (25, 2, 35, 12)])
    (raw / B / "2. Groundtruths").mkdir(parents=True)
    (raw / C / "2. Groundtruths").mkdir(parents=True)
    (raw / B / QTABLE).write_text("image name,image quality level\r\n001.png,2\r\n002.png,1\r\n003.png,0\r\n004.png,2\r\n")
    (raw / C / GTABLE).write_text("image name,DR grade\r\n001.png,0\r\n003.png,2\r\n004.png,1\r\n")
    return raw


def entry(mode: str, **extra) -> dict:
    a = dict(COMMON)
    if mode == "lesions":
        a.update(mode="lesions", root=A, mask_values={1: IRMA, 2: NPA, 3: NV}, paint_order=[2, 1, 3],
                 mask_dirs={f"1. {IRMA}": 1, f"2. {NPA}": 2, f"3. {NV}": 3}, box_min_area=50, max_boxes=10,
                 expected_counts={"train_images": 2})
        labels = [IRMA, NPA, NV]
    elif mode == "quality":
        a.update(mode="quality", root=B, table=QTABLE, image_col="image name", label_col="image quality level",
                 label_codes={0: "Poor quality level", 1: "Good quality level", 2: "Excellent quality level"},
                 expected_counts={"train_images": 4})
        labels = ["Poor quality level", "Good quality level", "Excellent quality level"]
    else:
        a.update(mode="grading", root=C, table=GTABLE, image_col="image name", label_col="DR grade",
                 label_codes={0: "Non-DR", 1: "NPDR", 2: "PDR"}, expected_counts={"train_images": 3, "PDR": 1})
        labels = ["Non-DR", "NPDR", "PDR"]
    a.update(extra)
    return {"id": f"drac2022_{mode}", "adapter": "custom", "adapter_args": a, "source": {"download_group": "drac2022"},
            "split": {"official": {"train": "x", "test": "y"}, "use": ["train"]}, "labels": [{"native": x} for x in labels]}


def run(raw: Path, e: dict, stats: Counter | None = None) -> list[dict]:
    return list(iter_dataset(e, raw, raw.parent / "work", stats if stats is not None else Counter(), source="raw"))


# ---- pure helpers -----------------------------------------------------------------------------------------------
def test_union_find_groups_chains_and_names_smallest():
    d = np.array([[0, .1, .9, .9], [.1, 0, .2, .9], [.9, .2, 0, .9], [.9, .9, .9, 0]])
    assert m.union_find_groups(["a", "b", "c", "d"], d, 0.25) == {"a": "a", "b": "a", "c": "a", "d": "d"}   # a-b-c chain
    assert m.union_find_groups(["a", "b", "c", "d"], d, 0.05) == {"a": "a", "b": "b", "c": "c", "d": "d"}


def test_paint_order_and_boxes():
    big = np.zeros((10, 10), bool)
    big[:6, :6] = True
    thin = np.zeros((10, 10), bool)
    thin[4:8, 4:8] = True
    lm = m.paint_label_map({2: big, 1: thin}, [2, 1, 3])
    assert lm[5, 5] == 1 and lm[0, 0] == 2 and lm[9, 9] == 0
    many = np.zeros((40, 40), bool)
    for i in range(4):
        many[i * 10:i * 10 + 3, 0:3] = True
    boxes, complete = m.class_boxes(many, 1, 3)
    assert len(boxes) == 3 and not complete
    boxes, complete = m.class_boxes(many, 10, 10)
    assert len(boxes) == 0 and complete                  # 9-px parts are below min_area
    assert m.class_boxes(many, 1, 10)[1] and m.class_boxes(many, 1, 10)[0][0] == [0.0, 0.0, 3.0, 3.0]


def test_refuse_test_folders(tmp_path):
    raw = make_raw(tmp_path)
    m.refuse_test_folders(raw / B)
    (raw / B / "1. Original Images" / "b. Testing Set").mkdir()
    with pytest.raises(AdapterError):
        m.refuse_test_folders(raw / B)
    with pytest.raises(AdapterError):
        run(raw, entry("quality"))


# ---- end to end -------------------------------------------------------------------------------------------------
def test_three_modes_share_groups_and_sides(tmp_path):
    raw = make_raw(tmp_path)
    stats = Counter()
    les = run(raw, entry("lesions"), stats)
    qual = run(raw, entry("quality"))
    grad = run(raw, entry("grading"))
    assert len(les) == 2 and len(qual) == 4 and len(grad) == 3
    by = {}
    for r in les + qual + grad:
        name = Path(r["relpath"]).name
        by.setdefault(name, set()).add((r["group"], r["split"]))
    assert all(len(v) == 1 for v in by.values())                     # one group and one side per image name
    assert next(iter(by["004.png"]))[0] == next(iter(by["003.png"]))[0] == "003"   # near-duplicate re-scan joined
    assert {Path(r["relpath"]).name: r["labels"] for r in qual}["003.png"] == ["Poor quality level"]
    assert sorted(r["labels"][0] for r in grad) == ["NPDR", "Non-DR", "PDR"]
    clusters = json.loads((raw / "_derived" / "near_dup_groups.json").read_text())
    assert clusters["clusters"] == {"003": ["003.png", "004.png"]} and clusters["group_key"] == "stem"


def test_lesion_label_map_boxes_and_detection_flag(tmp_path):
    raw = make_raw(tmp_path)
    stats = Counter()
    recs = {Path(r["relpath"]).name: r for r in run(raw, entry("lesions", max_boxes=2), stats)}
    r1, r2 = recs["001.png"], recs["002.png"]
    lm = np.asarray(Image.open(r1["mask"]))
    assert lm[35, 35] == 1 and lm[10, 10] == 2 and lm[57, 57] == 1      # IRMA painted over the nonperfusion area
    assert r1["mask_values"] == {"1": IRMA, "2": NPA} and r1["mask_labels"] == [IRMA, NPA] and r1["labels"] == []
    assert r1["box_labels"] == [IRMA, NPA] and r1["boxes"][0] == [30.0, 30.0, 20.0, 20.0]   # 25-px IRMA part < 50 px
    assert r1["detection_ok"] is True and r1["count"] is None
    assert r2["box_labels"] == [NV, NV] and r2["detection_ok"] is False and stats["boxes_capped:" + NV] == 1
    assert stats["overlap_images"] == 1 and stats["images_with:" + NPA] == 1


@pytest.mark.parametrize("breakage", ["unknown_code", "missing_row", "extra_row", "count", "class_count", "testing_table"])
def test_table_guards(tmp_path, breakage):
    raw = make_raw(tmp_path)
    e = entry("grading")
    t = raw / C / GTABLE
    if breakage == "unknown_code":
        t.write_text("image name,DR grade\r\n001.png,0\r\n003.png,5\r\n004.png,1\r\n")
    elif breakage == "missing_row":
        t.write_text("image name,DR grade\r\n001.png,0\r\n003.png,2\r\n")
    elif breakage == "extra_row":
        t.write_text("image name,DR grade\r\n001.png,0\r\n003.png,2\r\n004.png,1\r\n999.png,1\r\n")
    elif breakage == "count":
        e = entry("grading", expected_counts={"train_images": 611})
    elif breakage == "class_count":
        e = entry("grading", expected_counts={"train_images": 3, "PDR": 70})
    elif breakage == "testing_table":
        e = entry("grading", table="2. Groundtruths/a. DRAC2022_ Diabetic Retinopathy Grading_Testing Labels.csv")
    with pytest.raises(AdapterError):
        run(raw, e)


def test_lesion_guards(tmp_path):
    raw = make_raw(tmp_path)
    _mask(raw / A / "2. Groundtruths" / "a. Training Set" / f"3. {NV}" / "077.png", [(0, 0, 5, 5)])   # no image
    with pytest.raises(AdapterError):
        run(raw, entry("lesions"))
    raw2 = make_raw(tmp_path / "x")
    Image.fromarray(np.full((64, 64), 7, np.uint8)).save(raw2 / A / "2. Groundtruths" / "a. Training Set" / f"3. {NV}" / "002.png")
    with pytest.raises(AdapterError):                     # mask values other than 0/255
        run(raw2, entry("lesions"))


# ---- member list (fetch_lists/drac2022_members.py) --------------------------------------------------------------
def _listing():
    return {A: [(f"{A}/", 0, 0), (f"{A}/{TRAIN}/065.png", 10, 1), (f"{A}/1. Original Images/b. Testing Set/086.png", 11, 2),
                (f"{A}/2. Groundtruths/a. Training Set/3. {NV}/065.png", 3, 3)],
            B: [(f"{B}/{TRAIN}/065.png", 10, 1), (f"{B}/1. Original Images/b. Testing Set/086.png", 11, 2),
                (f"{B}/{QTABLE}", 5, 4)],
            C: [(f"{C}/{TRAIN}/065.png", 10, 1), (f"{C}/{GTABLE}", 5, 5)]}


def test_member_selection_keeps_training_members_only():
    keep, counts, check = fl.select(_listing())
    assert not any("Testing" in k for k in keep) and len(keep) == 6
    assert counts["A:image:test"] == 1 and counts["B:image:test"] == 1 and counts["A:mask:3"] == 1
    assert check["train_names_in_several_zips"] == 1 and check["train_names_with_differing_bytes"] == 0


@pytest.mark.parametrize("breakage", ["unknown_member", "train_is_test_name", "train_is_test_bytes", "orphan_mask"])
def test_member_selection_guards(breakage):
    lst = _listing()
    if breakage == "unknown_member":
        lst[B].append((f"{B}/readme.txt", 1, 9))
    elif breakage == "train_is_test_name":
        lst[C].append((f"{C}/{TRAIN}/086.png", 99, 99))
    elif breakage == "train_is_test_bytes":
        lst[C].append((f"{C}/{TRAIN}/123.png", 11, 2))      # same CRC and size as test image 086
    elif breakage == "orphan_mask":
        lst[A].append((f"{A}/2. Groundtruths/a. Training Set/1. {IRMA}/999.png", 3, 7))
    with pytest.raises(ValueError):
        fl.select(lst)


def test_built_member_list_and_fetch_config():
    data = json.loads(fl.OUT.read_text())
    assert data["n_members"] == len(data["members"]) == 1614
    assert not any("Testing" in n for n in data["members"])
    assert data["counts"]["A:image:train"] == 109 and data["counts"]["B:image:train"] == 665
    assert data["counts"]["C:image:train"] == 611 and data["cross_task_check"]["train_bytes_equal_test_image"] == 0
    from data_engine.fetchers import load_config
    x = load_config()["drac2022"]["extract"]
    assert x["include_from"] == "fetch_lists/drac2022_members.json" and x["range_members"] is True


# ---- registry ---------------------------------------------------------------------------------------------------
def test_registry_entries_agree_with_the_module():
    from data_engine.registry.ledger import DATASETS
    es = {k: yaml.safe_load((DATASETS / f"drac2022_{k}.yaml").read_text())
          for k in ("lesions", "image_quality", "dr_grading")}
    for k, e in es.items():
        a = e["adapter_args"]
        assert e["adapter"] == "custom" and e["source"]["download_group"] == "drac2022"
        assert e["split"]["use"] == ["train"] and "PROPOSED" not in str(a["status"])
        assert a["cluster_roots"] == [A, B, C] and a["near_dup_max_dist"] == 0.39 and a["holdout_frac"] == 0.08
        assert a["split_map"] == {"a. Training Set": "train", "b. Testing Set": "test"}
    les = es["lesions"]["adapter_args"]
    assert {lab["native"] for lab in es["lesions"]["labels"]} == set(les["mask_values"].values()) == {IRMA, NPA, NV}
    assert les["mode"] == "lesions" and les["root"] == A and les["expected_counts"] == {"train_images": 109}
    q, g = es["image_quality"]["adapter_args"], es["dr_grading"]["adapter_args"]
    assert {lab["native"] for lab in es["image_quality"]["labels"]} == set(q["label_codes"].values())
    assert {lab["native"] for lab in es["dr_grading"]["labels"]} == set(g["label_codes"].values())
    assert q["root"] == B and q["table"] == QTABLE and g["root"] == C and g["table"] == GTABLE
    assert g["expected_counts"] == {"train_images": 611, "Non-DR": 329, "NPDR": 212, "PDR": 70}
    assert q["expected_counts"]["train_images"] == 665
