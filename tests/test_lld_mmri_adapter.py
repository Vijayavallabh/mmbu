"""LLD-MMRI adapter on synthetic fixtures: refuses to run without the official split lists, split-list checks (only the
training list's labels are parsed), validation and test cases never opened under the registry's train-only split.use
(user decision 2026-11-27), validation tagged val when split.use includes it, radiological orientation from the affine
(box and mask through the same transform), both modes (lesion_type parts, phase), common canvas across phases,
detection_ok false on every record of both modes (one annotated lesion per patient, audit 2026-11-27: box- and
mask-grounded only, never detection) and the refusal of detection_ok true, the training-only allow list for the hf
route (and the repo paths it lets a snapshot fetch), the registry entries, and, while the raw files are on disk, the
real split lists and the fetched files."""
import copy
import json
import re
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import yaml
from huggingface_hub.utils import filter_repo_objects
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import lld_mmri as m
from data_engine.build_shards import eligible
from data_engine.download import hf_allow_patterns
from data_engine.fetchers import load_config
from data_engine.registry.ledger import DATASETS

LESION = yaml.safe_load((DATASETS / "lld_mmri_lesion_type.yaml").read_text())
PHASE = yaml.safe_load((DATASETS / "lld_mmri_phase.yaml").read_text())
HF_PHASES = ["C-pre", "C+A", "C+V", "C+Delay", "T2WI", "DWI", "InPhase", "OutPhase"]
JSON_PHASE = {"InPhase": "In Phase", "OutPhase": "Out Phase"}
CASES = {"MR101": 3, "MR-102": 6, "MR103": 0, "MR104": 1}          # case key -> category; MR103 validation, MR104 test
LPS = np.diag([-1.0, -1.0, 2.5, 1.0])                               # i runs to the patient's left, j to posterior
BOXES = [{"slice_idx": 2, "x_min": 6.0, "y_min": 5.0, "x_max": 10.0, "y_max": 8.0},
         {"slice_idx": 3, "x_min": 5.0, "y_min": 4.0, "x_max": 8.0, "y_max": 9.0},
         {"slice_idx": 3, "x_min": 7.0, "y_min": 4.0, "x_max": 11.0, "y_max": 9.0},     # repeated slice: united
         {"slice_idx": 4, "x_min": 6.0, "y_min": 5.0, "x_max": 9.0, "y_max": 7.0}]


def _volume(shape=(20, 16, 6), zooms=None):
    img = np.full(shape, 10.0, np.float32)
    lab = np.zeros(shape, np.uint8)
    for b in BOXES:
        i0, j0, i1, j1 = int(b["x_min"]), int(b["y_min"]), int(b["x_max"]), int(b["y_max"])
        img[i0:i1, j0:j1, b["slice_idx"]] = 50.0
        lab[i0:i1, j0:j1, b["slice_idx"]] = 1
    img[0, 0, :] = 200.0                                             # most right-anterior voxel column (LPS)
    return img, lab


def make_raw(tmp: Path, affine=LPS, lists=("train", "val", "test"), unread=("MR103", "MR104")) -> Path:
    """A raw dir in the real layout; the volumes of the `unread` cases are bytes no NIfTI reader accepts (opening one
    would fail the test)."""
    raw = tmp / "raw"
    hf = raw / "_hf" / "wanglab__LLD-MMRI-MedSAM2"
    (hf / "images").mkdir(parents=True)
    (hf / "labels").mkdir(parents=True)
    info = {}
    for case, cat in CASES.items():
        items = []
        for ph in HF_PHASES:
            boxes = [dict(b, area=(b["x_max"] - b["x_min"]) * (b["y_max"] - b["y_min"])) for b in BOXES]
            items.append({"studyUID": "1", "seriesUID": ph, "pixel_spacing": [1.0, 1.0], "slice_spacing": 2.5,
                          "slice_thickness": 2.5, "origin": [0, 0, 0], "phase": JSON_PHASE.get(ph, ph),
                          "annotation": {"num_targets": 1, "lesion": {"0": {"category": cat,
                                                                           "bbox": {"2D_box": boxes, "3D_box": {}}}}}})
            name = f"{case}_{cat}_{ph}"
            if case in unread:                                       # validation / test case: must never be opened
                (hf / "images" / f"{name}_0000.nii.gz").write_bytes(b"held-out volume: never opened")
                (hf / "labels" / f"{name}.nii.gz").write_bytes(b"held-out mask: never opened")
                continue
            img, lab = _volume()
            nib.save(nib.Nifti1Image(img, affine), hf / "images" / f"{name}_0000.nii.gz")
            nib.save(nib.Nifti1Image(lab, affine), hf / "labels" / f"{name}.nii.gz")
        info[case] = items
    cat_info = {v: k for k, v in LESION["adapter_args"]["label_values"].items()}
    ann = {"Annotation_info": info, "Category_info": {**cat_info, "Benign": [0, 2, 4, 5], "Malignant": [1, 3, 6]}}
    (raw / "_downloads").mkdir(parents=True)
    (raw / "_downloads" / "LLD_MMRI_Annotation.json").write_text(json.dumps(ann))
    texts = {"train": "MR101 3\nMR-102 6\n", "val": "MR103 0\n", "test": "MR104 1\n"}      # release format
    for s in lists:
        p = raw / LESION["adapter_args"]["split_lists"][s]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(texts[s])
    return raw


def entry(base, use=None, **over):
    e = copy.deepcopy(base)
    e["adapter_args"].update({"workers": 1, "canvas": 0, "expected_counts": {"train": 2, "val": 1, "test": 1}, **over})
    if use is not None:
        e["split"]["use"] = use
    return e


def run(e, raw, tmp):
    st = Counter()
    return list(iter_dataset(e, raw, tmp / "w", st, source="raw")), st


def test_refuses_without_the_official_lists(tmp_path):
    raw = make_raw(tmp_path, lists=("val", "test"))
    with pytest.raises(AdapterError, match="refusing to run"):
        run(entry(LESION), raw, tmp_path)
    with pytest.raises(AdapterError, match="refusing to run"):
        m.build_allow_list(raw, entry(LESION), tmp_path / "allow.json")
    assert not (tmp_path / "allow.json").exists()


def test_split_list_checks(tmp_path):
    raw = make_raw(tmp_path)
    a = entry(LESION)["adapter_args"]
    _, keys = m.annotation_keys(raw / a["annotation_file"])
    split, train_labels, _ = m.load_splits(raw, a, keys)
    assert split == {"101": "train", "102": "train", "103": "val", "104": "test"} and train_labels == {"101": 3, "102": 6}
    test_list = raw / a["split_lists"]["test"]
    assert m.read_split_list(test_list) == [("104", 1)]
    assert m.read_split_list(test_list, values=False) == [("104", None)]       # load_splits: val / test ids only
    with pytest.raises(AdapterError, match="expected_counts"):
        m.load_splits(raw, {**a, "expected_counts": {"train": 316}}, keys)
    val = raw / a["split_lists"]["val"]
    val.write_text("MR103 0\nMR101 3\n")
    with pytest.raises(AdapterError, match="on the train and the val list"):
        m.load_splits(raw, {**a, "expected_counts": {}}, keys)
    val.write_text("MR103 0\nMR999 0\n")
    with pytest.raises(AdapterError, match="not annotation keys"):
        m.load_splits(raw, {**a, "expected_counts": {}}, keys)
    val.write_text("")
    with pytest.raises(AdapterError, match="cover 3 of the 4"):
        m.load_splits(raw, {**a, "expected_counts": {}}, keys)
    val.unlink()
    (val.parent / "kept_subfolder").mkdir()
    (val.parent / "kept_subfolder" / val.name).write_text("MR103 0\n")          # a copy that kept a sub-folder
    assert m.load_splits(raw, a, keys)[0]["103"] == "val"


def test_lesion_records_orientation_and_guards(tmp_path):
    raw = make_raw(tmp_path)                                         # MR103 (val) and MR104 (test) are unreadable
    assert LESION["split"]["use"] == ["train"]
    recs, st = run(entry(LESION), raw, tmp_path)
    assert st["skipped_split:test"] == 8 and st["skipped_split:val"] == 8
    assert st["volumes:train"] == 16 and not st["volumes:val"]
    assert st["name_k_equals_category"] == 16 and st["train_list_label_equals_category"] == 16
    assert st["agree:volumes"] == 16 and st["agree:median_iou_ge_0.5"] == 16 and not st["agree:swapped_axes_fit_better"]
    assert {r["group"] for r in recs} == {"MR101", "MR-102"}
    names = LESION["adapter_args"]["label_values"]
    for r in recs:
        assert r["labels"] == [names[CASES[r["group"]]]] == r["box_labels"] == r["mask_labels"]
        assert r["official_split"] == "train"
        assert r["count"] is None and r["plane"] == "axial" and r["mask_values"] == {"1": r["labels"][0]}
        # one annotated lesion per patient: the box is a single target, never the slice's complete lesion set
        assert r["detection_ok"] is False and not eligible(r, "detection") and not eligible(r, "counting")
        assert eligible(r, "grounded_box") and eligible(r, "grounded_mask") and eligible(r, "ungrounded_classification")
        part = next(p for p in LESION["adapter_args"]["parts"] if JSON_PHASE.get(p["phase"], p["phase"]) == r["phase"])
        assert r["context_override"] == part["context"]
        mask = np.asarray(Image.open(r["mask"]))
        ys, xs = np.nonzero(mask)
        assert r["boxes"][0] == [xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1]
        assert r["mask_box_iou"] == 1.0
    z3 = [r for r in recs if r["slice_index"] == 3]
    # LPS arrays are already radiological (rows = j, columns = i): the united slice-3 box is x 5..10, y 4..8, and the
    # right-anterior marker voxel sits top-left (patient right on the viewer's left, anterior up)
    assert all(r["boxes"][0] == [5.0, 4.0, 6.0, 5.0] and r["msv_ok"] for r in z3) and len(z3) == 16
    img = np.asarray(Image.open(z3[0]["image"]))
    assert img[0, 0] == img.max() and img.shape == (16, 20)
    # slice 4 (box area 6) is below min_area_frac 0.25 of the largest box (30): not rendered
    assert sum(r["msv_ok"] for r in recs) == 16 and Counter(r["slice_index"] for r in recs) == {2: 16, 3: 16}


def test_validation_is_tagged_val_when_split_use_includes_it(tmp_path):
    raw = make_raw(tmp_path, unread=("MR104",))
    recs, st = run(entry(LESION, use=["train", "val"], parts=[LESION["adapter_args"]["parts"][0]]), raw, tmp_path)
    assert st["skipped_split:test"] == 1 and not st["skipped_split:val"]          # one phase: one test volume
    assert Counter(r["official_split"] for r in recs) == {"train": 4, "val": 2}    # 2 lesion slices per volume
    assert {r["group"] for r in recs if r["official_split"] == "val"} == {"MR103"}


def test_ras_affine_flips_into_radiological_display(tmp_path):
    raw = make_raw(tmp_path, affine=np.diag([1.0, 1.0, 2.5, 1.0]))
    recs, _ = run(entry(LESION, parts=[LESION["adapter_args"]["parts"][0]], workers=2), raw, tmp_path)   # process pool
    z3 = [r for r in recs if r["slice_index"] == 3]
    assert z3 and all(r["boxes"][0] == [20 - 11.0, 16 - 9.0, 6.0, 5.0] for r in z3)   # columns run R -> L, rows A -> P
    img = np.asarray(Image.open(z3[0]["image"]))
    assert img[-1, -1] == img.max()                                  # i = 0 is now the patient's left, j = 0 posterior


def test_phase_mode_common_canvas_and_unlisted_cases(tmp_path):
    raw = make_raw(tmp_path, lists=("train", "val"))                 # no test list: MR104 is unlisted
    hf = raw / "_hf" / "wanglab__LLD-MMRI-MedSAM2"
    coarse = np.full((10, 8, 6), 10.0, np.float32)                   # a coarser DWI matrix with 2 mm pixels
    coarse[2:6, 2:5, :] = 60.0
    nib.save(nib.Nifti1Image(coarse, np.diag([-2.0, -2.0, 2.5, 1.0])), hf / "images" / "MR101_3_DWI_0000.nii.gz")
    ann_path = raw / "_downloads" / "LLD_MMRI_Annotation.json"
    ann = json.loads(ann_path.read_text())
    dwi = next(it for it in ann["Annotation_info"]["MR101"] if it["phase"] == "DWI")
    dwi["pixel_spacing"] = [2.0, 2.0]
    for b in dwi["annotation"]["lesion"]["0"]["bbox"]["2D_box"]:
        b.update(x_min=b["x_min"] / 2, x_max=b["x_max"] / 2, y_min=b["y_min"] / 2, y_max=b["y_max"] / 2)
    ann_path.write_text(json.dumps(ann))
    recs, st = run(entry(PHASE, canvas=64), raw, tmp_path)
    natives = {lab["native"] for lab in PHASE["labels"]}
    assert st["skipped_split:unknown"] == 8 and st["skipped_split:val"] == 8
    assert {l for r in recs for l in r["labels"]} == natives
    assert not st["geom:pixel_spacing_differs_from_annotation"] and not st["skip:annotation_box_outside_volume"]
    assert all(r["size"] == [64, 64] and not r["boxes"] and r["mask"] is None and "context_override" not in r for r in recs)
    assert all(r["detection_ok"] is False and not eligible(r, "detection") for r in recs)
    assert all(Image.open(r["image"]).size == (64, 64) for r in recs)
    assert Counter(r["labels"][0] for r in recs) == {n: 4 for n in natives}        # 2 cases x 2 lesion slices
    assert Counter(r["official_split"] for r in recs) == {"train": 32}


@pytest.mark.parametrize("base", [LESION, PHASE], ids=["lesion_type", "phase"])
def test_detection_ok_true_is_refused_before_any_read(tmp_path, base):
    # a raw dir that does not exist: the refusal comes before the annotation, the split lists or any volume is looked at
    with pytest.raises(AdapterError, match="detection_ok must be false"):
        run(entry(base, detection_ok=True), tmp_path / "no_raw", tmp_path)
    raw = make_raw(tmp_path, lists=("train", "val"))
    one_part = {"parts": [base["adapter_args"]["parts"][0]]} if "parts" in base["adapter_args"] else {}
    recs, _ = run(entry(base, detection_ok=False, **one_part), raw, tmp_path)
    no_key = entry(base, **one_part)
    no_key["adapter_args"].pop("detection_ok", None)                    # without the key: false as well
    recs_default, _ = run(no_key, raw, tmp_path)
    assert recs and len(recs_default) == len(recs) and all(r["detection_ok"] is False for r in recs + recs_default)


def test_allow_list_holds_training_patients_only(tmp_path):
    raw = make_raw(tmp_path)
    out = tmp_path / "allow.json"
    data = m.build_allow_list(raw, entry(LESION), out)
    assert m.ALLOW_SPLITS == ("train",)
    assert json.loads(out.read_text())["ids"] == data["ids"] == ["MR-101", "MR-102", "MR101", "MR102"]
    assert data["patients"] == 2 and data["split_counts"] == {"test": 1, "train": 2, "val": 1}
    assert set(data["sources"]) == set(LESION["adapter_args"]["split_lists"].values())
    # the repo paths a snapshot may fetch (data_engine.download -> huggingface_hub allow_patterns) with the fetch_config
    # templates: the training patients' files only, never a validation / test patient or a case whose id extends one
    hcfg = dict(load_config()["lld_mmri"]["hf"], allow_from="allow.json")
    allow = hf_allow_patterns(tmp_path, hcfg)
    repo = [f"{d}/{c}_{k}_{ph}{'_0000' if d == 'images' else ''}.nii.gz" for d in ("images", "labels")
            for c, k in [*CASES.items(), ("MR1011", 2), ("MR-1021", 2)] for ph in HF_PHASES] + \
           ["LLD_MMRI_Annotation.json", "README.md", ".gitattributes"]
    got = list(filter_repo_objects(repo, allow_patterns=allow))
    assert len(got) == 2 * 2 * 8 and {re.match(r"\w+/(MR-?\d+)_", p).group(1) for p in got} == {"MR101", "MR-102"}


def test_slice_choice_and_box_union():
    boxes = {z: [0, 0, 10 + z, 10] for z in range(20)}
    pick, best = m.choose_slices(boxes, 6, 0.25)
    assert best == 19 and 19 in pick and len(pick) == 6 and pick == sorted(pick)
    assert m.choose_slices({3: [0, 0, 0, 0]}, 6, 0.25) == ([], None)
    item = {"annotation": {"lesion": {"0": {"category": 1, "bbox": {"2D_box": BOXES}}}}}
    assert m.slice_boxes(item)[3] == [5.0, 4.0, 11.0, 9.0]


def test_registry_entries_agree_with_the_module():
    a, b = LESION["adapter_args"], PHASE["adapter_args"]
    assert LESION["adapter"] == PHASE["adapter"] == "custom"
    assert LESION["source"]["download_group"] == PHASE["source"]["download_group"] == "lld_mmri"
    assert a["mode"] == "lesion_type" and b["mode"] == "phase"
    assert set(a["label_values"].values()) == {lab["native"] for lab in LESION["labels"]} and len(a["label_values"]) == 7
    assert set(b["label_values"]) == set(HF_PHASES) == {p["phase"] for p in a["parts"]}
    assert set(b["label_values"].values()) == {lab["native"] for lab in PHASE["labels"]}
    for k in ("split_lists", "expected_counts", "annotation_file", "hf_root", "phase_name_map", "canvas", "pad_square",
              "mri_percentiles", "detection_ok"):
        assert a[k] == b[k], k
    # one annotated lesion per patient (audit 2026-11-27): no record holds a slice's complete lesion set, so both entries
    # declare detection_ok false and list no detection (or counting) task; the single-target box- and mask-grounded
    # tasks stay on the lesion-type entry
    assert a["detection_ok"] is False
    assert [t["type"] for t in LESION["tasks"]] == ["ungrounded_classification", "grounded_box", "grounded_mask"]
    assert [t["type"] for t in PHASE["tasks"]] == ["ungrounded_classification"]
    assert all("detection_ok false" in t["label_source"] for t in LESION["tasks"] if t["type"].startswith("grounded"))
    assert a["expected_counts"] == {"train": 316, "val": 78, "test": 104}
    assert a["split_lists"] == {s: f"_fetch/split_lists/labels/{s}.txt" for s in ("train", "val", "test")}
    # train only (user decision 2026-11-27); the validation set stays documented as the official validation split
    assert LESION["split"]["use"] == PHASE["split"]["use"] == ["train"]
    assert all("78 cases" in e["split"]["official"]["val"] for e in (LESION, PHASE))
    assert load_config()["lld_mmri"]["hf"]["allow_templates"] == ["images/{id}_*", "labels/{id}_*"]
    assert "phase" not in PHASE["question"]["context"].lower().replace("multi-phase", "")     # the answer is not named


# ---- the real files (while they are on disk) ---------------------------------------------------------------------
REAL = m.RAW
REAL_LISTS = (REAL / LESION["adapter_args"]["annotation_file"]).is_file() and \
    all((REAL / p).is_file() for p in LESION["adapter_args"]["split_lists"].values())
ALLOW = REAL / load_config()["lld_mmri"]["hf"]["allow_from"]


@pytest.mark.skipif(not REAL_LISTS, reason="LLD-MMRI split lists not on disk")
def test_real_split_lists():
    a = LESION["adapter_args"]
    ann, keys = m.annotation_keys(REAL / a["annotation_file"])
    split, train_labels, _ = m.load_splits(REAL, a, keys)
    assert Counter(split.values()) == {"train": 316, "val": 78, "test": 104} and set(split) == set(keys)
    assert Counter(keys[d].startswith("MR-") for d in split if split[d] == "train") == {False: 306, True: 10}
    info = ann["Annotation_info"]
    for d, lab in train_labels.items():                              # training-list label = the annotation category
        assert {int(les["category"]) for it in info[keys[d]] for les in it["annotation"]["lesion"].values()} == {lab}
    assert Counter(train_labels.values()) == {0: 50, 1: 37, 2: 34, 3: 32, 4: 34, 5: 29, 6: 100}
    copy_in_zip = REAL / "_fetch/split_lists/labels/Annotation.json"
    if copy_in_zip.is_file():                                        # labels.zip's copy = the HF annotation file
        assert m._sha256(copy_in_zip) == m._sha256(REAL / a["annotation_file"])


@pytest.mark.skipif(not REAL_LISTS or not ALLOW.is_file(), reason="LLD-MMRI allow list not built")
def test_real_allow_list_and_fetched_files_are_training_patients_only():
    a = LESION["adapter_args"]
    _, keys = m.annotation_keys(REAL / a["annotation_file"])
    train = {d for d, s in m.load_splits(REAL, a, keys)[0].items() if s == "train"}
    ids = json.loads(ALLOW.read_text())["ids"]
    assert len(ids) == 2 * 316 and {re.sub(r"\D", "", i) for i in ids} == train
    hf = REAL / a["hf_root"]
    files = [p for sub in ("images", "labels") if (hf / sub).is_dir() for p in (hf / sub).iterdir() if p.is_file()]
    digits = Counter(m.CASE_ID.match(p.name).group(1) for p in files)
    assert set(digits) <= train                                      # no validation or test patient file on disk
    if files:                                                        # complete: 8 images + 8 masks per patient
        assert len(files) == 316 * 16 and set(digits) == train and set(digits.values()) == {16}
