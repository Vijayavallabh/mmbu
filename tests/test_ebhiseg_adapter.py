"""EBHI-Seg adapter: mask kinds, digits-only case groups from the registry's group_from, and a tiny synthetic run
(soft-edged mask binarized, whole-frame masks -> classification-only records, missing / empty masks and listed
non-H&E images skipped)."""
import copy
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import ebhiseg as m

ENTRY = yaml.safe_load((Path(__file__).resolve().parents[1] / "data_engine/registry/datasets/ebhiseg.yaml").read_text())
CLASSES = sorted(lab["native"] for lab in ENTRY["labels"])


def test_mask_kind():
    fg = np.zeros((4, 4), bool)
    assert m.mask_kind(fg) == "empty"
    fg[0, 0] = True
    assert m.mask_kind(fg) == "grounded"
    fg[:] = True
    assert m.mask_kind(fg) == "whole_frame"
    fg[0, 0] = False                                     # 15 of 16 pixels
    assert m.mask_kind(fg) == "grounded" and m.mask_kind(fg, 0.9) == "whole_frame"


def test_case_number_groups_merge_spelling_variants():
    ctx = Context(ENTRY, Path("/nonexistent"), Path("/nonexistent"), ENTRY["adapter_args"])
    for name, case in [("GT2001837-1-400-001.png", "2001837"), ("GTxc2014131-1-400-005.png", "2014131"),
                       ("GTXC2100732-1-400-008.png", "2100732"), ("GTDC2100256-7-400-002.png", "2100256"),
                       ("GTGT2012149-2-400-001.png", "2012149"), ("GT2012149-2-400-001.png", "2012149")]:
        assert ctx.group(f"EBHI-SEG/Low-grade IN/image/{name}") == case
    with pytest.raises(AdapterError):
        ctx.group("EBHI-SEG/Polyp/image/IMG_0001.png")


def _png(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


def test_end_to_end_whole_frame_and_missing_masks(tmp_path):
    rng = np.random.default_rng(0)
    root = tmp_path / "EBHI-SEG"
    for c in CLASSES:
        (root / c / "image").mkdir(parents=True)
        (root / c / "label").mkdir(parents=True)
    soft = np.zeros((16, 16), np.uint8)
    soft[4:12, 4:12] = 255
    soft[4, 4:12], soft[11, 4:12] = 127, 200             # soft border: row 4 drops out at 128, row 11 stays
    masks = {("Adenocarcinoma", "GT2000001-1-400-001.png"): soft,
             ("Adenocarcinoma", "GTxc2000001-1-400-002.png"): np.full((16, 16), 253, np.uint8),     # single-valued
             ("Adenocarcinoma", "GTXC2000002-1-400-001.png"): np.linspace(164, 255, 256).reshape(16, 16).astype(np.uint8),
             ("Normal", "GT2000003-1-400-001.png"): np.zeros((16, 16), np.uint8),                   # empty
             ("Low-grade IN", "GT2000004-2-400-001.png"): None,                                    # no label file
             ("Polyp", "GTDC2000005-1-400-001.png"): soft,
             ("Normal", "GT2000006-1-400-004.png"): soft}                                         # listed: IHC
    for (c, name), mask in masks.items():
        _png(root / c / "image" / name, rng.integers(0, 255, (16, 16, 3), dtype=np.uint8))
        if mask is not None:
            _png(root / c / "label" / name, mask)
    (root / "Polyp" / "image" / "Thumbs.db").write_bytes(b"x")
    (root / "readme.md").write_text("readme")
    entry = copy.deepcopy(ENTRY)
    entry["adapter_args"]["exclude_images"] = {"Normal/GT2000006-1-400-004.png": "not_he_ihc"}
    st = Counter()
    recs = list(iter_dataset(entry, tmp_path, stats=st, source="raw"))
    assert st["skip:no_mask"] == st["skip:empty_mask"] == st["skip:not_png"] == st["skip:not_he_ihc"] == 1
    assert st["invalid_records"] == 0 and not (tmp_path / "_derived" / "masks_t128" / "Normal").exists()
    assert st["classification_only:whole_frame_mask"] == 2 and len(recs) == 4
    by = {Path(r["relpath"]).name: r for r in recs}
    g = by["GT2000001-1-400-001.png"]
    assert g["relpath"] == "EBHI-SEG/Adenocarcinoma/image/GT2000001-1-400-001.png"
    assert g["labels"] == g["mask_labels"] == ["Adenocarcinoma"] and g["mask_values"] == {"1": "Adenocarcinoma"}
    assert Path(g["mask"]).is_relative_to(tmp_path / "_derived" / "masks_t128")
    lm = np.asarray(Image.open(g["mask"]))
    assert lm.dtype == np.uint8 and set(np.unique(lm).tolist()) == {0, 1} and int(lm.sum()) == 7 * 8
    for name in ("GTxc2000001-1-400-002.png", "GTXC2000002-1-400-001.png"):
        r = by[name]
        assert r["labels"] == ["Adenocarcinoma"] and r["mask"] is None and r["mask_labels"] == [] and not r["boxes"]
    wf = by["GTxc2000001-1-400-002.png"]
    assert wf["group"] == g["group"] == "2000001" and wf["split"] == g["split"]       # one case, one side
    assert by["GTDC2000005-1-400-001.png"]["mask_labels"] == ["Polyp"]
    assert {r["official_split"] for r in recs} == {"train"} and all(r["size"] == [16, 16] for r in recs)


def test_registry_excludes_the_two_ihc_images_and_typos_raise(tmp_path):
    assert ENTRY["adapter_args"]["exclude_images"] == {"Normal/GT2100256-1-400-004.png": "not_he_ihc",
                                                       "Normal/GT2100256-1-400-005.png": "not_he_ihc"}
    root = tmp_path / "EBHI-SEG"
    _png(root / "Normal" / "image" / "GT2100256-1-400-004.png", np.zeros((4, 4, 3), np.uint8))
    with pytest.raises(AdapterError, match="names no image"):        # -005 is missing
        m.excluded_images(ENTRY["adapter_args"], root)
    _png(root / "Normal" / "image" / "GT2100256-1-400-005.png", np.zeros((4, 4, 3), np.uint8))
    assert m.excluded_images(ENTRY["adapter_args"], root) == ENTRY["adapter_args"]["exclude_images"]
    assert m.excluded_images({}, root) == {}


def test_class_folders_must_match_registry(tmp_path):
    for c in CLASSES[:-1] + ["Unknown"]:
        (tmp_path / "EBHI-SEG" / c / "image").mkdir(parents=True)
    with pytest.raises(AdapterError, match="differ from the registry natives"):
        list(iter_dataset(ENTRY, tmp_path, source="raw"))
