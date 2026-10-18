import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from data_engine.adapters.core import iter_dataset
from data_engine.adapters.masks import components, decode_rle_counts, rle_to_mask, segmentation_to_mask


def _entry(labels, adapter, args, use=("train", "val")):
    return {"id": "toy", "labels": [{"native": l, "target": l, "provenance": "x"} for l in labels],
            "split": {"use": list(use), "group_key": "image"}, "adapter": adapter, "adapter_args": args}


def _img(path: Path, size=(40, 30), value=128):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (value, value, value)).save(path)


def _corrupt(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"not an image or json - must never be read")


def _encode_rle_counts(counts):     # pycocotools rleToString, for round-trip testing
    out = []
    for i, x in enumerate(counts):
        if i > 2:
            x -= counts[i - 2]
        more = True
        while more:
            c = x & 0x1F
            x >>= 5
            more = (x != -1) if (c & 0x10) else (x != 0)
            if more:
                c |= 0x20
            out.append(chr(c + 48))
    return "".join(out)


def test_imagefolder_splits_groups_and_test_exclusion(tmp_path):
    for split in ("train", "val", "test"):
        for cls in ("benign", "malignant"):
            _img(tmp_path / split / cls / f"{split}_{cls}.png")
    stats = Counter()
    recs = list(iter_dataset(_entry(["benign", "malignant"], "imagefolder", {"split_from": "dir"}), tmp_path, stats=stats))
    assert len(recs) == 4 and {r["official_split"] for r in recs} == {"train", "val"}
    assert stats["skipped_split:test"] == 2
    assert {tuple(r["labels"]) for r in recs} == {("benign",), ("malignant",)}
    again = list(iter_dataset(_entry(["benign", "malignant"], "imagefolder", {"split_from": "dir"}), tmp_path))
    assert [r["split"] for r in recs] == [r["split"] for r in again]      # deterministic holdout


def test_imagefolder_unknown_label_is_rejected_not_renamed(tmp_path):
    _img(tmp_path / "a" / "x.png")
    _img(tmp_path / "b" / "y.png")
    stats = Counter()
    recs = list(iter_dataset(_entry(["a"], "imagefolder", {}), tmp_path, stats=stats))
    assert [r["labels"] for r in recs] == [["a"]] and stats["unknown_label:b"] == 1


def test_csv_multilabel_split_lists_and_box_part(tmp_path):
    (tmp_path / "Data_Entry.csv").write_text("Image Index,Finding Labels,Patient ID\n"
                                             "001.png,Effusion|Mass,7\n002.png,No Finding,8\n003.png,Mass,9\n")
    (tmp_path / "BBox.csv").write_text("Image Index,Finding Label,x,y,w,h\n001.png,Mass,5,5,10,8\n003.png,Mass,0,0,4,4\n")
    (tmp_path / "train_val_list.txt").write_text("001.png\n002.png\n")
    (tmp_path / "test_list.txt").write_text("003.png\n")
    for n in ("001", "002"):
        _img(tmp_path / "images" / f"{n}.png")
    _corrupt(tmp_path / "images" / "003.png")
    args = {"image_col": "Image Index", "image_root": "images", "split_from": "lists", "group_from": "col:Patient ID",
            "split_lists": {"train": "train_val_list.txt", "test": "test_list.txt"},
            "parts": [{"table": "Data_Entry.csv", "label_col": "Finding Labels", "multi_sep": "|"},
                      {"table": "BBox.csv", "group_from": "image", "box_cols": ["x", "y", "w", "h"], "box_label_col": "Finding Label"}]}
    stats = Counter()
    recs = list(iter_dataset(_entry(["Effusion", "Mass", "No Finding"], "csv", args), tmp_path, stats=stats))
    cls = [r for r in recs if not r["boxes"]]
    det = [r for r in recs if r["boxes"]]
    assert sorted(tuple(r["labels"]) for r in cls) == [("Effusion", "Mass"), ("No Finding",)]
    assert {r["group"] for r in cls} == {"7", "8"}
    assert len(det) == 1 and det[0]["boxes"] == [[5.0, 5.0, 10.0, 8.0]] and det[0]["size"] == [40, 30]
    assert stats["skipped_split:test"] == 2                                   # 003 in both parts, never opened


def test_coco_polygons_rle_crowd_and_unread_test_json(tmp_path):
    _img(tmp_path / "imgs" / "a.png", size=(20, 10))
    m = np.zeros((10, 20), bool)
    m[2:5, 3:9] = True
    flat = m.T.ravel()                                                       # column-major runs
    runs, cur, n = [], False, 0
    for v in flat:
        if v != cur:
            runs.append(n)
            cur, n = v, 0
        n += 1
    runs.append(n)
    rle = {"size": [10, 20], "counts": _encode_rle_counts(runs)}
    assert decode_rle_counts(rle["counts"]) == runs and (rle_to_mask(rle) == m).all()
    data = {"images": [{"id": 1, "file_name": "a.png", "width": 20, "height": 10}],
            "categories": [{"id": 1, "name": "tool"}, {"id": 2, "name": "organ"}],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 1, "bbox": [3, 2, 6, 3], "segmentation": rle, "iscrowd": 0},
                {"id": 2, "image_id": 1, "category_id": 2, "bbox": [0, 0, 5, 5], "segmentation": [[0, 0, 4, 0, 4, 4, 0, 4]], "iscrowd": 0},
                {"id": 3, "image_id": 1, "category_id": 2, "bbox": [10, 0, 30, 30], "segmentation": [], "iscrowd": 1}]}
    (tmp_path / "ann").mkdir()
    (tmp_path / "ann" / "instances_train.json").write_text(json.dumps(data))
    _corrupt(tmp_path / "ann" / "instances_test.json")
    args = {"annotations": "ann/*.json", "images_root": "imgs", "segmentation": True,
            "split_from": r"re:instances_(?P<s>[a-z]+)\.json"}
    stats = Counter()
    recs = list(iter_dataset(_entry(["tool", "organ"], "coco", args), tmp_path, stats=stats))
    assert len(recs) == 1 and stats["skip:crowd_annotation"] == 1 and stats["skipped_split:test"] == 1
    r = recs[0]
    assert r["box_labels"] == ["tool", "organ"] and r["count"] == 2
    seg = segmentation_to_mask(r["segments"][0]["segmentation"], 20, 10)
    assert seg.sum() == 18 and components(seg.astype(int), 1) == [(3, 2, 6, 3)]


def test_yolo_normalized_to_pixel_xywh(tmp_path):
    _img(tmp_path / "images" / "train" / "a.png", size=(100, 80))
    (tmp_path / "labels" / "train").mkdir(parents=True)
    (tmp_path / "labels" / "train" / "a.txt").write_text("0 0.5 0.5 0.5 0.25\n1 0.1 0.1 0.3 0.1 0.3 0.3\n")
    (tmp_path / "data.yaml").write_text("names: [fracture, plate]\n")
    _img(tmp_path / "images" / "test" / "b.png")
    args = {"images_root": "images", "data_yaml": "data.yaml", "split_from": "dir"}
    recs = list(iter_dataset(_entry(["fracture", "plate"], "yolo", args), tmp_path))
    assert len(recs) == 1
    b0, b1 = recs[0]["boxes"]
    assert b0 == [25.0, 30.0, 50.0, 20.0]
    assert b1 == pytest.approx([10.0, 8.0, 20.0, 16.0])
    assert recs[0]["segments"][0]["label"] == "plate"


def test_image_mask_binarized_components_and_unread_test_mask(tmp_path):
    _img(tmp_path / "train" / "images" / "p1.png", size=(32, 24))
    mask = np.zeros((24, 32), np.uint8)
    mask[2:6, 2:8] = 250                 # component 1 (24 px)
    mask[10:20, 15:30] = 255             # component 2 (150 px)
    mask[22, 0] = 255                    # speck below min_area
    (tmp_path / "train" / "masks").mkdir(parents=True)
    Image.fromarray(mask).save(tmp_path / "train" / "masks" / "p1.png")
    _img(tmp_path / "test" / "images" / "p2.png", size=(32, 24))
    _corrupt(tmp_path / "test" / "masks" / "p2.png")
    args = {"images_root": ".", "image_glob": "*/images/*", "mask_name": "../masks/{stem}.png", "binarize": 128,
            "mask_values": {1: "polyp"}, "min_area": 4, "split_from": "dir"}
    stats = Counter()
    recs = list(iter_dataset(_entry(["polyp"], "image_mask", args), tmp_path, stats=stats))
    assert len(recs) == 1 and stats["skipped_split:test"] == 1
    r = recs[0]
    assert r["boxes"] == [[15.0, 10.0, 15.0, 10.0], [2.0, 2.0, 6.0, 4.0]] and r["mask_labels"] == ["polyp"]
    assert r["mask_values"] == {"1": "polyp"} and r["count"] == 2


def test_image_mask_color_coded(tmp_path):
    _img(tmp_path / "img" / "f.png", size=(16, 16))
    rgb = np.zeros((16, 16, 3), np.uint8)
    rgb[0:4, 0:4] = (255, 0, 0)
    rgb[8:16, 8:16] = (0, 254, 1)        # near-green (tolerance)
    (tmp_path / "lab").mkdir()
    Image.fromarray(rgb).save(tmp_path / "lab" / "f.png")
    args = {"images_root": "img", "masks_root": "lab", "mask_colors": {"255,0,0": "grasper", "0,255,0": "liver"},
            "color_tol": 3, "min_area": 1}
    recs = list(iter_dataset(_entry(["grasper", "liver"], "image_mask", args), tmp_path))
    assert recs[0]["mask_labels"] == ["grasper", "liver"]
    assert dict(zip(recs[0]["box_labels"], recs[0]["boxes"])) == {"grasper": [0.0, 0.0, 4.0, 4.0], "liver": [8.0, 8.0, 8.0, 8.0]}


def test_nifti_seg_orientation_spacing_and_masks(tmp_path):
    nib = pytest.importorskip("nibabel")
    X, Y, Z = 20, 24, 10
    vol = 100 + 10 * np.random.default_rng(0).random((X, Y, Z)).astype(np.float32)   # tissue-like background
    lab = np.zeros((X, Y, Z), np.int16)
    lab[4:10, 6:12, 3:7] = 1
    vol[X - 1, Y - 1, :] = 1000.0        # patient right-anterior corner
    affine = np.diag([1.0, 1.0, 3.0, 1.0])
    (tmp_path / "imagesTr").mkdir()
    (tmp_path / "labelsTr").mkdir()
    nib.save(nib.Nifti1Image(vol, affine), tmp_path / "imagesTr" / "case1_0000.nii.gz")
    nib.save(nib.Nifti1Image(lab, affine), tmp_path / "labelsTr" / "case1.nii.gz")
    args = {"images": "imagesTr/*.nii.gz", "label_pair": {"from": "imagesTr", "to": "labelsTr", "strip_suffix": "_0000"},
            "mask_values": {1: "kidney"}, "intensity": "mri", "axes": ["axial", "coronal"], "max_slices": 3,
            "min_area": 1, "box_min_area": 1, "group_from": r"re:(?P<g>case\d+)"}
    recs = list(iter_dataset(_entry(["kidney"], "nifti_seg", args), tmp_path, work_dir=tmp_path / "work"))
    ax = [r for r in recs if "#axial" in r["relpath"]]
    co = [r for r in recs if "#coronal" in r["relpath"]]
    assert len(ax) == 3 and len(co) == 3 and {r["group"] for r in recs} == {"case1"}
    img = np.asarray(Image.open(ax[0]["image"]))
    assert img.shape == (Y, X) and img[0, 0] == 255                     # anterior up, patient right on the left
    # axial box: rows = Y-1-y, cols = X-1-x  ->  x 4..9 -> cols 10..15, y 6..11 -> rows 12..17
    assert ax[0]["boxes"] == [[10.0, 12.0, 6.0, 6.0]]
    cimg = np.asarray(Image.open(co[0]["image"]))
    assert cimg.shape == (Z * 3, X)                                      # 3 mm slices resampled to square pixels
    m = np.asarray(Image.open(co[0]["mask"]))
    assert set(np.unique(m)) == {0, 1} and m.shape == cimg.shape


def test_holdout_shared_across_label_spaces_of_one_download(tmp_path):
    for cls in ("a", "b"):
        for i in range(40):
            _img(tmp_path / cls / f"{cls}{i}.png")
    e1 = _entry(["a", "b"], "imagefolder", {"holdout_frac": 0.3})
    e2 = dict(_entry(["a", "b"], "imagefolder", {"holdout_frac": 0.3}), id="toy_other_space")
    for e in (e1, e2):
        e["source"] = {"download_group": "toygroup"}
    h1 = {r["relpath"] for r in iter_dataset(e1, tmp_path) if r["split"] == "holdout"}
    h2 = {r["relpath"] for r in iter_dataset(e2, tmp_path) if r["split"] == "holdout"}
    assert h1 and h1 == h2


def test_image_mask_rgb_grey_label_mask_is_stored_single_channel(tmp_path):
    _img(tmp_path / "img" / "f.png", size=(16, 12))
    lab = np.zeros((12, 16, 3), np.uint8)
    lab[0:6, 0:8] = 21                                   # class id repeated in all three channels
    lab[6:12, 8:16] = 255                                # boundary value mapped to no label
    (tmp_path / "msk").mkdir()
    Image.fromarray(lab).save(tmp_path / "msk" / "f_watershed_mask.png")
    args = {"images_root": "img", "masks_root": "msk", "mask_name": "{stem}_watershed_mask.png",
            "mask_values": {21: "liver", 255: None}, "min_area": 1}
    (r,) = list(iter_dataset(_entry(["liver"], "image_mask", args), tmp_path, work_dir=tmp_path / "work"))
    m = np.asarray(Image.open(r["mask"]))
    assert m.ndim == 2 and set(np.unique(m)) == {0, 21, 255} and r["mask_labels"] == ["liver"]
    assert r["boxes"] == [[0.0, 0.0, 8.0, 6.0]]
