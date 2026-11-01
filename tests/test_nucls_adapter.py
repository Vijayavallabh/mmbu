"""NuCLS adapter (data_engine/adapters/custom/nucls.py): pure helpers and one synthetic FOV end to end."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom import nucls as m
from data_engine.adapters.custom import tcga_common as tc
from data_engine.adapters.custom import tcga_lists as tl

LV = {"tumor": "tumor", "fibroblast": "fibroblast", "lymphocyte": "lymphocyte", "unlabeled": None}
COLS = ["", "raw_classification", "main_classification", "super_classification", "type", "xmin", "ymin", "xmax", "ymax",
        "coords_x", "coords_y"]


def row(cls, kind, x0, y0, x1, y1, xs="", ys=""):
    return {"": "0", "raw_classification": cls, "main_classification": cls, "super_classification": cls, "type": kind,
            "xmin": str(x0), "ymin": str(y0), "xmax": str(x1), "ymax": str(y1), "coords_x": xs, "coords_y": ys}


ROWS = [row("tumor", "polyline", 20, 20, 40, 40, "20,40,40,20", "20,20,40,40"),       # inside, with a polygon
        row("fibroblast", "rectangle", 50, 30, 60, 50),                               # inside, box only
        row("lymphocyte", "rectangle", 0, 50, 20, 60),                                # half outside: kept, clipped
        row("tumor", "rectangle", 100, 0, 130, 20)]                                    # 17% inside: left out
RECT = (10, 10, 110, 90)


def test_slide_of_and_read_folds(tmp_path):
    assert m.slide_of("TCGA-A2-A04T-DX1_id-5ea40a88ddda7f9b8d9b6be2_left-1_top-2_bottom-3_right-4") == "TCGA-A2-A04T-DX1"
    for bad in ("notes", "TCGA-A2-A04T_id-1", "xTCGA-A2-A04T-DX1_id-1"):
        assert m.slide_of(bad) is None
    for name, slides in (("train.csv", ["TCGA-A2-A04T-DX1", "TCGA-A2-A04Q-DX1"]), ("test.csv", ["TCGA-A1-A0SP-DX1"])):
        (tmp_path / name).write_text(",slide_name,hospital,type,fold\n" +
                                     "".join(f"{i},{s},A2,x,1\n" for i, s in enumerate(slides)))
    assert m.read_folds(tmp_path / "train.csv", tmp_path / "test.csv") == {
        "TCGA-A2-A04T-DX1": "train", "TCGA-A2-A04Q-DX1": "train", "TCGA-A1-A0SP-DX1": "test"}
    (tmp_path / "test.csv").write_text(",slide_name,hospital,type,fold\n0,TCGA-A2-A04T-DX1,A2,test,1\n")
    with pytest.raises(AdapterError, match="both fold lists"):
        m.read_folds(tmp_path / "train.csv", tmp_path / "test.csv")


def test_fov_rect_is_the_bounding_box_of_value_253():
    mask = np.zeros((20, 30, 3), np.uint8)
    mask[5:15, 3:21, 0] = 253
    mask[7:9, 4:6, 0] = 1                               # a nucleus inside the FOV
    assert m.fov_rect(mask) == (3, 5, 21, 15)
    assert m.fov_rect(mask[..., 0]) == (3, 5, 21, 15)
    assert m.fov_rect(np.zeros((4, 4, 3), np.uint8)) is None


def test_nucleus_fields_complete_crop():
    st = Counter()
    f = m.nucleus_fields(ROWS, LV, RECT, "stem", 10, 0.5, st)
    assert f["size"] == [100, 80] and f["detection_ok"] and f["count"] == 1
    assert sorted(zip(f["box_labels"], map(tuple, f["boxes"]))) == [
        ("fibroblast", (40.0, 20.0, 10.0, 20.0)), ("lymphocyte", (0.0, 40.0, 10.0, 10.0)), ("tumor", (10.0, 10.0, 20.0, 20.0))]
    first = f["box_labels"][0]                          # the counted class leads (deterministic tie break)
    assert first == ["fibroblast", "lymphocyte", "tumor"][int(hashlib.sha1(b"stem").hexdigest(), 16) % 3]
    assert f["labels"] == ["fibroblast", "lymphocyte", "tumor"] and f["mask_labels"] == ["tumor"]
    assert f["segments"] == [{"label": "tumor", "segmentation": [[10.0, 10.0, 30.0, 10.0, 30.0, 30.0, 10.0, 30.0]]}]
    assert st["outside_fov"] == 1 and st["boxes_clipped"] == 1


def test_nucleus_fields_incomplete_crops_and_count_cap():
    st = Counter()
    rows = ROWS + [row("unlabeled", "rectangle", 70, 60, 80, 70), row("lymphocyte", "point", 60, 60, 60, 60)]
    f = m.nucleus_fields(rows, LV, RECT, "stem", 10, 0.5, st)
    assert not f["detection_ok"] and f["count"] is None and len(f["boxes"]) == 3   # boxes still serve grounded_box
    assert st["nuclei_unlabeled"] == 1 and st["point_only:lymphocyte"] == 1
    many = [row("tumor", "rectangle", 12 + 8 * i, 12, 18 + 8 * i, 18) for i in range(11)]
    g = m.nucleus_fields(many, LV, RECT, "stem", 10, 0.5, Counter())
    assert g["detection_ok"] and g["count"] is None                # 11 > max_count
    assert m.nucleus_fields(many[:10], LV, RECT, "stem", 10, 0.5, Counter())["count"] == 10
    with pytest.raises(AdapterError, match="raw_classification"):
        m.nucleus_fields([row("mitosis", "rectangle", 20, 20, 30, 30)], LV, RECT, "s", 10, 0.5, Counter())
    with pytest.raises(AdapterError, match="annotation type"):
        m.nucleus_fields([row("tumor", "ellipse", 20, 20, 30, 30)], LV, RECT, "s", 10, 0.5, Counter())


# ---- end to end -------------------------------------------------------------------------------------------------------
KEEP, TEST, LISTED, SITE, UNLISTED = ("TCGA-A2-A04T-DX1", "TCGA-A1-A0SP-DX1", "TCGA-A2-A04Q-DX1", "TCGA-E2-A14N-DX1",
                                      "TCGA-C8-A12K-DX1")
CONCORDANCE = "TCGA-AR-A0TS-DX1"                         # fold-1 train slide of a BCSS concordance-model test patient


def stem(slide):
    return f"{slide}_id-5ea40a88ddda7f9b8d9b6be2_left-1_top-2_bottom-3_right-4"


@pytest.fixture
def setup(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    for d in ("rgb", "csv", "mask", "train_test_splits"):
        (raw / d).mkdir(parents=True)
    folds = {"fold_1_train.csv": [KEEP, LISTED, SITE, CONCORDANCE], "fold_1_test.csv": [TEST]}
    for name, slides in folds.items():
        (raw / "train_test_splits" / name).write_text(",slide_name,hospital,type,fold\n" +
                                                      "".join(f"{i},{s},x,{name[7:-4]},1\n" for i, s in enumerate(slides)))
    rng = np.random.default_rng(0)
    Image.fromarray(rng.integers(0, 255, (100, 120, 3), dtype=np.uint8)).save(raw / "rgb" / f"{stem(KEEP)}.png")
    mask = np.zeros((101, 121, 3), np.uint8)            # one px larger than the rgb, as in the release
    mask[10:90, 10:121, 0] = 253                         # the FOV reaches the mask's last column
    Image.fromarray(mask).save(raw / "mask" / f"{stem(KEEP)}.png")
    with open(raw / "csv" / f"{stem(KEEP)}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, COLS)
        w.writeheader()
        w.writerows(ROWS)
    for s in (TEST, LISTED, SITE, UNLISTED, CONCORDANCE):   # never opened: not even valid files
        for d, ext in (("rgb", "png"), ("mask", "png"), ("csv", "csv")):
            (raw / d / f"{stem(s)}.{ext}").write_bytes(b"\x00garbage")
    lists = tmp_path / "lists"
    lists.mkdir()
    (lists / "list.json").write_text(json.dumps({"patients": [TEST[:12], LISTED[:12]], "extra_patients": []}))
    (lists / "conc.json").write_text(json.dumps({"patients": [CONCORDANCE[:12], "TCGA-C8-A12V"]}))
    monkeypatch.setattr(tc, "LIST_DIR", lists)
    monkeypatch.setattr(tl, "LIST_DIR", lists)
    tc._load_list.cache_clear()
    opened = []
    real_open = Image.open

    def spy(fp, *a, **k):
        opened.append(Path(fp).name)
        return real_open(fp, *a, **k)
    monkeypatch.setattr(Image, "open", spy)
    digest = hashlib.sha256((lists / "list.json").read_bytes()).hexdigest()
    args = {"images_root": "rgb", "tables_root": "csv", "masks_root": "mask",
            "split_lists": {"train": "train_test_splits/fold_1_train.csv", "test": "train_test_splits/fold_1_test.csv"},
            "group_from": r"re:(?P<g>TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})-DX\d_id-", "holdout_namespace": "tcga",
            "holdout_frac": 0.08, "test_patients": "list.json", "test_patients_sha256": digest,
            "concordance_patients": "conc.json",
            "concordance_patients_sha256": hashlib.sha256((lists / "conc.json").read_bytes()).hexdigest(),
            "exclude_sites": ["OL", "LL", "E2", "EW", "GM", "S3"], "label_values": LV, "min_visible": 0.5, "max_count": 10}
    entry = {"id": "nucls", "labels": [{"native": n} for n in ("tumor", "fibroblast", "lymphocyte")],
             "split": {"use": ["train", "val"]}, "source": {"download_group": "nucls"}}
    return Context(entry, raw, raw / "work", args, Counter()), opened


def test_iter_records_end_to_end(setup):
    ctx, opened = setup
    recs = list(m.iter_records(ctx))
    assert not any(s in n for n in opened for s in (TEST, LISTED, SITE, UNLISTED, CONCORDANCE))
    assert ctx.stats["skipped_split:test"] == 1 and ctx.stats["skipped_split:unknown"] == 1
    assert ctx.stats["skip:tcga_test_patient"] == 2                          # LISTED (list) and SITE (exclude_sites)
    assert ctx.stats["skip:bcss_concordance_patient"] == 1                   # CONCORDANCE (concordance_patients)
    (r,) = recs
    assert r["relpath"] == f"rgb/{stem(KEEP)}.png" and r["group"] == KEEP[:12] and r["official_split"] == "train"
    assert r["split"] == tc.holdout(ctx, KEEP[:12]) and r["fov_rect"] == [10, 10, 120, 90]
    assert Path(r["image"]) == ctx.raw / "_derived/fov" / f"{stem(KEEP)}.png" and r["size"] == [110, 80]
    with Image.open(r["image"]) as im:
        assert im.size == (110, 80)
        crop = np.asarray(im)
    src = np.asarray(Image.open(ctx.raw / "rgb" / f"{stem(KEEP)}.png"))
    assert np.array_equal(crop, src[10:90, 10:120])
    assert sorted(r["box_labels"]) == ["fibroblast", "lymphocyte", "tumor"] and r["detection_ok"]


def test_iter_records_enforces_the_pinned_concordance_list(setup):
    ctx, opened = setup
    good = ctx.args["concordance_patients_sha256"]
    ctx.args["concordance_patients_sha256"] = "0" * 64                     # another list than the pinned one
    with pytest.raises(AdapterError, match="sha256"):
        list(m.iter_records(ctx))
    ctx.args["concordance_patients_sha256"] = good
    del ctx.args["concordance_patients"]                                   # dropping the key must not re-admit them
    with pytest.raises(AdapterError, match="concordance_patients"):
        list(m.iter_records(ctx))
    assert not opened                                                      # refused before any file is opened


def test_iter_records_needs_label_values_covering_the_natives(setup):
    ctx, _ = setup
    ctx.args["label_values"] = {"tumor": "tumor", "unlabeled": None}
    with pytest.raises(AdapterError, match="label_values"):
        list(m.iter_records(ctx))
