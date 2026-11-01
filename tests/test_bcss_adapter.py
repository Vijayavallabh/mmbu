"""BCSS adapter (data_engine/adapters/custom/bcss.py): pure helpers and one synthetic ROI end to end."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom import bcss as m
from data_engine.adapters.custom import tcga_common as tc

P = {"min_region_area": 16, "max_box_tile_fraction": 0.6, "box_min_purity": 0.5, "max_boxes_per_class": 10,
     "tile_label_purity": 0.9}
VALUES = {1: "tumor", 2: "stroma"}


def test_parse_name():
    assert m.parse_name("TCGA-A1-A0SK-DX1_xmin45749_ymin25055_MPP-0.2500.png") == ("TCGA-A1-A0SK", "A1")
    for bad in ("TCGA-A1-A0SK-DX2_xmin1_ymin2_MPP-0.2500.png", "TCGA-A1-A0SK-DX1_xmin1_ymin2_MPP-0.5000.png",
                "TCGA-A1-A0SK-DX1_xmin1_ymin2_MPP-0.2500.jpg", "x_TCGA-A1-A0SK-DX1_xmin1_ymin2_MPP-0.2500.png"):
        assert m.parse_name(bad) is None


def test_site_rule_official_and_concordance_test_sites():
    test, conc = {"OL", "LL", "E2"}, {"A1", "A7", "AR", "BH", "C8", "OL"}
    assert m.site_rule("OL", test, conc) == "test" and m.site_rule("E2", test, conc) == "test"   # official wins
    assert all(m.site_rule(s, test, conc) == "concordance_test" for s in ("A1", "A7", "AR", "BH", "C8"))
    assert m.site_rule("A2", test, conc) == "train" and m.site_rule("D8", set(), set()) == "train"


def test_grid_partitions_an_axis():
    assert m.grid(2723, 1024, 1280) == [(1, 907), (908, 907), (1815, 907)]      # remainder split around the tiles
    assert m.grid(3000, 1024, 1280) == [(0, 1000), (1000, 1000), (2000, 1000)]
    assert m.grid(1700, 1024, 1280) == [(0, 850), (850, 850)]
    assert m.grid(500, 1024, 1280) == [(0, 500)]                                 # shorter axis: one whole tile
    assert m.grid(1500, 1024, 1280) == [(110, 1280)]                             # capped at max_side, centred
    assert m.grid(0, 1024, 1280) == []


def test_downscale_box_filters_rgb_and_subsamples_mask():
    rgb = Image.fromarray(np.arange(5 * 3 * 3, dtype=np.uint8).reshape(3, 5, 3))
    mask = np.arange(15, dtype=np.uint8).reshape(3, 5)
    small, sm = m.downscale(rgb, mask, 2)
    assert small.size == (2, 1) and sm.tolist() == [[0, 2]]
    assert np.asarray(small)[0, 0].tolist() == np.asarray(rgb)[0:2, 0:2].reshape(-1, 3).mean(0).round().tolist()
    same, sm1 = m.downscale(rgb, mask, 1)
    assert same is rgb and sm1 is mask


def _tile_a() -> np.ndarray:
    lm = np.ones((256, 256), np.uint8)                  # tumor everywhere ...
    lm[100:140, 50:90] = 2                              # ... a 40 x 40 stroma region (a box) ...
    lm[10:13, 10:13] = 2                                # ... and a 9 px stroma speck (below min_region_area)
    return lm


def test_tile_fields_regions_boxes_and_pure_label():
    clean, f = m.tile_fields(_tile_a(), VALUES, P)
    assert f["labels"] == ["tumor"]                     # 97.5% tumor >= tile_label_purity
    assert f["mask_labels"] == ["stroma", "tumor"] and f["mask_values"] == {"1": "tumor", "2": "stroma"}
    assert f["boxes"] == [[50.0, 100.0, 40.0, 40.0]] and f["box_labels"] == ["stroma"]   # tumor box covers the tile
    assert clean[11, 11] == 0 and clean[120, 70] == 2 and clean[0, 0] == 1               # the speck is not a region
    assert f["size"] == [256, 256] and f["inside_roi"] == 1.0
    _, g = m.tile_fields(_tile_a(), VALUES, P, classify=False)
    assert g["labels"] == ["stroma", "tumor"]           # not classified: the region classes (several)


def test_tile_fields_impure_partial_and_empty_tiles():
    lm = np.zeros((100, 100), np.uint8)
    lm[:, :65] = 1
    lm[:, 65:] = 2                                      # 65 / 35: not pure, two region classes
    _, f = m.tile_fields(lm, VALUES, P)
    assert f["labels"] == ["stroma", "tumor"] and f["box_labels"] == ["stroma"]      # tumor box > 0.6 of the tile
    lm[:, 65:] = 0                                      # 65% inside the ROI, one class
    _, g = m.tile_fields(lm, VALUES, P, classify=False)
    assert g["labels"] == [] and g["mask_labels"] == ["tumor"] and g["inside_roi"] == 0.65
    _, h = m.tile_fields(lm, VALUES, P)
    assert h["labels"] == ["tumor"]                     # 100% of the inside pixels
    lm[:] = 7                                           # only a null code (exclude): no region
    assert m.tile_fields(lm, VALUES, P) is None


def test_tile_fields_box_purity_and_cap():
    lm = np.full((200, 200), 1, np.uint8)
    for i in range(12):                                 # 12 separate 8 x 8 stroma squares
        lm[10 + 15 * i: 18 + 15 * i, 5:13] = 2
    rr, cc = np.indices((40, 40))
    lm[150:190, 150:190][rr == cc] = 2                  # a diagonal line: its box is < 50% stroma
    _, f = m.tile_fields(lm, VALUES, {**P, "max_boxes_per_class": 10})
    assert f["box_labels"].count("stroma") == 10        # capped, largest first
    assert all(b[2] == 8.0 and b[3] == 8.0 for b, l in zip(f["boxes"], f["box_labels"]) if l == "stroma")


def test_params_validates_inside_thresholds():
    p = m._params({})
    assert (p["scale"], p["size"], p["min_inside_roi"], p["min_inside_grounded"]) == (2, 1024, 0.75, 0.75)
    assert m._params({"tile": {"min_inside_roi": 0.75, "min_inside_grounded": 0.5}})["min_inside_grounded"] == 0.5
    for bad in ({"min_inside_roi": 0.5, "min_inside_grounded": 0.75}, {"min_inside_grounded": 0.0}):
        with pytest.raises(AdapterError):
            m._params({"tile": bad})


def test_load_codes_reads_the_crlf_table(tmp_path):
    p = tmp_path / "gtruth_codes.tsv"
    p.write_bytes(b"label\tGT_code\r\noutside_roi\t0\r\ntumor\t1\r\nstroma\t2\r\n")
    assert m.load_codes(p) == {0: "outside_roi", 1: "tumor", 2: "stroma"}


# ---- end to end -------------------------------------------------------------------------------------------------------
NAME = "{p}-DX1_xmin1_ymin2_MPP-0.2500.png"
KEEP, TEST_SITE, LISTED, CONCORDANCE = "TCGA-A2-A0CM", "TCGA-OL-A5D6", "TCGA-A2-A04P", "TCGA-AR-A0TP"


def _raw(tmp_path: Path) -> Path:
    raw = tmp_path / "raw"
    rgb_dir, mask_dir = raw / "_fetch/gdrive/rgbs_colorNormalized", raw / "_fetch/gdrive/masks"
    rgb_dir.mkdir(parents=True)
    mask_dir.mkdir(parents=True)
    (raw / "_downloads").mkdir()
    (raw / "_downloads/gtruth_codes.tsv").write_bytes(b"label\tGT_code\r\noutside_roi\t0\r\ntumor\t1\r\nstroma\t2\r\n"
                                                      b"exclude\t7\r\n")
    lm = np.zeros((256, 768), np.uint8)                 # the label map at 0.5 um/px: three 256 px tiles
    lm[:, :256] = _tile_a()                             # tile A: inside, pure tumor + a stroma box
    lm[:, 256:410] = 2                                  # tile B: 60% inside (stroma), grounded only
    lm[0:10, 300:310] = 7
    lm[:, 512:589] = 1                                  # tile C: 30% inside, dropped
    full = np.repeat(np.repeat(lm, 2, axis=0), 2, axis=1)          # the 0.25 um/px release mask
    Image.fromarray(full).save(mask_dir / NAME.format(p=KEEP))
    rng = np.random.default_rng(0)
    Image.fromarray(rng.integers(0, 255, (512, 1536, 3), dtype=np.uint8)).save(rgb_dir / NAME.format(p=KEEP))
    for p in (TEST_SITE, LISTED, CONCORDANCE):          # never opened: not even valid PNG files
        (rgb_dir / NAME.format(p=p)).write_bytes(b"not a png")
        (mask_dir / NAME.format(p=p)).write_bytes(b"not a png")
    (rgb_dir / "notes.png").write_bytes(b"x")
    return raw


def _ctx(raw: Path, list_dir: Path, **over) -> Context:
    digest = hashlib.sha256((list_dir / "list.json").read_bytes()).hexdigest()
    args = {"images_root": "_fetch/gdrive/rgbs_colorNormalized", "masks_root": "_fetch/gdrive/masks",
            "code_table": "_downloads/gtruth_codes.tsv", "mask_values": {"0": None, "1": "tumor", "2": "stroma", "7": None},
            "test_sites": ["OL", "LL", "E2", "EW", "GM", "S3"], "concordance_test_sites": ["A1", "A7", "AR", "BH", "C8"],
            "group_from": "re:(?P<g>TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})-DX1_", "holdout_namespace": "tcga",
            "holdout_frac": 0.08, "test_patients": "list.json", "test_patients_sha256": digest, "scale": 2,
            "tile": {"size": 256, "max_side": 320, "min_inside_roi": 0.75, "min_inside_grounded": 0.5}, **P,
            "jpeg_quality": 95, "workers": 1, **over}
    entry = {"id": "bcss", "labels": [{"native": "tumor"}, {"native": "stroma"}], "split": {"use": ["train", "val"]},
             "source": {"download_group": "bcss"}}
    return Context(entry, raw, raw / "work", args, Counter())


@pytest.fixture
def setup(tmp_path, monkeypatch):
    lists = tmp_path / "lists"
    lists.mkdir()
    (lists / "list.json").write_text(json.dumps({"patients": [TEST_SITE, LISTED], "extra_patients": []}))
    monkeypatch.setattr(tc, "LIST_DIR", lists)
    tc._load_list.cache_clear()
    opened = []
    real_open = Image.open

    def spy(fp, *a, **k):
        opened.append(Path(fp).name if isinstance(fp, (str, Path)) else "<stream>")
        return real_open(fp, *a, **k)
    monkeypatch.setattr(Image, "open", spy)
    return _raw(tmp_path), lists, opened


def test_iter_records_end_to_end(setup):
    raw, lists, opened = setup
    ctx = _ctx(raw, lists)
    recs = list(m.iter_records(ctx))
    assert not any(p in n for n in opened for p in (TEST_SITE, LISTED, CONCORDANCE))   # skipped before any read
    assert ctx.stats["skipped_split:test"] == 1 and ctx.stats["skip:tcga_test_patient"] == 1
    assert ctx.stats["skip:concordance_test_site"] == 1
    assert ctx.stats["skip:unparsed_name"] == 1 and ctx.stats["skip:tile_outside_roi"] == 1
    assert ctx.stats["tiles_partly_outside_roi"] == 1 and ctx.stats["tiles_written"] == 2
    a, b = recs
    stem = NAME.format(p=KEEP)[:-4]
    assert a["relpath"] == f"rgbs_colorNormalized/{NAME.format(p=KEEP)}#x0_y0" and b["relpath"].endswith("#x256_y0")
    assert a["group"] == b["group"] == KEEP and a["official_split"] == "train"
    assert a["split"] == b["split"] == tc.holdout(ctx, KEEP)
    assert a["labels"] == ["tumor"] and a["boxes"] == [[50.0, 100.0, 40.0, 40.0]] and a["box_labels"] == ["stroma"]
    assert b["labels"] == [] and b["mask_labels"] == ["stroma"] and b["boxes"] == [] and b["inside_roi"] == 0.6016
    assert Path(a["image"]) == raw / "_derived/tiles" / f"{stem}__x0_y0.jpg"
    with Image.open(a["image"]) as im:
        assert im.size == (256, 256) and im.mode == "RGB"
    lm = np.asarray(Image.open(a["mask"]))
    assert lm.shape == (256, 256) and lm[120, 70] == 2 and lm[11, 11] == 0 and set(np.unique(lm).tolist()) == {0, 1, 2}
    again = Context(ctx.entry, raw, raw / "work", ctx.args, Counter())
    assert [r["relpath"] for r in m.iter_records(again)] == [a["relpath"], b["relpath"]]
    assert again.stats["roi_cache_hits"] == 1                                # per-ROI cache reused


def test_iter_records_requires_the_concordance_test_sites_key(setup):
    raw, lists, opened = setup
    ctx = _ctx(raw, lists)
    del ctx.args["concordance_test_sites"]
    with pytest.raises(AdapterError, match="concordance_test_sites"):
        list(m.iter_records(ctx))
    assert not opened                                                         # refused before any ROI is read


def test_iter_records_refuses_inconsistent_codes_and_unknown_mask_values(setup):
    raw, lists, _ = setup
    with pytest.raises(AdapterError, match="cover the registry natives"):
        list(m.iter_records(_ctx(raw, lists, mask_values={"0": None, "1": "tumor", "7": None})))
    with pytest.raises(AdapterError, match="disagree with gtruth_codes"):
        list(m.iter_records(_ctx(raw, lists, mask_values={"0": None, "1": "stroma", "2": "tumor", "7": None})))
    mask = raw / "_fetch/gdrive/masks" / NAME.format(p=KEEP)
    arr = np.asarray(Image.open(mask)).copy()
    arr[0, 0] = 9                                                              # a code missing from gtruth_codes.tsv
    Image.fromarray(arr).save(mask)
    with pytest.raises(AdapterError, match=r"mask values \[9\]"):
        list(m.iter_records(_ctx(raw, lists)))
