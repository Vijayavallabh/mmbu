"""CAMELYON17 adapter (data_engine/adapters/custom/camelyon17.py) on synthetic level files, masks, XMLs and stage
tables; the http tiff_levels branch of data_engine.download (fake HEAD and level fetcher, no network); the parallel span
fetch and keep_description of data_engine.fetchers.tiff_levels_fetch; and the registry entry's consistency."""
import io
import json
import struct
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from data_engine import download as D
from data_engine import fetchers as F
from data_engine.adapters import core
from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom import camelyon17 as m

TILE = 64
W0 = H0 = 4096                       # virtual level 0 at 0.25 um/px; the level file holds 4x (1024 px) and 8x (512 px)
TUMOR = [(1000.0, 1000.0), (2600.0, 1000.0), (2600.0, 2600.0), (1000.0, 2600.0)]
HOLE = [(1500.0, 1500.0), (1700.0, 1500.0), (1700.0, 1700.0), (1500.0, 1700.0)]
PINK, PURPLE = (230, 150, 200), (120, 60, 160)


def _e(typ, vals, fmt):
    return [typ, len(vals), struct.pack(f"<{len(vals)}{fmt}", *vals), None]


def _rgb_tags(w, h, res=None):
    t = {256: _e(4, [w], "I"), 257: _e(4, [h], "I"), 258: _e(3, [8, 8, 8], "H"), 259: _e(3, [1], "H"),
         262: _e(3, [2], "H"), 277: _e(3, [3], "H"), 284: _e(3, [1], "H"), 322: _e(3, [TILE], "H"), 323: _e(3, [TILE], "H")}
    if res:
        t[282] = [5, 1, struct.pack("<II", res, 1), None]
        t[296] = _e(3, [3], "H")
    return t


def _gray_tags(w, h):
    t = {256: _e(4, [w], "I"), 257: _e(4, [h], "I"), 258: _e(3, [8], "H"), 259: _e(3, [1], "H"), 262: _e(3, [1], "H"),
         277: _e(3, [1], "H"), 322: _e(3, [TILE], "H"), 323: _e(3, [TILE], "H")}
    return t


def _tiles(a, empty_white=False):
    h, w = a.shape[:2]
    ch = a.shape[2] if a.ndim == 3 else 1
    out = []
    for y in range(0, h, TILE):
        for x in range(0, w, TILE):
            part = a[y:y + TILE, x:x + TILE]
            if empty_white and (part == 255).all():
                out.append(b"")                                      # sparse tile
                continue
            t = np.zeros((TILE, TILE, ch) if ch > 1 else (TILE, TILE), np.uint8)
            t[:part.shape[0], :part.shape[1]] = part
            out.append(t.tobytes())
    return out


def _scene(ds: int, tumor=True) -> np.ndarray:
    """RGB view of the virtual slide at downsample ds: tissue (pink) over x 200-3900, tumour (purple) in TUMOR minus
    HOLE, glass (white) elsewhere."""
    n = W0 // ds
    a = np.full((n, n, 3), 255, np.uint8)
    c = (np.arange(n) + 0.5) * ds
    xx, yy = np.meshgrid(c, c)
    a[(xx > 200) & (xx < 3900) & (yy > 200) & (yy < 3900)] = PINK
    if tumor:
        inside = (xx > 1000) & (xx < 2600) & (yy > 1000) & (yy < 2600) & ~((xx > 1500) & (xx < 1700) & (yy > 1500) & (yy < 1700))
        a[inside] = PURPLE
    return a


def _write_slide(raw: Path, stem: str, tumor=True, philips=False):
    d = raw / "_downloads"
    d.mkdir(parents=True, exist_ok=True)
    levels = []
    ifds = []
    for ds in (4, 8):
        a = _scene(ds, tumor)
        ifds.append((_rgb_tags(a.shape[1], a.shape[0], None if philips else 40000), _tiles(a, empty_white=True)))
        levels.append({"ifd": len(levels) + 2, "size": [a.shape[1], a.shape[0]], "downsample": [ds, ds], "tile": [TILE, TILE]})
    (d / f"{stem}.levels.tif").write_bytes(F.tiff_subset_bytes("<", ifds))
    meta = {"source": f"https://camelyon-dataset.s3.amazonaws.com/CAMELYON17/images/{stem}.tif", "level0": [W0, H0],
            "level0_resolution": {} if philips else {"x_resolution": 40000.0, "y_resolution": 40000.0, "resolution_unit": 3},
            "levels": levels}
    if philips:
        meta["level0_description"] = ('<DataObject><Attribute Name="DICOM_PIXEL_SPACING" PMSVR="IDoubleArray">'
                                      '"0.00025" "0.00025"</Attribute></DataObject>')
    (d / f"{stem}.levels.json").write_text(json.dumps(meta))


def _write_mask(raw: Path, stem: str, tumor=True, shift=0):
    """Mask TIFF pages at 16x and 4x: 1 = tissue, 2 = tumour (optionally shifted by `shift` level-0 px)."""
    pages = []
    for ds in (4, 16):
        n = W0 // ds
        c = (np.arange(n) + 0.5) * ds
        xx, yy = np.meshgrid(c, c)
        a = np.zeros((n, n), np.uint8)
        a[(xx > 200) & (xx < 3900) & (yy > 200) & (yy < 3900)] = 1
        if tumor:
            x = xx - shift
            inside = (x > 1000) & (x < 2600) & (yy > 1000) & (yy < 2600) & ~((x > 1500) & (x < 1700) & (yy > 1500) & (yy < 1700))
            a[inside] = 2
        pages.append((_gray_tags(n, n), _tiles(a)))
    p = raw / "_fetch" / "s3" / f"{stem}_mask.tif"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(F.tiff_subset_bytes("<", pages))


def _xml(groups_polys) -> str:
    out = ['<?xml version="1.0"?>', "<ASAP_Annotations>", "<Annotations>"]
    for i, (g, pts) in enumerate(groups_polys):
        out.append(f'<Annotation Name="Annotation {i}" Type="Polygon" PartOfGroup="{g}" Color="#F4FA58"><Coordinates>')
        out += [f'<Coordinate Order="{k}" X="{x}" Y="{y}" />' for k, (x, y) in reversed(list(enumerate(pts)))]
        out.append("</Coordinates></Annotation>")
    out += ["</Annotations>", '<AnnotationGroups><Group Name="Tumor" PartOfGroup="None" Color="#FF0000"><Attributes />'
            "</Group></AnnotationGroups>", "</ASAP_Annotations>"]
    return "\n".join(out)


def _stages(raw: Path, rows):
    lines = ["patient,stage"] + [f"{k},{v}" for k, v in rows]
    (raw / "_downloads").mkdir(parents=True, exist_ok=True)
    (raw / "_downloads" / "stage_labels.csv").write_bytes(("\r\n".join(lines) + "\r\n").encode())


ARGS = {"slides_root": "_downloads", "stages_table": "_downloads/stage_labels.csv", "xml_root": "_fetch/s3",
        "masks_root": "_fetch/s3", "expected_slides": {"annotated": 1, "negative": 1},
        "xml_groups": {"Tumor": "tumor", "Exclusion": "exclusion"}, "label_values": {"Tumor": "Tumor", "negative": "negative"},
        "mask_values": {"1": "Tumor"}, "group_from": r"re:(?P<g>patient_\d{3})_node_\d",
        "patch": {"size": 64, "mpp": 1.0}, "detection_patch": {"size": 64, "mpp": 2.0}, "min_area": 16,
        "min_component_diameter_mm": 0.05, "detection_margin": 8, "max_boxes": 10, "min_center_dist": 16,
        "map_downsample": 16, "mask_check_downsample": 4, "mask_check_max_px": 10_000_000, "mask_check_min_agreement": 0.95,
        "mask_check_max_outside_px": 0, "mask_check_min_side": 200, "tissue_min_frac": 0.5, "tissue_min_saturation": 0.07,
        "tumor_min_frac": 0.5, "mask_frac": [0.05, 0.95],
        "sampling": {"tumor": 5, "mask": 4, "detection": 3, "negative": 5, "attempts": 300, "negative_attempts": 200}}
ENTRY = {"id": "camelyon17_tumor", "source": {"download_group": "camelyon17"}, "split": {"use": ["train"]},
         "labels": [{"native": "Tumor"}, {"native": "negative"}]}


def _dataset(tmp_path, stage="macro", philips=False, shift=0) -> Path:
    raw = tmp_path / "camelyon17"
    _write_slide(raw, "patient_001_node_0", philips=philips)
    _write_mask(raw, "patient_001_node_0", shift=shift)
    (raw / "_fetch" / "s3" / "patient_001_node_0.xml").write_text(_xml([("Tumor", TUMOR), ("Exclusion", HOLE)]))
    _write_slide(raw, "patient_002_node_1", tumor=False)
    _write_mask(raw, "patient_002_node_1", tumor=False)
    _stages(raw, [("patient_001.zip", "pN2"), ("patient_001_node_0.tif", stage), ("patient_002_node_1.tif", "negative"),
                  ("patient_002_node_2.tif", "itc")])
    return raw


def _run(raw: Path, args=None):
    stats = Counter()
    ctx = Context(ENTRY, raw, raw.parent / "work", dict(args or ARGS), stats)
    recs = list(m.iter_records(ctx))
    return recs, stats


# ---- pure helpers ---------------------------------------------------------------------------------------------------------
def test_nominal_downsample_accepts_floor_and_tile_padding():
    assert m.nominal_downsample(96651, 24162, 512) == 4.0                 # floored
    assert m.nominal_downsample(160256, 40448, 512) == 4.0                # Philips: padded to whole tiles (3.962 by width)
    assert m.nominal_downsample(160256, 20480, 512) == 8.0                # 7.825 by width
    assert m.nominal_downsample(152064, 18944, 512) == 8.0                # Philips level 0 padded too (8.027 by width)
    assert m.nominal_downsample(184320, 1024, 512) == 256.0               # a tiny padded level: 180x by width
    assert m.nominal_downsample(96651, 23000, 512) is None                # neither


def test_mpp_from_tags_and_philips_xml():
    assert m.mpp_from_meta({"level0_resolution": {"x_resolution": 41136.38, "resolution_unit": 3}}) == pytest.approx(0.2431, 1e-3)
    desc = '<Attribute Name="DICOM_PIXEL_SPACING" PMSVR="IDoubleArray">"0.000243" "0.000243"</Attribute>'
    assert m.mpp_from_meta({"level0_resolution": {}, "level0_description": desc}) == pytest.approx(0.243)
    assert m.mpp_from_meta({"level0_resolution": {}}) is None


def test_read_stages_rules(tmp_path):
    _stages(tmp_path, [("patient_000.zip", "pN0"), ("patient_000_node_0.tif", "negative"), ("patient_099_node_4.tif", "macro")])
    assert m.read_stages(tmp_path / "_downloads" / "stage_labels.csv") == {"patient_000_node_0": "negative",
                                                                          "patient_099_node_4": "macro"}
    for bad in ([("patient_100_node_0.tif", "negative")], [("patient_100.zip", "pN0")], [("patient_001_node_0.tif", "huge")],
                [("slide.tif", "negative")]):
        _stages(tmp_path, bad)
        with pytest.raises(AdapterError):
            m.read_stages(tmp_path / "_downloads" / "stage_labels.csv")


def test_detection_fields_rules():
    p = {"max_boxes": 10, "min_area": 16, "min_component_diameter_mm": 0.05}
    region = np.zeros((84, 84), bool)                     # 64 px patch + 10 px margin, 2 um/px: 0.05 mm = 25 px diameter
    region[20:50, 20:50] = True                           # 30 x 30 px component
    boxes, why = m.detection_fields(region, 10, 64, 2.0, p)
    assert why is None and boxes == [[10.0, 10.0, 30.0, 30.0]]
    small = region.copy()
    small[60:63, 60:63] = True                            # isolated 9 px component: ITC-sized
    assert m.detection_fields(small, 10, 64, 2.0, p) == ([], "small_component")
    sliver = np.zeros((84, 84), bool)
    sliver[0:84, 72:84] = True                            # reaches the context border, 2 px inside the patch
    assert m.detection_fields(sliver, 10, 64, 2.0, {**p, "min_area": 200}) == ([], "border_sliver")   # 128 px inside
    many = np.zeros((84, 84), bool)
    for k in range(11):
        many[12 + 5 * k:15 + 5 * k, 12:15] = True
    assert m.detection_fields(many, 10, 64, 2.0, {**p, "min_component_diameter_mm": 0.0, "min_area": 1})[1] == "too_many_components"
    assert m.detection_fields(np.zeros((84, 84), bool), 10, 64, 2.0, p) == ([], "no_component")
    edge = np.zeros((84, 84), bool)
    edge[30:50, 66:84] = True                             # 20 x 18 px component, 8 of its 18 columns inside the patch
    assert m.detection_fields(edge, 10, 64, 2.0, {**p, "min_component_diameter_mm": 0.0})[1] is None
    assert m.detection_fields(edge, 10, 64, 2.0, {**p, "min_component_diameter_mm": 0.0, "min_inside_frac": 0.5}) == \
        ([], "border_sliver")
    big = np.zeros((84, 84), bool)
    big[0:84, 0:60] = True                                # one lesion over most of the patch: a single 50 x 64 box
    assert m.detection_fields(big, 10, 64, 2.0, {**p, "max_box_frac": 0.5}) == ([], "box_covers_patch")
    assert m.detection_fields(big, 10, 64, 2.0, p)[1] is None


def test_black_fraction():
    a = np.full((64, 64, 3), 220, np.uint8)
    assert m.black_fraction(a) == 0.0
    a[:16, :16] = 0
    assert m.black_fraction(a) == pytest.approx(1 / 16)


def test_tumor_region_clears_exclusions_and_matches_full_fill():
    t, e = [np.array(TUMOR)], [np.array(HOLE)]
    r = m.tumor_region(t, e, 16, 0, 0, 256, 256)
    assert r[70, 70] and not r[100, 60] and not r[100, 100]                  # tumour / outside (x 968) / hole (x 1608)
    assert r.sum() == 100 * 100 - 12 * 12                                     # pixel centres: 100 x 100 minus a 12 x 12 hole
    full = m.fill_polygon(np.array(TUMOR) / 16, 256, 256) & ~m.fill_polygon(np.array(HOLE) / 16, 256, 256)
    assert np.array_equal(r, full)


# ---- pyramid reader -------------------------------------------------------------------------------------------------------
def test_pyramid_reads_regions_across_tiles_and_sparse_tiles(tmp_path):
    raw = tmp_path / "r"
    _write_slide(raw, "patient_001_node_0")
    pyr = m.Pyramid(raw / "_downloads" / "patient_001_node_0.levels.tif")
    assert pyr.mpp0 == pytest.approx(0.25) and [f["ds"] for f in pyr.frames] == [4.0, 8.0]
    assert pyr.pick(1.0) == 0 and pyr.pick(2.0) == 1
    with pytest.raises(AdapterError):
        pyr.pick(0.5)
    want = _scene(4)
    got = pyr.region(0, 30, 50, 100, 90)                  # crosses tile borders
    assert np.array_equal(got, want[50:140, 30:130])
    edge = pyr.region(0, 1000, 1000, 60, 60)              # partly outside the level: white
    assert (edge[30:, :] == 255).all() and (edge[:, 30:] == 255).all()
    patch, lm = pyr.read(1000.0, 1000.0, 64, 1.0)
    assert lm == pytest.approx(1.0) and np.array_equal(patch, want[250:314, 250:314])


def test_pyramid_decodes_a_jpeg_tile(tmp_path):
    a = np.zeros((TILE, TILE, 3), np.uint8)
    a[:, :, 0], a[:, :, 2] = 200, 120
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="JPEG", quality=95)
    tags = _rgb_tags(TILE, TILE, 40000)
    tags[259] = _e(3, [7], "H")
    tags[262] = _e(3, [6], "H")
    p = tmp_path / "_downloads" / "patient_001_node_0.levels.tif"
    p.parent.mkdir(parents=True)
    p.write_bytes(F.tiff_subset_bytes("<", [(tags, [buf.getvalue()])]))
    p.with_name("patient_001_node_0.levels.json").write_text(json.dumps({
        "level0": [TILE * 4, TILE * 4], "level0_resolution": {"x_resolution": 40000.0, "resolution_unit": 3},
        "levels": [{"ifd": 2, "size": [TILE, TILE], "downsample": [4, 4], "tile": [TILE, TILE]}]}))
    got = m.Pyramid(p).region(0, 0, 0, TILE, TILE)
    assert np.abs(got.astype(int) - a.astype(int)).mean() < 4


# ---- adapter -------------------------------------------------------------------------------------------------------------
def test_adapter_yields_tumor_mask_detection_and_negative_records(tmp_path):
    raw = _dataset(tmp_path)
    recs, stats = _run(raw)
    kinds = Counter(r["kind"] for r in recs)
    assert kinds["tumor"] == 5 and kinds["negative"] == 5 and kinds["mask"] >= 1 and kinds["detection"] >= 1
    natives = {"Tumor", "negative"}
    for r in recs:
        assert core.check_record(r, natives) == []
        assert r["official_split"] == "train" and Path(r["image"]).exists()
        assert r["group"] == ("patient_001" if r["slide"] == "patient_001_node_0" else "patient_002")
        with Image.open(r["image"]) as im:
            assert im.size == tuple(r["size"])
        if r["kind"] == "tumor":
            assert r["labels"] == ["Tumor"] and r["tumor_fraction"] >= 0.5 and not r["boxes"]
        if r["kind"] == "negative":
            assert r["labels"] == ["negative"] and r["tissue_fraction"] >= 0.5
        if r["kind"] == "mask":
            assert r["labels"] == [] and r["mask_labels"] == ["Tumor"] and r["detection_ok"] is False
            assert 0.05 <= r["tumor_fraction"] <= 0.95 and r["boxes"]
            with Image.open(r["mask"]) as km:
                k = np.asarray(km)
            assert set(np.unique(k)) <= {0, 1} and k.shape == (64, 64)
        if r["kind"] == "detection":
            assert r["mpp"] == 2.0 and r["detection_ok"] and r["count"] == len(r["boxes"]) >= 1 and r["labels"] == []
    assert stats["mask_agreement:>=0.99"] == 1 and stats["slides:annotated"] == 1 and stats["slides:negative"] == 1
    assert stats["skip:slide_without_xml_or_mask"] == 0
    again, _ = _run(raw)                                  # deterministic, files written once
    assert [r["relpath"] for r in again] == [r["relpath"] for r in recs]


def test_tumor_patch_pixels_match_the_tumour_region(tmp_path):
    raw = _dataset(tmp_path)
    recs, _ = _run(raw)
    for r in recs:
        if r["kind"] != "mask":
            continue
        with Image.open(r["image"]) as im, Image.open(r["mask"]) as km:
            a, k = np.asarray(im).astype(int), np.asarray(km).astype(bool)
        purple = np.abs(a - np.array(PURPLE)).sum(axis=2) < 60
        assert (purple == k).mean() > 0.97


def test_philips_geometry(tmp_path):
    raw = _dataset(tmp_path, philips=True)
    recs, _ = _run(raw)
    assert {r["level_mpp"] for r in recs if r["slide"] == "patient_001_node_0" and r["kind"] == "tumor"} == {1.0}


def test_no_detection_on_itc_slides(tmp_path):
    raw = _dataset(tmp_path, stage="itc")
    recs, _ = _run(raw)
    assert not [r for r in recs if r["kind"] == "detection"] and [r for r in recs if r["kind"] == "tumor"]


def test_refusals(tmp_path):
    raw = _dataset(tmp_path, stage="negative")
    with pytest.raises(AdapterError, match="stage 'negative'"):
        _run(raw)
    raw = _dataset(tmp_path / "b")
    with pytest.raises(AdapterError, match="expected_slides"):
        _run(raw, {**ARGS, "expected_slides": {"annotated": 2, "negative": 1}})
    raw = _dataset(tmp_path / "c", shift=400)
    with pytest.raises(AdapterError, match="disagree"):
        _run(raw)
    raw = _dataset(tmp_path / "d")
    (raw / "_downloads" / "patient_150_node_0.levels.tif").write_bytes(b"")
    with pytest.raises(AdapterError, match="official test slide"):
        _run(raw)
    raw = _dataset(tmp_path / "e")
    (raw / "_fetch" / "s3" / "patient_001_node_0.xml").write_text(_xml([("Tumor", TUMOR), ("metastases", HOLE)]))
    with pytest.raises(AdapterError, match="xml_groups"):
        _run(raw)
    raw = _dataset(tmp_path / "f")
    _write_mask(raw, "patient_002_node_1", tumor=True)
    with pytest.raises(AdapterError, match="value 2"):
        _run(raw)


def test_negative_pool_slide_with_other_stage_is_dropped(tmp_path):
    raw = _dataset(tmp_path)
    _stages(raw, [("patient_001_node_0.tif", "macro"), ("patient_002_node_1.tif", "micro")])
    recs, stats = _run(raw, {**ARGS, "expected_slides": {"annotated": 1, "negative": 0}})
    assert stats["skip:negative_pool_stage:micro"] == 1 and all(r["slide"] == "patient_001_node_0" for r in recs)


def test_mask_page_box_read(tmp_path):
    raw = tmp_path / "r"
    _write_mask(raw, "patient_001_node_0")
    p = raw / "_fetch" / "s3" / "patient_001_node_0_mask.tif"
    full = m.read_mask_page(p, 0)
    assert np.array_equal(m.read_mask_page(p, 0, (100, 200, 700, 650)), full[200:650, 100:700])
    assert m.mask_pages(p) == [(1024, 1024), (256, 256)]


# ---- download: http refs of tiled TIFFs fetched as pyramid levels --------------------------------------------------------
def _levels_fake(calls):
    def levels(url, size, out, min_downsample, etag=None, max_fraction=0.2, keep_description=False, workers=1):
        calls.append((url, size, out.name, min_downsample, etag, max_fraction, keep_description, workers))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"II*\0")
        out.with_name(out.name.removesuffix(".tif") + ".json").write_text(json.dumps(
            {"fetched_bytes": 4, "levels": [{"downsample": [4.0, 4.0]}, {"downsample": [8.0, 8.0]}]}))
        return out
    return levels


def test_fetch_tiff_levels_checks_size_and_etag(tmp_path, monkeypatch):
    budget = []
    monkeypatch.setattr(D, "check_budget", lambda gb, raw_root: budget.append(gb))
    ref = {"ref": "https://camelyon-dataset.s3.amazonaws.com/CAMELYON17/images/patient_001_node_0.tif", "bytes": 1000,
           "md5": "abc"}
    out = tmp_path / "_downloads" / "patient_001_node_0.tif"
    done = out.with_name(out.name + ".done")
    cfg = {"min_downsample": 4, "max_fraction": 0.2, "keep_description": True, "workers": 3}
    calls, log = [], {"files": [], "flags": []}
    D._fetch_tiff_levels(ref["ref"], ref, out, done, cfg, tmp_path, log,
                         head=lambda u: {"bytes": 999, "etag": "x-2", "last_modified": None}, levels=_levels_fake(calls))
    assert not calls and not done.exists() and "object size 999" in log["flags"][0]
    D._fetch_tiff_levels(ref["ref"], ref, out, done, cfg, tmp_path, log,
                         head=lambda u: {"bytes": 1000, "etag": "def", "last_modified": None}, levels=_levels_fake(calls))
    assert not calls and "ETag" in log["flags"][1]
    D._fetch_tiff_levels(ref["ref"], ref, out, done, cfg, tmp_path, log,
                         head=lambda u: {"bytes": 1000, "etag": "ABC", "last_modified": None}, levels=_levels_fake(calls))
    assert calls == [(ref["ref"], 1000, "patient_001_node_0.levels.tif", 4.0, "ABC", 0.2, True, 3)]
    rec = json.loads(done.read_text())
    assert rec["etag_equals_md5"] is True and rec["levels_downsample"] == [4.0, 8.0] and log["files"] == [rec]
    assert budget == [pytest.approx(0.2 * 1000 / 1e9)] and not out.exists()
    calls.clear()
    D._fetch_tiff_levels(ref["ref"], {**ref, "md5": None}, out, done, cfg, tmp_path, log,
                         head=lambda u: {"bytes": 1000, "etag": "f00-37", "last_modified": None}, levels=_levels_fake(calls))
    assert len(calls) == 1 and json.loads(done.read_text())["etag_equals_md5"] is None   # multipart ETag: unchecked


def test_download_ref_routes_tif_refs_of_configured_groups(tmp_path, monkeypatch):
    entry = {"id": "camelyon17_tumor", "name": "x", "source": {"download_group": "camelyon17"}}
    ref = {"method": "http", "ref": "https://camelyon-dataset.s3.amazonaws.com/CAMELYON17/images/patient_001_node_0.tif",
           "bytes": 10}
    seen = []
    monkeypatch.setattr(D, "assert_download_allowed", lambda *a, **k: seen.append("gate"))
    monkeypatch.setattr(D, "_extract_cfg", lambda group: {"tiff_levels": {"min_downsample": 4}} if group == "camelyon17" else {})
    monkeypatch.setattr(D, "_fetch_tiff_levels", lambda *a, **k: seen.append(("levels", a[2].name)))
    monkeypatch.setattr(D, "fetch_http", lambda *a, **k: seen.append("whole"))
    log = {"files": [], "human_actions": [], "skipped": [], "flags": [], "deferred": []}
    D._download_ref("camelyon17_tumor", entry, ref, tmp_path / "camelyon17", tmp_path, {}, {}, False, False, log)
    assert seen == ["gate", ("levels", "patient_001_node_0.tif")]


def test_registry_fetch_config_has_camelyon17_tiff_levels():
    cfg = F.load_config()["camelyon17"]["extract"]["tiff_levels"]
    assert cfg["min_downsample"] == 4 and cfg["keep_description"] is True and 0 < cfg["max_fraction"] <= 0.2


# ---- fetchers ------------------------------------------------------------------------------------------------------------
def test_fetch_spans_workers_same_result():
    data = bytes(range(256)) * 400
    offs = [10, 5000, 5100, 0, 90000, 20000]
    cnts = [100, 50, 60, 0, 300, 1000]
    calls1, calls4 = [], []
    a = F._fetch_spans(lambda s, e: calls1.append((s, e)) or data[s:e + 1], offs, cnts, gap=64, max_span=4096)
    b = F._fetch_spans(lambda s, e: calls4.append((s, e)) or data[s:e + 1], offs, cnts, gap=64, max_span=4096, workers=4)
    assert a == b == [data[o:o + c] for o, c in zip(offs, cnts)] and sorted(calls1) == sorted(calls4)


def test_tiff_levels_fetch_keep_description(tmp_path, monkeypatch):
    lv = [np.full((64 // 2 ** k, 64 // 2 ** k, 3), 100 + k, np.uint8) for k in range(3)]
    ifds = [(_rgb_tags(a.shape[1], a.shape[0], 40000), _tiles(a)) for a in lv]
    desc = b"<DataObject>philips</DataObject>\0"
    ifds[0][0][270] = [2, len(desc), desc, None]
    data = F.tiff_subset_bytes("<", ifds)
    small = F._block_reader
    monkeypatch.setattr(F, "_block_reader", lambda fetch, size: small(fetch, size, block=64))
    out = tmp_path / "s.levels.tif"
    F.tiff_levels_fetch("u", len(data), out, 2, fetch=lambda s, e: data[s:e + 1], max_fraction=0.9, keep_description=True,
                        workers=2)
    meta = json.loads(out.with_name("s.levels.json").read_text())
    assert meta["level0_description"] == "<DataObject>philips</DataObject>" and len(meta["levels"]) == 2
    F.tiff_levels_fetch("u", len(data), out, 2, fetch=lambda s, e: data[s:e + 1], max_fraction=0.9)
    assert "level0_description" not in json.loads(out.with_name("s.levels.json").read_text())


# ---- registry ------------------------------------------------------------------------------------------------------------
def test_registry_entry_matches_module():
    from data_engine.registry.ledger import load_entries
    e = load_entries()["camelyon17_tumor"]
    a = e["adapter_args"]
    assert e["adapter"] == "custom" and e["source"]["download_group"] == "camelyon17" and e["split"]["use"] == ["train"]
    assert set(a["label_values"].values()) == {lab["native"] for lab in e["labels"]}
    assert a["xml_groups"] == {"Tumor": "tumor", "Exclusion": "exclusion"}
    assert a["expected_slides"] == {"annotated": 50, "negative": 50}
    p = m._params(a)
    assert (p["size"], p["mpp"], p["det_mpp"], p["max_boxes"]) == (1024, 1.0, 2.0, 10)
    slide_refs = [r for r in e["source"]["download"] if r["ref"].endswith(".tif")]
    assert len(slide_refs) == 100 and all(int(r["ref"].rsplit("patient_", 1)[1][:3]) < 100 for r in slide_refs)
