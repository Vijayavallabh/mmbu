"""TIGER adapter (data_engine/adapters/custom/tiger.py): modes tissue (tiger_tissue), cells (tiger_lymphocytes) and bulk
(tiger_tumor_bulk) on synthetic files, pure helpers, and the registry entries' consistency with the module."""
import io
import json
import random
import struct
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from data_engine import fetchers as F
from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom import tiger as m

TISSUE = ["invasive tumor", "tumor-associated stroma", "in-situ tumor", "healthy glands", "necrosis not in-situ",
          "inflamed stroma", "rest"]
MASK_VALUES = {"0": None, **{str(i + 1): n for i, n in enumerate(TISSUE)}}
GROUP_FROM = r're:(?P<g>[^/]+?)_\[\d+, \d+, \d+, \d+\]\.png$'
CELL = "lymphocytes and plasma cells"
XML_GROUPS = {CELL: "cell", "roi": "roi", **{n: "tissue" for n in TISSUE}}


def test_parse_roi_safe_name_and_xml_float():
    assert m.parse_roi("100B_[10779, 11621, 12102, 12839].png") == ("100B", (10779, 11621, 12102, 12839))
    assert m.parse_roi("TC_S01_P000046_C0001_B101_[1, 2, 3, 4].png") == ("TC_S01_P000046_C0001_B101", (1, 2, 3, 4))
    for bad in ("100B.png", "100B_[1,2,3,4].png", "TCGA-A1-A0SK_[1, 2, 3].png"):
        assert m.parse_roi(bad) is None
    assert m.safe_name("100B_[10779, 11621, 12102, 12839]") == "100B__10779_11621_12102_12839"
    assert m.xml_float("28881,7012") == pytest.approx(28881.7012) and m.xml_float("12.5") == 12.5


def _xml(annotations) -> str:
    """ASAP 2.0 XML text; annotations = [(group, [(x, y), ...])]; coordinates written in reverse Order to test sorting."""
    out = ['<?xml version="1.0"?>', "<ASAP_Annotations>", "<Annotations>"]
    for i, (group, pts) in enumerate(annotations):
        out.append(f'<Annotation Name="Annotation {i}" Type="Polygon" PartOfGroup="{group}" Color="#000000"><Coordinates>')
        for k in reversed(range(len(pts))):
            out.append(f'<Coordinate Order="{k}" X="{pts[k][0]}" Y="{pts[k][1]}"/>')
        out.append("</Coordinates></Annotation>")
    out += ["</Annotations>", "<AnnotationGroups/>", "</ASAP_Annotations>"]
    return "\n".join(out)


def test_read_asap_orders_coordinates_and_reads_decimal_commas(tmp_path):
    p = tmp_path / "s.xml"
    p.write_text(_xml([("roi", [(0, 0), (10, 0), (10, 5), (0, 5)])]).replace('X="10"', 'X="10,5"'))
    (group, kind, pts), = m.read_asap(p)
    assert (group, kind) == ("roi", "Polygon") and pts == [(0.0, 0.0), (10.5, 0.0), (10.5, 5.0), (0.0, 5.0)]


# ---- tissue -----------------------------------------------------------------------------------------------------------
P = {"min_region_area": 16, "max_box_tile_fraction": 0.6, "box_min_purity": 0.5, "max_boxes_per_class": 10,
     "tile_label_purity": 0.9}
VALUES = {i + 1: n for i, n in enumerate(TISSUE)}


def test_grid_partitions_each_axis():
    assert m.grid(987, 384, 512) == [(0, 329), (329, 329), (658, 329)]
    assert m.grid(959, 384, 512) == [(0, 479), (479, 479)]
    assert m.grid(1419, 384, 512) == [(1, 354), (355, 354), (709, 354), (1063, 354)]
    assert m.grid(100, 384, 512) == [(0, 100)] and m.grid(0, 384, 512) == []


def test_tile_fields_purity_specks_and_box_filters():
    lm = np.full((40, 40), 7, np.uint8)                   # rest everywhere
    lm[:3, :3] = 1                                          # tumor speck (9 px < 16): never a region
    clean, f = m.tile_fields(lm, VALUES, P)
    assert f["labels"] == ["rest"] and f["mask_labels"] == ["rest"] and clean[:3, :3].sum() == 0
    assert f["boxes"] == []                                 # the rest region's box is the whole tile (> 0.6)
    lm[10:20, 10:20] = 1                                    # a 100 px tumor region: 6% of the tile
    clean, f = m.tile_fields(lm, VALUES, P)
    assert f["labels"] == ["rest"] and f["mask_labels"] == ["invasive tumor", "rest"]   # rest: 1,491 / 1,600 >= 0.9
    assert f["box_labels"] == ["invasive tumor"] and f["boxes"] == [[10.0, 10.0, 10.0, 10.0]]
    lm[20:40, :] = 2                                        # stroma half: no class reaches 90%
    clean, f = m.tile_fields(lm, VALUES, P)
    assert f["labels"] == ["invasive tumor", "rest", "tumor-associated stroma"]
    assert set(f["mask_values"]) == {"1", "2", "7"} and set(np.unique(clean)) == {0, 1, 2, 7}
    _, g = m.tile_fields(np.full((40, 40), 7, np.uint8), VALUES, P, classify=False)
    assert g["labels"] == []                                 # one region class, not classifiable: grounded only
    assert m.tile_fields(np.zeros((40, 40), np.uint8), VALUES, P) is None


def test_tile_fields_box_purity():
    lm = np.full((60, 60), 7, np.uint8)
    for i in range(30):                                     # a thin diagonal tumor band: its box is mostly rest
        lm[i, i:i + 2] = 1
    _, f = m.tile_fields(lm, VALUES, P)
    assert "invasive tumor" in f["mask_labels"] and "invasive tumor" not in f["box_labels"]


def _roi(raw, name, rgb, mask):
    (raw / "_fetch/s3/images").mkdir(parents=True, exist_ok=True)
    (raw / "_fetch/s3/masks").mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(raw / "_fetch/s3/images" / name)
    Image.fromarray(mask).save(raw / "_fetch/s3/masks" / name)


def _spy(monkeypatch):
    opened = []
    real = Image.open

    def spy(fp, *a, **k):
        opened.append(Path(fp).name if not hasattr(fp, "read") else "<stream>")
        return real(fp, *a, **k)
    monkeypatch.setattr(Image, "open", spy)
    return opened


def _entry(eid, natives, group="tiger"):
    return {"id": eid, "labels": [{"native": n} for n in natives], "split": {"use": ["train"]},
            "source": {"download_group": group}}


def test_tissue_mode_end_to_end(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    name = "100B_[1000, 2000, 1800, 2700].png"
    mask = np.full((700, 800), 2, np.uint8)
    mask[:350, :400] = 1
    mask[650:, :] = 0
    _roi(raw, name, np.random.default_rng(0).integers(0, 255, (700, 800, 3), dtype=np.uint8), mask)
    (raw / "_fetch/s3/images" / "TCGA-A1-A0SK-DX1_[1, 2, 3, 4].png").write_bytes(b"\0garbage")
    (raw / "_fetch/s3/images" / "notes.png").write_bytes(b"\0garbage")
    opened = _spy(monkeypatch)
    args = {"mode": "tissue", "images_root": "_fetch/s3/images", "masks_root": "_fetch/s3/masks", "exclude_glob": "TCGA-*",
            "group_from": GROUP_FROM, "split_default": "train", "mask_values": MASK_VALUES,
            "tile": {"size": 384, "max_side": 512, "min_annotated": 0.9, "min_annotated_grounded": 0.5}, "min_region_area": 1024}
    ctx = Context(_entry("tiger_tissue", TISSUE), raw, raw / "work", args, Counter())
    recs = list(m.iter_records(ctx))
    assert not [n for n in opened if "TCGA" in n or n == "notes.png"]
    assert ctx.stats["skip:excluded_name"] == 1 and ctx.stats["skip:unparsed_name"] == 1 and ctx.stats["rois"] == 1
    assert len(recs) == 4 and {tuple(r["tile"]) for r in recs} == {(0, 0, 400, 350), (400, 0, 400, 350), (0, 350, 400, 350),
                                                                  (400, 350, 400, 350)}
    by = {tuple(r["tile"][:2]): r for r in recs}
    assert by[(0, 0)]["labels"] == ["invasive tumor"] and by[(400, 0)]["labels"] == ["tumor-associated stroma"]
    assert by[(0, 350)]["labels"] == [] and by[(0, 350)]["annotated"] == pytest.approx(300 / 350, abs=1e-3)
    for r in recs:
        assert r["group"] == "100B" and r["split"] == ctx.assign("100B") and r["official_split"] == "train"
        assert r["relpath"].startswith(f"images/{name}#x") and r["roi"] == name
        with Image.open(r["image"]) as im:
            assert im.size == tuple(r["size"]) == (400, 350) and im.format == "JPEG"
        with Image.open(r["mask"]) as im:
            assert set(np.unique(np.asarray(im))) <= {0, 1, 2}
    args["mask_values"] = {**MASK_VALUES, "7": None}
    with pytest.raises(AdapterError, match="mask_values"):
        list(m.iter_records(Context(_entry("tiger_tissue", TISSUE), raw, raw / "work", args, Counter())))


def test_tissue_mode_refuses_unknown_mask_values(tmp_path):
    raw = tmp_path / "raw"
    _roi(raw, "1B_[0, 0, 64, 64].png", np.zeros((64, 64, 3), np.uint8), np.full((64, 64), 9, np.uint8))
    args = {"mode": "tissue", "images_root": "_fetch/s3/images", "masks_root": "_fetch/s3/masks", "group_from": GROUP_FROM,
            "mask_values": MASK_VALUES}
    with pytest.raises(AdapterError, match=r"mask values \[9\]"):
        list(m.iter_records(Context(_entry("tiger_tissue", TISSUE), raw, raw / "work", args, Counter())))


# ---- cells ------------------------------------------------------------------------------------------------------------
WP = {"sizes": [64], "stride": 16, "guard_px": 2, "min_count": 1, "max_count": 10, "max_per_roi": 24, "max_iou": 0.3}


def test_window_candidates_reject_straddling_cells():
    boxes = np.array([[10, 10, 26, 26], [60, 10, 76, 26]], float)     # two 16 px cells
    c = m.window_candidates(boxes, 128, 64, WP)
    flat = {w: n for n, ws in c.items() for w in ws}
    # x = 0: cell 2 straddles the right border; x = 16: cell 1 straddles the left border; x = 64: cell 2 the left one
    assert flat == {(32, 0, 64): 1, (48, 0, 64): 1}
    for (x, y, s), n in flat.items():                       # every listed window has whole cells only
        for b in boxes:
            inside = b[0] >= x + 2 and b[1] >= y + 2 and b[2] <= x + s - 2 and b[3] <= y + s - 2
            outside = b[2] <= x - 2 or b[0] >= x + s + 2 or b[3] <= y - 2 or b[1] >= y + s + 2
            assert inside or outside
    assert all(1 <= n <= 10 for n in flat.values())


def test_pick_windows_is_seeded_spread_and_non_overlapping():
    cands = {1: [(x, 0, 64) for x in range(0, 640, 16)], 2: [(x, 100, 64) for x in range(0, 640, 16)], 3: []}
    a = m.pick_windows(cands, {**WP, "max_per_roi": 6}, random.Random("k"))
    b = m.pick_windows(cands, {**WP, "max_per_roi": 6}, random.Random("k"))
    assert a == b and len(a) == 6
    assert sum(w[1] == 0 for w in a) == 3                  # rounds alternate over the counts
    assert all(m.window_iou(u, v) <= 0.3 for i, u in enumerate(a) for v in a[i + 1:])
    assert m.window_iou((0, 0, 10), (5, 0, 10)) == pytest.approx(50 / 150)


def test_slide_cells_rejects_unknown_groups(tmp_path):
    p = tmp_path / "1B.xml"
    p.write_text(_xml([("roi", [(0, 0), (64, 0), (64, 64), (0, 64)]), (CELL, [(8, 8), (24, 8), (24, 24), (8, 24)])]))
    st = Counter()
    rois, cells = m.slide_cells(p, XML_GROUPS, st)
    assert rois == {(0, 0, 64, 64)} and cells.tolist() == [[8, 8, 24, 24]] and st["cell_box:16x16"] == 1
    p.write_text(_xml([("mitosis", [(0, 0), (1, 0), (1, 1)])]))
    with pytest.raises(AdapterError, match="unexpected annotation group 'mitosis'"):
        m.slide_cells(p, XML_GROUPS, Counter())


def test_cells_mode_end_to_end(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    x1, y1 = 5000, 7000
    name = f"7S_[{x1}, {y1}, {x1 + 256}, {y1 + 192}].png"
    lm = np.full((192, 256), 2, np.uint8)
    lm[:, 128:] = 7
    _roi(raw, name, np.random.default_rng(1).integers(0, 255, (192, 256, 3), dtype=np.uint8), lm)
    _roi(raw, f"8S_[0, 0, 64, 64].png", np.zeros((64, 64, 3), np.uint8), np.zeros((64, 64), np.uint8))   # no XML
    cells = [(x1 + cx, y1 + cy) for cx, cy in [(40, 40), (90, 60), (150, 150), (200, 30)]] + [(x1 + 400, y1 + 10)]
    ann = [("roi", [(x1, y1), (x1 + 128, y1), (x1 + 256, y1), (x1 + 256, y1 + 192), (x1, y1 + 192)])]
    ann += [(CELL, [(cx - 8, cy - 8), (cx + 8, cy - 8), (cx + 8, cy + 8), (cx - 8, cy + 8)]) for cx, cy in cells]
    ann += [("rest", [(x1, y1), (x1 + 50, y1), (x1 + 50, y1 + 50)])]
    (raw / "_fetch/s3" / "7S.xml").write_text(_xml(ann))
    args = {"mode": "cells", "images_root": "_fetch/s3/images", "masks_root": "_fetch/s3/masks", "xml_root": "_fetch/s3",
            "exclude_glob": "TCGA-*", "group_from": GROUP_FROM, "split_default": "train", "xml_groups": XML_GROUPS,
            "label_values": {CELL: CELL}, "windows": {**WP, "sizes": [64, 96], "max_per_roi": 50}}
    ctx = Context(_entry("tiger_lymphocytes", [CELL]), raw, raw / "work", args, Counter())
    recs = list(m.iter_records(ctx))
    assert ctx.stats["skip:no_xml"] == 1 and ctx.stats["rois:jb"] == 1 and ctx.stats["cells_in_rois:jb"] == 4
    assert recs and all(r["group"] == "7S" and r["split"] == ctx.assign("7S") for r in recs)
    assert recs == list(m.iter_records(Context(_entry("tiger_lymphocytes", [CELL]), raw, raw / "work", args, Counter())))
    for r in recs:
        x, y, s = r["window"]
        assert r["count"] == len(r["boxes"]) and 1 <= r["count"] <= 10 and r["detection_ok"] and r["size"] == [s, s]
        assert r["box_labels"] == [CELL] * r["count"] and r["labels"] == [CELL]
        want = sorted([cx - x1 - 8 - x, cy - y1 - 8 - y, 16.0, 16.0] for cx, cy in cells[:4]
                      if x + 2 <= cx - x1 - 8 and cx - x1 + 8 <= x + s - 2 and y + 2 <= cy - y1 - 8 and cy - y1 + 8 <= y + s - 2)
        assert sorted(r["boxes"]) == want
        assert r["compartments"] == [2 if b[0] + x + 8 < 128 else 7 for b in r["boxes"]]
        with Image.open(r["image"]) as im:
            assert im.size == (s, s)
    bad = {**args, "label_values": {CELL: "lymphocyte"}}
    with pytest.raises(AdapterError, match="xml_groups"):
        list(m.iter_records(Context(_entry("tiger_lymphocytes", [CELL]), raw, raw / "work", bad, Counter())))


def test_collapse_duplicates_keeps_the_first_mark():
    cells = np.array([[0, 0, 16, 16], [1, 0, 17, 16], [5, 0, 21, 16], [40, 40, 56, 56], [41, 42, 57, 58]], float)
    kept, n = m.collapse_duplicates(cells, 4)              # centres 1 px and 2.2 px from an earlier cell: one cell each
    assert n == 2 and kept.tolist() == [[0, 0, 16, 16], [5, 0, 21, 16], [40, 40, 56, 56]]
    assert m.collapse_duplicates(cells, 0)[1] == 0 and m.collapse_duplicates(cells[:1], 4)[1] == 0


def _one_roi_cells(raw, cells, x1=1000, y1=2000, size=64):
    """One JB ROI of size x size px at (x1, y1) with cells centred at ROI coordinates `cells` (16 px boxes)."""
    name = f"9B_[{x1}, {y1}, {x1 + size}, {y1 + size}].png"
    _roi(raw, name, np.full((size, size, 3), 128, np.uint8), np.full((size, size), 2, np.uint8))
    ann = [("roi", [(x1, y1), (x1 + size, y1), (x1 + size, y1 + size), (x1, y1 + size)])]
    ann += [(CELL, [(x1 + cx - 8, y1 + cy - 8), (x1 + cx + 8, y1 + cy - 8), (x1 + cx + 8, y1 + cy + 8),
                    (x1 + cx - 8, y1 + cy + 8)]) for cx, cy in cells]
    (raw / "_fetch/s3" / "9B.xml").write_text(_xml(ann))
    return {"mode": "cells", "images_root": "_fetch/s3/images", "masks_root": "_fetch/s3/masks", "xml_root": "_fetch/s3",
            "group_from": GROUP_FROM, "split_default": "train", "xml_groups": XML_GROUPS, "label_values": {CELL: CELL},
            "windows": {**WP, "sizes": [64], "max_per_roi": 50}}


def test_cells_mode_rejects_windows_cut_by_a_cell_centred_outside_the_roi(tmp_path):
    raw = tmp_path / "a"
    args = _one_roi_cells(raw, [(20, 32), (66, 32)])       # the second cell is centred 2 px right of the ROI border
    ctx = Context(_entry("tiger_lymphocytes", [CELL]), raw, raw / "work", args, Counter())
    assert list(m.iter_records(ctx)) == []                  # its box reaches 6 px into the only 64 px window
    assert ctx.stats["cells_in_rois:jb"] == 1 and ctx.stats["cells_reaching_in_from_outside"] == 1
    raw = tmp_path / "b"
    args = _one_roi_cells(raw, [(20, 32), (90, 32)])       # far enough outside: the window is clean
    ctx = Context(_entry("tiger_lymphocytes", [CELL]), raw, raw / "work", args, Counter())
    (r,) = list(m.iter_records(ctx))
    assert r["count"] == 1 and r["boxes"] == [[12.0, 24.0, 16.0, 16.0]] and ctx.stats["cells_reaching_in_from_outside"] == 0


def test_cells_mode_collapses_duplicate_marks(tmp_path):
    raw = tmp_path / "raw"
    args = {**_one_roi_cells(raw, [(20, 20), (21, 20), (40, 40)]), "duplicate_px": 4}
    ctx = Context(_entry("tiger_lymphocytes", [CELL]), raw, raw / "work", args, Counter())
    (r,) = list(m.iter_records(ctx))
    assert ctx.stats["duplicate_cells_collapsed"] == 1 and r["count"] == 2
    ctx = Context(_entry("tiger_lymphocytes", [CELL]), raw, raw / "work", {**args, "duplicate_px": 0}, Counter())
    assert [r["count"] for r in m.iter_records(ctx)] == [3]


def test_expected_counts_are_checked_on_names_before_any_read(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    args = {**_one_roi_cells(raw, [(20, 20)]), "expected_rois": 2}
    opened = _spy(monkeypatch)
    with pytest.raises(AdapterError, match="1 ROI images on disk, adapter_args.expected_rois is 2"):
        list(m.iter_records(Context(_entry("tiger_lymphocytes", [CELL]), raw, raw / "work", args, Counter())))
    with pytest.raises(AdapterError, match="expected_slides is 3"):
        list(m.iter_records(Context(_entry("tiger_lymphocytes", [CELL]), raw, raw / "work",
                                    {**args, "expected_rois": 1, "expected_slides": 3}, Counter())))
    assert opened == []
    assert len(list(m.iter_records(Context(_entry("tiger_lymphocytes", [CELL]), raw, raw / "work",
                                           {**args, "expected_rois": 1, "expected_slides": 1}, Counter())))) == 1


def test_box_iou():
    assert m.box_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)
    assert m.box_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0 and m.box_iou((0, 0, 0, 0), (0, 0, 0, 0)) == 0


# ---- bulk -------------------------------------------------------------------------------------------------------------
def test_lzw_decode_matches_pillow_encoding():
    rng = np.random.default_rng(2)
    for arr in (np.repeat(np.arange(256, dtype=np.uint8)[None], 40, 0), rng.integers(0, 256, (80, 80), dtype=np.uint8)):
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="TIFF", compression="tiff_lzw")
        data = buf.getvalue()
        f = F._RangeFile(len(data), lambda s, e: data[s:e + 1])
        bo, ifds = F.tiff_ifds(f)
        offs, cnts = F.tiff_ints(f, bo, ifds[0][273]), F.tiff_ints(f, bo, ifds[0][279])
        assert b"".join(m.lzw_decode(data[o:o + c]) for o, c in zip(offs, cnts))[:arr.size] == arr.tobytes()


def _gray_tags(w, h, tile):
    def e(typ, vals, fmt):
        return [typ, len(vals), struct.pack(f"<{len(vals)}{fmt}", *vals), None]
    return {256: e(4, [w], "I"), 257: e(4, [h], "I"), 258: e(3, [8], "H"), 259: e(3, [1], "H"), 262: e(3, [1], "H"),
            277: e(3, [1], "H"), 322: e(3, [tile], "H"), 323: e(3, [tile], "H")}


def _tiles(a, tile, sparse_zero=False):
    out = []
    for y in range(0, a.shape[0], tile):
        for x in range(0, a.shape[1], tile):
            t = np.zeros((tile, tile) + a.shape[2:], np.uint8)
            part = a[y:y + tile, x:x + tile]
            t[:part.shape[0], :part.shape[1]] = part
            out.append(b"" if sparse_zero and not t.any() else t.tobytes())
    return out


def test_read_tiff_page_fills_sparse_tiles(tmp_path):
    a = np.zeros((40, 50), np.uint8)
    a[2:10, 30:45] = 1
    data = F.tiff_subset_bytes("<", [(_gray_tags(50, 40, 16), _tiles(a, 16, sparse_zero=True))])
    p = tmp_path / "mask.tif"
    p.write_bytes(data)
    assert np.array_equal(m.read_tiff_page(p, 0), a) and m.tiff_page_sizes(p) == [(50, 40)]


def test_region_fields_detection_rules():
    reg = np.zeros((100, 100), bool)
    reg[10:40, 10:40] = True                               # 900 px
    reg[60:64, 60:64] = True                               # 16 px: below min_area, above speck
    clean, f = m.region_fields(reg, "tumor bulk", 100, 4, 10)
    assert f["boxes"] == [[10.0, 10.0, 30.0, 30.0]] and not f["detection_ok"] and f["count"] is None
    reg[60:64, 60:64] = False
    reg[0, 99] = True                                      # 1 px speck: removed, not counted
    clean, f = m.region_fields(reg, "tumor bulk", 100, 4, 10)
    assert f["detection_ok"] and f["count"] == 1 and clean[0, 99] == 0 and f["mask_values"] == {"1": "tumor bulk"}
    reg[50:100, 50:60] = True                              # touches the border
    _, f = m.region_fields(reg, "tumor bulk", 100, 4, 10)
    assert not f["detection_ok"] and len(f["boxes"]) == 2


def test_rasterize_and_outline_points():
    sq = [[(0, 0), (64, 0), (64, 64), (0, 64)]]
    r = m.rasterize(sq, 16, 0, 0, 8, 8)
    assert r[:4, :4].all() and r.sum() == 16             # pixel centres 0.5..3.5 lie inside [0, 4]
    assert m.rasterize(sq, 16, -2, 0, 8, 8)[:4, 2:6].all() and m.rasterize(sq, 16, -2, 0, 8, 8).sum() == 16
    pts = m.outline_points(sq, random.Random(0), 50)
    assert len(pts) == 50 and all(min(abs(x), abs(x - 64), abs(y), abs(y - 64)) < 1e-6 for x, y in pts)


def _bulk_raw(tmp_path, group="tumor-bulk"):
    """A 1024 x 768 px 'slide' (level 0 never stored) with a .levels.tif of 16x / 32x / 64x levels."""
    raw = tmp_path / "raw"
    s3 = raw / "_fetch/s3"
    (s3 / "masks").mkdir(parents=True)
    (s3 / "xmls").mkdir()
    rng = np.random.default_rng(3)
    levels, ifds, sizes = [], [], [(64, 48), (32, 24), (16, 12)]
    for w, h in sizes:
        a = np.full((h, w, 3), 240, np.uint8)
        a[h // 6:5 * h // 6, w // 8:7 * w // 8] = (200, 120, 180)        # 'tissue'
        a += rng.integers(0, 3, a.shape, dtype=np.uint8)
        levels.append(a)
        t = _gray_tags(w, h, 16)
        t[258] = [3, 3, struct.pack("<3H", 8, 8, 8), None]
        t[262] = [3, 1, struct.pack("<H", 2), None]
        t[277] = [3, 1, struct.pack("<H", 3), None]
        ifds.append((t, _tiles(a, 16)))
    (s3 / "1B.levels.tif").write_bytes(F.tiff_subset_bytes("<", ifds))
    meta = {"level0": [1024, 768], "level0_resolution": {"x_resolution": 20000.0, "y_resolution": 20000.0, "resolution_unit": 3},
            "levels": [{"ifd": 4 + i, "size": [w, h], "downsample": [1024 / w, 768 / h]} for i, (w, h) in enumerate(sizes)]}
    (s3 / "1B.levels.json").write_text(json.dumps(meta))
    poly = [(320, 256), (640, 256), (640, 512), (320, 512)]                # level-0 px: 20 x 16 px at 16x
    (s3 / "xmls" / "1B.xml").write_text(_xml([(group, poly)]))
    mk = [np.zeros((h, w), np.uint8) for w, h in sizes]
    for k, (w, h) in enumerate(sizes):
        d = 16 * 2 ** k
        mk[k][256 // d:512 // d, 320 // d:640 // d] = 1
    mask_ifds = [(_gray_tags(w, h, 16), _tiles(mk[k], 16, sparse_zero=True)) for k, (w, h) in enumerate(sizes)]
    (s3 / "masks" / "1B.tif").write_bytes(F.tiff_subset_bytes("<", mask_ifds))
    return raw, levels


BULK = {"mode": "bulk", "images_glob": "_fetch/s3/*.levels.tif", "masks_root": "_fetch/s3/masks", "xml_root": "_fetch/s3/xmls",
        "group_from": r're:(?P<g>[^/]+?)\.levels\.tif$', "split_default": "train", "xml_group": "tumor-bulk",
        "label_values": {"tumor-bulk": "tumor bulk"}, "mask_values": {"1": "tumor bulk"},
        "view": {"max_side": 1280, "margin_px": 4}, "border_views": {"size": 16, "per_slide": 2, "attempts": 32},
        "min_area_mm2": 0.0001, "speck_px": 4}


def test_bulk_mode_end_to_end(tmp_path):
    raw, levels = _bulk_raw(tmp_path)
    ctx = Context(_entry("tiger_tumor_bulk", ["tumor bulk"], "tiger_wsibulk"), raw, raw / "work", dict(BULK), Counter())
    recs = list(m.iter_records(ctx))
    whole = [r for r in recs if r["view"] == "whole"]
    assert len(whole) == 1 and ctx.stats["views:border"] == 0      # the whole view is at the finest level: no zoom-in
    r = whole[0]
    assert r["level_downsample"] == 16 and r["mpp"] == pytest.approx(0.5 * 16) and r["mask_iou"] == 1.0
    assert r["group"] == "1B" and r["split"] == ctx.assign("1B") and r["detection_ok"] and r["count"] == 1
    x0, y0 = r["view_box_level0"][:2]
    assert r["boxes"] == [[320 / 16 - x0 / 16, 256 / 16 - y0 / 16, 20.0, 16.0]]
    with Image.open(r["image"]) as im:
        img = np.asarray(im)
        assert im.size == tuple(r["size"])
    assert np.abs(img.astype(int) - levels[0][y0 // 16:y0 // 16 + img.shape[0], x0 // 16:x0 // 16 + img.shape[1]]).max() < 40
    ctx2 = Context(_entry("tiger_tumor_bulk", ["tumor bulk"], "tiger_wsibulk"), raw, raw / "work",
                   {**BULK, "view": {"max_side": 24, "margin_px": 0}}, Counter())
    recs2 = list(m.iter_records(ctx2))
    w2 = [r for r in recs2 if r["view"] == "whole"][0]
    assert w2["level_downsample"] == 32 and max(w2["size"]) <= 24
    for b in [r for r in recs2 if r["view"] == "border"]:
        assert b["level_downsample"] == 16 and b["size"] == [16, 16] and not b["detection_ok"] and b["mask_labels"]


def test_bulk_mode_skips_slides_with_other_groups(tmp_path):
    raw, _ = _bulk_raw(tmp_path, group="Tumor")
    ctx = Context(_entry("tiger_tumor_bulk", ["tumor bulk"], "tiger_wsibulk"), raw, raw / "work", dict(BULK), Counter())
    assert list(m.iter_records(ctx)) == [] and ctx.stats["unexpected_xml_group:Tumor"] == 1


# ---- registry ---------------------------------------------------------------------------------------------------------
def test_registry_entries_match_the_module():
    from data_engine.adapters.core import get_adapter
    from data_engine.registry.ledger import load_entries
    entries = load_entries()
    t, c, b = entries["tiger_tissue"], entries["tiger_lymphocytes"], entries["tiger_tumor_bulk"]
    assert [e["adapter_args"]["mode"] for e in (t, c, b)] == ["tissue", "cells", "bulk"]
    for e in (t, c, b):
        assert e["adapter"] == "custom" and get_adapter("custom", e["adapter_args"], e) is m.iter_records
        assert e["adapter_args"].get("holdout_namespace") is None and e["split"]["use"] == ["train"]
    assert t["source"]["download_group"] == c["source"]["download_group"] == "tiger"     # same holdout slides
    assert b["source"]["download_group"] == "tiger_wsibulk"
    assert t["adapter_args"]["group_from"] == c["adapter_args"]["group_from"] == GROUP_FROM
    assert {v for v in t["adapter_args"]["mask_values"].values() if v} == {lab["native"] for lab in t["labels"]}
    assert set(c["adapter_args"]["label_values"].values()) == {lab["native"] for lab in c["labels"]}
    assert set(b["adapter_args"]["label_values"].values()) == {lab["native"] for lab in b["labels"]}
    assert set(c["adapter_args"]["xml_groups"]) == {CELL, "roi", *TISSUE}
