import hashlib
import io
import json
import random
import struct
import zipfile
from collections import Counter

import numpy as np
import pytest
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom import monusac2020 as m

ROOT = "MoNuSAC_images_and_annotations"
S1, S2 = "TCGA-AA-0001-01Z-00-DX1", "TCGA-BB-0002-01Z-00-DX2"


def _listing(extra=()):
    names = [f"{ROOT}/", f"{ROOT}/{S1}/", f"{ROOT}/{S2}/"]
    for slide, stems in ((S1, [f"{S1}_10", f"{S1}_2"]), (S2, [f"{S2}-1"])):
        for stem in stems:
            names += [f"{ROOT}/{slide}/{stem}{ext}" for ext in (".svs", ".tif", ".xml")]
    return names + list(extra)


def test_check_listing_accepts_the_training_layout_in_natural_order():
    items = m.check_listing(_listing(), ROOT, {"entries": 12, "slide_folders": 2, "triplets": 3})
    assert items == {S1: [f"{S1}_2", f"{S1}_10"], S2: [f"{S2}-1"]}


@pytest.mark.parametrize("extra", [
    [f"{ROOT}/{S1}/{S1}_3_test.xml"],                       # names test material
    [f"{ROOT}/Ambiguous/"],                                 # test-release class folder
    ["MoNuSAC Testing Data and Annotations/x.svs"],         # outside the root
    [f"{ROOT}/{S1}/{S1}_7.svs"],                            # incomplete triplet
    [f"{ROOT}/{S1}/notes.txt"],                             # unexpected file
])
def test_check_listing_refuses_anything_else(extra):
    with pytest.raises(AdapterError):
        m.check_listing(_listing(extra), ROOT)


def test_check_listing_enforces_expected_counts():
    with pytest.raises(AdapterError, match="slide_folders"):
        m.check_listing(_listing(), ROOT, {"slide_folders": 46})


def test_load_test_patients_uses_patients_and_extra_only():
    doc = {"patients": ["TCGA-AA-0001"], "extra_patients": ["TCGA-CC-0003"],
           "universe": {"tcga_ut": ["TCGA-AA-0001", "TCGA-BB-0002"]}, "description": "e.g. TCGA-BB-0002-01Z-00-DX1"}
    data = json.dumps(doc).encode()
    digest, pats = m.load_test_patients(data)
    assert digest == hashlib.sha256(data).hexdigest()
    assert pats == {"TCGA-AA-0001", "TCGA-CC-0003"}             # the universe and free text are not exclusions
    with pytest.raises(AdapterError):
        m.load_test_patients(json.dumps({"patients": ["TCGA-AA-0001-01Z"]}).encode())
    with pytest.raises(AdapterError):
        m.load_test_patients(json.dumps({"universe": ["TCGA-AA-0001"]}).encode())


def _tiled_tiff(img: np.ndarray, tile: int, compression: int = m.J2K_RGB) -> bytes:
    """Minimal little-endian tiled TIFF whose tiles are lossless JPEG 2000 codestreams (like Aperio 33005)."""
    h, w = img.shape[:2]
    nx, ny = -(-w // tile), -(-h // tile)
    tiles = []
    for ty in range(ny):
        for tx in range(nx):
            t = np.zeros((tile, tile, 3), np.uint8)
            part = img[ty * tile:(ty + 1) * tile, tx * tile:(tx + 1) * tile]
            t[:part.shape[0], :part.shape[1]] = part
            buf = io.BytesIO()
            Image.fromarray(t).save(buf, format="JPEG2000", no_jp2=True, irreversible=False)
            tiles.append(buf.getvalue())
    n = len(tiles)
    entries = [(256, 3, 1, w), (257, 3, 1, h), (259, 3, 1, compression), (277, 3, 1, 3), (322, 3, 1, tile),
               (323, 3, 1, tile), (324, 4, n, None), (325, 4, n, None)]
    ifd_off = 8
    ifd_size = 2 + 12 * len(entries) + 4
    arrays_off = ifd_off + ifd_size
    data_off = arrays_off + 8 * n
    offsets, pos = [], data_off
    for t in tiles:
        offsets.append(pos)
        pos += len(t)
    out = bytearray(b"II*\x00" + struct.pack("<I", ifd_off))
    out += struct.pack("<H", len(entries))
    for tag, typ, cnt, val in entries:
        if tag == 324:
            out += struct.pack("<HHII", tag, typ, cnt, arrays_off if n > 1 else offsets[0])
        elif tag == 325:
            out += struct.pack("<HHII", tag, typ, cnt, arrays_off + 4 * n if n > 1 else len(tiles[0]))
        else:
            out += struct.pack("<HHIHH", tag, typ, cnt, val, 0)
    out += struct.pack("<I", 0)
    out += struct.pack(f"<{n}I", *offsets) + struct.pack(f"<{n}I", *[len(t) for t in tiles])
    for t in tiles:
        out += t
    return bytes(out)


def test_decode_svs_level0_assembles_j2k_tiles_row_major_and_crops():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (20, 37, 3), dtype=np.uint8)        # 3 x 2 tiles of 16 px, edge tiles padded
    data = _tiled_tiff(img, 16)
    tags = m.tiff_ifd0(data)
    assert m.svs_size(tags) == (37, 20)
    assert np.array_equal(m.decode_svs_level0(data), img)
    with pytest.raises(AdapterError, match="compression"):
        m.decode_svs_level0(_tiled_tiff(img, 16, compression=7))


XML = """<Annotations MicronsPerPixel="0.252000">
 <Annotation Id="1" Name=""><Attributes><Attribute Name="Epithelial" Id="0" Value=""/></Attributes>
  <Regions>
   <Region Id="1" Type="0" NegativeROA="0"><Vertices><Vertex X="1" Y="1"/><Vertex X="9" Y="1"/><Vertex X="9" Y="9"/></Vertices></Region>
   <Region Id="2" Type="0" NegativeROA="1"><Vertices><Vertex X="20" Y="20"/><Vertex X="30" Y="20"/><Vertex X="30" Y="30"/></Vertices></Region>
  </Regions></Annotation>
 <Annotation Id="2" Name="Layer 2"><Attributes><Attribute Name="Macrophage" Id="0" Value=""/></Attributes><Regions/></Annotation>
 <Annotation Id="5" Name="Neutrophils"><Attributes><Attribute Name="Description" Id="0" Value=""/></Attributes><Regions/></Annotation>
</Annotations>"""
LV = {k: k for k in ("Epithelial", "Lymphocyte", "Neutrophil", "Macrophage")}


def test_parse_annotations_skips_empty_layers_and_rejects_unknown_classes():
    st = Counter()
    regs = m.parse_annotations(XML.encode(), LV, "error", st)
    assert [(lab, neg) for lab, _, neg in regs] == [("Epithelial", False), ("Epithelial", True)]
    assert regs[0][1].tolist() == [[1, 1], [9, 1], [9, 9]]
    assert st["empty_annotation_layer:Description"] == 1
    bad = XML.replace('Name="Epithelial"', 'Name="Ambiguous"')
    with pytest.raises(AdapterError, match="unknown_label:Ambiguous"):
        m.parse_annotations(bad.encode(), LV, "error", Counter())


def _square(x, y, s):
    return np.array([[x, y], [x + s - 1, y], [x + s - 1, y + s - 1], [x, y + s - 1]], float)


def test_prepare_nuclei_drops_tiny_outside_and_double_outlines():
    regs = [("Epithelial", _square(10, 10, 10), False),
            ("Epithelial", _square(11, 11, 9), False),          # double outline of the first (same class)
            ("Lymphocyte", _square(12, 12, 6), False),          # other class over the first: kept
            ("Lymphocyte", _square(50, 50, 3), False),          # 9 px < min_area
            ("Neutrophil", _square(120, 10, 10), False),        # wholly outside a 100 x 100 sub-image
            ("Neutrophil", _square(95, 40, 10), True)]          # half outside: kept, frac 0.5
    st = Counter()
    nuc = m.prepare_nuclei(regs, 100, 100, 16, 0.5, st)
    assert [n.label for n in nuc] == ["Epithelial", "Lymphocyte", "Neutrophil"]
    assert st["polygon_dropped:duplicate"] == 1 and st["polygon_dropped:below_min_area"] == 1
    assert st["polygon_dropped:outside_image"] == 1 and st["negative_roa_regions"] == 1
    assert nuc[0].area == 100 and nuc[2].frac_in_image == pytest.approx(0.5)


def test_mean_width_separates_pen_strokes_from_nucleus_outlines():
    sliver = np.array([[0, 0], [30, 1], [0, 2]], float)                  # like the 31 x 3 px 'Epithelial' stroke
    zigzag = np.array([[0, 0], [8, 3], [1, 4], [9, 7], [2, 8], [10, 11]], float)
    small = _square(0, 0, 8)                                               # a small round-ish lymphocyte outline
    assert m.mean_width(sliver) < 1.5 and m.mean_width(zigzag) < 1.5
    assert m.mean_width(small) == pytest.approx(2 * 49 / 28)               # 7 x 7 shoelace area, perimeter 28
    regs = [("Epithelial", sliver + 40, False), ("Lymphocyte", zigzag + 60, False), ("Lymphocyte", small + 5, False)]
    st = Counter()
    nuc = m.prepare_nuclei(regs, 100, 100, 1, 0.5, st, min_width=1.5)
    assert [n.label for n in nuc] == ["Lymphocyte"] and nuc[0].x0 == 5
    assert st["polygon_dropped:stroke"] == 2
    assert len(m.prepare_nuclei(regs, 100, 100, 1, 0.5, Counter())) == 3   # min_width 0 (default): nothing dropped


def test_label_map_ignores_a_class_left_near_invisible_by_later_polygons():
    vals = {"Epithelial": 1, "Lymphocyte": 2, "Neutrophil": 3, "Macrophage": 4}
    nuc = m.prepare_nuclei([("Epithelial", _square(0, 0, 6), False), ("Macrophage", _square(0, 0, 5), False),
                            ("Lymphocyte", _square(20, 20, 6), False)], 100, 100, 16, 0.5, Counter())
    lm = m.label_map(nuc, (0, 0, 40, 40), vals, 16)
    assert (lm == 1).sum() == 0 and (lm == m.IGNORE).sum() == 36 - 25    # 11 px of epithelium left: ignore
    assert (lm == 4).sum() == 25 and (lm == 2).sum() == 36


def test_grid_windows_tile_the_image_exactly():
    wins = m.grid_windows(1311, 1492, 512)
    assert len(wins) == 3 * 3 and max(max(w, h) for _, _, w, h in wins) <= 512
    cover = np.zeros((1492, 1311), int)
    for x, y, w, h in wins:
        cover[y:y + h, x:x + w] += 1
    assert (cover == 1).all()
    assert m.grid_windows(300, 200, 512) == [(0, 0, 300, 200)]


def test_candidate_windows_clip_to_small_images_and_reach_the_far_edge():
    assert m.candidate_windows(100, 90, [192, 256], 32) == [(0, 0, 100, 90)]
    c = m.candidate_windows(300, 200, [192], 32)
    assert (108, 8, 192, 192) in c and all(x + w <= 300 and y + h <= 200 for x, y, w, h in c)


def _nuc(label, x, y, s, W=1000, H=1000):
    st = Counter()
    return m.prepare_nuclei([(label, _square(x, y, s), False)], W, H, 1, 0.5, st)[0]


def test_count_in_window_rejects_ambiguous_cuts():
    nuc = [_nuc("Lymphocyte", 0, 0, 10), _nuc("Lymphocyte", 95, 0, 10)]
    assert m.count_in_window(nuc, (0, 0, 100, 100), 0.7, 0.2) is None          # second one half inside
    assert m.count_in_window(nuc, (0, 0, 102, 100), 0.7, 0.2) == [0, 1]        # 7 of 10 columns inside: counted
    nuc2 = [_nuc("Lymphocyte", 0, 0, 10), _nuc("Lymphocyte", 98, 0, 10)]
    assert m.count_in_window(nuc2, (0, 0, 100, 100), 0.7, 0.2) == [0]          # 2/10 inside: ignored


def test_count_in_window_counts_at_in_frac():
    nuc = [_nuc("Lymphocyte", 0, 0, 10), _nuc("Lymphocyte", 93, 0, 10)]
    assert m.count_in_window(nuc, (0, 0, 100, 100), 0.7, 0.2) == [0, 1]


def test_select_windows_respects_k_iou_margin_and_is_deterministic():
    rnd = np.random.default_rng(1)
    nuc = [_nuc("Epithelial", int(x), int(y), 12, 600, 600) for x, y in rnd.integers(20, 570, (40, 2))]
    cands = m.candidate_windows(600, 600, [128, 192, 256], 16)
    a = m.select_windows(nuc, cands, random.Random("s"), 0.7, 0.2, 10, 8, 0.3, margin=8)
    b = m.select_windows(nuc, cands, random.Random("s"), 0.7, 0.2, 10, 8, 0.3, margin=8)
    assert a == b and 1 <= len(a) <= 8
    for i, (win, counted) in enumerate(a):
        assert 1 <= len(counted) <= 10
        assert counted == m.count_in_window(nuc, win, 0.7, 0.2)
        assert all(m.window_iou(win, other) <= 0.3 for other, _ in a[:i])
        x, y, w, h = win
        assert any(nuc[j].x0 >= x + 8 and nuc[j].y0 >= y + 8 and nuc[j].x1 <= x + w - 8 and nuc[j].y1 <= y + h - 8
                   for j in counted)                                          # its seed sits well inside


def test_box_in_window_is_the_pixel_extent_in_window_frame():
    n = _nuc("Neutrophil", 40, 50, 10)
    assert m.box_in_window(n, (30, 30, 100, 100)) == [10.0, 20.0, 10.0, 10.0]
    assert m.box_in_window(n, (43, 30, 100, 100)) == [0.0, 20.0, 7.0, 10.0]    # clipped by the window


def test_label_map_later_wins_and_slivers_are_ignored():
    vals = {"Epithelial": 1, "Lymphocyte": 2, "Neutrophil": 3, "Macrophage": 4}
    st = Counter()
    nuc = m.prepare_nuclei([("Epithelial", _square(0, 0, 10), False), ("Lymphocyte", _square(5, 5, 10), False),
                            ("Macrophage", _square(29, 0, 10), False)], 100, 100, 16, 0.5, st)
    lm = m.label_map(nuc, (0, 0, 30, 30), vals, 16)
    assert lm[2, 2] == 1 and lm[7, 7] == 2 and lm[14, 14] == 2                 # the later polygon overwrites
    assert lm[0, 29] == m.IGNORE and (lm == 4).sum() == 0                       # 10-px sliver: ignore, not a class


def _region_xml(regions):
    """ImageScope-style XML: one <Annotation> per class, one <Region> per (class, vertices)."""
    layers = {}
    for lab, pts in regions:
        layers.setdefault(lab, []).append(pts)
    out = ['<Annotations MicronsPerPixel="0.252000">']
    for i, (lab, polys) in enumerate(layers.items(), 1):
        out.append(f'<Annotation Id="{i}"><Attributes><Attribute Name="{lab}" Id="0" Value=""/></Attributes><Regions>')
        for k, pts in enumerate(polys, 1):
            verts = "".join(f'<Vertex X="{x:g}" Y="{y:g}"/>' for x, y in pts)
            out.append(f'<Region Id="{k}" Type="0" NegativeROA="0"><Vertices>{verts}</Vertices></Region>')
        out.append("</Regions></Annotation>")
    return "".join(out + ["</Annotations>"]).encode()


def test_iter_records_reads_only_usable_slides_and_rewrites_label_maps(tmp_path, monkeypatch):
    use, excl, test = "TCGA-AA-0001-01Z-00-DX1", "TCGA-BB-0002-01Z-00-DX1", "TCGA-CC-0003-01Z-00-DX1"
    img = np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    regions = [("Lymphocyte", _square(10, 10, 10)), ("Lymphocyte", _square(14, 10, 10)),   # 60 % overlap
               ("Epithelial", _square(30, 30, 12))]
    raw = tmp_path / "raw"
    (raw / m.ARCHIVE).parent.mkdir(parents=True)
    with zipfile.ZipFile(raw / m.ARCHIVE, "w") as z:
        z.writestr(f"{ROOT}/", b"")
        for s in (use, excl, test):
            z.writestr(f"{ROOT}/{s}/", b"")
            z.writestr(f"{ROOT}/{s}/{s}_1.svs", _tiled_tiff(img, 32))
            z.writestr(f"{ROOT}/{s}/{s}_1.tif", b"never read")
            z.writestr(f"{ROOT}/{s}/{s}_1.xml", _region_xml(regions))
    lists = tmp_path / "lists"
    lists.mkdir()
    data = json.dumps({"patients": ["TCGA-CC-0003"], "universe": {"x": ["TCGA-AA-0001"]}}).encode()
    (lists / "tcga_test_patients.json").write_bytes(data)
    monkeypatch.setattr(m, "LIST_DIR", lists)
    read = []
    orig = zipfile.ZipFile.read
    monkeypatch.setattr(zipfile.ZipFile, "read", lambda self, name, pwd=None: read.append(name) or orig(self, name, pwd))
    entry = {"id": "monusac2020_unit", "labels": [{"native": n} for n in m.MASK_VALUES.values()],
             "split": {"use": ["train", "val"]}, "source": {"download_group": "monusac2020"}}
    args = {"archive_check": {"entries": 13, "slide_folders": 3, "triplets": 3}, "slides": [use, test],
            "exclude_slides": [excl], "test_patients": "tcga_test_patients.json",
            "test_patients_sha256": hashlib.sha256(data).hexdigest(), "min_area": 16, "dup_frac": 0.5, "min_width": 1.5,
            "group_from": r"re:/(?P<g>TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})-\d{2}[A-Z]-\d{2}-DX\d+/", "holdout_namespace": "tcga"}

    def run(**over):
        ctx = Context(entry, raw, tmp_path / "work", {**args, **over})
        recs = list(m.iter_records(ctx))
        mask = [r for r in recs if r["record_kind"] == "mask"]
        assert len(mask) == 1 and {r["group"] for r in recs} == {"TCGA-AA-0001"}
        return ctx, recs, np.asarray(Image.open(mask[0]["mask"]))

    ctx, recs, lm = run()
    assert read and all(f"/{use}/" in n and not n.endswith(".tif") for n in read)   # nothing of excl / test opened
    assert ctx.stats["skip:exclude_slides"] == 1 and ctx.stats["skip:tcga_test_patient:TCGA-CC-0003"] == 1
    assert ctx.stats["polygon_dropped:duplicate"] == 1 and (lm == 2).sum() == 100
    _, recs2, lm2 = run(dup_frac=0.8)                       # same window, same path: the map must follow the args
    assert (lm2 == 2).sum() == 140 and (lm2 == 1).sum() == 144
    assert [r["count"] for r in recs2 if r.get("count_label") == "Lymphocyte"] == [2]
