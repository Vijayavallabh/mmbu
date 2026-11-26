"""BM-Cells49 adapter: the registry entry agrees with the module; the stdlib xlsx reader (inline and shared strings,
absolute and relative sheet targets); the split-table checks; the polygon mask area; degenerate-outline,
duplicate and conflicting-label rules; crop and context window geometry; and a tiny synthetic release end to end. The
held-out (val) field there holds garbage bytes and a malformed annotation: it must never be opened or parsed. While
the real download is on disk, its split table is checked too."""
import copy
import json
import random
import re
import zipfile
from collections import Counter
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pytest
import yaml
from PIL import Image, ImageDraw

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import bmcells49 as m
from data_engine.download import raw_dir

ENTRY = yaml.safe_load((Path(__file__).resolve().parents[1] /
                        "data_engine/registry/datasets/bmcells49_cell_type.yaml").read_text())
NATIVES = [lab["native"] for lab in ENTRY["labels"]]
PATTERN = re.compile(ENTRY["adapter_args"]["image_pattern"][3:])
DATA_KEYS = ("expected_split_images", "expected_train_instances")
TOY = ["Myelocyte", "Mature lymphocyte", "Phagocyte"]


# ---- helpers -------------------------------------------------------------------------------------------------------
def _xlsx(path: Path, sheets: dict[str, list[list]], shared: bool = False) -> None:
    """Workbook with one worksheet per {name: rows}; text cells as inline strings with absolute sheet targets
    ('/xl/worksheets/...'), as in the release, or through a shared-string table with relative targets; numbers as plain
    values."""
    strings: list[str] = []
    parts = {}
    for k, (name, rows) in enumerate(sheets.items(), 1):
        body = []
        for r, row in enumerate(rows, 1):
            cells = []
            for c, v in enumerate(row):
                ref = f"{chr(65 + c)}{r}"
                if v is None:
                    continue
                if isinstance(v, (int, float)):
                    cells.append(f'<c r="{ref}"><v>{v}</v></c>')
                elif shared:
                    strings.append(str(v))
                    cells.append(f'<c r="{ref}" t="s"><v>{len(strings) - 1}</v></c>')
                else:
                    cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{escape(str(v))}</t></is></c>')
            body.append(f'<row r="{r}">{"".join(cells)}</row>')
        parts[f"xl/worksheets/sheet{k}.xml"] = f'<worksheet xmlns="{m._M}"><sheetData>{"".join(body)}</sheetData></worksheet>'
    parts["xl/workbook.xml"] = (f'<workbook xmlns="{m._M}" xmlns:r="{m._R}"><sheets>'
                                + "".join(f'<sheet name="{escape(n)}" sheetId="{k}" r:id="rId{k}"/>'
                                          for k, n in enumerate(sheets, 1)) + "</sheets></workbook>")
    parts["xl/_rels/workbook.xml.rels"] = (f'<Relationships xmlns="{m._PR}">' + "".join(
        f'<Relationship Id="rId{k}" Type="ws" Target="{"" if shared else "/xl/"}worksheets/sheet{k}.xml"/>'
        for k in range(1, len(sheets) + 1))
        + "</Relationships>")
    if shared:
        parts["xl/sharedStrings.xml"] = f'<sst xmlns="{m._M}">' + "".join(
            f"<si><t>{escape(s)}</t></si>" for s in strings) + "</sst>"
    with zipfile.ZipFile(path, "w") as z:
        for name, xml in parts.items():
            z.writestr(name, xml)


def _table(path: Path, train: list[str], val: list[str], **kw) -> None:
    head = ["number", "disease", "location"]
    rows = lambda stems: [head] + [[s.split("_")[0], "Some diagnosis", f"images/{s.split('_')[0]}/{s}.jpg"] for s in stems]  # noqa: E731
    _xlsx(path, {"fold1train": rows(train), "fold1test": rows(val), "fold2train": rows(val), "fold2test": rows(train)}, **kw)


def _sq(x0, y0, x1, y1) -> list[int]:
    """Closed-path polygon of the pixel rectangle x0..x1, y0..y1 (inclusive pixel indices)."""
    return [x0, y0, x1, y0, x1, y1, x0, y1]


def _ann(i, image_id, cat, poly) -> dict:
    p = np.asarray(poly).reshape(-1, 2)
    lo, hi = p.min(0), p.max(0)
    w, h = int(hi[0] - lo[0] + 1), int(hi[1] - lo[1] + 1)
    return {"id": i, "image_id": image_id, "category_id": cat, "bbox": [float(lo[0]), float(lo[1]), float(w), float(h)],
            "area": float(w * h), "segmentation": [[float(v) for v in poly]], "iscrowd": 0}


def _release(raw: Path, field=(90, 60)) -> dict:
    """Toy release: P0001_1 (train, three cells + one degenerate trace), P0001_2 (train, no annotation), P0003_1 (train,
    one cell), P0002_1 (val: garbage bytes and a malformed annotation, never opened or parsed)."""
    W, H = field
    yy, xx = np.mgrid[0:H, 0:W]
    for k, stem in enumerate(("P0001_1", "P0001_2", "P0003_1")):
        p = raw / "images" / stem[:5] / f"{stem}.jpg"
        p.parent.mkdir(parents=True, exist_ok=True)
        rgb = np.stack([(xx * 2 + 40 * k) % 256, (yy * 3) % 256, (xx + yy) % 256], axis=-1).astype(np.uint8)
        Image.fromarray(rgb).save(p, quality=95)
    (raw / "images" / "P0002").mkdir(parents=True)
    (raw / "images" / "P0002" / "P0002_1.jpg").write_bytes(b"not a jpeg: held-out images are never opened")
    _table(raw / "five_fold_split.xlsx", ["P0001_1", "P0001_2", "P0003_1"], ["P0002_1"])
    anns = [_ann(1, 7, 1, _sq(10, 10, 29, 25)),                          # Myelocyte, 20 x 16
            _ann(2, 7, 2, _sq(0, 40, 11, 59)),                           # Mature lymphocyte at the field edge
            _ann(3, 7, 3, _sq(40, 5, 79, 54)),                           # Phagocyte, 40 x 50 (the giant one)
            _ann(4, 7, 2, [50, 10, 80, 40, 50, 10, 80, 40]),             # open trace: degenerate outline
            _ann(6, 11, 1, _sq(30, 20, 49, 39))]                         # Myelocyte in the second training field
    bad = {"id": 5, "image_id": 9, "category_id": 99, "bbox": "?", "segmentation": "garbage", "iscrowd": 0}
    data = {"images": [{"id": 7, "file_name": "P0001_1.jpg", "width": W, "height": H},
                       {"id": 8, "file_name": "P0001_2.jpg", "width": W, "height": H},
                       {"id": 9, "file_name": "P0002_1.jpg", "width": W, "height": H},
                       {"id": 11, "file_name": "P0003_1.jpg", "width": W, "height": H}],
            "annotations": anns + [bad],
            "categories": [{"id": k, "name": n} for k, n in enumerate(TOY, 1)]}
    (raw / "annotation.json").write_text(json.dumps(data))
    return data


def _entry(**args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["id"] = "toy_bmcells49"
    e["source"]["download_group"] = "toy_bmcells49"
    e["labels"] = [{"native": n, "target": n.lower(), "provenance": "x"} for n in TOY]
    e["adapter_args"] = {k: v for k, v in e["adapter_args"].items() if k not in DATA_KEYS} | \
        {"module": "data_engine.adapters.custom.bmcells49", "workers": 1, "min_crop_px": 8, "context_frac": 0.5} | args
    return e


# ---- registry ------------------------------------------------------------------------------------------------------
def test_registry_entry_matches_module():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "bmcells49"
    assert ENTRY["split"]["use"] == ["train"] and len(NATIVES) == len(set(NATIVES)) == 49
    assert a["split_sheets"] == {"train": "fold1train", "val": "fold1test"}
    assert (a["split_image_col"], a["split_patient_col"]) == ("location", "number")
    assert a["expected_split_images"] == {"train": 1956, "val": 510}
    assert sorted(a["expected_train_instances"]) == sorted(NATIVES)
    assert sum(a["expected_train_instances"].values()) == 21_778
    for lab in ENTRY["labels"]:                                   # the per-class counts the provenance states
        n = re.search(r"and ([\d,]+) in the rotation-1 training part", lab["provenance"]).group(1)
        assert a["expected_train_instances"][lab["native"]] == int(n.replace(",", ""))
    p = m.params(Context(ENTRY, Path("/nonexistent"), Path("/nonexistent"), a))
    assert (p["crop_margin"], p["min_crop_px"], p["context_frac"], p["quality"]) == (0.25, 96, 0.5, 95)
    assert {t["type"] for t in ENTRY["tasks"]} == {"ungrounded_classification", "grounded_box", "grounded_mask"}
    ctx = Context(ENTRY, Path("/x"), Path("/x"), a)
    assert ctx.group("images/P0042/P0042_7.jpg#cell123") == "P0042" == ctx.group("images/P0042/P0042_7.jpg#context9")
    assert PATTERN.match("images/P0042/P0042_7.jpg") and not PATTERN.match("images/P0042/P0043_7.jpg")


# ---- xlsx and split table ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("shared", [False, True])
def test_read_xlsx(tmp_path, shared):
    p = tmp_path / "t.xlsx"
    _xlsx(p, {"a": [["number", "location", "n"], ["P0001", "images/P0001/P0001_1.jpg", 3], [None, None, None],
                    ["P0002", "x", None]], "b": [["only header"]]}, shared=shared)
    book = m.read_xlsx(p)
    assert book["a"] == [{"number": "P0001", "location": "images/P0001/P0001_1.jpg", "n": "3"},
                         {"number": "P0002", "location": "x", "n": ""}]
    assert book["b"] == []


def test_read_split_table_and_its_checks(tmp_path):
    p = tmp_path / "s.xlsx"
    sheets = {"train": "fold1train", "val": "fold1test"}
    _table(p, ["P0001_1", "P0001_2", "P0003_1"], ["P0002_1"])
    split_of, patient_of = m.read_split_table(p, sheets, "location", "number", PATTERN, {"train": 3, "val": 1})
    assert split_of == {"images/P0001/P0001_1.jpg": "train", "images/P0001/P0001_2.jpg": "train",
                        "images/P0003/P0003_1.jpg": "train", "images/P0002/P0002_1.jpg": "val"}
    assert patient_of["images/P0003/P0003_1.jpg"] == "P0003"
    with pytest.raises(AdapterError, match="lists 3 images"):
        m.read_split_table(p, sheets, "location", "number", PATTERN, {"train": 4})
    with pytest.raises(AdapterError, match="no sheet"):
        m.read_split_table(p, {"train": "fold9train"}, "location", "number", PATTERN)
    with pytest.raises(AdapterError, match="lacks the columns"):
        m.read_split_table(p, sheets, "图片地址", "number", PATTERN)
    _table(p, ["P0001_1"], ["P0001_2"])                           # one patient in both parts
    with pytest.raises(AdapterError, match=r"\['P0001'\] are in both"):
        m.read_split_table(p, sheets, "location", "number", PATTERN)
    _table(p, ["P0001_1", "P0002_1"], ["P0002_1"])                # one image in both parts
    with pytest.raises(AdapterError, match="listed twice"):
        m.read_split_table(p, sheets, "location", "number", PATTERN)
    head = ["number", "disease", "location"]
    _xlsx(p, {"fold1train": [head, ["P0001", "d", "images/P0002/P0002_1.jpg"]], "fold1test": [head]})
    with pytest.raises(AdapterError, match="does not name an image of patient"):
        m.read_split_table(p, sheets, "location", "number", PATTERN)


# ---- instances -----------------------------------------------------------------------------------------------------
def _fill(poly) -> int:
    im = Image.new("1", (130, 130), 0)
    ImageDraw.Draw(im).polygon([tuple(map(int, p)) for p in poly], fill=1, outline=1)
    return int(np.asarray(im).sum())


def _bbox(poly) -> tuple:
    p = np.asarray(poly)
    lo, hi = p.min(0), p.max(0)
    return int(lo[0]), int(lo[1]), int(hi[0] - lo[0] + 1), int(hi[1] - lo[1] + 1)


def test_pixel_area_is_the_mask_size():
    from data_engine.adapters.masks import polygons_to_mask
    rng = random.Random(1)
    polys = [[[0, 0], [9, 0], [9, 9], [0, 9]], [[0, 0], [5, 0], [5, 3], [8, 3], [8, 9], [0, 9]], [[3, 4], [9, 10], [3, 16]]]
    for _ in range(40):                                           # star polygons with long oblique edges
        n = rng.randint(3, 40)
        angles = sorted(rng.uniform(0, 2 * np.pi) for _ in range(n))
        polys.append([[round(60 + rng.uniform(5, 50) * np.cos(t)), round(60 + rng.uniform(5, 50) * np.sin(t))]
                      for t in angles])
    for poly in polys:
        area = m.pixel_area(np.array(poly), _bbox(poly))
        assert area == _fill(poly) == polygons_to_mask([np.ravel(poly).tolist()], 130, 130).sum()
    assert m.pixel_area(np.array(_sq(0, 0, 9, 9)).reshape(-1, 2), (0, 0, 10, 10)) == 100
    trace = [[0, 0], [30, 10], [60, 0], [30, 10]]                   # out and back: no enclosed area
    assert m.pixel_area(np.array(trace), _bbox(trace)) < 0.15 * 61 * 11


def _inst(i, label, x0, y0, x1, y1, poly=None):
    p = np.asarray(poly if poly is not None else _sq(x0, y0, x1, y1)).reshape(-1, 2)
    bbox = (x0, y0, x1 - x0 + 1, y1 - y0 + 1)
    return m.Instance(i, label, bbox, p, m.pixel_area(p, bbox))


def test_clean_instances():
    inst = [_inst(1, "a", 0, 0, 9, 9), _inst(2, "a", 0, 0, 9, 10),          # same cell twice (IoU 0.91)
            _inst(3, "a", 20, 0, 29, 9), _inst(4, "b", 20, 0, 29, 9),         # conflicting labels
            _inst(5, "b", 40, 0, 49, 9), _inst(6, "b", 45, 0, 54, 9),         # neighbours (IoU 0.33)
            _inst(7, "a", 60, 0, 90, 20, poly=[60, 0, 90, 20, 60, 0, 90, 20])]  # degenerate trace
    st = Counter()
    kept = m.clean_instances(inst, 0.15, 0.7, st)
    assert [i.ann_id for i in kept] == [1, 5, 6]
    assert st == Counter({"skip:degenerate_outline": 1, "skip:duplicate_instance": 1, "skip:conflicting_instance": 2})
    assert m.box_iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(1 / 3) and m.box_iou((0, 0, 1, 1), (2, 2, 1, 1)) == 0


def test_parse_instance_format_checks():
    name_of = {1: "a"}
    st = Counter()
    good = _ann(1, 0, 1, _sq(2, 3, 11, 9))
    inst = m.parse_instance(good, name_of, 20, 20, st)
    assert inst.bbox == (2, 3, 10, 7) and inst.label == "a" and inst.area == 70
    assert m.parse_instance({**good, "iscrowd": 1}, name_of, 20, 20, st) is None and st["skip:crowd_annotation"] == 1
    assert m.parse_instance({**good, "segmentation": [[1.0, 2.0, 3.0, 4.0]]}, name_of, 20, 20, st) is None
    assert st["skip:degenerate_outline"] == 1
    for bad, match in [({"category_id": 2}, "unknown category_id"), ({"bbox": [2.0, 3.0, 10.0, 8.0]}, "extent"),
                       ({"bbox": [2.5, 3.0, 10.0, 7.0]}, "non-integer"), ({"segmentation": [[1, 2, 3, 4, 5, 6]] * 2}, "one polygon"),
                       ({"bbox": None}, "no \\[x, y, w, h\\] bbox")]:
        with pytest.raises(AdapterError, match=match):
            m.parse_instance({**good, **bad}, name_of, 20, 20, Counter())
    with pytest.raises(AdapterError, match="leaves the"):
        m.parse_instance(good, name_of, 11, 20, Counter())


# ---- windows ------------------------------------------------------------------------------------------------------
def test_crop_window_geometry():
    assert m.crop_window((100, 100, 40, 20), 1000, 600, 0.25, 8) == (90, 80, 60, 60)          # centred, side 1.5 L
    assert m.crop_window((0, 0, 40, 20), 1000, 600, 0.25, 8) == (0, 0, 60, 60)                # shifted inward
    assert m.crop_window((980, 590, 20, 10), 1000, 600, 0.25, 8) == (970, 570, 30, 30)
    assert m.crop_window((100, 100, 10, 10), 1000, 600, 0.25, 96) == (57, 57, 96, 96)         # min side
    assert m.crop_window((0, 100, 900, 400), 1000, 600, 0.25, 96) == (0, 0, 1000, 600)        # clipped to the field


def test_context_window_geometry():
    rng = random.Random(0)
    for _ in range(2000):
        W, H = rng.choice([(2736, 1824), (1824, 1216), (300, 200)])
        w, h = rng.randint(1, min(W, 400)), rng.randint(1, min(H, 400))
        x, y = rng.randint(0, W - w), rng.randint(0, H - h)
        x0, y0, sw, sh = win = m.context_window((x, y, w, h), W, H, 0.5, 0.1, f"k{x}:{y}")
        side = max(round(0.5 * H), int(np.ceil(round(max(w, h) * 1.2, 6))))
        assert (sw, sh) == (min(side, W), min(side, H))
        assert 0 <= x0 <= x and x + w <= x0 + sw <= W and 0 <= y0 <= y and y + h <= y0 + sh <= H
        assert win == m.context_window((x, y, w, h), W, H, 0.5, 0.1, f"k{x}:{y}")       # deterministic
        cx0, cy0, cw, ch = m.crop_window((x, y, w, h), W, H, 0.25, 96)
        assert 0 <= cx0 <= x and x + w <= cx0 + cw <= W and 0 <= cy0 <= y and y + h <= cy0 + ch <= H
    # in the field interior the cell keeps its margin on every side, at different positions for different keys
    pos = {m.context_window((1000, 800, 200, 200), 2736, 1824, 0.5, 0.1, f"k{i}")[:2] for i in range(20)}
    assert len(pos) > 10 and all(1000 + 200 + 20 - 912 <= x0 <= 1000 - 20 and 800 + 200 + 20 - 912 <= y0 <= 800 - 20
                                 for x0, y0 in pos)
    assert m.context_window((10, 10, 1900, 1500), 2736, 1824, 0.5, 0.1, "giant")[2:] == (2280, 1824)


# ---- end to end ----------------------------------------------------------------------------------------------------
def test_end_to_end(tmp_path):
    raw = tmp_path / "bm"
    _release(raw)
    st = Counter()
    recs = list(iter_dataset(_entry(), raw, stats=st, source="raw"))
    assert st["invalid_records"] == 0 and st["skipped_split:val"] == 1 and st["annotations_not_used:val"] == 1
    assert st["skip:no_annotations"] == 1 and st["skip:degenerate_outline"] == 1 and st["fields"] == 2
    assert st["instances"] == 4 and st["files_written"] == 8 and st["at_field_edge"] == 1
    assert [r["relpath"] for r in recs] == [f"images/P0001/P0001_1.jpg#{k}{i}" for i in (1, 2, 3)
                                            for k in ("cell", "context")] + \
        ["images/P0003/P0003_1.jpg#cell6", "images/P0003/P0003_1.jpg#context6"]
    for r in recs:
        stem = r["relpath"].split("#")[0]
        field = np.asarray(Image.open(raw / stem).convert("RGB")).astype(int)
        assert r["official_split"] == "train" and r["group"] == stem[7:12] and r["dataset_id"] == "toy_bmcells49"
        assert r["detection_ok"] is False if "#context" in r["relpath"] else "detection_ok" not in r
        x0, y0, w, h = r["crop_box"] if "#cell" in r["relpath"] else r["context_box"]
        img = np.asarray(Image.open(r["image"]).convert("RGB")).astype(int)
        assert img.shape == (h, w, 3) and r["size"] == [w, h]
        assert np.abs(img - field[y0:y0 + h, x0:x0 + w]).mean() < 3           # the field's pixels (JPEG q95)
    cell = {r["ann_id"]: r for r in recs if "#cell" in r["relpath"]}
    ctx = {r["ann_id"]: r for r in recs if "#context" in r["relpath"]}
    assert [cell[i]["labels"] for i in (1, 2, 3, 6)] == [["Myelocyte"], ["Mature lymphocyte"], ["Phagocyte"], ["Myelocyte"]]
    assert all(not r["boxes"] and r["segments"] is None and r["count"] is None for r in cell.values())
    assert cell[1]["crop_box"] == [5, 3, 30, 30] and cell[1]["cell_box"] == [5, 7, 20, 16]
    assert cell[3]["crop_box"] == [15, 0, 75, 60]             # 1.5 x 50 px: clipped to the 60 px height, moved inside the width
    assert cell[2]["at_field_edge"] is True and cell[1]["at_field_edge"] is False
    for i, r in ctx.items():
        assert r["labels"] == [] and r["box_labels"] == cell[i]["labels"] and r["count"] is None
        x0, y0 = r["context_box"][:2]
        bx, by, bw, bh = r["boxes"][0]
        poly = np.asarray(r["segments"][0]["segmentation"][0]).reshape(-1, 2)
        assert r["segments"][0]["label"] == r["box_labels"][0]
        assert (poly.min(0).tolist(), (poly.max(0) - poly.min(0) + 1).tolist()) == ([bx, by], [bw, bh])
        assert 0 <= bx and bx + bw <= r["size"][0] and 0 <= by and by + bh <= r["size"][1]
    assert ctx[3]["size"] == [60, 60] and ctx[1]["size"] == [30, 30]          # max(0.5 H, 1.2 L), giant cell widened
    # a second run decodes nothing, writes nothing and yields the same records
    st2 = Counter()
    again = list(iter_dataset(_entry(), raw, stats=st2, source="raw"))
    assert st2["files_written"] == 0 and again == recs
    # the writer pool (two fields to write) gives the same files
    first = {r["image"]: Path(r["image"]).read_bytes() for r in recs}
    for f in (raw / "_derived").rglob("*.jpg"):
        f.unlink()
    st3 = Counter()
    pooled = list(iter_dataset(_entry(workers=2), raw, stats=st3, source="raw"))
    assert st3["files_written"] == 8 and pooled == recs
    assert all(Path(k).read_bytes() == v for k, v in first.items())


@pytest.mark.parametrize("change, match", [
    ("extra_jpeg", "JPEGs on disk are not in the split table"),
    ("missing_jpeg", "table images are not on disk"),
    ("categories", "not exactly the registry natives"),
    ("unlisted_image", "is not in the split table"),
    ("counts", "differ from expected_train_instances"),
    ("split_size", "expected_split_images says"),
    ("size", "annotation.json says RGB"),
])
def test_release_checks(tmp_path, change, match):
    raw = tmp_path / "bm"
    data = _release(raw)
    args = {}
    if change == "extra_jpeg":
        (raw / "images" / "P0004").mkdir()
        (raw / "images" / "P0004" / "P0004_1.jpg").write_bytes(b"x")
    elif change == "missing_jpeg":
        (raw / "images" / "P0001" / "P0001_2.jpg").unlink()
    elif change == "categories":
        data["categories"][2]["name"] = "Macrophage"
    elif change == "unlisted_image":
        data["images"].append({"id": 10, "file_name": "P0009_1.jpg", "width": 90, "height": 60})
    elif change == "counts":
        args["expected_train_instances"] = {"Myelocyte": 2, "Mature lymphocyte": 2, "Phagocyte": 2}
    elif change == "split_size":
        args["expected_split_images"] = {"train": 3, "val": 2}
    elif change == "size":
        data["images"][0]["width"] = 91                                       # the JPEG is 90 px wide
    (raw / "annotation.json").write_text(json.dumps(data))
    with pytest.raises(AdapterError, match=match):
        list(iter_dataset(_entry(**args), raw, source="raw"))


def test_expected_counts_pass_when_right(tmp_path):
    raw = tmp_path / "bm"
    _release(raw)
    args = {"expected_train_instances": {"Myelocyte": 2, "Mature lymphocyte": 2, "Phagocyte": 1},
            "expected_split_images": {"train": 3, "val": 1}}
    assert len(list(iter_dataset(_entry(**args), raw, source="raw"))) == 8      # counts include the degenerate trace


# ---- the real release (while it is on disk) ------------------------------------------------------------------------
REAL = raw_dir(ENTRY)


@pytest.mark.skipif(not (REAL / "five_fold_split.xlsx").is_file(), reason="BM-Cells49 raw download not on disk")
def test_real_split_table():
    a = ENTRY["adapter_args"]
    split_of, patient_of = m.read_split_table(REAL / a["split_table"], a["split_sheets"], a["split_image_col"],
                                              a["split_patient_col"], PATTERN, a["expected_split_images"])
    assert Counter(split_of.values()) == Counter({"train": 1956, "val": 510})
    assert len({patient_of[r] for r, s in split_of.items() if s == "train"}) == 389
    assert len({patient_of[r] for r, s in split_of.items() if s == "val"}) == 98
    book = m.read_xlsx(REAL / a["split_table"])
    held = [{r["location"] for r in book[f"fold{k}test"]} for k in range(1, 6)]
    assert sum(map(len, held)) == len(set().union(*held)) == 2466             # the held-out parts partition the release
