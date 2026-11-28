"""HuBMAP 'Hacking the Kidney' (hubmap_htk_glomeruli): the member-review rules on the archive's real member names (exactly
the 15 training WSIs and their two JSON files pass; no public-test or private-test id, prediction, colon, HPA or figure
member), the TIFF region reader on synthetic files of the release's four layouts (JPEG tiles, Deflate channel planes,
uncompressed tiles, uncompressed planes) with the OME pixel size and donor, the adapter on a synthetic release (tiles
around the glomeruli, masks and boxes from the polygons, donor groups, the layout guards), the registry entry and its
ledger approval, and skipif-guarded checks on the real extracted members (per-WSI counts, holdout, nothing of the
validation or test WSIs on disk)."""
import copy
import io
import json
import os
import struct
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image, ImageDraw

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import hubmap_htk as hh
from data_engine.download import _excluded, _extract_cfg
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_ledger

ENTRY = yaml.safe_load((DATASETS / "hubmap_htk_glomeruli.yaml").read_text())
A = ENTRY["adapter_args"]
REAL_RAW = Path("/home/prachh/work/mmbu/raw/hubmap_htk")
MEMBERS = REAL_RAW / "_downloads" / "data.zip.members.txt"
TRAIN, NEVER = A["train_wsis"], A["never_open_wsis"]


# ---- member review (fetch_config hubmap_htk.extract) -------------------------------------------------------------------
def _kept_names(ids):
    return ({f"data/hubmap/kidney/images/train/{i}.tiff" for i in ids} | {f"data/hubmap/kidney/gt_masks/{i}.json" for i in ids}
            | {f"data/hubmap/kidney/gt_masks/{i}-anatomical-structure.json" for i in ids})


def test_member_rules_keep_training_members_only():
    cfg = _extract_cfg("hubmap_htk")
    assert cfg["manual_reviewed"] is True
    excl = cfg["exclude"]
    assert not [n for n in _kept_names(TRAIN) if _excluded(n, excl)]
    assert not _excluded("data.zip", excl)
    for i in NEVER:                                                 # public test sits in images/train/ in the deposit
        for name in _kept_names([i]) | {f"data/hubmap/kidney/images/test/{i}.tiff",
                                        f"data/hubmap/kidney/pred_masks/1-tom/pred_{i}.png"}:
            assert _excluded(name, excl), name
    for name in ("data/hubmap/kidney/pred_masks/3-wgo/pred_0486052bb.png", "data/hubmap/kidney/pred_masks_watershed/x.png",
                 "data/hubmap/colon/HuBMAP-metadata.csv", "data/hpa/kidney/images/1.tif", "data/hubmap/colon/images/x.tiff",
                 "data/source_data_for_figures_3_and_4/hubmap/kidney/merged-tom.txt", "__MACOSX/x"):
        assert _excluded(name, excl), name


@pytest.mark.skipif(not MEMBERS.exists(), reason="HuBMAP member list not on disk")
def test_real_member_list_passes_exactly_the_45_training_members():
    excl = _extract_cfg("hubmap_htk")["exclude"]
    names = [line.split("\t")[2] for line in MEMBERS.read_text().splitlines() if not line.startswith("#")]
    assert len(names) == 2314
    kept = {n for n in names if not _excluded(n, excl)}
    assert kept == _kept_names(TRAIN)
    assert not [n for n in kept if any(i in n for i in NEVER)]
    on_train_dir = {n.rsplit("/", 1)[1][:-5] for n in names if n.startswith("data/hubmap/kidney/images/train/")}
    assert on_train_dir == set(TRAIN) | set(NEVER[:5])              # the deposit files the 5 public-test WSIs as train


# ---- synthetic TIFFs --------------------------------------------------------------------------------------------------
def write_tiff(path: Path, ifds) -> None:
    """Minimal little-endian classic TIFF: ifds = [(tags {tag: (type, values | str)}, chunks, 'tile' | 'strip')]."""
    buf, link = bytearray(b"II*\x00\x00\x00\x00\x00"), 4
    for tags, chunks, kind in ifds:
        offs = []
        for c in chunks:
            buf += b"\0" * (len(buf) % 2)
            offs.append(len(buf))
            buf += c
        t = dict(tags)
        ot, ct = (324, 325) if kind == "tile" else (273, 279)
        t[ot], t[ct] = (4, offs), (4, [len(c) for c in chunks])
        buf += b"\0" * (len(buf) % 2)
        ifd = len(buf)
        struct.pack_into("<I", buf, link, ifd)
        entries = sorted(t.items())
        extra = ifd + 2 + 12 * len(entries) + 4
        head, body = bytearray(struct.pack("<H", len(entries))), bytearray()
        for tag, (typ, vals) in entries:
            if typ == 2:
                raw = vals.encode("utf-8") + b"\0"
                count = len(raw)
            elif typ == 5:
                raw, count = b"".join(struct.pack("<II", n, d) for n, d in vals), len(vals)
            else:
                raw, count = struct.pack(f"<{len(vals)}{'H' if typ == 3 else 'I'}", *vals), len(vals)
            if len(raw) <= 4:
                head += struct.pack("<HHI", tag, typ, count) + raw.ljust(4, b"\0")
            else:
                body += b"\0" * ((extra + len(body)) % 2)
                head += struct.pack("<HHII", tag, typ, count, extra + len(body))
                body += raw
        link = ifd + len(head)
        buf += head + b"\0\0\0\0" + body
    path.write_bytes(bytes(buf))


def ome(mpp=None, name="default.png", channels=(), filename=None):
    px = f' PhysicalSizeX="{mpp}" PhysicalSizeXUnit="µm" PhysicalSizeY="{mpp}" PhysicalSizeYUnit="µm"' if mpp else ""
    ch = "".join(f'<Channel ID="Channel:0:{i}" Name="{c}"/>' for i, c in enumerate(channels))
    td = f'<TiffData><UUID FileName="{filename}">urn:uuid:x</UUID></TiffData>' if filename else ""
    return f'<OME><Image ID="Image:0" Name="{name}"><Pixels{px}>{ch}{td}</Pixels></Image></OME>'


def _tiles(a: np.ndarray, t: int):
    h, w = a.shape[:2]
    for ty in range(-(-h // t)):
        for tx in range(-(-w // t)):
            blk = np.zeros((t, t) + a.shape[2:], np.uint8)
            part = a[ty * t:(ty + 1) * t, tx * t:(tx + 1) * t]
            blk[:part.shape[0], :part.shape[1]] = part
            yield blk


def write_layout(path: Path, a: np.ndarray, layout: str, desc: str, t: int = 128) -> None:
    h, w = a.shape[:2]
    base = {256: (4, [w]), 257: (4, [h]), 270: (2, desc)}
    if layout == "jpeg_tiles":
        chunks = []
        for blk in _tiles(a, t):
            bio = io.BytesIO()
            Image.fromarray(blk).save(bio, format="JPEG", quality=95, subsampling=0)
            chunks.append(bio.getvalue())
        tags = {**base, 258: (3, [8, 8, 8]), 259: (3, [7]), 262: (3, [6]), 277: (3, [3]), 284: (3, [1]),
                322: (4, [t]), 323: (4, [t])}
        write_tiff(path, [(tags, chunks, "tile")])
    elif layout == "raw_tiles":
        tags = {**base, 258: (3, [8, 8, 8]), 259: (3, [1]), 262: (3, [2]), 277: (3, [3]), 284: (3, [1]),
                322: (4, [t]), 323: (4, [t]), 282: (5, [(20000, 1)]), 283: (5, [(20000, 1)]), 296: (3, [3])}
        write_tiff(path, [(tags, [blk.tobytes() for blk in _tiles(a, t)], "tile")])
    elif layout == "deflate_planes":
        ifds = []
        for c in range(3):
            tags = {256: (4, [w]), 257: (4, [h]), 258: (3, [8]), 259: (3, [8]), 262: (3, [1]), 277: (3, [1]),
                    284: (3, [1]), 322: (4, [t]), 323: (4, [t])}
            if c == 0:
                tags[270] = (2, desc)
            ifds.append((tags, [zlib.compress(blk.tobytes()) for blk in _tiles(a[..., c], t)], "tile"))
        write_tiff(path, ifds)
    else:                                                           # planar strips
        tags = {**base, 258: (3, [8, 8, 8]), 259: (3, [1]), 262: (3, [2]), 277: (3, [3]), 284: (3, [2]), 278: (4, [h])}
        write_tiff(path, [(tags, [np.ascontiguousarray(a[..., c]).tobytes() for c in range(3)], "strip")])


def _slide(seed: int, w: int, h: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, (h // 32 + 1, w // 32 + 1, 3)).astype(np.uint8)
    tex = np.asarray(Image.fromarray(small).resize((w, h), Image.BICUBIC)).astype(np.int32)
    return np.clip(np.stack([150 + tex[..., 0] // 3, 70 + tex[..., 1] // 3, 150 + tex[..., 2] // 3], -1), 0, 255).astype(np.uint8)


@pytest.mark.parametrize("layout", ["jpeg_tiles", "raw_tiles", "deflate_planes", "planar_strips"])
def test_wsi_region_reads(tmp_path, layout):
    a = _slide(1, 300, 260)
    desc = ome(0.65, "VAN0005-RK-8-2-PAS_FFPE_pyr", ("red", "green", "blue") if layout == "deflate_planes" else ())
    write_layout(tmp_path / "s.tiff", a, layout, desc)
    wsi = hh.WSI(tmp_path / "s.tiff", 0.5)
    assert (wsi.w, wsi.h) == (300, 260) and wsi.mpp == 0.65 and wsi.mpp_source == "ome" and wsi.donor() == "VAN0005"
    got = wsi.read(-20, 100, 200, 200)                               # crosses tiles and the left / bottom edges
    want = np.full((200, 200, 3), 255, np.uint8)
    want[0:160, 20:200] = a[100:260, 0:180]
    tol = 3.0 if layout == "jpeg_tiles" else 0.0
    assert float(np.abs(got.astype(int) - want.astype(int)).mean()) <= tol
    assert (got[:, :20] == 255).all() and (got[160:] == 255).all()


def test_wsi_pixel_size_sources_and_guards(tmp_path):
    a = _slide(2, 64, 64)
    write_layout(tmp_path / "tags.tiff", a, "raw_tiles", ome(None, filename="VAN0011-RK-33-2-PAS.ome.tif"), t=32)
    w = hh.WSI(tmp_path / "tags.tiff", 0.5)
    assert (w.mpp, w.mpp_source, w.donor()) == (0.5, "tiff_tags", "VAN0011")      # 20000 px/cm
    write_layout(tmp_path / "none.tiff", a, "planar_strips", '{"axes": "TZCXY"}')
    assert (hh.WSI(tmp_path / "none.tiff", 0.5).mpp_source, hh.WSI(tmp_path / "none.tiff", 0.5).donor()) == ("default", None)
    with pytest.raises(AdapterError):
        hh.WSI(tmp_path / "none.tiff", None)
    write_layout(tmp_path / "bgr.tiff", a, "deflate_planes", ome(0.5, channels=("blue", "green", "red")), t=32)
    with pytest.raises(AdapterError):
        hh.WSI(tmp_path / "bgr.tiff", 0.5)


# ---- adapter on a synthetic release --------------------------------------------------------------------------------------
IDS = ["aaaaaaaa1", "bbbbbbbb2"]


def _circle(cx, cy, r, n=40):
    return [[float(cx + r * np.cos(2 * np.pi * i / n)), float(cy + r * np.sin(2 * np.pi * i / n))] for i in range(n)] + \
        [[float(cx + r), float(cy)]]


def make_raw(tmp: Path, name: str = "glomerulus") -> Path:
    raw = tmp / "hubmap_htk"
    img_dir, gt_dir = raw / hh.IMG_DIR, raw / hh.GT_DIR
    img_dir.mkdir(parents=True)
    gt_dir.mkdir(parents=True)
    centres = {IDS[0]: [(300, 300), (900, 400), (1200, 1200)], IDS[1]: [(400, 450), (1100, 1050)]}
    for k, (wsi, layout, desc) in enumerate(((IDS[0], "deflate_planes", ome(0.5, channels=("red", "green", "blue"))),
                                             (IDS[1], "planar_strips", ome(0.5, "VAN0042-LK-1-2-PAS_FFPE_pyr")))):
        a = _slide(10 + k, 1500, 1500)
        im = Image.fromarray(a)
        d = ImageDraw.Draw(im)
        feats = []
        for cx, cy in centres[wsi]:
            pts = _circle(cx, cy, 60)
            d.polygon([tuple(p) for p in pts], fill=(110, 40, 120))
            feats.append({"type": "Feature", "id": "PathAnnotationObject",
                          "geometry": {"type": "Polygon", "coordinates": [pts]},
                          "properties": {"classification": {"name": name, "colorRGB": -1}, "isLocked": False}})
        write_layout(img_dir / f"{wsi}.tiff", np.asarray(im), layout, desc)
        (gt_dir / f"{wsi}.json").write_text(json.dumps(feats))
        (gt_dir / f"{wsi}-anatomical-structure.json").write_text("[]")
    (raw / "_downloads").mkdir()
    (raw / "_downloads" / "data.zip").write_bytes(b"x")
    return raw


def _entry(**args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"train_wsis": IDS, "expected_wsis": 2, "expected_glomeruli": {"train": 5},
                              "patch": {"size": 256, "mpp": 1.0}, "min_area": 100, "workers": 1, **args})
    return e


def _run(raw: Path, entry: dict):
    st = Counter()
    return list(iter_dataset(entry, raw, raw.parent / "work", st, source="raw")), st


def test_tiles_around_glomeruli(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = _run(raw, _entry())
    assert not st.get("invalid_records") and st["wsis"] == 2 and st["glomeruli"] == 5
    assert st["mpp_source:ome"] == 2 and len(recs) == st["tiles"] >= 4
    for r in recs:
        assert r["size"] == [256, 256] and r["official_split"] == "train" and r["count"] is None
        assert r["mask_values"] == {"1": "glomerulus"} and r["mask_labels"] == ["glomerulus"]
        assert len(r["boxes"]) == len(r["box_labels"]) >= 1 and r["detection_ok"] is True
        x, y, e, e2 = r["tile_box_level0"]
        assert e == e2 == 512 and r["relpath"] == f"{hh.IMG_DIR}/{r['wsi']}.tiff#x{x}_y{y}"
        m = np.asarray(Image.open(r["mask"]))
        assert m.shape == (256, 256) and set(np.unique(m)) <= {0, 1} and m.any()
        for bx, by, bw, bh in r["boxes"]:                           # a box covers mask pixels
            assert m[int(by):int(by + bh), int(bx):int(bx + bw)].any()
    groups = {r["wsi"]: r["group"] for r in recs}
    assert groups == {IDS[0]: IDS[0], IDS[1]: "VAN0042"}             # donor from the OME image name, else the WSI id
    whole = Counter()
    for r in recs:                                                   # every glomerulus wholly inside some tile
        x, y, e, _ = r["tile_box_level0"]
        for cx, cy in ([(300, 300), (900, 400), (1200, 1200)] if r["wsi"] == IDS[0] else [(400, 450), (1100, 1050)]):
            if x <= cx - 60 and y <= cy - 60 and cx + 60 <= x + e and cy + 60 <= y + e:
                whole[(r["wsi"], cx, cy)] += 1
    assert len(whole) == 5
    a = [r for r in recs if r["wsi"] == IDS[0]]
    for i, r in enumerate(a):                                        # tiles of a WSI overlap by <= 25 %
        for s in a[i + 1:]:
            (x0, y0, e, _), (x1, y1, _, _) = r["tile_box_level0"], s["tile_box_level0"]
            assert max(0, min(x0, x1) + e - max(x0, x1)) * max(0, min(y0, y1) + e - max(y0, y1)) <= 0.25 * e * e
    _, st2 = _run(raw, _entry())
    assert st2["wsi_cache_hits"] == 2


@pytest.mark.parametrize("damage", ["never_open_id", "test_folder", "stray_file", "label", "count", "missing_json"])
def test_layout_drift_raises(tmp_path, damage):
    raw = make_raw(tmp_path, "sclerotic" if damage == "label" else "glomerulus")
    if damage == "never_open_id":
        (raw / hh.IMG_DIR / f"{NEVER[0]}.tiff").write_bytes(b"x")
    elif damage == "test_folder":
        (raw / "data/hubmap/kidney/images/test").mkdir()
    elif damage == "stray_file":
        (raw / hh.GT_DIR / "notes.txt").write_text("x")
    elif damage == "missing_json":
        (raw / hh.GT_DIR / f"{IDS[1]}.json").unlink()
    e = _entry(expected_glomeruli={"train": 6}) if damage == "count" else _entry()
    with pytest.raises(AdapterError):
        _run(raw, e)


def test_no_usable_split_reads_nothing(tmp_path):
    e = _entry()
    e["split"]["use"] = ["val"]
    recs, st = _run(tmp_path / "missing_raw", e)
    assert not recs and st["skipped_split:train"] == 1


# ---- registry entry and ledger ---------------------------------------------------------------------------------------
def test_registry_entry():
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "hubmap_htk"
    assert ENTRY["split"]["use"] == ["train"] and A["status"].startswith("VERIFIED") and "training_hold" not in ENTRY
    assert len(set(TRAIN)) == 15 and len(set(NEVER)) == 15 and not set(TRAIN) & set(NEVER)
    assert A["expected_glomeruli"] == {"train": 3785} and A["label_values"] == {"glomerulus": "glomerulus"}
    assert {lab["native"] for lab in ENTRY["labels"]} == {"glomerulus"} and A["patch"] == {"size": 1024, "mpp": 1.0}
    assert {t["type"] for t in ENTRY["tasks"]} == {"grounded_mask", "grounded_box", "detection"}   # no counting
    assert ENTRY["license"]["tier"] == "A" and ENTRY["mmbu_source_risk"] == "possible_source"
    assert ENTRY["source"]["download"][0]["md5"] == "7b94d816d4faf84bb562e447be8eb566"
    vc = A["verified_counts"]
    assert sum(vc["records"].values()) == sum(vc["tiles_per_wsi"].values()) == 1616 and sorted(vc["tiles_per_wsi"]) == sorted(TRAIN)
    assert sum(vc["glomeruli_coverage"].values()) == 3785


def test_ledger_row_is_approved():
    assert load_ledger()["hubmap_htk_glomeruli"]["status"] == "approved"
    assert_dataset_approved("hubmap_htk_glomeruli")


# ---- real extracted members --------------------------------------------------------------------------------------------
@pytest.mark.skipif(not (REAL_RAW / hh.IMG_DIR).is_dir(), reason="HuBMAP training members not extracted")
def test_real_release_records():
    for dirpath, dirnames, filenames in os.walk(REAL_RAW):           # nothing of the validation / test WSIs on disk
        rel = Path(dirpath).relative_to(REAL_RAW)
        if rel.parts[:1] in (("_downloads",), ("_derived",)):
            continue
        for name in dirnames + filenames:
            assert not any(i in name for i in NEVER) and "test" not in name.lower(), rel / name
    assert sorted(p.stem for p in (REAL_RAW / hh.IMG_DIR).glob("*.tiff")) == sorted(TRAIN)
    st = Counter()
    recs = list(iter_dataset(ENTRY, REAL_RAW, None, st, source="raw"))
    assert not st.get("invalid_records") and st["glomeruli"] == 3785 and st["wsis"] == 15
    assert (st["mpp_source:ome"], st["mpp_source:default"]) == (13, 2)
    assert len(recs) == 1616 and Counter(r["split"] for r in recs) == {"train": 1402, "holdout": 214}
    assert sum(len(r["boxes"]) for r in recs) == 5518 and max(len(r["boxes"]) for r in recs) <= 10
    assert {r["group"] for r in recs if r["split"] == "holdout"} == {"VAN0006", "e79de561c"}
    groups = {r["wsi"]: r["group"] for r in recs}
    assert groups["afa5e8098"] == groups["b9a3865fc"] == "VAN0005" and len(set(groups.values())) == 14
    mpp = {r["wsi"]: r["mpp0"] for r in recs}
    assert sorted(w for w, m in mpp.items() if m == 0.65) == ["0486052bb", "2f6ecfcdf", "8242609fa", "aaa6a05cc",
                                                            "b2dc8411c", "b9a3865fc", "cb2d976f4"]
    assert Counter(r["wsi"] for r in recs) == {"0486052bb": 64, "095bf7a1f": 143, "1e2425f28": 94, "26dc41664": 97,
                                                "2f6ecfcdf": 71, "4ef6695ce": 204, "54f2eec69": 54, "8242609fa": 246,
                                                "aaa6a05cc": 39, "afa5e8098": 106, "b2dc8411c": 48, "b9a3865fc": 171,
                                                "c68fe75ea": 65, "cb2d976f4": 145, "e79de561c": 69}
