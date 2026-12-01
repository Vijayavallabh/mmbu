"""HCAT adapter (hcat_hair_cells): records through the core on a synthetic release written with a minimal TIFF writer
(ImageJ stacks with IJMetadata LUTs and display ranges in either byte order, planar and chunky RGB, a 4-sample stack named
by colour words, a deflate page read through PIL, an RGB PNG, a malformed file, an annotation without image), the
composite rendering, whole-image records and box-centred crops, box clipping and cleaning, the guards, the member-review
rules, the registry entry and ledger row, and - when on disk - the real member list and the compact cache against the
verified counts."""
import copy
import json
import re
import struct
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, compact_root, iter_dataset
from data_engine.adapters.custom import hcat
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_ledger, terms_hash

ENTRY = yaml.safe_load((DATASETS / "hcat_hair_cells.yaml").read_text())
REAL = raw_dir(ENTRY)
GREEN, MAGENTA = hcat.ramp((0, 1, 0)), hcat.ramp((1, 0, 1))


def ij_tags(bo: str, ranges, luts) -> list:
    head = struct.pack(bo + "I", hcat.IJ_MAGIC) + struct.pack(bo + "II", hcat.IJ_RANGES, 1) + \
        struct.pack(bo + "II", hcat.IJ_LUTS, len(luts))
    rang = struct.pack(f"{bo}{2 * len(ranges)}d", *[v for r in ranges for v in r])
    blocks = [rang] + [np.ascontiguousarray(lut.T).tobytes() for lut in luts]
    return [(50838, "I", [len(head)] + [len(b) for b in blocks]), (50839, "B", list(head + b"".join(blocks)))]


def write_tiff(path: Path, pages: list[np.ndarray], bo: str = "<", photometric: int = 1, planar: int = 1,
               extra0: list | None = None) -> None:
    """Uncompressed TIFF, one strip per page (per plane when planar = 2). A page is (H, W), (H, W, spp) chunky or
    (spp, H, W) planar; extra0: [(tag, 'B'|'H'|'I', values)] for the first page."""
    types = {"B": 1, "H": 3, "I": 4}
    out = bytearray(b"II" if bo == "<" else b"MM") + struct.pack(bo + "HI", 42, 0)
    patch = 4
    for k, a in enumerate(pages):
        spp = 1 if a.ndim == 2 else (a.shape[0] if planar == 2 else a.shape[2])
        h, w = (a.shape[1:] if planar == 2 else a.shape[:2]) if a.ndim == 3 else a.shape
        planes = [a] if a.ndim == 2 or planar == 1 else list(a)
        offs, counts = [], []
        for p in planes:
            data = np.ascontiguousarray(p).astype(p.dtype.newbyteorder(bo)).tobytes()
            out += b"\0" * (len(out) % 2)
            offs.append(len(out))
            counts.append(len(data))
            out += data
        bits = 8 * a.dtype.itemsize
        tags = [(254, "I", [0]), (256, "I", [w]), (257, "I", [h]), (258, "H", [bits] * spp), (259, "H", [1]),
                (262, "H", [photometric]), (273, "I", offs), (277, "H", [spp]), (278, "I", [h]), (279, "I", counts),
                (284, "H", [planar])] + (extra0 if k == 0 and extra0 else [])
        tags.sort()
        out += b"\0" * (len(out) % 2)
        ifd = len(out)
        struct.pack_into(bo + "I", out, patch, ifd)
        tail = ifd + 2 + 12 * len(tags) + 4
        entries, blob = b"", b""
        for tag, fmt, vals in tags:
            val = struct.pack(f"{bo}{len(vals)}{fmt}", *vals)
            if len(val) <= 4:
                entries += struct.pack(bo + "HHI", tag, types[fmt], len(vals)) + val.ljust(4, b"\0")
            else:
                entries += struct.pack(bo + "HHII", tag, types[fmt], len(vals), tail + len(blob))
                blob += val + b"\0" * (len(val) % 2)
        out += struct.pack(bo + "H", len(tags)) + entries
        patch = len(out)
        out += struct.pack(bo + "I", 0) + blob
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(out))


def write_xml(path: Path, objs) -> None:
    body = "".join(f"<object><name>{n}</name><bndbox><xmin>{a}</xmin><ymin>{b}</ymin><xmax>{c}</xmax><ymax>{d}</ymax>"
                   f"</bndbox></object>" for n, (a, b, c, d) in objs)
    path.write_text(f"<annotation><source><database>Unknown</database></source>{body}</annotation>")


def write_txt(path: Path, channels, counts=None) -> None:
    lines = [f"Channel {i + 1}: {c}" for i, c in enumerate(channels)] + ["Species: Mouse"]
    lines += [f"Number of {k}: {v}" for k, v in (counts or {}).items()]
    path.write_text("\n".join(lines) + "\n")


def cells(n: int, x0: int, y0: int, side: int, step: int, name: str = "OHC") -> list:
    return [(name, (x0 + i * step, y0, x0 + i * step + side, y0 + side)) for i in range(n)]


def make_raw(tmp: Path) -> Path:
    raw = tmp / "raw"
    lab = raw / hcat.ROOT / "Confocal" / "LabA"
    a = np.zeros((2, 300, 400), np.uint16)
    a[0, 10:20, 10:20], a[1, 10:20, 10:20] = 1000, 100           # channel 0 at its range top, channel 1 at its bottom
    a[0, 30:40, 30:40], a[1, 30:40, 30:40] = 500, 350             # both at mid range
    write_tiff(lab / "000_laba_mouse_confocal.tif", [a[0], a[1]], bo=">",
               extra0=ij_tags(">", [(0, 1000), (100, 600)], [GREEN, MAGENTA]))
    write_xml(lab / "000_laba_mouse_confocal.xml", cells(5, 50, 100, 30, 40) + cells(2, 50, 200, 30, 40, "IHC")
              + [("OHC", (380, 250, 410, 280)), ("OHC", (390, 10, 430, 40)),     # 2/3 inside: kept; 1/4 inside: dropped
                 ("OHC", (60, 60, 60, 80)), ("IHC", (50, 200, 80, 230))])       # degenerate; repeat of an IHC box
    write_txt(lab / "000_laba_mouse_confocal.txt", ["anti-MYO7A", "Phalloidin"], {"OHC": 7, "IHC": 2})
    rgb = np.zeros((3, 200, 260), np.uint8)
    rgb[0, :, :100], rgb[1, :, 100:200], rgb[2, :, 200:] = 200, 150, 90
    write_tiff(lab / "001_laba_mouse_confocal.tif", [rgb], photometric=2, planar=2)           # planar RGB, little endian
    write_xml(lab / "001_laba_mouse_confocal.xml", cells(3, 20, 20, 25, 60))
    write_txt(lab / "001_laba_mouse_confocal.txt", ["Phalloidin", "anti-MYO7A"])
    four = np.zeros((150, 180, 4), np.uint16)
    four[..., 0] = np.linspace(0, 4000, 180)[None, :].astype(np.uint16)
    four[..., 1] = np.linspace(0, 3000, 150)[:, None].astype(np.uint16)
    four[..., 2] = 7                                                                    # flat: empty
    four[..., 3] = np.random.default_rng(0).integers(0, 150, (150, 180))                # noise, < 5% of the brightest
    write_tiff(lab / "002_laba_mouse_confocal.tif", [four], photometric=2, extra0=[(338, "H", [2])])
    write_xml(lab / "002_laba_mouse_confocal.xml", cells(2, 30, 30, 25, 50))
    write_txt(lab / "002_laba_mouse_confocal.txt", ["Phalloidin (Red)", "anti-MYO7A (Pink)", "GFP (Green)", "DAPI (Blue)"])
    big = np.zeros((2000, 2000), np.uint8)
    write_tiff(lab / "003_laba_mouse_confocal.tif", [big])
    write_xml(lab / "003_laba_mouse_confocal.xml", cells(40, 100, 1000, 10, 45))         # 10-px cells in a 2000-px image
    write_txt(lab / "003_laba_mouse_confocal.txt", ["Phalloidin"])
    write_xml(lab / "004_laba_mouse_confocal.xml", cells(2, 10, 10, 20, 30))             # annotation without image
    write_txt(lab / "004_laba_mouse_confocal.txt", ["Phalloidin"])
    write_tiff(lab / "005_laba_mouse_confocal.tif", [np.zeros((1920, 2), np.uint16)] * 3)   # malformed: 2-px pages
    write_xml(lab / "005_laba_mouse_confocal.xml", cells(2, 10, 10, 20, 30))
    write_txt(lab / "005_laba_mouse_confocal.txt", ["Phalloidin", "anti-MYO7A"])
    other = raw / hcat.ROOT / "Confocal" / "LabB" / "Sub"
    other.mkdir(parents=True)
    Image.fromarray(np.full((120, 160, 3), (10, 20, 30), np.uint8)).save(other / "000_labb_rat_confocal.png")
    write_xml(other / "000_labb_rat_confocal.xml", cells(2, 10, 10, 30, 40))
    write_txt(other / "000_labb_rat_confocal.txt", ["anti-MYO7A", "anti-ESPN"])
    Image.fromarray(np.full((100, 120, 3), 60, np.uint8)).save(other / "001_labb_rat_confocal.tif", compression="tiff_deflate")
    write_xml(other / "001_labb_rat_confocal.xml", cells(2, 10, 10, 30, 40, "IHC"))
    write_txt(other / "001_labb_rat_confocal.txt", ["anti-MYO7A", "anti-ESPN"])
    return raw


def entry(**over) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"workers": 1, "max_crops_per_image": 3, **over})
    return e


def run(raw: Path, tmp: Path, **over):
    st = Counter()
    return {r["relpath"]: r for r in iter_dataset(entry(**over), raw, tmp / "w", st, source="raw")}, st


def test_layout_skips_and_stats(tmp_path):
    recs, st = run(make_raw(tmp_path), tmp_path)
    assert st["skip:no_image"] == 1 and st["skip:malformed_tiff"] == 1 and st["skip:malformed_tiff_boxes"] == 2
    assert st["skip:box_degenerate"] == 1 and st["box_duplicate"] == 1 and st["skip:box_outside_image"] == 1
    assert st["colours:imagej_luts"] == 1 and st["colours:rgb"] == 3 and st["colours:txt_colours"] == 1
    assert st["colours:imagej_default"] == 1 and st["channel_empty"] == 2 and st["window:percentile"] == 2
    assert st["images:whole"] == 5 and st["images:cropped"] == 1
    assert all(r["split"] == "train" and r["official_split"] == "train" and r["detection_ok"] and not r["labels"]
               for r in recs.values())
    assert {r["group"] for r in recs.values()} == {f"{hcat.ROOT}/Confocal/LabA/00{i}_laba_mouse_confocal" for i in (0, 1, 2, 3)} \
        | {f"{hcat.ROOT}/Confocal/LabB/Sub/00{i}_labb_rat_confocal" for i in (0, 1)}


def test_imagej_stack_composite_and_box_cleaning(tmp_path):
    recs, _ = run(make_raw(tmp_path), tmp_path)
    r = recs[f"{hcat.ROOT}/Confocal/LabA/000_laba_mouse_confocal.tif#full"]
    img = np.asarray(Image.open(r["image"]))
    assert img.shape == (300, 400, 3) and r["size"] == [400, 300] and r["lab"] == "Confocal/LabA"
    assert img[15, 15].tolist() == [0, 255, 0] and img[35, 35].tolist() == [128, 128, 128] and img[100, 100].sum() == 0
    assert Counter(r["box_labels"]) == {"OHC": 6, "IHC": 2}
    assert [380, 250, 20, 30] in r["boxes"] and r["boxes"][0] == [50, 100, 30, 30]


def test_rgb_png_deflate_and_colour_words(tmp_path):
    recs, _ = run(make_raw(tmp_path), tmp_path)
    planar = np.asarray(Image.open(recs[f"{hcat.ROOT}/Confocal/LabA/001_laba_mouse_confocal.tif#full"]["image"]))
    assert planar[5, 5].tolist() == [200, 0, 0] and planar[5, 150].tolist() == [0, 150, 0] and planar[5, 250].tolist() == [0, 0, 90]
    four = recs[f"{hcat.ROOT}/Confocal/LabA/002_laba_mouse_confocal.tif#full"]
    px = np.asarray(Image.open(four["image"]))
    assert px[0, -1].tolist() == [255, 0, 0] and px[0, 0].tolist() == [0, 0, 0]     # red ramp; green (flat) channel black
    png = np.asarray(Image.open(recs[f"{hcat.ROOT}/Confocal/LabB/Sub/000_labb_rat_confocal.png#full"]["image"]))
    assert png[0, 0].tolist() == [10, 20, 30]
    dfl = recs[f"{hcat.ROOT}/Confocal/LabB/Sub/001_labb_rat_confocal.tif#full"]
    assert np.asarray(Image.open(dfl["image"]))[50, 50].tolist() == [60, 60, 60] and dfl["box_labels"] == ["IHC", "IHC"]


def test_large_images_become_box_centred_crops(tmp_path):
    raw = make_raw(tmp_path)
    recs, _ = run(raw, tmp_path)
    crops = sorted((r for k, r in recs.items() if "/003_" in k), key=lambda r: r["relpath"])
    assert [r["relpath"].rsplit("#", 1)[1] for r in crops] == ["c0", "c1", "c2"]          # max_crops_per_image 3
    objs = [b for _, b in cells(40, 100, 1000, 10, 45)]
    for r in crops:
        x0, y0, w, h = r["crop"]
        assert (w, h) == (256, 256) and r["size"] == [256, 256] and r["source_size"] == [2000, 2000]
        inside = [b for b in objs if (min(b[2], x0 + w) - max(b[0], x0)) * 1.0 / 10 >= 0.5 and y0 <= 1000 < y0 + h]
        assert len(r["boxes"]) == len(inside) and all(0 <= b[0] and b[0] + b[2] <= 256 for b in r["boxes"])
    assert len({tuple(r["crop"]) for r in crops}) == 3
    assert np.asarray(Image.open(crops[0]["image"])).max() == 0                         # one grey channel, black film
    again, _ = run(raw, tmp_path / "again")
    assert [r["crop"] for k, r in sorted(again.items()) if "/003_" in k] == [r["crop"] for r in crops]


def test_plan_and_boxes_in_rules():
    p = {"min_stored_box": 20, "max_stored_side": 1280, "crop_cells": 20, "min_crop_px": 256, "max_crops": 12}
    small = [("OHC", [0, 0, 30, 30])]
    assert hcat.plan(small, 1024, 1024, p, "k") == [(0, 0, 1024, 1024)]                  # 30 px stays >= 20
    assert hcat.plan(small, 2560, 2560, p, "k") != [(0, 0, 2560, 2560)]                 # 15 px stored: cropped
    wins = hcat.plan([("OHC", [5, 5, 15, 15])], 3000, 3000, p, "k")
    assert wins == [(0, 0, 256, 256)]                                                   # clamped inside the image
    boxes, labels = hcat.boxes_in([("OHC", [90, 10, 110, 30]), ("IHC", [96, 10, 116, 30])], (0, 0, 100, 100), 0.5)
    assert boxes == [[90, 10, 10, 20]] and labels == ["OHC"]                            # half inside kept, 20% dropped


@pytest.mark.parametrize("damage,match", [("stranger", "unexpected file"), ("name", "names must be"),
                                          ("no_txt", "expected xml"), ("place", "unexpected place"),
                                          ("white_is_zero", "photometric 0"), ("float", "sample format 3")])
def test_guards_raise(tmp_path, damage, match):
    raw = make_raw(tmp_path)
    lab = raw / hcat.ROOT / "Confocal" / "LabA"
    if damage == "stranger":
        (lab / "notes.jpg").write_bytes(b"x")
    elif damage == "name":
        write_xml(lab / "001_laba_mouse_confocal.xml", [("Hair", (1, 1, 20, 20))])
    elif damage == "no_txt":
        (lab / "001_laba_mouse_confocal.txt").unlink()
    elif damage == "white_is_zero":
        write_tiff(lab / "001_laba_mouse_confocal.tif", [np.zeros((200, 260), np.uint8)], photometric=0)
    elif damage == "float":
        write_tiff(lab / "001_laba_mouse_confocal.tif", [np.zeros((200, 260), np.uint16)], extra0=[(339, "H", [3])])
    else:
        write_xml(raw / hcat.ROOT / "Confocal" / "x.xml", [])
        write_txt(raw / hcat.ROOT / "Confocal" / "x.txt", [])
    with pytest.raises(AdapterError, match=match):
        run(raw, tmp_path)


def test_txt_channel_names_tolerate_the_chalnel_typo(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("Pixel Size (nm): 131nm\nChalnel 1: phalloidin (488nm)\nChannel 2: anti-MYO7A (568nm)\nChannel 3: \n")
    meta, names = hcat.parse_txt(p)
    assert names == ["phalloidin (488nm)", "anti-MYO7A (568nm)", ""] and meta["Pixel Size (nm)"] == "131nm"


def test_member_rules():
    cfg = _extract_cfg("hcat")
    assert cfg["manual_reviewed"] is True
    keep = ["to_zip/hcat-data/Confocal/Liberman/Human/000_liberman_human_confocal.tif",
            "to_zip/hcat-data/Confocal/Manor/Spinning Disk/001_sd_manor_mouse_confocal.xml",
            "to_zip/hcat-data/Epifluorescence/Richardson-and-Kros/000_richardson_kros_mice_epifluorescence.txt"]
    assert not [n for n in keep if _excluded(n, cfg["exclude"])]
    for n in ("to_zip/hcat-data/.todo.txt.swp", "to_zip/test/x.tif", "val/x.xml", "__MACOSX/._x", ".DS_Store"):
        assert _excluded(n, cfg["exclude"]), n


@pytest.mark.skipif(not (REAL / "_downloads" / "hcat_data_v0.3.2.zip.members.txt").is_file(), reason="member list not on disk")
def test_real_member_list_matches_the_review():
    rows = [ln.split("\t") for ln in (REAL / "_downloads" / "hcat_data_v0.3.2.zip.members.txt").read_text().splitlines()
            if not ln.startswith("#")]
    assert len(rows) == 1927 and [n for st, _, n in rows if st == "skip"] == ["to_zip/hcat-data/.todo.txt.swp"]
    names = [n for st, _, n in rows if st == "keep"]
    assert Counter(Path(n).suffix for n in names) == {".tif": 571, ".png": 65, ".xml": 645, ".txt": 645}
    assert not [n for n in names if re.search(r"(?i)test|valid|eval|/val", n)]


def test_registry_entry_and_ledger_row():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "hcat" and a["holdout_frac"] == 0
    assert {lab["native"] for lab in ENTRY["labels"]} == set(hcat.NATIVES) and ENTRY["split"]["group_key"] == "image"
    lic = ENTRY["license"]
    assert lic["tier"] == "A" and lic["terms"].startswith("CC BY 4.0") and lic["permission"] is None
    ref = ENTRY["source"]["download"][0]
    assert ref["filename"] == "hcat_data_v0.3.2.zip" and ref["bytes"] == 4625698744
    assert ref["md5"] == "ee9d7475d4bda5ee9fd38260fc4963df"
    row = load_ledger()["hcat_hair_cells"]                 # the decision state, not who stamped it or when
    assert row["status"] in ("approved", "pending") and row["tier"] == "A" and row["license_terms"].startswith("CC BY 4.0")
    assert row["terms_hash"] == terms_hash(ENTRY) and row["split_policy"] == "use=train+val; group=image"
    if row["status"] == "approved":
        assert_dataset_approved("hcat_hair_cells")


def test_real_cache_matches_verified_counts():
    path = compact_root() / "hcat_hair_cells" / "records.jsonl"
    if not path.is_file():
        pytest.skip("cache not built")
    recs = [json.loads(x) for x in path.read_text().splitlines()]
    vc = ENTRY["adapter_args"]["verified_counts"]
    splits, groups, boxes = Counter(), defaultdict(set), Counter()
    for r in recs:
        splits[r["split"]] += 1
        groups[r["split"]].add(r["group"])
        boxes.update(r["box_labels"])
        assert r["official_split"] == "train" and r["detection_ok"] and r["boxes"]
    assert dict(splits) == vc["records"] and {k: len(v) for k, v in groups.items()} == vc["groups"]
    assert dict(boxes) == vc["boxes"]
