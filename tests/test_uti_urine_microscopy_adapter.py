"""Clinical urine microscopy (uti_urine_microscopy): the 16-bit RGB TIFF reader (high byte, the same values Pillow decodes),
the extract guards on the archive's real member names (train/ kept, validation/ and test/ skipped), the cut-object rule
(a piece of an object cut by the tiles stays labelled only when it holds at least min_piece_fraction of the object), the
adapter on a synthetic release (3 x 2 tiles, specks, slivers, empty tiles, boxes, detection_ok, groups, split and layout
guards) and, when the release is on disk, the real records."""
import copy
import struct
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from scipy import ndimage

from data_engine.adapters.core import AdapterError, iter_dataset, raw_available
from data_engine.adapters.custom import uti_urine_microscopy as m
from data_engine.adapters.masks import EIGHT
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "uti_urine_microscopy.yaml").read_text())
W, H = 60, 40                                                   # synthetic size: 3 x 2 tiles of 20 x 20


def write_tiff_rgb16(path: Path, a16: np.ndarray, compression: int = 1, bits: int = 16) -> None:
    """A minimal little-endian baseline TIFF: one strip of chunky RGB samples (16 bits by default), uncompressed."""
    h, w, _ = a16.shape
    data = (a16.astype("<u2") if bits == 16 else a16.astype(np.uint8)).tobytes()
    n = 10
    bits_off = 8 + 2 + n * 12 + 4
    strip_off = bits_off + 6

    def short(tag, value):
        return struct.pack("<HHIHH", tag, 3, 1, value, 0)

    def long_(tag, value):
        return struct.pack("<HHII", tag, 4, 1, value)
    ifd = [short(256, w), short(257, h), struct.pack("<HHII", 258, 3, 3, bits_off), short(259, compression), short(262, 2),
           long_(273, strip_off), short(277, 3), short(278, h), long_(279, len(data)), short(284, 1)]
    blob = b"II*\x00" + struct.pack("<I", 8) + struct.pack("<H", n) + b"".join(ifd) + struct.pack("<I", 0)
    blob += struct.pack("<HHH", bits, bits, bits) + data
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob)


def _img16(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 65536, (H, W, 3), dtype=np.uint16)


def test_reader_keeps_the_high_byte_like_pillow(tmp_path):
    a = _img16(1)
    write_tiff_rgb16(tmp_path / "x.tif", a)
    got = m.read_rgb16_high_byte(tmp_path / "x.tif")
    assert got.dtype == np.uint8 and got.shape == (H, W, 3) and np.array_equal(got, (a >> 8).astype(np.uint8))
    with Image.open(tmp_path / "x.tif") as im:                      # Pillow decodes the same 8-bit values
        assert np.array_equal(np.asarray(im.convert("RGB")), got)


@pytest.mark.parametrize("kw", [{"compression": 5}, {"bits": 8}])
def test_reader_refuses_other_layouts(tmp_path, kw):
    write_tiff_rgb16(tmp_path / "x.tif", _img16(2), **kw)
    with pytest.raises(AdapterError):
        m.read_rgb16_high_byte(tmp_path / "x.tif")


def test_extract_guards_on_the_real_member_names():
    excl = _extract_cfg("uti_urine_microscopy")["exclude"]
    names = [f"{s}/{d}/cls/{i:04d}.tif" for s in ("train", "validation", "test") for d in ("img", "bin_mask", "mult_mask")
             for i in range(1, 101)]
    kept = [n for n in names if not _excluded(n, excl)]
    assert len(names) == 900 and len(kept) == 300 and all(n.startswith("train/") for n in kept)
    assert not _excluded("ds1.zip", excl)


def test_tile_boxes_partition_the_image():
    t = m.tile_boxes(1392, 1040, 3, 2)
    assert t[0] == (0, 0, 0, 0, 464, 520) and t[-1] == (1, 2, 928, 520, 1392, 1040) and len(t) == 6
    area = sum((x1 - x0) * (y1 - y0) for _, _, x0, y0, x1, y1 in t)
    assert area == 1392 * 1040


VALUES = {1: "Rod", 4: "Miscellaneous", 5: "Single EPC"}


def test_assign_cut_objects_keeps_fair_pieces_and_erases_slivers_and_specks():
    tiles = m.tile_boxes(20, 10, 2, 1)                               # two 10 x 10 tiles side by side
    lm = np.zeros((10, 20), np.uint8)
    lm[1:3, 1:3] = 1                                                 # 4 px: kept at min_area 4
    lm[6, 6] = 1                                                     # 1 px speck
    lm[8, 1:4] = 4                                                   # 3 px speck
    lm[2:6, 7:14] = 5                                                # cut 12 + 16 px (0.43 / 0.57): labelled in both tiles
    lm[6:10, 9:20] = 4                                               # cut 4 + 40 px: the 4 px sliver (0.09) is erased
    out, st = m.assign_cut_objects(lm, VALUES, tiles, 4, 0.25)
    assert out[1:3, 1:3].all() and out[6, 6] == 0 and out[8, 1:4].sum() == 0
    assert (out[2:6, 7:14] == 5).all() and not out[6:10, 9].any() and (out[6:10, 10:20] == 4).all()
    assert (st["specks_erased"], st["cut_objects"], st["cut_pieces_kept"], st["cut_pieces_erased"]) == (2, 2, 3, 1)
    assert st["cut_objects:Single EPC"] == st["cut_objects:Miscellaneous"] == st["cut_pieces_erased:Miscellaneous"] == 1
    assert st["cut_objects_in_several_tiles"] == 1 and st["cut_objects_lost"] == 0
    out2, st2 = m.assign_cut_objects(lm, VALUES, tiles, 4, 0.5)       # at 0.5 only the larger piece of the cell stays
    assert not (out2[:, :10] == 5).any() and (out2[2:6, 10:14] == 5).all() and st2["cut_pieces_erased"] == 2


def test_assign_cut_objects_corner_cut_and_tiny_pieces():
    tiles = m.tile_boxes(20, 20, 2, 2)                               # four 10 x 10 tiles
    lm = np.zeros((20, 20), np.uint8)
    lm[2:4, 8:12] = 5                                                # 4 + 4 px halves: both kept
    lm[8:13, 8:12] = 1                                               # 4 pieces of 4, 4, 6, 6 px at the centre corner
    lm[15:17, 9:11] = 4                                              # 2 + 2 px: no piece reaches min_area 4, object lost
    out, st = m.assign_cut_objects(lm, VALUES, tiles, 4, 0.25)
    assert (out[2:4, 8:12] == 5).all()
    assert (out[10:13, 8:12] == 1).all() and (out == 1).sum() == 12        # the 6 px pieces (0.3) stay, the 4 px (0.2) go
    assert not (out == 4).any() and st["cut_objects_lost"] == 1
    assert (st["cut_objects"], st["cut_pieces_kept"], st["cut_pieces_erased"]) == (3, 4, 2 + 2)
    assert st["cut_objects_in_several_tiles"] == 2


def make_raw(tmp: Path, n_images: int = 3) -> Path:
    raw = tmp / "raw"
    root = raw / "train"
    masks = []
    lm = np.zeros((H, W), np.uint8)
    lm[2:4, 2:8] = 1                                                 # a rod in tile r0c0 (12 px)
    lm[5, 30] = 4                                                    # a speck in tile r0c1 (erased)
    lm[10:16, 15:24] = 5                                             # a cell across the c0 / c1 border: 5 columns in c0, 4 in c1
    lm[2:8, 33:41] = 5                                               # a cell with a 1-column sliver (6 of 48 px) in tile r0c2
    for k in range(11):                                              # 11 blood cells in tile r1c2: detection off there
        y, x = 22 + 4 * (k // 4), 41 + 4 * (k % 4)
        lm[y:y + 2, x:x + 2] = 2
    masks.append(lm)
    lm2 = np.zeros((H, W), np.uint8)
    lm2[30:34, 5:9] = 7                                              # one large sheet in tile r1c0
    masks.append(lm2)
    masks += [np.zeros((H, W), np.uint8)] * (n_images - 2)          # an image without any annotated object
    for i, lm_ in enumerate(masks, 1):
        name = f"{i:04d}.tif"
        write_tiff_rgb16(root / "img" / "cls" / name, _img16(10 + i))
        for sub, arr in (("mult_mask", lm_), ("bin_mask", (lm_ > 0).astype(np.uint8) * 255)):
            (root / sub / "cls").mkdir(parents=True, exist_ok=True)
            Image.fromarray(arr).save(root / sub / "cls" / name, format="TIFF")
    (raw / "_downloads").mkdir()                                     # bookkeeping folders are allowed
    return raw


def _entry(**args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"expected_images": 3, **args})
    return e


def _run(raw: Path, entry: dict | None = None):
    st = Counter()
    recs = list(iter_dataset(entry or _entry(), raw, raw.parent / "work", st, source="raw"))
    return {r["relpath"]: r for r in recs}, st


def test_tiles_masks_boxes_and_groups(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw)
    assert sorted(by) == ["train/img/cls/0001.tif#r0c0", "train/img/cls/0001.tif#r0c1", "train/img/cls/0001.tif#r1c2",
                          "train/img/cls/0002.tif#r1c0"]
    r00 = by["train/img/cls/0001.tif#r0c0"]
    assert r00["labels"] == r00["mask_labels"] == ["Rod", "Single EPC"] and r00["size"] == [20, 20]
    assert r00["mask_values"] == {"1": "Rod", "5": "Single EPC"} and r00["box_labels"] == ["Rod", "Single EPC"]
    assert r00["boxes"] == [[2.0, 2.0, 6.0, 2.0], [15.0, 10.0, 5.0, 6.0]] and r00["detection_ok"] is True
    lm = np.asarray(Image.open(r00["mask"]))
    assert lm.shape == (20, 20) and set(np.unique(lm)) == {0, 1, 5}
    tile = np.asarray(Image.open(r00["image"]))
    src = m.read_rgb16_high_byte(raw / "train" / "img" / "cls" / "0001.tif")
    assert np.array_equal(tile, src[0:20, 0:20])
    r01 = by["train/img/cls/0001.tif#r0c1"]                         # the other part of the first cell (24 of 54 px), the
    assert r01["labels"] == ["Single EPC"] and r01["box_labels"] == ["Single EPC"] * 2    # second cell's 42 px; the speck
    assert r01["boxes"] == [[13.0, 2.0, 7.0, 6.0], [0.0, 10.0, 4.0, 6.0]]                  # is erased
    # r0c2 held only the second cell's 1-column sliver (erased): no record, no box for the fragment
    r12 = by["train/img/cls/0001.tif#r1c2"]
    assert r12["box_labels"] == ["RBC/WBC"] * 11 and r12["detection_ok"] is False and r12["count"] == 11
    assert by["train/img/cls/0002.tif#r1c0"]["labels"] == ["Large EPC sheet"]
    assert {r["group"] for r in by.values() if "0001" in r["relpath"]} == {"train/0001"}
    assert len({r["split"] for r in by.values() if "0001" in r["relpath"]}) == 1
    assert {r["official_split"] for r in by.values()} == {"train"} and not st.get("invalid_records")
    assert st["skip:empty_tile"] == 3 * 6 - 4 and st["specks_erased"] == 1 and st["detection_off:more_than_k"] == 1
    assert (st["cut_objects"], st["cut_pieces_kept"], st["cut_pieces_erased"], st["cut_objects_in_several_tiles"]) == \
        (2, 3, 1, 1)
    assert (raw / "_derived" / "tiles_3x2_a4_f0.25").is_dir()
    by2, _ = _run(raw)                                               # tiles already written: same records
    assert {k: (r["labels"], r["boxes"]) for k, r in by2.items()} == {k: (r["labels"], r["boxes"]) for k, r in by.items()}


@pytest.mark.parametrize("damage", ["validation_dir", "test_dir", "bad_value", "missing_mask", "extra_file", "count",
                                    "fraction_zero", "fraction_missing"])
def test_guards(tmp_path, damage):
    raw = make_raw(tmp_path)
    root = raw / "train"
    entry = None
    if damage == "fraction_zero":
        entry = _entry(min_piece_fraction=0)
    elif damage == "fraction_missing":
        entry = _entry()
        del entry["adapter_args"]["min_piece_fraction"]
    elif damage == "validation_dir":
        (raw / "validation").mkdir()
    elif damage == "test_dir":
        (raw / "test" / "img").mkdir(parents=True)
    elif damage == "bad_value":
        lm = np.zeros((H, W), np.uint8)
        lm[0, 0] = 9
        Image.fromarray(lm).save(root / "mult_mask" / "cls" / "0003.tif", format="TIFF")
    elif damage == "missing_mask":
        (root / "mult_mask" / "cls" / "0002.tif").unlink()
    elif damage == "extra_file":
        (root / "img" / "cls" / "Thumbs.db").write_bytes(b"x")
    else:
        (root / "img" / "cls" / "0003.tif").rename(root / "img" / "cls" / "0004.tif")
    with pytest.raises(AdapterError):
        _run(raw, entry)


def test_registry_entry():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["split"]["use"] == ["train"]
    assert set(ENTRY["split"]["official"]) == {"train", "val", "test"} and "Never written" in ENTRY["split"]["official"]["test"]
    assert {lab["native"] for lab in ENTRY["labels"]} == set(a["mask_values"].values())
    assert a["root"] == "train" and a["expected_images"] == 100 and a["tile_grid"] == [3, 2] and a["min_area"] == 4
    assert a["min_piece_fraction"] == 0.25
    assert {t["type"] for t in ENTRY["tasks"]} == {"grounded_mask", "detection", "grounded_box"}
    assert not a["status"].startswith("PROPOSED")


# ---- the real release (skipped when the raw files are not on disk) -----------------------------------------------------
REAL = raw_dir(ENTRY)


@pytest.mark.skipif(not raw_available(REAL) or not (REAL / "train" / "mult_mask" / "cls").is_dir(),
                    reason="uti_urine_microscopy raw release not on disk")
def test_real_tiles_counts_no_sliver_box_and_no_val_or_test_member(tmp_path):
    names = [p.relative_to(REAL) for p in REAL.rglob("*") if p.relative_to(REAL).parts[0] != "_downloads"]
    assert sorted(p.name for p in REAL.iterdir() if p.is_dir() and not p.name.startswith("_")) == ["train"]
    assert not [n for n in names if any(x.lower().startswith(("test", "valid", "val")) for x in n.parts)]
    assert not list((REAL / "_downloads").glob("*.zip"))                       # the archive with val/test is gone
    a = ENTRY["adapter_args"]
    vc = a["verified_counts"]
    st = Counter()
    recs = list(iter_dataset(ENTRY, REAL, tmp_path / "work", st, source="raw"))
    assert not st.get("invalid_records") and {r["official_split"] for r in recs} == {"train"}
    assert dict(Counter(r["split"] for r in recs)) == vc["records"]
    assert {s: len({r["source_image"] for r in recs if r["split"] == s}) for s in ("train", "holdout")} == vc["images"]
    k = {"train": 0, "holdout": 1}
    tiles = {c: [0, 0] for c in a["mask_values"].values()}
    boxes = {c: [0, 0] for c in a["mask_values"].values()}
    for r in recs:
        for c in set(r["labels"]):
            tiles[c][k[r["split"]]] += 1
        for c in r["box_labels"]:
            boxes[c][k[r["split"]]] += 1
    assert tiles == vc["tiles"] and boxes == vc["boxes"]
    assert len({r["group"] for r in recs}) == 97 and all(r["group"] == "train/" + Path(r["source_image"]).stem for r in recs)
    assert (st["cut_objects"], st["cut_pieces_kept"], st["cut_pieces_erased"], st["cut_objects_in_several_tiles"]) == \
        (98, 143, 70, 45)
    assert st["specks_erased"] == 48 and not st.get("cut_objects_lost")
    # recomputed from the whole label maps: every box (tile component) holds >= min_piece_fraction of its object, and
    # the boxes are the 1,528 objects plus the 45 extra pieces of objects labelled in several tiles
    full = {}
    for p in sorted((REAL / "train" / "mult_mask" / "cls").iterdir()):
        lm = np.asarray(Image.open(p))
        full[p.name] = {}
        for v in a["mask_values"]:
            lab, n = ndimage.label(lm == int(v), structure=EIGHT)
            full[p.name][int(v)] = (lab, np.bincount(lab.ravel(), minlength=n + 1))
    objects = sum(int((areas[1:] >= a["min_area"]).sum()) for per in full.values() for _, areas in per.values())
    worst, n_boxes = 1.0, 0
    for r in recs:
        tile = np.asarray(Image.open(r["mask"]))
        name = Path(r["source_image"]).name
        row, col = r["tile"]
        _, _, x0, y0, _, _ = m.tile_boxes(1392, 1040, 3, 2)[3 * row + col]
        for v in {int(x) for x in r["mask_values"]}:
            lab, areas = full[name][v]
            plab, n = ndimage.label(tile == v, structure=EIGHT)
            for j in range(1, n + 1):
                ys, xs = np.nonzero(plab == j)
                obj = lab[ys[0] + y0, xs[0] + x0]
                worst = min(worst, len(ys) / areas[obj])
                n_boxes += 1
    assert objects == 1528 and n_boxes == sum(map(sum, boxes.values())) == 1528 + 45
    assert worst >= a["min_piece_fraction"]
