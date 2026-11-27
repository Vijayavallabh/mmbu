"""SegPC-2021 adapter: inner zips read in place (official split = zip, decided before a zip is opened), per-instance
masks merged into one label map per image (nucleus painted last), byte-identical image copies, label-map cache, the
test-archive guard, layout drift, field-of-view overlap groups (pinned pairs) and their measurement, the registry entry,
and checks on the real release when it is on disk."""
import copy
import io
import json
import os
import warnings
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image, ImageFilter

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import segpc2021 as m
from data_engine.download import raw_dir
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "segpc2021_plasma_cells.yaml").read_text())
W, H = 64, 48


# ---- a synthetic release ----------------------------------------------------------------------------------------------
def _bmp(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="BMP")
    return buf.getvalue()


def _image(seed: int) -> bytes:
    return _bmp(np.random.default_rng(seed).integers(0, 256, (H, W, 3), dtype=np.uint8))


def _disk(cx: int, cy: int, r: int) -> np.ndarray:
    yy, xx = np.ogrid[:H, :W]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r


def _cell(cell: tuple, nucleus: tuple, rgb: bool = False, value_nucleus: int = 40) -> bytes:
    """One instance mask: cytoplasm (20) disk `cell` = (cx, cy, r) with a nucleus (40) disk inside."""
    a = np.zeros((H, W), np.uint8)
    a[_disk(*cell)] = 20
    a[_disk(*nucleus)] = value_nucleus
    return _bmp(np.stack([a] * 3, -1) if rgb else a)


BINUCLEATE = (44, 30, 14)                     # one outline, two instances, one nucleus each


def release(extra_train: dict | None = None, drop: tuple = ()) -> dict[str, dict[str, bytes]]:
    train = {
        "train/x/106.bmp": _image(1),
        "train/y/106_1.bmp": _cell((14, 14, 10), (12, 12, 5)),
        "train/y/106_2.bmp": _cell(BINUCLEATE, (38, 30, 5)),
        "train/y/106_3.bmp": _cell(BINUCLEATE, (50, 30, 5)),
        "train/x/1934.bmp": _image(2),
        "train/y/1934_1.bmp": _cell((32, 24, 12), (30, 22, 6)),
        "train/x/1939.bmp": _image(3),
        "train/y/1939_1.bmp": _cell((20, 20, 12), (22, 22, 6), rgb=True),        # 24-bit mask, equal channels
        "train/x/2044.bmp": _image(4),
        "train/y/2044_2.bmp": _cell((15, 30, 9), (15, 30, 4)),                   # numbering starts at 2, with a gap
        "train/y/2044_5.bmp": _cell((45, 15, 9), (47, 15, 4)),
        "train/show_markers.py~": b"print('never run')\n",
    }
    train.update(extra_train or {})
    val = {"validation/x/102.bmp": _image(5), "validation/y/102_1.bmp": _cell((30, 25, 10), (30, 25, 5)),
           "validation/x/610.bmp": _image(6)}                                   # an image without masks
    out = {"train.zip": train, "validation.zip": val,
           "submission_and_evaluation_scripts_and_readme.zip": {"x/evaluate.py": b"raise SystemExit"}}
    for z, name in drop:
        del out[z][name]
    return out


def make_raw(tmp: Path, **kw) -> Path:
    base = tmp / "raw" / "TCIA_SegPC_dataset"
    base.mkdir(parents=True)
    for zname, members in release(**kw).items():
        with zipfile.ZipFile(base / zname, "w", compression=zipfile.ZIP_DEFLATED) as z:
            top = zname.removesuffix(".zip")
            for d in (f"{top}/", f"{top}/x/", f"{top}/y/"):
                z.writestr(zipfile.ZipInfo(d), b"")
            for name, data in members.items():
                z.writestr(name, data)
    return tmp / "raw"


SMALL = {"expected": {"train": {"images": 4, "masks": 7}, "val": {"images": 2, "masks": 1}}, "workers": 1,
         "fov_overlaps": [["train/x/1934.bmp", "train/x/1939.bmp", 5, 3],
                          ["train/x/2044.bmp", "validation/x/102.bmp", 0, 0]]}


def _entry(use=("train",), **args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["split"]["use"] = list(use)
    e["adapter_args"].update({**SMALL, **args})
    return e


def _run(raw: Path, entry: dict | None = None):
    st = Counter()
    recs = list(iter_dataset(entry or _entry(), raw, raw.parent / "work", st, source="raw"))
    return {r["relpath"]: r for r in recs}, st


def _lm(rec: dict) -> np.ndarray:
    return np.asarray(Image.open(rec["mask"]))


# ---- records and label maps -------------------------------------------------------------------------------------------
def test_records_and_label_maps(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw)
    assert sorted(by) == ["train/x/106.bmp", "train/x/1934.bmp", "train/x/1939.bmp", "train/x/2044.bmp"]
    r = by["train/x/106.bmp"]
    assert r["official_split"] == "train" and r["size"] == [W, H] and r["image_id"] == 106 and r["instance_masks"] == 3
    assert r["mask_values"] == {"20": "cytoplasm", "40": "nucleus"} and r["mask_labels"] == ["cytoplasm", "nucleus"]
    assert r["labels"] == [] and r["boxes"] == [] and r["count"] is None          # mask-grounded only
    lm = _lm(r)
    assert lm.shape == (H, W) and set(np.unique(lm)) == {0, 20, 40}
    assert lm[12, 12] == 40 and lm[14, 22] == 20 and lm[2, 62] == 0                # cell A: nucleus, cytoplasm, background
    assert lm[30, 38] == 40 and lm[30, 50] == 40 and lm[30, 44] == 20              # binucleate: both nuclei survive
    assert _lm(by["train/x/1939.bmp"])[22, 22] == 40                               # the RGB mask is read as one channel
    assert by["train/x/2044.bmp"]["instance_masks"] == 2
    with zipfile.ZipFile(raw / "TCIA_SegPC_dataset" / "train.zip") as z:       # byte-identical copy of the member
        assert Path(r["image"]).read_bytes() == z.read("train/x/106.bmp")
    assert Path(r["image"]) == raw / "_derived" / "train" / "x" / "106.bmp"
    assert Path(r["mask"]).parent == raw / "_derived" / "labelmaps_nucleus_over_cytoplasm" / "train"
    side = json.loads(Path(r["mask"]).with_suffix(".json").read_text())
    assert side["masks"] == ["train/y/106_1.bmp", "train/y/106_2.bmp", "train/y/106_3.bmp"] and side["present"] == [20, 40]
    assert side["same_cell_pairs"] == 1 and side["conflict_px"] == 2 * int(_disk(38, 30, 5).sum())
    assert side["overlap_px"] == int(_disk(*BINUCLEATE).sum())
    assert st["skipped_split:val"] == 1 and st["labelmaps_built"] == 4 and st["images_extracted"] == 4
    assert st["instance_masks:train"] == 7 and st["images:train:64x48"] == 4 and not st.get("invalid_records")
    assert not (raw / "_derived" / "validation").exists()                       # validation.zip was never opened
    assert not [k for k in m._ZIPS if k[0] == os.getpid()]                     # no zip handle left open (fork-safe)


def test_paint_order_decides_overlaps(tmp_path):
    raw = make_raw(tmp_path)
    by, _ = _run(raw, _entry(paint_order=["nucleus", "cytoplasm"]))
    lm = _lm(by["train/x/106.bmp"])
    assert lm[30, 38] == 20 and lm[30, 50] == 20                               # each nucleus is the other's cytoplasm
    assert Path(by["train/x/106.bmp"]["mask"]).parent.parent.name == "labelmaps_cytoplasm_over_nucleus"


def test_merge_instances_unit():
    a = np.zeros((4, 4), np.uint8)
    b = a.copy()
    a[0:2, 0:2], a[0, 0] = 20, 40
    b[0:2, 0:2], b[1, 1] = 20, 40
    lm, st = m.merge_instances([a, b], [20, 40])
    assert lm[0, 0] == lm[1, 1] == 40 and lm[0, 1] == 20 and lm[3, 3] == 0
    assert st == {"overlap_px": 4, "conflict_px": 2, "same_cell_pairs": 1}


def test_cache_is_reused_and_rebuilt_when_the_masks_change(tmp_path):
    raw = make_raw(tmp_path)
    first, _ = _run(raw)
    again, st = _run(raw)
    assert st["labelmaps_built"] == 0 and st["images_extracted"] == 0
    assert {k: (r["group"], r["split"], r["mask_values"]) for k, r in again.items()} == \
        {k: (r["group"], r["split"], r["mask_values"]) for k, r in first.items()}
    side = Path(first["train/x/1934.bmp"]["mask"]).with_suffix(".json")
    side.write_text(json.dumps({**json.loads(side.read_text()), "masks": ["train/y/1934_9.bmp"]}))   # stale sidecar
    _, st = _run(raw)
    assert st["labelmaps_built"] == 1


def test_pool_gives_the_same_records(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw, _entry(workers=2))
    one, _ = _run(make_raw(tmp_path / "b"))
    assert st["labelmaps_built"] == 4
    for k, r in by.items():
        assert np.array_equal(_lm(r), _lm(one[k])) and r["group"] == one[k]["group"]


# ---- splits and groups ------------------------------------------------------------------------------------------------
def test_groups_from_pinned_overlaps(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw)
    assert by["train/x/1934.bmp"]["group"] == by["train/x/1939.bmp"]["group"] == "train/x/1934.bmp"
    assert by["train/x/1934.bmp"]["split"] == by["train/x/1939.bmp"]["split"]
    assert by["train/x/2044.bmp"]["group"] == "train/x/2044.bmp"               # its partner's zip is not usable
    assert st["fov_pairs_used"] == 1 and st["groups"] == 3 and st["images_in_fov_groups"] == 2
    assert m.overlap_groups(["c", "a", "b", "d"], [("b", "c"), ("c", "a"), ("x", "d")]) == \
        {"a": "a", "b": "a", "c": "a", "d": "d"}


def test_val_is_tagged_and_joins_groups_when_used(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw, _entry(use=("train", "val")))
    v = by["validation/x/102.bmp"]
    assert v["official_split"] == "val" and v["mask_labels"] == ["cytoplasm", "nucleus"]
    assert v["group"] == by["train/x/2044.bmp"]["group"] == "train/x/2044.bmp"
    assert "validation/x/610.bmp" not in by and st["skip:no_instance_masks"] == 1
    assert st["fov_pairs_used"] == 2 and not st.get("skipped_split:val")


def test_no_usable_split_reads_nothing(tmp_path):
    by, st = _run(tmp_path / "missing_raw", _entry(use=()))
    assert not by and st["skipped_split:train"] == 1 and st["skipped_split:val"] == 1


# ---- guards -----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["test.zip", "test"])
def test_test_material_on_disk_raises_before_anything_is_listed(tmp_path, name):
    base = tmp_path / "raw" / "TCIA_SegPC_dataset"
    base.mkdir(parents=True)
    (base / name).mkdir() if name == "test" else (base / name).write_bytes(b"PK")
    with pytest.raises(AdapterError, match="official test material"):          # train.zip does not even exist
        _run(tmp_path / "raw")


@pytest.mark.parametrize("damage", ["unexpected_member", "orphan_mask", "count", "value", "rgb_channels", "mask_size",
                                    "duplicate", "mode"])
def test_layout_drift_raises(tmp_path, damage):
    args, kw = {}, {}
    if damage == "unexpected_member":
        kw["extra_train"] = {"train/x/notes.txt": b"x"}
    elif damage == "orphan_mask":
        kw["extra_train"] = {"train/y/999_1.bmp": _cell((10, 10, 5), (10, 10, 2))}
    elif damage == "count":
        args["expected"] = {"train": {"images": 4, "masks": 8}}
    elif damage == "value":
        kw["extra_train"] = {"train/y/1934_1.bmp": _cell((32, 24, 12), (30, 22, 6), value_nucleus=30)}
    elif damage == "rgb_channels":
        a = np.zeros((H, W, 3), np.uint8)
        a[_disk(20, 20, 10)] = (20, 20, 40)
        kw["extra_train"] = {"train/y/1939_1.bmp": _bmp(a)}
    elif damage == "mask_size":
        kw["extra_train"] = {"train/y/2044_5.bmp": _bmp(np.zeros((H, W + 2), np.uint8))}
    elif damage == "mode":
        kw["extra_train"] = {"train/y/2044_5.bmp": _bmp(np.zeros((H, W), bool))}         # 1-bit mask
    raw = make_raw(tmp_path, **kw)
    if damage == "duplicate":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with zipfile.ZipFile(raw / "TCIA_SegPC_dataset" / "train.zip", "a") as z:
                z.writestr("train/x/106.bmp", _image(9))
    with pytest.raises(AdapterError):
        _run(raw, _entry(**args))


@pytest.mark.parametrize("pairs", [
    [["train/x/1934.bmp", "train/x/7777.bmp", 0, 0]],                         # not an image of train.zip
    [["train/x/1934.bmp", "train/x/1939.bmp"]],                               # no shift
    [["train/x/1934.bmp", "test/x/1.bmp", 0, 0]],                             # not a train / validation image
    [["train/x/1934.bmp", "train/x/1934.bmp", 0, 0]],
])
def test_bad_pinned_overlaps_raise(tmp_path, pairs):
    raw = make_raw(tmp_path)
    with pytest.raises(AdapterError):
        _run(raw, _entry(fov_overlaps=pairs))


# ---- field-of-view overlap measurement ----------------------------------------------------------------------------------
def _slide(seed: int = 0, shape=(1400, 1800)) -> np.ndarray:
    """A synthetic smear: grey background with dark blobs (cells) of many sizes and fine noise."""
    rng = np.random.default_rng(seed)
    a = np.full(shape, 200.0, np.float32)
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    for _ in range(260):
        y, x, r = rng.integers(0, shape[0]), rng.integers(0, shape[1]), rng.integers(12, 60)
        a[(yy - y) ** 2 + (xx - x) ** 2 < r * r] -= rng.uniform(40, 120)
    return np.clip(a + rng.normal(0, 6, shape), 0, 255).astype(np.uint8)


def test_fov_overlaps_finds_shifted_and_recaptured_fields():
    s = _slide()
    fw, fh = 800, 600

    def field(x, y, blur=0.0):
        im = Image.fromarray(s[y:y + fh, x:x + fw]).convert("RGB")
        return im.filter(ImageFilter.GaussianBlur(blur)) if blur else im
    imgs = {"a": field(100, 100), "b": field(100 + 690, 100 + 260),          # 14 % x 57 % corner overlap
            "c": field(100 + 120, 100 - 60, blur=1.5),                     # the field of a re-captured, softer
            "d": Image.fromarray(_slide(7)[:fh, :fw]).convert("RGB"),        # another smear
            "e": field(950, 700)}                                            # overlaps only b
    keys = sorted(imgs)
    th = [m.thumbnails(imgs[k]) for k in keys]
    found = m.fov_overlaps(keys, [imgs[k].size for k in keys], *(list(t) for t in zip(*th)))
    got = {(r["a"], r["b"]): (r["dx"], r["dy"]) for r in found}
    assert set(got) == {("a", "b"), ("a", "c"), ("b", "c"), ("b", "e")}
    for (p, q), (dx, dy) in {("a", "b"): (690, 260), ("a", "c"): (120, -60), ("b", "e"): (160, 340)}.items():
        assert abs(got[(p, q)][0] - dx) <= 3 and abs(got[(p, q)][1] - dy) <= 3, (p, q, got[(p, q)])


def test_accept_rule_matches_the_measured_boundary():
    assert m.accept(0.9145, 0.743, 0.03)            # train 2191 / validation 1948: re-captured, large overlap
    assert m.accept(0.9721, 0.173, 0.52)            # train 2340 / validation 2142: small overlap, identical pixels
    assert not m.accept(0.960, 0.062, 0.25)         # train 2185 / 2271: one nucleus on smooth background
    assert not m.accept(0.950, 0.068, 0.48)         # train 2185 / validation 1863: different cells
    assert not m.accept(0.813, 0.251, 0.05)         # the best rejected large overlap


def test_ncc_at_and_masked_ncc_agree():
    rng = np.random.default_rng(3)
    a = rng.normal(0, 1, (40, 60)).astype(np.float32)
    b = np.roll(np.roll(a, -7, axis=0), 11, axis=1) + rng.normal(0, 0.1, a.shape).astype(np.float32)
    ncc, frac = m.masked_ncc(m.ncc_terms(a), m.ncc_terms(b), a.shape)
    for dx, dy in ((-11, 7), (5, -3), (0, 0)):
        u = (dy % ncc.shape[0]) * ncc.shape[1] + dx % ncc.shape[1]
        assert abs(ncc.flat[u] - m.ncc_at(a, b, dx, dy)[0]) < 1e-3 and abs(frac.flat[u] - m.ncc_at(a, b, dx, dy)[1]) < 1e-9
    best = int(np.argmax(ncc * np.sqrt(frac)))
    assert m._shift(best, ncc.shape) == (-11, 7)


# ---- registry -----------------------------------------------------------------------------------------------------------
def test_registry_entry():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["split"]["use"] == ["train"] and ENTRY["split"]["group_key"] == "image"
    assert [t["type"] for t in ENTRY["tasks"]] == ["grounded_mask"]
    assert {lab["native"] for lab in ENTRY["labels"]} == set(a["mask_values"].values()) == {"nucleus", "cytoplasm"}
    assert a["mask_values"] == {20: "cytoplasm", 40: "nucleus"} and a["paint_order"] == ["cytoplasm", "nucleus"]
    assert a["never_open"] == list(m.NEVER_ON_DISK) and a["root"] == m.ROOT
    assert a["expected"] == {"train": {"images": 298, "masks": 1643}, "val": {"images": 200, "masks": 990}}
    assert a["ignore_members"] == ["train/show_markers.py~"] and a["holdout_namespace"] is None
    assert str(a["status"]).startswith("WRITTEN 2026-11-27")
    pairs = m.check_pairs(a["fov_overlaps"])
    kinds = Counter(tuple(sorted(r.split("/")[0] for r in pair)) for pair in pairs)
    assert len(pairs) == len(set(pairs)) == 47
    assert kinds == {("train", "train"): 11, ("train", "validation"): 27, ("validation", "validation"): 9}
    train = sorted({r for p in pairs for r in p if r.startswith("train/")})
    groups = m.overlap_groups(train, pairs)
    clusters = Counter(groups.values())
    assert sum(1 for k in clusters.values() if k > 1) == 9 and sum(k for k in clusters.values() if k > 1) == 20


def test_ledger_approval_still_holds():
    from data_engine.registry.ledger import assert_dataset_approved
    assert_dataset_approved(ENTRY["id"], entries={ENTRY["id"]: ENTRY})          # licence block and download refs unchanged


# ---- the real release -------------------------------------------------------------------------------------------------
REAL = raw_dir(ENTRY) / ENTRY["adapter_args"]["root"]


@pytest.mark.skipif(not (REAL / "train.zip").is_file(), reason="SegPC-2021 raw download not on disk")
def test_real_member_lists():
    a = ENTRY["adapter_args"]
    assert not any((REAL / n).exists() for n in m.NEVER_ON_DISK)
    for split in ("train", "val"):
        images, masks = m.list_split(REAL / m.SPLIT_ZIPS[split], split, set(a["ignore_members"]))
        m.check_expected(split, images, masks, a["expected"][split])
        assert [i for i in images if i not in masks] == ([610] if split == "val" else [])
    images, masks = m.list_split(REAL / "train.zip", "train", set(a["ignore_members"]))
    assert min(images) == 106 and max(images) == 9909 and max(len(v) for v in masks.values()) == 14


@pytest.mark.skipif(not (REAL / "train.zip").is_file(), reason="SegPC-2021 raw download not on disk")
def test_real_pinned_train_overlaps_hold():
    """Every pinned train-train pair (the pairs that form groups while split.use is [train]) passes the overlap rule at
    its pinned shift (+-2 px at the high size). The pairs with a validation image were checked by the --overlaps run."""
    pairs = [p for p in ENTRY["adapter_args"]["fov_overlaps"] if p[0].startswith("train/") and p[1].startswith("train/")]
    assert len(pairs) == 11
    names = sorted({r for p in pairs for r in p[:2]})
    thumbs = {}
    with zipfile.ZipFile(REAL / "train.zip") as z:
        for n in names:
            with Image.open(io.BytesIO(z.read(n))) as im:
                im.load()
                lo, mid, hi = m.thumbnails(im)
                thumbs[n] = (im.size, hi, m.high_pass(hi))
    for a_, b_, dx, dy in pairs:
        (w0, h0), hi_a, hp_a = thumbs[a_]
        _, hi_b, hp_b = thumbs[b_]
        sx, sy = hi_a.shape[1] / w0, hi_a.shape[0] / round(h0 * (1 - m.OVERLAY_CROP))
        n, f, x, y = m._refine(hi_a, hi_b, round(dx * sx), round(dy * sy))
        assert m.accept(n, f, m.ncc_at(hp_a, hp_b, x, y)[0]), (a_, b_, n, f)
