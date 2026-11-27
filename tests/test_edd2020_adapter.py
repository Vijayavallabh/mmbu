"""EDD2020 adapter: VOC text boxes in 1-based inclusive pixels, one binary TIFF per frame and class (specks erased,
largest first, frames with a hidden class lose their segments), coinciding boxes of different classes (out of boxes /
box_labels, kept aside, masks untouched, detection off for a class that keeps some boxes), duplicate exports (the largest
copy kept, detection off when the copies' box counts differ), groups from near-duplicate links, EXIF exam dates, frame
runs of one export and the ead2020_artefacts copies, the layout guards, the registry entry, and checks on the real
release when it is on disk."""
import copy
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import DEFAULT_HOLDOUT_FRAC, AdapterError, Context, iter_dataset
from data_engine.adapters.custom import edd2020 as m
from data_engine.adapters.masks import rle_to_mask
from data_engine.build_shards import eligible
from data_engine.download import raw_dir
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "edd2020.yaml").read_text())
ROOT = ENTRY["adapter_args"]["root"]
NAMES = ["BE", "suspicious", "HGD", "cancer", "polyp"]
W, H = 96, 72
DATE_1, DATE_2, DATE_3 = "2014:09:29 12:15:11", "2015:01:07 09:00:00", "2015:01:08 10:30:00"


# ---- a synthetic release ----------------------------------------------------------------------------------------------
def field(seed: int, w: int = W, h: int = H) -> np.ndarray:
    """A textured RGB frame (lightly smoothed noise: its long hash survives resizing and JPEG)."""
    a = ndimage.gaussian_filter(np.random.default_rng(seed).normal(0, 1, (h, w, 3)), sigma=(1, 1, 0))
    return ((a - a.min()) / (a.max() - a.min()) * 255).astype(np.uint8)


def frame(root: Path, stem: str, a: np.ndarray, date: str | None = None, fmt: str = "JPEG",
          size: tuple[int, int] | None = None) -> None:
    im = Image.fromarray(a)
    if size:
        im = im.resize(size, Image.LANCZOS)
    kw = {"quality": 95} if fmt == "JPEG" else {}
    if date:
        ex = Image.Exif()
        ex[m.EXIF_MAKE], ex[m.EXIF_MODEL], ex[m.EXIF_DATETIME] = "OLYMPUS MEDICAL SYSTEMS CORP.", "CV-190\x00\x00", date
        kw["exif"] = ex.tobytes()
    (root / "originalImages").mkdir(parents=True, exist_ok=True)
    im.save(root / "originalImages" / f"{stem}.jpg", format=fmt, **kw)


def annotate(root: Path, stem: str, items: list[tuple[str, tuple]], size=(W, H), masks: dict | None = None,
             specks=()) -> None:
    """Box lines 'xmin ymin xmax ymax class' (1-based inclusive) and one 0/255 TIFF per class: the union of its boxes'
    pixels unless `masks` gives {class: [(x0, y0, x1, y1) 0-based half-open rectangles]}; `specks` adds single pixels
    (class, x, y)."""
    (root / "bbox").mkdir(parents=True, exist_ok=True)
    (root / "masks").mkdir(parents=True, exist_ok=True)
    lines, rects = [], {}
    for cls, (x0, y0, x1, y1) in items:                     # given 0-based half-open: written 1-based inclusive
        lines.append(f"{x0 + 1} {y0 + 1} {x1} {y1} {cls}")
        rects.setdefault(cls, []).append((x0, y0, x1, y1))
    (root / "bbox" / f"{stem}.txt").write_text("\n".join(lines) + "\n")
    for cls, rs in (masks or rects).items():
        a = np.zeros((size[1], size[0]), np.uint8)
        for x0, y0, x1, y1 in rs:
            a[y0:y1, x0:x1] = 255
        for c, x, y in specks:
            if c == cls:
                a[y, x] = 255
        Image.fromarray(a).save(root / "masks" / f"{stem}_{cls}.tif", format="TIFF")
        (root / "masksPerClass" / cls).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / "masks" / f"{stem}_{cls}.tif", root / "masksPerClass" / cls / f"{stem}_{cls}.tif")


def make_raw(tmp: Path) -> Path:
    raw = tmp / "raw"
    root = raw / ROOT
    root.mkdir(parents=True)
    (root / "class_list.txt").write_text("\n".join(NAMES) + "\n\n\n")
    for doc in ("EDD_readme.md", "EDD_readme.html", "EDD_readme.pdf", "license.txt"):
        (root / doc).write_text("documentation")
    a0 = field(0)
    frame(root, "EDD2020_AJ0000", a0)                                         # BE with a suspicious area inside
    annotate(root, "EDD2020_AJ0000", [("BE", (2, 4, 60, 50)), ("suspicious", (10, 10, 30, 26))],
             specks=[("BE", 90, 70)])
    shutil.copyfile(root / "originalImages/EDD2020_AJ0000.jpg", root / "originalImages/EDD2020_AJ0001.jpg")
    annotate(root, "EDD2020_AJ0001", [("BE", (3, 4, 60, 51)), ("suspicious", (10, 11, 30, 26))])   # second annotation
    frame(root, "EDD2020_ACB0000", field(1), fmt="BMP")                       # BMP data under a .jpg name
    annotate(root, "EDD2020_ACB0000", [("HGD", (40, 20, 70, 50))])
    a2 = field(2)
    frame(root, "EDD2020_F0000", a2, date=DATE_1)                             # one image exported at two sizes
    annotate(root, "EDD2020_F0000", [("polyp", (5, 5, 30, 30)), ("polyp", (50, 40, 80, 60))])
    frame(root, "EDD2020_F0001", a2, date=DATE_1, size=(2 * W, 2 * H))
    annotate(root, "EDD2020_F0001", [("polyp", (10, 10, 60, 60)), ("polyp", (100, 80, 130, 100)),
                                     ("polyp", (130, 100, 160, 120))], size=(2 * W, 2 * H))
    frame(root, "EDD2020_NAF0000", field(3), date=DATE_2)                     # one region labelled polyp AND suspicious
    annotate(root, "EDD2020_NAF0000", [("suspicious", (20, 20, 60, 50)), ("polyp", (20, 20, 60, 50))])
    frame(root, "EDD2020_NAF0001", field(4), date=DATE_2)                     # same exam date as NAF0000
    annotate(root, "EDD2020_NAF0001", [("polyp", (30, 30, 50, 50))])
    frame(root, "EDD2020_NAF0002", field(5), date=DATE_3)
    annotate(root, "EDD2020_NAF0002", [("polyp", (10, 10, 20, 20))])
    frame(root, "EDD2020_B0000", field(6))                                    # a copy of an ead2020_artefacts frame
    annotate(root, "EDD2020_B0000", [("BE", (10, 10, 80, 60))])
    frame(root, "EDD2020_B0001", field(7))                                    # cancer filling most of the BE box
    annotate(root, "EDD2020_B0001", [("cancer", (12, 12, 56, 44)), ("BE", (10, 10, 60, 46))],
             masks={"BE": [(10, 10, 60, 46)], "cancer": [(12, 12, 40, 44), (40, 12, 56, 30)]})
    a8 = field(8)
    frame(root, "EDD2020_INAB0000", a8)                                       # the same scene with noise: near-dup link
    annotate(root, "EDD2020_INAB0000", [("HGD", (60, 10, 90, 40))])
    noisy = np.clip(a8.astype(float) + np.random.default_rng(1).normal(0, 25, a8.shape), 0, 255).astype(np.uint8)
    frame(root, "EDD2020_INAB0001", noisy)
    annotate(root, "EDD2020_INAB0001", [("HGD", (60, 12, 90, 40))])
    return raw


N_FRAMES = 12


def _entry(**args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"expected_frames": N_FRAMES,
                              "ead2020_copies": {"EDD2020_B0000": ["EAD2020_MP10005", "EAD2020_MP1"]}, **args})
    return e


def _run(raw: Path, entry: dict | None = None):
    st = Counter()
    recs = list(iter_dataset(entry or _entry(), raw, raw.parent / "work", st, source="raw"))
    return {r["frame"]: r for r in recs}, st


def _side(key: str, group: str, frac: float = DEFAULT_HOLDOUT_FRAC) -> str:
    """core.Context.assign, written out: the holdout side of `group` keyed by download group `key`."""
    h = int(hashlib.sha1(f"{key}::{group}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "holdout" if h < frac else "train"


def _mask(rec: dict, label: str) -> np.ndarray:
    return rle_to_mask(next(s for s in rec["segments"] if s["label"] == label)["segmentation"])


# ---- records -----------------------------------------------------------------------------------------------------
def test_records_boxes_and_masks(tmp_path):
    by, st = _run(make_raw(tmp_path))
    assert sorted(by) == ["EDD2020_ACB0000", "EDD2020_AJ0000", "EDD2020_B0000", "EDD2020_B0001", "EDD2020_F0001",
                          "EDD2020_INAB0000", "EDD2020_INAB0001", "EDD2020_NAF0000", "EDD2020_NAF0001", "EDD2020_NAF0002"]
    r = by["EDD2020_AJ0000"]
    assert r["labels"] == ["BE", "suspicious"] and r["official_split"] == "train" and r["count"] is None
    assert r["boxes"] == [[2.0, 4.0, 58.0, 46.0], [10.0, 10.0, 20.0, 16.0]] and r["box_labels"] == ["BE", "suspicious"]
    assert [s["label"] for s in r["segments"]] == ["BE", "suspicious"] and r["mask_labels"] == ["BE", "suspicious"]
    be = _mask(r, "BE")                                         # the box spans exactly the mask's pixels
    ys, xs = np.nonzero(be)
    assert (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1) == (2, 4, 60, 50) and be.shape == (H, W)
    assert not be[70, 90] and st["seg:components_erased"] == 1   # the 1-px speck
    assert r["size"] == [W, H] and r["source_prefix"] == "AJ" and "grounded_box_skip" not in r
    assert r["coinciding_box_labels"] == [] and r["coinciding_boxes_rel"] == []
    assert r["relpath"] == f"{ROOT}/originalImages/EDD2020_AJ0000.jpg"
    assert by["EDD2020_ACB0000"]["labels"] == ["HGD"] and st["format:BMP"] == 1 and st["format:JPEG"] == N_FRAMES - 1
    # boxes:<class> counts the boxes that stay (NAF0000's polyp and B0001's BE coincide with another class's box)
    assert st["frames:polyp"] == 4 and st["boxes:polyp"] == 5 and st["boxes:BE"] == 2 and not st.get("invalid_records")


def test_duplicate_exports(tmp_path):
    by, st = _run(make_raw(tmp_path))
    assert "EDD2020_AJ0001" not in by and "EDD2020_F0000" not in by       # the first stem of equal copies, the small one
    assert by["EDD2020_F0001"]["detection_ok"] is False and by["EDD2020_F0001"]["size"] == [2 * W, 2 * H]
    assert by["EDD2020_AJ0000"].get("detection_ok", True)                 # equal box counts: detection stays on
    assert (st["duplicate_frame_sets"], st["skip:duplicate_frame"], st["duplicate_box_counts_differ"]) == (2, 2, 1)


def test_duplicate_label_conflict_drops_every_copy(tmp_path):
    raw = make_raw(tmp_path)
    root = raw / ROOT
    (root / "masks" / "EDD2020_AJ0001_suspicious.tif").unlink()
    annotate(root, "EDD2020_AJ0001", [("BE", (3, 4, 60, 51)), ("cancer", (10, 11, 30, 26))])
    by, st = _run(raw)
    assert "EDD2020_AJ0000" not in by and "EDD2020_AJ0001" not in by and st["skip:duplicate_label_conflict"] == 2


def test_hidden_class_and_coinciding_boxes(tmp_path):
    by, st = _run(make_raw(tmp_path))
    r = by["EDD2020_NAF0000"]                                    # one region boxed as polyp AND suspicious, same masks
    assert r["segments"] is None and r["mask_labels"] == [] and r["labels"] == ["polyp", "suspicious"]
    assert r["boxes"] == [] and r["box_labels"] == [] and r["coinciding_box_labels"] == ["suspicious", "polyp"]
    assert r["coinciding_boxes_rel"][0] == [round(20 / W, 6), round(20 / H, 6), round(40 / W, 6), round(30 / H, 6)]
    assert st["seg:dropped_hidden_class"] == 1
    r = by["EDD2020_B0001"]                                      # cancer filling most of the BE box: both boxes leave,
    assert r["boxes"] == [] and r["coinciding_box_labels"] == ["cancer", "BE"]      # both masks stay, both visible
    assert [s["label"] for s in r["segments"]] == ["BE", "cancer"] and r["mask_labels"] == ["BE", "cancer"]
    assert r["labels"] == ["BE", "cancer"] and r.get("detection_ok", True)
    assert m.visible_fractions(m.order_masks({"BE": _mask(r, "BE"), "cancer": _mask(r, "cancer")}))["cancer"] == 1.0
    assert (st["box:coinciding_other_class"], st["coinciding:frames"], st["coinciding:frames_without_box"]) == (4, 2, 2)
    assert (st["coinciding:BE"], st["coinciding:cancer"], st["coinciding:polyp"], st["coinciding:suspicious"]) == \
        (1, 1, 1, 1) and not st.get("coinciding:detection_off")
    for s in ("EDD2020_NAF0000", "EDD2020_B0001"):               # the planner can draw no grounded box from them
        assert not eligible(by[s], "grounded_box") and not eligible(by[s], "detection")
    assert eligible(by["EDD2020_B0001"], "grounded_mask") and not eligible(by["EDD2020_NAF0000"], "grounded_mask")


def test_split_coinciding_turns_detection_off_for_a_partial_class():
    boxes, labels = [[10, 10, 50, 36], [12, 12, 44, 32], [70, 10, 20, 20]], ["BE", "cancer", "BE"]
    f = m.split_coinciding(boxes, labels, 0.5, 100, 50)          # one BE box stays: BE's instance set is incomplete
    assert f["boxes"] == [[70, 10, 20, 20]] and f["box_labels"] == ["BE"] and f["detection_ok"] is False
    assert f["coinciding_box_labels"] == ["BE", "cancer"] and f["coinciding_boxes_rel"][0] == [0.1, 0.2, 0.5, 0.72]
    f = m.split_coinciding([[0, 0, 10, 10], [0, 0, 10, 10], [50, 0, 10, 10]], ["polyp", "suspicious", "BE"], 0.5, 100, 50)
    assert f["box_labels"] == ["BE"] and "detection_ok" not in f  # the pair leaves whole; BE stays complete
    f = m.split_coinciding([[0, 0, 10, 10], [5, 0, 10, 10]], ["polyp", "BE"], 0.5, 100, 50)   # IoU 1/3: nothing leaves
    assert f["box_labels"] == ["polyp", "BE"] and f["coinciding_box_labels"] == [] and "detection_ok" not in f


def test_groups_exams_near_duplicates_runs_and_ead_copies(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw)
    g = {s: r["group"] for s, r in by.items()}
    assert g["EDD2020_NAF0000"] == g["EDD2020_NAF0001"] == "EDD2020_NAF0000" and g["EDD2020_NAF0002"] == "EDD2020_NAF0002"
    assert g["EDD2020_INAB0000"] == g["EDD2020_INAB0001"] == "EDD2020_INAB0000"      # noisy copy, not a duplicate
    assert g["EDD2020_F0001"] == "EDD2020_F0001"                 # named by its kept member (F0000 was dropped)
    # B0000 is an ead2020 copy; B0001 (next number, same format and size, no EXIF) is in its run, so in its tied group
    assert g["EDD2020_B0000"] == g["EDD2020_B0001"] == "ead2020:EAD2020_MP1"
    assert by["EDD2020_B0000"]["split"] == by["EDD2020_B0001"]["split"] == _side("ead2020", "EAD2020_MP1")
    for s, r in by.items():
        if not r["group"].startswith("ead2020:"):
            assert r["split"] == _side("edd2020", r["group"]), s
    assert (st["group:exif_frames"], st["group:exif_exams"], st["group:exam_links"]) == (5, 3, 1)   # F pair: near-dup
    assert st["group:ead2020_tied_frames"] == 2 and st["group:near_dup_links"] == 3   # AJ copy, F copy, INAB pair
    # runs of the frames without EXIF: ACB0000 alone, AJ0000-0001, B0000-0001, INAB0000-0001 (only B is a new link)
    assert (st["group:runs"], st["group:run_frames"], st["group:single_frame_runs"], st["group:run_links"]) == (4, 7, 1, 1)
    assert not any(d in json.dumps(r) for r in by.values() for d in (DATE_1[:10], DATE_2[:10], DATE_3[:10]))
    pairs = json.loads((raw / "_derived" / "near_dup_pairs.json").read_text())
    assert pairs["max_dist"] == m.PAIR_CACHE_MAX and len(pairs["frames"]) == N_FRAMES
    by2, _ = _run(raw)                                           # the cached pairs give the same groups
    assert {s: (r["group"], r["split"]) for s, r in by2.items()} == {s: (r["group"], r["split"]) for s, r in by.items()}
    by3, st3 = _run(raw, _entry(exam_from_exif=False, run_size_tol=None))   # neither rule: the dates join nothing
    assert by3["EDD2020_NAF0001"]["group"] == "EDD2020_NAF0001" and not st3.get("group:exif_exams")
    assert by3["EDD2020_B0001"]["group"] == "EDD2020_B0001" and not st3.get("group:runs")
    assert by3["EDD2020_B0001"]["split"] == _side("edd2020", "EDD2020_B0001")
    by4, st4 = _run(raw, _entry(exam_from_exif=False))           # no exam rule: the EXIF frames are run-grouped too
    assert by4["EDD2020_NAF0001"]["group"] == by4["EDD2020_NAF0002"]["group"] == "EDD2020_NAF0000"
    assert st4["group:run_frames"] == N_FRAMES


def test_frame_runs_rules():
    shape = {"EDD2020_AJ0000": ("JPEG", 514, 480), "EDD2020_AJ0001": ("JPEG", 513, 480),   # 1 px jitter: one run
             "EDD2020_AJ0002": ("JPEG", 521, 488),               # 8 px in both: still the run (tol 8, vs the previous)
             "EDD2020_AJ0003": ("JPEG", 530, 488),               # 9 px: a new run
             "EDD2020_AJ0004": ("BMP", 530, 488),                # format change: a new run
             "EDD2020_AJ0006": ("BMP", 530, 488),                # a gap in the numbers (no AJ0005): a new run
             "EDD2020_AJ0007": ("BMP", 530, 488),                # has an exam group: in no run, ends the current one
             "EDD2020_AJ0008": ("BMP", 530, 488),
             "EDD2020_B0000": ("BMP", 530, 488)}                 # another prefix: a new run
    frames = {s: Path(f"{s}.jpg") for s in shape}
    assert m.frame_runs(frames, shape, {"EDD2020_AJ0007"}, 8) == [
        ["EDD2020_AJ0000", "EDD2020_AJ0001", "EDD2020_AJ0002"], ["EDD2020_AJ0003"], ["EDD2020_AJ0004"],
        ["EDD2020_AJ0006"], ["EDD2020_AJ0008"], ["EDD2020_B0000"]]
    assert m.frame_runs(frames, shape, set(), 0)[:2] == [["EDD2020_AJ0000"], ["EDD2020_AJ0001"]]   # exact sizes split
    assert ["EDD2020_AJ0006", "EDD2020_AJ0007", "EDD2020_AJ0008"] in m.frame_runs(frames, shape, set(), 8)


def test_resolve_groups_rules(tmp_path):
    frames = {}
    for k, s in enumerate(["EDD2020_AJ0000", "EDD2020_AJ0001", "EDD2020_AJ0002", "EDD2020_B0000", "EDD2020_B0001"]):
        frame(tmp_path, s, field(k))
        frames[s] = tmp_path / "originalImages" / f"{s}.jpg"
    args = {"near_dup_max_dist": 0.21, "exam_from_exif": True, "ead2020_namespace": "ead2020",
            "ead2020_copies": {"EDD2020_B0000": ["X1", "EG1"], "EDD2020_B0001": ["X2", "EG1"]}}
    ctx = Context(copy.deepcopy(ENTRY), tmp_path, tmp_path, args)
    pairs = [("EDD2020_AJ0000", "EDD2020_AJ0001", 0.2), ("EDD2020_AJ0001", "EDD2020_AJ0002", 0.22)]
    group, side = m.resolve_groups(ctx, frames, pairs, drop={"EDD2020_AJ0000"})
    assert group["EDD2020_AJ0000"] == group["EDD2020_AJ0001"] == "EDD2020_AJ0001"      # 0.20 links, 0.22 does not
    assert group["EDD2020_AJ0002"] == "EDD2020_AJ0002"
    assert group["EDD2020_B0000"] == group["EDD2020_B0001"] == "ead2020:EG1" and side["ead2020:EG1"] == _side("ead2020", "EG1")
    ctx.args["ead2020_copies"] = {**args["ead2020_copies"], "EDD2020_AJ0002": ["X3", "EG2"]}
    with pytest.raises(AdapterError, match="several ead2020 groups"):    # one EDD group, two EAD groups
        m.resolve_groups(ctx, frames, pairs + [("EDD2020_AJ0002", "EDD2020_B0000", 0.1)])
    ctx.args["ead2020_copies"] = {"EDD2020_ZZ0000": ["X", "EG"]}
    with pytest.raises(AdapterError, match="not in the release"):
        m.resolve_groups(ctx, frames, [])
    ctx.args.update(ead2020_copies={}, near_dup_max_dist=0.3)
    with pytest.raises(AdapterError, match="cached pair range"):
        m.resolve_groups(ctx, frames, [])
    frame(tmp_path, "EDD2020_AJ0003", field(9), size=(W + 9, H))   # 9 px wider than AJ0002: ends the AJ run
    frames["EDD2020_AJ0003"] = tmp_path / "originalImages" / "EDD2020_AJ0003.jpg"
    ctx.args.update(near_dup_max_dist=0.21, run_size_tol=8)
    group, side = m.resolve_groups(ctx, frames, [])              # shapes read from the files
    assert group["EDD2020_AJ0000"] == group["EDD2020_AJ0001"] == group["EDD2020_AJ0002"] == "EDD2020_AJ0000"
    assert group["EDD2020_AJ0003"] == "EDD2020_AJ0003" and group["EDD2020_B0000"] == group["EDD2020_B0001"]
    assert side["EDD2020_AJ0000"] == _side("edd2020", "EDD2020_AJ0000")


def test_read_boxes_and_duplicate_sets(tmp_path):
    p = tmp_path / "b.txt"
    p.write_text("1 1 10 20 BE\n\n5 5 200 30 polyp\n1 1 10 20 BE\n7 7 7 30 HGD\n")
    st = Counter()
    boxes, labels = m.read_boxes(p, NAMES, 100, 50, 0.95, st)
    assert boxes == [[0.0, 0.0, 10.0, 20.0], [4.0, 4.0, 96.0, 26.0], [6.0, 6.0, 1.0, 24.0]]   # clipped at x = 100
    assert labels == ["BE", "polyp", "HGD"] and st["box:dropped_same_class_duplicate"] == 1
    p.write_text("1 1 10 20 Barrett\n")
    with pytest.raises(AdapterError, match="bad box line"):
        m.read_boxes(p, NAMES, 100, 50, 0.95, Counter())
    sets = m.duplicate_sets([("a", "b", 0.01), ("b", "c", 0.04), ("d", "e", 0.06)], 0.05)
    assert sets == [["a", "b", "c"]]


@pytest.mark.parametrize("damage", ["extra_root", "part", "orphan_mask", "unknown_class_mask", "class_list", "count",
                                    "no_bbox"])
def test_layout_drift_raises(tmp_path, damage):
    raw = make_raw(tmp_path)
    root = raw / ROOT
    entry = None
    if damage == "extra_root":
        (root / "test").mkdir()                                  # e.g. test material: refused before anything is read
    elif damage == "part":
        (root / "originalImages" / "EDD2020_B0001.jpg").rename(root / "originalImages" / "EDD2020_B0001.jpg.part")
    elif damage == "orphan_mask":
        shutil.copyfile(root / "masks" / "EDD2020_B0001_BE.tif", root / "masks" / "EDD2020_B0099_BE.tif")
    elif damage == "unknown_class_mask":
        shutil.copyfile(root / "masks" / "EDD2020_B0001_BE.tif", root / "masks" / "EDD2020_B0001_ulcer.tif")
    elif damage == "class_list":
        (root / "class_list.txt").write_text("BE\nHGD\nsuspicious\ncancer\npolyp\n")
    elif damage == "count":
        entry = _entry(expected_frames=N_FRAMES + 1)
    else:
        (root / "bbox" / "EDD2020_B0001.txt").unlink()
    with pytest.raises(AdapterError):
        _run(raw, entry)


def test_no_usable_split_reads_nothing(tmp_path):
    e = _entry()
    e["split"]["use"] = ["val"]
    by, st = _run(tmp_path / "missing_raw", e)                    # the raw dir is never listed
    assert not by and st["skipped_split:train"] == 1


# ---- registry ---------------------------------------------------------------------------------------------------------
def test_registry_entry():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "edd2020"
    assert ENTRY["split"]["use"] == ["train"] and ENTRY["split"]["group_key"] == "near_duplicate_cluster"
    assert a["names"] == NAMES == [lab["native"] for lab in ENTRY["labels"]]
    assert {t["type"] for t in ENTRY["tasks"]} == {"detection", "grounded_box", "grounded_mask"}
    assert a["expected_frames"] == 386 and a["mask_threshold"] == 128 and 15 < a["mask_min_area"] < 43
    assert 0.02 < a["dup_max_dist"] < 0.155 and a["dup_max_dist"] < a["near_dup_max_dist"] < 0.229
    assert a["near_dup_max_dist"] <= m.PAIR_CACHE_MAX and 0 < a["mask_min_visible"] < 0.19 and a["exam_from_exif"] is True
    assert 6 <= a["run_size_tol"] < 9         # same-scene neighbours differ by up to 6 px; the next size change is 9 px
    assert "holdout_frac" not in a and a["ead2020_namespace"] == "ead2020"
    ead = yaml.safe_load((DATASETS / "ead2020_artefacts.yaml").read_text())
    assert ead["source"]["download_group"] == "ead2020" and "holdout_frac" not in ead["adapter_args"]   # same hash rule
    assert len(a["ead2020_copies"]) == 6 and all(len(v) == 2 for v in a["ead2020_copies"].values())
    assert a["status"].startswith("WRITTEN 2026-11-27") and "PROPOSED" not in a["status"]
    from data_engine.registry.ledger import assert_dataset_approved
    assert_dataset_approved("edd2020")                           # licence block and download refs unchanged


# ---- the real release (skipped when the raw files are not on disk) -----------------------------------------------------
REAL = raw_dir(ENTRY) / ROOT
EAD_CACHE = Path("/home/prachh/work/mmbu/compact/ead2020_artefacts/records.jsonl")


@pytest.mark.skipif(not (REAL / "class_list.txt").exists(), reason="EDD2020 raw files not on disk")
def test_real_release_layout():
    frames, boxes, masks = m.list_layout(REAL, NAMES, 386)
    assert Counter(m.FRAME.match(p.name)["prefix"] for p in frames.values()) == \
        {"ACB": 16, "AJ": 89, "B": 98, "F": 8, "INAB": 80, "NAF": 95}
    lines = [ln.split() for p in boxes.values() for ln in p.read_text().splitlines() if ln.split()]
    assert Counter(ln[4] for ln in lines) == {"BE": 286, "suspicious": 98, "HGD": 80, "cancer": 57, "polyp": 228}
    assert Counter(c for v in masks.values() for c in v) == {"BE": 160, "suspicious": 88, "HGD": 74, "cancer": 53,
                                                             "polyp": 127}
    for stem, by_cls in masks.items():                           # masksPerClass is a byte-identical copy
        for cls, p in by_cls.items():
            assert p.read_bytes() == (REAL / "masksPerClass" / cls / p.name).read_bytes()
        assert set(by_cls) == {ln.split()[4] for ln in boxes[stem].read_text().splitlines() if ln.split()}
    bmp = []
    for s in sorted(frames):
        with Image.open(frames[s]) as im:
            if im.format == "BMP":
                bmp.append(s)
    assert bmp == ["EDD2020_ACB0000"] + [f"EDD2020_ACB{n:04d}" for n in range(4, 16)]     # BMP data under .jpg names


@pytest.mark.skipif(not (REAL / "class_list.txt").exists(), reason="EDD2020 raw files not on disk")
def test_real_release_records():
    st = Counter()
    recs = {r["frame"]: r for r in iter_dataset(ENTRY, raw_dir(ENTRY), None, st, source="raw")}
    assert len(recs) == 382 and Counter(r["split"] for r in recs.values()) == {"train": 373, "holdout": 9}
    assert not {"EDD2020_AJ0020", "EDD2020_F0002", "EDD2020_F0004", "EDD2020_NAF0042"} & set(recs)
    assert [s for s, r in recs.items() if r.get("detection_ok") is False] == \
        ["EDD2020_B0039", "EDD2020_B0074", "EDD2020_F0005", "EDD2020_F0006", "EDD2020_NAF0006"]
    assert sorted(s for s, r in recs.items() if not r["segments"]) == ["EDD2020_NAF0065", "EDD2020_NAF0068"]
    per = Counter((lab, r["split"]) for r in recs.values() for lab in r["labels"])
    assert per == {("BE", "train"): 154, ("BE", "holdout"): 5, ("suspicious", "train"): 85, ("suspicious", "holdout"): 3,
                   ("HGD", "train"): 74, ("cancer", "train"): 51, ("cancer", "holdout"): 1,
                   ("polyp", "train"): 122, ("polyp", "holdout"): 2}
    assert (st["group:exif_exams"], st["group:exif_frames"], st["group:near_dup_links"]) == (39, 103, 12)
    assert (st["group:runs"], st["group:run_frames"], st["group:single_frame_runs"]) == (50, 283, 22)
    assert st["groups"] == 86 and not st.get("mask_box_classes_differ")
    assert {r["group"] for r in recs.values() if r["split"] == "holdout"} == \
        {"EDD2020_B0011", "EDD2020_B0035", "EDD2020_NAF0000"}
    # the audit's near-identical pairs across the old holdout, and same-scene neighbours a few px apart in size
    for x, y in [("AJ0059", "AJ0060"), ("INAB0032", "INAB0033"), ("ACB0004", "ACB0005"), ("ACB0012", "ACB0013"),
                 ("B0060", "B0061"), ("AJ0018", "AJ0019"), ("INAB0002", "INAB0007")]:
        assert recs[f"EDD2020_{x}"]["group"] == recs[f"EDD2020_{y}"]["group"], (x, y)
    tied = {s: r for s, r in recs.items() if r["group"].startswith("ead2020:")}
    assert set(ENTRY["adapter_args"]["ead2020_copies"]) <= set(tied) and len(tied) == 62
    assert {r["split"] for r in tied.values()} == {"train"}
    assert recs["EDD2020_AJ0061"]["group"] == recs["EDD2020_AJ0087"]["group"]          # one scene, four frames
    # coinciding boxes: 22 out of boxes / box_labels in 10 frames; 7 frames keep no box
    assert st["box:coinciding_other_class"] == 22 == sum(len(r["coinciding_box_labels"]) for r in recs.values())
    assert sorted(s for s, r in recs.items() if r["coinciding_box_labels"] and not r["boxes"]) == \
        ["EDD2020_B0016", "EDD2020_B0060", "EDD2020_B0061", "EDD2020_B0071", "EDD2020_INAB0077", "EDD2020_NAF0065",
         "EDD2020_NAF0068"]
    assert Counter(lab for r in recs.values() for lab in r["box_labels"]) == \
        {"BE": 278, "suspicious": 93, "HGD": 77, "cancer": 52, "polyp": 203}
    for r in recs.values():                                      # no remaining box coincides with another class's box
        assert not m.coinciding(r["boxes"], r["box_labels"], ENTRY["adapter_args"]["coincide_iou"]), r["frame"]


@pytest.mark.skipif(not (REAL / "class_list.txt").exists() or not EAD_CACHE.exists(),
                    reason="EDD2020 raw files or the ead2020_artefacts compact cache not on disk")
def test_real_ead2020_copies_match_the_ead_cache():
    """Each pinned copy: the EAD record exists with the pinned group, its side is the side computed here, and the two
    images are near-identical by long hash."""
    from data_engine.decontam.hashing import long_hash
    ead = {Path(r["relpath"]).stem: r for r in map(json.loads, EAD_CACHE.read_text().splitlines())}
    for stem, (ead_frame, ead_group) in ENTRY["adapter_args"]["ead2020_copies"].items():
        r = ead[ead_frame]
        assert r["group"] == ead_group and r["split"] == _side("ead2020", ead_group), stem
        with Image.open(REAL / "originalImages" / f"{stem}.jpg") as a, Image.open(EAD_CACHE.parent / r["image"]) as b:
            d = float((long_hash(a.convert("RGB")) != long_hash(b.convert("RGB"))).mean())
        assert d <= 0.18, (stem, d)                             # measured 0.000-0.172 (INAB0000 ~ MP10008 the highest)
