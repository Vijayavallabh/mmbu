"""Cataract-1K (cataract1k_seg, cataract1k_phase): on a synthetic release, the segmentation mode (COCO polygons painted in the
authors' order so the regions are disjoint, the Cornea region becoming the visible iris ring; null-mapped tool classes
dropped; hidden objects dropped; guards on unknown categories, stray or resized files, the manifest and its sha256) and the
phase mode (CSV intervals, time checks, margin and stride sampling, idle time never sampled, unknown strings stopping the run
before any decoding, phases past the video end); the shared case-id holdout; the two registry entries, the committed file
manifest and the fetch_config rules."""
import copy
import hashlib
import json
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom import cataract1k as m
from data_engine.adapters.custom import cataract1k_overlap as ov
from data_engine.adapters.masks import polygons_to_mask, rle_to_mask, segmentation_to_mask
from data_engine.download import _excluded, _extract_cfg
from data_engine.registry.ledger import DATASETS

SEG_YAML = yaml.safe_load((DATASETS / "cataract1k_seg.yaml").read_text())
PHASE_YAML = yaml.safe_load((DATASETS / "cataract1k_phase.yaml").read_text())
W, H = 64, 48


# ---- RLE and painting -------------------------------------------------------------------------------------------------
def test_mask_to_rle_round_trip():
    rng = np.random.default_rng(0)
    for m_ in (rng.random((7, 5)) > 0.5, np.zeros((4, 6), bool), np.ones((4, 6), bool),
               np.pad(np.ones((3, 3), bool), 2), rng.random((48, 64)) > 0.9):
        rle = m.mask_to_rle(m_)
        assert rle["size"] == list(m_.shape) and sum(rle["counts"]) == m_.size
        assert np.array_equal(rle_to_mask(rle), m_)
        assert np.array_equal(segmentation_to_mask(rle, m_.shape[1], m_.shape[0]), m_)
    first_on = np.zeros((3, 3), bool)
    first_on[0, 0] = True
    assert m.mask_to_rle(first_on)["counts"][0] == 0                     # runs start with the zeros


def _sq(x0, y0, x1, y1):
    return [[x0, y0, x1, y0, x1, y1, x0, y1]]


def test_paint_follows_the_authors_order():
    objs = [{"native": "Cornea", "polygons": _sq(10, 8, 50, 40)}, {"native": "Pupil", "polygons": _sq(20, 14, 40, 34)},
            {"native": "Lens", "polygons": _sq(24, 18, 30, 24)}, {"native": "Spatula", "polygons": _sq(0, 20, 30, 23)},
            {"native": "Incision Knife", "polygons": _sq(52, 2, 60, 10)}, {"native": "Gauge", "polygons": _sq(52, 2, 60, 10)}]
    kept, hidden = m.paint(objs, W, H, 4)
    assert [o["native"] for o in kept] == ["Cornea", "Pupil", "Lens", "Spatula", "Gauge"]
    assert [o["native"] for o in hidden] == ["Incision Knife"]           # fully covered by the later gauge
    full = {o["native"]: polygons_to_mask(o["polygons"], W, H) for o in objs}
    vis = {o["native"]: o["visible"] for o in kept}
    total = sum(v.astype(int) for v in vis.values())
    assert total.max() == 1                                             # disjoint regions
    assert np.array_equal(vis["Spatula"], full["Spatula"])              # instruments on top
    assert np.array_equal(vis["Lens"], full["Lens"] & ~full["Spatula"])
    assert np.array_equal(vis["Pupil"], full["Pupil"] & ~full["Lens"] & ~full["Spatula"])
    ring = full["Cornea"] & ~full["Pupil"] & ~full["Spatula"]
    assert np.array_equal(vis["Cornea"], ring) and not vis["Cornea"][24, 30]   # the pupil is not part of the iris ring
    assert m.paint_rank("Pupil", ["Cornea", "Pupil", "Lens"]) == 1 and m.paint_rank("Gauge", ["Cornea"]) == 1


# ---- synthetic release ------------------------------------------------------------------------------------------------
CATS = ["Lens", "Phacoemulsification Tip", "Pupil", "Cornea", "Slit Knife", "Gauge", "Lens Injector", "Incision Knife",
        "Katena Forceps", "Capsulorhexis Forceps", "cornea1", "pupil1", "Capsulorhexis Cystotome", "Spatula",
        "Irrigation-Aspiration"]
SEG_LV = {c: (None if c in ("cornea1", "pupil1") else c) for c in CATS}
SEG_NATIVES = [c for c in CATS if c not in ("cornea1", "pupil1")]
PHASES = {"Incision": "Incision", "Capsulorhexis": "Capsulorhexis", "Capsule Pulishing": "Capsule Polishing"}
FPS = 15


def _coco(case, frames):
    """frames: {file_name: [(category, polygon list, bbox or None)]} -> COCO dict as the Supervisely export writes it."""
    cats = [{"supercategory": c, "id": i, "name": c} for i, c in enumerate(CATS, 1)]
    cid = {c: i for i, c in enumerate(CATS, 1)}
    images, anns = [], []
    for k, (name, objs) in enumerate(sorted(frames.items())):
        images.append({"license": "None", "file_name": name, "url": "None", "height": H, "width": W, "id": 1000 + k})
        for cat, polys, bbox in objs:
            ext = m.polygon_extent(polys)
            anns.append({"id": len(anns) + 1, "image_id": 1000 + k, "category_id": cid[cat], "iscrowd": 0,
                         "area": 1.0, "bbox": bbox or [round(v) for v in ext], "segmentation": polys})
    return {"info": {"contributor": "Supervisely"}, "licenses": [], "images": images, "annotations": anns,
            "categories": cats}


def _frame(path, seed):
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 255, (H, W, 3), dtype=np.uint8)).save(path)


def _textured(base, seed, h=48, w=72):
    rng = np.random.default_rng(seed)
    return np.clip(np.asarray(base, np.float32) + rng.normal(0, 25, (h, w, 1)), 0, 255).astype(np.uint8)


def _video(path, seconds, fps=FPS, h=48, w=72):
    import av
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as c:
        s = c.add_stream("mpeg4", rate=fps)
        s.width, s.height, s.pix_fmt, s.bit_rate = w, h, "yuv420p", 20_000_000
        for i in range(int(seconds * fps)):
            level = 40 + 20 * (i // fps) % 200          # grey level of the lower-left patch encodes the second
            a = _textured((min(255, level + 60), level, max(0, level - 20)), i, h, w)
            a[-10:, :10] = level
            frame = av.VideoFrame.from_ndarray(a, format="rgb24")
            frame.pts, frame.time_base = i, Fraction(1, fps)
            for pkt in s.encode(frame):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)


def _phase_csv(path, case, rows, fps=30.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["caseId,comment,frame,endFrame,sec,endSec"]
    for comment, s0, s1 in rows:
        lines.append(f"{case[5:]},{comment},{round(s0 * fps)},{round(s1 * fps)},{s0},{s1}")
    path.write_text("\n".join(lines) + "\n")


def _video_csv(path, case, fps=30.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'caseId,physician,done,date,fps\n{case[5:]},XX,0,"2021-05-10 10:55:00",{fps:.3f}\n')


SEG_FRAMES = {
    "case_0001": {
        "case0001_01.png": [("Cornea", _sq(10, 8, 50, 40), None), ("Pupil", _sq(20, 14, 40, 34), None),
                            ("Spatula", _sq(0, 20, 30, 23), None), ("cornea1", _sq(12, 10, 48, 38), None)],
        "case0001_02.png": [("Pupil", _sq(20, 14, 40, 34), None), ("Cornea", _sq(10, 8, 50, 40), None),
                            ("Lens", _sq(24, 18, 30, 24), None), ("Incision Knife", _sq(52, 2, 60, 10), None),
                            ("Gauge", _sq(52, 2, 60, 10), None)],
    },
    "case_0002": {
        "case0002_01.png": [("Cornea", _sq(8, 6, 52, 42), [8, 6, 44, 36]), ("Pupil", _sq(18, 12, 42, 36), [0, 0, 5, 5]),
                            ("Katena Forceps", _sq(40, 30, 62, 46), None)],
    },
}


def _write_manifest(root, raw):
    files = {}
    for p in sorted((raw / "_downloads").rglob("*")):
        if p.is_file():
            files[p.relative_to(raw).as_posix()] = {"bytes": p.stat().st_size,
                                                    "md5": hashlib.md5(p.read_bytes()).hexdigest()}
    path = root / "manifest.json"
    path.write_text(json.dumps({"files": files}, indent=0, sort_keys=True))
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    root = tmp_path_factory.mktemp("cataract1k")
    raw = root / "raw"
    seg = raw / "_downloads" / "Segmentation_Annotations"
    for k, (case, frames) in enumerate(sorted(SEG_FRAMES.items())):
        p = seg / "Coco-Annotations" / case / "annotations" / "instances.json"
        p.parent.mkdir(parents=True)
        p.write_text(json.dumps(_coco(case, frames)))
        for j, name in enumerate(sorted(frames)):
            _frame(seg / "Images-and-Supervisely-Annotations" / case / "img" / name, 10 * k + j)
    ph = raw / "_downloads" / "Phase_recognition_dataset"
    _video(ph / "videos" / "case_0001.mp4", 8)
    _phase_csv(ph / "annotations" / "case_0001" / "case_0001_annotations_phases.csv", "case_0001",
               [("Incision", 1.0, 3.0), ("Capsulorhexis", 4.0, 7.5)])
    _video_csv(ph / "annotations" / "case_0001" / "case_0001_video.csv", "case_0001")
    _video(ph / "videos" / "case_0003.mp4", 4)
    _phase_csv(ph / "annotations" / "case_0003" / "case_0003_annotations_phases.csv", "case_0003",
               [("Capsule Pulishing", 0.2, 2.8), ("Capsule Pulishing", 3.0, 3.9)])
    _video_csv(ph / "annotations" / "case_0003" / "case_0003_video.csv", "case_0003")
    _video(ph / "videos" / "case_0004.mp4", 3)
    _phase_csv(ph / "annotations" / "case_0004" / "case_0004_annotations_phases.csv", "case_0004",
               [("Incision", 0.5, 2.5), ("Capsulorhexis", 2.6, 20.0)])            # runs past the 3 s video
    _video_csv(ph / "annotations" / "case_0004" / "case_0004_video.csv", "case_0004")
    man, sha = _write_manifest(root, raw)
    return raw, man, sha


def _entry(release, mode, **over):
    raw, man, sha = release
    if mode == "seg":
        args = {"mode": "seg", "manifest": str(man), "manifest_sha256": sha, "seg_cases": ["case_0001", "case_0002"],
                "label_values": dict(SEG_LV), "paint_order": ["Cornea", "Pupil", "Lens"], "min_area": 4,
                "bbox_tol_px": 3, "holdout_namespace": "cataract1k", "holdout_frac": 0.06}
        natives = SEG_NATIVES
    else:
        args = {"mode": "phase", "manifest": str(man), "manifest_sha256": sha,
                "phase_cases": ["case_0001", "case_0003", "case_0004"], "label_values": dict(PHASES),
                "phase_stride_s": {"Incision": 1, "Capsulorhexis": 1, "Capsule Polishing": 2},
                "boundary_margin_s": 0.5, "max_time_diff_s": 0.05, "jpeg_quality": 95, "decode_threads": 1,
                "content_filter": None, "workers": 1, "holdout_namespace": "cataract1k", "holdout_frac": 0.06}
        natives = ["Incision", "Capsulorhexis", "Capsule Polishing"]
    args.update(over)
    return {"id": f"cataract1k_{mode}", "labels": [{"native": n} for n in natives], "split": {"use": ["train"]},
            "source": {"download_group": "cataract1k"}, "adapter_args": args}, args


# ---- seg --------------------------------------------------------------------------------------------------------------
def test_seg_end_to_end(release):
    raw = release[0]
    entry, args = _entry(release, "seg")
    ctx = Context(entry, raw, raw / "work", args)
    recs = list(m.iter_records(ctx))
    assert [r["relpath"].split("/")[-1] for r in recs] == ["case0001_01.png", "case0001_02.png", "case0002_01.png"]
    by = {r["relpath"].split("/")[-1]: r for r in recs}
    r1 = by["case0001_01.png"]
    assert r1["box_labels"] == ["Cornea", "Pupil", "Spatula"] and r1["labels"] == ["Cornea", "Pupil", "Spatula"]
    assert r1["boxes"][0] == [10.0, 8.0, 40.0, 32.0] and r1["size"] == [W, H] and r1["count"] == 3
    masks = {s["label"]: segmentation_to_mask(s["segmentation"], W, H) for s in r1["segments"]}
    assert sum(v.astype(int) for v in masks.values()).max() == 1
    assert masks["Pupil"][24, 30] and not masks["Cornea"][24, 30] and masks["Cornea"][10, 12]
    assert masks["Spatula"][21, 25] and not masks["Pupil"][21, 25]
    r2 = by["case0001_02.png"]                                             # COCO order differs: painting order wins
    assert r2["box_labels"] == ["Cornea", "Pupil", "Lens", "Gauge"]
    assert ctx.stats["skip:hidden_object:Incision Knife"] == 1 and ctx.stats["skip:category:cornea1"] == 1
    r3 = by["case0002_01.png"]
    assert ctx.stats["bbox_polygon_mismatch:Pupil"] == 1 and ctx.stats["bbox_polygon_mismatch:Cornea"] == 0
    assert r3["boxes"][1] == [0.0, 0.0, 5.0, 5.0]                          # the COCO bbox is kept (and counted above)
    for r in recs:
        case = r["relpath"].split("/")[-3]
        assert r["group"] == case and r["official_split"] == "train"
        assert r["split"] == Context({"id": "cataract1k"}, raw, raw, args).assign(case)
    assert ctx.stats["frames"] == 3


def test_seg_guards(release, tmp_path):
    raw = release[0]
    entry, args = _entry(release, "seg")
    for over, msg in (({"mode": "tool"}, "unknown mode"), ({"manifest_sha256": "0" * 64}, "manifest_sha256"),
                      ({"seg_cases": ["case_0001"]}, "differ from seg_cases"),
                      ({"seg_cases": ["case_1"]}, "distinct 'case_<4 digits>'"),
                      ({"label_values": {k: v for k, v in SEG_LV.items() if k != "pupil1"}}, "outside label_values"),
                      ({"label_values": {**SEG_LV, "Gauge": "gauge cannula"}}, "non-natives"),
                      ({"paint_order": ["Iris"]}, "paint_order"), ({"holdout_namespace": None}, "holdout_namespace")):
        with pytest.raises(AdapterError, match=msg):
            list(m.iter_records(Context(entry, raw, raw / "work", {**args, **over})))
    # a stray file, a frame of another case and a resized frame all stop the run
    import shutil
    bad = tmp_path / "raw"
    shutil.copytree(raw / "_downloads", bad / "_downloads", ignore=shutil.ignore_patterns("Phase_recognition_dataset"))
    img = bad / "_downloads/Segmentation_Annotations/Images-and-Supervisely-Annotations/case_0002/img"
    (img / "case0002_02.png").write_bytes(b"x")
    with pytest.raises(AdapterError, match="frames on disk differ"):
        list(m.iter_records(Context(entry, bad, bad / "work", args)))
    (img / "case0002_02.png").unlink()
    Image.new("RGB", (W + 1, H)).save(img / "case0002_01.png")
    with pytest.raises(AdapterError, match="bytes, manifest"):
        list(m.iter_records(Context(entry, bad, bad / "work", args)))
    shutil.rmtree(bad / "_downloads/Segmentation_Annotations/Coco-Annotations/case_0002")
    with pytest.raises(AdapterError, match="missing below"):
        list(m.iter_records(Context(entry, bad, bad / "work", args)))


def test_frame_prefix_exception(tmp_path):
    exc = SEG_YAML["adapter_args"]["frame_prefix_exceptions"]
    assert exc == {"case_5315": "case_53153_"}
    assert m.frame_prefix("case_5013") == "case5013_" and m.frame_prefix("case_5315", exc) == "case_53153_"
    p = tmp_path / "instances.json"
    p.write_text(json.dumps(_coco("case_5315", {"case_53153_01.png": [("Pupil", _sq(1, 1, 9, 9), None)],
                                                "case_53153_101.png": [("Pupil", _sq(1, 1, 9, 9), None)]})))
    got = m.read_coco(p, "case_5315", SEG_LV, Counter(), m.frame_prefix("case_5315", exc))
    assert [f["file_name"] for f in got] == ["case_53153_01.png", "case_53153_101.png"]
    with pytest.raises(AdapterError, match="not a frame of this case"):
        m.read_coco(p, "case_5315", SEG_LV, Counter())                  # without the exception the names do not fit
    p.write_text(json.dumps(_coco("case_5315", {"case5315_1.png": [("Pupil", _sq(1, 1, 9, 9), None)]})))
    with pytest.raises(AdapterError, match="not a frame of this case"):
        m.read_coco(p, "case_5315", SEG_LV, Counter())                  # one-digit frame numbers do not occur


def test_seg_unknown_exception_case(release):
    raw = release[0]
    entry, args = _entry(release, "seg", frame_prefix_exceptions={"case_0009": "case_00099_"})
    with pytest.raises(AdapterError, match="frame_prefix_exceptions name unknown cases"):
        list(m.iter_records(Context(entry, raw, raw / "work", args)))


def test_read_coco_guards(tmp_path):
    p = tmp_path / "instances.json"
    d = _coco("case_0001", {"case0002_01.png": [("Pupil", _sq(1, 1, 9, 9), None)]})
    p.write_text(json.dumps(d))
    with pytest.raises(AdapterError, match="not a frame of this case"):
        m.read_coco(p, "case_0001", SEG_LV, Counter())
    d = _coco("case_0001", {"case0001_01.png": [("Pupil", _sq(1, 1, 9, 9), None)]})
    d["annotations"][0]["segmentation"] = {"size": [H, W], "counts": [3, 4]}
    p.write_text(json.dumps(d))
    with pytest.raises(AdapterError, match="not a polygon list"):
        m.read_coco(p, "case_0001", SEG_LV, Counter())
    d = _coco("case_0001", {"case0001_01.png": [("Pupil", _sq(1, 1, 9, 9), None)]})
    d["annotations"][0]["image_id"] = 7
    p.write_text(json.dumps(d))
    with pytest.raises(AdapterError, match="unknown image"):
        m.read_coco(p, "case_0001", SEG_LV, Counter())


# ---- phase ------------------------------------------------------------------------------------------------------------
def test_pick_seconds_margin_stride_and_idle():
    st = Counter()
    ivs = [(1.0, 3.0, "Incision"), (4.0, 7.5, "Capsulorhexis")]
    got = m.pick_seconds(ivs, 8.0, {"Incision": 1, "Capsulorhexis": 1}, 0.5, st)
    assert got == [(2, "Incision"), (5, "Capsulorhexis"), (6, "Capsulorhexis"), (7, "Capsulorhexis")]
    assert st["skip:near_phase_boundary:Incision"] == 2 and st["skip:near_phase_boundary:Capsulorhexis"] == 1
    assert m.pick_seconds(ivs, 8.0, {"Incision": 2, "Capsulorhexis": 3}, 0.5, Counter()) == \
        [(2, "Incision"), (6, "Capsulorhexis")]
    assert m.pick_seconds(ivs, 6.0, {"Incision": 1, "Capsulorhexis": 1}, 0.5, Counter())[-1] == (5, "Capsulorhexis")
    st = Counter()                                       # overlapping intervals of two phases: never sampled there
    got = m.pick_seconds([(0.0, 5.0, "Incision"), (3.0, 8.0, "Capsulorhexis")], 9.0,
                         {"Incision": 1, "Capsulorhexis": 1}, 0.5, st)
    assert got == [(1, "Incision"), (2, "Incision"), (6, "Capsulorhexis"), (7, "Capsulorhexis")]
    assert m.pick_seconds([(0.0, 3.0, "Incision"), (3.2, 6.0, "Incision")], 6.0, {"Incision": 1}, 0.5, Counter()) == \
        [(1, "Incision"), (2, "Incision"), (4, "Incision"), (5, "Incision")]   # the 3.0-3.2 gap of one phase


def test_read_tables(tmp_path):
    p, v = tmp_path / "case_0009_annotations_phases.csv", tmp_path / "case_0009_video.csv"
    _video_csv(v, "case_0009", 59.94)
    assert m.read_video_csv(v, "case_0009")["fps"] == pytest.approx(59.94)
    with pytest.raises(AdapterError, match="expected one row"):
        m.read_video_csv(v, "case_0008")
    p.write_text("caseId,comment,frame,endFrame,sec,endSec\n0009,Incision,796,1013,13.28,16.9\n")
    assert m.read_phases(p, "case_0009", 59.94, 0.05) == [{"comment": "Incision", "frame": 796, "endFrame": 1013,
                                                           "sec": 13.28, "endSec": 16.9}]
    with pytest.raises(AdapterError, match="differ from frame / fps"):
        m.read_phases(p, "case_0009", 30.0, 0.05)
    p.write_text("caseId,comment,frame,endFrame,sec,endSec\n0009,Incision,20,20,2.0,2.0\n")       # zero length: kept
    assert m.read_phases(p, "case_0009", 10.0, 0.05)[0]["endSec"] == 2.0
    assert m.pick_seconds([(2.0, 2.0, "Incision"), (2.2, 6.0, "Capsulorhexis")], 7.0,
                          {"Incision": 1, "Capsulorhexis": 1}, 0.5, Counter()) == \
        [(3, "Capsulorhexis"), (4, "Capsulorhexis"), (5, "Capsulorhexis")]
    for text, msg in (("caseId,comment,frame,endFrame,sec\n", "header"),
                      ("caseId,comment,frame,endFrame,sec,endSec\n0008,Incision,1,2,0.1,0.2\n", "row of case 0008"),
                      ("caseId,comment,frame,endFrame,sec,endSec\n0009,Incision,5,2,0.5,0.2\n", "reversed interval"),
                      ("caseId,comment,frame,endFrame,sec,endSec\n0009,Incision,-1,2,-0.1,0.2\n", "reversed interval"),
                      ("caseId,comment,frame,endFrame,sec,endSec\n", "no phase rows")):
        p.write_text(text)
        with pytest.raises(AdapterError, match=msg):
            m.read_phases(p, "case_0009", 10.0, 0.05)


@pytest.mark.parametrize("workers", [1, 2])
def test_phase_end_to_end(release, workers):
    raw = release[0]
    entry, args = _entry(release, "phase", workers=workers)
    ctx = Context(entry, raw, raw / "work", args)
    recs = list(m.iter_records(ctx))
    got = {r["relpath"]: r["labels"] for r in recs}
    v = "_downloads/Phase_recognition_dataset/videos"
    assert got == {f"{v}/case_0001.mp4#s00002": ["Incision"], f"{v}/case_0001.mp4#s00005": ["Capsulorhexis"],
                   f"{v}/case_0001.mp4#s00006": ["Capsulorhexis"], f"{v}/case_0001.mp4#s00007": ["Capsulorhexis"],
                   f"{v}/case_0003.mp4#s00002": ["Capsule Polishing"]}     # stride 2; s 0 and s 3 are near a boundary
    assert ctx.stats["skip:phases_past_video_end"] == 1 and ctx.stats["videos"] == 3
    levels = {s: 40 + 20 * s % 200 for s in range(8)}
    for r in recs:
        im = np.asarray(Image.open(r["image"]).convert("RGB"))
        assert r["size"] == [72, 48] and im.shape[:2] == (48, 72)
        corner = float(im[-8:, :8, 1].mean())
        assert min(levels, key=lambda s: abs(levels[s] - corner)) == int(r["relpath"][-5:]), (r["relpath"], corner)
        case = r["relpath"].split("/")[-1][:9]
        assert r["group"] == case and r["official_split"] == "train"
        assert r["split"] == Context({"id": "cataract1k"}, raw, raw, args).assign(case)
        assert Path(r["image"]).parent == raw / "_derived" / "frames" / case
    first = Path(recs[0]["image"]).stat().st_mtime_ns
    assert list(m.iter_records(Context(entry, raw, raw / "work", args))) == recs
    assert Path(recs[0]["image"]).stat().st_mtime_ns == first                  # cached frames are not rewritten


def test_phase_unknown_string_stops_before_decoding(release, tmp_path):
    import shutil
    raw = release[0]
    bad = tmp_path / "raw"
    shutil.copytree(raw / "_downloads", bad / "_downloads")
    _phase_csv(bad / "_downloads/Phase_recognition_dataset/annotations/case_0003/case_0003_annotations_phases.csv",
               "case_0003", [("Capsule Polishing", 0.2, 2.8)])
    man, sha = _write_manifest(tmp_path, bad)
    entry, args = _entry((bad, man, sha), "phase")
    with pytest.raises(AdapterError, match="'Capsule Polishing' x1"):
        list(m.iter_records(Context(entry, bad, bad / "work", args)))
    assert not (bad / "_derived").exists()


def test_phase_guards(release):
    raw = release[0]
    entry, args = _entry(release, "phase")
    for over, msg in (({"phase_cases": ["case_0001", "case_0003"]}, "differ from phase_cases"),
                      ({"phase_stride_s": {"Incision": 1, "Capsulorhexis": 1}}, "classes without a stride"),
                      ({"phase_stride_s": {"Incision": 1, "Capsulorhexis": 1, "Capsule Polishing": 0}}, "whole seconds"),
                      ({"label_values": {**PHASES, "Incision": "incision"}}, "non-natives"),
                      ({"content_filter": {"min_lit": 0.3}}, "content_filter"),
                      ({"max_time_diff_s": 0.0}, None)):
        if msg is None:
            list(m.iter_records(Context(entry, raw, raw / "work", {**args, **over})))   # exact times pass at 0 s
            continue
        with pytest.raises(AdapterError, match=msg):
            list(m.iter_records(Context(entry, raw, raw / "work", {**args, **over})))
    unused = copy.deepcopy(entry)
    unused["labels"] = [{"native": n, **({"use": False} if n == "Capsulorhexis" else {})}
                        for n in ("Incision", "Capsulorhexis", "Capsule Polishing")]
    a2 = {**args, "phase_stride_s": {"Incision": 1, "Capsule Polishing": 2}}
    labs = Counter(r["labels"][0] for r in m.iter_records(Context(unused, raw, raw / "work", a2)))
    assert labs == Counter({"Incision": 1, "Capsule Polishing": 1})


# ---- registry, manifest, fetch_config ---------------------------------------------------------------------------------
HELD_OUT = {"case_4852", "case_5335", "case_5334", "case_4927"}


def test_registry_entries_share_group_namespace_and_fraction():
    s, p = SEG_YAML["adapter_args"], PHASE_YAML["adapter_args"]
    for e in (SEG_YAML, PHASE_YAML):
        assert e["adapter"] == "custom" and e["source"]["download_group"] == "cataract1k"
        assert e["split"]["use"] == ["train"] and e["split"]["group_key"] == "case_id"
        assert e["license"]["tier"] == "A" and e["mmbu_source_risk"] == "possible_source"
    assert s["mode"] == "seg" and p["mode"] == "phase"
    assert s["holdout_namespace"] == p["holdout_namespace"] == "cataract1k"
    assert s["holdout_frac"] == p["holdout_frac"] == 0.05
    assert s["manifest"] == p["manifest"] and s["manifest_sha256"] == p["manifest_sha256"]
    seg, ph = set(s["seg_cases"]), set(p["phase_cases"])
    assert len(seg) == 30 and len(ph) == 56 and len(seg & ph) == 27 and seg - ph == {"case_5180", "case_5299", "case_5325"}
    ctx = Context(SEG_YAML, Path("/x"), Path("/x"), s)
    ns = Context({"id": "cataract1k"}, Path("/x"), Path("/x"), s)
    held = {c for c in seg | ph if ns.assign(c) == "holdout"}
    assert held == HELD_OUT and all(ctx.assign(c) == ns.assign(c) for c in seg | ph)
    assert held & seg == {"case_5335", "case_5334"}
    assert m.check_label_values(s["label_values"], {lab["native"] for lab in SEG_YAML["labels"]})
    assert set(s["label_values"]) == set(CATS) and s["label_values"]["cornea1"] is None and s["label_values"]["pupil1"] is None
    assert {v for v in s["label_values"].values() if v} == {lab["native"] for lab in SEG_YAML["labels"]}
    assert s["paint_order"] == ["Cornea", "Pupil", "Lens"]
    natives = {lab["native"] for lab in PHASE_YAML["labels"]}
    assert set(p["label_values"].values()) == natives == set(p["phase_stride_s"])
    assert len(natives) == 12
    target = {lab["native"]: lab["target"] for lab in SEG_YAML["labels"]}
    assert target["Cornea"] == "iris" and target["Lens"] == "intraocular lens"


def test_committed_manifest():
    a = SEG_YAML["adapter_args"]
    path = Path(m.DATA_ENGINE) / a["manifest"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == a["manifest_sha256"]
    man = json.loads(path.read_text())
    files = man["files"]
    kinds = Counter()
    for rel, f in files.items():
        assert rel.startswith("_downloads/") and len(f["md5"]) == 32 and f["bytes"] > 0 and f["synapse_id"].startswith("syn")
        if rel.endswith(".png"):
            kinds["png"] += 1
        elif rel.endswith("instances.json"):
            kinds["coco"] += 1
        elif rel.endswith(".mp4"):
            kinds["mp4"] += 1
        elif rel.endswith(".csv"):
            kinds["csv"] += 1
    assert kinds == Counter({"png": 2256, "csv": 112, "mp4": 56, "coco": 30}) and len(files) == 2454
    assert sum(f["bytes"] for f in files.values()) == 7013228960
    seg_cases = {r.split("/")[3] for r in files if r.endswith(".png")}
    ph_cases = {r.split("/")[-1][:-4] for r in files if r.endswith(".mp4")}
    assert seg_cases == set(a["seg_cases"]) and ph_cases == set(PHASE_YAML["adapter_args"]["phase_cases"])


def test_fetch_config_rules():
    cfg = _extract_cfg("cataract1k")
    assert cfg["manual_reviewed"] is True
    a = SEG_YAML["adapter_args"]
    files = json.loads((Path(m.DATA_ENGINE) / a["manifest"]).read_text())["files"]
    for rel in files:                                    # every placed file passes the rules
        assert not _excluded(rel[len("_downloads/"):], cfg["exclude"]), rel
    for n in ("Cataract_1K_videos/case_0001.mp4", "Segmentation_dataset/videos/case_5013.mp4", "Lens_irregularity/x.mp4",
              "Pupil_reaction/case_1.mp4", "Segmentation_Annotations/Coco-Annotations/.DS_Store",
              "Phase_recognition_dataset/manifest.csv", "Segmentation_Annotations/synapse_metadata_manifest.tsv",
              "__MACOSX/x", "Segmentation_videos/x.mp4", "test/x.png"):
        assert _excluded(n, cfg["exclude"]), n


# ---- overlap check (data_engine.adapters.custom.cataract1k_overlap) ----------------------------------------------------
def _bits(seed):
    return np.random.default_rng(seed).random(1023) > 0.5


def _near(bits, flips, seed):
    out = bits.copy()
    idx = np.random.default_rng(seed).choice(len(bits), flips, replace=False)
    out[idx] = ~out[idx]
    return out


def _fr(entry, case, split):
    return {"entry": f"cataract1k_{entry}", "case": case, "split": split}


def test_overlap_check_counts_same_case_pairs_only():
    base = _bits(1)
    frames = {"cataract1k_seg|a": _fr("seg", "case_0001", "train"), "cataract1k_phase|b": _fr("phase", "case_0001", "train"),
              "cataract1k_phase|c": _fr("phase", "case_0002", "holdout")}
    bits = {"cataract1k_seg|a": base, "cataract1k_phase|b": _near(base, 20, 2), "cataract1k_phase|c": _bits(3)}
    rep = ov.evaluate(frames, bits, {"insegcat_1": {"insegcat_1|x": _bits(4)}})
    assert rep["ok"] and rep["same_case_pairs"] == {"phase-seg": 1} and rep["other_case_pairs"] == []
    assert rep["siblings"]["insegcat_1"]["pairs_within_long_t"] == 0 and rep["holdout_cases"] == ["case_0002"]
    assert rep["nearest_other_case_distance"]["cataract1k_seg"]["min"] > 0.3


@pytest.mark.parametrize("other_split", ["train", "holdout"])
def test_overlap_check_fails_on_a_frame_of_another_case(other_split):
    """A phase frame matching a segmentation frame (or a phase frame) of ANOTHER case fails the check whatever the
    sides: both entries hash their cases under one namespace, so such a pair is one surgery under two case ids."""
    base = _bits(1)
    for kind in ("seg", "phase"):
        frames = {f"cataract1k_{kind}|a": _fr(kind, "case_0001", "train"),
                  "cataract1k_phase|b": _fr("phase", "case_0002", other_split)}
        bits = {f"cataract1k_{kind}|a": base, "cataract1k_phase|b": _near(base, 20, 2)}
        rep = ov.evaluate(frames, bits, {})
        assert not rep["ok"]
        assert [(p["pair"], sorted(p["cases"])) for p in rep["other_case_pairs"]] == \
            [("-".join(sorted((kind, "phase"))), ["case_0001", "case_0002"])]
        assert len(rep["straddling"]) == (other_split == "holdout")


def test_overlap_check_fails_on_a_sibling_pair():
    base = _bits(1)
    frames = {"cataract1k_phase|b": _fr("phase", "case_0002", "train")}
    rep = ov.evaluate(frames, {"cataract1k_phase|b": base},
                      {"cataracts_step": {"cataracts_step|x": _near(base, 30, 5), "cataracts_step|y": _bits(6)}})
    assert not rep["ok"] and rep["other_case_pairs"] == []
    assert rep["siblings"]["cataracts_step"]["pairs_within_long_t"] == 1
    assert rep["siblings"]["cataracts_step"]["pairs"][0]["b"] == "cataracts_step|x"
    with pytest.raises(ValueError, match="max_dist"):
        ov.evaluate(frames, {"cataract1k_phase|b": base}, {}, max_dist=0.3)       # never looser than LONG_T


def test_overlap_check_main_exit_code(tmp_path, monkeypatch):
    """End to end on synthetic images: a copy of a segmentation frame among another case's phase frames -> exit 1; the
    same copy in its own case -> exit 0."""
    root = tmp_path / "compact" / "insegcat_1"
    _frame(root / "images" / "x.png", 99)
    (root / "records.jsonl").write_text(json.dumps({"relpath": "x.png", "image": "images/x.png"}) + "\n")
    monkeypatch.setenv("MMBU_COMPACT_ROOT", str(tmp_path / "compact"))
    seg, other = tmp_path / "s" / "a.png", tmp_path / "s" / "b.png"
    _frame(seg, 1)
    _frame(other, 2)
    for phase_case, want in (("case_0002", 1), ("case_0001", 0)):
        recs = {"cataract1k_seg": [{"relpath": "a", "image": str(seg), "group": "case_0001", "split": "train"}],
                "cataract1k_phase": [{"relpath": "p", "image": str(seg), "group": phase_case, "split": "train"},
                                     {"relpath": "q", "image": str(other), "group": "case_0003", "split": "holdout"}]}
        monkeypatch.setattr(ov, "_records", lambda eid, entries: recs[eid])
        out = tmp_path / f"report_{phase_case}.json"
        rc = ov.main(["--out", str(out), "--cache-dir", str(tmp_path / "lh"), "--workers", "1", "--siblings", "insegcat_1"])
        rep = json.loads(out.read_text())
        assert rc == want and rep["ok"] == (want == 0)
        assert len(rep["other_case_pairs"]) == want and rep["siblings"]["insegcat_1"]["images"] == 1


def test_overlap_check_registry_wiring():
    from data_engine.registry.ledger import load_entries
    entries = load_entries()
    assert set(ov.ENTRIES) == {"cataract1k_seg", "cataract1k_phase"} and set(ov.SIBLINGS) <= set(entries)
    for e in (SEG_YAML, PHASE_YAML):
        text = e["adapter_args"]["overlap_check"]
        assert "uv run python -m data_engine.adapters.custom.cataract1k_overlap" in text
        assert not re.search(r"scratch/\S*\.py", text)                   # the check is committed code, not a scratch script


# ---- real data (skipped when the placed files or the caches are not on this machine) -----------------------------------
RAW = Path("/home/prachh/work/mmbu/raw/cataract1k")
PLACED = (RAW / "_downloads").is_dir() and not (RAW / "RAW_RELEASED").exists()


@pytest.mark.skipif(not PLACED, reason="Cataract-1K files not placed (or raw released)")
def test_real_placement_matches_manifest():
    a = SEG_YAML["adapter_args"]
    files = json.loads((Path(m.DATA_ENGINE) / a["manifest"]).read_text())["files"]
    on_disk = {p.relative_to(RAW).as_posix() for p in (RAW / "_downloads").rglob("*")
               if p.is_file() and not any(part.startswith(".") for part in p.relative_to(RAW).parts)}
    assert on_disk == set(files)        # exactly the verified files (hidden bookkeeping such as --local's index aside)
    assert all((RAW / rel).stat().st_size == f["bytes"] for rel, f in files.items())


@pytest.mark.skipif(not PLACED, reason="Cataract-1K files not placed (or raw released)")
def test_real_phase_tables():
    a = PHASE_YAML["adapter_args"]
    root = RAW / "_downloads" / "Phase_recognition_dataset" / "annotations"
    counts = Counter()
    for case in a["phase_cases"]:
        fps = m.read_video_csv(root / case / f"{case}_video.csv", case)["fps"]
        counts.update(r["comment"] for r in m.read_phases(root / case / f"{case}_annotations_phases.csv", case, fps,
                                                          a["max_time_diff_s"]))
    m.check_strings(counts, a["label_values"])
    assert sum(counts.values()) == 931 and len(counts) == 12


def _cache(eid):
    from data_engine.adapters.core import compact_root
    return compact_root() / eid / "records.jsonl"


@pytest.mark.skipif(not _cache("cataract1k_seg").exists(), reason="no cataract1k_seg cache yet (after the ledger stamp)")
def test_real_seg_cache_matches_expected_counts():
    exp = SEG_YAML["adapter_args"]["expected_counts"]
    recs = [json.loads(x) for x in _cache("cataract1k_seg").read_text().splitlines()]
    assert dict(Counter(r["split"] for r in recs)) == exp["records"]
    assert {s: len({r["group"] for r in recs if r["split"] == s}) for s in exp["groups"]} == exp["groups"]
    held = {r["group"] for r in recs if r["split"] == "holdout"}
    assert held == HELD_OUT & set(SEG_YAML["adapter_args"]["seg_cases"])
    boxes = Counter((lab, r["split"]) for r in recs for lab in r["box_labels"])
    assert sum(boxes.values()) == exp["boxes"]
    for cls, sides in exp.items():
        if cls not in ("records", "groups", "boxes"):
            assert {s: boxes[(cls, s)] for s in sides} == sides, cls
    assert all(sorted(r["mask_labels"]) == sorted(set(r["box_labels"])) for r in recs)   # every kept object has its region


def test_verified_counts_within_expected_counts():
    a = PHASE_YAML["adapter_args"]
    exp, ver = a["expected_counts"], a["verified_counts"]
    assert set(ver) == set(exp) and ver["groups"] == exp["groups"]
    for phase, sides in exp.items():
        for s, n in sides.items():
            assert 0 <= ver[phase][s] <= n, (phase, s)               # the content filter only drops frames
    assert a["content_filter"] == {"min_lit": 0.2, "min_edge": 5.0}  # calibrated on the release (adapter_args.content_review)


@pytest.mark.skipif(not _cache("cataract1k_phase").exists(), reason="no cataract1k_phase cache yet (after the ledger stamp)")
def test_real_phase_cache_matches_verified_counts():
    ver = PHASE_YAML["adapter_args"]["verified_counts"]
    recs = [json.loads(x) for x in _cache("cataract1k_phase").read_text().splitlines()]
    assert dict(Counter(r["split"] for r in recs)) == ver["records"]
    assert {s: len({r["group"] for r in recs if r["split"] == s}) for s in ver["groups"]} == ver["groups"]
    got = Counter((r["labels"][0], r["split"]) for r in recs)
    for phase, sides in ver.items():
        if phase not in ("records", "groups"):
            assert {s: got[(phase, s)] for s in sides} == sides, phase
    assert {r["group"] for r in recs if r["split"] == "holdout"} == HELD_OUT
    assert {r["size"][0] for r in recs} == {512} and {r["size"][1] for r in recs} == {384}
