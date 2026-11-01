import threading
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom import sar_rarp50 as m

ACTIONS = {0: "Other", 1: "Picking-up the needle", 2: "Positioning the needle tip"}


def test_parse_folder_and_split():
    assert m.parse_folder("video_04") == (4, None)
    assert m.parse_folder("video_11_2") == (11, 2)
    for bad in ("video_4", "video_11_3", "video_11_", "_derived", "video_04.zip", "xvideo_04"):
        assert m.parse_folder(bad) is None
    assert m.operation_id(4) == "video_04"
    assert m.folder_split(40, 40) == "train"
    assert m.folder_split(41, 40) == "test" and m.folder_split(0, 40) == "test"


def test_whole_second_strides_cover_every_class():
    natives = ["Other", "Tying a knot"]
    assert m.whole_second_strides({"Other": 3, "Tying a knot": 1}, natives, "s") == {"Other": 3, "Tying a knot": 1}
    for bad in ({"Other": 3}, {"Other": 3, "Tying a knot": 1, "Cutting": 1}, {"Other": 0, "Tying a knot": 1},
                {"Other": 1.5, "Tying a knot": 1}, {"Other": True, "Tying a knot": 1}, None):
        with pytest.raises(AdapterError):
            m.whole_second_strides(bad, natives, "s")


def test_read_action_files(tmp_path):
    d = tmp_path / "action_discrete.txt"
    d.write_text("000000000,0\n000000006,0\n000000012,1\n")
    assert m.read_discrete(d) == [(0, 0), (6, 0), (12, 1)]
    d.write_text("000000000,0\n000000012,1\n")
    with pytest.raises(AdapterError, match="expected 6"):
        m.read_discrete(d)
    c = tmp_path / "action_continuous.txt"
    c.write_text("00000,00009,0\n00010,00030,1")
    segs = m.read_continuous(c)
    assert segs == [(0, 9, 0), (10, 30, 1)]
    assert [m.segment_id(segs, f) for f in (0, 9, 10, 30, 31)] == [0, 0, 1, 1, None]
    c.write_text("00000,00009,0\n00011,00030,1\n")
    with pytest.raises(AdapterError, match="does not continue"):
        m.read_continuous(c)


def test_action_runs_group_consecutive_ids():
    rows = [(0, 0), (6, 0), (12, 1), (18, 0)]
    assert m.action_runs(rows) == [(0, 6, 0, [0, 6]), (12, 12, 1, [12]), (18, 18, 0, [18])]


def test_pick_action_frames_strides_margin_and_unknown_ids():
    # 10 Hz rows: Other for frames 0-354, Picking-up 360-714, id 9 (unknown) 720-774, Other 780-1194 (last run)
    rows = [(f, 0) for f in range(0, 360, 6)] + [(f, 1) for f in range(360, 720, 6)] + \
        [(f, 9) for f in range(720, 780, 6)] + [(f, 0) for f in range(780, 1200, 6)]
    st = Counter()
    picks = m.pick_action_frames(rows, ACTIONS, {"Other": 2, "Picking-up the needle": 1}, 30, st)
    # Other, stride 2 s (frames divisible by 120): 0, 120 and 240 (the video start is no boundary; 240 is 114 frames
    # before its run's last row); 840, 960 and 1080 in the last run (840 is 60 frames after its start, the video end is
    # no boundary). Picking-up, stride 1 s: 360 is its run's first row (an action change) -> skipped; 420-660 kept.
    assert picks == [(0, 0, "Other"), (120, 0, "Other"), (240, 0, "Other"),
                     (420, 1, "Picking-up the needle"), (480, 1, "Picking-up the needle"),
                     (540, 1, "Picking-up the needle"), (600, 1, "Picking-up the needle"),
                     (660, 1, "Picking-up the needle"), (840, 0, "Other"), (960, 0, "Other"), (1080, 0, "Other")]
    assert st["skip:near_action_boundary"] == 1 and st["unknown_label:9"] == 10


def test_pick_action_frames_margin_applies_to_run_end():
    rows = [(f, 0) for f in range(0, 384, 6)] + [(f, 1) for f in range(384, 600, 6)]
    st = Counter()
    picks = m.pick_action_frames(rows, ACTIONS, {"Other": 1, "Picking-up the needle": 1}, 30, st)
    # Other's last row is 378 (the action changes at 384): frame 360 is 18 frames before it -> skipped; 420 is 36
    # frames after Picking-up starts -> kept
    assert [f for f, _, _ in picks] == [0, 60, 120, 180, 240, 300, 420, 480, 540]
    assert st["skip:near_action_boundary"] == 1


def _png(path, arr):
    Image.fromarray(arr).save(path)
    return path


def test_read_label_map_modes(tmp_path):
    lm = np.zeros((4, 6), np.uint8)
    lm[1, 2] = 5
    assert np.array_equal(m.read_label_map(_png(tmp_path / "l.png", lm)), lm)
    rgb = np.repeat(lm[..., None], 3, axis=2)
    assert np.array_equal(m.read_label_map(_png(tmp_path / "rgb.png", rgb)), lm)
    rgb2 = rgb.copy()
    rgb2[0, 0, 1] = 7
    assert m.read_label_map(_png(tmp_path / "bad.png", rgb2)) is None


def test_present_classes_and_stride_keeps():
    counts = np.bincount(np.array([0] * 10 + [1] * 5 + [3] * 2 + [9] * 6), minlength=256)
    values = {1: "Tool clasper", 3: "Tool shaft", 9: "Catheter"}
    assert m.present_classes(counts, values, 5) == [1, 9]
    strides = {"Tool clasper": 3, "Catheter": 1}
    assert m.stride_keeps(4, ["Tool clasper"], strides) is False
    assert m.stride_keeps(4, ["Tool clasper", "Catheter"], strides) is True
    assert m.stride_keeps(6, ["Tool clasper"], strides) is True


def test_largest_component_eight_connected_and_box_purity():
    lm = np.zeros((10, 12), np.uint8)
    lm[1, 1] = lm[2, 2] = lm[3, 3] = 4          # one diagonal (8-connected) component of 3 px
    lm[6:8, 6:11] = 4                            # a 2 x 5 block ...
    lm[6, 9:11] = 3                              # ... of which 2 px belong to another class: 8 px of class 4 remain
    area, box = m.largest_component(lm, 4)
    assert (area, box) == (8, (6, 6, 5, 2))
    assert m.box_purity(lm, 4, box) == pytest.approx(8 / 10)
    assert m.largest_component(lm, 7) == (0, (0, 0, 0, 0))
    diag = np.eye(4, dtype=np.uint8) * 2
    assert m.largest_component(diag, 2) == (4, (0, 0, 4, 4))
    assert m.box_purity(np.zeros((3, 3), np.uint8), 1, (0, 0, 3, 3)) == 0.0


def test_same_label_map(tmp_path):
    lm = np.arange(12, dtype=np.uint8).reshape(3, 4)
    p = _png(tmp_path / "m.png", lm)
    assert m.same_label_map(p, lm)
    other = lm.copy()
    other[0, 0] = 9
    assert not m.same_label_map(p, other)
    assert not m.same_label_map(p, lm[:2])
    assert not m.same_label_map(tmp_path / "missing.png", lm)


def _field(h=240, w=320, seed=0):
    """Reddish tissue with an 8 px checkerboard texture plus noise (an in-body view)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    checker = np.where((yy // 8 + xx // 8) % 2 == 0, 40, -40)
    a = np.zeros((h, w, 3), np.uint8)
    a[..., 0] = np.clip(170 + checker + rng.integers(-10, 10, (h, w)), 0, 255)
    a[..., 1] = 50 + rng.integers(-10, 10, (h, w))
    a[..., 2] = 45 + rng.integers(-10, 10, (h, w))
    return a


def test_image_test_drops_drapes_and_blank_frames(tmp_path):
    cfg = {"min_red": 0.5, "max_blue": 0.1, "min_edge": 3.0}
    field = m.frame_content(_png(tmp_path / "field.png", _field()))
    assert field["red"] > 0.9 and field["blue"] == 0.0 and field["edge"] > 3.0 and not m.fails_image_test(field, cfg)
    drape = _field()[..., ::-1].copy()                                       # blue drape with the same texture
    meas = m.frame_content(_png(tmp_path / "drape.png", drape))
    assert meas["blue"] > 0.9 and m.fails_image_test(meas, cfg)
    flat = np.full((240, 320, 3), (170, 50, 45), np.uint8)                  # red but featureless (covered lens)
    meas = m.frame_content(_png(tmp_path / "flat.png", flat))
    assert meas["red"] > 0.9 and meas["edge"] == 0.0 and m.fails_image_test(meas, cfg)
    dark = np.zeros((240, 320, 3), np.uint8)
    assert m.fails_image_test(m.frame_content(_png(tmp_path / "dark.png", dark)), cfg)


def test_annotated(tmp_path):
    lm = np.zeros((20, 20), np.uint8)
    assert not m.annotated(_png(tmp_path / "bg.png", lm), 4)
    lm[0:2, 0:2] = 3
    assert m.annotated(_png(tmp_path / "a.png", lm), 4)
    assert not m.annotated(_png(tmp_path / "a2.png", lm), 5)
    assert not m.annotated(tmp_path / "missing.png", 1)


def test_registry_groups_join_split_operations():
    import yaml
    from data_engine.registry.ledger import DATASETS
    entries = {eid: yaml.safe_load((DATASETS / f"{eid}.yaml").read_text())
               for eid in ("sar_rarp50_actions", "sar_rarp50_instrumentation")}
    holdout = Context(entries["sar_rarp50_actions"], Path("/x"), Path("/x"), {}).assign
    for eid in ("sar_rarp50_actions", "sar_rarp50_instrumentation"):
        e = entries[eid]
        a = e["adapter_args"]
        ctx = Context(e, Path("/x"), Path("/x"), a)
        assert ctx.group("video_11_2/video_left.avi#f000060") == "video_11"
        assert ctx.group("video_11_1/video_left.avi#f000060") == "video_11"
        assert ctx.group("video_04/video_left.avi#f000000") == "video_04"
        assert all(ctx.assign(f"video_{op:02d}") == holdout(f"video_{op:02d}") for op in range(1, 41))
        values = a["label_values"] if eid.endswith("actions") else a["mask_values"]
        assert set(values.values()) == {lab["native"] for lab in e["labels"]}
        assert a["max_operation"] == 40 and a["workers"] <= m.MAX_WORKERS


# ---- end to end on a synthetic two-part operation -----------------------------------------------------------------
W, H, N = 64, 48, 200            # 200 frames at 60 fps: masks at frames 0, 60, 120 and 180


def _video(path, n=N, make=None):
    import av
    with av.open(str(path), "w") as c:
        s = c.add_stream("mpeg4", rate=60)
        s.width, s.height, s.pix_fmt = W, H, "yuv420p"
        for i in range(n):
            frame = av.VideoFrame.from_ndarray(make(i) if make else _field(H, W, seed=i), format="rgb24")
            frame.pts, frame.time_base = i, Fraction(1, 60)
            for pkt in s.encode(frame):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)


def _level(i):
    """Grey level of synthetic frame i: neighbouring frames differ by >= 37 levels."""
    return 40 + (i * 37) % 176


def test_extract_frames_writes_the_frame_of_each_index(tmp_path):
    video = tmp_path / "video_left.avi"
    _video(video, make=lambda i: np.full((H, W, 3), _level(i), np.uint8))
    wanted = {f: tmp_path / "out" / f"f{f:06d}.jpg" for f in (0, 60, 61, 120, 180, 199, 250)}   # 250: past the end
    st = Counter()
    m.extract_frames(video, wanted, 95, 1, st)
    assert st["frames_written"] == 6 and st["frames_not_decoded"] == 1 and not wanted[250].exists()
    for f in (0, 60, 61, 120, 180, 199):
        mean = float(np.asarray(Image.open(wanted[f]).convert("L"), dtype=np.float32).mean())
        assert abs(mean - _level(f)) < 8, (f, mean)                  # the frame of index f, not a neighbour
    before = wanted[60].stat().st_mtime_ns
    m.extract_frames(video, {60: wanted[60]}, 95, 1, st)              # existing JPEGs are not rewritten
    assert wanted[60].stat().st_mtime_ns == before and st["frames_written"] == 6


def _folder(root, name, actions):
    d = root / name
    (d / "segmentation").mkdir(parents=True)
    _video(d / "video_left.avi")
    (d / "action_discrete.txt").write_text("".join(f"{f:09d},{actions(f)}\n" for f in range(0, N, 6)))
    segs, start = [], 0
    for f in range(N):
        if f == N - 1 or actions(f + 1) != actions(f):
            segs.append(f"{start:05d},{f:05d},{actions(f)}")
            start = f + 1
    (d / "action_continuous.txt").write_text("\n".join(segs))
    for f in range(0, N, 60):
        lm = np.zeros((H, W), np.uint8)
        if f != 120:                      # second 2 is all background
            lm[10:30, 5:25] = 3           # shaft, 400 px
            lm[12:14, 40:42] = 4          # needle, 4 px (below min_area)
        Image.fromarray(np.repeat(lm[..., None], 3, axis=2)).save(d / "segmentation" / f"{f:09d}.png")
    return d


def _entry(mode, workers=1):
    if mode == "actions":
        labels = [{"native": n} for n in ACTIONS.values()]
        args = {"mode": "actions", "label_values": {str(k): v for k, v in ACTIONS.items()},
                "action_stride_s": {v: 1 for v in ACTIONS.values()}, "boundary_margin_s": 0.0,
                "content_filter": {"annotated_min_px": 100, "min_red": 0.5, "max_blue": 0.1, "min_edge": 3.0}}
    else:
        labels = [{"native": "Tool shaft"}, {"native": "Suturing needle"}]
        args = {"mode": "instrumentation", "mask_values": {"3": "Tool shaft", "4": "Suturing needle"},
                "class_stride_s": {"Tool shaft": 1, "Suturing needle": 1}, "min_area": 100, "box_min_area": 100}
    args.update(group_from=r"re:^(?P<g>video_\d{2})(?:_[12])?/", max_operation=40, workers=workers, decode_threads=1)
    return {"id": f"sar_rarp50_{mode}", "labels": labels, "split": {"use": ["train", "val"]},
            "source": {"download_group": "sar_rarp50"}, "adapter_args": args}, args


@pytest.fixture(scope="module")
def fake_raw(tmp_path_factory):
    root = tmp_path_factory.mktemp("sar_raw")
    _folder(root, "video_07_1", lambda f: 0 if f < 66 else 1)
    _folder(root, "video_07_2", lambda f: 2)
    (root / "video_41").mkdir()               # an official test operation: never opened (it is even empty)
    (root / "notes").mkdir()
    return root


@pytest.mark.parametrize("mode", ["actions", "instrumentation"])
def test_iter_records_end_to_end(fake_raw, mode):
    entry, args = _entry(mode)
    ctx = Context(entry, fake_raw, fake_raw / "work", args)
    recs = list(m.iter_records(ctx))
    assert ctx.stats["skipped_split:test"] == 1 and ctx.stats["folders"] == 2
    assert "skip:folder_missing_files" not in ctx.stats and ctx.stats["frames_not_decoded"] == 0
    assert {r["group"] for r in recs} == {"video_07"} and {r["official_split"] for r in recs} == {"train"}
    assert len({r["split"] for r in recs}) == 1                  # both parts of the operation on one side
    for r in recs:
        assert r["size"] == [W, H] and Image.open(r["image"]).size == (W, H)
        assert "/_derived/frames/" in r["image"]
    rel = {r["relpath"]: r for r in recs}
    if mode == "actions":
        # part 1 is Other up to frame 65 and Picking-up from frame 66; part 2 is Positioning throughout
        assert {k: v["labels"] for k, v in rel.items()} == {
            "video_07_1/video_left.avi#f000000": ["Other"], "video_07_1/video_left.avi#f000060": ["Other"],
            "video_07_1/video_left.avi#f000120": ["Picking-up the needle"],
            "video_07_1/video_left.avi#f000180": ["Picking-up the needle"],
            "video_07_2/video_left.avi#f000000": ["Positioning the needle tip"],
            "video_07_2/video_left.avi#f000060": ["Positioning the needle tip"],
            "video_07_2/video_left.avi#f000120": ["Positioning the needle tip"],
            "video_07_2/video_left.avi#f000180": ["Positioning the needle tip"]}
        assert ctx.stats["image_test_frames"] == 2              # the all-background second 2 of both parts, kept
    else:
        assert sorted(rel) == [f"video_07_{p}/video_left.avi#f{f:06d}" for p in (1, 2) for f in (0, 60, 180)]
        r = rel["video_07_1/video_left.avi#f000060"]
        assert r["mask_labels"] == ["Tool shaft"] == r["labels"] and r["mask_values"] == {"3": "Tool shaft"}
        assert r["boxes"] == [[5.0, 10.0, 20.0, 20.0]] and r["box_labels"] == ["Tool shaft"] and r["count"] is None
        assert set(np.unique(np.asarray(Image.open(r["mask"])))) == {0, 3}    # the 4 px needle is set to background
        assert r["mask_source"] == "video_07_1/segmentation/000000060.png"
        assert ctx.stats["skip:empty_mask"] == 2 and ctx.stats["below_min_area:Suturing needle"] == 6


# Importing numpy / scipy starts ~126 native OpenBLAS threads (fork-safe through their atfork handlers), which CPython
# counts when it warns about fork(); mp_context() switches to forkserver only for Python-level threads.
@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
def test_iter_records_pool_matches_serial_and_refreshes_stale_masks(fake_raw):
    entry, args = _entry("instrumentation")
    serial = list(m.iter_records(Context(entry, fake_raw, fake_raw / "work", args)))
    stale = Path(serial[0]["mask"])
    Image.fromarray(np.full((H, W), 9, np.uint8)).save(stale)                 # a cached map that no longer matches
    entry2, args2 = _entry("instrumentation", workers=2)
    assert m.mp_context().get_start_method() == "fork"                       # only the test's own thread runs
    ctx = Context(entry2, fake_raw, fake_raw / "work", args2)
    pooled = list(m.iter_records(ctx))
    assert pooled == serial and ctx.stats["masks_written"] == 1
    assert set(np.unique(np.asarray(Image.open(stale)))) == {0, 3}
    stop = threading.Event()                                                   # another thread runs: forkserver
    t = threading.Thread(target=stop.wait)
    t.start()
    try:
        assert m.mp_context().get_start_method() == "forkserver"
        assert list(m.iter_records(Context(entry2, fake_raw, fake_raw / "work", args2))) == serial
    finally:
        stop.set()
        t.join()


def test_iter_records_rejects_unknown_mode_and_labels(fake_raw):
    entry, args = _entry("actions")
    with pytest.raises(AdapterError, match="unknown mode"):
        list(m.iter_records(Context(entry, fake_raw, fake_raw, {**args, "mode": "phase"})))
    bad = {**args, "label_values": {**args["label_values"], "3": "Pushing"}}
    with pytest.raises(AdapterError, match="registry natives"):
        list(m.iter_records(Context(entry, fake_raw, fake_raw, bad)))
    entry_i, args_i = _entry("instrumentation")
    with pytest.raises(AdapterError, match="background"):
        list(m.iter_records(Context(entry_i, fake_raw, fake_raw, {**args_i, "mask_values": {"0": "Tool shaft"}})))
