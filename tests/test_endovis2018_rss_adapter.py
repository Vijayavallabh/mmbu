"""EndoVis 2018 Robotic Scene Segmentation adapter (registry endovis2018_rss) on a synthetic release: class map from the
labels.json union, repairs, guards that never open test-range, excluded or held material (whole held sequences and held
frame ranges of a sequence that is read), min-area and box-purity rules, recording-session groups keyed by the camera
calibration (the EndoVis 2017 key; the format without Camera-0-Alpha of seq_9-13, 15 and 16), holdout_frac 0,
and the worker pool. The registry entry is checked against the adapter (sessions cover every training sequence, the 199
presumed KBD test frames, the 668 held frames, holdout 0). Real-data tests (skipped when the release or the cache is not
on disk) check every sequence's calibration file against its session and its format, the sessions shared with the
EndoVis 2017 releases, and the compact cache against verified_counts (no excluded or held frame in it)."""
import hashlib
import json
import threading
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, compact_config_hash, compact_root
from data_engine.adapters.custom import endovis2018_rss as m
from data_engine.download import raw_dir
from data_engine.registry.ledger import DATASETS

W, H = 64, 48
BG, SHAFT, KIDNEY, THREAD, PROBE = (0, 0, 0), (0, 255, 0), (255, 55, 0), (187, 155, 25), (12, 255, 141)
CLASSES_A = [{"name": "background-tissue", "color": list(BG), "classid": 0},       # like release 1: no probe class
             {"name": "instrument-shaft", "color": list(SHAFT), "classid": 1},
             {"name": "kidney-parenchyma", "color": list(KIDNEY), "classid": 4},
             {"name": "thread", "color": list(THREAD), "classid": 6}]
CLASSES_B = CLASSES_A + [{"name": "ultrasound-probe", "color": list(PROBE), "classid": 11}]
NAMES = {1: "instrument-shaft", 4: "kidney-parenchyma", 6: "thread", 11: "ultrasound-probe"}
ENTRY = yaml.safe_load((DATASETS / "endovis2018_rss.yaml").read_text())
KEY_C = "c" * 32                    # the session of seq_5 (not on disk) and seq_6 (held): never checked against a file


def _box(y0, y1, x0, x1, w=W, h=H):
    a = np.zeros((h, w), bool)
    a[y0:y1, x0:x1] = True
    return a


def _label(path: Path, regions, w=W, h=H) -> Path:
    """RGBA label image (alpha 255, as the release ships them); later regions paint over earlier ones."""
    rgb = np.zeros((h, w, 3), np.uint8)
    for colour, mask in regions:
        rgb[mask] = colour
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.dstack([rgb, np.full((h, w), 255, np.uint8)]), "RGBA").save(path)
    return path


def _frame(path: Path, seed: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.random.default_rng(seed).integers(0, 255, (H, W, 3), dtype=np.uint8)).save(path)
    return path


def _garbage(path: Path) -> None:
    """Not an image: any attempt to open it fails, so a test passes only if the adapter never reads it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"never read")


def _seq(folder: Path, frames: dict) -> None:
    s = int(folder.name.split("_")[1])
    for f, regions in frames.items():
        _label(folder / "labels" / f"frame{f:03d}.png", regions)
        _frame(folder / "left_frames" / f"frame{f:03d}.png", seed=1000 * s + f)


def _cal_text(fx: float, alpha: bool = True, crlf: bool = False, trailer: bool = False) -> str:
    """A camera_calibration.txt as the releases write it: 12 'Key: values  // comment' lines (seq_1-7 of releases 1 and 2
    and seq_14 of release 4: all eight 12-line files have CRLF line ends), or 11 lines without the Camera-0-Alpha line
    and with LF line ends (seq_9-12 of release 3; seq_13, 15 and 16 of release 4 add a sensor record between blank
    lines)."""
    lines = ["Width: 1280                // width of the images in pixels",
             "Height: 1024               // height of the images in pixels",
             f"Camera-0-F: {fx:.2f} {fx - 0.16:.2f}     // left camera x,y focal dist in pixels",
             "Camera-0-C: 580.02 506.79       // left camera x,y center in pixels",
             "Camera-0-Alpha: 0.00000         // left camera skew",
             "Camera-0-K: -0.00069 0.00195 0.00018 0.00000 0.00000      // left camera radial distortion",
             f"Camera-1-F: {fx - 0.78:.2f} {fx - 0.99:.2f}", "Camera-1-C: 680.91 505.81", "Camera-1-Alpha: 0.00000",
             "Camera-1-K: -0.00085 0.00245 0.00004 0.00000 0.00000",
             "Extrinsic-Omega: -0.0002 -0.0011 -0.0000     // left to right camera rotation",
             "Extrinsic-T: -4.3499 0.0333 -0.0369          // left to right camera position"]
    if not alpha:
        lines = [ln for ln in lines if not ln.startswith("Camera-0-Alpha")]
    if trailer:
        lines += ["", "{'Header': {'timestamp': 1531274945043147, 'entry_size': 166}, 'Entry': {'focus': 1}}", ""]
    return ("\r\n" if crlf else "\n").join(lines)


def _cal(folder: Path, text: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "camera_calibration.txt").write_bytes(text.encode())
    return folder / "camera_calibration.txt"


KIDNEY_LOW = _box(24, 48, 0, 64)                                       # 1,536 px
L_THREAD = _box(0, 48, 60, 62) | _box(46, 48, 0, 62)                   # 216 px, its box is the whole left of the frame


@pytest.fixture()
def fake_raw(tmp_path):
    raw = tmp_path / "raw"
    a, b, c = raw / "rel_a", raw / "rel_b", raw / "rel_c"
    for d, classes in ((a, CLASSES_A), (b, CLASSES_B)):
        d.mkdir(parents=True)
        (d / "labels.json").write_text(json.dumps(classes))
    _seq(a / "seq_1", {0: [(KIDNEY, KIDNEY_LOW), (SHAFT, _box(0, 12, 0, 32)), (THREAD, _box(0, 5, 50, 55))],
                       1: [(KIDNEY, KIDNEY_LOW)],                     # repaired: the repair adds a shaft
                       2: [(KIDNEY, KIDNEY_LOW), (THREAD, L_THREAD)],
                       3: []})                                         # all background
    for f in (4, 5, 149):          # two excluded frames and a frame number only a test sequence has: never opened
        _garbage(a / "seq_1" / "labels" / f"frame{f:03d}.png")
        _garbage(a / "seq_1" / "left_frames" / f"frame{f:03d}.png")
    _garbage(a / "seq_1" / "right_frames" / "frame000.png")              # unlabelled stereo partner: never listed
    _seq(a / "seq_2", {0: [(SHAFT, _box(0, 10, 0, 20)), (SHAFT, _box(30, 40, 40, 52))],
                       1: [(KIDNEY, KIDNEY_LOW), ((1, 2, 3), _box(0, 10, 0, 10))]})   # a colour outside labels.json
    _label(a / "seq_2" / "labels" / "frame002.png", [(KIDNEY, _box(0, 12, 0, 32, 32, 24))], 32, 24)
    _frame(a / "seq_2" / "left_frames" / "frame002.png", seed=7)         # label image smaller than the frame
    _label(a / "seq_2" / "labels" / "frame003.png", [(KIDNEY, KIDNEY_LOW)])   # no left frame
    (a / "notes").mkdir()
    (a / "README.txt").write_text("not a folder")
    _garbage(a / "seq_8" / "labels" / "frame000.png")                    # not a listed sequence: never read
    _seq(b / "seq_3", {0: [(PROBE, _box(10, 30, 10, 30))]})
    _seq(c / "seq_4", {0: [(KIDNEY, _box(0, 24, 0, 64))]})               # release without labels.json
    for f in (0, 1, 200):          # a held sequence (and a test-range frame number in it): never opened
        _garbage(c / "seq_6" / "labels" / f"frame{f:03d}.png")
        _garbage(c / "seq_6" / "left_frames" / f"frame{f:03d}.png")
    _garbage(c / "seq_6" / "camera_calibration.txt")                     # held: not even its calibration is read
    _cal(a / "seq_1", _cal_text(1084.21))                                # session A: seq_1 and seq_2 (CRLF copy)
    _cal(a / "seq_2", _cal_text(1084.21, crlf=True))
    _cal(b / "seq_3", _cal_text(1051.67, alpha=False))                   # session B: no Camera-0-Alpha line (seq_9-13, 15, 16)
    _cal(c / "seq_4", _cal_text(1051.67, alpha=False, trailer=True))
    _garbage(raw / "test_release" / "seq_1" / "labels" / "frame000.png")  # not a listed release: never read
    _label(raw / "repairs" / "seq_1_frame001.png", [(KIDNEY, KIDNEY_LOW), (SHAFT, _box(0, 10, 0, 20))])
    _label(raw / "repairs" / "seq_7_frame000.png", [(KIDNEY, KIDNEY_LOW)])  # sequence not listed: ignored
    return raw


def _sessions(raw: Path) -> dict:
    ka = m.calibration_key(raw / "rel_a" / "seq_1" / "camera_calibration.txt")
    kb = m.calibration_key(raw / "rel_b" / "seq_3" / "camera_calibration.txt")
    return {f"session_{ka[:8]}": {"calibration": ka, "sequences": [1, 2]},
            f"session_{kb[:8]}": {"calibration": kb, "sequences": [3, 4]},
            f"session_{KEY_C[:8]}": {"calibration": KEY_C, "sequences": [5, 6]}}


def _entry(raw: Path, **over):
    args = {"releases": ["rel_a", "rel_b", "rel_c"], "sequences": [1, 2, 3, 4, 5, 6], "max_frame": 148,
            "label_files": ["rel_a/labels.json", "rel_b/labels.json"], "class_names": dict(NAMES),
            "repairs_dir": "repairs", "sessions": _sessions(raw), "exclude_frames": {1: [4, 5]},
            "hold_sequences": [6], "min_area": 100, "box_min_area": 100, "box_min_purity": 0.5, "holdout_frac": 0,
            "workers": 1}
    args.update(over)
    entry = {"id": "endovis2018_rss", "labels": [{"native": n} for n in NAMES.values()],
             "split": {"use": ["train", "val"]}, "source": {"download_group": "endovis2018_rss"},
             "adapter_args": args}
    return entry, args


def test_read_palette_unions_label_files_and_rejects_conflicts(tmp_path):
    pa, pb = tmp_path / "a.json", tmp_path / "b.json"
    pa.write_text(json.dumps(CLASSES_A))
    pb.write_text(json.dumps(CLASSES_B))
    pal = m.read_palette([pa, pb])
    assert pal[m.pack(PROBE)] == (11, "ultrasound-probe") and pal[0] == (0, "background-tissue") and len(pal) == 5
    for bad in ([{"name": "thread", "color": list(THREAD), "classid": 7}],          # colour -> another id
                [{"name": "thread", "color": [1, 1, 1], "classid": 6}],             # id -> another colour
                [{"name": "clamps", "color": list(THREAD), "classid": 6}]):         # colour + id -> another name
        pb.write_text(json.dumps(CLASSES_A[:1] + bad))
        with pytest.raises(AdapterError, match="conflicts"):
            m.read_palette([pa, pb])
    pb.write_text(json.dumps([{"name": "thread", "color": [1, 1, 1], "classid": 12}]))
    with pytest.raises(AdapterError, match="two colours"):
        m.read_palette([pa, pb])


def test_check_classes_needs_the_exact_labels_json_classes(tmp_path):
    p = tmp_path / "b.json"
    p.write_text(json.dumps(CLASSES_B))
    pal = m.read_palette([p])
    natives = set(NAMES.values())
    assert m.check_classes(pal, {str(k): v for k, v in NAMES.items()}, natives) == NAMES
    with pytest.raises(AdapterError, match="differ"):
        m.check_classes(pal, {k: v for k, v in NAMES.items() if k != 11}, natives)
    with pytest.raises(AdapterError, match="differ"):
        m.check_classes(pal, {**NAMES, 6: "suturing-thread"}, natives)
    with pytest.raises(AdapterError, match="registry natives"):
        m.check_classes(pal, NAMES, natives | {"clamps"})
    p.write_text(json.dumps([{"name": "background", "color": [0, 0, 0], "classid": 0}] + CLASSES_B[1:]))
    with pytest.raises(AdapterError, match="background-tissue"):
        m.check_classes(m.read_palette([p]), NAMES, natives)


def test_label_map_decodes_rgba_and_reports_unknown_colours(tmp_path):
    pal = {m.pack(BG): (0, "background-tissue"), m.pack(SHAFT): (1, "instrument-shaft")}
    p = _label(tmp_path / "l.png", [(SHAFT, _box(0, 2, 0, 3)), ((9, 9, 9), _box(5, 6, 0, 4))])
    lm, unknown = m.label_map(p, pal)
    assert lm.dtype == np.uint8 and lm.shape == (H, W) and int((lm == 1).sum()) == 6
    assert unknown == {m.pack((9, 9, 9)): 4} and m.colour_name(m.pack((9, 9, 9))) == "9_9_9"


def test_largest_component_and_box_purity():
    lm = np.zeros((20, 20), np.uint8)
    lm[0:3, 0:3] = 1                     # 9 px
    lm[3, 3] = 1                         # diagonal neighbour of (2, 2): joins it under 8-connectivity -> 10 px
    lm[10:14, 10:15] = 1                 # 20 px: the largest
    assert m.largest_component(lm, 1) == (20, (10, 10, 5, 4))
    lm[10:14, 10:15] = 0
    lm[10:12, 10:14] = 1                 # 8 px: now the diagonal pair (10 px) is the largest
    assert m.largest_component(lm, 1) == (10, (0, 0, 4, 4))
    lm[10:14, 10:15] = 1
    assert m.largest_component(lm, 2) == (0, (0, 0, 0, 0))
    lm[10:14, 14] = 4                    # another class inside the box
    assert m.box_purity(lm, 1, (10, 10, 5, 4)) == pytest.approx(16 / 20)
    assert m.box_purity(lm, 3, (0, 0, 2, 2)) == 0.0


def test_calibration_key_is_the_2017_key_and_reads_every_release_format(tmp_path):
    full = _cal(tmp_path / "a", _cal_text(1084.21))
    canon = ["Width: 1280", "Height: 1024", "Camera-0-F: 1084.21 1084.05", "Camera-0-C: 580.02 506.79",
             "Camera-0-Alpha: 0.00000", "Camera-0-K: -0.00069 0.00195 0.00018 0.00000 0.00000",
             "Camera-1-F: 1083.43 1083.22", "Camera-1-C: 680.91 505.81", "Camera-1-Alpha: 0.00000",
             "Camera-1-K: -0.00085 0.00245 0.00004 0.00000 0.00000", "Extrinsic-Omega: -0.0002 -0.0011 -0.0000",
             "Extrinsic-T: -4.3499 0.0333 -0.0369"]
    # all 12 lines: md5 of the 'Key: values' lines in CAL_KEYS order, i.e. endovis2017_common.calibration_key
    assert m.calibration_key(full) == hashlib.md5("\n".join(canon).encode()).hexdigest()
    assert m.calibration_key(_cal(tmp_path / "b", _cal_text(1084.21, crlf=True))) == m.calibration_key(full)
    spaced = _cal_text(1084.21).replace("Camera-0-C: 580.02 506.79", "Camera-0-C:   580.02     506.79")
    assert m.calibration_key(_cal(tmp_path / "c", spaced)) == m.calibration_key(full)
    # seq_9-13, 15 and 16 (not seq_14): no Camera-0-Alpha line -> keyed on the other 11 lines; the sensor record is ignored
    short = m.calibration_key(_cal(tmp_path / "d", _cal_text(1084.21, alpha=False)))
    assert short == hashlib.md5("\n".join(c for c in canon if not c.startswith("Camera-0-Alpha")).encode()).hexdigest()
    assert short != m.calibration_key(full)
    assert m.calibration_key(_cal(tmp_path / "e", _cal_text(1084.21, alpha=False, trailer=True))) == short
    assert m.calibration_key(_cal(tmp_path / "f", _cal_text(1051.67))) != m.calibration_key(full)
    with pytest.raises(AdapterError, match="missing"):
        m.calibration_key(_cal(tmp_path / "g", _cal_text(1084.21).replace("Camera-1-K:", "Camera-1-Q:")))
    with pytest.raises(AdapterError, match="missing"):
        m.calibration_key(_cal(tmp_path / "h", _cal_text(1084.21).replace("Width: 1280", "Width:")))
    with pytest.raises(AdapterError, match="twice"):
        m.calibration_key(_cal(tmp_path / "i", _cal_text(1084.21) + "\nWidth: 1920"))


def test_frame_ranges_and_check_sessions_validate_their_specs():
    assert m.frame_ranges({1: [100, 148], "14": ["59", 110]}) == {1: (100, 148), 14: (59, 110)}
    with pytest.raises(AdapterError, match="first > last"):
        m.frame_ranges({1: [5, 4]})
    ka, kb = "ab" * 16, "0123456789abcdef" * 2
    ok = {f"session_{ka[:8]}": {"calibration": ka, "sequences": [1, 2]},
          f"session_{kb[:8]}": {"calibration": kb, "sequences": [3]}}
    assert m.check_sessions(ok, [1, 2, 3]) == {1: "session_abababab", 2: "session_abababab", 3: "session_01234567"}
    for bad, msg in (({"session_00000000": {"calibration": ka, "sequences": [1, 2, 3]}}, "first 8 hex"),
                     ({"session_abababab": {"calibration": "ab" * 15, "sequences": [1, 2, 3]}}, "first 8 hex"),
                     ({"seq_1": {"calibration": ka, "sequences": [1, 2, 3]}}, "first 8 hex"),
                     ({f"session_{ka[:8]}": {"calibration": ka, "sequences": [1, 2, 3], "kbd": [3]}}, "keys must be"),
                     ({**ok, f"session_{kb[:8]}": {"calibration": kb, "sequences": [3, 2]}}, "listed twice"),
                     ({**ok, f"session_{kb[:8]}": {"calibration": kb, "sequences": [3, 7]}}, "not a training sequence"),
                     ({f"session_{ka[:8]}": {"calibration": ka, "sequences": [1, 2]}}, "in no session"),
                     ({}, "missing or empty"), (None, "missing or empty")):
        with pytest.raises(AdapterError, match=msg):
            m.check_sessions(bad, [1, 2, 3])


def test_iter_records_end_to_end(fake_raw):
    entry, args = _entry(fake_raw)
    sa, sb, _ = list(args["sessions"])
    ctx = Context(entry, fake_raw, fake_raw / "work", args)
    recs = list(m.iter_records(ctx))
    assert [r["relpath"] for r in recs] == ["rel_a/seq_1/left_frames/frame000.png", "rel_a/seq_1/left_frames/frame001.png",
                                           "rel_a/seq_1/left_frames/frame002.png", "rel_a/seq_2/left_frames/frame000.png",
                                           "rel_b/seq_3/left_frames/frame000.png", "rel_c/seq_4/left_frames/frame000.png"]
    assert [r["group"] for r in recs] == [sa, sa, sa, sa, sb, sb]           # one session per calibration
    assert {r["split"] for r in recs} == {"train"} and {r["official_split"] for r in recs} == {"train"}
    r0, r1, r2, r3, r4, r5 = recs
    # frame 0: the 25 px thread speck is below min_area -> not a label and set to background in the stored map
    assert r0["labels"] == r0["mask_labels"] == ["instrument-shaft", "kidney-parenchyma"]
    assert r0["mask_values"] == {"1": "instrument-shaft", "4": "kidney-parenchyma"}
    assert r0["boxes"] == [[0.0, 0.0, 32.0, 12.0], [0.0, 24.0, 64.0, 24.0]]
    assert r0["box_labels"] == ["instrument-shaft", "kidney-parenchyma"]
    stored = np.asarray(Image.open(r0["mask"]))
    assert stored.dtype == np.uint8 and set(np.unique(stored)) == {0, 1, 4} and int((stored == 1).sum()) == 384
    assert Path(r0["mask"]) == fake_raw / "_derived" / "masks_a100" / "seq_1" / "frame000.png"
    assert r0["image"] == str(fake_raw / "rel_a/seq_1/left_frames/frame000.png") and r0["size"] == [W, H]
    assert r0["count"] is None and r0["detection_ok"] is False and (r0["sequence"], r0["frame"]) == ("seq_1", 0)
    # frame 1: the repair replaces the label image
    assert r1["labels"] == ["instrument-shaft", "kidney-parenchyma"] and r1["mask_source"] == "repairs/seq_1_frame001.png"
    assert r0["mask_source"] == "rel_a/seq_1/labels/frame000.png"
    # frame 2: the L-shaped thread is present, but its box would mostly hold kidney -> no thread box; the kidney's
    # largest component (cut off by the thread's vertical bar) keeps its box
    assert r2["labels"] == ["kidney-parenchyma", "thread"]
    assert r2["boxes"] == [[0.0, 24.0, 60.0, 22.0]] and r2["box_labels"] == ["kidney-parenchyma"]
    # two shaft components: the box of the larger one
    assert r3["labels"] == ["instrument-shaft"] and r3["boxes"] == [[0.0, 0.0, 20.0, 10.0]]
    assert r4["labels"] == ["ultrasound-probe"] and r4["mask_values"] == {"11": "ultrasound-probe"}
    assert r4["boxes"] == [[10.0, 10.0, 20.0, 20.0]]
    assert r5["labels"] == ["kidney-parenchyma"] and r5["sequence"] == "seq_4"
    st = ctx.stats
    assert st["skipped_split:test"] == 2 and st["skip:presumed_kbd2017_test_frame"] == 2   # seq_1 f149, seq_6 f200
    assert st["skip:held_possible_2017_test_clip"] == 2                                     # seq_6 frames 0 and 1
    assert st["label_repaired"] == 1 and st["below_min_area:thread"] == 1 and st["box_skip:impure:thread"] == 1
    assert st["skip:empty_mask"] == 1 and st["unknown_label:colour_1_2_3"] == 1
    assert st["skip:mask_size_mismatch"] == 1 and st["skip:missing_left_frame"] == 1
    assert st["skip:unexpected_folder:rel_a/notes"] == 1 and st["skip:unexpected_sequence:rel_a/seq_8"] == 1
    assert st["skip:unexpected_repair:seq_7_frame000.png"] == 1 and st["skip:sequence_not_on_disk:seq_5"] == 1
    assert st["sequences"] == 4 and st["masks_written"] == 6


def test_holdout_keeps_sessions_together(fake_raw):
    entry, args = _entry(fake_raw, holdout_frac=0.5)
    sb = list(args["sessions"])[1]
    recs = list(m.iter_records(Context(entry, fake_raw, fake_raw / "work", args)))
    by_group = {}
    for r in recs:
        by_group.setdefault(r["group"], set()).add(r["split"])
    assert all(len(s) == 1 for s in by_group.values())
    assert by_group[sb] == {Context(entry, fake_raw, fake_raw, args).assign(sb)}


def test_iter_records_rejects_bad_class_maps_sessions_and_lists(fake_raw):
    entry, args = _entry(fake_raw, class_names={k: v for k, v in NAMES.items() if k != 6})
    with pytest.raises(AdapterError, match="differ"):
        list(m.iter_records(Context(entry, fake_raw, fake_raw, args)))
    entry, args = _entry(fake_raw, groups={"seq_3": [3, 4]})                  # the replaced spec is refused
    with pytest.raises(AdapterError, match="replaced by adapter_args.sessions"):
        list(m.iter_records(Context(entry, fake_raw, fake_raw, args)))
    s = _sessions(fake_raw)
    sa, sb, sc = list(s)
    for bad, msg in (({**s, sb: {**s[sb], "sequences": [3, 4, 7]}}, "not a training sequence"),
                     ({**s, sa: {**s[sa], "sequences": [1]}}, "in no session"),
                     ({sa: {**s[sa], "sequences": [3, 4]}, sb: {**s[sb], "sequences": [1, 2]}, sc: s[sc]},
                      "calibration key")):                                     # sessions swapped: files disagree
        entry, args = _entry(fake_raw, sessions=bad)
        with pytest.raises(AdapterError, match=msg):
            list(m.iter_records(Context(entry, fake_raw, fake_raw, args)))
    for over in ({"hold_sequences": [6, 7]}, {"exclude_frames": {9: [0, 1]}}):
        entry, args = _entry(fake_raw, **over)
        with pytest.raises(AdapterError, match="outside adapter_args.sequences"):
            list(m.iter_records(Context(entry, fake_raw, fake_raw, args)))
    entry, args = _entry(fake_raw)
    (fake_raw / "rel_c" / "seq_4" / "camera_calibration.txt").unlink()        # a sequence that is read needs its file
    with pytest.raises(AdapterError, match="is missing"):
        list(m.iter_records(Context(entry, fake_raw, fake_raw, args)))


def test_held_sequences_are_counted_by_name_only(fake_raw):
    _garbage(fake_raw / "rel_a" / "seq_2" / "camera_calibration.txt")         # held below: its calibration is never read
    entry, args = _entry(fake_raw, hold_sequences=[2, 6])
    ctx = Context(entry, fake_raw, fake_raw, args)
    assert [r["sequence"] for r in m.iter_records(ctx)] == ["seq_1", "seq_1", "seq_1", "seq_3", "seq_4"]
    assert ctx.stats["skip:held_possible_2017_test_clip"] == 6 and ctx.stats["sequences"] == 3   # seq_2 0-3, seq_6 0-1
    assert ctx.stats["skip:missing_left_frame"] == 0 and ctx.stats["unknown_label:colour_1_2_3"] == 0


def test_held_frame_ranges_are_counted_by_name_only(fake_raw):
    """hold_frames (registry: seq_14 frames 000-033 and 111-148, split.notes items 1 and 4): frames of a sequence that is
    read are held by name, never opened, and counted with the held sequences; the rest of the sequence and its
    calibration are still read."""
    for f in (6, 7):                                                          # held frames: never opened
        _garbage(fake_raw / "rel_a" / "seq_1" / "labels" / f"frame{f:03d}.png")
        _garbage(fake_raw / "rel_a" / "seq_1" / "left_frames" / f"frame{f:03d}.png")
    entry, args = _entry(fake_raw, hold_frames={1: [[6, 7], [0, 0]], 2: [[3, 3]]})
    ctx = Context(entry, fake_raw, fake_raw / "work", args)
    recs = list(m.iter_records(ctx))
    assert [(r["sequence"], r["frame"]) for r in recs] == [("seq_1", 1), ("seq_1", 2), ("seq_2", 0), ("seq_3", 0),
                                                           ("seq_4", 0)]
    st = ctx.stats
    assert st["skip:held_possible_2017_test_clip"] == 2 + 3 + 1    # seq_6 frames 0-1; seq_1 frames 0, 6, 7; seq_2 frame 3
    assert st["skip:presumed_kbd2017_test_frame"] == 2 and st["skipped_split:test"] == 2
    assert st["skip:missing_left_frame"] == 0 and st["sequences"] == 4   # seq_2 frame 3 (no left frame) is never examined
    _garbage(fake_raw / "rel_a" / "seq_1" / "camera_calibration.txt")        # a partly held sequence is read, so its
    with pytest.raises(AdapterError, match="missing"):                        # calibration is still checked
        list(m.iter_records(Context(entry, fake_raw, fake_raw / "work", args)))


def test_hold_ranges_and_skip_lists_are_validated(fake_raw):
    assert m.hold_ranges({14: [[111, 148], [0, 33]], "3": [["5", 5]]}) == {14: [(0, 33), (111, 148)], 3: [(5, 5)]}
    assert m.hold_ranges(None) == {} == m.hold_ranges({})
    for bad, msg in (({1: [6, 7]}, "list of"), ({1: []}, "list of"), ({1: [[6, 7, 8]]}, "list of"),
                     ({1: [[7, 6]]}, "first > last"), ({1: [[6, 8], [8, 9]]}, "overlap")):
        with pytest.raises(AdapterError, match=msg):
            m.hold_ranges(bad)
    for over, msg in (({"hold_frames": {9: [[0, 1]]}}, "outside adapter_args.sequences"),
                      ({"hold_frames": {6: [[0, 1]]}}, "already held whole"),           # seq_6 is in hold_sequences
                      ({"exclude_frames": {1: [4, 5], 6: [0, 1]}}, "already held whole"),
                      ({"hold_frames": {1: [[5, 6]]}}, "overlaps exclude_frames")):     # seq_1 excludes 4-5
        entry, args = _entry(fake_raw, **over)
        with pytest.raises(AdapterError, match=msg):
            list(m.iter_records(Context(entry, fake_raw, fake_raw, args)))


def test_a_frame_above_max_frame_is_test_and_never_read(fake_raw):
    entry, args = _entry(fake_raw, max_frame=1, exclude_frames={})
    ctx = Context(entry, fake_raw, fake_raw, args)
    recs = list(m.iter_records(ctx))
    assert [(r["sequence"], r["frame"]) for r in recs] == [("seq_1", 0), ("seq_1", 1), ("seq_2", 0), ("seq_3", 0),
                                                           ("seq_4", 0)]
    assert ctx.stats["skipped_split:test"] == 8          # seq_1 frames 2-5 and 149, seq_2 frames 2 and 3, seq_6 200


# Importing numpy / scipy starts native OpenBLAS threads (fork-safe through their atfork handlers), which CPython counts
# when it warns about fork(); mp_context() switches to forkserver only for Python-level threads.
@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
def test_pool_matches_serial_and_refreshes_stale_masks(fake_raw):
    entry, args = _entry(fake_raw)
    serial = list(m.iter_records(Context(entry, fake_raw, fake_raw / "work", args)))
    stale = Path(serial[0]["mask"])
    Image.fromarray(np.full((H, W), 9, np.uint8)).save(stale)                 # a cached map that no longer matches
    entry2, args2 = _entry(fake_raw, workers=2)
    assert m.mp_context().get_start_method() == "fork"
    ctx = Context(entry2, fake_raw, fake_raw / "work", args2)
    assert list(m.iter_records(ctx)) == serial and ctx.stats["masks_written"] == 1
    assert set(np.unique(np.asarray(Image.open(stale)))) == {0, 1, 4}
    stop = threading.Event()                                                   # another thread runs: forkserver
    t = threading.Thread(target=stop.wait)
    t.start()
    try:
        assert m.mp_context().get_start_method() == "forkserver"
        assert list(m.iter_records(Context(entry2, fake_raw, fake_raw / "work", args2))) == serial
    finally:
        stop.set()
        t.join()


def test_registry_entry_matches_the_adapter():
    e, a = ENTRY, ENTRY["adapter_args"]
    natives = {lab["native"] for lab in e["labels"]}
    assert e["adapter"] == "custom" and e["source"]["download_group"] == "endovis2018_rss"
    assert set(a["class_names"].values()) == natives and len(a["class_names"]) == len(natives) == 11
    assert sorted(int(k) for k in a["class_names"]) == list(range(1, 12))
    assert a["sequences"] == [1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16] and a["max_frame"] == 148
    assert all(p.split("/")[0] in a["releases"] for p in a["label_files"]) and len(a["releases"]) == 4
    # recording sessions (split.notes item 3): one per calibration, every training sequence in exactly one
    assert "groups" not in a
    where = m.check_sessions(a["sessions"], a["sequences"])
    by = {}
    for s, name in where.items():
        by.setdefault(name, []).append(s)
    assert sorted(sorted(v) for v in by.values()) == [[1, 2, 3, 4, 6, 7], [5], [9, 10, 11, 12], [13, 15, 16], [14]]
    # presumed KBD test frames: the frames after each KBD clip's last training frame 099 (split.notes item 1)
    excluded = m.frame_ranges(a["exclude_frames"])
    assert excluded == {1: (100, 148), 2: (100, 148), 7: (100, 148), 14: (59, 110)}
    assert all(hi <= a["max_frame"] for _, hi in excluded.values())
    vc = a["verified_counts"]
    assert sum(hi - lo + 1 for lo, hi in excluded.values()) == 199 == vc["skipped_frames"]["presumed_kbd2017_test_frame"]
    # held (split.notes items 1 and 4; kept by the user's ruling of 2026-12-01 05:30): sequences 3-6 whole and seq_14
    # frames 000-033 and 111-148, so seq_14 keeps only frames 034-058 (its copies of KBD kidney_dataset_2 training frames)
    held = m.hold_ranges(a["hold_frames"])
    assert a["hold_sequences"] == [3, 4, 5, 6] and held == {14: [(0, 33), (111, 148)]}
    m.check_skip_lists(a["sequences"], excluded, set(a["hold_sequences"]), held)
    assert all(hi <= a["max_frame"] for rs in held.values() for _, hi in rs)
    lo14, hi14 = excluded[14]
    assert [f for f in range(a["max_frame"] + 1)
            if not lo14 <= f <= hi14 and not any(lo <= f <= hi for lo, hi in held[14])] == list(range(34, 59))
    n_held = (a["max_frame"] + 1) * len(a["hold_sequences"]) + sum(hi - lo + 1 for rs in held.values() for lo, hi in rs)
    assert n_held == 596 + 72 == vc["skipped_frames"]["held_possible_2017_test_clip"]
    assert a["holdout_frac"] == 0 and 1 <= a["workers"] <= m.MAX_WORKERS
    ctx = Context(entry=e, raw=Path("."), work=Path("."), args=a)
    assert {ctx.assign(g) for g in set(where.values())} == {"train"}
    assert set(vc["groups"]) <= set(a["sessions"]) and sum(vc["groups"].values()) == vc["records"]["train"]
    assert e["split"]["use"] == ["train", "val"] and e["license"]["redistribution_ok"] is False


# ---- real data (skipped when not on disk) ------------------------------------------------------------------------------
RAW = raw_dir(ENTRY)
KBD17, RIS17 = RAW.parent / "endovis2017_kbd", RAW.parent / "endovis2017_ris"


@pytest.mark.skipif(not (RAW / "miccai_challenge_release_4" / "seq_16").is_dir(), reason="EndoVis 2018 release not on disk")
def test_real_calibration_files_match_their_sessions():
    """Every training sequence's camera_calibration.txt (text only; the held sequences too, which the adapter itself never
    opens) carries its session's key and has the format split.notes item 3 gives: the eight 12-line files (seq_1-7 and
    seq_14, which is in release 4) have CRLF line ends and 1,101 bytes; the files of seq_9-12 (11 lines, 1,013 bytes) and
    of seq_13, 15 and 16 (14 lines, 1,391 bytes: the 11 calibration lines, then a sensor record between two blank lines)
    have no Camera-0-Alpha line and LF ends."""
    a = ENTRY["adapter_args"]
    where = m.check_sessions(a["sessions"], a["sequences"])
    seen, fmt = [], {}
    for rel in a["releases"]:
        for d in sorted((RAW / rel).glob("seq_*")):
            seen.append(int(d.name[4:]))
            assert m.session_of(a["sessions"], where, seen[-1], d) == where[seen[-1]]
            b = (d / "camera_calibration.txt").read_bytes()
            keys = {ln.split("//")[0].split(":")[0].strip() for ln in b.decode("latin-1").splitlines()}
            fmt[seen[-1]] = ("Camera-0-Alpha" in keys, b"\r\n" in b, b.count(b"\r") == b.count(b"\r\n"), len(b),
                             len(b.splitlines()), sum(1 for ln in b.splitlines() if not ln.strip()))
    assert sorted(seen) == a["sequences"]
    assert fmt == {**{s: (True, True, True, 1101, 12, 0) for s in (1, 2, 3, 4, 5, 6, 7, 14)},
                   **{s: (False, False, True, 1013, 11, 0) for s in (9, 10, 11, 12)},
                   **{s: (False, False, True, 1391, 14, 2) for s in (13, 15, 16)}}


@pytest.mark.skipif(not (KBD17 / "kidney_dataset_15").is_dir() or not (RIS17 / "instrument_dataset_8").is_dir(),
                    reason="EndoVis 2017 releases not on disk")
def test_real_sessions_shared_with_endovis2017():
    """split.notes item 3: the 2017 training sequences recorded under each 2018 session's calibration."""
    by = {}
    for n in range(1, 16):
        by.setdefault(m.calibration_key(KBD17 / f"kidney_dataset_{n}" / "camera_calibration.txt"), set()).add(f"kbd{n}")
    for n in range(1, 9):
        by.setdefault(m.calibration_key(RIS17 / f"instrument_dataset_{n}" / "camera_calibration.txt"), set()).add(f"ris{n}")
    shared = {name: by.get(s["calibration"], set()) for name, s in ENTRY["adapter_args"]["sessions"].items()}
    assert shared == {"session_ba680929": {"kbd3", "kbd4", "kbd10", "kbd11", "kbd13"},
                      "session_e9671019": {"kbd5", "kbd14", "kbd15", "ris4"},
                      "session_6eb48740": {"kbd1", "kbd2", "ris1", "ris2"},
                      "session_c71a9752": set(), "session_8a152c06": set()}


def _cache():
    mf = compact_root() / "endovis2018_rss" / "manifest.json"
    if not mf.is_file():
        return None
    man = json.loads(mf.read_text())
    return man if man.get("config_hash") == compact_config_hash(ENTRY) else None


@pytest.mark.skipif(_cache() is None, reason="compact cache of this configuration not built")
def test_real_cache_matches_verified_counts():
    man, a = _cache(), ENTRY["adapter_args"]
    vc = a["verified_counts"]
    recs = [json.loads(ln) for ln in (compact_root() / "endovis2018_rss" / "records.jsonl").read_text().splitlines()]
    assert man["records"] == len(recs) == vc["records"]["train"] and {r["split"] for r in recs} == {"train"}
    assert Counter(r["group"] for r in recs) == Counter(vc["groups"])
    assert Counter(lab for r in recs for lab in r["mask_labels"]) == Counter(vc["mask_records"])
    assert Counter(lab for r in recs for lab in r["box_labels"]) == Counter(vc["boxes"])
    assert all(r["box_labels"] for r in recs) and len({r["relpath"] for r in recs}) == len(recs)
    excluded, held = m.frame_ranges(a["exclude_frames"]), m.hold_ranges(a["hold_frames"])
    for r in recs:                                     # no excluded, held or test-range frame is in the cache
        s, f = int(r["sequence"][4:]), int(r["frame"])
        lo, hi = excluded.get(s, (1, 0))
        assert s not in a["hold_sequences"] and not lo <= f <= hi and f <= a["max_frame"], r["relpath"]
        assert not any(h0 <= f <= h1 for h0, h1 in held.get(s, ())), r["relpath"]
    st = man["adapter_stats"]
    assert st["skip:presumed_kbd2017_test_frame"] == vc["skipped_frames"]["presumed_kbd2017_test_frame"]
    assert st["skip:held_possible_2017_test_clip"] == vc["skipped_frames"]["held_possible_2017_test_clip"]
