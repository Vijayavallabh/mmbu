"""EndoVis 2017 RIS (endovis2017_ris_binary / _parts / _types) and KBD (endovis2017_kbd): the member-review rules on real
member names (training frames and labels kept; right-eye frames, test-portion frame numbers, test sequences and the KiBo-Net
names skipped), the label cleaning helpers, the adapters on synthetic releases (camera-window crop, binary union with
'Other' as background, slivers voiding count and detection, part and type conflicts, the 'Other' stride, duplicate frames,
test sequences and frames never opened, recording-session groups checked against the calibration files, the
annotation-gap and partial-label rules and skip_frames, KBD boundary dilation and occlusion values), the colour check that
derives skip_frames (endovis2017_colour: colour bins, the P model, the run-proof baseline, the frames it lists on a
synthetic release), the registry entries (one session map in all four, holdout 0, natives = the release's mapping files,
the annotation-gap lists, process pools within the 6-process cap), their ledger
rows (decision state and licence fields, never a stamp's date or author) and their holdout (none: EndoVis 2018 RSS repeats
KBD frames). Real-data tests (skipped when the release or its cache is not on disk) check the layout, the sessions, the
'FIXED' sequence-1 archive against the 1-4 training archive, the sequence 8 retractor label gaps (numerically), and the
caches against the registry's verified counts (per sequence; one record per frame; the sequence-6 byte-copy frame and
every annotation-gap frame left out)."""
import copy
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, compact_root, iter_dataset
from data_engine.adapters.custom import endovis2017_colour as col
from data_engine.adapters.custom import endovis2017_common as common
from data_engine.adapters.custom import endovis2017_kbd as kbd
from data_engine.adapters.custom import endovis2017_ris as ris
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_ledger, terms_hash

RIS_IDS = ("endovis2017_ris_binary", "endovis2017_ris_parts", "endovis2017_ris_types")
ENTRIES = {e: yaml.safe_load((DATASETS / f"{e}.yaml").read_text()) for e in RIS_IDS + ("endovis2017_kbd",)}
X0, Y0 = common.CROP_BOX[:2]
TYPE_JSON = {"Bipolar Forceps": 1, "Prograsp Forceps": 2, "Large Needle Driver": 3, "Vessel Sealer": 4,
             "Grasping Retractor": 5, "Monopolar Curved Scissors": 6, "Other": 7}
PARTS_JSON = {"Background": 0, "Shaft": 10, "Wrist": 20, "Claspers": 30, "Probe": 40}


# ---- member review (fetch_config) -----------------------------------------------------------------------------------------
def test_ris_member_rules_keep_training_frames_and_skip_test_and_right_eye():
    cfg = _extract_cfg("endovis2017_ris")
    assert cfg["manual_reviewed"] is True
    keep = ["mappings.json", "instrument_dataset_1/camera_calibration.txt", "instrument_dataset_1/left_frames/frame000.png",
            "instrument_dataset_8/left_frames/frame224.png",
            "instrument_dataset_1/ground_truth/Maryland_Bipolar_Forceps_labels/frame096.png",
            "instrument_dataset_6/ground_truth/Prograsp_Forceps/frame224.png"]
    assert not [n for n in keep if _excluded(n, cfg["exclude"])]
    for name in ("instrument_dataset_1/right_frames/frame000.png", "instrument_dataset_1/left_frames/frame225.png",
                 "instrument_dataset_2/ground_truth/Other_labels/frame299.png", "instrument_dataset_9/left_frames/frame000.png",
                 "instrument_dataset_10/left_frames/frame000.png", "instrument_dataset_1/left_frames/frame1000.png",
                 "test/instrument_dataset_1/left_frames/frame000.png", "__MACOSX/x", ".DS_Store"):
        assert _excluded(name, cfg["exclude"]), name


def test_kbd_member_rules_keep_training_frames_and_skip_test_kibonet_and_right_eye():
    cfg = _extract_cfg("endovis2017_kbd")
    assert cfg["manual_reviewed"] is True
    keep = ["mappings.json", "kidney_dataset_1/camera_calibration.txt", "kidney_dataset_15/left_frames/frame099.png",
            "kidney_dataset_10/ground_truth/frame000.png"]
    assert not [n for n in keep if _excluded(n, cfg["exclude"])]
    for name in ("kidney_dataset_1/right_frames/frame000.png", "kidney_dataset_1/left_frames/frame100.png",
                 "kidney_dataset_3/ground_truth/frame149.png", "kidney_dataset_16/left_frames/frame000.png",
                 "kidney_dataset_20/ground_truth/frame010.png", "kidney-edge-detection-master/labels/x.png",
                 "x/processed_labels/kidney_dataset_1/ground_truth/frame100.png", "Test/kidney_dataset_1/frame000.png"):
        assert _excluded(name, cfg["exclude"]), name


# ---- helpers ----------------------------------------------------------------------------------------------------------------
def test_snap_specks_box_and_merge():
    g = np.array([[0, 9, 10, 11, 12], [29, 30, 31, 77, 40]], np.int16)
    assert ris.snap(g, (10, 20, 30), 1).tolist() == [[0, 10, 10, 10, 0], [30, 30, 30, 0, 0]]
    m = np.zeros((10, 10), np.uint8)
    m[0:4, 0:4] = 10
    m[8, 8] = 20
    out, removed = ris.remove_specks(m, 2)
    assert removed == 1 and out[8, 8] == 0 and (out[0:4, 0:4] == 10).all()
    assert ris.tight_box(out > 0) == [0.0, 0.0, 4.0, 4.0] and ris.tight_box(np.zeros((3, 3), bool)) is None
    a, b = np.zeros((4, 4), np.uint8), np.zeros((4, 4), np.uint8)
    a[0:2, :] = 10
    b[1:3, :] = 30
    merged, conflict = ris.merge_instances([a, b])
    assert conflict == 4 and merged[0].tolist() == [10] * 4 and merged[1].tolist() == [0] * 4 and merged[2].tolist() == [30] * 4
    same, c2 = ris.merge_instances([a, a.copy()])
    assert c2 == 0 and (same == a).all()


def test_item_split_rejects_test_names():
    assert ris.item_split(8, 224, 8, 224) == "train" and ris.item_split(1, None, 8, 224) == "train"
    assert ris.item_split(9, None, 8, 224) == "test" and ris.item_split(1, 225, 8, 224) == "test"
    assert kbd.item_split(15, 99, 15, 99) == "train" and kbd.item_split(16, 0, 15, 99) == "test"
    assert kbd.item_split(3, 100, 15, 99) == "test"


def test_session_map_checks():
    key = "ab" * 16
    ok = {f"session_{key[:8]}": {"calibration": key, "ris": [1], "kbd": [2]}}
    assert common.check_sessions(ok) == {("ris", 1): f"session_{key[:8]}", ("kbd", 2): f"session_{key[:8]}"}
    with pytest.raises(AdapterError, match="first 8 hex"):
        common.check_sessions({"session_00000000": {"calibration": key, "ris": [1]}})
    with pytest.raises(AdapterError, match="first 8 hex"):                 # the old file-md5 field is not accepted
        common.check_sessions({f"session_{key[:8]}": {"md5": key, "ris": [1]}})
    with pytest.raises(AdapterError, match="listed in sessions"):
        common.check_sessions({**ok, f"session_{'cd' * 4}": {"calibration": "cd" * 16, "ris": [1]}})
    with pytest.raises(AdapterError, match="unknown keys"):
        common.check_sessions({f"session_{key[:8]}": {"calibration": key, "rss": [1]}})


def _cal_text(fx: float, long: bool = False) -> str:
    """A camera_calibration.txt in the releases' short format (the 12 parameter lines, no final newline) or long format
    (the same lines with identical values plus status, time, uncertainty and target lines)."""
    params = ["Width: 1280                // width of the images in pixels", "Height: 1024               // height",
              f"Camera-0-F: {fx:.2f} {fx - 0.2:.2f}  // left camera x,y focal dist in pixels", "Camera-0-C: 600.90 500.74",
              "Camera-0-Alpha: 0.00000", "Camera-0-K: -0.00115 0.00295 0.00013 0.00000 0.00000",
              f"Camera-1-F: {fx + 0.3:.2f} {fx:.2f}", "Camera-1-C: 694.12 512.77", "Camera-1-Alpha: 0.00000",
              "Camera-1-K: -0.00110 0.00290 0.00010 0.00000 0.00000", "Extrinsic-Omega: 0.0010 0.0020 0.0000",
              "Extrinsic-T: -4.3650 -0.0169 -0.0388   // left to right camera position"]
    if not long:
        return "\n".join(params)
    head = ["Calibration-Status: 0      // 0:success, >0:failure code", "Target-Type: 1 28 14", "Dot-Spacing: 0.6524"]
    mid = ["Focus: 1", "Calibration-Time: 1460059803 // epoch time (sec since 1970) of cal (Thu Apr 07 13:10:03 2016)",
           "Camera-0-F-Err: 0.04 0.00", "Camera-0-C-Err: 0.07 0.17"]
    tail = ["Extrinsic-T-Err: 0.0013 0.0013 0.0025", "Reprojection-Err: 0.2695 0.2322", "Target-T: -8.8190 -4.7744 2.3675"]
    return "\n".join(head + params[:2] + mid + params[2:] + tail) + "\n"


def test_calibration_key_joins_the_two_file_formats(tmp_path):
    short, long_, other = tmp_path / "short.txt", tmp_path / "long.txt", tmp_path / "other.txt"
    short.write_text(_cal_text(1068.39))
    long_.write_text(_cal_text(1068.39, long=True))
    other.write_text(_cal_text(1080.36))
    assert short.read_bytes() != long_.read_bytes()
    assert common.calibration_key(short) == common.calibration_key(long_) != common.calibration_key(other)
    bad = tmp_path / "bad.txt"
    bad.write_text(_cal_text(1068.39).replace("Camera-1-K:", "Camera-1-Q:"))
    with pytest.raises(AdapterError, match="missing"):
        common.calibration_key(bad)
    bad.write_text(_cal_text(1068.39) + "\nWidth: 1920")
    with pytest.raises(AdapterError, match="twice"):
        common.calibration_key(bad)


# ---- synthetic releases -----------------------------------------------------------------------------------------------------
def _frame(color, seed=0) -> Image.Image:
    a = np.zeros((1080, 1920, 3), np.uint8)
    a[Y0:Y0 + 1024, X0:X0 + 1280] = color
    a[Y0 + 10 + seed:Y0 + 30 + seed, X0 + 10:X0 + 60] = 255 - np.array(color, np.uint8)
    return Image.fromarray(a)


def _label(rects, mode="L") -> Image.Image:
    """rects: [(x0, y0, x1, y1, value)] in camera-window coordinates."""
    a = np.zeros((1080, 1920), np.uint8)
    for x0, y0, x1, y1, v in rects:
        a[Y0 + y0:Y0 + y1, X0 + x0:X0 + x1] = v
    if mode == "RGB":
        return Image.fromarray(np.stack([a] * 3, axis=-1))
    return Image.fromarray(a)


def _sessions(tmp: Path, groups: dict) -> dict:
    """adapter_args.sessions for synthetic calibrations: groups = {fx: {"ris": [...], "kbd": [...]}}."""
    out = {}
    for fx, seqs in groups.items():
        p = tmp / f"cal_{fx}.txt"
        p.write_text(_cal_text(fx))
        key = common.calibration_key(p)
        out[f"session_{key[:8]}"] = {"calibration": key, **seqs}
    return out


# sequence 1: A (Prograsp, left), B (Bipolar), Other; sequence 2: C (Large Needle Driver)
A = [(100, 100, 300, 150, 10), (300, 100, 340, 150, 20), (340, 100, 400, 150, 30)]       # shaft / wrist / claspers
B = [(380, 120, 800, 140, 10), (800, 120, 860, 140, 30)]                                    # B's shaft crosses A's claspers
OTHER = [(900, 800, 1000, 900, 40)]
C = [(500, 500, 900, 600, 10), (900, 500, 960, 600, 20)]
SEQ1_FRAMES = {
    0: {"A": A + [(1200, 1000, 1203, 1003, 10), (50, 50, 52, 52, 77)], "B": B, "O": OTHER},   # a 9-px speck, odd value 77
    1: {"A": [(10, 900, 20, 910, 30)], "B": B, "O": OTHER},                                       # A is a 100-px sliver
    2: {"A": [], "B": [], "O": OTHER},                                                             # no robotic instrument
    3: {"A": A, "B": B, "O": OTHER + [(100, 100, 150, 150, 40)]},                                  # 'Other' over A's shaft
}


def make_ris(tmp: Path) -> tuple[Path, dict]:
    raw = tmp / "ris"
    (raw / "_downloads").mkdir(parents=True)
    (raw / "mappings.json").write_text(json.dumps(PARTS_JSON))
    (raw / "_downloads" / "instrument_type_mapping.json").write_text(json.dumps(TYPE_JSON))
    folders = {"A": "Left_Prograsp_Forceps_labels", "B": "Maryland_Bipolar_Forceps_labels", "O": "Other_labels"}
    s1 = raw / "instrument_dataset_1"
    for sub in ["left_frames"] + [f"ground_truth/{f}" for f in folders.values()]:
        (s1 / sub).mkdir(parents=True)
    (s1 / "camera_calibration.txt").write_text(_cal_text(1068.39))
    for f, labs in SEQ1_FRAMES.items():
        _frame((180, 60, 60), seed=f).save(s1 / "left_frames" / f"frame{f:03d}.png")
        for k, folder in folders.items():
            mode = "RGB" if (k == "B" and f == 3) else "L"
            _label(labs[k], mode).save(s1 / "ground_truth" / folder / f"frame{f:03d}.png")
    # a test-portion frame (would be official test): unreadable bytes, so opening it would fail the run
    (s1 / "left_frames" / "frame225.png").write_bytes(b"not a png")
    s2 = raw / "instrument_dataset_2"
    (s2 / "left_frames").mkdir(parents=True)
    (s2 / "ground_truth" / "Large_Needle_Driver_Left_labels").mkdir(parents=True)
    (s2 / "camera_calibration.txt").write_text(_cal_text(1080.36, long=True))      # long file format
    _frame((150, 70, 70)).save(s2 / "left_frames" / "frame000.png")
    _label(C).save(s2 / "ground_truth" / "Large_Needle_Driver_Left_labels" / "frame000.png")
    (s2 / "left_frames" / "frame001.png").write_bytes((s2 / "left_frames" / "frame000.png").read_bytes())  # byte copy
    _label(C).save(s2 / "ground_truth" / "Large_Needle_Driver_Left_labels" / "frame001.png")
    s9 = raw / "instrument_dataset_9" / "left_frames"                 # an official test sequence: never opened
    s9.mkdir(parents=True)
    (s9 / "frame000.png").write_bytes(b"not a png")
    (raw / "download_log.jsonl").write_text("{}\n")
    sessions = _sessions(tmp, {1068.39: {"ris": [1], "kbd": [1]}, 1080.36: {"ris": [2]}})
    args = {"expected_folders": {1: sorted(folders.values()), 2: ["Large_Needle_Driver_Left_labels"]},
            "folder_types": {"Left_Prograsp_Forceps_labels": "Prograsp Forceps",
                             "Maryland_Bipolar_Forceps_labels": "Bipolar Forceps", "Other_labels": "Other",
                             "Large_Needle_Driver_Left_labels": "Large Needle Driver"},
            "sessions": sessions, "min_area": 500, "speck_px": 16, "workers": 1, "other_stride": 2,
            # frame 2 of sequence 1 (no robotic label between labelled frames 1 and 3) is a bracketed gap, so the
            # annotation-gap rules are off here and tested on their own release (make_ris_gaps); the registry's lists
            # name the real release's frames
            "gap_max_run": 0, "partial_max_ratio": 0, "annotation_gaps": None, "annotation_partial": None,
            "skip_frames": None}
    return raw, args


def _run(eid: str, raw: Path, **args):
    e = copy.deepcopy(ENTRIES[eid])
    e["adapter_args"].update(args)
    st = Counter()
    recs = list(iter_dataset(e, raw, raw.parent / "work", st, source="raw"))
    return {r["relpath"]: r for r in recs}, st


def _map(rec) -> np.ndarray:
    return np.asarray(Image.open(rec["mask"]))


def test_ris_binary_union_slivers_duplicates_and_test_names(tmp_path):
    raw, args = make_ris(tmp_path)
    by, st = _run("endovis2017_ris_binary", raw, **args)
    f0, f1, f3 = (by[f"instrument_dataset_1/left_frames/frame{f:03d}.png"] for f in (0, 1, 3))
    assert set(by) == {f"instrument_dataset_1/left_frames/frame{f:03d}.png" for f in (0, 1, 3)} | \
        {"instrument_dataset_2/left_frames/frame000.png"}
    assert st["skip:no_instrument"] == 1 and st["skip:duplicate_frame"] == 1 and st["skipped_split:test"] == 2
    assert st["speck_px_removed"] == 9 and st["odd_value_px"] == 4 and not st.get("invalid_records")
    m0 = _map(f0)
    assert m0.shape == (1024, 1280) and set(np.unique(m0)) == {0, 1}
    assert m0[100:150, 100:400].all() and m0[120:140, 380:860].all() and not m0[800:900, 900:1000].any()   # Other = 0
    assert f0["mask_values"] == {"1": "instrument"} and f0["mask_labels"] == ["instrument"]
    assert f0["boxes"] == [[100.0, 100.0, 300.0, 50.0], [380.0, 120.0, 480.0, 20.0]] and f0["count"] == 2
    assert f0["detection_ok"] is True and f0["size"] == [1280, 1024] and f0["labels"] == []
    assert f1["count"] is None and f1["detection_ok"] is False and f1["boxes"] == [[380.0, 120.0, 480.0, 20.0]]
    assert f3["count"] == 2
    img = Image.open(f0["image"])
    assert img.size == (1280, 1024) and img.format == "JPEG"
    assert np.abs(np.asarray(img, np.int16)[500, 500] - np.array([180, 60, 60])).max() <= 3       # the camera window
    assert {r["group"] for r in by.values()} == set(args["sessions"]) and {r["split"] for r in by.values()} == {"train"}
    assert by["instrument_dataset_2/left_frames/frame000.png"]["group"] == next(k for k, v in args["sessions"].items() if v["ris"] == [2])


def test_ris_parts_conflicts_min_area_and_purity(tmp_path):
    raw, args = make_ris(tmp_path)
    by, st = _run("endovis2017_ris_parts", raw, **args)
    f0 = by["instrument_dataset_1/left_frames/frame000.png"]
    m0 = _map(f0)
    assert set(np.unique(m0)) == {0, 10, 20, 30}
    assert (m0[120:140, 380:400] == 0).all() and st["conflict_px"] >= 400                   # A claspers x B shaft
    assert f0["mask_values"] == {"10": "shaft", "20": "wrist", "30": "claspers"}
    assert f0["mask_labels"] == ["claspers", "shaft", "wrist"]                 # sorted names, as compact --verify expects
    boxes = dict(zip(map(tuple, f0["boxes"]), f0["box_labels"]))
    assert boxes[(100.0, 100.0, 200.0, 50.0)] == "shaft" and boxes[(300.0, 100.0, 40.0, 50.0)] == "wrist"
    assert "instrument_dataset_1/left_frames/frame002.png" not in by and f0["count"] is None
    assert f0["detection_ok"] is False


def test_ris_types_other_stride_and_type_conflicts(tmp_path):
    raw, args = make_ris(tmp_path)
    by, st = _run("endovis2017_ris_types", raw, **args)
    f0, f2, f3 = (by[f"instrument_dataset_1/left_frames/frame{f:03d}.png"] for f in (0, 2, 3))
    m0 = _map(f0)
    assert (m0[120:140, 380:400] == 0).all() and (m0[100:150, 100:300] == 2).all() and (m0[120:140, 420:860] == 1).all()
    assert (m0[800:900, 900:1000] == 7).all() and "Other" in f0["box_labels"]                # frame 0: 0 % 2 == 0, kept
    assert f0["mask_values"] == {"1": "Bipolar Forceps", "2": "Prograsp Forceps", "7": "Other"}
    assert f0["mask_labels"] == ["Bipolar Forceps", "Other", "Prograsp Forceps"]
    assert f2["box_labels"] == ["Other"] and f2["mask_labels"] == ["Other"]                  # only 'Other', kept frame
    m3 = _map(f3)
    assert not (m3 == 7).any() and "Other" not in f3["box_labels"] and st["other_dropped_by_stride"] == 2   # frames 1, 3
    assert (m3[100:150, 100:300] == 2).all()             # the dropped 'Other' over A's shaft leaves A's pixels alone
    assert sorted(f3["box_labels"]) == ["Bipolar Forceps", "Prograsp Forceps"] and f3["detection_ok"] is True
    assert by["instrument_dataset_2/left_frames/frame000.png"]["box_labels"] == ["Large Needle Driver"]
    # sequence 1 frame 3: the RGB label image (R = G = B) reads like the 8-bit ones
    assert st["non_grey_px"] == 0


def test_ris_layout_drift_and_session_mismatch_raise(tmp_path):
    raw, args = make_ris(tmp_path)
    bad = copy.deepcopy(args)
    bad["expected_folders"][2] = ["Large_Needle_Driver_Right_labels"]
    with pytest.raises(AdapterError, match="expected_folders"):
        _run("endovis2017_ris_binary", raw, **bad)
    (raw / "instrument_dataset_2" / "camera_calibration.txt").write_text(_cal_text(1080.36))   # short format: same session
    _run("endovis2017_ris_binary", raw, **args)
    (raw / "instrument_dataset_2" / "camera_calibration.txt").write_text(_cal_text(999.99, long=True))
    with pytest.raises(AdapterError, match="calibration key"):
        _run("endovis2017_ris_binary", raw, **args)
    (raw / "instrument_dataset_2" / "camera_calibration.txt").write_text("Width: 1280\n")
    with pytest.raises(AdapterError, match="missing"):
        _run("endovis2017_ris_binary", raw, **args)


def _inst(areas: list[int], boxes: list | None = None) -> dict[int, tuple]:
    """{frame: (area, box)} for annotation_gaps(); a present frame gets a 10 x 10 box at the origin unless given."""
    return {f: (a, (boxes[f] if boxes else [0.0, 0.0, 10.0, 10.0]) if a else None) for f, a in enumerate(areas)}


def test_annotation_gap_rules():
    run = {"X": _inst([5, 5, 0, 5, 0, 0, 0, 5, 0, 0, 0, 0, 5, 0])}       # runs: 2 (1), 4-6 (3), 8-11 (4), 13 (end)
    assert ris.annotation_gaps(run, 3, 0, 0.5) == {"gap": {"X": [2, 4, 5, 6]}, "partial": {}}
    assert ris.annotation_gaps(run, 1, 0, 0.5)["gap"] == {"X": [2]}
    assert ris.annotation_gaps(run, 0, 0, 0.5)["gap"] == {}                            # max_run 0: rule off
    assert ris.annotation_gaps({"X": _inst([0, 0, 5, 0, 5])}, 3, 0, 0.5)["gap"] == {"X": [3]}   # start run unbracketed
    hole = {"X": {0: (5, [0.0, 0.0, 1.0, 1.0]), 1: (0, None), 3: (5, [0.0, 0.0, 1.0, 1.0])}}    # frame 2 not on disk
    assert ris.annotation_gaps(hole, 3, 0, 0.5)["gap"] == {}
    same = [[0.0, 0.0, 100.0, 50.0]] * 3
    assert ris.annotation_gaps({"X": _inst([1000, 499, 1000], same)}, 3, 0.5, 0.5) == {"gap": {}, "partial": {"X": [1]}}
    assert ris.annotation_gaps({"X": _inst([1000, 500, 1000], same)}, 3, 0.5, 0.5)["partial"] == {}   # not below half
    assert ris.annotation_gaps({"X": _inst([1000, 100, 1000], same)}, 3, 0, 0.5)["partial"] == {}     # ratio 0: off
    moved = [[0.0, 0.0, 100.0, 50.0], [0.0, 0.0, 10.0, 10.0], [300.0, 0.0, 100.0, 50.0]]           # neighbours apart
    assert ris.annotation_gaps({"X": _inst([1000, 100, 1000], moved)}, 3, 0.5, 0.5)["partial"] == {}
    assert ris.box_iou([0, 0, 10, 10], [5, 0, 10, 10]) == pytest.approx(1 / 3) and ris.box_iou([0, 0, 1, 1], [5, 5, 1, 1]) == 0


# sequence 3 of the gap release: D (Bipolar) in view on every frame; E (Grasping Retractor) static, its label empty on
# frame 2 (a gap between frames 1 and 3) and a small part of itself on frame 4 (a partial label between frames 3 and 5;
# 12,000 px, above min_area, so not a sliver)
D = [(100, 600, 500, 640, 10), (500, 600, 560, 640, 30)]
E_FULL = [(700, 100, 1100, 300, 10)]
E_PART = [(700, 100, 760, 300, 10)]                       # 12,000 of 80,000 px, inside E's box on frames 3 and 5
GAP_SEQ = {0: E_FULL, 1: E_FULL, 2: [], 3: E_FULL, 4: E_PART, 5: E_FULL}


def make_ris_gaps(tmp: Path) -> tuple[Path, dict]:
    raw, args = make_ris(tmp)
    s3 = raw / "instrument_dataset_3"
    for sub in ("left_frames", "ground_truth/Bipolar_Forceps_labels", "ground_truth/Right_Grasping_Retractor_labels"):
        (s3 / sub).mkdir(parents=True)
    (s3 / "camera_calibration.txt").write_text(_cal_text(1080.36))       # RIS 2's session
    for f, e_rects in GAP_SEQ.items():
        _frame((160, 80, 70), seed=10 + f).save(s3 / "left_frames" / f"frame{f:03d}.png")
        _label(D).save(s3 / "ground_truth" / "Bipolar_Forceps_labels" / f"frame{f:03d}.png")
        _label(e_rects).save(s3 / "ground_truth" / "Right_Grasping_Retractor_labels" / f"frame{f:03d}.png")
    key = next(k for k, v in args["sessions"].items() if v["ris"] == [2])
    args["sessions"][key]["ris"] = [2, 3]
    args["expected_folders"][3] = ["Bipolar_Forceps_labels", "Right_Grasping_Retractor_labels"]
    args["folder_types"].update({"Bipolar_Forceps_labels": "Bipolar Forceps",
                                 "Right_Grasping_Retractor_labels": "Grasping Retractor"})
    args.update(gap_max_run=3, partial_max_ratio=0.5, partial_min_box_iou=0.5)
    return raw, args


@pytest.mark.parametrize("eid", RIS_IDS)
def test_ris_annotation_gaps_skip_the_frame_in_every_mode(tmp_path, eid):
    raw, args = make_ris_gaps(tmp_path)
    by, st = _run(eid, raw, **args)
    seq3 = {r["frame"] for r in by.values() if r["sequence"] == 3}
    assert seq3 == {0, 1, 3, 5}                                  # frame 2 (gap) and frame 4 (partial label) skipped
    # sequence 1 frame 2 (no robotic label at all, between labelled frames) is flagged too: binary and parts skip it as
    # no_instrument first; in types its 'Other' would make it a record, which the gap rule removes
    assert st["skip:annotation_gap"] == (2 if eid == "endovis2017_ris_types" else 1)
    assert st["skip:annotation_partial"] == 1 and "instrument_dataset_1/left_frames/frame002.png" not in by
    if eid == "endovis2017_ris_binary":
        assert {by[f"instrument_dataset_3/left_frames/frame{f:03d}.png"]["count"] for f in (0, 1, 3, 5)} == {2}
    # the listed frames must be the frames found: listing them passes, any other list raises
    ok = {"annotation_gaps": {1: {"Left_Prograsp_Forceps_labels": [2], "Maryland_Bipolar_Forceps_labels": [2]},
                              3: {"Right_Grasping_Retractor_labels": [2]}},
          "annotation_partial": {3: {"Right_Grasping_Retractor_labels": [4]}}}
    _run(eid, raw, **{**args, **ok})
    with pytest.raises(AdapterError, match="annotation_gaps"):
        _run(eid, raw, **{**args, **ok, "annotation_gaps": {3: {"Right_Grasping_Retractor_labels": [2]}}})
    with pytest.raises(AdapterError, match="annotation_partial"):
        _run(eid, raw, **{**args, **ok, "annotation_partial": {}})
    # skip_frames: a listed frame is skipped; a listed frame that is not on disk raises
    by2, st2 = _run(eid, raw, **{**args, "skip_frames": {3: [5]}})
    assert {r["frame"] for r in by2.values() if r["sequence"] == 3} == {0, 1, 3} and st2["skip:listed_frame"] == 1
    with pytest.raises(AdapterError, match="skip_frames"):
        _run(eid, raw, **{**args, "skip_frames": {3: [9]}})


# ---- colour check (endovis2017_colour: derives skip_frames) ------------------------------------------------------------------
def test_colour_bins_and_block_any():
    img = np.zeros((8, 12, 3), np.uint8)
    img[:4, :4] = (255, 0, 0)
    img[:4, 4:8] = [[(0, 32, 0)] * 2 + [(0, 0, 0)] * 2] * 4               # half of the block 32: mean 16 -> level 1
    img[4:, 8:] = (17, 40, 255)
    b = col.colour_bins(img)
    assert b.shape == (2, 3) and b.tolist() == [[15 * 256, 1 * 16, 0], [0, 0, 1 * 256 + 2 * 16 + 15]]
    m = np.zeros((8, 12), bool)
    m[5, 1] = True
    assert col.block_any(m).tolist() == [[False, False, False], [True, False, False]]


def test_colour_model_counts_robotic_against_unlabelled_blocks():
    bins = np.array([[[1, 1, 2, 3]], [[1, 2, 2, 3]]], np.int32)           # 2 frames of 1 x 4 blocks
    robotic = np.array([[[True, True, False, False]], [[True, False, False, False]]])
    other = np.array([[[False, False, False, True]], [[False, False, False, True]]])
    fit = np.array([True, True])
    P = col.colour_model(bins, robotic, other, fit)
    prior = 3 / 6                                                          # 3 robotic of the 6 counted blocks
    assert P[1] == pytest.approx((3 + 5 * prior) / (3 + 5)) and P[2] == pytest.approx(5 * prior / (3 + 5))
    assert P[3] == pytest.approx(prior)                                    # 'Other' blocks counted in neither
    P1 = col.colour_model(bins, robotic, other, np.array([True, False]))  # frame 1 left out of the fit
    assert P1[1] == pytest.approx((2 + 5 * 2 / 3) / (2 + 5)) and P1[2] == pytest.approx(5 * 2 / 3 / (1 + 5))


def test_colour_excess_scores_a_run_against_the_frames_outside_it():
    """The finding behind the second rule: sequence 4 frames 009-015 carry the same unlabelled object, and the first rule's
    median of +-6 neighbours rose with the run, so only its peak was listed. The median of the 40 frames around f does not
    move for a run of up to 20 frames."""
    U = np.full(80, 100.0)
    U[20:33] = 175.0                                                       # a 13-frame run of 1.5 T (T = 50)
    E, E6 = col.excess(U, 50.0), col.excess(U, 50.0, window=6)
    assert [f for f in range(80) if E[f] >= col.THRESHOLD] == list(range(20, 33)) and E[26] == pytest.approx(1.5)
    assert max(E6[20:33]) < col.THRESHOLD and E6[26] == 0.0               # +-6: the run is scored against itself
    U2 = np.full(80, 100.0)
    U2[30:50] = 175.0                                                      # a run of 20 frames is still listed in full
    assert [f for f in range(80) if col.excess(U2, 50.0)[f] >= col.THRESHOLD] == list(range(30, 50))
    assert col.excess(np.array([5.0]), 1.0).tolist() == [0.0]


def test_colour_baseline_window_shifts_at_the_edges():
    """Every frame is scored against 2 x WINDOW others: f - 20 ... f + 20 inside a sequence, the first or last 41 frames
    near its edges (shifted, not cut), all other frames of a sequence of 41 frames or fewer."""
    n, span = 225, 2 * col.WINDOW + 1
    for f in range(n):
        lo, hi = col.baseline_window(f, n)
        assert hi - lo == span and lo <= f < hi and 0 <= lo and hi <= n, f
        if col.WINDOW <= f < n - col.WINDOW:
            assert (lo, hi) == (f - col.WINDOW, f + col.WINDOW + 1)
    assert col.baseline_window(0, n) == col.baseline_window(col.WINDOW, n) == (0, span)
    assert col.baseline_window(n - 1, n) == col.baseline_window(n - 1 - col.WINDOW, n) == (n - span, n)
    assert {col.baseline_window(f, 30) for f in range(30)} == {(0, 30)} and col.baseline_window(0, 1) == (0, 1)


def _listed(E) -> list[int]:
    return [f for f, e in enumerate(E) if e >= col.THRESHOLD]


@pytest.mark.parametrize("start, length", [(0, 1), (0, 13), (0, 20), (3, 20), (19, 20), (100, 13), (100, 20), (186, 20),
                                           (205, 20), (212, 13), (224, 1)])
def test_colour_excess_lists_a_run_of_up_to_window_frames_anywhere(start, length):
    """The re-verifier's finding (2026-12-01): the merged second rule cut the 40-frame window at the sequence edges, so a
    run near an edge raised its own baseline (a 13-frame run at frames 0-12 was listed on 8 of its frames, a 20-frame run
    at 0-19 on 1). With the window shifted at the edges, a run of up to WINDOW frames of one excess is listed in full,
    with that excess, at the start, in the middle and at the end of a 225-frame sequence."""
    U = np.full(225, 100.0)
    U[start:start + length] = 175.0                                        # 1.5 T (T = 50) above the other frames
    E = col.excess(U, 50.0)
    assert _listed(E) == list(range(start, start + length))
    assert E[start:start + length] == pytest.approx([1.5] * length)


def test_colour_excess_edge_runs_score_as_mid_sequence_runs():
    """On a noisy baseline a run at either edge gets the excess the same run gets in the middle of the sequence: the
    window of every frame holds 40 frames, so the baseline is drawn from as many frames outside the run wherever it lies."""
    rng = np.random.default_rng(0)
    base = rng.normal(100.0, 4.0, 225)
    run = rng.normal(175.0, 4.0, 20)
    for length in (13, 20):
        mid, start, end = base.copy(), base.copy(), base.copy()
        mid[100:100 + length] = run[:length]
        start[:length] = run[:length]
        end[225 - length:] = run[:length]
        e_mid = col.excess(mid, 50.0)[100:100 + length]
        for U, sl in ((start, slice(0, length)), (end, slice(225 - length, 225))):
            e = col.excess(U, 50.0)[sl]
            assert min(e) >= col.THRESHOLD and np.median(e) == pytest.approx(np.median(e_mid), abs=0.1)


def test_colour_excess_runs_longer_than_the_window_can_hide():
    """The limit the docstring states: a run of more than WINDOW frames fills half of the window of its middle frames, so
    the baseline rises with it there (a 22-frame run in the middle of a sequence is not listed in full)."""
    U = np.full(225, 100.0)
    U[100:122] = 175.0
    listed = _listed(col.excess(U, 50.0))
    assert set(listed) < set(range(100, 122)) and 110 not in listed


def _colour_release(tmp: Path) -> tuple[Path, dict]:
    """One sequence of 30 frames with two grey instruments of equal area, A and B, labelled on every frame except: frame
    5, where A is unlabelled (named as a gap), and frame 20, where neither is (no robotic label: no_instrument). An
    unlabelled object of their colour, 1.5 times their area, is in view on frames 10-16; frame 25 is a byte copy of frame
    12 (labels too) and frames 26-29 are byte copies of frames 1-4."""
    raw = tmp / "ris_colour"
    d = raw / "instrument_dataset_1"
    folders = {"A": "Right_Prograsp_Forceps_labels", "B": "Left_Prograsp_Forceps_labels"}
    (d / "left_frames").mkdir(parents=True)
    for folder in folders.values():
        (d / "ground_truth" / folder).mkdir(parents=True)
    boxes = {"A": (100, 100, 500, 300), "B": (100, 500, 500, 700)}           # camera-window boxes, multiples of 4
    obj = (600, 400, 1200, 600)
    for f in range(25):
        a = np.zeros((1080, 1920, 3), np.uint8)
        a[Y0:Y0 + 1024, X0:X0 + 1280] = (170, 60, 60)
        a[Y0 + 1020, X0 + f] = (171, 60, 60)                               # one pixel per frame: no two frames equal
        for x0, y0, x1, y1 in list(boxes.values()) + ([obj] if 10 <= f <= 16 else []):
            a[Y0 + y0:Y0 + y1, X0 + x0:X0 + x1] = (128, 128, 128)
        Image.fromarray(a).save(d / "left_frames" / f"frame{f:03d}.png")
        for k, folder in folders.items():
            unlabelled = f == 20 or (f == 5 and k == "A")
            _label([] if unlabelled else [(*boxes[k], 10)]).save(d / "ground_truth" / folder / f"frame{f:03d}.png")
    for f in range(25, 30):
        src = 12 if f == 25 else f - 25
        for sub in ["left_frames"] + [f"ground_truth/{folder}" for folder in folders.values()]:
            (d / sub / f"frame{f:03d}.png").write_bytes((d / sub / f"frame{src:03d}.png").read_bytes())
    args = {"expected_folders": {1: sorted(folders.values())},
            "folder_types": {folder: "Prograsp Forceps" for folder in folders.values()}, "max_sequence": 8,
            "max_frame": 224, "value_tolerance": 1, "speck_px": 64, "min_area": 1000,
            "annotation_gaps": {1: {folders["A"]: [5]}}, "annotation_partial": {}}
    return raw, args


def test_colour_check_on_a_synthetic_release(tmp_path):
    raw, args = _colour_release(tmp_path)
    res = col.scores(raw, args, workers=1)
    r = res[0]
    assert r["seq"] == 1 and r["frames"] == list(range(30)) and r["T"] > 0
    E = dict(zip(r["frames"], r["E"]))
    assert all(E[f] == pytest.approx(1.5, abs=0.05) for f in range(10, 17))     # 1.5 instruments of unlabelled mass
    assert E[5] == pytest.approx(1.0, abs=0.05) and E[20] == pytest.approx(2.0, abs=0.05) and E[25] > 1.4
    assert max(E[f] for f in range(30) if f not in (5, 20, 25) and not 10 <= f <= 16) < 0.05
    # listed: the run. Frame 5 (named by the gap rule), 20 (no robotic label: no_instrument) and 25 (a byte copy of
    # frame 12) score as high, but the adapter skips them before skip_frames, so they are not listed; frames 26-29
    # (copies of 1-4) are byte copies too
    assert col.listed_frames(res, args) == {1: list(range(10, 17))}
    assert col.listed_frames(res, args, threshold=1.6) == {}
    assert col.listed_frames(res, {**args, "annotation_gaps": {}}) == {1: [5] + list(range(10, 17))}
    assert col.scores(raw, {**args, "exclude_sequences": [1]}, workers=1) == []      # as the adapter: never opened


def test_ris_exclude_sequences_and_type_mapping_check(tmp_path):
    raw, args = make_ris(tmp_path)
    by, st = _run("endovis2017_ris_binary", raw, **{**args, "exclude_sequences": [1]})
    assert set(by) == {"instrument_dataset_2/left_frames/frame000.png"} and st["skip:excluded_sequence:1"] == 1
    (raw / "_downloads" / "instrument_type_mapping.json").write_text(json.dumps({**TYPE_JSON, "Other": 8}))
    with pytest.raises(AdapterError, match="type_values"):
        _run("endovis2017_ris_types", raw, **args)


def make_kbd(tmp: Path) -> tuple[Path, dict]:
    raw = tmp / "kbd"
    s1 = raw / "kidney_dataset_1"
    (s1 / "left_frames").mkdir(parents=True)
    (s1 / "ground_truth").mkdir()
    (raw / "mappings.json").write_text(json.dumps({"Instrument_Occlusion": 10, "Other_Occlusion": 20, "Kidney": 255}))
    (s1 / "camera_calibration.txt").write_text(_cal_text(1068.39, long=True))    # long format of RIS 1's calibration
    labels = {0: [(100, 300, 600, 301, 255), (600, 300, 700, 301, 10), (700, 300, 750, 301, 20)],
              1: [(100, 300, 150, 301, 255)],                                     # 50 boundary px: below min_boundary_px
              2: [(200, 400, 201, 700, 255)]}
    for f, rects in labels.items():
        _frame((170, 90, 80), seed=f).save(s1 / "left_frames" / f"frame{f:03d}.png")
        _label(rects, "RGB" if f == 2 else "L").save(s1 / "ground_truth" / f"frame{f:03d}.png")
    (s1 / "left_frames" / "frame100.png").write_bytes(b"not a png")             # test portion: never opened
    s16 = raw / "kidney_dataset_16" / "left_frames"                             # test sequence: never opened
    s16.mkdir(parents=True)
    (s16 / "frame000.png").write_bytes(b"not a png")
    (raw / "download_log.jsonl").write_text("{}\n")
    sessions = _sessions(tmp, {1068.39: {"ris": [1], "kbd": [1]}})
    return raw, {"sessions": sessions, "workers": 1, "min_boundary_px": 100, "dilate_px": 3}


def test_kbd_boundary_dilation_occlusion_and_skips(tmp_path):
    raw, args = make_kbd(tmp_path)
    by, st = _run("endovis2017_kbd", raw, **args)
    assert set(by) == {"kidney_dataset_1/left_frames/frame000.png", "kidney_dataset_1/left_frames/frame002.png"}
    assert st["skip:no_visible_boundary"] == 1 and st["skipped_split:test"] == 2 and st["occluded_px_dropped"] == 150
    r0 = by["kidney_dataset_1/left_frames/frame000.png"]
    m0 = _map(r0)
    assert set(np.unique(m0)) == {0, 1} and m0[297:304, 100:600].all() and not m0[296, 300] and not m0[300, 650]
    assert r0["boxes"] == [[97.0, 297.0, 506.0, 7.0]] and r0["box_labels"] == ["kidney boundary"]
    assert r0["mask_values"] == {"1": "kidney boundary"} and r0["mask_labels"] == ["kidney boundary"] and r0["count"] is None
    assert r0["group"] == next(iter(args["sessions"])) and r0["split"] == "train" and r0["size"] == [1280, 1024]
    assert by["kidney_dataset_1/left_frames/frame002.png"]["boxes"] == [[197.0, 397.0, 7.0, 306.0]]


# ---- registry entries and ledger -----------------------------------------------------------------------------------------
def test_registry_entries():
    sessions = [ENTRIES[e]["adapter_args"]["sessions"] for e in ENTRIES]
    assert all(s == sessions[0] for s in sessions) and len(sessions[0]) == 7
    where = common.check_sessions(sessions[0])
    assert sorted(s for r, s in where if r == "ris") == list(range(1, 9))
    assert sorted(s for r, s in where if r == "kbd") == list(range(1, 16))
    assert where[("ris", 1)] == where[("ris", 2)] == where[("kbd", 1)] == where[("kbd", 2)]
    assert where[("ris", 4)] == where[("kbd", 5)] == where[("kbd", 14)] == where[("kbd", 15)]   # KBD 5: long file format
    assert where[("ris", 3)] == where[("ris", 5)] == where[("ris", 8)]                           # RIS 5: long file format
    assert len({where[("ris", n)] for n in range(1, 9)}) == 5 and len({where[("kbd", n)] for n in range(1, 16)}) == 4
    shared = ("expected_folders", "folder_types", "type_values", "max_sequence", "max_frame", "crop_box", "value_tolerance",
              "speck_px", "min_area", "jpeg_quality", "exclude_sequences", "gap_max_run", "partial_max_ratio",
              "partial_min_box_iou", "annotation_gaps", "annotation_partial", "skip_frames", "workers")
    for k in shared:
        assert ENTRIES["endovis2017_ris_parts"]["adapter_args"][k] == ENTRIES["endovis2017_ris_binary"]["adapter_args"][k], k
        assert ENTRIES["endovis2017_ris_types"]["adapter_args"][k] == ENTRIES["endovis2017_ris_binary"]["adapter_args"][k], k
    for e, entry in ENTRIES.items():
        a = entry["adapter_args"]
        assert entry["adapter"] == "custom" and a["holdout_frac"] == 0 and not a["status"].startswith(("PROPOSED", "WRITTEN"))
        assert entry["license"]["tier"] == "C" and entry["license"]["permission"] and entry["mmbu_source_risk"] == "nc_hidden_only"
        assert entry["split"]["use"] == ["train", "val"] and a["crop_box"] == list(common.CROP_BOX)
    assert {e: ENTRIES[e]["adapter_args"]["mode"] for e in RIS_IDS} == dict(zip(RIS_IDS, ris.MODES))
    assert ENTRIES["endovis2017_ris_binary"]["adapter_args"]["exclude_sequences"] == []       # sequence 1 is used
    types = ENTRIES["endovis2017_ris_types"]
    assert {v: k for k, v in types["adapter_args"]["type_values"].items()} == TYPE_JSON
    assert {lab["native"] for lab in types["labels"]} == set(TYPE_JSON)
    assert set(types["adapter_args"]["folder_types"].values()) == set(TYPE_JSON)
    parts = ENTRIES["endovis2017_ris_parts"]
    assert parts["adapter_args"]["part_values"] == {10: "shaft", 20: "wrist", 30: "claspers"}
    assert {lab["native"] for lab in parts["labels"]} == {"shaft", "wrist", "claspers"}
    assert [lab["native"] for lab in ENTRIES["endovis2017_ris_binary"]["labels"]] == ["instrument"]
    assert [lab["native"] for lab in ENTRIES["endovis2017_kbd"]["labels"]] == ["kidney boundary"]
    for e in RIS_IDS:
        files = ENTRIES[e]["adapter_args"]["expected_folders"]
        assert sorted(files) == list(range(1, 9)) and sum(len(v) for v in files.values()) == 25     # 4+3+2+3+3+4+2+4
    for e in ENTRIES:            # the pool plus the parent, under the uv launcher, within the 6-process cap of the node
        assert ENTRIES[e]["adapter_args"]["workers"] == 4, e


# the source annotation gaps the 2026-12-01 verification found: sequence 8's static retractor label is empty on these
# frames between identical labels, and sequence 5's vessel sealer label is empty on frame 213
SEQ8_RETRACTOR_GAPS = [35, 69, 72, 77, 80, 83, 86, 89, 91, 94, 97, 107, 112, 116, 119, 124, 127, 131]


def test_registry_lists_the_annotation_gaps():
    a = ENTRIES["endovis2017_ris_binary"]["adapter_args"]
    assert (a["gap_max_run"], a["partial_max_ratio"], a["partial_min_box_iou"]) == (3, 0.5, 0.5)
    gaps, partial, listed = a["annotation_gaps"], a["annotation_partial"], a["skip_frames"]
    assert gaps[8]["Right_Grasping_Retractor_labels"] == SEQ8_RETRACTOR_GAPS and 213 in gaps[5]["Vessel_Sealer_labels"]
    assert partial[8] == {"Bipolar_Forceps_labels": [66, 185], "Monopolar_Curved_Scissors_labels": [145]}
    for m in (gaps, partial):
        for seq, d in m.items():
            assert set(d) <= set(a["expected_folders"][seq]) and "Other_labels" not in d       # robotic instances only
            assert all(fs == sorted(set(fs)) and all(0 <= f <= a["max_frame"] for f in fs) for fs in d.values())
    flagged = {(s, f) for m in (gaps, partial) for s, d in m.items() for fs in d.values() for f in fs}
    assert all(fs == sorted(set(fs)) for fs in listed.values()) and sum(len(fs) for fs in listed.values()) == 54
    assert not flagged & {(s, f) for s, fs in listed.items() for f in fs}       # the colour list adds frames only
    # the second colour rule lists the whole sequence 4 run (009-015) that the first rule's +-6 baseline hid but for 015,
    # and keeps every frame of the first list
    first = {1: [139], 2: [85, 196], 3: [40, 43, 174], 4: [15], 5: [34, 100, 104, 105, 106, 138], 6: [33, 34, 101, 102],
             7: [42, 106, 107, 122, 168, 169, 182]}
    assert listed[4] == list(range(9, 16)) and all(set(fs) <= set(listed[s]) for s, fs in first.items())
    # with its window shifted at the sequence edges (2026-12-01) it also lists sequence 7 frames 000-003 and 006, which
    # the window cut at frame 0 had scored against the 26-frame stretch they open; 4/016 stays (E 0.82, registry notes)
    merged = {1: [139], 2: [85, 178, 179, 180, 196], 3: [39, 40, 42, 43, 174], 4: list(range(9, 16)),
              5: [34, 100, 104, 105, 106, 132, 133, 137, 138], 6: [25, 33, 34, 100, 101, 102],
              7: [4, 8, 9, 11, 42, 106, 107, 122, 167, 168, 169, 171, 179, 180, 182], 8: [178]}
    added = {(s, f) for s, fs in listed.items() for f in fs} - {(s, f) for s, fs in merged.items() for f in fs}
    assert all(set(fs) <= set(listed[s]) for s, fs in merged.items()) and added == {(7, 0), (7, 1), (7, 2), (7, 3), (7, 6)}
    assert 16 not in listed[4]


@pytest.mark.parametrize("eid", list(ENTRIES))
def test_ledger_rows_match_the_permission(eid):
    """The decision state, not the stamp: the row carries the entry's licence fields (tier C with the organizers' written
    permission, terms_hash of the YAML), and while it is approved it passes the download gate. A re-stamp by the user
    (another date or author) or a row set back to pending leaves this test valid."""
    row, entry = load_ledger()[eid], ENTRIES[eid]
    lic = entry["license"]
    assert row["tier"] == lic["tier"] == "C" and row["permission"] == lic["permission"] and lic["permission"]
    assert (row["redistribution_ok"], row["derivatives_ok"], row["commercial_ok"]) == ("False", "False", "False")
    assert row["terms_hash"] == terms_hash(entry)
    assert row["status"] in ("approved", "pending")
    if row["status"] == "approved":
        assert_dataset_approved(eid)


# ---- real data (skipped when the release or its cache is not on disk) ----------------------------------------------------
RIS_RAW = raw_dir(ENTRIES["endovis2017_ris_binary"])
KBD_RAW = raw_dir(ENTRIES["endovis2017_kbd"])


@pytest.mark.skipif(not (RIS_RAW / "instrument_dataset_8").is_dir() or not (KBD_RAW / "kidney_dataset_15").is_dir(),
                    reason="EndoVis 2017 releases not on disk")
def test_real_layout_and_sessions():
    a = ENTRIES["endovis2017_ris_binary"]["adapter_args"]
    seqs = sorted(p.name for p in RIS_RAW.iterdir() if p.name.startswith("instrument_dataset"))
    assert seqs == sorted(f"instrument_dataset_{n}" for n in range(1, 9))
    for n in range(1, 9):
        d = RIS_RAW / f"instrument_dataset_{n}"
        assert sorted(p.name for p in (d / "ground_truth").iterdir()) == sorted(a["expected_folders"][n])
        assert len(list((d / "left_frames").glob("frame*.png"))) == 225 and not (d / "right_frames").exists()
        common.session_group(a["sessions"], "ris", n, d)
    for n in range(1, 16):
        d = KBD_RAW / f"kidney_dataset_{n}"
        assert len(list((d / "left_frames").glob("frame*.png"))) == 100 == len(list((d / "ground_truth").glob("frame*.png")))
        assert not (d / "right_frames").exists()
        common.session_group(a["sessions"], "kbd", n, d)
    assert json.loads((RIS_RAW / "_downloads" / "instrument_type_mapping.json").read_text()) == TYPE_JSON
    assert json.loads((RIS_RAW / "mappings.json").read_text()) == PARTS_JSON
    for name in ("instrument_1_4_training.zip", "instrument_5_8_training.zip", "instrument_dataset_1.zip"):
        lines = [ln.split("\t") for ln in (RIS_RAW / "_downloads" / f"{name}.members.txt").read_text().splitlines()
                 if not ln.startswith("#")]
        kept = [n for k, _, n in lines if k == "keep"]
        assert kept and all("right_frames" not in n for n in kept)
        assert all(n.endswith("mappings.json") or n.endswith("camera_calibration.txt") or
                   int(Path(n).stem[5:]) <= 224 for n in kept)


@pytest.mark.skipif(not all((RIS_RAW / "_downloads" / n).is_file()
                            for n in ("instrument_1_4_training.zip", "instrument_dataset_1.zip")),
                    reason="EndoVis 2017 RIS archives not on disk")
def test_real_fixed_zip_repeats_sequence_1():
    """The file behind the organizers' 'instrument_1_training_FIXED.zip' link holds sequence 1 exactly as the 1-4 training
    archive does (central directories only: names, sizes, CRC-32, dates), and the only members dated 2017-08-23 are the
    all-zero images of the organizers' correction (Left_Prograsp_Forceps_labels 000-095, Maryland_Bipolar_Forceps_labels
    096-224). Extraction therefore leaves one copy of sequence 1 on disk."""
    import zipfile
    with zipfile.ZipFile(RIS_RAW / "_downloads" / "instrument_1_4_training.zip") as za, \
            zipfile.ZipFile(RIS_RAW / "_downloads" / "instrument_dataset_1.zip") as zb:
        a = {i.filename: (i.file_size, i.CRC, i.date_time) for i in za.infolist()
             if i.filename.startswith("instrument_dataset_1/") and not i.is_dir()}
        b = {i.filename: (i.file_size, i.CRC, i.date_time) for i in zb.infolist() if not i.is_dir()}
    assert a == b and len(a) == 1351
    fixed = {n for n, (_, _, dt) in a.items() if dt[:3] == (2017, 8, 23)}
    expect = {f"instrument_dataset_1/ground_truth/Left_Prograsp_Forceps_labels/frame{f:03d}.png" for f in range(96)} | \
        {f"instrument_dataset_1/ground_truth/Maryland_Bipolar_Forceps_labels/frame{f:03d}.png" for f in range(96, 225)}
    assert fixed == expect and {a[n][0] for n in fixed} == {2090}


def test_sessions_shared_with_endovis2018_never_held_out():
    """EndoVis 2018 RSS (endovis2018_rss, holdout 0) trains on frames that repeat KBD 3, 4 and 11 frames 000-099 pixel for
    pixel and KBD 2 nearly (its split.notes; endovis2017_kbd split.notes), so no session of these entries may hold out:
    every group of every entry is train."""
    for eid, e in ENTRIES.items():
        where = common.check_sessions(e["adapter_args"]["sessions"])
        ctx = Context(entry=e, raw=Path("."), work=Path("."), args=e["adapter_args"])
        assert {ctx.assign(g) for g in set(where.values())} == {"train"}, eid
        if eid == "endovis2017_kbd":
            assert {ctx.assign(where[("kbd", s)]) for s in (2, 3, 4, 11)} == {"train"}


@pytest.mark.parametrize("eid", list(ENTRIES))
def test_real_cache_matches_verified_counts(eid):
    cache = compact_root() / eid / "manifest.json"
    if not cache.is_file():
        pytest.skip("compact cache not built")
    man = json.loads(cache.read_text())
    vc = ENTRIES[eid]["adapter_args"]["verified_counts"]
    assert man["records"] == sum(vc["records"].values())
    recs = [json.loads(ln) for ln in (compact_root() / eid / "records.jsonl").read_text().splitlines()]
    assert Counter(r["split"] for r in recs) == Counter(vc["records"])
    assert Counter(r["group"] for r in recs) == Counter(vc["groups"])
    labs = Counter(lab for r in recs for lab in set(r.get("mask_labels") or []) | set(r.get("box_labels") or []))
    for native in (lab["native"] for lab in ENTRIES[eid]["labels"]):
        assert labs[native] == vc["per_label_records"][native], native
    assert Counter(int(r["sequence"]) for r in recs) == Counter({int(k): v for k, v in vc["per_sequence"].items()})
    rel = [r["relpath"] for r in recs]
    assert len(set(rel)) == len(rel)                                   # one record per frame (one copy of sequence 1)
    if eid in RIS_IDS:                                                 # sequence 6 frame 001 is a byte copy of frame 000
        assert "instrument_dataset_6/left_frames/frame000.png" in rel
        assert "instrument_dataset_6/left_frames/frame001.png" not in rel
    assert all(r["official_split"] == "train" and r["split"] == "train" for r in recs)


@pytest.mark.parametrize("eid", RIS_IDS)
def test_real_cache_leaves_out_the_annotation_gaps(eid):
    """No frame the gap rules or skip_frames name is in the cache, in particular the verifier's sequence 8 frames and
    sequence 5 frame 213; the frames around the sequence 8 gaps stay (binary: the retractor counted, count 3)."""
    cache = compact_root() / eid / "records.jsonl"
    if not cache.is_file():
        pytest.skip("compact cache not built")
    a = ENTRIES[eid]["adapter_args"]
    out = {(s, f) for m in (a["annotation_gaps"], a["annotation_partial"]) for s, d in m.items()
           for fs in d.values() for f in fs} | {(s, f) for s, fs in a["skip_frames"].items() for f in fs}
    recs = {(int(r["sequence"]), int(r["frame"])): r for r in map(json.loads, cache.read_text().splitlines())}
    assert not set(recs) & out
    assert not set(recs) & {(8, f) for f in SEQ8_RETRACTOR_GAPS} and (5, 213) not in recs
    around = [(8, f) for f in (34, 36, 68, 70, 71, 73, 130, 132)]
    assert all(k in recs for k in around)
    if eid == "endovis2017_ris_binary":
        assert {recs[k]["count"] for k in around} == {3} and all(recs[k]["detection_ok"] for k in around)


@pytest.mark.skipif(not (RIS_RAW / "instrument_dataset_8" / "ground_truth" / "Right_Grasping_Retractor_labels").is_dir(),
                    reason="EndoVis 2017 RIS release not on disk")
def test_real_sequence8_retractor_label_gaps():
    """The source defect, read numerically (tier C: no image is viewed): after the adapter's label cleaning, sequence 8's
    Right_Grasping_Retractor_labels is empty on each listed frame and holds a label of the same area (90,631 or 91,532
    px) on the frames on both sides."""
    a = ENTRIES["endovis2017_ris_binary"]["adapter_args"]
    d = RIS_RAW / "instrument_dataset_8" / "ground_truth" / "Right_Grasping_Retractor_labels"

    def area(f: int) -> int:
        g, _ = common.read_gray_window(d / f"frame{f:03d}.png")
        m, _ = ris.remove_specks(ris.snap(g, ris.PART_VALUES, a["value_tolerance"]), a["speck_px"])
        return int((m > 0).sum())
    for f in SEQ8_RETRACTOR_GAPS:
        before, here, after = area(f - 1), area(f), area(f + 1)
        assert here == 0 and before == after and before in (90631, 91532), (f, before, here, after)
