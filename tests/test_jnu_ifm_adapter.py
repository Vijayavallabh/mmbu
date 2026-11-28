"""JNU-IFM adapter (data_engine/adapters/custom/jnu_ifm.py) on a synthetic release: frame-category and structure records,
speck removal and the frame-label / mask consistency check, byte-identical frames, patient groups, layout guards (no
other entry, no unlisted video, mask_enhance never opened), and the two registry entries."""
import copy
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import jnu_ifm as m
from data_engine.registry.ledger import DATASETS

STRUCT = yaml.safe_load((DATASETS / "jnu_ifm_structures.yaml").read_text())
CATEG = yaml.safe_load((DATASETS / "jnu_ifm_frame_category.yaml").read_text())
W, H = 40, 32
VIDEOS = {"01": ["20190830T115515", "20190830T115602"], "02": ["20190904T101559"]}


def _img(path: Path, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.random.default_rng(seed).integers(0, 256, (H, W), dtype=np.uint8)).save(path)


def _mask(path: Path, sp=None, head=None, specks=()) -> None:
    a = np.zeros((H, W), np.uint8)
    if head:
        x0, y0, x1, y1 = head
        a[y0:y1, x0:x1] = 8
    if sp:
        x0, y0, x1, y1 = sp
        a[y0:y1, x0:x1] = 7
    for x, y, v in specks:
        a[y, x] = v
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(path)


SP, HEAD = (2, 2, 14, 10), (10, 12, 36, 30)      # 96 px and 468 px rectangles


def _video(root: Path, v: str, frames: dict, seed0: int) -> None:
    """frames: {frame: (code, sp, head, specks)}; writes image/, mask/, mask_enhance/ (garbage) and frame_label.csv with
    an unnamed, shuffled index column and CRLF line ends, as in the release."""
    d = root / v
    rows = [",frame_id,frame_label"]
    for k, (f, (code, sp, head, specks)) in enumerate(frames.items()):
        _img(d / "image" / f"{v}_{f}.png", seed0 + k)
        _mask(d / "mask" / f"{v}_{f}_mask.png", sp, head, specks)
        rows.append(f"{(k * 7) % 11},{f},{code}")
    (d / "mask_enhance").mkdir(parents=True, exist_ok=True)
    (d / "mask_enhance" / "not_a_png.png").write_bytes(b"never opened")
    (d / "frame_label.csv").write_bytes(("\r\n".join(rows) + "\r\n").encode())


def make_raw(tmp: Path) -> Path:
    raw = tmp / "raw"
    root = raw / "us_data"
    _video(root, "20190830T115515", {9: ("3", None, None, ()), 19: ("4", SP, None, [(39, 0, 8)]),
                                     29: ("6", SP, HEAD, [(0, 31, 7)])}, 10)
    _video(root, "20190830T115602", {0: ("5", None, HEAD, ()), 10: ("3", None, None, [(20, 0, 7)])}, 20)
    _video(root, "20190904T101559", {0: ("6", SP, HEAD, ()), 1: ("6", SP, HEAD, ())}, 30)
    v = root / "20190904T101559"                                   # frame 1 = a byte-identical copy of frame 0
    (v / "image" / "20190904T101559_1.png").write_bytes((v / "image" / "20190904T101559_0.png").read_bytes())
    (raw / "_downloads").mkdir()
    (raw / "_downloads" / "readme.txt").write_text("readme")
    return raw


def _entry(base: dict, **args) -> dict:
    e = copy.deepcopy(base)
    e["adapter_args"]["patient_videos"] = copy.deepcopy(VIDEOS)
    e["adapter_args"].pop("expected_counts", None)
    e["adapter_args"].pop("skip_frames", None)             # the release's list names frames this synthetic set lacks
    e["adapter_args"].update(args)
    return e


def _run(raw: Path, entry: dict):
    st = Counter()
    recs = list(iter_dataset(entry, raw, raw.parent / "work", st, source="raw"))
    return {(r["video"], r["frame"]): r for r in recs}, st


def test_frame_category_records(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw, _entry(CATEG))
    assert sorted(by) == [("20190830T115515", 9), ("20190830T115515", 19), ("20190830T115515", 29),
                          ("20190830T115602", 0), ("20190830T115602", 10), ("20190904T101559", 0)]
    assert by[("20190830T115515", 9)]["labels"] == ["None"] and by[("20190830T115515", 19)]["labels"] == ["OnlySP"]
    assert by[("20190830T115602", 0)]["labels"] == ["OnlyHead"] and by[("20190904T101559", 0)]["labels"] == ["SP+Head"]
    assert {r["group"] for k, r in by.items() if k[0] != "20190904T101559"} == {"patient01"}
    assert by[("20190904T101559", 0)]["group"] == "patient02"
    assert {r["official_split"] for r in by.values()} == {"train"} and all(r["size"] == [W, H] for r in by.values())
    assert all(r["mask"] is None and not r["boxes"] for r in by.values())        # classification only
    assert st["skip:duplicate_frame"] == 1 and st["frames_with_specks"] == 3 and st["mask_specks_erased"] == 3
    assert not st.get("skip:label_mask_conflict") and not st.get("invalid_records")


def test_structures_records_masks_and_boxes(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw, _entry(STRUCT))
    assert sorted(by) == [("20190830T115515", 19), ("20190830T115515", 29), ("20190830T115602", 0),
                          ("20190904T101559", 0)]                          # None frames give no record
    r = by[("20190830T115515", 29)]
    assert r["labels"] == r["mask_labels"] == ["Head", "SP"] and r["mask_values"] == {"7": "SP", "8": "Head"}
    assert r["boxes"] == [[2.0, 2.0, 12.0, 8.0], [10.0, 12.0, 26.0, 18.0]] and r["box_labels"] == ["SP", "Head"]
    lm = np.asarray(Image.open(r["mask"]))
    assert Path(r["mask"]).parent == raw / "_derived" / "masks_a64" and lm[31, 0] == 0      # the speck is erased
    assert set(np.unique(lm)) == {0, 7, 8} and r["count"] == 2
    clean = by[("20190830T115602", 0)]                                     # no speck: the raw mask is used
    assert clean["mask"] == str(raw / "us_data" / "20190830T115602" / "mask" / "20190830T115602_0_mask.png")
    assert clean["mask_values"] == {"8": "Head"} and clean["box_labels"] == ["Head"]
    assert by[("20190830T115515", 19)]["mask_values"] == {"7": "SP"}       # the one-pixel Head speck is erased
    assert st["skip:no_structure"] == 2 and st["boxes"] == 6


def test_label_mask_conflict_yields_no_record_in_either_mode(tmp_path):
    raw = make_raw(tmp_path)
    _mask(raw / "us_data" / "20190830T115602" / "mask" / "20190830T115602_10_mask.png", sp=SP)   # None, but a real SP
    for base in (CATEG, STRUCT):
        by, st = _run(raw, _entry(base))
        assert ("20190830T115602", 10) not in by and st["skip:label_mask_conflict"] == 1


def test_duplicate_copies_that_disagree_yield_nothing(tmp_path):
    raw = make_raw(tmp_path)
    v = raw / "us_data" / "20190904T101559"
    _mask(v / "mask" / "20190904T101559_1_mask.png", sp=(20, 0, 32, 8), head=HEAD)   # the copy's SP elsewhere
    by, st = _run(raw, _entry(CATEG))
    assert ("20190904T101559", 0) not in by and ("20190904T101559", 1) not in by
    assert st["skip:duplicate_conflict"] == 2 and not st.get("skip:duplicate_frame")


def test_listed_overlay_frames_yield_nothing_and_are_never_read(tmp_path):
    raw = make_raw(tmp_path)
    v1, v2 = raw / "us_data" / "20190830T115515", raw / "us_data" / "20190904T101559"
    (v2 / "image" / "20190904T101559_0.png").write_bytes((v1 / "image" / "20190830T115515_29.png").read_bytes())
    _mask(v2 / "mask" / "20190904T101559_0_mask.png", specks=[(5, 5, 9)])    # a copy across patients, an invalid value
    with pytest.raises(AdapterError):
        _run(raw, _entry(CATEG))                                             # read: the frame stops the adapter
    skip = {"20190904T101559": [0], "20190830T115515": [19]}
    for base in (CATEG, STRUCT):
        by, st = _run(raw, _entry(base, skip_frames=skip))
        assert ("20190904T101559", 0) not in by and ("20190830T115515", 19) not in by
        assert ("20190904T101559", 1) in by and ("20190830T115515", 29) in by    # the unlisted frames are kept
        assert st["skip:listed_overlay"] == 2 and not st.get("skip:duplicate_frame")
    with pytest.raises(AdapterError, match="not on disk"):                     # a stale list raises
        _run(raw, _entry(CATEG, skip_frames={"20190904T101559": [0, 9]}))
    with pytest.raises(AdapterError, match="twice"):
        _run(raw, _entry(CATEG, skip_frames={"20190904T101559": [0, 0]}))


def test_copies_across_patients_raise(tmp_path):
    raw = make_raw(tmp_path)
    src = raw / "us_data" / "20190830T115515" / "image" / "20190830T115515_29.png"           # patient 01
    dst = raw / "us_data" / "20190904T101559" / "image" / "20190904T101559_0.png"            # patient 02
    dst.write_bytes(src.read_bytes())
    with pytest.raises(AdapterError, match="different patients"):
        _run(raw, _entry(CATEG))


def test_expected_counts_are_checked(tmp_path):
    raw = make_raw(tmp_path)
    _run(raw, _entry(CATEG, expected_counts={"None": 2, "OnlySP": 1, "OnlyHead": 1, "SP+Head": 3}))
    _run(raw, _entry(STRUCT, expected_counts={"videos": 3, "frames": 7, "patients": 2}))
    with pytest.raises(AdapterError, match="expected_counts"):
        _run(raw, _entry(CATEG, expected_counts={"None": 2, "OnlySP": 1, "OnlyHead": 1, "SP+Head": 2}))
    with pytest.raises(AdapterError, match="unknown expected_counts key"):
        _run(raw, _entry(STRUCT, expected_counts={"cases": 3}))


@pytest.mark.parametrize("damage", ["extra_top", "extra_in_video", "unlisted_video", "missing_video", "stray_image",
                                    "no_row", "no_mask", "bad_code", "bad_value", "dup_row", "part_file"])
def test_layout_drift_raises(tmp_path, damage):
    raw = make_raw(tmp_path)
    root = raw / "us_data"
    v = root / "20190830T115515"
    entry = _entry(CATEG)
    if damage == "extra_top":
        (root / "test").mkdir()
    elif damage == "extra_in_video":
        (v / "notes.txt").write_text("x")
    elif damage == "unlisted_video":
        _video(root, "20190905T101010", {0: ("3", None, None, ())}, 40)
    elif damage == "missing_video":
        entry["adapter_args"]["patient_videos"]["03"] = ["20190906T105145"]
    elif damage == "stray_image":
        _img(v / "image" / "20190830T115515_39.png", 99)
    elif damage == "no_row":
        lines = (v / "frame_label.csv").read_bytes().split(b"\r\n")
        (v / "frame_label.csv").write_bytes(b"\r\n".join(lines[:-2] + [b""]))
    elif damage == "no_mask":
        (v / "mask" / "20190830T115515_9_mask.png").unlink()
    elif damage == "bad_code":
        (v / "frame_label.csv").write_bytes((v / "frame_label.csv").read_bytes().replace(b",9,3", b",9,7"))
    elif damage == "bad_value":
        _mask(v / "mask" / "20190830T115515_9_mask.png", specks=[(5, 5, 9)])
    elif damage == "dup_row":
        (v / "frame_label.csv").write_bytes((v / "frame_label.csv").read_bytes() + b"9,9,3\r\n")
    else:
        (v / "image" / "20190830T115515_9.png").rename(v / "image" / "20190830T115515_9.png.part")
    with pytest.raises(AdapterError):
        _run(raw, entry)


def test_mask_enhance_is_never_listed(tmp_path, monkeypatch):
    raw = make_raw(tmp_path)
    listed = []
    real = Path.iterdir

    def spy(self):
        listed.append(self.name)
        return real(self)
    monkeypatch.setattr(Path, "iterdir", spy)
    _run(raw, _entry(STRUCT))
    assert "mask_enhance" not in listed and "image" in listed


def test_no_usable_split_reads_nothing(tmp_path):
    e = _entry(CATEG)
    e["split"]["use"] = ["val"]
    by, st = _run(tmp_path / "missing_raw", e)                   # the raw dir is never listed
    assert not by and st["skipped_split:train"] == 1


def test_clean_mask_unit():
    a = np.zeros((10, 10), np.uint8)
    a[1:5, 1:5] = 7
    a[8, 8] = 7
    a[0, 9] = 8
    out, erased = m.clean_mask(a, {7, 8}, 2)
    assert erased == 2 and out[8, 8] == 0 and out[0, 9] == 0 and (out == 7).sum() == 16
    with pytest.raises(AdapterError):
        m.clean_mask(a + (a == 0) * 3, {7, 8}, 2)                 # value 3 is not a structure


def test_registry_entries():
    sa, ca = STRUCT["adapter_args"], CATEG["adapter_args"]
    for e in (STRUCT, CATEG):
        a = e["adapter_args"]
        assert e["adapter"] == "custom" and e["source"]["download_group"] == "jnu_ifm" and e["split"]["use"] == ["train"]
        assert a["status"].startswith("WRITTEN 2026-11-27") and a["root"] == "us_data"
        assert a["never_read"] == ["<video>/mask_enhance/"] and a["min_area"] == 64 and a["dup_min_iou"] == 0.5
    assert sa["patient_videos"] == ca["patient_videos"] and sa["label_values"] == ca["label_values"]
    assert sa["mask_values"] == ca["mask_values"] == {"7": "SP", "8": "Head"}
    assert {lab["native"] for lab in STRUCT["labels"]} == set(sa["mask_values"].values())
    assert {lab["native"] for lab in CATEG["labels"]} == set(ca["label_values"].values()) == set(ca["expected_counts"])
    assert sum(ca["expected_counts"].values()) == sa["expected_counts"]["frames"] == 6224
    pv = sa["patient_videos"]
    assert len(pv) == sa["expected_counts"]["patients"] == 51
    assert sum(len(v) for v in pv.values()) == sa["expected_counts"]["videos"] == 78
    assert sorted(m.patient_of_video(pv).values()) == sorted(f"{int(p):02d}" for p, vs in pv.items() for _ in vs)
    ctx = Context(STRUCT, Path("."), Path("."), sa)
    held = sorted(p for p in pv if ctx.assign(f"patient{int(p):02d}") == "holdout")
    assert held == ["04", "07", "19", "29", "31"]                 # split.notes (419 frames)
    assert {t["type"] for t in STRUCT["tasks"]} == {"grounded_mask", "grounded_box", "detection"}
    assert {t["type"] for t in CATEG["tasks"]} == {"ungrounded_classification"}
    frames = [0, 9, 19, 29, 39, 49, 59, 69, 79]                   # the toast frames (audit 2026-11-28; module docstring)
    assert sa["skip_frames"] == ca["skip_frames"] == {"20190904T101559": frames, "20190918T123437": frames}
    assert len(m.skip_list(sa["skip_frames"])) == 18
    assert "20190904T101559" in pv["02"] and "20190918T123437" in pv["14"]
    assert not {"02", "14"} & set(held)                          # the skip list leaves the holdout as it was
