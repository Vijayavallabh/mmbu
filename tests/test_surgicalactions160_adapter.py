"""SurgicalActions160 adapter: the registry entry agrees with the module (folders, natives, frame picks, drop list, measured
counts), a synthetic release (anamorphic mpeg4 clips in class folders) gives the expected frame records, groups, content-
filter drops and cross-entry drops, and malformed or partial raw trees stop the adapter before any clip is opened. While
the raw download is on disk, the real listing and stream frame counts are checked too."""
import copy
import shutil
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset, raw_available
from data_engine.adapters.custom import surgicalactions160 as m
from data_engine.download import raw_dir

ENTRY = yaml.safe_load((Path(__file__).resolve().parents[1] /
                        "data_engine/registry/datasets/surgicalactions160.yaml").read_text())
NATIVES = [lab["native"] for lab in ENTRY["labels"]]
README_CLASSES = ["Abdominal access", "Injection", "Cutting", "Blunt dissection", "Dissection (thermal)", "Irrigation",
                  "Coagulation", "Suction", "Needle positioning", "Needle puncture", "Knot pushing", "Knotting",
                  "Thread cut", "Sling-In", "Endobag-In", "Endobag-Out"]       # README.txt '01:' ... '16:'
FILTERED = {"01_10": 1, "14_07": 1, "15_08": 1}       # content_filter_evidence: 01_10 f005, 14_07 f012, 15_08 f037


def _ids() -> set[str]:
    return {f"{n:02d}_{c:02d}" for n in range(1, 17) for c in range(1, 11)}


def test_registry_entry_matches_module():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "surgicalactions160"
    assert ENTRY["split"]["official"].startswith("none") and ENTRY["split"]["use"] == ["train"]
    assert ENTRY["split"]["group_key"] == "clip_id" and a["split_default"] == "train" and "split_from" not in a
    assert float(a["holdout_frac"]) == 0 and a["holdout_namespace"] is None
    lv = a["label_values"]
    assert list(lv.values()) == NATIVES == README_CLASSES
    assert [k[:2] for k in lv] == [f"{n:02d}" for n in range(1, 17)] and all(m.FOLDER.match(k) for k in lv)
    assert a["clips_per_class"] == 10 and a["frames_per_clip"] == 5 and a["jpeg_quality"] == 95
    assert set(a["content_filter"]) == m.FILTER_KEYS
    ctx = Context(ENTRY, Path("/nonexistent"), Path("/nonexistent"), a)
    assert ctx.group("07_coagulation/07_03.mp4#f062") == "07_03"
    with pytest.raises(AdapterError):
        ctx.group("_derived/frames/07_03/07_03_f062.jpg")         # only the clip#frame relpath is a record relpath
    drop = m.drop_plan(a["drop_clips"], _ids())
    assert len(drop) == 11 and all("held-out group" in r and "same scene" in r for r in drop.values())
    mc = a["measured_counts"]
    assert mc["holdout"] == {} and list(mc["train"]) == NATIVES
    lost = Counter(c[:2] for c in drop)
    expect = {nat: 5 * (10 - lost[f"{i + 1:02d}"]) - sum(v for c, v in FILTERED.items() if c[:2] == f"{i + 1:02d}")
              for i, nat in enumerate(NATIVES)}
    assert mc["train"] == expect and sum(expect.values()) == 742
    assert not set(FILTERED) & set(drop)


def test_pick_frames_and_display_size():
    assert m.pick_frames(125, 5) == [12, 37, 62, 87, 112]
    assert m.pick_frames(50, 5) == [5, 15, 25, 35, 45]
    assert m.pick_frames(94, 5) == [9, 28, 47, 65, 84]
    assert m.pick_frames(125, 1) == [62] and m.pick_frames(50, 1) == [25]           # the centre frame (paper keyframe)
    assert m.pick_frames(5, 5) == [0, 1, 2, 3, 4]
    for n, k in ((4, 5), (10, 0)):
        with pytest.raises(AdapterError):
            m.pick_frames(n, k)
    assert m.display_size(320, 240, Fraction(4, 3)) == (427, 240)
    assert m.display_size(320, 240, None) == (320, 240) and m.display_size(320, 240, Fraction(3, 4)) == (320, 320)


def test_drop_plan_rejects_bad_lists():
    present = {"01_01", "02_02"}
    assert m.drop_plan(None, present) == {} and m.drop_plan({"02_02": "why"}, present) == {"02_02": "why"}
    for bad, msg in (({"2_2": "x"}, "not a clip id"), ({"01_01": ""}, "no reason"), ({"03_01": "x"}, "not on disk")):
        with pytest.raises(AdapterError, match=msg):
            m.drop_plan(bad, present)


# ---- synthetic release ------------------------------------------------------------------------------------------------
W, H, N = 32, 24, 12          # coded size (display 43 x 24 with SAR 4:3) and frames per clip; 3 picks: frames 2, 6, 10
CLASSES = {"01_abdominal_access": "Abdominal access", "02_injection": "Injection", "14_sling-in": "Sling-In"}


def _entry(**args) -> dict:
    """The registry entry reduced to three classes, with small clip and frame counts and no real drop list."""
    e = copy.deepcopy(ENTRY)
    e["labels"] = [lab for lab in e["labels"] if lab["native"] in CLASSES.values()]
    keep = {"split_default", "group_from", "holdout_frac", "holdout_namespace", "jpeg_quality", "content_filter"}
    e["adapter_args"] = {k: v for k, v in e["adapter_args"].items() if k in keep} | \
        {"label_values": dict(CLASSES), "clips_per_class": 2, "frames_per_clip": 3} | args
    return e


def _level(i: int) -> int:
    return 30 + 17 * i                                             # grey level of the marker block of frame i


def _frame(i: int, uniform: bool) -> np.ndarray:
    if uniform:
        return np.full((H, W, 3), 128, dtype=np.uint8)
    a = np.random.default_rng(i).integers(0, 255, (H, W, 3), dtype=np.uint8)
    a[: H // 2, : W // 2] = _level(i)                              # the top-left quarter encodes the frame index
    return a


def _video(path: Path, n: int = N, uniform: tuple[int, ...] = ()) -> None:
    import av
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as c:
        s = c.add_stream("mpeg4", rate=25)
        s.width, s.height, s.pix_fmt, s.bit_rate = W, H, "yuv420p", 4_000_000
        s.codec_context.sample_aspect_ratio = Fraction(4, 3)
        for i in range(n):
            frame = av.VideoFrame.from_ndarray(_frame(i, i in uniform), format="rgb24")
            frame.pts, frame.time_base = i, Fraction(1, 25)
            for pkt in s.encode(frame):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    raw = tmp_path_factory.mktemp("sa160")
    (raw / "README.txt").write_text("SurgicalActions160 v1.0 data set\n")
    (raw / "_downloads").mkdir()
    (raw / "_downloads" / "SurgicalActions160.zip.done").write_text("{}")
    _video(raw / "01_abdominal_access" / "01_01.mp4")
    _video(raw / "01_abdominal_access" / "01_02.mp4", uniform=(6,))   # the middle pick is blank: content filter
    _video(raw / "02_injection" / "02_01.mp4")
    (raw / "02_injection" / "02_02.mp4").write_bytes(b"listed in drop_clips: never opened")
    _video(raw / "14_sling-in" / "14_01.mp4")
    _video(raw / "14_sling-in" / "14_02.mp4")
    return raw


def test_end_to_end_records(release):
    st = Counter()
    e = _entry(drop_clips={"02_02": "lapgyn4 held-out group case:0 (test)"})
    recs = list(iter_dataset(e, release, stats=st, source="raw"))
    assert st["invalid_records"] == 0 and st["records"] == len(recs) == 14
    assert st["skip:cross_entry_holdout_match"] == 1 and st["clips_dropped:Injection"] == 1
    assert st["skip:uninformative:Abdominal access"] == 1 and not any(k.startswith("clips_without_frames") for k in st)
    assert st["clips"] == 5 and st["clip_frames"] == 5 * N and st["frames_written"] == 15
    assert st["clip:32x24:sar4/3"] == 5
    by = {r["relpath"]: r for r in recs}
    assert sorted(by) == sorted(
        [f"01_abdominal_access/01_01.mp4#f{i:03d}" for i in (2, 6, 10)] +
        [f"01_abdominal_access/01_02.mp4#f{i:03d}" for i in (2, 10)] +
        [f"02_injection/02_01.mp4#f{i:03d}" for i in (2, 6, 10)] +
        [f"14_sling-in/{c}.mp4#f{i:03d}" for c in ("14_01", "14_02") for i in (2, 6, 10)])
    for rel, r in by.items():
        folder, clip = rel.split("/")[0], rel.split("/")[1][:5]
        i = int(rel[-3:])
        assert r["labels"] == [CLASSES[folder]] and r["group"] == clip and r["split"] == "train"
        assert r["official_split"] == "train" and r["size"] == [43, 24] and r["dataset_id"] == "surgicalactions160"
        img = Path(r["image"])
        assert img == release / "_derived" / "frames" / clip / f"{clip}_f{i:03d}.jpg"
        with Image.open(img) as im:
            assert im.size == (43, 24) and im.format == "JPEG"
            a = np.asarray(im.convert("L"))
        assert abs(float(a[2:H // 2 - 2, 2:21 - 2].mean()) - _level(i)) < 8      # the decoded frame index is right
    # a second run reads the cached frames and decodes nothing
    st2 = Counter()
    again = list(iter_dataset(e, release, stats=st2, source="raw"))
    assert [r["relpath"] for r in again] == [r["relpath"] for r in recs] and st2["frames_written"] == 0


def test_without_filter_or_drops_every_pick_is_kept(release, tmp_path):
    work = tmp_path / "raw"
    shutil.copytree(release, work, ignore=shutil.ignore_patterns("_derived"))
    _video(work / "02_injection" / "02_02.mp4")
    st = Counter()
    recs = list(iter_dataset(_entry(content_filter={}), work, stats=st, source="raw"))
    assert len(recs) == 18 and "01_abdominal_access/01_02.mp4#f006" in {r["relpath"] for r in recs}
    with pytest.raises(AdapterError, match="content_filter needs"):
        list(iter_dataset(_entry(content_filter={"min_edge": 1.0}), work, source="raw"))


def test_decode_count_must_match_the_stream(release, tmp_path, monkeypatch):
    real = m.probe_clip                    # declare 24 frames: picks 4, 12, 20 are not cached, so the clip is decoded
    monkeypatch.setattr(m, "probe_clip", lambda p: {**real(p), "frames": 2 * N})
    with pytest.raises(AdapterError, match="decodes to 12 frames, its stream declares 24"):
        list(iter_dataset(_entry(drop_clips={"02_02": "x"}), release, work_dir=tmp_path, source="raw"))
    assert not list((release / "_derived" / "frames" / "01_01").glob("01_01_f004.jpg"))   # no partial picks are left


def _tree(raw: Path) -> Path:
    """Class folders with dummy clip files: every check below fails before any clip is opened."""
    for folder in CLASSES:
        for c in (1, 2):
            p = raw / folder / f"{folder[:2]}_{c:02d}.mp4"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"never opened")
    return raw


@pytest.mark.parametrize("damage, msg", [
    (lambda r: (r / "15_endobag-in").mkdir(), "differ from the label_values keys"),
    (lambda r: [p.unlink() for p in (r / "14_sling-in").iterdir()] and (r / "14_sling-in").rmdir(),
     "differ from the label_values keys"),
    (lambda r: (r / "02_injection" / "02_02.mp4").rename(r / "02_injection" / "03_02.mp4"), "lies in the folder of class"),
    (lambda r: (r / "02_injection" / ".DS_Store").write_bytes(b"x"), "unexpected entry"),
    (lambda r: (r / "02_injection" / "02_02.mp4").unlink(), "holds 1 clips, expected 2"),
    (lambda r: (r / "02_injection" / "02_03.mp4").write_bytes(b"x"), "holds 3 clips, expected 2"),
])
def test_layout_damage_stops_the_adapter(tmp_path, damage, msg):
    raw = _tree(tmp_path / "raw")
    damage(raw)
    with pytest.raises(AdapterError, match=msg):
        list(iter_dataset(_entry(), raw, work_dir=tmp_path, source="raw"))


def test_label_values_must_map_one_folder_per_native(tmp_path):
    raw = _tree(tmp_path / "raw")
    bad = dict(CLASSES) | {"14_sling-in": "Sling-in"}
    for lv, msg in ((bad, "not one folder per registry native"),
                    ({k: v for k, v in CLASSES.items() if k != "14_sling-in"}, "not one folder per registry native"),
                    (dict(CLASSES) | {"02_Injection": "Injection"}, "not '<NN>_<name>' folder names"),
                    ({"01_abdominal_access": "Abdominal access", "01_injection": "Injection",
                      "14_sling-in": "Sling-In"}, "share a class number")):
        with pytest.raises(AdapterError, match=msg):
            list(iter_dataset(_entry(label_values=lv), raw, work_dir=tmp_path, source="raw"))
    with pytest.raises(AdapterError, match="not on disk"):
        list(iter_dataset(_entry(drop_clips={"02_03": "x"}), raw, work_dir=tmp_path, source="raw"))


# ---- the real download ------------------------------------------------------------------------------------------------
RAW = raw_dir(ENTRY)


@pytest.mark.skipif(not raw_available(RAW), reason="SurgicalActions160 raw not on disk (released)")
def test_real_release_listing_and_frame_counts():
    a = ENTRY["adapter_args"]
    folders = m.class_folders(RAW, {str(k): v for k, v in a["label_values"].items()}, NATIVES)
    clips = {f: m.folder_clips(RAW / f, a["clips_per_class"]) for f in folders}
    assert {c for ids in clips.values() for c in ids} == _ids()
    m.drop_plan(a["drop_clips"], _ids())
    info = [m.probe_clip(RAW / f / f"{c}.mp4") for f, ids in clips.items() for c in ids]
    n = [i["frames"] for i in info]
    assert sum(n) == 19_021 and min(n) == 50 and max(n) == 125                # README.txt: 19,181, 51-126
    assert {m.display_size(i["width"], i["height"], i["sar"]) for i in info} == {(427, 240)}
