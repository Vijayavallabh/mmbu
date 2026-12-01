"""Cystoscopy videos with bladder cancer (cystoscopy_videos_lesions; download_group cystoscopy_videos): the member-review rules
on the release's real names, the CVAT track and clinical_info readers, and the adapter on a synthetic release (only frames
whose every visible box is a hand-placed keyframe, gap thinning per video and a per-case cap, the decoded frame that the CVAT
frame number names, boxes scaled and clipped, case groups, every guard that raises); with the release on disk, its reviewed
layout and frame counts."""
import copy
import zipfile
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import cystoscopy_videos as m
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "cystoscopy_videos_lesions.yaml").read_text())
W, H = 64, 36                     # synthetic native size; written at half size
FPS = 25


# ---- member review and registry ---------------------------------------------------------------------------------------------
def test_member_rules_keep_every_video():
    cfg = _extract_cfg("cystoscopy_videos")
    assert cfg["manual_reviewed"] is True
    for n in ("videos/P000_cystoscopy_track_000.mp4", "videos/P029_cystoscopy_track_172.mp4", "annotations.xml",
              "clinical_info.xlsx", "videos.zip"):
        assert not _excluded(n, cfg["exclude"]), n
    for n in ("videos/test/P000.mp4", "val/P001.mp4", "__MACOSX/videos/._P000_cystoscopy_track_000.mp4", ".DS_Store"):
        assert _excluded(n, cfg["exclude"]), n


def test_registry_has_one_box_label_and_no_holdout():
    assert [lab["native"] for lab in ENTRY["labels"]] == ["tumor"]
    assert [t["type"] for t in ENTRY["tasks"]] == ["grounded_box", "detection"]
    a = ENTRY["adapter_args"]
    assert a["holdout_frac"] == 0 and a["workers"] <= m.MAX_WORKERS and a["expected_videos"] == 173


# ---- synthetic release ------------------------------------------------------------------------------------------------------
def _level(i):
    return 40 + (i * 37) % 176


def _video(path: Path, n: int) -> None:
    import av
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as c:
        s = c.add_stream("mpeg4", rate=FPS)
        s.width, s.height, s.pix_fmt, s.bit_rate = W, H, "yuv420p", 20_000_000
        for i in range(n):
            frame = av.VideoFrame.from_ndarray(np.full((H, W, 3), _level(i), np.uint8), format="rgb24")
            frame.pts, frame.time_base = i, Fraction(1, FPS)
            for pkt in s.encode(frame):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)


def _box(frame, key=1, outside=0, occluded=0, xyxy=(10, 4, 30, 20)):
    x0, y0, x1, y1 = xyxy
    return (f'<box frame="{frame}" keyframe="{key}" outside="{outside}" occluded="{occluded}" xtl="{x0:.2f}" ytl="{y0:.2f}" '
            f'xbr="{x1:.2f}" ybr="{y1:.2f}" z_order="0">\n    </box>')


def _xml(tracks: list[tuple[str, str, list[str]]]) -> str:
    body = "".join(f'<track id="{i}" source="manual" subset="default" label="{lab}" task_id="{task}">{"".join(boxes)}</track>'
                   for i, (task, lab, boxes) in enumerate(tracks))
    return f"<?xml version='1.0' encoding='utf8'?>\n<annotations><version>1.1</version>{body}</annotations>"


def _xlsx(path: Path, rows: list[list]) -> None:
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    strings, cells = [], []
    for r, row in enumerate(rows, start=1):
        cs = []
        for c, v in zip("ABCD", row):
            if isinstance(v, str):
                strings.append(v)
                cs.append(f'<c r="{c}{r}" t="s"><v>{len(strings) - 1}</v></c>')
            else:
                cs.append(f'<c r="{c}{r}"><v>{v}</v></c>')
        cells.append(f'<row r="{r}">{"".join(cs)}</row>')
    sst = "".join(f"<si><t>{s}</t></si>" for s in strings)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/sharedStrings.xml", f'<sst xmlns="{ns}">{sst}</sst>')
        z.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="{ns}"><sheetData>{"".join(cells)}</sheetData></worksheet>')


HEADER = ["Patient Id Number", "Histological Type of Lesion", "Video Duration (Number of Frames)", "Light mode"]
V0, V1, V2 = "P000_cystoscopy_track_000", "P000_cystoscopy_track_001", "P001_cystoscopy_track_002"


def make_raw(tmp: Path, label: str = "tumor", clin_frames=(60, 30), beyond: bool = False) -> Path:
    raw = tmp / "raw"
    _video(raw / "videos" / f"{V0}.mp4", 40)
    _video(raw / "videos" / f"{V1}.mp4", 20)
    _video(raw / "videos" / f"{V2}.mp4", 30)
    dl = raw / "_downloads"
    dl.mkdir(parents=True)
    tracks = [
        # V0, track a: keyframes 0, 10, 20, interpolated between, ends at 30 (outside); track b: keyframe 10 and 12 only
        (V0, label, [_box(f, key=int(f in (0, 10, 20)), xyxy=(10 + f / 10, 4, 30 + f / 10, 20)) for f in range(30)]
         + [_box(30, outside=1)]),
        (V0, "tumor", [_box(10, xyxy=(-6, 2, 8, 40), occluded=1), _box(11, key=0), _box(12, xyxy=(40, 2, 60, 12)),
                       _box(13, outside=1)]),
        # V1: keyframes on frames 2, 5 and 9 (5 is within 15 frames of 2 and is thinned away)
        (V1, "tumor", [_box(f, key=int(f in (2, 5, 9)), xyxy=(0, 0, 64, 36)) for f in range(2, 10)] + [_box(10, outside=1)]),
        # V2 (case P001): eleven tracks with keyframes on frame 3 (more than 10 boxes) and one on frame 25
        *[(V2, "tumor", [_box(3, xyxy=(2 * k, 2, 2 * k + 4, 8))]) for k in range(11)],
        (V2, "tumor", [_box(25 if not beyond else 31)]),
    ]
    (dl / "annotations.xml").write_text(_xml(tracks))
    _xlsx(dl / "clinical_info.xlsx", [HEADER, [0, "Urothelial carcinoma pTaLG", clin_frames[0], "CLARA + CHROMA"],
                                      [1, "PUNLMP", clin_frames[1], "white light"]])
    return raw


def _entry(**args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"expected_videos": 3, "native_size": [W, H], "frame_size": [W // 2, H // 2], "min_gap": 15,
                              "max_per_patient": 120, "min_side": 1, "workers": 1, **args})   # in-process decode under pytest
    return e


def _run(raw: Path, **args):
    st = Counter()
    return list(iter_dataset(_entry(**args), raw, raw.parent / "work", st, source="raw")), st


def test_pool_context_is_fork_only_while_single_threaded(monkeypatch):
    monkeypatch.setattr(m.threading, "active_count", lambda: 1)
    assert m.mp_context().get_start_method() == "fork"
    monkeypatch.setattr(m.threading, "active_count", lambda: 3)
    assert m.mp_context().get_start_method() == "forkserver"


def test_readers(tmp_path):
    raw = make_raw(tmp_path)
    tr = m.read_tracks(raw / "_downloads" / "annotations.xml", "tumor")
    assert sorted(tr) == [V0, V1, V2] and 30 not in tr[V0] and len(tr[V0][13]) == 1      # outside="1" ends a track
    assert [k for k, _, _ in tr[V0][10]] == [True, True] and [k for k, _, _ in tr[V0][11]] == [False, False]
    assert tr[V0][10][1][1] is True and tr[V0][10][1][2] == [-6.0, 2.0, 8.0, 40.0]
    clin = m.read_clinical(raw / "_downloads" / "clinical_info.xlsx")
    assert clin == {"P000": {"histology": "Urothelial carcinoma pTaLG", "frames": 60, "light_mode": "CLARA + CHROMA"},
                    "P001": {"histology": "PUNLMP", "frames": 30, "light_mode": "white light"}}
    assert m.thin([0, 5, 9, 20, 34, 35], 15) == [0, 20, 35] and m.even_picks(list("abcdef"), 3) == ["a", "c", "f"]


def test_records_are_the_complete_hand_placed_frames(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = _run(raw)
    by = {r["relpath"]: r for r in recs}
    # V0: complete frames 0, 10 (both tracks keyframes) and 20 (11 and 12 hold an interpolated box of one track); 10 is
    # within 15 frames of 0 -> thinned. V1: complete 2, 5, 9 -> 2 kept. V2: 3 (eleven boxes) and 25
    assert sorted(by) == sorted([f"videos/{V0}.mp4#f00000", f"videos/{V0}.mp4#f00020", f"videos/{V1}.mp4#f00002",
                                 f"videos/{V2}.mp4#f00003", f"videos/{V2}.mp4#f00025"])
    assert st["frames_all_keyframes"] == 3 + 3 + 2 and st["frames_after_gap"] == 5 and st["frames_mixed_or_interpolated"] > 0
    r = by[f"videos/{V0}.mp4#f00020"]
    assert r["labels"] == r["box_labels"] == ["tumor"] and r["boxes"] == [[6.0, 2.0, 10.0, 8.0]] and r["size"] == [W // 2, H // 2]
    assert r["group"] == "P000" and r["video"] == V0 and r["frame_index"] == 20 and r["official_split"] == "train"
    assert r["histology"] == "Urothelial carcinoma pTaLG" and r["light_mode"] == "CLARA + CHROMA" and r["detection_ok"] is True
    img = np.asarray(Image.open(r["image"]).convert("L"), dtype=int)
    assert img.shape == (H // 2, W // 2) and abs(int(np.median(img)) - _level(20)) <= 4      # the CVAT frame number's frame
    r3 = by[f"videos/{V2}.mp4#f00003"]
    assert len(r3["boxes"]) == 11 and r3["detection_ok"] is False and r3["group"] == "P001"
    assert r3["boxes"] == sorted(r3["boxes"], key=lambda b: (b[0], b[1]))
    assert {r["split"] for r in recs} == {"train"}                                        # holdout_frac 0


def test_frame_with_a_mixed_box_set_is_skipped_and_boxes_are_clipped(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = _run(raw, min_gap=1)
    by = {r["relpath"]: r for r in recs}
    assert f"videos/{V0}.mp4#f00011" not in by and f"videos/{V0}.mp4#f00012" not in by   # 11 all, 12 partly interpolated
    r10 = by[f"videos/{V0}.mp4#f00010"]
    assert r10["boxes"] == [[0.0, 1.0, 4.0, 17.0], [5.5, 2.0, 10.0, 8.0]]                # (-6, 2, 8, 40) clipped to the frame
    assert st["boxes_occluded"] == 1
    v1 = sorted(r["frame_index"] for r in recs if r["video"] == V1)
    assert v1 == [2, 5, 9]


def test_case_cap_keeps_evenly_spaced_frames(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = _run(raw, min_gap=1, max_per_patient=2)
    p0 = [(r["video"], r["frame_index"]) for r in recs if r["group"] == "P000"]
    # P000 candidates in video order: V0 0, 10, 20 then V1 2, 5, 9 -> first and last kept
    assert sorted(p0) == sorted([(V0, 0), (V1, 9)]) and st["frames_dropped_by_case_cap"] == 4


def test_guards_raise(tmp_path):
    with pytest.raises(AdapterError, match="registry label"):
        _run(make_raw(tmp_path / "a", label="lesion"))
    with pytest.raises(AdapterError, match="clinical_info says 61"):
        _run(make_raw(tmp_path / "b", clin_frames=(61, 30)))
    with pytest.raises(AdapterError, match="beyond its 30 frames"):
        _run(make_raw(tmp_path / "c", beyond=True))
    raw = make_raw(tmp_path / "d")
    with pytest.raises(AdapterError, match="expected 4"):
        _run(raw, expected_videos=4)
    with pytest.raises(AdapterError, match="decodes at"):
        _run(raw, native_size=[1920, 1080])
    (raw / "videos" / "P002_cystoscopy_track_7.mp4").write_bytes(b"")             # matches the glob, not the pattern
    with pytest.raises(AdapterError, match="unexpected video names"):
        _run(raw)


# ---- real data -----------------------------------------------------------------------------------------------------------------
REAL = raw_dir(ENTRY)


@pytest.mark.skipif(not (REAL / "videos").is_dir(), reason="cystoscopy release not on disk")
def test_release_layout_and_counts():
    vids = sorted((REAL / "videos").glob("*.mp4"))
    assert len(vids) == 173 and all(m.VIDEO_RE.match(v.stem) for v in vids)
    clin = m.read_clinical(REAL / "_downloads" / "clinical_info.xlsx")
    assert len(clin) == 30 and Counter(v["light_mode"] for v in clin.values()) == {"CLARA + CHROMA": 28, "white light": 2}
    tr = m.read_tracks(REAL / "_downloads" / "annotations.xml", "tumor")
    assert sorted(tr) == sorted(v.stem for v in vids)
