"""Cystoscopy videos with bladder cancer adapter (registry cystoscopy_videos_lesions; download_group cystoscopy_videos).

Layout (Zenodo 19002839 v1.0.1, files placed and checked 2026-12-01; videos.zip members reviewed, fetch_config
cystoscopy_videos.extract):
  <raw>/videos/P<nnn>_cystoscopy_track_<ttt>.mp4      173 H.264 videos, 1920 x 1080, about 22.7 frames/s, 30 cases P000-P029
  <raw>/_downloads/annotations.xml                    CVAT 'for video' 1.1 export, read in place
  <raw>/_downloads/clinical_info.xlsx                 one row per case: id, histological type, frame count, light mode
annotations.xml (checked 2026-12-01): 444 <track label="tumor" task_id="<video stem>"> elements, one per tracked lesion,
each a run of <box frame keyframe outside occluded xtl ytl xbr ybr/> (69,108 boxes; no polygon, mask or attribute; the only
label is 'tumor'). CVAT frame numbers count decoded frames from 0: every annotated frame lies inside its video, every
video's container frame count equals its decoded count, and the per-case sums equal clinical_info's 'Video Duration
(Number of Frames)'. keyframe="1" marks a box the annotator placed; CVAT fills the frames between two keyframes of a track
by linear interpolation (keyframe="0"), which drifts off the lesion (seen on the QA sheet); outside="1" ends a track.

Frames: a frame is a candidate when it shows at least one box (outside 0) and EVERY box it shows is a keyframe, so its
box set is complete and hand-placed (an interpolated box is never a label). Per video, candidates are thinned greedily
in frame order to at least adapter_args.min_gap frames apart (consecutive frames of a scope pass are near-identical),
then per case to at most adapter_args.max_per_patient, evenly spaced over the case's videos in order. Each chosen frame
is decoded once (sequential decode from frame 0, counting frames), resized to adapter_args.frame_size (LANCZOS) and
written as JPEG q`jpeg_quality` 4:4:4 to <raw>/_derived/frames_<W>x<H>/<video>/<video>_f<frame:05d>.jpg (atomic
rename). Videos are decoded in this process (adapter_args.workers 1) or by a process pool of at most 6 workers (the node
is shared), forked while this process runs one Python thread and started from a forkserver otherwise (a child forked
from a multi-threaded process can deadlock on a lock held at fork time; seen under pytest). Frames already on disk are
never decoded again, so only the first run decodes.

Boxes: CVAT pixel corners scaled to the written frame and clipped to it (core.clip_box; boxes may reach past the frame
edge); one box per visible track. A box narrower or lower than adapter_args.min_side pixels after scaling would make the
set incomplete, so its frame is skipped (counted). detection_ok is false above 10 boxes (the detection answer keeps at
most K = 10). No counting task: a track is a tracked lesion view, not a lesion count.

Records carry the case's histology and light mode (clinical_info.xlsx) as provenance fields; they are not labels.
Group = the clinical case (P<nnn>); holdout_frac is 0 (holdout policy for small or overlap-prone sets: every case
trains, no MSV-ID items from this entry).
"""
from __future__ import annotations

import multiprocessing
import os
import re
import threading
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context, clip_box
from data_engine.guard import assert_not_quarantined

VIDEO_RE = re.compile(r"^(P\d{3})_cystoscopy_track_(\d{3})$")
XLSX_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
K_MAX = 10
MAX_WORKERS = 6


def read_tracks(path: Path, label: str) -> dict[str, dict[int, list[tuple[bool, bool, list[float]]]]]:
    """{video stem: {frame: [(keyframe, occluded, [x0, y0, x1, y1]), ...]}} of the visible boxes (outside 0)."""
    out: dict[str, dict[int, list]] = defaultdict(lambda: defaultdict(list))
    root = ET.parse(path).getroot()
    if root.find("track") is None or root.find("image") is not None:
        raise AdapterError(f"cystoscopy_videos: {path.name} is not a CVAT video export with tracks")
    for t in root.iter("track"):
        if t.get("label") != label:
            raise AdapterError(f"cystoscopy_videos: track label {t.get('label')!r} is not the registry label {label!r}")
        if any(child.tag != "box" for child in t):
            raise AdapterError(f"cystoscopy_videos: track {t.get('id')} holds a shape other than a box")
        video = t.get("task_id") or ""
        for b in t.iter("box"):
            if len(list(b)):
                raise AdapterError(f"cystoscopy_videos: box with attributes in track {t.get('id')}")
            if b.get("outside") == "1":
                continue
            out[video][int(b.get("frame"))].append((b.get("keyframe") == "1", b.get("occluded") == "1",
                                                    [float(b.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")]))
    return out


def read_clinical(path: Path) -> dict[str, dict]:
    """{'P<nnn>': {'histology', 'frames', 'light_mode'}} from clinical_info.xlsx (stdlib zip + XML; never executed)."""
    with zipfile.ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")).iter(f"{XLSX_NS}si"):
                shared.append("".join(t.text or "" for t in si.iter(f"{XLSX_NS}t")))
        sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
    rows = []
    for row in sheet.iter(f"{XLSX_NS}row"):
        cells = {}
        for c in row.findall(f"{XLSX_NS}c"):
            v = c.find(f"{XLSX_NS}v")
            if v is None:
                continue
            col = re.match(r"[A-Z]+", c.get("r", "")).group(0)
            cells[col] = shared[int(v.text)] if c.get("t") == "s" else v.text
        if cells:
            rows.append(cells)
    head = rows[0]
    if [head.get(k) for k in "ABCD"] != ["Patient Id Number", "Histological Type of Lesion",
                                         "Video Duration (Number of Frames)", "Light mode"]:
        raise AdapterError(f"cystoscopy_videos: unexpected clinical_info header {head}")
    out = {}
    for r in rows[1:]:
        if not r.get("A"):
            continue
        out[f"P{int(float(r['A'])):03d}"] = {"histology": r.get("B"), "frames": int(float(r["C"])), "light_mode": r.get("D")}
    return out


def thin(frames: list[int], gap: int) -> list[int]:
    """Greedy in frame order: keep a frame when it is at least `gap` frames after the last kept one."""
    out: list[int] = []
    for f in sorted(frames):
        if not out or f - out[-1] >= gap:
            out.append(f)
    return out


def even_picks(items: list, k: int) -> list:
    if len(items) <= k:
        return list(items)
    if k == 1:
        return [items[len(items) // 2]]
    return [items[round(j * (len(items) - 1) / (k - 1))] for j in range(k)]


def _atomic_jpeg(img: Image.Image, path: Path, quality: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.jpg")
    img.save(tmp, format="JPEG", quality=quality, subsampling=0)
    os.replace(tmp, path)


def probe(path: str) -> tuple[int, int, int]:
    """(container frame count, width, height) of a video's first video stream."""
    import av
    with av.open(path) as c:
        s = c.streams.video[0]
        return int(s.frames or 0), int(s.codec_context.width), int(s.codec_context.height)


def extract(job: tuple[str, dict[int, str], tuple[int, int], int]) -> dict:
    """Decode one video from frame 0 and write the wanted frames that have no JPEG yet; returns counts."""
    video, wanted, size, quality = job
    todo = {i: Path(p) for i, p in wanted.items() if not Path(p).exists()}
    res = {"written": 0, "not_decoded": 0, "native_size": None}
    if not todo:
        return res
    import av
    last = max(todo)
    with av.open(video) as c:
        s = c.streams.video[0]
        s.codec_context.thread_type = "AUTO"
        s.codec_context.thread_count = 1
        for i, frame in enumerate(c.decode(s)):
            p = todo.pop(i, None)
            if p is not None:
                img = frame.to_image()
                res["native_size"] = list(img.size)
                if tuple(img.size) != tuple(size):
                    img = img.resize(tuple(size), Image.LANCZOS)
                _atomic_jpeg(img, p, quality)
                res["written"] += 1
            if i >= last:
                break
    res["not_decoded"] = len(todo)
    return res


def mp_context():
    """'fork' while this process runs one Python thread; 'forkserver' when other threads run (compact feeds records to
    its own pool), because a child forked from a multi-threaded process can deadlock on a lock held at fork time."""
    return multiprocessing.get_context("fork" if threading.active_count() == 1 else "forkserver")


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    natives = [lab["native"] for lab in ctx.entry["labels"]]
    if len(natives) != 1:
        raise AdapterError(f"cystoscopy_videos: one registry label expected, got {natives}")
    label = natives[0]
    gap = int(a.get("min_gap", 15))
    cap = int(a.get("max_per_patient", 120))
    native_w, native_h = (int(v) for v in a.get("native_size", [1920, 1080]))
    fw, fh = (int(v) for v in a.get("frame_size", [1280, 720]))
    quality = int(a.get("jpeg_quality", 95))
    min_side = float(a.get("min_side", 2))
    workers = max(1, min(MAX_WORKERS, int(a.get("workers", MAX_WORKERS))))
    split = ctx.official_split("")                     # no official split: 'train' for every frame (split_default)
    if not ctx.usable(split):
        return
    videos = {p.name[:-4]: p for p in ctx.glob(a.get("videos", "videos/*.mp4"))}
    bad = [v for v in videos if not VIDEO_RE.match(v)]
    if bad:
        raise AdapterError(f"cystoscopy_videos: unexpected video names {bad[:5]}")
    want = a.get("expected_videos")
    if want is not None and len(videos) != int(want):
        raise AdapterError(f"cystoscopy_videos: {len(videos)} videos, expected {want}")
    ann = ctx.raw / str(a.get("annotations", "_downloads/annotations.xml"))
    clin = ctx.raw / str(a.get("clinical", "_downloads/clinical_info.xlsx"))
    assert_not_quarantined(ann)
    tracks = read_tracks(ann, label)
    clinical = read_clinical(clin)
    missing = sorted(set(tracks) - set(videos))
    if missing:
        raise AdapterError(f"cystoscopy_videos: annotations for videos not on disk: {missing[:5]}")
    probes = {v: probe(str(p)) for v, p in sorted(videos.items())}
    per_case = Counter()
    for v, (n, w, h) in probes.items():
        if (w, h) != (native_w, native_h):
            raise AdapterError(f"cystoscopy_videos: {v} decodes at {[w, h]}, not adapter_args.native_size "
                               f"{[native_w, native_h]}")
        per_case[VIDEO_RE.match(v).group(1)] += n
        beyond = [f for f in tracks.get(v, {}) if f >= n]
        if beyond:
            raise AdapterError(f"cystoscopy_videos: {v}: annotated frame {max(beyond)} beyond its {n} frames")
    for case, n in per_case.items():
        if case not in clinical or clinical[case]["frames"] != n:
            raise AdapterError(f"cystoscopy_videos: {case}: {n} video frames, clinical_info says "
                               f"{clinical.get(case, {}).get('frames')}")
    sx, sy = fw / native_w, fh / native_h
    out = ctx.raw / "_derived" / f"frames_{fw}x{fh}"
    chosen: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for v in sorted(videos):
        fr = tracks.get(v, {})
        complete = [f for f, bs in fr.items() if bs and all(k for k, _, _ in bs)]
        ctx.stats["frames_with_boxes"] += len(fr)
        ctx.stats["frames_all_keyframes"] += len(complete)
        ctx.stats["frames_mixed_or_interpolated"] += len(fr) - len(complete)
        kept = thin(complete, gap)
        chosen[VIDEO_RE.match(v).group(1)] += [(v, f) for f in kept]
    picks: dict[str, list[int]] = defaultdict(list)
    for case in sorted(chosen):
        sel = even_picks(chosen[case], cap)
        ctx.stats["frames_after_gap"] += len(chosen[case])
        ctx.stats["frames_dropped_by_case_cap"] += len(chosen[case]) - len(sel)
        for v, f in sel:
            picks[v].append(f)
    jobs = [(str(videos[v]), {f: str(out / v / f"{v}_f{f:05d}.jpg") for f in fs}, (fw, fh), quality)
            for v, fs in sorted(picks.items())]
    todo = [j for j in jobs if any(not Path(p).exists() for p in j[1].values())]
    if todo:
        if workers > 1 and len(todo) > 1:
            with ProcessPoolExecutor(min(workers, len(todo)), mp_context=mp_context()) as ex:
                results = list(ex.map(extract, todo))
        else:
            results = [extract(job) for job in todo]
        for res in results:
            ctx.stats["frames_written"] += res["written"]
            ctx.stats["frames_not_decoded"] += res["not_decoded"]
            if res["native_size"] and res["native_size"] != [native_w, native_h]:
                raise AdapterError(f"cystoscopy_videos: a video decodes at {res['native_size']}, "
                                   f"not adapter_args.native_size {[native_w, native_h]}")
    for v, fs in sorted(picks.items()):
        case = VIDEO_RE.match(v).group(1)
        for f in sorted(fs):
            path = out / v / f"{v}_f{f:05d}.jpg"
            if not path.exists():
                ctx.stats["skip:frame_not_decoded"] += 1
                continue
            boxes, occluded = [], 0
            for _, occ, (x0, y0, x1, y1) in tracks[v][f]:
                b = clip_box([x0 * sx, y0 * sy, (x1 - x0) * sx, (y1 - y0) * sy], fw, fh)
                boxes.append(b)
                occluded += occ
            if any(b[2] < min_side or b[3] < min_side for b in boxes):
                ctx.stats["skip:box_below_min_side"] += 1
                continue
            boxes.sort(key=lambda b: (b[0], b[1]))
            ctx.stats[f"boxes_per_frame:{min(len(boxes), 11)}"] += 1
            ctx.stats["boxes_occluded"] += occluded
            info = clinical[case]
            yield ctx.record(path, f"videos/{v}.mp4#f{f:05d}", split, group_override=case,
                             labels=[label], boxes=boxes, box_labels=[label] * len(boxes),
                             detection_ok=len(boxes) <= K_MAX, count=None, size=[fw, fh],
                             video=v, frame_index=int(f), histology=info["histology"], light_mode=info["light_mode"])
