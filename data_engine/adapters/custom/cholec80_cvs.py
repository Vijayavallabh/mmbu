"""Cholec80 adapter (download_group cholec80_cvs): one module for the four Cholec80-CVS registry entries
cholec80_cvs_two_structures / _cystic_plate / _hepatocystic_triangle / _critical_view (adapter_args.mode 'cvs', the
default; adapter_args.label_column names the entry's xlsx column, so each entry emits only its own label space) and for
cholec80_phase / cholec80_tool (modes 'phase' and 'tool', described at the end of this docstring).

Layout (verified 2026-10-18): <raw>/videos/videoNN.mp4 for Cholec80 videos 01-40 only (H.264 854 x 480, constant
25 fps, time base 1/90000, pts = frame index x 3600; frame counts equal the phase-file rows) plus videoNN-timestamp.txt;
phase_annotations/videoNN-phase.txt ('Frame<TAB>Phase', one row per 0-based frame); tool_annotations/; README.txt;
_downloads/cholec80-CVS.xlsx (Sheet1, numeric cells, no shared strings; header video, critical_view, initial_minute,
initial_second, final_minute, final_second, two_structures, cystic_plate, hepatocystic_triangle, Total; 572 segment rows
over videos 1-80). Videos 41-80 (the EndoNet evaluation subset) were never extracted and must never be fetched or used.

Splits: decided from the video number alone, before any label cell, phase file or mp4 of that video is read.
train_videos -> 'train', val_videos -> 'val'; every other video (all of 41-80, the Cholec80-CVS baseline test videos and
the CholecT50 test overlaps) is 'test', which ctx.usable() rejects (counted once per video as skipped_split:test).
test_videos and max_video are guards: a video listed both as test and as train/val, or a train/val video above
max_video, raises AdapterError.

Labels: a segment row covers the whole seconds [initial_minute*60 + initial_second, final_minute*60 + final_second],
both ends inclusive. Frames are sampled at whole seconds s (frame 25*s) and only where both of these hold:
  - inside the pre-clipping window: frames 0 .. first ClippingCutting frame - 1 (as in the authors' get_valid_frames.py);
  - inside at least one annotated segment.
Seconds whose covering segments carry a non-zero score for any criterion are sampled at 1 fps. Seconds whose covering
segments are all zero are sampled only every zero_stride_s seconds (s % zero_stride_s == 0). This thins the flood of
near-identical zero-score frames from the long early segments.
All four entries share this frame set. Each entry labels a frame with label_values[<label_column value>] of its covering
segments. When overlapping segments disagree on that column, the frame is skipped (skip:conflicting_segments). Video04
holds two overlapping annotation passes that disagree at times between 681 and 893 s, and in videos 03, 16, 23 and 38
consecutive segments overlap by one to five seconds. Rows with final < initial (one all-zero row of video03) are skipped
(skip:inverted_segment).

Frames are decoded once with PyAV, sequentially from frame 0 up to the last needed frame of the video. They are written
as JPEG q95 (4:4:4) to <raw>/_derived/frames/videoNN/videoNN_fFFFFFF.jpg by atomic rename, and all four entries share
them.

Content filter (adapter_args.content_filter; label-independent, so all four entries drop the same frames): the coarse
all-zero segments also span moments with the camera out of the body. These frames show the operating room, staff,
hands, gauze, drapes, the trocar interior, or a fogged or tissue-covered lens, and none of them shows the abdominal
cavity the question describes. Each frame is measured at 1/4 resolution:
  - lit pixels: max channel > 30, which excludes the black optics border;
  - the video's colour cast is removed with per-channel gains ref_rgb / (median over the video's sampled frames of the
    per-frame mean RGB of lit pixels); video13, for one, is blue throughout;
  - red / blue: fraction of lit pixels with R - B > 20 / B - R > 10 after that correction;
  - edge: mean absolute horizontal plus vertical difference of the grey central crop (middle half of each axis).
A frame is dropped (skip:out_of_body_or_blank) when red < min_red, or red < blue_max_red and blue > max_blue, or
edge < min_edge. On the 7,298 sampled frames the rule drops 50, all reviewed visually and all inside all-zero
segments. The kept in-body frames closest to the bounds are video31 frame 27600 (red 0.19) and video02 frame 0
(edge 3.8). A few views from inside the trocar remain; they are scored 0 like the rest of their segment.

Groups and holdout: group = 'videoNN' (group_from regex on the relpath 'videos/videoNN.mp4#fFFFFFF'; one video = one
patient). CholecSeg8k uses the same Cholec80 videos under the same group strings and shares videos 01, 12, 17, 18, 20, 25,
27, 28 and 37 with these entries. The train/holdout slice is therefore core's group hash under holdout_namespace
(cholecseg8k), as in CholecSeg8k's own records.

Modes 'phase' and 'tool' (cholec80_phase, cholec80_tool): the same video lists and guards (train_videos / val_videos /
test_videos / max_video; every other video is 'test' and none of its files is opened), frame cache, JPEG settings,
content filter, group regex and holdout namespace as above, but over the whole video instead of the pre-clipping window.
  - phase: phase_annotations/videoNN-phase.txt gives one phase per frame. Whole seconds s are sampled where
    s % phase_stride_s[phase of frame 25*s] == 0, and the frame is labelled with that phase. The per-phase strides even
    out the very uneven phase durations.
  - tool: tool_annotations/videoNN-tool.txt has one row per second (frames 0, 25, 50, ...) with binary presence of the
    seven tools in the header order Grasper Bipolar Hook Scissors Clipper Irrigator SpecimenBag (checked). Only rows
    with exactly one tool present become records (label = that tool); rows with none or several are counted and
    skipped. Second s of a kept row is sampled when s % tool_stride_s.get(tool, 1) == 0.
A phase or tool string outside the known set is counted as unknown_label:<value> and skipped. The content filter's
colour-cast estimate uses the frames that the entry samples from that video.
"""
from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, image_size

FPS = 25
CRITERIA = ("two_structures", "cystic_plate", "hepatocystic_triangle")
LABEL_COLS = ("critical_view",) + CRITERIA
PHASES = ("Preparation", "CalotTriangleDissection", "ClippingCutting", "GallbladderDissection", "GallbladderPackaging",
          "CleaningCoagulation", "GallbladderRetraction")
TOOLS = ("Grasper", "Bipolar", "Hook", "Scissors", "Clipper", "Irrigator", "SpecimenBag")
INT_COLS = LABEL_COLS + ("initial_minute", "initial_second", "final_minute", "final_second", "Total")
_M = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PR = "http://schemas.openxmlformats.org/package/2006/relationships"


def _col(ref: str | None, fallback: int) -> int:
    if not ref:
        return fallback
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group(0):
        n = n * 26 + ord(ch) - 64
    return n - 1


def read_xlsx(path: Path, sheet_name: str | None = None) -> list[dict[str, str]]:
    """Rows of one worksheet (default: the first) as {header: cell text}: shared/inline strings and numbers, stripped."""
    with zipfile.ZipFile(path) as z:
        sheets = ET.fromstring(z.read("xl/workbook.xml")).findall(f"{{{_M}}}sheets/{{{_M}}}sheet")
        sheet = next((s for s in sheets if sheet_name in (None, s.get("name"))), None)
        if sheet is None:
            raise AdapterError(f"{path.name}: no worksheet {sheet_name!r}")
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels")).findall(f"{{{_PR}}}Relationship")
        target = next(r.get("Target") for r in rels if r.get("Id") == sheet.get(f"{{{_R}}}id"))
        part = target.lstrip("/") if target.startswith("/") else f"xl/{target}"
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            shared = ["".join(t.text or "" for t in si.iter(f"{{{_M}}}t"))
                      for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(f"{{{_M}}}si")]
        rows = []
        for r in ET.fromstring(z.read(part)).iter(f"{{{_M}}}row"):
            cells: dict[int, str] = {}
            for c in r.findall(f"{{{_M}}}c"):
                t, v = c.get("t"), c.find(f"{{{_M}}}v")
                if t == "s":
                    val = shared[int(v.text)]
                elif t == "inlineStr":
                    val = "".join(x.text or "" for x in c.iter(f"{{{_M}}}t"))
                else:
                    val = v.text if v is not None else ""
                cells[_col(c.get("r"), max(cells, default=-1) + 1)] = (val or "").strip()
            if cells:
                rows.append([cells.get(i, "") for i in range(max(cells) + 1)])
    if not rows:
        return []
    header = rows[0]
    return [dict(zip(header, row + [""] * (len(header) - len(row)))) for row in rows[1:]]


def _int(text: str) -> int:
    f = float(text)
    if not f.is_integer():
        raise ValueError(f"not an integer: {text!r}")
    return int(f)


def video_splits(a: dict) -> dict[int, str]:
    """Video number -> 'train' | 'val' from adapter_args; any video not listed is 'test'."""
    max_video = int(a.get("max_video", 40))
    out: dict[int, str] = {}
    for split, key in (("train", "train_videos"), ("val", "val_videos")):
        for v in a.get(key) or []:
            v = int(v)
            if v in out:
                raise AdapterError(f"video {v} is listed in two splits")
            if not 1 <= v <= max_video:
                raise AdapterError(f"video {v} is outside 1..{max_video} (videos above it must never be used)")
            out[v] = split
    for v in a.get("test_videos") or []:
        if int(v) in out:
            raise AdapterError(f"video {v} is listed as test and as {out[int(v)]}")
    return out


def first_phase_frame(path: Path, phase: str) -> int | None:
    """0-based index of the first frame annotated with `phase` in a Cholec80 phase file."""
    with open(path) as f:
        next(f, None)                                   # header 'Frame<TAB>Phase'
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[1].strip() == phase:
                return int(parts[0])
    return None


def sample_seconds(segs: list[tuple[int, int, dict]], window_end: int, zero_stride: int) -> list[tuple[int, list[dict]]]:
    """[(second, covering rows)] for the seconds s with frame 25*s < window_end that some segment covers: every such
    second when a covering row scores a criterion above 0, otherwise only seconds divisible by zero_stride."""
    out = []
    for s in range((window_end - 1) // FPS + 1):
        cover = [row for t0, t1, row in segs if t0 <= s <= t1]
        if not cover:
            continue
        if any(row[c] for row in cover for c in CRITERIA) or s % zero_stride == 0:
            out.append((s, cover))
    return out


def extract_frames(video: Path, wanted: dict[int, Path], quality: int, stats) -> None:
    """Decode `video` from frame 0 and write each wanted frame index that has no JPEG yet (atomic rename)."""
    todo = {f: p for f, p in wanted.items() if not p.exists()}
    if not todo:
        return
    import av
    last = max(todo)
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        if stream.average_rate != FPS:
            raise AdapterError(f"{video.name}: {stream.average_rate} fps, expected {FPS}")
        stream.thread_type = "AUTO"
        for frame in container.decode(stream):
            if frame.pts is None:
                raise AdapterError(f"{video.name}: frame without pts")
            idx = round(float(frame.pts * stream.time_base) * FPS)
            path = todo.pop(idx, None)
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(f".{path.name}.tmp")
                frame.to_image().save(tmp, format="JPEG", quality=quality, subsampling=0)
                os.replace(tmp, path)
                stats["frames_written"] += 1
            if idx >= last:
                break
    stats["frames_not_decoded"] += len(todo)


def uninformative_frames(paths: dict[int, Path], cfg: dict) -> set[int]:
    """Frame indices of one video that fail the content filter (see the module docstring); missing files are ignored."""
    if not cfg:
        return set()
    items = []
    for f, p in sorted(paths.items()):
        if not p.exists():
            continue
        with Image.open(p) as im:
            rgb = im.convert("RGB")
        a = np.asarray(rgb.reduce(4), dtype=np.float32)
        grey = np.asarray(rgb.convert("L").reduce(4), dtype=np.float32)
        lit = a.max(axis=2) > 30
        items.append((f, a, grey, lit, a[lit].mean(axis=0) if lit.any() else np.full(3, np.nan)))
    if not items:
        return set()
    means = np.array([m for *_, m in items])
    median = np.nanmedian(means, axis=0) if not np.isnan(means).all() else np.full(3, np.nan)
    gain = np.asarray(cfg["ref_rgb"], dtype=np.float32) / median
    if not np.isfinite(gain).all():
        raise AdapterError("content filter: no lit pixels to estimate the video's colour cast")
    out = set()
    for f, a, grey, lit, _ in items:
        b = a * gain
        n = max(int(lit.sum()), 1)
        red = float(((b[..., 0] - b[..., 2] > 20) & lit).sum() / n)
        blue = float(((b[..., 2] - b[..., 0] > 10) & lit).sum() / n)
        h, w = grey.shape
        c = grey[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
        edge = float(np.abs(np.diff(c, axis=1)).mean() + np.abs(np.diff(c, axis=0)).mean())
        if red < cfg["min_red"] or (red < cfg["blue_max_red"] and blue > cfg["max_blue"]) or edge < cfg["min_edge"]:
            out.add(f)
    return out


def read_phases(path: Path) -> list[str]:
    """Phase per 0-based frame from a Cholec80 phase file ('Frame<TAB>Phase'); frame indices must be 0, 1, 2, ..."""
    out = []
    with open(path) as f:
        next(f, None)
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            if int(parts[0]) != len(out):
                raise AdapterError(f"{path.name}: frame {parts[0]} out of order (expected {len(out)})")
            out.append(parts[1].strip())
    return out


def read_tools(path: Path) -> dict[int, list[str]]:
    """Frame -> tools present (value 1) from a Cholec80 tool file; the header must list TOOLS in order."""
    with open(path) as f:
        header = next(f).rstrip("\n").split("\t")
        if [h.strip() for h in header[1:]] != list(TOOLS):
            raise AdapterError(f"{path.name}: unexpected tool header {header}")
        out = {}
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != len(TOOLS) + 1:
                continue
            out[int(parts[0])] = [t for t, x in zip(TOOLS, parts[1:]) if x.strip() == "1"]
    return out


def phase_seconds(phases: list[str], strides: dict, stats) -> list[tuple[int, str]]:
    """[(second, phase)] for whole seconds s with s % strides[phase of frame 25*s] == 0."""
    out = []
    for s in range((len(phases) - 1) // FPS + 1 if phases else 0):
        p = phases[FPS * s]
        if p not in PHASES or p not in strides:
            stats[f"unknown_label:{p}"] += 1
            continue
        if s % int(strides[p]) == 0:
            out.append((s, p))
    return out


def tool_seconds(tools: dict[int, list[str]], strides: dict, stats) -> list[tuple[int, str]]:
    """[(second, tool)] for 1 fps rows with exactly one tool present, thinned by s % strides.get(tool, 1) == 0."""
    out = []
    for f in sorted(tools):
        if f % FPS:
            stats["skip:tool_row_off_second"] += 1
            continue
        on = tools[f]
        if not on:
            stats["skip:no_tool"] += 1
            continue
        if len(on) > 1:
            stats["skip:multiple_tools"] += 1
            continue
        s = f // FPS
        if s % int(strides.get(on[0], 1)) == 0:
            out.append((s, on[0]))
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    mode = ctx.args.get("mode", "cvs")
    if mode == "cvs":
        yield from _iter_cvs(ctx)
    elif mode in ("phase", "tool"):
        yield from _iter_phase_tool(ctx, mode)
    else:
        raise AdapterError(f"unknown mode {mode!r} (cvs, phase or tool)")


def _iter_phase_tool(ctx: Context, mode: str) -> Iterator[dict]:
    a = ctx.args
    splits = video_splits(a)
    quality = int(a.get("jpeg_quality", 95))
    ns = a.get("holdout_namespace")
    out_root = ctx.raw / "_derived" / "frames"
    for v in range(1, int(a.get("max_video", 40)) + 1):
        split = splits.get(v, "test")                   # from the video number alone
        if not ctx.usable(split):                       # test videos: no annotation file or mp4 is read
            continue
        name = f"video{v:02d}"
        video = ctx.raw / "videos" / f"{name}.mp4"
        ann = ctx.raw / (f"phase_annotations/{name}-phase.txt" if mode == "phase" else f"tool_annotations/{name}-tool.txt")
        if not (ann.exists() and video.exists()):
            ctx.stats["skip:missing_video_or_annotation"] += 1
            continue
        if mode == "phase":
            picks = phase_seconds(read_phases(ann), a.get("phase_stride_s") or {}, ctx.stats)
        else:
            picks = tool_seconds(read_tools(ann), a.get("tool_stride_s") or {}, ctx.stats)
        frames = {FPS * s: out_root / name / f"{name}_f{FPS * s:06d}.jpg" for s, _ in picks}
        extract_frames(video, frames, quality, ctx.stats)
        dropped = uninformative_frames(frames, a.get("content_filter") or {})
        ctx.stats["videos"] += 1
        ctx.stats["frames_sampled"] += len(picks)
        for s, label in picks:
            f = FPS * s
            path = frames[f]
            if not path.exists():
                ctx.stats["skip:frame_not_decoded"] += 1
                continue
            if f in dropped:
                ctx.stats["skip:out_of_body_or_blank"] += 1
                continue
            label = ctx.map_value(label)
            if label is None:
                continue
            rec = ctx.record(path, f"videos/{name}.mp4#f{f:06d}", split, labels=[label], size=list(image_size(path)))
            if rec["group"] != name:
                raise AdapterError(f"group_from gave {rec['group']!r} for {rec['relpath']!r}, expected {name!r}")
            if ns:
                rec["split"] = Context({"id": ns}, ctx.raw, ctx.work, a).assign(rec["group"])
            yield rec


def _iter_cvs(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    column = a["label_column"]
    if column not in LABEL_COLS:
        raise AdapterError(f"label_column {column!r} is not one of {LABEL_COLS}")
    splits = video_splits(a)
    zero_stride = int(a.get("zero_stride_s", 10))
    quality = int(a.get("jpeg_quality", 95))
    phase = a.get("clipping_phase", "ClippingCutting")
    ns = a.get("holdout_namespace")
    out_root = ctx.raw / "_derived" / "frames"

    rows_by_video: dict[int, list[dict]] = defaultdict(list)
    for row in read_xlsx(ctx.raw / a.get("labels_table", "_downloads/cholec80-CVS.xlsx"), a.get("labels_sheet")):
        try:
            rows_by_video[_int(row["video"])].append(row)
        except (KeyError, ValueError):
            ctx.stats["skip:bad_video_cell"] += 1

    for v in sorted(rows_by_video):
        split = splits.get(v, "test")                   # from the video number alone
        if not ctx.usable(split):                       # test videos: no label cell, phase file or mp4 is read
            continue
        name = f"video{v:02d}"
        segs = []
        for row in rows_by_video[v]:
            vals = {k: _int(row[k]) for k in INT_COLS}
            total = sum(vals[c] for c in CRITERIA)
            if vals["Total"] != total or vals["critical_view"] != int(total >= 5):
                ctx.stats["table_inconsistent_rows"] += 1
            t0 = vals["initial_minute"] * 60 + vals["initial_second"]
            t1 = vals["final_minute"] * 60 + vals["final_second"]
            if t1 < t0:
                ctx.stats["skip:inverted_segment"] += 1
                continue
            segs.append((t0, t1, vals))
        phase_file = ctx.raw / "phase_annotations" / f"{name}-phase.txt"
        video = ctx.raw / "videos" / f"{name}.mp4"
        if not (phase_file.exists() and video.exists()):
            ctx.stats["skip:missing_video_or_phase_file"] += 1
            continue
        window_end = first_phase_frame(phase_file, phase)
        if window_end is None:
            ctx.stats["skip:no_clipping_phase"] += 1
            continue
        picks = sample_seconds(segs, window_end, zero_stride)
        frames = {FPS * s: out_root / name / f"{name}_f{FPS * s:06d}.jpg" for s, _ in picks}
        extract_frames(video, frames, quality, ctx.stats)
        dropped = uninformative_frames(frames, a.get("content_filter") or {})
        ctx.stats["videos"] += 1
        ctx.stats["frames_sampled"] += len(picks)
        for s, cover in picks:
            f = FPS * s
            path = frames[f]
            if not path.exists():
                ctx.stats["skip:frame_not_decoded"] += 1
                continue
            if f in dropped:
                ctx.stats["skip:out_of_body_or_blank"] += 1
                continue
            values = {row[column] for row in cover}
            if len(values) != 1:
                ctx.stats["skip:conflicting_segments"] += 1
                continue
            label = ctx.map_value(str(values.pop()))
            if label is None:
                continue
            rec = ctx.record(path, f"videos/{name}.mp4#f{f:06d}", split, labels=[label], size=list(image_size(path)))
            if rec["group"] != name:
                raise AdapterError(f"group_from gave {rec['group']!r} for {rec['relpath']!r}, expected {name!r}")
            if ns:          # hash under the other entry's key, so videos both entries share land on the same side
                rec["split"] = Context({"id": ns}, ctx.raw, ctx.work, a).assign(rec["group"])
            yield rec
