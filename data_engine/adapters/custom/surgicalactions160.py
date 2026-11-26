"""SurgicalActions160 v1.0 adapter (registry entry surgicalactions160; the download group is the entry id).

Layout (verified 2026-11-01 on the download by data_engine.download: SurgicalActions160.zip, 44,841,751 bytes, sha256
291a7e3e5a8957f8584010d502605461ba307b09a6247518610a52d748db0688, extracted, then deleted) under
<raw> = /home/prachh/work/mmbu/raw/surgicalactions160:
  README.txt                    the class list ('01: Abdominal access' ... '16: Endobag-Out'), licence and citation
  <NN>_<name>/<NN>_<MM>.mp4     16 class folders (01_abdominal_access ... 16_endobag-out = the adapter_args.label_values
                                keys), each holding exactly 10 clips, MM = 01 ... 10, NN = the folder's number
  _downloads/                   the downloader's .done marker
Clips (all 160 probed and fully decoded with PyAV, 2026-11-01): MP4 (brand isom, muxer Lavf57.41.100), H.264 High,
yuv420p, coded 320 x 240 with a 4:3 sample aspect ratio, i.e. 427 x 240 display pixels (README.txt '427×240 pixels'),
constant 25 fps (time base 1/12800, pts 0, 512, 1024, ...; B-frames are decoded in presentation order), 50-125 frames
(2-5 s; 19,021 in total, equal to each stream's frame count). README.txt says 51-126 frames and 19,181 in total, exactly
one frame more for every clip. 130 clips carry an AAC audio stream; the 30 clips of classes 01, 15 and 16 have none (a
per-class encoding artefact; audio is never read). The container tags (major_brand, minor_version, compatible_brands,
encoder) are identical in all clips, and the stream tags are only language and handler_name: no creation_time, title or
other tag identifies a source recording.

Checks (from directory listings, before any clip is opened; AdapterError, so a partial or changed raw copy never becomes
a record set): the class folders at the raw root equal the label_values keys (folders starting with '_' belong to the
pipeline and are ignored); every label_values value is a registry native and every native is mapped; each class folder
holds exactly clips_per_class files, all named '<NN>_<MM>.mp4' with the folder's NN.

Labels: the clip's class folder, mapped to the registry native (the README.txt class name) by label_values. Every frame
sampled from a clip takes the clip's class (README.txt: each class is 'represented by exactly 10 examples').

Split and groups: there is no official split (registry split.official none), so every clip is official 'train'
(split_default; ctx.usable() is still asked before a clip is opened). The group is the clip id '<NN>_<MM>' (group_from on
the record relpath '<folder>/<NN>_<MM>.mp4#f<FFF>'). README.txt says the clips come from 59 recordings, but nothing in
the release maps clips to recordings (LapGyn4 frames identify the recordings of 97 clips: registry
adapter_args.cross_entry_check), and holdout_frac is 0 (registry split.notes): every record is 'train', none is held out.

Frames: per clip, frames_per_clip frames at the centres of that many equal parts of its n decoded frames, index
floor((2k + 1) n / (2 frames_per_clip)) for k = 0 .. frames_per_clip - 1 (five frames: 10, 30, 50, 70 and 90%; n = 125
gives 12, 37, 62, 87 and 112, and the middle one, floor(n / 2), is the paper's 'centered frame' keyframe). n is the
stream's frame count from the container (no decode needed); a decode that yields another count, or pts that do not
increase, raises. Each picked frame is resized to the display size (sample aspect ratio applied: 427 x 240, Lanczos) and
written once as JPEG q<jpeg_quality> 4:4:4 to <raw>/_derived/frames/<NN_MM>/<NN_MM>_f<FFF>.jpg by atomic rename; a clip
is decoded only when one of its frames is missing.

Content filter (content_filter {min_lit, min_edge, min_std}; label-independent, measured on the written JPEG): a frame is
dropped (skip:uninformative:<native>) when its lit fraction (max channel > 40) is below min_lit (black or dark), when the
edge strength of its central crop (middle half of each axis; mean absolute horizontal plus vertical grey difference) is
below min_edge (blank, fogged or fully defocused), or when the standard deviation of its grey values is below min_std
(near-uniform). A clip that loses every frame is counted (clips_without_frames:<native>). Thresholds and their review are
in the registry entry (adapter_args.content_filter_evidence).

Cross-entry drops (drop_clips {clip id: reason}): clips whose frames show a scene of a held-out (MSV-ID) group of another
entry from the same video archive (lapgyn4_*; registry adapter_args.cross_entry_check) are dropped whole
(skip:cross_entry_holdout_match), because this entry trains on every clip. Every listed clip must exist.
"""
from __future__ import annotations

import os
import re
from fractions import Fraction
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.guard import assert_not_quarantined

FOLDER = re.compile(r"^(?P<nn>\d{2})_[a-z][a-z_-]*$")
CLIP = re.compile(r"^(?P<nn>\d{2})_(?P<mm>\d{2})\.mp4$")
CLIP_ID = re.compile(r"^\d{2}_\d{2}$")
FRAMES_DIR = "_derived/frames"
FILTER_KEYS = {"min_lit", "min_edge", "min_std"}


# ---- listing and checks -----------------------------------------------------------------------------------------------
def class_folders(raw: Path, label_values: dict[str, str], natives: list[str]) -> list[str]:
    """The class folder names in label_values order; raises unless the folders at the raw root (other than '_' pipeline
    folders) are exactly the label_values keys, every key is a '<NN>_<name>' folder with a distinct NN, and the values
    are exactly the registry natives (one folder per native)."""
    keys = list(label_values)
    bad = [k for k in keys if not FOLDER.match(k)]
    if bad:
        raise AdapterError(f"surgicalactions160: label_values keys {bad} are not '<NN>_<name>' folder names")
    if len({k[:2] for k in keys}) != len(keys):
        raise AdapterError("surgicalactions160: two label_values folders share a class number")
    values = list(label_values.values())
    if sorted(values) != sorted(natives) or len(set(values)) != len(values):
        raise AdapterError(f"surgicalactions160: label_values maps to {sorted(values)}, not one folder per registry native "
                           f"{sorted(natives)}")
    found = []
    if raw.is_dir():
        with os.scandir(raw) as it:
            found = sorted(e.name for e in it if e.is_dir() and not e.name.startswith("_"))
    if found != sorted(keys):
        raise AdapterError(f"surgicalactions160: class folders {found} in {raw} differ from the label_values keys "
                           f"{sorted(keys)}")
    return keys


def folder_clips(folder: Path, expected: int) -> list[str]:
    """Clip ids '<NN>_<MM>' of one class folder, sorted. Raises unless the folder holds exactly `expected` entries, all
    files named '<NN>_<MM>.mp4' with the folder's NN (listed by name only; nothing is opened)."""
    nn = folder.name[:2]
    with os.scandir(folder) as it:
        entries = sorted(it, key=lambda e: e.name)
    ids = []
    for e in entries:
        m = CLIP.match(e.name)
        if not e.is_file() or not m:
            raise AdapterError(f"surgicalactions160: unexpected entry {folder.name}/{e.name}")
        if m["nn"] != nn:
            raise AdapterError(f"surgicalactions160: clip {e.name} lies in the folder of class {nn} ({folder.name})")
        ids.append(f"{m['nn']}_{m['mm']}")
    if len(ids) != expected:
        raise AdapterError(f"surgicalactions160: {folder.name} holds {len(ids)} clips, expected {expected} (partial or "
                           "changed raw copy?)")
    return ids


def drop_plan(drop_clips: dict | None, present: set[str]) -> dict[str, str]:
    """{clip id: reason} from adapter_args.drop_clips; raises on a malformed id, an empty reason or a clip not on disk."""
    out = {}
    for clip, reason in (drop_clips or {}).items():
        clip = str(clip)
        if not CLIP_ID.match(clip):
            raise AdapterError(f"surgicalactions160: drop_clips key {clip!r} is not a clip id '<NN>_<MM>'")
        if not str(reason or "").strip():
            raise AdapterError(f"surgicalactions160: drop_clips[{clip}] gives no reason")
        out[clip] = str(reason)
    missing = sorted(set(out) - present)
    if missing:
        raise AdapterError(f"surgicalactions160: drop_clips names clips that are not on disk: {missing}")
    return out


# ---- frames -----------------------------------------------------------------------------------------------------------
def pick_frames(n: int, k: int) -> list[int]:
    """Frame indices at the centres of k equal parts of n frames: floor((2i + 1) n / (2k)), i = 0 .. k - 1."""
    if k < 1:
        raise AdapterError(f"surgicalactions160: frames_per_clip {k} < 1")
    if n < k:
        raise AdapterError(f"surgicalactions160: {n} frames cannot give {k} distinct frames")
    return [(2 * i + 1) * n // (2 * k) for i in range(k)]


def display_size(width: int, height: int, sar: Fraction | None) -> tuple[int, int]:
    """Square-pixel size of a frame with sample aspect ratio `sar` (widen when sar > 1, heighten when sar < 1)."""
    if not sar or sar == 1:
        return width, height
    if sar > 1:
        return int(round(width * sar)), height
    return width, int(round(height / sar))


def probe_clip(path: Path) -> dict:
    """{frames, width, height, sar} of the clip's first video stream, from the container (no decode)."""
    import av
    with av.open(str(path)) as c:
        if not c.streams.video:
            raise AdapterError(f"surgicalactions160: {path.name} has no video stream")
        s = c.streams.video[0]
        cc = s.codec_context
        return {"frames": int(s.frames or 0), "width": cc.width, "height": cc.height,
                "sar": Fraction(cc.sample_aspect_ratio) if cc.sample_aspect_ratio else None}


def _atomic_save(img: Image.Image, path: Path, **kw) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix}")
    img.save(tmp, **kw)
    os.replace(tmp, path)


def extract_frames(path: Path, wanted: dict[int, Path], n: int, size: tuple[int, int], quality: int, stats) -> None:
    """Decode the clip and write each wanted frame index that has no JPEG yet, resized to `size` (square pixels), as JPEG
    q`quality` 4:4:4 (atomic rename). Raises unless the decode yields exactly n frames with increasing pts."""
    todo = {i: p for i, p in wanted.items() if not p.exists()}
    if not todo:
        return
    import av
    count, last_pts = 0, None
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        for frame in c.decode(s):
            if frame.pts is None or (last_pts is not None and frame.pts <= last_pts):
                raise AdapterError(f"surgicalactions160: {path.name}: frame {count} has pts {frame.pts} after {last_pts}")
            last_pts = frame.pts
            out = todo.pop(count, None)
            if out is not None:
                img = frame.to_image()
                if img.size != tuple(size):
                    img = img.resize(tuple(size), Image.LANCZOS)
                _atomic_save(img, out, format="JPEG", quality=quality, subsampling=0)
                stats["frames_written"] += 1
            count += 1
    if count != n:
        for p in wanted.values():                         # a clip with the wrong count leaves no frame behind
            p.unlink(missing_ok=True)
        raise AdapterError(f"surgicalactions160: {path.name} decodes to {count} frames, its stream declares {n}")


def frame_measures(path: Path) -> dict[str, float]:
    """{lit, edge, std} of one frame: lit = fraction of pixels whose max channel > 40; edge = mean absolute horizontal +
    vertical grey difference in the central crop (middle half of each axis); std = standard deviation of the grey
    values of the whole frame."""
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGB")).astype(np.float32)
    grey = a.mean(axis=2)
    h, w = grey.shape
    c = grey[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
    edge = float(np.abs(np.diff(c, axis=1)).mean() + np.abs(np.diff(c, axis=0)).mean())
    return {"lit": float((a.max(axis=2) > 40).mean()), "edge": edge, "std": float(grey.std())}


def uninformative(m: dict[str, float], cfg: dict) -> bool:
    return bool(cfg) and (m["lit"] < cfg["min_lit"] or m["edge"] < cfg["min_edge"] or m["std"] < cfg["min_std"])


# ---- entry point ------------------------------------------------------------------------------------------------------
def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    natives = [lab["native"] for lab in ctx.entry["labels"]]
    label_values = {str(k): v for k, v in (a.get("label_values") or {}).items()}
    folders = class_folders(ctx.raw, label_values, natives)
    expected = int(a.get("clips_per_class", 10))
    clips = {f: folder_clips(ctx.raw / f, expected) for f in folders}
    drop = drop_plan(a.get("drop_clips"), {c for ids in clips.values() for c in ids})
    k = int(a.get("frames_per_clip", 5))
    quality = int(a.get("jpeg_quality", 95))
    cfg = a.get("content_filter") or {}
    if cfg and set(cfg) != FILTER_KEYS:
        raise AdapterError(f"surgicalactions160: content_filter needs {sorted(FILTER_KEYS)}; got {sorted(cfg)}")
    frames_dir = ctx.raw / FRAMES_DIR
    for folder in folders:
        native = label_values[folder]
        for clip in clips[folder]:
            rel_clip = f"{folder}/{clip}.mp4"
            split = ctx.official_split(rel_clip)
            if not ctx.usable(split):                     # decided from the path before the clip is opened
                continue
            if clip in drop:
                ctx.stats["skip:cross_entry_holdout_match"] += 1
                ctx.stats[f"clips_dropped:{native}"] += 1
                continue
            path = ctx.raw / rel_clip
            assert_not_quarantined(path)
            info = probe_clip(path)
            size = display_size(info["width"], info["height"], info["sar"])
            ctx.stats[f"clip:{info['width']}x{info['height']}:sar{info['sar']}"] += 1
            ctx.stats["clips"] += 1
            ctx.stats["clip_frames"] += info["frames"]
            picks = pick_frames(info["frames"], k)
            out = {i: frames_dir / clip / f"{clip}_f{i:03d}.jpg" for i in picks}
            extract_frames(path, out, info["frames"], size, quality, ctx.stats)
            kept = 0
            for i in picks:
                if uninformative(frame_measures(out[i]), cfg):
                    ctx.stats[f"skip:uninformative:{native}"] += 1
                    continue
                kept += 1
                rec = ctx.record(out[i], f"{rel_clip}#f{i:03d}", split, labels=[native], size=list(size))
                if rec["group"] != clip:
                    raise AdapterError(f"surgicalactions160: group_from gives {rec['group']!r} for clip {clip}")
                yield rec
            if not kept:
                ctx.stats[f"clips_without_frames:{native}"] += 1
