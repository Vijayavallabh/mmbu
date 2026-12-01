"""Shared pieces of the EndoVis 2017 adapters (endovis2017_ris: Robotic Instrument Segmentation, endovis2017_kbd: Kidney
Boundary Detection). Both training releases come from Intuitive Surgical's da Vinci Xi recordings of porcine procedures
and store 1920 x 1080 frames whose camera image is the 1280 x 1024 window at (320, 28) (Data pages: 'To extract the
1280x1024 camera images from the video frames, crop the image from the pixel (320, 28)').

Recording sessions (groups, shared by both download groups): every sequence folder of both releases holds a
camera_calibration.txt with the stereo calibration of the endoscope it was recorded with. The files come in two
formats: a short one (1,101 bytes: the 12 parameter lines of CAL_KEYS) and a long one (3,533-3,535 bytes: the same 12
lines with identical values plus calibration status and time, uncertainties and target pose; RIS 5, RIS 6, KBD 5). The file md5
therefore splits one calibration in two, so sessions are keyed by calibration_key(): the md5 of the 12 parameter values
(verified 2026-11-30: 9 distinct files but 7 distinct calibrations over the 8 RIS and 15 KBD sequences). RIS 1-2 share
their calibration with KBD 1-2, RIS 3 with RIS 5 and 8, RIS 4 with KBD 5, 14 and 15; the linked RIS and KBD sequences
show the same anatomy and instruments (no frame is shared: data_engine/adapters/custom/endovis2017_ris.py), and the
EndoVis 2018 release repeats KBD 2-4 and 11 under the same calibrations (registry endovis2017_kbd notes), so a shared
calibration marks one recording session (at worst it merges sessions recorded on one calibration, which only coarsens
the groups). adapter_args.sessions names each session 'session_<first 8 hex of its calibration key>' with the full key
and the sequences of each release:
    {name: {"calibration": "<32 hex>", "ris": [seq, ...], "kbd": [seq, ...]}}
session_group() returns the session a sequence folder belongs to and raises when the release on disk disagrees with
that map (a changed or missing calibration, a sequence in no session or in two), so every entry of both releases groups
the same recordings together whatever the holdout setting.
"""
from __future__ import annotations

import hashlib
import multiprocessing
import os
import re
import threading
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError

FRAME_SIZE = (1920, 1080)               # (width, height) of every left frame and label image of both releases
CROP_BOX = (320, 28, 1600, 1052)        # camera window (x0, y0, x1, y1): 1280 x 1024 from pixel (320, 28)
CROP_SIZE = (CROP_BOX[2] - CROP_BOX[0], CROP_BOX[3] - CROP_BOX[1])
MAX_WORKERS = 6                         # the node is shared (task rule: at most 6 processes)
FRAME_RE = re.compile(r"^frame(?P<f>\d{3})\.png$")
SESSION_RE = re.compile(r"^session_(?P<h>[0-9a-f]{8})$")
RELEASES = ("ris", "kbd")
CAL_KEYS = ("Width", "Height", "Camera-0-F", "Camera-0-C", "Camera-0-Alpha", "Camera-0-K", "Camera-1-F", "Camera-1-C",
            "Camera-1-Alpha", "Camera-1-K", "Extrinsic-Omega", "Extrinsic-T")   # the stereo calibration (short file format)


def crop_box(args: dict) -> tuple[int, int, int, int]:
    box = tuple(int(v) for v in args.get("crop_box", CROP_BOX))
    if box != CROP_BOX:
        raise AdapterError(f"crop_box {box} differs from the Data pages' window {CROP_BOX}")
    return box


def calibration_key(path: Path) -> str:
    """md5 of the stereo calibration in a camera_calibration.txt: the values of the CAL_KEYS lines ('Key: values  //
    comment'), whitespace normalized, in CAL_KEYS order. A short-format and a long-format file of one calibration give the
    same key; a missing or repeated parameter line raises."""
    vals: dict[str, str] = {}
    for line in path.read_text(encoding="latin-1").splitlines():
        body = line.split("//", 1)[0]
        if ":" not in body:
            continue
        k, v = (t.strip() for t in body.split(":", 1))
        if k in CAL_KEYS:
            if k in vals:
                raise AdapterError(f"{path}: calibration line {k!r} appears twice")
            vals[k] = " ".join(v.split())
    missing = [k for k in CAL_KEYS if not vals.get(k)]
    if missing:
        raise AdapterError(f"{path}: calibration lines {missing} missing or empty")
    return hashlib.md5("\n".join(f"{k}: {vals[k]}" for k in CAL_KEYS).encode()).hexdigest()


def check_sessions(sessions: dict) -> dict[tuple[str, int], str]:
    """{(release, sequence): session name} from adapter_args.sessions; raises on a malformed map (bad name or calibration
    key, a name that is not 'session_' + the key's first 8 hex, an unknown key, a sequence listed twice)."""
    if not isinstance(sessions, dict) or not sessions:
        raise AdapterError("adapter_args.sessions is missing or empty")
    where: dict[tuple[str, int], str] = {}
    for name, s in sessions.items():
        m = SESSION_RE.match(str(name))
        key = str((s or {}).get("calibration", ""))
        if not m or not re.fullmatch(r"[0-9a-f]{32}", key) or key[:8] != m.group("h"):
            raise AdapterError(f"session {name!r}: name must be 'session_' + the first 8 hex of its calibration key "
                               f"({key!r})")
        unknown = set(s) - {"calibration", *RELEASES}
        if unknown:
            raise AdapterError(f"session {name!r}: unknown keys {sorted(unknown)}")
        for rel in RELEASES:
            for seq in s.get(rel) or []:
                slot = (rel, int(seq))
                if slot in where:
                    raise AdapterError(f"{rel} sequence {seq} is listed in sessions {where[slot]!r} and {name!r}")
                where[slot] = str(name)
    return where


def session_group(sessions: dict, release: str, seq: int, seq_dir: Path) -> str:
    """The session of one sequence folder, checked against the calibration key of its camera_calibration.txt."""
    where = check_sessions(sessions)
    name = where.get((release, int(seq)))
    if name is None:
        raise AdapterError(f"{release} sequence {seq} is in no adapter_args.sessions entry")
    cal = seq_dir / "camera_calibration.txt"
    if not cal.is_file():
        raise AdapterError(f"{cal} is missing (the session of {release} sequence {seq} cannot be checked)")
    got = calibration_key(cal)
    if got != sessions[name]["calibration"]:
        raise AdapterError(f"{release} sequence {seq}: calibration key {got} is not {name}'s "
                           f"{sessions[name]['calibration']} (release changed?)")
    return name


def frame_number(name: str) -> int | None:
    m = FRAME_RE.match(name)
    return int(m.group("f")) if m else None


def atomic_save(img: Image.Image, dst: Path, **kw) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp{dst.suffix}")
    img.save(tmp, **kw)
    os.replace(tmp, dst)


def load_frame_window(path: Path) -> tuple[Image.Image, str]:
    """(1280 x 1024 RGB camera window, md5 of the file bytes) of one 1920 x 1080 left frame."""
    data = path.read_bytes()
    md5 = hashlib.md5(data).hexdigest()
    import io
    with Image.open(io.BytesIO(data)) as im:
        if im.size != FRAME_SIZE:
            raise AdapterError(f"{path}: frame size {im.size}, expected {FRAME_SIZE}")
        rgb = im.convert("RGB").crop(CROP_BOX)
    return rgb, md5


def write_frame_jpeg(rgb: Image.Image, dst: Path, quality: int) -> None:
    """The camera window as JPEG (4:4:4) once; an existing file is kept (atomic rename, so it is always complete)."""
    if not dst.exists():
        atomic_save(rgb, dst, format="JPEG", quality=int(quality), subsampling=0)


def write_map(lm: np.ndarray, dst: Path) -> None:
    """An 8-bit label map once (atomic); an existing file with the same content is kept, a different one replaced."""
    if dst.exists():
        with Image.open(dst) as im:
            old = np.asarray(im)
        if old.shape == lm.shape and np.array_equal(old, lm):
            return
    atomic_save(Image.fromarray(lm.astype(np.uint8)), dst, format="PNG")


def read_gray_window(path: Path) -> tuple[np.ndarray, int]:
    """(label image values in the camera window as int16, pixels whose R, G, B differ). RGB label images (RIS sequence
    7, KBD sequence 15) store R = G = B; a pixel whose channels differ is set to 0 (none of the labelled values)."""
    with Image.open(path) as im:
        if im.size != FRAME_SIZE:
            raise AdapterError(f"{path}: label size {im.size}, expected {FRAME_SIZE}")
        a = np.asarray(im)
    x0, y0, x1, y1 = CROP_BOX
    if a.ndim == 3:
        a = a[y0:y1, x0:x1, :3].astype(np.int16)
        diff = (a[..., 0] != a[..., 1]) | (a[..., 0] != a[..., 2])
        g = a[..., 0].copy()
        g[diff] = 0
        return g, int(diff.sum())
    if a.ndim != 2:
        raise AdapterError(f"{path}: unexpected label image shape {a.shape}")
    return a[y0:y1, x0:x1].astype(np.int16), 0


def mp_context():
    """'fork' when the caller runs no other thread, else 'forkserver' (compact feeds records from a thread)."""
    return multiprocessing.get_context("fork" if threading.active_count() == 1 else "forkserver")


def run_pool(fn, jobs: list, workers: int):
    """fn over jobs in a process pool of at most MAX_WORKERS (results in job order); in-process when workers == 1."""
    workers = max(1, min(MAX_WORKERS, int(workers)))
    if workers == 1 or len(jobs) <= 1:
        for j in jobs:
            yield fn(j)
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp_context()) as ex:
        yield from ex.map(fn, jobs, chunksize=4)
