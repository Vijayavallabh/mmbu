"""ERDES adapter (registry entries erdes_rd_diagnosis and erdes_macular_status; download_group erdes).

Layout after the user's download (Zenodo record 18644370: clips.zip and splits.zip into raw/erdes/_downloads/) and
`data_engine.download --local`, which extracts only the members of fetch_lists/erdes_split.json (fetch_config erdes):
  <raw>/clips/<leaf>/<random_id>_<counter>.mp4   the 1,890 training clips of erdes_split.json, nothing else
  <raw>/splits/<task>/train.csv                  the 5 official training lists (columns path,label); the 10
                                                 validation and test lists are never extracted
<leaf> is one of the six labelled folders of the paper's Figure 5 (erdes_split.LEAVES).

Checks, all before a clip is opened (AdapterError, so a partial or changed copy never becomes a record set):
  - the five training lists are the only files under splits/, and each one's sha256 equals the one recorded at
    registration (erdes_split.json 'split_lists');
  - the training set recomputed from those five lists (a clip trains only when it is in the train list of every task
    covering its folder, erdes_split.TASK_FOLDERS, which at registration equalled 'every list naming it puts it in
    train' over all 15 lists; then the identical-copy rules) equals erdes_split.json 'train_clips';
  - the mp4 files under clips/ are exactly 'train_clips' (names and byte sizes): no validation or test clip of any task
    is on disk, and none is missing;
  - no two training clips are byte-identical (sha256): copies were resolved at registration from the CRC-32 of the
    central directory, and this confirms it on the bytes.

Labels (the folder names, as the paper's 'Labels were recorded at clip level through folder assignment'):
  mode diagnosis: Normal | Posterior_Vitreous_Detachment | Retinal_Detachment (any of the four RD subfolders);
  mode macula:    Macula_Detached | Macula_Intact, for the Retinal_Detachment clips only (other clips are skipped).
The anatomical subfolders (TD, ND, Bilateral) are never labels, as in the paper's five tasks.

Frames: frames_per_clip frames per clip at the centres of equal parts of its frames (surgicalactions160.pick_frames),
resized to square pixels and written once as JPEG to <raw>/_derived/frames/<clip>/<clip>_f<NNN>.jpg; both entries read
the same files. The frame count comes from the container, or from a decode when the container gives none. Labels are
clip-level (paper: 'Frame-level annotations were not performed'), so every frame takes its clip's label.

Split and groups: every listed clip is official 'train' (decided from erdes_split.json before a clip is opened); the
group is the clip ('<random_id>_<counter>', unique), and the holdout hashes it under download_group erdes, so both
entries hold out the same clips. The release removed patient identifiers (paper), so clips of one patient cannot be
grouped; see the registry notes.
"""
from __future__ import annotations

import csv
import hashlib
import io
import os
from collections import Counter
from pathlib import Path
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.surgicalactions160 import (display_size, extract_frames, frame_measures, pick_frames,
                                                            probe_clip, uninformative)
from data_engine.fetch_lists import erdes_split
from data_engine.guard import assert_not_quarantined

FRAMES_DIR = "_derived/frames"
MODES = ("diagnosis", "macula")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_lists(raw: Path, listing: dict) -> dict[str, dict[str, bytes]]:
    """The extracted split lists (the members of erdes_split.json that are split lists: the five train.csv files), each
    equal (sha256) to the registration's copy; no other file may lie under splits/ (the validation and test lists are
    never extracted, so one on disk means the extraction did not follow the list)."""
    want = [m for m in listing["members"] if m in listing["split_lists"]]
    if not want or any(not m.endswith("/train.csv") for m in want):
        raise AdapterError(f"erdes: the member list must name the training lists only, not {sorted(want)[:3]}")
    found = sorted(Path(d, f).relative_to(raw).as_posix() for d, _, fs in os.walk(raw / "splits") for f in fs)
    extra = sorted(set(found) - set(want))
    if extra:
        raise AdapterError(f"erdes: {extra[:3]} under splits/ are not extracted lists; only the training lists are")
    out: dict[str, dict[str, bytes]] = {}
    for member in want:
        meta = listing["split_lists"][member]
        path = raw / member
        if not path.is_file():
            raise AdapterError(f"erdes: split list {member} is missing")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != meta["sha256"]:
            raise AdapterError(f"erdes: {member} differs from the list read at registration")
        _, task, name = member.split("/")
        out.setdefault(task, {})[name[: -len(".csv")]] = data
    return out


def training_clips(lists: dict[str, dict[str, bytes]], listing: dict) -> dict[str, int]:
    """{clip below clips/: bytes} from the five training lists (strict rule through erdes_split.TASK_FOLDERS) minus the
    copies dropped at registration; must equal erdes_split.json 'train_clips'."""
    if set(lists) != set(erdes_split.TASKS) or any(set(v) != {"train"} for v in lists.values()):
        raise AdapterError(f"erdes: split lists {sorted((t, sorted(v)) for t, v in lists.items())}, expected the "
                           f"train list of each task {sorted(erdes_split.TASKS)}")
    rows = {t: tuple(sum(listing["tasks"][t][s].values()) for s in erdes_split.SPLITS) for t in erdes_split.TASKS}
    try:
        where = erdes_split.parse_lists(lists, rows)
    except erdes_split.ListError as e:
        raise AdapterError(str(e)) from e
    trainable = erdes_split.trainable_from_train_lists(where)
    dropped = {c for v in listing["dropped"].values() for c in v}
    want = {c["clip"]: int(c["bytes"]) for c in listing["train_clips"]}
    if trainable - dropped != set(want):
        raise AdapterError("erdes: the training clips derived from the lists differ from erdes_split.json")
    return want


def check_clips(raw: Path, want: dict[str, int]) -> None:
    """The mp4 files under clips/ are exactly the training clips, with their sizes; none is a copy of another."""
    found = {}
    root = raw / "clips"
    for dirpath, _, files in os.walk(root):
        for name in files:
            if name.startswith(".") or not name.lower().endswith(".mp4"):
                continue
            rel = Path(dirpath, name).relative_to(root).as_posix()
            found[rel] = Path(dirpath, name).stat().st_size
    extra, missing = sorted(set(found) - set(want)), sorted(set(want) - set(found))
    if extra:
        raise AdapterError(f"erdes: {len(extra)} clip(s) on disk are not training clips (e.g. {extra[:3]}); a "
                           "validation or test clip must never be extracted")
    if missing:
        raise AdapterError(f"erdes: {len(missing)} training clip(s) missing (e.g. {missing[:3]})")
    bad = sorted(c for c in want if found[c] != want[c])
    if bad:
        raise AdapterError(f"erdes: {len(bad)} clip(s) differ in size from the central directory (e.g. {bad[:3]})")


def check_no_copies(raw: Path, clips: list[str], stats: Counter) -> None:
    seen: dict[str, str] = {}
    for c in clips:
        digest = _sha256(raw / "clips" / c)
        if digest in seen:
            raise AdapterError(f"erdes: training clips {seen[digest]} and {c} are byte-identical")
        seen[digest] = c
    stats["clips_sha256_distinct"] = len(seen)


def clip_label(clip: str, mode: str) -> str | None:
    diagnosis, macula = erdes_split.LEAVES[clip.rsplit("/", 1)[0]]
    return diagnosis if mode == "diagnosis" else macula


def frame_count(path: Path) -> int:
    """Frames of the clip's first video stream: the container's count, or a full decode when it gives none."""
    info = probe_clip(path)
    if info["frames"]:
        return info["frames"]
    import av
    with av.open(str(path)) as c:
        return sum(1 for _ in c.decode(c.streams.video[0]))


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    mode = a.get("mode")
    if mode not in MODES:
        raise AdapterError(f"erdes: adapter_args.mode must be one of {MODES}, not {mode!r}")
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    expected = {v[0] if mode == "diagnosis" else v[1] for v in erdes_split.LEAVES.values()} - {None}
    if natives != expected:
        raise AdapterError(f"erdes: registry natives {sorted(natives)} differ from the folder labels {sorted(expected)}")
    listing = erdes_split.load(Path(a["split_list"]) if a.get("split_list") else erdes_split.OUT)
    lists = check_lists(ctx.raw, listing)
    want = training_clips(lists, listing)
    check_clips(ctx.raw, want)
    clips = sorted(want)
    if a.get("verify_copies", True):
        check_no_copies(ctx.raw, clips, ctx.stats)
    k = int(a.get("frames_per_clip", 3))
    quality = int(a.get("jpeg_quality", 95))
    cfg = a.get("content_filter") or {}
    for clip in clips:
        native = clip_label(clip, mode)
        if native is None:
            ctx.stats["skip:not_in_label_space"] += 1
            continue
        rel_clip = f"clips/{clip}"
        split = "train"                                      # every listed clip is in the training list of every task
        if not ctx.usable(split):
            continue
        path = ctx.raw / rel_clip
        assert_not_quarantined(path)
        info = probe_clip(path)
        n = frame_count(path)
        size = display_size(info["width"], info["height"], info["sar"])
        picks = pick_frames(n, min(k, n))
        stem = Path(clip).stem
        out = {i: ctx.raw / FRAMES_DIR / stem / f"{stem}_f{i:03d}.jpg" for i in picks}
        extract_frames(path, out, n, size, quality, ctx.stats)
        ctx.stats["clips"] += 1
        kept = 0
        for i in picks:
            if uninformative(frame_measures(out[i]), cfg):
                ctx.stats[f"skip:uninformative:{native}"] += 1
                continue
            kept += 1
            yield ctx.record(out[i], f"{rel_clip}#f{i:03d}", split, labels=[native], size=list(size),
                             group_override=stem)
        if not kept:
            ctx.stats[f"clips_without_frames:{native}"] += 1
