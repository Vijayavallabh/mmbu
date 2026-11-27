"""CholecT50 adapter (registry entries cholect50_verb and cholect50_target; download_group cholect50). The two entries
differ only in adapter_args.mode: 'verb' labels a frame with the verb of its action triplets, 'target' with the target.

Layout (verified 2026-11-27 on the members extracted from the team's CholecT50.zip; fetch_config cholect50.extract),
below <raw>/<root>/ with root 'CholecT50':
  videos/VIDxx/NNNNNN.png   1-fps frames, NNNNNN = the 0-based frame index (= second) zero-padded to 6 digits, no gaps;
                            all 25,489 frames are 854 x 480 8-bit RGB PNG
  labels/VIDxx.json         keys annotations, fps (1), num_frames, video (the id), categories, info (version 2.0),
                            licenses
  label_mapping.txt, README.md (release 2.0; it defers the format to the GitHub docs), LICENSE (CC BY-NC-SA 4.0)
Only the 12 usable videos were extracted: VID01 1,734 frames, VID02 2,840, VID04 1,523, VID13 982, VID15 2,059,
VID18 1,943, VID23 1,636, VID25 2,130, VID27 2,085, VID31 3,946, VID36 2,388, VID40 2,223. In every JSON num_frames
equals the number of PNG files and the annotation keys are exactly 0 .. num_frames - 1.

JSON format (docs/README-Format.md on the dataset's GitHub page: 'Each triplet instance is a vector of 15 items
describing the triplet, instrument, verb, target, and phase'; ID, SC = 1 for ground truth, BX BY BW BH = -1 for absence;
checked on the files): annotations maps a frame id to a list of 15-value vectors
  [triplet id, instrument id, SC, BX, BY, BW, BH, verb id, target id, SC, BX, BY, BW, BH, phase id].
The categories (instrument 6, verb 10, target 15, triplet 100, phase 7) are identical in the 12 JSONs; verb 9 is
'null_verb' and target 14 is 'null_target' (an instrument in view that performs no action; triplets 94-99). Measured on
the 42,578 vectors: SC is always 1 and every box value is -1 (release 2.0 has no boxes); every action vector's triplet
name equals '<instrument>,<verb>,<target>' of its own ids, as in label_mapping.txt (40,474 vectors); the 2,104 frames
without an action hold one vector whose triplet, instrument, verb and target ids are -1; the phase is constant within a
frame. Labels are taken by NAME (categories.verb / categories.target of the same JSON, mapped by
adapter_args.label_values), and the adapter raises when the JSON breaks any of these rules or its vocabulary differs
from the registry natives.

Videos and splits: every usable video is a training video of the Rendezvous split (the only fixed CholecT50 split with a
public test set; arXiv:2204.05235 Table 2), so every record is official_split 'train' and no validation material is on
disk. The usable set is fixed in this module: Rendezvous training videos inside Cholec80 1-40 that are not test or
validation in any Cholec80-derived split (USABLE, the registry's split.notes). adapter_args.train_videos and
holdout_videos must lie in it, and a train video may not be a cholec80_* validation video (1, 2, 16, 17, 28). The video
folders and label files on disk are checked by name before anything is opened: a video id outside the two lists
(above all a test or validation video, which the extraction rules never write) raises, and its folder is never listed.

Records (adapter_args.record_rule): a frame with at least one action vector becomes a record only when all its vectors
carry one and the same verb (mode verb) or target (mode target) and that value is not the null one: the null name maps
to None in label_values. Frames are counted and skipped as no_triplet, several_<mode>s, null_<mode>_only or
null_<mode>_with_other. A kept frame whose label has a stride in adapter_args.class_stride_s is used only when
frame % stride == 0 (frame = second), which thins the long runs of near-identical frames of the dominant classes. Last,
blacked-out frames are dropped (skip:black_frame): README.md says out-of-body views are 'censored by entirely black
(RGB 0 0 0) frames'; 434 frames are all zero and every other frame has a pixel above 30, so the test is exact. 30
black frames carry action vectors; 28 of them pass the label rule in each mode (27 grasp / specimen_bag, 1 retract /
liver). Each record carries the frame's triplet names, phase name, video id and frame index besides the label.

Measured on the 12 videos (25,489 frames, 23,385 with an action): one shared non-null verb in 8,549 frames, several
verbs in 12,347, the null verb alone in 550 and beside another verb in 1,939; one shared non-null target in 12,453
frames, several targets in 8,443 (the null cases are the same frames). Records with the registry strides:
cholect50_verb 4,005 (train 2,979, holdout 1,026), cholect50_target 4,563 (train 3,418, holdout 1,145); per-class
counts are in the registry status. adhesion and cystic_pedicle occur only in VID02, so they have holdout records and no
training record.

Groups and holdout: group = 'videoNN' (Cholec80 naming; README.md: 'The video IDs ... are consistent across these
datasets'), set by the adapter. Videos in holdout_videos (VID01, VID02: validation videos of the cholec80_* entries)
are split 'holdout'; every other video takes core's group hash under holdout_namespace (cholecseg8k), the side its
frames take in cholecseg8k and the cholec80_* entries (all ten training videos hash to 'train'). Both entries therefore
hold out the same videos.
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Callable, Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.guard import assert_not_quarantined

MODES = {"verb": 7, "target": 8}          # position of the verb / target id in a 15-value instance vector
INSTRUMENT, PHASE, VECTOR_LEN = 1, 14, 15

# Video ids (README: consistent across the CAMMA datasets). arXiv:2204.05235 Table 2 (Rendezvous split) and Table 3
# (CholecTriplet challenges); the Cholec80-CVS baseline split (registry cholec80_cvs_* split.official).
RENDEZVOUS_TRAIN = frozenset({1, 2, 4, 5, 13, 15, 18, 22, 23, 25, 26, 27, 31, 35, 36, 40, 43, 47, 48, 49, 52, 56, 57,
                              60, 62, 65, 66, 68, 70, 75, 79, 92, 96, 103, 110})
RENDEZVOUS_VAL = frozenset({8, 12, 29, 50, 78})
RENDEZVOUS_TEST = frozenset({6, 10, 14, 32, 42, 51, 73, 74, 80, 111})
CHALLENGE_TEST = frozenset({92, 96, 103, 110, 111})
CHOLEC80_CVS_TEST = frozenset({5, 6, 7, 9, 14, 22, 24, 26, 29, 33, 35, 39, 53, 55, 61})
CHOLEC80_VAL = frozenset({1, 2, 16, 17, 28})      # val videos of the cholec80_* entries: never 'train' here
MAX_VIDEO = 40                                    # the Cholec80 policy never uses videos above 40
NEVER_READ = RENDEZVOUS_VAL | RENDEZVOUS_TEST | CHALLENGE_TEST | CHOLEC80_CVS_TEST
USABLE = frozenset(v for v in RENDEZVOUS_TRAIN if v <= MAX_VIDEO) - NEVER_READ

VIDEO_DIR = re.compile(r"^VID(\d{2,3})$")
LABEL_FILE = re.compile(r"^VID(\d{2,3})\.json$")
FRAME_FILE = re.compile(r"^(\d{6})\.png$")


def video_plan(a: dict) -> dict[int, str]:
    """{video id: 'train' | 'holdout'} from adapter_args.train_videos / holdout_videos, checked against USABLE."""
    plan: dict[int, str] = {}
    for side, key in (("train", "train_videos"), ("holdout", "holdout_videos")):
        for v in a.get(key) or []:
            v = int(v)
            if v in plan:
                raise AdapterError(f"cholect50: video {v} is listed twice")
            if v not in USABLE:
                why = "official test or validation material" if v in NEVER_READ else "not a usable training video"
                raise AdapterError(f"cholect50: video {v} is {why} (usable: {sorted(USABLE)})")
            plan[v] = side
    bad = sorted(v for v, side in plan.items() if side == "train" and v in CHOLEC80_VAL)
    if bad:
        raise AdapterError(f"cholect50: videos {bad} are validation videos of the cholec80_* entries (holdout only)")
    if not plan:
        raise AdapterError("cholect50: no train_videos / holdout_videos")
    return plan


def check_disk(root: Path, plan: dict[int, str]) -> None:
    """Names only: videos/ and labels/ must hold exactly the planned videos. No video folder is listed and no file is
    opened here, so an unplanned (e.g. test) video stops the adapter before anything of it is read."""
    for sub, pat in (("videos", VIDEO_DIR), ("labels", LABEL_FILE)):
        found = set()
        for name in sorted(os.listdir(root / sub)):
            m = pat.match(name)
            if not m:
                raise AdapterError(f"cholect50: unexpected entry {sub}/{name}")
            v = int(m.group(1))
            if v not in plan:
                why = "official test or validation material" if v in NEVER_READ else "not a listed video"
                raise AdapterError(f"cholect50: {sub}/{name} is on disk but is {why}; it must never be extracted or "
                                   "read")
            found.add(v)
        if found != set(plan):
            raise AdapterError(f"cholect50: {sub}/ lacks videos {sorted(set(plan) - found)}")


def frame_files(folder: Path, n: int) -> dict[int, Path]:
    """{frame index: path} of one video folder; the names must be exactly 000000.png .. (n - 1) zero-padded."""
    out = {}
    for name in os.listdir(folder):
        m = FRAME_FILE.match(name)
        if not m:
            raise AdapterError(f"cholect50: unexpected file {folder.name}/{name}")
        out[int(m.group(1))] = folder / name
    if set(out) != set(range(n)):
        raise AdapterError(f"cholect50: {folder.name} holds {len(out)} frames, the JSON num_frames is {n}")
    return out


def _int(x, where: str) -> int:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not float(x).is_integer():
        raise AdapterError(f"cholect50: {where}: id {x!r} is not an integer")
    return int(x)


def read_labels(path: Path, video: int) -> dict:
    """The video's label JSON, with its header checked (video id, fps 1, frame keys 0 .. num_frames - 1)."""
    doc = json.loads(path.read_text())
    for key in ("annotations", "categories", "num_frames", "video", "fps"):
        if key not in doc:
            raise AdapterError(f"cholect50: {path.name} has no '{key}'")
    if doc["video"] != video or doc["fps"] != 1:
        raise AdapterError(f"cholect50: {path.name}: video {doc['video']!r}, fps {doc['fps']!r} (expected {video}, 1)")
    if set(doc["annotations"]) != {str(f) for f in range(int(doc["num_frames"]))}:
        raise AdapterError(f"cholect50: {path.name}: annotation keys are not the frames 0 .. num_frames - 1")
    return doc


def check_vocabulary(cats: dict, mode: str, natives: set[str], map_value: Callable[[str], str | None],
                     label_values: dict) -> None:
    """The mode's category names must map onto the registry natives exactly (each native once; the null name to None),
    and every label_values key must be a category name (a misspelt null name would otherwise become a class)."""
    names = list(cats[mode].values())
    mapped = [map_value(n) for n in names]
    kept = [m for m in mapped if m is not None]
    if sorted(kept) != sorted(natives):
        raise AdapterError(f"cholect50: categories.{mode} {sorted(names)} do not map onto the registry natives "
                           f"{sorted(natives)}")
    stray = sorted(str(k) for k in label_values if str(k) not in names)
    if stray:
        raise AdapterError(f"cholect50: label_values keys {stray} are not categories.{mode} names")


def parse_frame(vectors: list, cats: dict, where: str) -> list[list[int]]:
    """The frame's action vectors (ids as ints). Raises on a malformed vector, a no-action vector beside others, a
    triplet whose name differs from '<instrument>,<verb>,<target>' of its own ids, or a phase that changes."""
    if not vectors:
        raise AdapterError(f"cholect50: {where}: empty annotation list")
    out = []
    phases = set()
    for vec in vectors:
        if not isinstance(vec, list) or len(vec) != VECTOR_LEN:
            raise AdapterError(f"cholect50: {where}: instance vector {vec!r} is not 15 values")
        ids = [_int(vec[k], where) for k in (0, INSTRUMENT, MODES["verb"], MODES["target"], PHASE)]
        phases.add(ids[4])
        if ids[0] == -1:
            if ids[1:4] != [-1, -1, -1] or len(vectors) != 1:
                raise AdapterError(f"cholect50: {where}: malformed no-action vector {vec!r}")
            continue
        try:
            name = cats["triplet"][str(ids[0])]
            parts = [cats["instrument"][str(ids[1])], cats["verb"][str(ids[2])], cats["target"][str(ids[3])]]
        except KeyError as e:
            raise AdapterError(f"cholect50: {where}: unknown category id {e} in {vec!r}") from None
        if name != ",".join(parts):
            raise AdapterError(f"cholect50: {where}: triplet {ids[0]} '{name}' differs from its ids {parts}")
        out.append(ids)
    if len(phases) != 1:
        raise AdapterError(f"cholect50: {where}: several phases {sorted(phases)} in one frame")
    return out


def frame_label(actions: list[list[int]], cats: dict, mode: str,
                map_value: Callable[[str], str | None]) -> tuple[str | None, str]:
    """(native, '') when every action vector of the frame carries one and the same non-null verb / target, else
    (None, skip reason)."""
    if not actions:
        return None, "no_triplet"
    pos = 2 if mode == "verb" else 3                       # in parse_frame's [triplet, instrument, verb, target, phase]
    names = {cats[mode][str(ids[pos])] for ids in actions}
    mapped = {map_value(n) for n in names}
    if len(names) > 1:
        return None, (f"null_{mode}_with_other" if None in mapped else f"several_{mode}s")
    label = mapped.pop()
    if label is None:
        return None, f"null_{mode}_only"
    return label, ""


def probe(path: Path) -> tuple[list[int], bool]:
    """([w, h], True when every pixel is 0)."""
    with Image.open(path) as im:
        size = list(im.size)
        ext = im.getextrema()
    top = max(e[1] for e in ext) if isinstance(ext[0], tuple) else ext[1]
    return size, top == 0


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    mode = a.get("mode")
    if mode not in MODES:
        raise AdapterError(f"cholect50: unknown mode {mode!r} (verb or target)")
    plan = video_plan(a)                                   # from adapter_args alone, before anything is read
    if not ctx.usable("train"):                            # every usable video is a Rendezvous training video
        return
    assert_not_quarantined(ctx.raw)
    root = ctx.raw / a.get("root", "CholecT50")
    if not ((root / "videos").is_dir() and (root / "labels").is_dir()):
        raise AdapterError(f"cholect50: {root} has no videos/ and labels/ folders")
    check_disk(root, plan)                                 # names only
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    label_values = a.get("label_values") or {}
    strides = {str(k): int(v) for k, v in (a.get("class_stride_s") or {}).items()}
    if set(strides) - natives or any(s < 1 for s in strides.values()):
        raise AdapterError(f"cholect50: class_stride_s {strides} must give strides >= 1 for registry natives only")
    ns = a.get("holdout_namespace")
    side_ctx = Context({"id": ns}, ctx.raw, ctx.work, a) if ns else ctx
    per_class = Counter()
    for v in sorted(plan):
        name, group = f"VID{v:02d}", f"video{v:02d}"
        side = "holdout" if plan[v] == "holdout" else side_ctx.assign(group)
        doc = read_labels(root / "labels" / f"{name}.json", v)
        cats = doc["categories"]
        check_vocabulary(cats, mode, natives, ctx.map_value, label_values)
        files = frame_files(root / "videos" / name, int(doc["num_frames"]))
        ctx.stats["videos"] += 1
        for f in range(int(doc["num_frames"])):
            ctx.stats["frames"] += 1
            actions = parse_frame(doc["annotations"][str(f)], cats, f"{name} frame {f}")
            label, why = frame_label(actions, cats, mode, ctx.map_value)
            if label is None:
                ctx.stats[f"skip:{why}"] += 1
                continue
            if f % strides.get(label, 1):
                ctx.stats["skip:stride"] += 1
                continue
            size, black = probe(files[f])
            if black:
                ctx.stats["skip:black_frame"] += 1
                continue
            phase = cats["phase"][str(_int(doc["annotations"][str(f)][0][PHASE], name))]
            rec = ctx.record(files[f], files[f].relative_to(ctx.raw).as_posix(), "train", labels=[label], size=size,
                             video=v, frame=f, phase=phase, triplets=[cats["triplet"][str(ids[0])] for ids in actions],
                             group_override=group)
            rec["split"] = side
            per_class[f"{side}:{label}"] += 1
            yield rec
    for k, n in sorted(per_class.items()):
        ctx.stats[f"class:{k}"] += n
