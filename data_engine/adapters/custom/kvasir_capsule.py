"""Kvasir-Capsule adapter (registry kvasir_capsule; download_group kvasir_capsule).

Layout (verified 2026-11-28; member review recorded in fetch_config kvasir_capsule.extract):
  <raw>/labelled_images/<archive>.tar.gz   the 14 per-class archives that data_engine.download --local extracted from
      kvasir-capsule-labeled-images.zip. Each holds one folder named after its class (adapter_args.archives: archive ->
      folder) and only regular files '<16-hex video id>_<frame number>.jpg': 47,238 JPEGs, all 336 x 336 RGB. 9 names sit
      in two archives as byte-identical copies: the frames that metadata.csv gives two classes.
  <raw>/_downloads/metadata.csv            ';'-separated, CRLF, header filename;video_id;frame_number;finding_category;
      finding_class;x1;y1;x2;y2;x3;y3;x4;y4: 47,248 rows for 47,229 names (exactly the archives' names); the file name is
      '<video_id>_<frame_number>.jpg' of its row in every row; 43 videos.
  <raw>/_downloads/split_0.csv, split_1.csv   the official two-fold cross-validation split ('filename,label').
Anything else raises before a frame is extracted: an archive or folder not in adapter_args.archives, a member outside its
folder or not named like a frame, a metadata name missing from the archives or the reverse, a frame whose archives differ
from its metadata classes, or per-archive counts other than adapter_args.expected_counts.

Splits: the release has no official test or validation split. The two official folds are cross-validation folds without
a held-out test set (README: 'the official two-fold splits of the dataset'; paper: two-fold cross-validation), and the
registry does not reuse them as train/val (they share 7 of the 43 videos and leave out Ampulla of Vater, Blood - hematin
and Polyp), so every frame is official 'train', decided before any frame is read. Each record carries its fold (cv_fold 0
or 1; None for the 76 frames in neither fold) for disclosure and for any later re-split.

Labels: metadata.csv finding_class, verbatim (the registry natives; the archive folders spell three of them differently:
'Ampulla of vater', 'Foreign body', 'Reduced mucosal view', mapped by adapter_args.folder_labels). Frames with two classes
(8 Pylorus + Erosion, 1 Pylorus + Ampulla of Vater; each also lists its Pylorus row twice) are conflicting for single-label
classification: they lose the image-level label (labels []) and keep only their finding boxes (counted:
conflicting_label_frames). eb0203196e284797_2380.jpg has two Erosion rows (two boxes) and keeps its label.

Subsampling (registry notes: consecutive video frames, subsample within each labelled segment): a run is a maximal
sequence of consecutive frame numbers that one video labels with one class (single-label frames only). A class with at
least adapter_args.keep_all_below (200) single-label frames keeps every adapter_args.stride-th (5th) frame of each run,
counted from the run's first frame (frames 2.5 s apart at the capsule's 2 frames per second; measured 2026-11-28: the
64 x 64 grey thumbnail difference of two frames of one run has median 7.2 at lag 1 and 13.2 at lag 5, against 25.2 for
frames of different videos); the four smaller classes (Ampulla of Vater 9, Blood - hematin 12, Polyp 55, Erythema 159
single-label frames, each from 1-3 videos) keep every frame. The two-class frames are always kept (their boxes). Frames
not kept are counted (skip:subsampled) and never extracted; kept frames are extracted once from their alphabetically first
archive to <raw>/_derived/frames/<name> (relpath 'labelled_images/<archive>/<member>').

Groups and holdout (split.group_key video_id): group = video id. The kept frames are checked for copies across videos
(group_links.cross_group_pairs, whole-frame long hash + 64 x 64 grey thumbnail MAD, tiers adapter_args.near_dup_tiers,
cached in <raw>/_derived/near_dup_pairs.json): videos joined by a link merge into one group (named by the smallest video
id), and a linked scene with two labels is dropped and counted (conflicting_label_clusters). Calibration 2026-11-28 over
all 47,229 frames: the closest cross-video pair lies at long-hash 0.158 with thumbnail MAD 20.5 (different mucosa under
the same octagonal field) and no cross-video pair below 0.30 has MAD <= 4, so tiers [[0.25, 4.0]] link nothing in this
release; the guard stays for a changed release. Holdout: core's group hash (holdout_frac 0.08, keyed by the download
group), except that a group holding a class that at most adapter_args.protect_rare_videos (3) videos show is always train
(registry split.notes: keep single-video classes in train), so the rare classes stay trainable and every video stays on
one side. With this release that keeps eb0203196e284797 (the only Ampulla of Vater video) and 5e59c7fdb16c4228 (123 of
the 159 Erythema frames) in train; the held-out videos are ad91cf7ca91440aa, c7084b3556e34619, 3c8d5f0b90d7475d and
495f16498db34d3c.

Boxes: metadata.csv corner columns; every box row lists the corners top-left, top-right, bottom-right, bottom-left
(axis-aligned, integers; checked on all 4,235 box rows), taken as [min x, min y, max x - min x, max y - min y] and clipped
to the frame (coordinates reach 349 on the 336-pixel frames; 108 rows extend past the edge). One box per box row, labelled
with that row's class: Angiectasia, Blood - fresh, Blood - hematin, Erosion, Erythema (117 of 159 frames), Foreign Body,
Lymphangiectasia, Polyp, Ulcer, Ampulla of Vater; the anatomy classes Pylorus and Ileocecal valve and the classes Normal
clean mucosa and Reduced Mucosal View have none.
"""
from __future__ import annotations

import csv
import os
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context, clip_box
from data_engine.adapters.custom.group_links import cross_group_pairs, union
from data_engine.guard import assert_not_quarantined

NAME = re.compile(r"^(?P<vid>[0-9a-f]{16})_(?P<n>0|[1-9]\d*)\.jpg$")
HEADER = ["filename", "video_id", "frame_number", "finding_category", "finding_class", "x1", "y1", "x2", "y2", "x3", "y3",
          "x4", "y4"]
CORNERS = ("x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4")


def read_metadata(path: Path) -> dict[str, list[dict]]:
    """{file name: [rows]} of metadata.csv. Raises on another header, a file name that is not '<video_id>_<frame_number>.jpg'
    of its row, an empty class, or a box row with missing or non-integer corners."""
    out: dict[str, list[dict]] = defaultdict(list)
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh, delimiter=";")
        if reader.fieldnames != HEADER:
            raise AdapterError(f"kvasir_capsule: {path.name} header {reader.fieldnames} differs from {HEADER}")
        for r in reader:
            if None in r:                    # more fields than the header (rows without a box stop after x4: 12 fields)
                raise AdapterError(f"kvasir_capsule: metadata row with extra fields: {r}")
            r = {k: (v or "").strip() for k, v in r.items()}
            m = NAME.match(r["filename"])
            if not m or m["vid"] != r["video_id"] or m["n"] != r["frame_number"] or not r["finding_class"]:
                raise AdapterError(f"kvasir_capsule: bad metadata row {r}")
            filled = [k for k in CORNERS if r[k]]
            if filled and (len(filled) != 8 or not all(re.fullmatch(r"-?\d+", r[k]) for k in CORNERS)):
                raise AdapterError(f"kvasir_capsule: incomplete box corners in {r}")
            out[r["filename"]].append(r)
    return dict(out)


def read_folds(paths: dict[int, Path]) -> dict[str, int | None]:
    """{file name: fold} from the official cross-validation CSVs ('filename,label'); a name listed in two folds maps to
    None (none is). Repeated rows within one fold are allowed (split_1.csv lists 8 of the two-class frames twice)."""
    folds: dict[str, set[int]] = defaultdict(set)
    for fold, path in sorted(paths.items()):
        with open(path, newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames != ["filename", "label"]:
                raise AdapterError(f"kvasir_capsule: {path.name} header {reader.fieldnames} is not filename,label")
            for r in reader:
                folds[r["filename"].strip()].add(int(fold))
    return {n: next(iter(f)) if len(f) == 1 else None for n, f in folds.items()}


def list_archives(root: Path, archives: dict[str, str]) -> dict[str, list[tuple[str, str, int]]]:
    """{file name: [(archive, member, bytes)]} of every member of the class archives in <root>. Raises on an archive set
    other than `archives`, a member that is not a regular file inside the archive's own folder named like a frame (the
    folder's own entry excepted), or a name twice in one archive."""
    found = sorted(p.name for p in root.iterdir())
    if found != sorted(archives):
        raise AdapterError(f"kvasir_capsule: {root} holds {found}; expected {sorted(archives)}")
    out: dict[str, list[tuple[str, str, int]]] = defaultdict(list)
    for arc in sorted(archives):
        folder = archives[arc]
        seen = set()
        with tarfile.open(root / arc, "r|gz") as t:
            for m in t:
                if m.isdir() and m.name.rstrip("/") == folder:
                    continue
                parts = m.name.split("/")
                if not m.isfile() or len(parts) != 2 or parts[0] != folder or not NAME.match(parts[1]) or parts[1] in seen:
                    raise AdapterError(f"kvasir_capsule: unexpected member {m.name!r} in {arc}")
                seen.add(parts[1])
                out[parts[1]].append((arc, m.name, int(m.size)))
    return dict(out)


def runs(frames) -> list[list[int]]:
    """Maximal runs of consecutive frame numbers, in order."""
    out: list[list[int]] = []
    for f in sorted(set(frames)):
        if out and f == out[-1][-1] + 1:
            out[-1].append(f)
        else:
            out.append([f])
    return out


def select(single: dict[str, str], stride: int, keep_all_below: int) -> set[str]:
    """Kept single-label frames: every `stride`-th frame of each run (counted from the run's first frame) of a class with at
    least keep_all_below frames, every frame of a smaller class."""
    total = Counter(single.values())
    seg: dict[tuple[str, str], list[int]] = defaultdict(list)
    for n, c in single.items():
        m = NAME.match(n)
        seg[(m["vid"], c)].append(int(m["n"]))
    keep = set()
    for (vid, c), frames in seg.items():
        s = 1 if total[c] < keep_all_below else stride
        for run in runs(frames):
            keep.update(f"{vid}_{f}.jpg" for f in run[::s])
    return keep


def extract_frames(root: Path, wanted: dict[str, tuple[str, str]], dest: Path) -> int:
    """Write each wanted frame {name: (archive, member)} to dest/<name> once (temporary file, then rename), streaming only
    the archives that still owe a frame; returns the number written."""
    todo: dict[str, dict[str, str]] = defaultdict(dict)
    for name, (arc, member) in wanted.items():
        if not (dest / name).exists():
            todo[arc][member] = name
    written = 0
    dest.mkdir(parents=True, exist_ok=True)
    for arc in sorted(todo):
        with tarfile.open(root / arc, "r|gz") as t:
            for m in t:
                name = todo[arc].get(m.name)
                if name is None or not m.isfile():
                    continue
                tmp = dest / f".{name}.{os.getpid()}.tmp"
                tmp.write_bytes(t.extractfile(m).read())
                tmp.replace(dest / name)
                written += 1
    missing = [n for n in wanted if not (dest / n).exists()]
    if missing:
        raise AdapterError(f"kvasir_capsule: {len(missing)} kept frames were not found in their archives, e.g. {missing[:3]}")
    return written


def frame_boxes(rows: list[dict], width: int, height: int) -> tuple[list[list[float]], list[str], int]:
    """(boxes [x, y, w, h], box labels, boxes dropped) from a frame's box rows, clipped to the frame."""
    boxes, labels, dropped = [], [], 0
    for r in rows:
        if not r["x1"]:
            continue
        xs = [int(r[f"x{k}"]) for k in (1, 2, 3, 4)]
        ys = [int(r[f"y{k}"]) for k in (1, 2, 3, 4)]
        b = clip_box([min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)], width, height)
        if b[2] < 1 or b[3] < 1:
            dropped += 1
            continue
        boxes.append(b)
        labels.append(r["finding_class"])
    return boxes, labels, dropped


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):              # no official test or validation split: every frame is official train
        return
    archives = {str(k): str(v) for k, v in a["archives"].items()}            # archive file -> folder inside it
    folder_labels = {str(k): str(v) for k, v in a["folder_labels"].items()}  # folder -> native (metadata finding_class)
    if sorted(folder_labels) != sorted(archives.values()):
        raise AdapterError("kvasir_capsule: adapter_args.folder_labels must name exactly the archive folders")
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    meta = read_metadata(ctx.raw / a["table"])
    classes_of = {n: sorted({r["finding_class"] for r in rows}) for n, rows in meta.items()}
    unknown = sorted({c for cs in classes_of.values() for c in cs} - natives)
    if unknown:
        raise AdapterError(f"kvasir_capsule: metadata classes {unknown} are not registry natives")
    root = ctx.raw / a["archives_dir"]
    members = list_archives(root, archives)
    if set(members) != set(meta):
        raise AdapterError(f"kvasir_capsule: names only in the archives {sorted(set(members) - set(meta))[:3]}, only in "
                           f"metadata.csv {sorted(set(meta) - set(members))[:3]}")
    bad = sorted(n for n, locs in members.items() if sorted(folder_labels[archives[arc]] for arc, _, _ in locs) != classes_of[n])
    if bad:
        raise AdapterError(f"kvasir_capsule: archive folders differ from the metadata classes for {bad[:5]}")
    per_arc = {arc: 0 for arc in archives}
    for locs in members.values():
        for arc, _, _ in locs:
            per_arc[arc] += 1
    if per_arc != {str(k): int(v) for k, v in a["expected_counts"].items()}:
        raise AdapterError(f"kvasir_capsule: frames per archive {per_arc} differ from expected_counts")
    folds = read_folds({int(k): ctx.raw / v for k, v in a["fold_tables"].items()})
    if set(folds) - set(meta):
        raise AdapterError("kvasir_capsule: the cross-validation CSVs name frames that metadata.csv does not list")

    single = {n: cs[0] for n, cs in classes_of.items() if len(cs) == 1}
    multi = sorted(n for n, cs in classes_of.items() if len(cs) > 1)
    keep = select(single, int(a["stride"]), int(a["keep_all_below"])) | set(multi)
    src = {n: min(members[n]) for n in keep}                                # alphabetically first archive
    dest = ctx.raw / a.get("derived_dir", "_derived/frames")
    ctx.stats["frames_extracted_now"] += extract_frames(root, {n: (arc, mem) for n, (arc, mem, _) in src.items()}, dest)

    rel_of = {n: f"{a['archives_dir']}/{src[n][0]}/{src[n][1]}" for n in keep}
    name_of = {r: n for n, r in rel_of.items()}
    video_of = {n: NAME.match(n)["vid"] for n in meta}
    paths = {rel_of[n]: dest / n for n in keep}
    pairs = cross_group_pairs(paths, {rel_of[n]: video_of[n] for n in keep}, {rel_of[n]: str(src[n][2]) for n in keep},
                              a["near_dup_tiers"], int(a.get("near_dup_thumb", 64)),
                              ctx.raw / "_derived" / "near_dup_pairs.json", int(a.get("workers", 8)))
    links = [(x, y) for x, y, _, _ in pairs]
    scene_of = union(sorted(paths), links)
    group_of = union(sorted(set(video_of.values())), [(video_of[name_of[x]], video_of[name_of[y]]) for x, y in links])
    labels_in, scene_size = defaultdict(set), Counter(scene_of.values())
    for r, s in scene_of.items():
        labels_in[s].update(classes_of[name_of[r]])
    conflicted = {s for s, labs in labels_in.items() if len(labs) > 1 and scene_size[s] > 1}   # linked copies only

    videos_of_class = defaultdict(set)
    for n, c in single.items():
        videos_of_class[c].add(group_of[video_of[n]])
    protect = int(a.get("protect_rare_videos", 0))
    protected = {g for c, gs in videos_of_class.items() if len(gs) <= protect for g in gs}
    split_of = {g: "train" if g in protected else ctx.assign(g) for g in set(group_of.values())}

    ctx.stats["frames"] += len(meta)
    ctx.stats["archive_members"] += sum(len(v) for v in members.values())
    ctx.stats["videos"] += len(set(video_of.values()))
    ctx.stats["conflicting_label_frames"] += len(multi)
    ctx.stats["near_dup_pairs_cross_video"] += len(pairs)
    ctx.stats["conflicting_label_clusters"] += len(conflicted)
    ctx.stats["protected_groups"] += len(protected)
    ctx.stats["holdout_groups"] += sum(1 for s in split_of.values() if s == "holdout")
    ctx.stats["skip:subsampled"] += len(meta) - len(keep)
    for n in sorted(keep):
        rel = rel_of[n]
        if scene_of[rel] in conflicted:
            ctx.stats["skip:conflicting_label_cluster"] += 1
            continue
        with Image.open(dest / n) as im:
            w, h = im.size
        ctx.stats[f"size:{w}x{h}"] += 1
        boxes, box_labels, dropped = frame_boxes(meta[n], w, h)
        ctx.stats["boxes_dropped_degenerate"] += dropped
        labels = classes_of[n] if len(classes_of[n]) == 1 else []
        g = group_of[video_of[n]]
        m = NAME.match(n)
        yield ctx.record(dest / n, rel, "train", labels=labels, boxes=boxes, box_labels=box_labels, size=[w, h],
                         group_override=g, split=split_of[g], video_id=m["vid"], frame_number=int(m["n"]),
                         cv_fold=folds.get(n))
