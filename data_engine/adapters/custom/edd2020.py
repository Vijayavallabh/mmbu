"""EDD2020 adapter (registry entry edd2020, download_group edd2020): five disease classes, boxes and masks.

Layout (the IEEE DataPort training archive, sha256 c507c721..., placed by the coordinator and extracted 2026-11-27 after
the member-list review: 1,781 of 3,575 members, only __MACOSX and .DS_Store skipped), verified 2026-11-27 under
<raw>/<root>/:
  originalImages/EDD2020_<P><nnnn>.jpg  386 RGB frames, prefixes ACB 16, AJ 89, B 98, F 8, INAB 80, NAF 95, each
                     numbered 0000.. without gaps; 44 sizes (345x372 to 1440x1064). 13 ACB files are BMP data under a
                     .jpg name (PIL reads the content, compact stores them as PNG).
  bbox/<stem>.txt    one line per box 'xmin ymin xmax ymax class' (749 boxes: BE 286, suspicious 98, HGD 80, cancer 57,
                     polyp 228; 1-20 per frame). The numbers are 1-based inclusive pixel coordinates (VOC): in all 387
                     single-box single-component masks the mask spans exactly columns xmin-1 .. xmax-1 and rows
                     ymin-1 .. ymax-1, so a box is [xmin - 1, ymin - 1, xmax - xmin + 1, ymax - ymin + 1] in pixels.
  masks/<stem>_<class>.tif   502 single-page 8-bit TIFFs (values 0 and 255), one per frame and class present: the
                     readme's 'Same disease class is merged in masks while kept as separate bounding boxes'. Every frame
                     has at least one; the mask classes of a frame equal its box classes (all 386 frames).
                     masksPerClass/<class>/ holds byte-identical copies (md5) and is not read.
  class_list.txt     BE, suspicious, HGD, cancer, polyp (one per line, two trailing empty lines) = adapter_args.names.
  EDD_readme.{md,html,pdf}, license.txt: documentation (CC BY-NC-SA 4.0), not read.
The archive is the released training set only (no test member; the 43 test frames were never on DataPort), so every
frame is official 'train', decided before any file is listed. Any other entry under <root> raises: an unexpected folder
must be looked at by a person before the adapter reads anything.

Records: one per frame: labels = the frame's classes (sorted, from all its boxes and masks), boxes + box_labels
(instances), segments = one uncompressed column-major COCO RLE per class mask, count None (no counting task).
  - Mask cleaning: grey >= mask_threshold, 8-connected components under mask_min_area px erased (29 annotation specks of
    1-15 px over the 502 masks; the smallest kept component has 43 px).
  - Overlaps: classes overlap (suspicious, HGD or cancer inside BE in 51 / 17 / 21 frames; polyp with suspicious in 3,
    HGD with polyp in 1), which one label map cannot hold. Segments are ordered by decreasing area, so the compact cache
    (later wins) keeps every nested class visible and the enclosing class loses the nested pixels. When a class would keep
    less than mask_min_visible of its pixels in that map (NAF0065 and NAF0068: one polyp annotated as both polyp and
    suspicious, masks IoU 0.98), the frame's segments are dropped (seg:dropped_hidden_class): a single-class outline of
    the hidden class would be an empty sliver. Its boxes follow the rule below (in both frames the two boxes coincide).
  - Coinciding boxes: a box overlapping a box of ANOTHER class at IoU >= coincide_iou is an ambiguous grounded-box region
    (one box, two right answers). Measured: 22 boxes in 10 frames (box:coinciding_other_class): the three polyp boxes
    also boxed as suspicious (NAF0006, NAF0065, NAF0068), cancer or HGD boxes filling most of a BE box (B0016, B0039,
    B0060, B0061, B0071, B0074), a suspicious box on a BE box (B0039) and an HGD box on a suspicious box (INAB0077).
    The planner (build_shards.eligible) and render.py draw grounded boxes from rec['boxes'], the same list detection
    uses, and no record field can withhold one box from one task, so both boxes of each pair leave boxes / box_labels
    (render.py unchanged). They stay in the record, unread by any consumer, as coinciding_box_labels and
    coinciding_boxes_rel ([x, y, w, h] as fractions of the frame width and height, so the compact resize needs no
    rescaling), and every mask stays: grounded_mask is unaffected. Detection loses them too: a frame that keeps other
    boxes of a class it lost a box of has an incomplete instance set and gets detection_ok False (B0039 BE, B0074 BE,
    NAF0006 polyp); a class whose boxes all left is not a detection target of that record. Seven frames keep no box
    (B0016, B0060, B0061, B0071, INAB0077 keep their masks; NAF0065 and NAF0068 keep neither, so their records carry only
    image-level labels and serve the metadata task).

Duplicates: frames whose long-hash distance is <= dup_max_dist (4 pairs at <= 0.02, the next pair at 0.155) show the same
image: AJ0019 = AJ0020 (byte-identical, two annotations with the same classes and box counts, mask IoU 0.93-0.98) and
three frames exported at 572x498 and 1232x1048 (F0004 / F0005, F0002 / F0006, NAF0040 / NAF0042, same EXIF time). One
record per set: the largest copy (ties: the first stem); skip:duplicate_frame counts the others. When the copies'
class sets differ, every copy is dropped (skip:duplicate_label_conflict; none); when only their box counts per class
differ (F0004 9 vs F0005 12 polyps, F0002 12 vs F0006 6), the kept record gets detection_ok False (box splits disagree,
so the instance count is unknown) and keeps its box- and mask-grounded uses.

Groups (split.group_key near_duplicate_cluster; union-find over frames, named by the smallest stem that is not a dropped
duplicate copy; the side is core's group hash of that name, Context.assign):
  - near duplicates: long-hash distance <= near_dup_max_dist (0.21) between any two frames. Measured 2026-11-27: 12
    pairs, all the same scene (visual check: AJ0040/41, INAB0017/18/22/23, AJ0061/72/86/87, INAB0057/58 and the 4
    duplicate pairs); the first pair of two different examinations (AJ0072 ~ B0027) is at 0.229, and above 0.23 the
    look-alike Barrett's frames chain (11 frames at 0.23, 19 at 0.25).
  - exams (exam_from_exif): the NAF and F frames (103) carry EXIF (Olympus CV-190) with the acquisition time, and frames
    of one exam date are numbered consecutively; frames with the same camera and date are one group (39 dates; conservative:
    two patients seen on one day share a group). The long hash cannot do this: same-date pairs other than the duplicate
    copies lie at 0.33-0.50, overlapping different dates (0.31 and up). The date is only read to join frames; no record or
    file stores it.
  - frame runs (run_size_tol; the frame-block idea of red_lesion_endoscopy, with runs instead of fixed blocks): the ACB,
    AJ, B and INAB frames (283) carry no exam metadata, and the audit of 2026-11-27 found same-exam frames on both sides
    of the holdout that the long hash does not link (AJ0059 / AJ0060, INAB0032 / INAB0033). Frames of one exam are
    numbered consecutively and share one export setting (visual check 2026-11-27). Within a prefix, in number order, a
    frame without an exam group joins the run of the frame numbered just before it when both have the same file format
    and their widths and heights differ by at most run_size_tol px; a frame of an exam group, a gap in the numbers, a
    format change or a larger size change starts a new run. The tolerance absorbs the crop jitter of one export:
    same-scene neighbours differ by up to 6 px (ACB0004 391x370 / ACB0005 392x364; 1-5 px for ACB0007 / ACB0008 /
    ACB0009, ACB0010 / ACB0011, ACB0012 / ACB0013, B0060 / B0061, AJ0018 / AJ0019, INAB0002 / INAB0001 and INAB0003;
    visual check 2026-11-27), and the next larger change between consecutive frames is 9 px (B0094 391x365 / B0095
    391x356). Exact sizes would leave each of those same-scene pairs in two groups. Measured: 50 runs (22 single frames).
    A run may hold several exams of one export in sequence, which only makes groups coarser: the largest, AJ0025-AJ0088
    (64 frames at 513x513), holds e.g. AJ0052-AJ0060 (one NBI lesion) and AJ0061-AJ0069 (one nodule); ACB0007-ACB0015
    holds at least four exams. Known limit: B interleaves two export sizes (391x365 and 514x480 frames alternate in
    places), so a single odd frame (B0010, B0017, B0019, B0023, B0049, B0062, B0073, B0078, B0095) splits the runs around
    it; near-identical frames are still joined by the long hash.
  - ead2020 copies (ead2020_copies): six frames are also frames of ead2020_artefacts (ACB0001, B0001 and B0097
    byte-identical files, md5; INAB0079 re-cropped; INAB0000 / INAB0001 the same scene, hash distance 0.16), whose
    registry notes ask for one holdout side. A group holding such a frame is named 'ead2020:<EAD group>' and takes that
    EAD group's side under core's hash keyed by ead2020_namespace (as ead2020_artefacts computes it), instead of its own.
    A group tied to two EAD groups raises. Five of the copies are in EAD group MP1, so their runs (B0000-B0001, B0097,
    INAB0000-INAB0038, INAB0061-INAB0079) form one group of 61 frames on EAD's train side.
The pairwise distances <= PAIR_CACHE_MAX are cached in <raw>/_derived/near_dup_pairs.json and recomputed when the frame
list changes.
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import DEFAULT_HOLDOUT_FRAC, AdapterError, Context
from data_engine.adapters.masks import EIGHT
from data_engine.decontam.hashing import long_hash
from data_engine.guard import assert_not_quarantined

ROOT_ENTRIES = {"originalImages", "bbox", "masks", "masksPerClass", "class_list.txt", "EDD_readme.md", "EDD_readme.html",
                "EDD_readme.pdf", "license.txt"}
FRAME = re.compile(r"^(?P<stem>EDD2020_(?P<prefix>[A-Z]+)(?P<num>\d{4}))\.jpg$")
BOX_FILE = re.compile(r"^(?P<stem>EDD2020_[A-Z]+\d{4})\.txt$")
MASK_FILE = re.compile(r"^(?P<stem>EDD2020_[A-Z]+\d{4})_(?P<cls>[A-Za-z]+)\.tif$")
PAIR_CACHE_MAX = 0.25
PAIR_CACHE_VERSION = 1
EXIF_DATETIME, EXIF_MAKE, EXIF_MODEL = 0x0132, 0x010F, 0x0110


def _atomic_write_text(dst: Path, text: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.stem}.{os.getpid()}.tmp{dst.suffix}")
    tmp.write_text(text)
    tmp.replace(dst)


def rle_encode(mask: np.ndarray) -> dict:
    """HxW bool -> uncompressed COCO RLE (column-major run lengths starting with a possibly empty background run)."""
    flat = np.asarray(mask, dtype=bool).ravel(order="F")
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    runs = np.diff(np.concatenate(([0], change, [flat.size]))).tolist()
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": ([0] if flat[0] else []) + runs}


def iou(a, b) -> float:
    """IoU of two [x, y, w, h] boxes."""
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


# ---- layout ------------------------------------------------------------------------------------------------------
def read_class_list(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def list_layout(root: Path, names: list[str], expected: int) -> tuple[dict[str, Path], dict[str, Path], dict[str, dict]]:
    """({stem: frame}, {stem: box file}, {stem: {class: mask}}) of the release. Raises on layout drift: an entry under
    root outside ROOT_ENTRIES, a file name outside the patterns (also a leftover .part), a class outside `names`, a box
    file or mask without its frame, a frame without its box file, or a frame count other than `expected`."""
    extra = sorted(p.name for p in root.iterdir() if p.name not in ROOT_ENTRIES)
    if extra:
        raise AdapterError(f"edd2020: unexpected entries under {root}: {extra} (look at them before running the adapter)")
    if read_class_list(root / "class_list.txt") != list(names):
        raise AdapterError(f"edd2020: class_list.txt is not {names}")
    frames, boxes, masks = {}, {}, defaultdict(dict)
    for p in (root / "originalImages").iterdir():
        m = FRAME.match(p.name)
        if not m:
            raise AdapterError(f"edd2020: unexpected frame file {p}")
        frames[m["stem"]] = p
    for p in (root / "bbox").iterdir():
        m = BOX_FILE.match(p.name)
        if not m or m["stem"] not in frames:
            raise AdapterError(f"edd2020: unexpected box file {p}")
        boxes[m["stem"]] = p
    for p in (root / "masks").iterdir():
        m = MASK_FILE.match(p.name)
        if not m or m["stem"] not in frames or m["cls"] not in names:
            raise AdapterError(f"edd2020: unexpected mask file {p}")
        masks[m["stem"]][m["cls"]] = p
    missing = sorted(set(frames) - set(boxes))
    if missing:
        raise AdapterError(f"edd2020: frames without a box file: {missing[:5]}")
    if len(frames) != expected:
        raise AdapterError(f"edd2020: {len(frames)} frames, expected {expected}")
    return frames, boxes, dict(masks)


# ---- annotations -------------------------------------------------------------------------------------------------
def read_boxes(path: Path, names: list[str], w: int, h: int, dup_iou: float, stats: Counter) -> tuple[list, list]:
    """VOC lines 'xmin ymin xmax ymax class' (1-based inclusive pixels) -> ([[x, y, w, h], ...], [class, ...]),
    clipped to the frame; boxes under 1 px are dropped and same-class boxes at IoU >= dup_iou are merged."""
    boxes, labels = [], []
    for line in path.read_text().splitlines():
        vals = line.split()
        if not vals:
            continue
        if len(vals) != 5 or vals[4] not in names:
            raise AdapterError(f"edd2020: bad box line {line!r} in {path.name}")
        x0, y0, x1, y1 = (float(v) for v in vals[:4])
        left, top = max(0.0, x0 - 1), max(0.0, y0 - 1)
        right, bottom = min(float(w), x1), min(float(h), y1)
        box = [left, top, right - left, bottom - top]
        if box[2] < 1 or box[3] < 1:
            stats["box:dropped_degenerate"] += 1
            continue
        if any(lab == vals[4] and iou(b, box) >= dup_iou for b, lab in zip(boxes, labels)):
            stats["box:dropped_same_class_duplicate"] += 1
            continue
        boxes.append(box)
        labels.append(vals[4])
    return boxes, labels


def coinciding(boxes: list, labels: list, min_iou: float) -> list[int]:
    """Indices of boxes that overlap a box of ANOTHER class with IoU >= min_iou (ambiguous as grounded-box regions)."""
    hit = set()
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if labels[i] != labels[j] and iou(boxes[i], boxes[j]) >= min_iou:
                hit.update((i, j))
    return sorted(hit)


def split_coinciding(boxes: list, labels: list, min_iou: float, w: int, h: int) -> dict:
    """Record fields with the coinciding boxes (`coinciding`) taken out of boxes / box_labels: they move to
    coinciding_box_labels and coinciding_boxes_rel ([x, y, w, h] as fractions of the frame, 6 decimals: valid at any
    stored size). detection_ok is False when a class keeps some of its boxes but lost others (an incomplete instance
    set); a class that lost every box is simply no detection target of the record."""
    gone = coinciding(boxes, labels, min_iou)
    gone_set = set(gone)
    keep = [i for i in range(len(boxes)) if i not in gone_set]
    out = {"boxes": [boxes[i] for i in keep], "box_labels": [labels[i] for i in keep],
           "coinciding_box_labels": [labels[i] for i in gone],
           "coinciding_boxes_rel": [[round(boxes[i][0] / w, 6), round(boxes[i][1] / h, 6), round(boxes[i][2] / w, 6),
                                     round(boxes[i][3] / h, 6)] for i in gone]}
    if set(out["coinciding_box_labels"]) & set(out["box_labels"]):
        out["detection_ok"] = False
    return out


def read_mask(path: Path, size: tuple[int, int], threshold: int, min_area: int, stats: Counter) -> np.ndarray | None:
    """HxW bool class mask (grey >= threshold, components under min_area px erased), or None if it does not fit the
    frame."""
    with Image.open(path) as im:
        fg = np.asarray(im.convert("L")) >= threshold
    if fg.shape != (size[1], size[0]):
        stats["seg:size_mismatch"] += 1
        return None
    lab, n = ndimage.label(fg, structure=EIGHT)
    if n:
        areas = np.bincount(lab.ravel())
        small = areas < min_area
        small[0] = False
        stats["seg:components_erased"] += int(small.sum())
        fg &= ~small[lab]
    return fg


def order_masks(masks: dict[str, np.ndarray]) -> list[tuple[str, np.ndarray]]:
    """Class masks by decreasing area (ties by class name): the compact cache paints them in this order, later wins."""
    return sorted(((c, m) for c, m in masks.items() if m.any()), key=lambda t: (-int(t[1].sum()), t[0]))


def visible_fractions(ordered: list[tuple[str, np.ndarray]]) -> dict[str, float]:
    """Share of each class's pixels that stays visible when the masks are painted in order (later wins)."""
    if not ordered:
        return {}
    lm = np.zeros(ordered[0][1].shape, dtype=np.int32)
    for i, (_, m) in enumerate(ordered, 1):
        lm[m] = i
    return {c: float((lm == i).sum()) / float(m.sum()) for i, (c, m) in enumerate(ordered, 1)}


# ---- duplicates and groups -----------------------------------------------------------------------------------------
def near_dup_pairs(frames: dict[str, Path], cache: Path) -> list[tuple[str, str, float]]:
    """[(stem a, stem b, normalised Hamming distance of the 1023-bit long DCT hashes)] for every pair <= PAIR_CACHE_MAX
    (cached; recomputed when the frame list changes)."""
    stems = sorted(frames)
    if cache.exists():
        c = json.loads(cache.read_text())
        if c.get("version") == PAIR_CACHE_VERSION and c.get("method") == "long_hash" and c.get("frames") == stems \
                and c.get("max_dist") == PAIR_CACHE_MAX:
            return [tuple(p) for p in c["pairs"]]
    bits = []
    for s in stems:
        with Image.open(frames[s]) as im:
            bits.append(long_hash(im.convert("RGB")))
    signs = np.where(np.stack(bits), 1, -1).astype(np.int32)
    n_bits = signs.shape[1]
    dist = (n_bits - signs @ signs.T) / (2 * n_bits)
    pairs = [(stems[i], stems[j], round(float(dist[i, j]), 5))
             for i, j in zip(*np.nonzero(np.triu(dist <= PAIR_CACHE_MAX, 1)))]
    _atomic_write_text(cache, json.dumps({"version": PAIR_CACHE_VERSION, "method": "long_hash",
                                          "max_dist": PAIR_CACHE_MAX, "frames": stems, "pairs": pairs}))
    return pairs


def exam_key(path: Path) -> str | None:
    """'<make>|<model>|<acquisition date>' from the frame's EXIF, or None (in memory only; never stored)."""
    with Image.open(path) as im:
        ex = im.getexif()
    dt = str(ex.get(EXIF_DATETIME) or "").strip()
    if len(dt) < 10:
        return None
    return f"{str(ex.get(EXIF_MAKE) or '').strip(chr(0))}|{str(ex.get(EXIF_MODEL) or '').strip(chr(0))}|{dt[:10]}"


def frame_shape(path: Path) -> tuple[str, int, int]:
    """(decoded file format, width, height) of a frame."""
    with Image.open(path) as im:
        return im.format, im.size[0], im.size[1]


def frame_runs(frames: dict[str, Path], shape: dict[str, tuple[str, int, int]], exclude: set[str], tol: int
               ) -> list[list[str]]:
    """Runs of consecutively numbered frames of one export: within a prefix, in number order, a frame joins the run of the
    frame numbered just before it when both have the same format (`shape`: stem -> (format, width, height)) and their
    widths and heights differ by at most `tol` px. A frame in `exclude` (it has an exam group) belongs to no run and ends
    the current one, as do a gap in the numbers, a format change and a larger size change. Single-frame runs included."""
    by_prefix = defaultdict(list)
    for s, p in frames.items():
        m = FRAME.match(p.name)
        by_prefix[m["prefix"]].append((int(m["num"]), s))
    runs: list[list[str]] = []
    for prefix in sorted(by_prefix):
        prev = None                                        # (number, format, width, height) of the run's last frame
        for n, s in sorted(by_prefix[prefix]):
            if s in exclude:
                prev = None
                continue
            fmt, w, h = shape[s]
            if prev and n == prev[0] + 1 and fmt == prev[1] and abs(w - prev[2]) <= tol and abs(h - prev[3]) <= tol:
                runs[-1].append(s)
            else:
                runs.append([s])
            prev = (n, fmt, w, h)
    return runs


class UnionFind:
    def __init__(self, items):
        self.parent = {x: x for x in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        lo, hi = sorted((ra, rb))
        self.parent[hi] = lo
        return True

    def sets(self) -> dict:
        out = defaultdict(list)
        for x in self.parent:
            out[self.find(x)].append(x)
        return {k: sorted(v) for k, v in out.items()}


def side_in_namespace(ctx: Context, namespace: str, group: str) -> str:
    """core's group-hash side of `group` keyed by another download group (the side that entry computes for it)."""
    other = Context({"id": namespace, "source": {"download_group": namespace}, "split": ctx.entry["split"]}, ctx.raw,
                    ctx.work, {"holdout_frac": ctx.args.get("holdout_frac", DEFAULT_HOLDOUT_FRAC)})
    return other.assign(group)


def resolve_groups(ctx: Context, frames: dict[str, Path], pairs, drop: set[str] = frozenset(),
                   shape: dict[str, tuple[str, int, int]] | None = None) -> tuple[dict[str, str], dict[str, str]]:
    """({stem: group}, {group: side}) from near-duplicate links, EXIF exam dates, frame runs (frames without an exam
    group, when run_size_tol is set; `shape` gives each frame's (format, width, height), read from the files when None)
    and the ead2020 copies. A group is named by its smallest member that is not a dropped duplicate copy (`drop`); its
    side is core's group hash of that name, or the EAD group's side for a group tied to an ead2020 copy."""
    a = ctx.args
    uf = UnionFind(frames)
    max_dist = float(a["near_dup_max_dist"])
    if max_dist > PAIR_CACHE_MAX:
        raise AdapterError(f"edd2020: near_dup_max_dist {max_dist} exceeds the cached pair range {PAIR_CACHE_MAX}")
    for x, y, d in pairs:
        if d <= max_dist and uf.union(x, y):
            ctx.stats["group:near_dup_links"] += 1
    in_exam: set[str] = set()
    if a.get("exam_from_exif"):
        exams = defaultdict(list)
        for s in sorted(frames):
            k = exam_key(frames[s])
            if k:
                exams[k].append(s)
        in_exam = {s for members in exams.values() for s in members}
        ctx.stats["group:exif_frames"] += len(in_exam)
        ctx.stats["group:exif_exams"] += len(exams)
        for members in exams.values():
            for s in members[1:]:
                if uf.union(members[0], s):
                    ctx.stats["group:exam_links"] += 1
    if a.get("run_size_tol") is not None:
        if shape is None:
            shape = {s: frame_shape(p) for s, p in frames.items()}
        runs = frame_runs(frames, shape, in_exam, int(a["run_size_tol"]))
        ctx.stats["group:runs"] += len(runs)
        ctx.stats["group:run_frames"] += sum(len(r) for r in runs)
        ctx.stats["group:single_frame_runs"] += sum(len(r) == 1 for r in runs)
        for members in runs:
            for s in members[1:]:
                if uf.union(members[0], s):
                    ctx.stats["group:run_links"] += 1
    copies = {s: v for s, v in (a.get("ead2020_copies") or {}).items()}
    unknown = sorted(set(copies) - set(frames))
    if unknown:
        raise AdapterError(f"edd2020: ead2020_copies names frames that are not in the release: {unknown}")
    by_ead = defaultdict(list)
    for s, (_, ead_group) in sorted(copies.items()):
        by_ead[ead_group].append(s)
    for members in by_ead.values():
        for s in members[1:]:
            uf.union(members[0], s)
    namespace = a.get("ead2020_namespace", "ead2020")
    group_of, side_of = {}, {}
    for root, members in uf.sets().items():
        tied = sorted({copies[s][1] for s in members if s in copies})
        if len(tied) > 1:
            raise AdapterError(f"edd2020: frames {members} are tied to several ead2020 groups {tied}")
        if tied:
            name = f"{namespace}:{tied[0]}"
            side_of[name] = side_in_namespace(ctx, namespace, tied[0])
            ctx.stats["group:ead2020_tied_frames"] += len(members)
        else:
            name = next((s for s in members if s not in drop), members[0])
            side_of[name] = ctx.assign(name)
        for s in members:
            group_of[s] = name
    return group_of, side_of


def duplicate_sets(pairs, max_dist: float) -> list[list[str]]:
    """Sets of frames linked by long-hash distance <= max_dist (the same image, possibly at another size)."""
    uf = UnionFind({s for x, y, d in pairs if d <= max_dist for s in (x, y)})
    for x, y, d in pairs:
        if d <= max_dist:
            uf.union(x, y)
    return sorted(v for v in uf.sets().values() if len(v) > 1)


def resolve_duplicates(ctx: Context, sets: list[list[str]], size: dict[str, tuple[int, int]],
                       box_labels: dict[str, list[str]]) -> tuple[set[str], set[str]]:
    """(stems to skip, stems whose detection is off): keep the largest copy of each set (ties: the first stem); drop the
    whole set when the copies' class sets differ; switch detection off on the kept copy when the box counts per class
    differ."""
    drop, no_det = set(), set()
    for members in sets:
        ctx.stats["duplicate_frame_sets"] += 1
        counts = {s: Counter(box_labels[s]) for s in members}
        if len({frozenset(c) for c in counts.values()}) > 1:
            drop.update(members)
            ctx.stats["skip:duplicate_label_conflict"] += len(members)
            continue
        keep = min(members, key=lambda s: (-size[s][0] * size[s][1], s))
        drop.update(s for s in members if s != keep)
        ctx.stats["skip:duplicate_frame"] += len(members) - 1
        if len({tuple(sorted(c.items())) for c in counts.values()}) > 1:
            no_det.add(keep)
            ctx.stats["duplicate_box_counts_differ"] += 1
    return drop, no_det


# ---- records -----------------------------------------------------------------------------------------------------
def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):              # the release is the official training set: decided before any listing
        return
    names = list(a["names"])
    root = ctx.raw / a["root"]
    frames, box_files, mask_files = list_layout(root, names, int(a["expected_frames"]))
    threshold, min_area = int(a.get("mask_threshold", 128)), int(a["mask_min_area"])
    min_visible = float(a.get("mask_min_visible", 0.0))
    coincide_iou, dup_iou = float(a.get("coincide_iou", 0.5)), float(a.get("dup_iou", 0.95))

    size, shape, boxes, box_labels = {}, {}, {}, {}
    for s, p in frames.items():
        shape[s] = frame_shape(p)
        size[s] = shape[s][1:]
        ctx.stats[f"format:{shape[s][0]}"] += 1
        boxes[s], box_labels[s] = read_boxes(box_files[s], names, *size[s], dup_iou, ctx.stats)
    pairs = near_dup_pairs(frames, ctx.raw / "_derived" / "near_dup_pairs.json")
    drop, no_det = resolve_duplicates(ctx, duplicate_sets(pairs, float(a["dup_max_dist"])), size, box_labels)
    group_of, side_of = resolve_groups(ctx, frames, pairs, drop, shape)

    used_groups = Counter()
    for s in sorted(frames):
        if s in drop:
            continue
        w, h = size[s]
        masks = {}
        for cls, mp in sorted(mask_files.get(s, {}).items()):
            m = read_mask(mp, (w, h), threshold, min_area, ctx.stats)
            if m is not None and m.any():
                masks[cls] = m
            elif m is not None:
                ctx.stats["seg:empty_after_cleaning"] += 1
        if set(masks) != set(box_labels[s]):
            ctx.stats["mask_box_classes_differ"] += 1
        ordered = order_masks(masks)
        vis = visible_fractions(ordered)
        if ordered and min(vis.values()) < min_visible:
            ctx.stats["seg:dropped_hidden_class"] += 1
            ordered = []
        segments = [{"label": c, "segmentation": rle_encode(m)} for c, m in ordered] or None
        mask_labels = sorted(c for c, _ in ordered)
        labels = sorted(set(box_labels[s]) | set(masks))
        if not boxes[s] and not mask_labels:
            ctx.stats["skip:no_annotation"] += 1
            continue
        box_fields = split_coinciding(boxes[s], box_labels[s], coincide_iou, w, h)
        gone = box_fields["coinciding_box_labels"]
        ctx.stats["box:coinciding_other_class"] += len(gone)
        if gone:
            ctx.stats["coinciding:frames"] += 1
        if gone and not box_fields["boxes"]:
            ctx.stats["coinciding:frames_without_box"] += 1
        if box_fields.get("detection_ok") is False:
            ctx.stats["coinciding:detection_off"] += 1
        for lab in gone:
            ctx.stats[f"coinciding:{lab}"] += 1
        for lab in box_fields["box_labels"]:
            ctx.stats[f"boxes:{lab}"] += 1
        for lab in labels:
            ctx.stats[f"frames:{lab}"] += 1
        prefix = FRAME.match(frames[s].name)["prefix"]
        ctx.stats[f"prefix:{prefix}"] += 1
        group = group_of[s]
        used_groups[group] += 1
        fields = {"labels": labels, **box_fields, "segments": segments, "mask_labels": mask_labels, "count": None,
                  "size": [w, h], "frame": s, "source_prefix": prefix, "group_override": group}
        if s in no_det:
            fields["detection_ok"] = False
        rel = frames[s].relative_to(ctx.raw).as_posix()
        rec = ctx.record(frames[s], rel, "train", **fields)
        rec["split"] = side_of[group]          # = core's hash of the group, or the ead2020 side of a tied group
        yield rec
    ctx.stats["groups"] += len(used_groups)
    ctx.stats["merged_groups"] += sum(k > 1 for k in used_groups.values())
    ctx.stats["frames_in_merged_groups"] += sum(k for k in used_groups.values() if k > 1)
