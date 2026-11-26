"""GLENDA v1.5 adapter (registry entry glenda_endometriosis; download_group glenda).

Layout (verified on disk 2026-11-01; both Zenodo archives matched their registry md5):
  <raw>/Glenda_v1.5_classes/
    frames/c_<case>_v_(video_<vid>.mp4)_f_<frame>.jpg   373 RGB JPEGs (371 at 640 x 360, 2 at 480 x 360)
    annots/<same stem>.png                              373 RGB colour masks, one per frame, same size as the frame
    coco.json                                           373 images, 628 annotations (COCO Annotator export: one polygon
                                                        per annotation except one with a 2 px extra piece, 'isbbox'
                                                        false everywhere, bbox = polygon extent)
    labels.txt / colors.txt                             'background' + the 4 category names / one RGB triple per line
    config.json, label_colors.html, split_vis/coco.html, statistics_overall.csv   (not read)
  <raw>/no_pathology/frames/v_<vid>_s_<FROM>-<TO>/f_<frame>.jpg   27 sequences of 20 videos, 13,438 RGB JPEGs
                                                        (640 x 360); each sequence holds exactly frames FROM..TO-1.
  No split exists and nothing is test material, so every record is official train (core split_default).

Labels. The v1.5 category names are '6.1.1.1_Endo-Peritoneum', '6.1.1.2_Endo-Ovar', '6.1.1.3_Endo-TIE' and
'6.1.1.4_Endo-Uterus' (coco.json, labels.txt, label_colors.html), not the v1.0 file-name strings. adapter_args.label_values
maps them one to one onto the registry natives peritoneum, ovary, die and uterus (TIE: German 'tief infiltrierende
Endometriose'). The evidence is in the registry YAML. labels.txt must be 'background' followed by exactly the label_values
keys, and coco.json must hold exactly those categories; otherwise the adapter stops. No-pathology frames carry
adapter_args.nopath_label.

Annotated frames (one record per coco.json image, file-name order):
  - boxes / box_labels: every annotation's coco bbox (clipped to the frame), all categories; an annotation smaller than
    min_area px gives no box (none in v1.5: the smallest is 196 px). Same-category boxes never overlap (IoU 0).
  - segments: the annotation's polygons, minus pieces under min_area px (shoelace area; one 2 px piece in v1.5),
    largest annotation first (data_engine.compact paints later segments on top). Rectangle annotations give no segment:
    a single polygon whose area is at least rect_fill of its bbox is a box drawn as a polygon, so it yields box /
    detection items only (53 of 628 annotations, 4-8 vertices, fill >= 0.99 while the next annotation fills 0.94; they
    make up all annotations of their 45 frames, so 327 of the 372 annotated records are mask-eligible).
  - labels: the sorted categories of the frame (364 frames have one category, 9 have two), so only single-category
    frames are ungrounded items (build_shards.eligible) and mask items answer with the frame's outlined label set.
  - mask_check: annots/<stem>.png, snapped to colors.txt within mask_check.color_tol, must agree with coco.json: each
    annotation's polygon lies at least mask_check.min_on on its own category colour, and the categories with at least
    mask_check.min_px mask pixels are the frame's coco categories. A frame that disagrees is skipped
    (skip:mask_disagrees). On v1.5 every frame agrees (lowest per-annotation share 0.82 at tolerance 32).
  - an image byte-identical to one already yielded is skipped (skip:identical_image): c_29_v_(video_940.mp4)_f_1635.jpg
    repeats c_28_v_(video_903.mp4)_f_1635.jpg (annotated twice, both peritoneum).

No-pathology frames: in each sequence the frames f with (f - FROM) % nopath_stride == 0 (461 of 13,438 at stride 30),
label nopath_label. Skipped: a frame byte-identical to an earlier yielded image (skip:identical_image: v_4770_s_30-361
repeats frames 30-353 of v_4761_s_0-354 byte for byte), and near-featureless frames (skip:nopath_low_content):
grey 160 x 90 thumbnail with mean < nopath_min_mean or mean absolute neighbour difference (x plus y) < nopath_min_edge.
Frames f_389 and f_419 of v_5280_s_89-491 (an orange blur pressed against tissue) are the only ones under 3.0; the next
is 3.4. A sequence that loses every sampled frame is counted as nopath_sequence_emptied:<sequence>.

Groups (split.group_key case_id). A case is one operation. Annotated frames name their case; a no-pathology video takes
the case whose annotated frames list it (video_case), else the cases on either side of it in video-id order
(unresolved_video_brackets; case and video ids rise together: sorted by case, every case's video-id range lies above the
previous one, else the adapter stops). Each such video joins both bracketing cases (union-find), which gives
merge_cases (video 2506, bracketed by cases 79 and 82, shows the same scene as case 82's video 2507). Cases sharing a byte-identical annotated frame are joined too (identical_frame_cases: 28 and 29). The adapter
recomputes all four lists from the extracted files and stops if any differs from adapter_args. Group string:
'case:<smallest case of the joined set>'.

Holdout (adapter_args.holdout_follow; registry license.needs_human item 4). lapgyn4_actions_on_anatomy numbers its cases
like GLENDA (GLENDA case n = lapgyn4 key 'aoa:n'), so the groups are a union-find over GLENDA cases, no-pathology videos
and the keys / groups of the holdout_follow entries:
  (a) GLENDA case n with 'aoa:n' when lapgyn4 has it;
  (b) every lapgyn4 key with its lapgyn4 group (lapgyn4's own merges, e.g. aoa:15 + aoa:16 + case:286);
  (c) GLENDA's merge_cases and identical_frame_cases;
  (d) every no-pathology video with its GLENDA cases (above) and with the GLENDA and AoA cases that resolve it in the
      combined GLENDA + AoA numbering (e.g. video 2506 lies between AoA case 81 and GLENDA case 82).
A group touching a lapgyn4 held-out group is held out (never trained), one touching only lapgyn4 training groups is
train, and every other group takes core's group hash under download_group glenda (holdout_frac). A group touching both
sides stops the adapter, and so does any difference from holdout_follow.expected. lapgyn4's records (relpath, group,
split) are read through core.iter_dataset, i.e. from their compact caches (raw lapgyn4 was released 2026-10-11). The
glenda compact cache does not notice a later change of lapgyn4's holdout: after one, rebuild it (compact --force); the
expected values then stop the adapter until they are updated.
Result (2026-11-01): 86 groups, 4 pinned to holdout (cases 34, 61, 86+87, 173), 44 pinned to train, 38 hashed (5 held
out: cases 5, 9, 38, 41, 63). All 10 groups with no-pathology frames are pinned to train, so 'no pathology' has no
held-out record; a class-coverage pass (lapgyn4 style) could not change that without breaking the pinning and is not
implemented (holdout_cover must stay false).
Cross-entry check (2026-11-01, 32 x 32 grey thumbnail correlation of all 13,811 GLENDA frames against the 38,192 lapgyn4
compact images; full frame vs Actions_on_Anatomy, centre square vs Surgical_Actions / Anatomical_Structures): every
candidate pair above 0.75 / 0.83 with a lapgyn4 held-out group (23 group pairs) or of a GLENDA held-out group with a
lapgyn4 training group (26) was checked by eye; none shows the same scene. The one confirmed same-scene pair (GLENDA case
15 frame 251 = Surgical_Actions case 286 frame 1577, corr 0.969) is already joined through aoa:15. So no extra link is
needed.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, clip_box, iter_dataset
from data_engine.adapters.masks import polygons_to_mask
from data_engine.guard import assert_not_quarantined

CLASSES_DIR = "Glenda_v1.5_classes"
NOPATH_DIR = "no_pathology/frames"
ANNOT_NAME = re.compile(r"^c_(?P<case>\d+)_v_\(video_(?P<video>\d+)\.mp4\)_f_(?P<frame>\d+)\.jpg$")
SEQ_NAME = re.compile(r"^v_(?P<video>\d+)_s_(?P<start>\d+)-(?P<stop>\d+)$")
FRAME_NAME = re.compile(r"^f_(?P<frame>\d+)\.jpg$")
FOLLOW_NAME = re.compile(r"/c_(?P<case>\d+)_v_(?P<video>\d+)_f_\d+[^/]*$")    # lapgyn4 file names
FOLLOW_DEFAULT_NS = "case"            # lapgyn4: relpaths outside case_namespace carry the Surgical_Actions numbering
REGISTRY = Path(__file__).resolve().parents[2] / "registry" / "datasets"
THUMB = (160, 90)                     # grey thumbnail for the no-pathology content test


# ---- small helpers ---------------------------------------------------------------------------------------------------
class UnionFind:
    """Union-find over hashable, mutually comparable nodes; the smallest node of a set is its root (deterministic)."""

    def __init__(self) -> None:
        self.parent: dict = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a, b) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)

    def sets(self) -> dict:
        out: dict = defaultdict(set)
        for x in list(self.parent):
            out[self.find(x)].add(x)
        return dict(out)


def shoelace(poly: list[float]) -> float:
    xs, ys = poly[0::2], poly[1::2]
    n = len(xs)
    return abs(sum(xs[i] * ys[(i + 1) % n] - xs[(i + 1) % n] * ys[i] for i in range(n))) / 2.0


def file_digest(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def _sorted_sets(sets: Iterable[Iterable[int]]) -> list[list[int]]:
    return sorted(sorted(int(c) for c in s) for s in sets)


# ---- case / video numbering ------------------------------------------------------------------------------------------
def resolve_videos(cases: dict[int, set[int]], videos: Iterable[int], what: str = "GLENDA") -> dict[int, tuple[str, list[int]]]:
    """video -> ('case', [c]) when case c lists the video or the video lies inside c's video-id range, else
    ('bracket', [last case before, first case after]) (an end beyond the first / last case is left out).
    Case and video numbering must rise together: sorted by case, each case's video-id range lies above the previous
    one; a video listed under two cases or a violation stops the adapter."""
    order = sorted(cases)
    rng = {c: (min(cases[c]), max(cases[c])) for c in order}
    for a, b in zip(order, order[1:]):
        if not rng[a][1] < rng[b][0]:
            raise AdapterError(f"glenda: {what} case/video numbering is not monotonic: case {a} videos "
                               f"{rng[a][0]}-{rng[a][1]}, case {b} videos {rng[b][0]}-{rng[b][1]}")
    out: dict[int, tuple[str, list[int]]] = {}
    for v in sorted(set(int(x) for x in videos)):
        owners = [c for c in order if v in cases[c] or rng[c][0] < v < rng[c][1]]
        if len(owners) > 1:
            raise AdapterError(f"glenda: video {v} lies in {what} cases {owners}")
        if owners:
            out[v] = ("case", owners)
            continue
        before = [c for c in order if rng[c][1] < v]
        after = [c for c in order if rng[c][0] > v]
        ends = ([before[-1]] if before else []) + ([after[0]] if after else [])
        if not ends:
            raise AdapterError(f"glenda: no {what} case to place video {v}")
        out[v] = ("bracket", ends)
    return out


def bracket_merges(resolution: dict[int, tuple[str, list[int]]]) -> list[list[int]]:
    """Case sets joined through the videos that lie between two cases (each joins both of its bracketing cases)."""
    uf = UnionFind()
    for _, cs in resolution.values():
        for c in cs:
            uf.union(cs[0], c)
    return _sorted_sets(s for s in uf.sets().values() if len(s) > 1)


def identical_frame_sets(frames: list[tuple[str, int, str]]) -> list[list[int]]:
    """Case sets that share a byte-identical annotated frame; frames = [(file name, case, md5)]."""
    by_digest: dict[str, set[int]] = defaultdict(set)
    for _, case, digest in frames:
        by_digest[digest].add(case)
    uf = UnionFind()
    for cs in by_digest.values():
        cs = sorted(cs)
        for c in cs[1:]:
            uf.union(cs[0], c)
    return _sorted_sets(s for s in uf.sets().values() if len(s) > 1)


def _check_equal(name: str, found, expected) -> None:
    if found != expected:
        raise AdapterError(f"glenda: {name} recomputed from the extracted files differs from adapter_args.{name}: "
                           f"found {found}, registry {expected}")


# ---- lapgyn4 (holdout_follow) ----------------------------------------------------------------------------------------
def load_follow(spec: dict) -> list[tuple[dict, list[dict]]]:
    """(registry entry, records) of every holdout_follow entry, read through core.iter_dataset (the entry's compact cache,
    or its adapter while its raw files are on disk). A missing or unusable source raises."""
    from data_engine.download import raw_dir
    out = []
    for eid in spec.get("entries") or []:
        path = REGISTRY / f"{eid}.yaml"
        if not path.exists():
            raise AdapterError(f"glenda: holdout_follow entry {eid} has no registry file {path}")
        entry = yaml.safe_load(path.read_text())
        recs = list(iter_dataset(entry, raw_dir(entry), stats=Counter()))
        if not recs:
            raise AdapterError(f"glenda: holdout_follow entry {eid} yielded no records")
        out.append((entry, recs))
    return out


class FollowIndex:
    """lapgyn4 raw keys '<namespace>:<case>' -> group, group -> split, and the video ids of each case of the shared
    namespace (the numbering GLENDA uses)."""

    def __init__(self, pairs: list[tuple[dict, list[dict]]], shared_ns: str):
        self.key_group: dict[str, str] = {}
        self.group_split: dict[str, str] = {}
        self.videos: dict[int, set[int]] = defaultdict(set)
        for entry, recs in pairs:
            ns_map = sorted(((str(p).rstrip("/") + "/", str(n))
                             for p, n in ((entry.get("adapter_args") or {}).get("case_namespace") or {}).items()),
                            key=lambda t: -len(t[0]))
            for r in recs:
                m = FOLLOW_NAME.search(r["relpath"])
                if not m:
                    raise AdapterError(f"glenda: holdout_follow record without a case id: {r['relpath']}")
                ns = next((n for p, n in ns_map if r["relpath"].startswith(p)), FOLLOW_DEFAULT_NS)
                key = f"{ns}:{int(m.group('case'))}"
                if self.key_group.setdefault(key, r["group"]) != r["group"]:
                    raise AdapterError(f"glenda: lapgyn4 key {key} lies in groups {self.key_group[key]} and {r['group']}")
                if r["split"] not in ("train", "holdout"):
                    raise AdapterError(f"glenda: lapgyn4 record {r['relpath']} has split {r['split']!r}")
                if self.group_split.setdefault(r["group"], r["split"]) != r["split"]:
                    raise AdapterError(f"glenda: lapgyn4 group {r['group']} is on both sides of the holdout")
                if ns == shared_ns:
                    self.videos[int(m.group("case"))].add(int(m.group("video")))


# ---- groups and holdout ----------------------------------------------------------------------------------------------
class Grouping:
    """GLENDA case -> group string and split, and no-pathology video -> group string and split."""

    def __init__(self, ctx: Context, cases: dict[int, set[int]], nopath_videos: list[int], merges: list[list[int]]):
        self.ctx = ctx
        a = ctx.args
        self.resolution = resolve_videos(cases, nopath_videos)
        uf = UnionFind()
        for c in cases:
            uf.find(("g", c))
        for s in merges:
            for c in s:
                if c not in cases:
                    raise AdapterError(f"glenda: merge set {s} names case {c}, which has no annotated frame")
                uf.union(("g", s[0]), ("g", c))
        for v, (_, cs) in self.resolution.items():
            for c in cs:
                uf.union(("v", v), ("g", c))
        follow = a.get("holdout_follow")
        lap_split: dict = {}
        if follow:
            ns = str(follow.get("shared_namespace") or "aoa")
            idx = FollowIndex(load_follow(follow), ns)
            for key, grp in idx.key_group.items():
                uf.union(("k", key), ("lg", grp))
            for c in cases:
                if f"{ns}:{c}" in idx.key_group:
                    uf.union(("g", c), ("k", f"{ns}:{c}"))
            combined: dict[int, set[int]] = defaultdict(set)
            for src in (cases, idx.videos):
                for c, vs in src.items():
                    combined[c] |= set(vs)
            for v, (_, cs) in resolve_videos(combined, nopath_videos, "combined GLENDA + lapgyn4").items():
                for c in cs:
                    if c in cases:
                        uf.union(("v", v), ("g", c))
                    if f"{ns}:{c}" in idx.key_group:
                        uf.union(("v", v), ("k", f"{ns}:{c}"))
            lap_split = idx.group_split
        self.case_group: dict[int, str] = {}
        self.video_group: dict[int, str] = {}
        self.split: dict[str, str] = {}
        self.pinned: dict[str, str | None] = {}           # group -> the lapgyn4 side it follows, None when hashed
        self.members: dict[str, list[int]] = {}
        pinned: dict[str, list] = {"holdout": [], "train": [], "hashed": []}
        for nodes in uf.sets().values():
            gcases = sorted(n[1] for n in nodes if n[0] == "g")
            if not gcases:
                continue                                   # a lapgyn4-only set
            name = f"case:{gcases[0]}"
            sides = {lap_split[n[1]] for n in nodes if n[0] == "lg"}
            if len(sides) > 1:
                raise AdapterError(f"glenda: group {name} (cases {gcases}) touches lapgyn4 training and held-out groups")
            if sides:
                side = sides.pop()
                pinned[side].append(gcases)
                self.split[name] = self.pinned[name] = side
            else:
                pinned["hashed"].append(gcases)
                self.split[name], self.pinned[name] = ctx.assign(name), None
            self.members[name] = gcases
            for n in nodes:
                if n[0] == "g":
                    self.case_group[n[1]] = name
                elif n[0] == "v":
                    self.video_group[n[1]] = name
        ctx.stats["groups"] = len(self.members)
        ctx.stats["groups_pinned_holdout"] = len(pinned["holdout"])
        ctx.stats["groups_pinned_train"] = len(pinned["train"])
        ctx.stats["groups_hashed"] = len(pinned["hashed"])
        ctx.stats["groups_hashed_holdout"] = sum(1 for g in pinned["hashed"] if self.split[f"case:{g[0]}"] == "holdout")
        if follow and follow.get("expected"):
            exp = follow["expected"]
            found = {"groups": len(self.members), "holdout": _sorted_sets(pinned["holdout"]),
                     "train_pinned": len(pinned["train"]), "hashed": len(pinned["hashed"])}
            want = {"groups": exp.get("groups"), "holdout": _sorted_sets(exp.get("holdout") or []),
                    "train_pinned": exp.get("train_pinned"), "hashed": exp.get("hashed")}
            _check_equal("holdout_follow.expected", found, want)


# ---- annotated frames ------------------------------------------------------------------------------------------------
def _read_lines(path: Path) -> list[str]:
    return [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]


def read_palette(root: Path, categories: list[str]) -> dict[str, tuple[int, int, int]]:
    """category -> RGB from labels.txt / colors.txt; labels.txt must be 'background' + exactly the coco categories."""
    labels, colors = _read_lines(root / "labels.txt"), _read_lines(root / "colors.txt")
    if labels[:1] != ["background"] or sorted(labels[1:]) != sorted(categories) or len(colors) != len(labels):
        raise AdapterError(f"glenda: labels.txt {labels} / colors.txt ({len(colors)} lines) do not match the coco "
                           f"categories {sorted(categories)}")
    out = {}
    for lab, col in zip(labels, colors):
        rgb = tuple(int(x) for x in col.split())
        if len(rgb) != 3:
            raise AdapterError(f"glenda: colors.txt line {col!r} is not an RGB triple")
        out[lab] = rgb
    return out


def _chebyshev(a, b) -> int:
    return max(abs(int(x) - int(y)) for x, y in zip(a, b))


def mask_disagreement(mask_path: Path, anns: list[tuple[str, list]], size: tuple[int, int],
                      palette: dict[str, tuple[int, int, int]], tol: int, min_on: float, min_px: int) -> str | None:
    """None when the colour mask agrees with the frame's coco annotations [(category, polygons)], else the reason.
    A mask pixel belongs to a category when every channel lies within tol of its colors.txt colour (tol must stay below
    half the smallest distance between two palette colours, so the category is unique). The per-category pixel counts
    come from PIL's colour histogram and each annotation is checked inside its own bounding box, so no full-frame array is
    allocated (the shared machine runs under heavy memory pressure)."""
    cols = list(palette.items())
    gap = min((_chebyshev(a[1], b[1]) for i, a in enumerate(cols) for b in cols[i + 1:]), default=255)
    if 2 * tol >= gap:
        raise AdapterError(f"glenda: mask_check.color_tol {tol} is not below half the palette spacing {gap}")
    w, h = size
    with Image.open(mask_path) as m:
        if m.size != size:
            return "size"
        rgb = m.convert("RGB")
    counts: Counter = Counter()
    for n, c in rgb.getcolors(maxcolors=w * h) or []:
        name = next((k for k, col in cols if _chebyshev(c, col) <= tol), None)
        if name is not None:
            counts[name] += n
    for cat, polys in anns:
        xs = [v for p in polys for v in p[0::2]]
        ys = [v for p in polys for v in p[1::2]]
        x0, y0 = max(0, int(np.floor(min(xs)))), max(0, int(np.floor(min(ys))))
        x1, y1 = min(w, int(np.ceil(max(xs))) + 1), min(h, int(np.ceil(max(ys))) + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        shifted = [[v - (x0 if k % 2 == 0 else y0) for k, v in enumerate(p)] for p in polys]
        region = polygons_to_mask(shifted, x1 - x0, y1 - y0)
        if not region.any():
            continue
        crop = np.asarray(rgb.crop((x0, y0, x1, y1)), dtype=np.int16)
        on = np.abs(crop - np.array(palette[cat], dtype=np.int16)).max(axis=2) <= tol
        if on[region].mean() < min_on:
            return f"annotation_off_colour:{cat}"
    present = {k for k, n in counts.items() if k != "background" and n >= min_px}
    if present != {cat for cat, _ in anns}:
        return "category_sets_differ"
    return None


def _annotation_fields(ctx: Context, anns: list[dict], cats: dict, values: dict[str, str], w: int, h: int) -> dict:
    a = ctx.args
    min_area, rect_fill = float(a.get("min_area", 16)), float(a.get("rect_fill", 0.97))
    boxes, box_labels, segs = [], [], []
    for an in anns:
        native = values[cats[an["category_id"]]]
        ctx.stats[f"annotations:{native}"] += 1
        polys = [[float(v) for v in p] for p in an.get("segmentation") or []]
        kept = [p for p in polys if len(p) >= 6 and shoelace(p) >= min_area]
        bx, by, bw, bh = (float(v) for v in an["bbox"])
        ctx.stats["subpolygons_dropped_small"] += len(polys) - len(kept)
        if kept and len(kept) < len(polys):                          # a dropped piece: box = extent of the kept polygons
            xs, ys = [v for p in kept for v in p[0::2]], [v for p in kept for v in p[1::2]]
            bx, by, bw, bh = min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)
        if bw * bh < min_area or float(an.get("area") or bw * bh) < min_area:
            ctx.stats["annotations_below_min_area"] += 1
            continue
        boxes.append(clip_box([bx, by, bw, bh], w, h))
        box_labels.append(native)
        if len(kept) == 1 and shoelace(kept[0]) >= rect_fill * bw * bh:
            ctx.stats[f"rectangle_annotations:{native}"] += 1          # a box drawn as a polygon: no mask item
            continue
        if kept:
            segs.append((sum(shoelace(p) for p in kept), {"label": native, "segmentation": kept}))
    segs.sort(key=lambda t: -t[0])                                    # largest first: small regions stay visible
    return {"labels": sorted(set(box_labels)), "boxes": boxes, "box_labels": box_labels,
            "segments": [s for _, s in segs] or None, "count": len(boxes), "size": [w, h]}


def _iter_annotated(ctx: Context, grouping: Grouping, coco: dict, frames: list[tuple[str, int, str]],
                    values: dict[str, str], palette: dict, seen: set[str]) -> Iterator[dict]:
    a = ctx.args
    root = ctx.raw / CLASSES_DIR
    mc = a.get("mask_check") or {}
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    by_img: dict = defaultdict(list)
    for an in coco["annotations"]:
        by_img[an["image_id"]].append(an)
    digest = {name: d for name, _, d in frames}
    for im in sorted(coco["images"], key=lambda m: m["file_name"]):
        name = im["file_name"]
        rel = f"{CLASSES_DIR}/frames/{name}"
        split = ctx.official_split(rel)                         # no official split: 'train' (split_default)
        if not ctx.usable(split):
            continue
        m = ANNOT_NAME.match(name)
        case, video, frame = int(m.group("case")), int(m.group("video")), int(m.group("frame"))
        if digest[name] in seen:
            ctx.stats["skip:identical_image"] += 1
            continue
        anns = sorted(by_img.get(im["id"], []), key=lambda an: int(an["id"]))
        if not anns:
            ctx.stats["skip:no_annotations"] += 1
            continue
        path = root / "frames" / name
        with Image.open(path) as probe:
            w, h = probe.size
        if (w, h) != (int(im["width"]), int(im["height"])):
            raise AdapterError(f"glenda: {name} is {w}x{h}, coco.json says {im['width']}x{im['height']}")
        if mc.get("enabled", True):
            why = mask_disagreement(root / "annots" / (Path(name).stem + ".png"),
                                    [(cats[an["category_id"]], an["segmentation"]) for an in anns], (w, h), palette,
                                    int(mc.get("color_tol", 32)), float(mc.get("min_on", 0.75)), int(mc.get("min_px", 16)))
            if why:
                ctx.stats["skip:mask_disagrees"] += 1
                ctx.stats[f"mask_disagrees:{why}"] += 1
                continue
            ctx.stats["mask_check_ok"] += 1
        fields = _annotation_fields(ctx, anns, cats, values, w, h)
        if not fields["boxes"]:
            ctx.stats["skip:no_annotations"] += 1
            continue
        seen.add(digest[name])
        if len(fields["labels"]) > 1:
            ctx.stats["frames_multi_category"] += 1
        g = grouping.case_group[case]
        rec = ctx.record(path, rel, split, group_override=g, case=case, video=video, frame=frame, **fields)
        rec["split"] = grouping.split[g]
        yield rec


# ---- no-pathology frames ---------------------------------------------------------------------------------------------
def nopath_sequences(ctx: Context) -> list[tuple[str, int, int, int]]:
    """[(folder, video, FROM, TO)] in folder order; every folder must hold exactly frames FROM..TO-1."""
    base = ctx.raw / NOPATH_DIR
    if not base.is_dir():
        raise AdapterError(f"glenda: {base} is missing")
    out = []
    for d in sorted(p for p in base.iterdir() if p.is_dir()):
        m = SEQ_NAME.match(d.name)
        if not m:
            raise AdapterError(f"glenda: unexpected no-pathology folder {d.name}")
        video, start, stop = int(m.group("video")), int(m.group("start")), int(m.group("stop"))
        frames = sorted(int(FRAME_NAME.match(f.name).group("frame")) if FRAME_NAME.match(f.name) else -1
                        for f in d.iterdir())
        if frames != list(range(start, stop)):
            raise AdapterError(f"glenda: {d.name} does not hold exactly frames {start}..{stop - 1}")
        out.append((d.name, video, start, stop))
    return out


def content_stats(path: Path) -> tuple[float, float]:
    """(mean, edge) of the grey THUMB thumbnail: edge = mean |x-difference| + mean |y-difference|."""
    with Image.open(path) as im:
        g = np.asarray(im.convert("L").resize(THUMB, Image.BILINEAR)).astype(np.float32)
    return float(g.mean()), float(np.abs(np.diff(g, axis=1)).mean() + np.abs(np.diff(g, axis=0)).mean())


def _iter_nopath(ctx: Context, grouping: Grouping, seqs: list[tuple[str, int, int, int]], seen: set[str]) -> Iterator[dict]:
    a = ctx.args
    label = a.get("nopath_label", "no pathology")
    stride = int(a.get("nopath_stride", 30))
    min_mean, min_edge = float(a.get("nopath_min_mean", 20)), float(a.get("nopath_min_edge", 3.0))
    for folder, video, start, stop in seqs:
        kept = 0
        for f in range(start, stop, stride):
            rel = f"{NOPATH_DIR}/{folder}/f_{f}.jpg"
            split = ctx.official_split(rel)
            if not ctx.usable(split):
                continue
            path = ctx.raw / rel
            ctx.stats["nopath_sampled"] += 1
            d = file_digest(path)
            if d in seen:
                ctx.stats["skip:identical_image"] += 1
                continue
            mean, edge = content_stats(path)
            if mean < min_mean or edge < min_edge:
                ctx.stats["skip:nopath_low_content"] += 1
                continue
            seen.add(d)
            with Image.open(path) as probe:
                size = list(probe.size)
            g = grouping.video_group[video]
            rec = ctx.record(path, rel, split, group_override=g, labels=[label], size=size, video=video, frame=f,
                             sequence=folder)
            rec["split"] = grouping.split[g]
            kept += 1
            yield rec
        if kept == 0:
            ctx.stats[f"nopath_sequence_emptied:{folder}"] += 1


# ---- entry point -----------------------------------------------------------------------------------------------------
def _label_values(ctx: Context) -> dict[str, str]:
    values = {str(k): v for k, v in (ctx.args.get("label_values") or {}).items()}
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    nopath = ctx.args.get("nopath_label", "no pathology")
    if not values or set(values.values()) | {nopath} != natives or len(set(values.values())) != len(values) \
            or nopath in values.values():
        raise AdapterError(f"glenda: label_values {values} + nopath_label {nopath!r} must map one to one onto the "
                           f"natives {sorted(natives)}")
    return values


def _check_counts(ctx: Context, coco: dict, seqs: list) -> None:
    exp = ctx.args.get("expected_counts") or {}
    if not exp:
        return
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    found = {"frames": len(coco["images"]), "annotations": len(coco["annotations"]),
             "categories": dict(sorted(Counter(cats[an["category_id"]] for an in coco["annotations"]).items())),
             "nopath_sequences": len(seqs), "nopath_frames": sum(stop - start for _, _, start, stop in seqs)}
    want = {k: (dict(sorted((exp.get(k) or {}).items())) if k == "categories" else exp.get(k)) for k in found}
    _check_equal("expected_counts", found, want)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if a.get("holdout_cover"):
        raise AdapterError("glenda: holdout_cover is not implemented (decided against, registry holdout_cover_note)")
    root = ctx.raw / CLASSES_DIR
    ann_path = ctx.raw / a.get("annotations", f"{CLASSES_DIR}/coco.json")
    if not ann_path.is_file():
        raise AdapterError(f"glenda: {ann_path} is missing")
    coco = json.loads(ann_path.read_text())
    values = _label_values(ctx)
    categories = [c["name"] for c in coco["categories"]]
    if sorted(categories) != sorted(values) or len(set(categories)) != len(categories):
        raise AdapterError(f"glenda: coco.json categories {sorted(categories)} are not the label_values keys {sorted(values)}")
    palette = read_palette(root, categories)
    names = sorted(im["file_name"] for im in coco["images"])
    on_disk = sorted(p.name for p in (root / "frames").iterdir())
    if names != on_disk or len(set(names)) != len(names):
        raise AdapterError(f"glenda: coco.json images and {root / 'frames'} differ "
                           f"({len(set(names) - set(on_disk))} missing, {len(set(on_disk) - set(names))} unlisted)")
    cases: dict[int, set[int]] = defaultdict(set)
    frames = []
    video_case: dict[int, int] = {}
    for name in names:
        m = ANNOT_NAME.match(name)
        if not m:
            raise AdapterError(f"glenda: unexpected annotated frame name {name!r}")
        case, video = int(m.group("case")), int(m.group("video"))
        if video_case.setdefault(video, case) != case:
            raise AdapterError(f"glenda: video {video} is named under cases {video_case[video]} and {case}")
        cases[case].add(video)
        frames.append((name, case, file_digest(root / "frames" / name)))
    seqs = nopath_sequences(ctx)
    _check_counts(ctx, coco, seqs)
    nopath_videos = sorted({v for _, v, _, _ in seqs})
    resolution = resolve_videos(cases, nopath_videos)
    _check_equal("video_case", {v: cs[0] for v, (k, cs) in resolution.items() if k == "case"},
                 {int(k): int(v) for k, v in (a.get("video_case") or {}).items()})
    _check_equal("unresolved_video_brackets", {v: cs for v, (k, cs) in resolution.items() if k == "bracket"},
                 {int(k): [int(x) for x in v] for k, v in (a.get("unresolved_video_brackets") or {}).items()})
    merges = bracket_merges(resolution)
    _check_equal("merge_cases", merges, _sorted_sets(a.get("merge_cases") or []))
    identical = identical_frame_sets(frames)
    _check_equal("identical_frame_cases", identical, _sorted_sets(a.get("identical_frame_cases") or []))
    grouping = Grouping(ctx, cases, nopath_videos, merges + identical)
    ctx.stats["annotated_cases"] = len(cases)
    ctx.stats["annotated_videos"] = sum(len(v) for v in cases.values())
    seen: set[str] = set()
    yield from _iter_annotated(ctx, grouping, coco, frames, values, palette, seen)
    yield from _iter_nopath(ctx, grouping, seqs, seen)

