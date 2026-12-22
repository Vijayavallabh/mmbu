"""GIED adapter (registry gied_gi_endoscopy; download_group gied; role msv_ood: evaluation only, never trained).

Release: figshare article 33139934 version 1 (the only version), GIED_Gestrology_Dataset.zip (file 67187042): 7,499 raw
JPEG frames of routine gastrointestinal endoscopies at Zainul Haque Sikder Women's Medical College & Hospital, Dhaka, in
six classes (record table 'Diagnostic Categories': Cancer 402, GERD 996, GERD Normal 1,132, Polyp 959, Polyp Normal
3,565, Spot 445). The record states no split and no preprocessing ('No preprocessing, enhancement, augmentation,
resizing, class balancing, or duplicate removal') and warns of 'duplicate or near-duplicate frames'. Tier B: no image is
ever viewed; every check here is numeric.

The entry was registered before the ledger stamp from public metadata only, so the archive layout is not known yet. The
adapter refuses until the post-stamp member review has recorded the layout in adapter_args:
  root           the folder below <raw>/gied/ that holds one folder per class;
  label_values   {class folder: native}, covering exactly the six natives of expected_counts;
  name_pattern   the image file names (default: any .jpg / .jpeg name);
and until the near-duplicate tiers have been calibrated numerically (calibrate(); adapter_args.near_dup_calibrated true).
Anything else below root (another folder, a loose file, a name outside name_pattern, a count other than expected_counts)
raises before an image is opened. adapter_args.skip_classes names natives whose folders are counted but never opened.

Every image is official 'train' material (no split in the release). The entry is evaluation only: data_engine.msv.
build_msv uses every record of a role msv_ood entry whatever its group-hash side, and build_shards refuses the entry.

Groups (split.group_key near_duplicate_cluster): no patient, exam or video id is published. Image clusters are the
union-find components over (1) byte-identical copies (md5; the smallest relpath is kept, skip:duplicate_image) and (2)
near-duplicate links: 1023-bit long DCT hash distance and thumb x thumb grey thumbnail mean absolute difference tiers
(adapter_args.near_dup_tiers, [max distance, max MAD or null], as near_dup_tiers.tiered_pairs), computed on each frame's
VIEW (adapter_args.near_dup_view): mode 'fov' crops the endoscopic field of view (the box of columns, then rows, then
columns again, in which at least min_frac of the pixels are brighter than thresh, found on a copy at most 256 px long),
which leaves out the black frame and sparse on-screen text that would otherwise pull unrelated frames together; mode
'whole' uses the whole frame. A cluster whose records carry more than one label is dropped whole and counted
(conflicting_label_clusters, skip:conflicting_label_cluster): the curators of GastroPath (figshare 33276858, a
deduplicated derivative from the same hospital and authors) report raw images filed under two labels. Optional name keys
(adapter_args.link_from, a regex on the file name with a named group k) then join clusters into groups without making
them conflicts (frames of one exam may carry different classes). The ood_v3 probe takes at most one item per group
(build_msv --max-per-group 1). Links are cached in <raw>/_derived/near_dup_pairs.json, keyed by every image's relpath
and md5 and by the settings.

No record has a box or a count, so the entry yields no counting row (E8 / READY item 19 do not apply).

  uv run python -m data_engine.adapters.custom.gied --calibrate [--raw DIR] [--out FILE]
prints the numeric calibration summary (calibrate()) for the registry entry's layout and candidate tier sets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.near_dup_tiers import BLOCK, _atomic_write, _tiers, linked, union_groups
from data_engine.decontam.hashing import long_hash
from data_engine.guard import assert_not_quarantined

DEFAULT_NAME = r"(?i)[^/]+\.jpe?g"
VIEW_MODES = ("fov", "whole")
FOV_WORK_SIDE = 256                   # the field of view is found on a copy at most this many pixels long
FOV_MIN_AREA = 0.10                   # a box under this share of the frame is not a field of view: the whole frame is used
# candidate tier sets that calibrate() compares when none are given ([max long-hash distance, max thumbnail MAD | None])
CANDIDATE_TIERS = ([[0.15, None]], [[0.20, None]], [[0.25, None]], [[0.25, None], [0.35, 12.0]],
                   [[0.25, None], [0.40, 12.0]], [[0.25, None], [0.40, 12.0], [0.45, 11.0]])


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def _need(a: dict) -> None:
    """Refuse until the post-stamp member review and the numeric calibration are recorded in adapter_args."""
    if not a.get("root") or not a.get("label_values"):
        raise AdapterError("gied: adapter_args.root and adapter_args.label_values are null: the archive layout is "
                           "recorded by the post-stamp member review (fetch_config gied) before any record is made")
    if a.get("near_dup_calibrated") is not True:
        raise AdapterError("gied: adapter_args.near_dup_calibrated is not true: calibrate the near-duplicate tiers "
                           "numerically (python -m data_engine.adapters.custom.gied --calibrate) and record them first")


def _check_view(spec: dict) -> dict:
    spec = dict(spec or {"mode": "fov"})
    if spec.get("mode", "fov") not in VIEW_MODES:
        raise ValueError(f"near_dup_view mode must be one of {VIEW_MODES}: {spec!r}")
    if spec.get("mode", "fov") == "fov":
        t, f = float(spec.get("thresh", 20)), float(spec.get("min_frac", 0.5))
        if not (0 <= t < 255 and 0 < f <= 1):
            raise ValueError(f"near_dup_view needs 0 <= thresh < 255 and 0 < min_frac <= 1: {spec!r}")
    return spec


def fov_box(grey: np.ndarray, thresh: float = 20, min_frac: float = 0.5) -> tuple[int, int, int, int] | None:
    """(x0, y0, x1, y1) of the field of view in a grey array: the columns in which at least min_frac of the pixels are
    brighter than thresh, then the rows that qualify within those columns, then the columns again within those rows.
    None when no column or row qualifies. Sparse on-screen text on the black frame never fills min_frac of a column."""
    mask = np.asarray(grey) > thresh
    if mask.ndim != 2 or not mask.size:
        return None
    cols = np.flatnonzero(mask.mean(axis=0) >= min_frac)
    if not len(cols):
        return None
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    rows = np.flatnonzero(mask[:, x0:x1].mean(axis=1) >= min_frac)
    if not len(rows):
        return None
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    cols = np.flatnonzero(mask[y0:y1].mean(axis=0) >= min_frac)
    if not len(cols):
        return None
    return int(cols[0]), y0, int(cols[-1]) + 1, y1


def view_box(img: Image.Image, spec: dict) -> tuple[int, int, int, int] | None:
    """The frame's near_dup_view box in its own pixels (None: the whole frame)."""
    spec = _check_view(spec)
    if spec.get("mode", "fov") == "whole":
        return None
    w, h = img.size
    scale = min(1.0, FOV_WORK_SIDE / max(w, h))
    small = img.convert("L").resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BILINEAR)
    box = fov_box(np.asarray(small, dtype=np.float32), float(spec.get("thresh", 20)), float(spec.get("min_frac", 0.5)))
    if box is None:
        return None
    x0, y0, x1, y1 = (int(round(v / scale)) for v in box)
    x1, y1 = min(w, max(x1, x0 + 1)), min(h, max(y1, y0 + 1))
    if (x1 - x0) * (y1 - y0) < FOV_MIN_AREA * w * h:
        return None
    return x0, y0, x1, y1


def view_of(img: Image.Image, spec: dict) -> Image.Image:
    rgb = img.convert("RGB")
    box = view_box(rgb, spec)
    return rgb if box is None else rgb.crop(box)


def features(paths: dict[str, Path], spec: dict, thumb: int) -> tuple[list[str], np.ndarray, np.ndarray, dict]:
    """(sorted relpaths, +-1 long-hash signs [N, 1023] float32, grey view thumbnails [N, thumb, thumb] float32,
    {relpath: {'size': [w, h], 'box': [x0, y0, x1, y1] | None}})."""
    rels = sorted(paths)
    signs, thumbs, info = [], [], {}
    for r in rels:
        with Image.open(paths[r]) as im:
            rgb = im.convert("RGB")
        box = view_box(rgb, spec)
        v = rgb if box is None else rgb.crop(box)
        signs.append(np.where(long_hash(v), 1.0, -1.0).astype(np.float32))
        thumbs.append(np.asarray(v.convert("L").resize((thumb, thumb), Image.BILINEAR), dtype=np.float32))
        info[r] = {"size": list(rgb.size), "box": None if box is None else list(box)}
    if not rels:
        return rels, np.zeros((0, 1), np.float32), np.zeros((0, thumb, thumb), np.float32), info
    return rels, np.stack(signs), np.stack(thumbs), info


def close_pairs(signs: np.ndarray, thumbs: np.ndarray, max_d: float) -> list[tuple[int, int, float, float]]:
    """[(i, j, long-hash distance, thumbnail MAD)] for every pair i < j at distance <= max_d (exact, in row blocks)."""
    n, out = len(signs), []
    if n < 2:
        return out
    n_bits = signs.shape[1]
    for start in range(0, n, BLOCK):
        dist = (n_bits - signs[start:start + BLOCK] @ signs.T) / (2 * n_bits)
        for i in range(dist.shape[0]):
            a = start + i
            js = np.flatnonzero(dist[i] <= max_d)
            js = js[js > a]
            if not len(js):
                continue
            mads = np.abs(thumbs[js] - thumbs[a]).mean(axis=(1, 2))
            out += [(a, int(j), float(dist[i, j]), float(m)) for j, m in zip(js, mads)]
    return out


def view_pairs(paths: dict[str, Path], md5s: dict[str, str], tiers, thumb: int, spec: dict, cache: Path) -> list[list]:
    """[[relpath a, relpath b, distance, MAD], ...] (a < b) for every pair whose view satisfies one tier [max_dist,
    max_mad]. Cached in `cache`, keyed by (relpath, md5) of every image and by the settings."""
    tiers = _tiers(tiers)
    spec = _check_view(spec)
    settings = {"method": "near_dup_view long_hash+thumb_mad tiers", "view": {k: spec[k] for k in sorted(spec)},
                "fov_work_side": FOV_WORK_SIDE, "fov_min_area": FOV_MIN_AREA, "tiers": [[d, m] for d, m in tiers],
                "thumb": int(thumb)}
    rels = sorted(paths)
    images = [[r, md5s[r]] for r in rels]
    if cache.exists():
        c = json.loads(cache.read_text())
        if c.get("images") == images and c.get("settings") == settings:
            return c["pairs"]
    rels, signs, thumbs, _ = features(paths, spec, int(thumb))
    pairs = [[rels[i], rels[j], round(d, 4), round(m, 3)] for i, j, d, m in close_pairs(signs, thumbs, max(d for d, _ in tiers))
             if linked(d, m, tiers)]
    _atomic_write(cache, json.dumps({"settings": settings, "images": images, "pairs": pairs}, indent=0))
    return pairs


def list_images(root: Path, label_values: dict, expected: dict, name_pattern: str = DEFAULT_NAME,
                skip: tuple = ()) -> list[tuple[str, Path]]:
    """[(native, path)] below <root>/<class folder>/, sorted, for the natives not in `skip` (their folders are counted,
    never opened). Raises on a folder set other than label_values, on label_values that do not map onto exactly the
    natives of expected_counts, on any entry that is not a file whose name matches name_pattern, and on a per-class
    count other than expected."""
    if not root.is_dir():
        raise AdapterError(f"gied: {root} does not exist")
    if sorted(label_values.values()) != sorted(expected):
        raise AdapterError(f"gied: label_values {label_values} must map one folder to each native of expected_counts "
                           f"{sorted(expected)}")
    if not set(skip) <= set(expected):
        raise AdapterError(f"gied: skip_classes {sorted(skip)} are not natives of expected_counts")
    folders = sorted(p.name for p in root.iterdir())
    if folders != sorted(label_values):
        raise AdapterError(f"gied: {root} holds {folders}; expected exactly the class folders {sorted(label_values)}")
    name = re.compile(name_pattern)
    out = []
    for folder in folders:
        native = label_values[folder]
        files = sorted((root / folder).iterdir())
        bad = [p.name for p in files if not (p.is_file() and name.fullmatch(p.name))]
        if bad:
            raise AdapterError(f"gied: unexpected entries in {folder}/: {bad[:5]}")
        if len(files) != int(expected[native]):
            raise AdapterError(f"gied: {folder} holds {len(files)} images, expected {expected[native]}")
        if native not in skip:
            out += [(native, p) for p in files]
    return out


def name_links(rels: list[str], pattern: str | None) -> list[tuple[str, str]]:
    """Links between files whose names give the same key (named group k, else the whole match) under `pattern`; a name
    that does not match links nothing."""
    if not pattern:
        return []
    rx, first, links = re.compile(pattern), {}, []
    for rel in sorted(rels):
        m = rx.search(Path(rel).name)
        if not m:
            continue
        key = m.groupdict().get("k") or m.group(0)
        if key in first:
            links.append((first[key], rel))
        else:
            first[key] = rel
    return links


def clusters(native_of: dict[str, str], md5s: dict[str, str], pairs: list, name_keys: list | None = None) -> dict:
    """The grouping of iter_records, without reading images: {'copies': {copy: kept relpath}, 'conflicted': set of
    image clusters with more than one label, 'kept': kept relpaths, 'group': {kept relpath: group}}. Image clusters
    (byte copies + near-duplicate pairs) decide copies and conflicts; name keys only join kept records into groups."""
    first, copies = {}, {}
    for rel in sorted(native_of):              # byte-identical copies: keep the smallest relpath
        if md5s[rel] in first:
            copies[rel] = first[md5s[rel]]
        else:
            first[md5s[rel]] = rel
    root_of = union_groups(sorted(native_of), [(x, y) for x, y, *_ in pairs] + list(copies.items()))
    labels_of = defaultdict(set)
    for rel, g in root_of.items():
        labels_of[g].add(native_of[rel])
    conflicted = {g for g, labs in labels_of.items() if len(labs) > 1}
    kept = sorted(rel for rel in native_of if root_of[rel] not in conflicted and rel not in copies)
    keep = set(kept)
    links = [(x, y) for x, y, *_ in pairs if x in keep and y in keep] + \
            [(x, y) for x, y in (name_keys or []) if x in keep and y in keep]
    return {"copies": copies, "conflicted": conflicted, "image_cluster": root_of, "kept": kept,
            "group": union_groups(kept, links)}


def cluster_stats(native_of: dict[str, str], grouping: dict) -> dict:
    """Numeric summary of one grouping: records, groups, group sizes, conflicts and groups per native."""
    group, conflicted, root_of = grouping["group"], grouping["conflicted"], grouping["image_cluster"]
    size = Counter(group.values())
    per_native = defaultdict(set)
    for rel, g in group.items():
        per_native[native_of[rel]].add(g)
    return {"records": len(group), "duplicate_images": len(grouping["copies"]), "groups": len(size),
            "largest_group": max(size.values(), default=0), "multi_record_groups": sum(k > 1 for k in size.values()),
            "records_in_multi_record_groups": sum(k for k in size.values() if k > 1),
            "conflicting_label_clusters": len(conflicted),
            "records_in_conflicting_label_clusters": sum(root_of[r] in conflicted for r in root_of),
            "groups_per_native": {n: len(g) for n, g in sorted(per_native.items())}}


def calibrate(images: list[tuple[str, Path]], raw: Path, spec: dict, thumb: int = 64, tier_sets=CANDIDATE_TIERS,
              link_from: str | None = None) -> dict:
    """Numeric calibration summary for choosing near_dup_tiers without viewing an image (tier B): image sizes and view
    boxes per size, each image's nearest other image (distance, MAD, same class or not), and cluster_stats for each
    candidate tier set. Reads every image of `images` once."""
    paths = {p.relative_to(raw).as_posix(): p for _, p in images}
    native_of = {p.relative_to(raw).as_posix(): n for n, p in images}
    md5s = {rel: _md5(p) for rel, p in paths.items()}
    spec = _check_view(spec)
    sets = [_tiers(t) for t in tier_sets]
    rels, signs, thumbs, info = features(paths, spec, int(thumb))
    by_size = defaultdict(list)
    for r in rels:
        by_size["x".join(map(str, info[r]["size"]))].append(info[r])
    sizes = {}
    for s, items in sorted(by_size.items()):
        w, h = map(int, s.split("x"))
        boxes = np.array([[b[0] / w, b[1] / h, b[2] / w, b[3] / h] for b in (i["box"] for i in items) if b], dtype=float)
        sizes[s] = {"images": len(items), "whole_frame": sum(i["box"] is None for i in items),
                    "box_frac_median": [round(float(v), 3) for v in np.median(boxes, axis=0)] if len(boxes) else None,
                    "box_frac_p05": [round(float(v), 3) for v in np.percentile(boxes, 5, axis=0)] if len(boxes) else None,
                    "box_frac_p95": [round(float(v), 3) for v in np.percentile(boxes, 95, axis=0)] if len(boxes) else None}
    nn = {}
    if len(rels) > 1:
        n_bits = signs.shape[1]
        for start in range(0, len(rels), BLOCK):
            dist = (n_bits - signs[start:start + BLOCK] @ signs.T) / (2 * n_bits)
            for i in range(dist.shape[0]):
                a = start + i
                dist[i, a] = np.inf
                j = int(np.argmin(dist[i]))
                nn[rels[a]] = (float(dist[i, j]), float(np.abs(thumbs[j] - thumbs[a]).mean()),
                               native_of[rels[j]] == native_of[rels[a]])
    q = [0.01, 0.05, 0.25, 0.5, 0.75]
    nearest = {}
    for kind, same in (("same_class", True), ("other_class", False)):
        d = np.array([v[0] for v in nn.values() if v[2] is same], dtype=float)
        nearest[kind] = {"images": int(len(d)), **({f"q{int(x * 100):02d}": round(float(np.quantile(d, x)), 4) for x in q}
                                                   if len(d) else {})}
    pairs = close_pairs(signs, thumbs, max(max(d for d, _ in t) for t in sets)) if sets else []
    keys = name_links(rels, link_from)
    per_set = []
    for t in sets:
        linked_pairs = [(rels[i], rels[j]) for i, j, d, m in pairs if linked(d, m, t)]
        cross = sum(native_of[x] != native_of[y] for x, y in linked_pairs)
        stats = cluster_stats(native_of, clusters(native_of, md5s, linked_pairs, keys))
        per_set.append({"tiers": [[d, m] for d, m in t], "linked_pairs": len(linked_pairs), "cross_class_pairs": cross,
                        **stats})
    return {"images": len(rels), "per_native": dict(sorted(Counter(native_of.values()).items())), "view": spec,
            "sizes": sizes, "nearest": nearest, "tier_sets": per_set}


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):              # every image is official train material (no split in the release)
        return
    _need(a)
    images = list_images(ctx.raw / a["root"], dict(a["label_values"]), a["expected_counts"],
                         a.get("name_pattern") or DEFAULT_NAME, tuple(a.get("skip_classes") or ()))
    skipped = sum(int(a["expected_counts"][n]) for n in (a.get("skip_classes") or ()))
    ctx.stats["skip:class_not_used"] += skipped
    path_of = {p.relative_to(ctx.raw).as_posix(): p for _, p in images}
    native_of = {p.relative_to(ctx.raw).as_posix(): nat for nat, p in images}
    md5s = {rel: _md5(p) for rel, p in path_of.items()}
    pairs = view_pairs(path_of, md5s, a["near_dup_tiers"], int(a.get("near_dup_thumb", 64)),
                       a.get("near_dup_view") or {"mode": "fov"}, ctx.raw / "_derived" / "near_dup_pairs.json")
    g = clusters(native_of, md5s, pairs, name_links(sorted(native_of), a.get("link_from")))
    st = cluster_stats(native_of, g)
    ctx.stats["near_dup_pairs"] += len(pairs)
    for k in ("conflicting_label_clusters", "groups", "records_in_multi_record_groups"):
        ctx.stats[k] += st[k]
    ctx.stats["largest_group"] = max(ctx.stats["largest_group"], st["largest_group"])
    size = Counter(g["group"].values())
    conflicted, root_of = g["conflicted"], g["image_cluster"]
    for nat, p in images:
        rel = p.relative_to(ctx.raw).as_posix()
        if root_of[rel] in conflicted:
            ctx.stats["skip:conflicting_label_cluster"] += 1
            continue
        if rel in g["copies"]:
            ctx.stats["skip:duplicate_image"] += 1
            continue
        grp = g["group"][rel]
        with Image.open(p) as im:
            w, h = im.size
        yield ctx.record(p, rel, "train", labels=[nat], size=[w, h], group_override=grp, cluster_size=size[grp])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="GIED near-duplicate calibration summary (numeric only; no image is shown)")
    ap.add_argument("--calibrate", action="store_true", required=True)
    ap.add_argument("--raw", default=None, help="raw directory (default: data_engine.download.raw_dir of the entry)")
    ap.add_argument("--out", default=None, help="JSON output (default: <raw>/_derived/calibration.json)")
    args = ap.parse_args(argv)
    from data_engine.download import raw_dir
    from data_engine.registry.ledger import assert_dataset_approved, load_entries
    entry = load_entries()["gied_gi_endoscopy"]
    assert_dataset_approved("gied_gi_endoscopy")
    a = entry["adapter_args"]
    if not a.get("root") or not a.get("label_values"):
        raise SystemExit("gied: record root and label_values from the member review first")
    raw = Path(args.raw) if args.raw else raw_dir(entry)
    assert_not_quarantined(raw)
    images = list_images(raw / a["root"], dict(a["label_values"]), a["expected_counts"],
                         a.get("name_pattern") or DEFAULT_NAME, tuple(a.get("skip_classes") or ()))
    summary = calibrate(images, raw, a.get("near_dup_view") or {"mode": "fov"}, int(a.get("near_dup_thumb", 64)),
                        link_from=a.get("link_from"))
    out = Path(args.out) if args.out else raw / "_derived" / "calibration.json"
    _atomic_write(out, json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("images", "per_native", "nearest")}, indent=1))
    for row in summary["tier_sets"]:
        print(json.dumps(row))
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
