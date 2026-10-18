"""LapGyn4 v1.2 adapter (registry entries lapgyn4_actions_on_anatomy, lapgyn4_anatomical_structures and
lapgyn4_surgical_actions; download_group lapgyn4). lapgyn4_instrument_count shares the download but uses the generic
imagefolder adapter, not this module (its files are bare numbers without case ids).

Layout (verified 2026-10-11): LapGyn4_v1.2.zip extracts to <raw>/LapGyn4_v1.2/: Readme.txt, Actions_on_Anatomy/ (4 class
folders, 4,782 JPEGs, 640x360 with a few 640x512), Anatomical_Structures/ (5 folders, 2,728 JPEGs, 1080x1080),
Surgical_Actions/ (8 folders, 30,682 JPEGs, 1080x1080) and Instrument_Count/ (not read here). Every file of the three
subsets is named c_<case>_v_<video>_f_<frame>.jpg (210 Surgical_Actions files add '_<n>'). Readme.txt defines 'case: a
patient treatment case, i.e. an entire operation (may contain several videos)'. No two files are byte-identical.

Labels: the leaf folder name (the registry natives verbatim), via the generic imagefolder walk. There is no official
split, so every image is official 'train' (split_default) and no file is opened.

Groups (split.group_key case_id): the OPERATION, i.e. the case number from the file name (adapter_args.group_from),
qualified by the numbering namespace of its subset (adapter_args.case_namespace) and joined with visually verified
aliases (adapter_args.merge_cases). Evidence (2026-10-11; 32x32 thumbnail correlation of all 38,192 frames, every
listed pair confirmed by eye as frames of one scene):
  - Surgical_Actions and Anatomical_Structures share one case numbering: their only near-identical frame pairs carry
    the same number (103/103 corr 0.996, 106/106 0.994).
  - Actions_on_Anatomy numbers cases on its own. Its frames that reappear in Surgical_Actions carry other numbers (AoA
    210 = SA 211 corr 0.998, AoA 16 and 15 = SA 286, AoA 199 = SA 104, AoA 376 = SA 202, AoA 227 = SA 131), no
    same-numbered pair shares a scene, and its 39 numbers shared with Surgical_Actions are about what chance predicts
    (35: 67 Surgical_Actions numbers fall in AoA's range 3-410, which AoA fills at 213/408).
  - Inside Actions_on_Anatomy one operation can carry two numbers: consecutive numbers (10/11, 15/16, 80/81, 86/87,
    121/122, 129/130, 319/320) and a renumbered re-cut of cases ~200-300 as ~330-400 (200/331, 215/340, 222/341, 230/346,
    245/362, 246/363, 261/375, 283/392, 285/393, 294/396), with frames of one scene in both (best-frame corr 0.79-0.996,
    while two videos of ONE case reach a median of 0.61); 357/368 shows one suture site at two zoom levels (0.82).
The final holdout was audited: no held-out group has a training group with similar frames (AoA-AoA corr >= 0.75,
AoA centre crop vs SA/AS >= 0.83, SA/AS-SA/AS >= 0.90) other than generic look-alikes rejected by eye.
Undetected aliases can remain (clips of one operation from different time windows do not look alike), so MSV-ID numbers
on Actions_on_Anatomy may be optimistic. Group strings are '<namespace>:<case>' (the smallest member of a merged set).

Holdout (registry split.notes: choose validation cases per class and keep every class in both splits): a plain 8%
group hash leaves some (subset, class) cells without any held-out group and holds out over a third of others, because
a few long multi-class operations carry most images of some classes. The holdout set is computed over ALL case-named
subsets (adapter_args.holdout_subsets), so the three entries agree:
  1. take groups in hash order (sha1('<download_group>::<group>'), the ordering behind core's group-hash slice) until
     holdout_frac (default 0.08) of all groups are held out;
  2. while some (subset, class) cell has no held-out group, add the group that covers the most uncovered cells (ties:
     smaller summed share increase, then lower hash).
Both passes accept a group only if every cell it touches keeps a held-out image share <= holdout_max_share and at
least one training group.
The set and its parameters are written to <raw>/_derived/holdout_groups.json. It is recomputed (deterministically)
whenever every subset folder is present; that file is used only if a subset folder is missing.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

from data_engine.adapters.core import DEFAULT_HOLDOUT_FRAC, AdapterError, Context, walk_images
from data_engine.adapters.generic import imagefolder

ALGO_VERSION = 2
DEFAULT_NAMESPACE = "case"
KEY_RE = re.compile(r"^([a-z][a-z0-9_]*):(\d+)$")


def _sort_key(key: str) -> tuple[str, int]:
    m = KEY_RE.match(key)
    if not m:
        raise AdapterError(f"lapgyn4: bad case key {key!r} (expected '<namespace>:<case number>')")
    return m.group(1), int(m.group(2))


class Groups:
    """relpath -> operation group: '<namespace>:<case>' joined over adapter_args.merge_cases (union-find)."""

    def __init__(self, ctx: Context):
        self.ctx = ctx
        ns = ctx.args.get("case_namespace") or {}
        self.prefixes = sorted(((str(p).rstrip("/") + "/", str(n)) for p, n in ns.items()), key=lambda t: -len(t[0]))
        parent: dict[str, str] = {}

        def find(x: str) -> str:
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for members in ctx.args.get("merge_cases") or []:
            keys = [str(k) for k in members]
            for k in keys:
                _sort_key(k)
            roots = sorted({find(k) for k in keys}, key=_sort_key)
            for r in roots[1:]:
                parent[r] = roots[0]
        self.canon = {k: find(k) for k in parent}
        self.merged = sorted(parent, key=_sort_key)

    def raw_key(self, rel: str) -> str:
        ns = next((n for p, n in self.prefixes if rel.startswith(p)), DEFAULT_NAMESPACE)
        return f"{ns}:{self.ctx.group(rel)}"

    def key(self, rel: str) -> str:
        k = self.raw_key(rel)
        return self.canon.get(k, k)


def _cells(ctx: Context, groups: Groups, subsets: list[str]) -> dict[str, Counter]:
    """'<subset>/<class folder>' -> Counter(group -> images), from the folder listing only (no file is opened)."""
    cells: dict[str, Counter] = {}
    for sub in subsets:
        for rel_in in walk_images(ctx.raw / sub):
            parts = Path(rel_in).parent.parts
            if not parts:
                continue
            cells.setdefault(f"{sub}/{parts[-1]}", Counter())[groups.key(f"{sub}/{rel_in}")] += 1
    return cells


def select_holdout(ctx: Context, cells: dict[str, Counter], cap: float) -> tuple[set[str], list[str]]:
    """(held-out groups, groups added by the coverage pass). Pass 1 takes groups in hash order (sha1 of
    '<download_group>::<group>', the ordering behind core's group-hash slice) until holdout_frac of all groups are held
    out; pass 2 adds groups until every cell has a held-out group. Both passes accept a group only if every cell it
    touches keeps a held-out image share <= cap and at least one training group."""
    key = (ctx.entry.get("source") or {}).get("download_group") or ctx.entry["id"]
    rank = {c: hashlib.sha1(f"{key}::{c}".encode()).hexdigest() for cell in cells.values() for c in cell}
    totals = {k: sum(v.values()) for k, v in cells.items()}
    member = {c: [k for k, v in cells.items() if c in v] for c in rank}
    target = max(1, round(float(ctx.args.get("holdout_frac", DEFAULT_HOLDOUT_FRAC)) * len(rank)))

    def share(h: set[str], k: str) -> float:
        return sum(n for c, n in cells[k].items() if c in h) / totals[k]

    def allowed(h: set[str], c: str) -> bool:
        new = h | {c}
        return all(not all(x in new for x in cells[k]) and share(new, k) <= cap for k in member[c])

    hold: set[str] = set()
    for c in sorted(rank, key=rank.get):
        if len(hold) >= target:
            break
        if allowed(hold, c):
            hold.add(c)
    added: list[str] = []
    while True:
        uncovered = [k for k, v in cells.items() if not any(c in hold for c in v)]
        if not uncovered:
            break
        best = None
        for c in sorted({c for k in uncovered for c in cells[k]}, key=lambda c: rank[c]):
            if not allowed(hold, c):
                continue
            gain = sum(1 for k in uncovered if c in cells[k])
            inc = sum(share(hold | {c}, k) - share(hold, k) for k in member[c])
            cand = (-gain, round(inc, 9), rank[c], c)
            if best is None or cand < best:
                best = cand
        if best is None:
            break
        hold.add(best[3])
        added.append(best[3])
    return hold, added


def holdout_groups(ctx: Context, groups: Groups) -> set[str]:
    a = ctx.args
    subsets = list(a.get("holdout_subsets") or [])
    if not subsets:
        raise AdapterError("lapgyn4: adapter_args.holdout_subsets is required")
    params = {"algo": ALGO_VERSION, "subsets": subsets, "group_from": a.get("group_from"),
              "case_namespace": a.get("case_namespace") or {}, "merge_cases": a.get("merge_cases") or [],
              "holdout_frac": float(a.get("holdout_frac", DEFAULT_HOLDOUT_FRAC)),
              "holdout_max_share": float(a.get("holdout_max_share", 0.2)),
              "download_group": (ctx.entry.get("source") or {}).get("download_group")}
    path = ctx.raw / "_derived" / "holdout_groups.json"
    if all((ctx.raw / s).is_dir() for s in subsets):
        cells = _cells(ctx, groups, subsets)
        present = {c for v in cells.values() for c in v}
        unknown = [k for k in groups.merged if groups.canon[k] not in present]
        if unknown:
            raise AdapterError(f"lapgyn4: merge_cases names cases with no images: {unknown}")
        hold, added = select_holdout(ctx, cells, params["holdout_max_share"])
        uncovered = sorted(k for k, v in cells.items() if not any(c in hold for c in v))
        doc = {"params": params, "groups": sorted(hold, key=_sort_key), "added_for_coverage": added,
               "uncovered": uncovered, "n_groups": len(present),
               "holdout_share": {k: round(sum(n for c, n in v.items() if c in hold) / sum(v.values()), 4)
                                 for k, v in sorted(cells.items())}}
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(doc, indent=1))
        os.replace(tmp, path)
    else:
        if not path.exists():
            raise AdapterError(f"lapgyn4: a holdout subset folder is missing and {path} does not exist")
        doc = json.loads(path.read_text())
        if doc.get("params") != params:
            raise AdapterError(f"lapgyn4: {path} was computed with other parameters: {doc.get('params')}")
    ctx.stats["holdout_groups"] = len(doc["groups"])
    ctx.stats["holdout_groups_added_for_coverage"] = len(doc["added_for_coverage"])
    for k in doc["uncovered"]:
        ctx.stats[f"holdout_uncovered:{k}"] += 1
    return set(doc["groups"])


def iter_records(ctx: Context) -> Iterator[dict]:
    groups = Groups(ctx)
    hold = holdout_groups(ctx, groups)
    for rec in imagefolder(ctx):                    # no official split: nothing is skipped and no file is opened
        g = groups.key(rec["relpath"])
        if g != groups.raw_key(rec["relpath"]):
            ctx.stats["records_in_merged_group"] += 1
        rec["group"] = g
        rec["split"] = "holdout" if g in hold else "train"
        yield rec
