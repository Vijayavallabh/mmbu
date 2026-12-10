"""Unseen-source proxy MSV set for v9.1-lineage decisions (docs/strategy_update_2026-12-04.md section 3, row S5).

MSV-style items (held-out question bank v0 at full context, harness format, images stored as MMBU stores them) from
approved, built registry entries that no v9.1 model trained on, so that v9.1-lineage choices (soup, size, the A2 / A3 /
A5 triggers) are measured on sources the models have never seen. It decides v9.1-lineage questions only: an entry stops
being unseen once a later data round trains on it (per-row `proxy_rule` / `unseen_until` below).

Entries (`select`): ledger row approved; role train without training_hold, or role msv_ood; at least one MSV task type;
not in the v9.1 training list (V91_LIST, data_engine/msv/v91_entries.txt: the 410 entries of v9/verify_v9.json
per_dataset at v9.1, 836,312 rows as in sft/v91/FREEZE_MANIFEST.json, frozen because v9/datasets_v9x.txt gains every
later extension); no source shared with a v9.1 entry (the eval.msv source identity:
holdout namespace, download group, source-entry prefixes and mapped groups) and no tie to one through a link the identity
cannot follow (eval.msv UNFOLLOWED_LINKS); a verified compact cache. Every other entry outside v9.1 is listed with the
reason it is not used.

Records, per entry:
  - registry exclusions (build_shards.apply_exclusions) and records an adapter marks msv_ok false are left out;
  - every record is hash-checked (an entry with more than FULL_CHECK_MAX records: its drafted candidates, OVERSAMPLE x the
    quota) against every reference set (reference_hashes/*.npz with their set rules, dihedral rows and the candidate
    de-padded hashes) and against the v9.1 training index (raw hashes of every v9.1 training candidate: the plan v9x
    signatures that the MSV rounds use, read-only, for the 410 v9.1 entries only and refused unless their content is
    the one the v9.1 MSV round matched against, V91_INDEX_KEY); a hit drops the record's whole group (patient, case,
    video, plate), an unreadable image drops the record. Matched once per distinct image content (sibling entries
    share images);
  - holdout records of a role-train entry are also matched against the entry's own training images: a near-duplicate
    that crossed the group split drops its holdout group, so holdout rows stay unseen when the entry joins training;
  - selection: at most PER_DATASET Pass-1 items per entry, round robin over its MSV tasks and, within a task, over its
    classes (build_shards.class_key: a multi-label record is balanced on its rarest label), at most MAX_PER_GROUP items
    per group and task; within each class the holdout records come first, then the training-split records (each
    shuffled), so training records are used only where the holdout lacks records or groups;
  - items are rendered as data_engine.msv.build_msv renders them, except that a mask-grounded item outlines ONE class and
    answers its one label (organizer reply 2026-12-04: a mask-grounded item is judged as a single label);
  - Pass 2: META_PER_DATASET metadata items per entry, holdout records first, at most MAX_PER_GROUP per group.
Per row: `proxy_rule` holdout | train_split | msv_ood and `unseen_until` (PROXY_RULES); `v92_status` unseen |
source_seen | seen (V92_STATUS: data round v9.2 trains 20 of the entries, V92_ADDED); `msv_split` is 'ood'.

unseen_v92 (`--set unseen_v92`; user rule S3' of 2026-12-06): the successor set for v9.2-lineage decisions, built the
same way (same rules, bank, seed and single-concept masks) from the approved, built entries outside the frozen v9.2
training list (V92_TRAIN_LIST: the 427 entries with rows in sft/v92), with PER_DATASET_V92 Pass-1 items per entry and
each class of a task capped at its equal share of that quota (class_shares; at unseen_v91's cap the round robin kept the
classes balanced, at the raised cap the majority classes would otherwise fill the entries). Its records are matched against the reference sets, the v9.2 training candidates (V92_INDEX_KEY) and every rendered training
image of sft/v92 (frozen_index); verify and proof repeat both training checks on the stored images.
`proof` checks an installed set's filtered files against its lineage's training candidates and every rendered image of
its frozen training data (sft/v91 or sft/v92) and records the result in manifest.json; `drop` removes whole (dataset_id,
group) keys from a set's raw and filtered files (only under `eval.msv locked`; a proxy set, or an ordinary MSV set
directory such as new_v9_ext4: every raw / filtered pair of it, msv_set_files); `summarize` also records the sha256 of the
filtered files, the rows shared with other MSV sets and the disclosures (shared msv_ood rows, two-option items).

  uv run python -m data_engine.msv.build_proxy select [--json out.json]           # entries and reasons; reads no image
  uv run python -m data_engine.msv.build_proxy build --out <scratch dir> [--workers 4] [--datasets id ...]
  uv run python -m data_engine.msv.build_proxy verify --build <scratch dir>       # stored images vs the v9.1 index
  uv run python -m data_engine.msv.build_proxy install --build <scratch dir> [--wait S]   # takes the MSV root's lock
  uv run python -m eval.msv close --wait 600 --json <log>.json; uv run python -m eval.msv leaks   (EXTENSION_PROCEDURE 5b)
  uv run python -m data_engine.msv.build_proxy summarize [--wait S]                # manifest from the filtered files
  uv run python -m data_engine.msv.build_proxy proof [--wait S]       # filtered files vs candidates + frozen images
  uv run python -m eval.msv locked -- uv run python -m data_engine.msv.build_proxy drop --group <dataset_id> <group> \
      --reason <text> [--unpaired <file> ...]                                      # then close and leaks
Every subcommand takes --set unseen_v91 (default) | unseen_v92 (drop also an ordinary MSV set directory name, e.g. --set
new_v9_ext4; such a set's raw item files without a filtered copy, e.g. v1cu's items_hard.jsonl, must each be named with
--unpaired and lose the same rows); build, verify and proof take --cache-dir (FROZEN_CACHE).

`install` writes the set into the MSV root only while it holds the root's lock (eval.msv.root_lock, as `eval.msv
locked` does; never wrap it in `locked`): it copies the images, writes items.jsonl / metadata_items.jsonl and
manifest.json, and runs the reference filter (eval.msv.FILTER_TOOL, every reference file, <stem>_f2.jsonl), so that
scorers accept the set (eval.msv resolve reads only filtered files). `summarize` reads the filtered files through
eval.msv.read_items. No model is scored here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

W = Path("/home/prachh/work/mmbu")
V9 = W / "v9"
# The v9.1 training entries, frozen: v9/datasets_v9x.txt gains every later extension (extension 4 added 21 entries on
# 2026-12-05, the glaucoma, OCTA-500 and round-5 entries this proxy is made of), so it is no longer the v9.1 list.
V91_LIST = Path(__file__).resolve().with_name("v91_entries.txt")
V91_PLAN = V9 / "jobs" / "v9x.json"              # dedup plan: chunk sizes and candidate digests (read-only)
V91_SIGS = V9 / "sigs"                           # <entry>.<start:08d>.npz: raw hashes of every training candidate
V91_SIGNS = V9 / "trainsigns"                    # signs_<key>_<rows>.npy, read-only memory map when present
# Content of the v9.1 training index: sha1 prefix of the packed long hashes of the 410 entries' candidates, as the v9.1
# MSV round (extension 3) built it on 2026-12-02 (v9/trainsigns/signs_<key>_<rows>.npy). A later round that re-signs a
# v9.1 entry (other candidates under the same file names) changes it, and the build stops instead of matching against
# training images other than v9.1's.
V91_INDEX_KEY, V91_INDEX_ROWS = "9be4688047ceff999e18", 2_894_117
V91_VERIFY = V9 / "verify_v9.json"               # v9.1's until a later round's assemble step rewrites it
V91_FREEZE = W / "sft" / "v91" / "FREEZE_MANIFEST.json"
REFS_DIR = W / "reference_hashes"
REF_SIGNS_CACHE = W / "tmp" / "refsigns"         # shared reference sign matrix (as msv_round_v9.sh)
MSV_ROOT = Path("/home/prachh/work/mmbu/msv")    # written only by `install` / `summarize` under eval.msv.root_lock
SET_NAME = "unseen_v91"
PER_DATASET = 110        # the task's "~100 per dataset": at 100 the set held 2,416 Pass-1 items (< 2,500, S5), because
                         # hash hits emptied hygd_gon and the PCST entries and 3 per group caps ExoDisc and MiniVess rat
MAX_PER_GROUP = 3
META_PER_DATASET = 25
FULL_CHECK_MAX = 20_000
OVERSAMPLE = 3
MATCH_BLOCK_CELLS = 1_600_000_000                # candidates x index rows per float32 product in match_hits
SEED = "msv-proxy-v91"
MSV_KINDS = ("ungrounded_classification", "grounded_box", "grounded_mask", "detection")
PROXY_RULES = {
    "holdout": "the entry's holdout slice: never trained; once a later data round trains the entry, a seen-source row "
               "(its image stays held out)",
    "train_split": "an official training-split record: unseen only by v9.1-lineage models; it stops being unseen once a "
                   "later data round trains the entry",
    "msv_ood": "an evaluation-only entry (role msv_ood): never trained",
}
# The entries that data round v9.2 (v9 extension 4, V9-EXTEND-DONE 2026-12-05) adds to training, frozen as V91_LIST is
# (V92_LIST, the round's list of new entries, is only compared with it in the manifest). A v9.2-lineage model trained
# on their training splits: per row `v92_status` (V92_STATUS).
V92_ROUND = "v9.2 (v9 extension 4, 2026-12-05)"
V92_LIST = V9 / "datasets_ext4_new_v9.txt"
V92_ADDED = frozenset({
    "bass_2p_boutons", "bbbc005_cells", "bbbc005_focus", "bbbc005_stain", "brats_ped_subregion", "caco2_vs_staining",
    "caco2_vs_treatment", "chaksu_glaucoma", "freiburg_specular_gradability", "hygd_gon", "keh_glaucoma",
    "minivess_vessels_mouse", "minivess_vessels_rat", "mouse_embryo_hfu_seg", "octa500_artery_vein_faz",
    "octa500_disease", "papila_diagnosis", "pcst_contour_randomness", "pcst_eccentricity", "pcst_texture_scale",
    "v7labs_kermany_lungs"})
V92_STATUS = {
    "unseen": "v9.2 does not train the entry: unseen by v9.2-lineage models too (until a later round trains it)",
    "source_seen": "v9.2 trains the entry, and this row's image is a holdout record: a v9.2-lineage model has seen the "
                   "source, not the image",
    "seen": "v9.2 trains the entry on its training split, which holds this row's record: unseen by v9.1-lineage models "
            "only",
}
SE_P = (0.02, 0.05, 0.07, 0.10, 0.20, 0.30, 0.50)
REPO = Path(__file__).resolve().parents[2]
V91_FREEZE_DIR = W / "sft" / "v91"
# unseen_v92, the successor set for v9.2-lineage decisions (user rule S3' of 2026-12-06): built the same way from the
# approved, built entries that the frozen v9.2 training data (sft/v92) does not train on. V92_TRAIN_LIST is the frozen
# list of the 427 entries with rows in sft/v92 (FREEZE_MANIFEST.json data.rows_per_dataset; the four v9x entries without
# a training row, whose every group the reference dedup dropped, are not v9.2 training data). Its rows are matched
# against the v9.2 training candidates (the plan's signatures of those 427 entries, V92_INDEX_KEY) and against every
# rendered training image of sft/v92 itself (frozen_index).
V92_TRAIN_LIST = Path(__file__).resolve().with_name("v92_entries.txt")
V92_FREEZE_DIR = W / "sft" / "v92"
# Content of the v9.2 training-candidate index (the 427 entries' signatures in plan v9x, 2026-12-06): the 2,938,649 rows
# of the v9.2 MSV round's index (v9/trainsigns/signs_24be0757d759c3d77e5e_2938649.npy) minus the 11,614 candidates of the
# four entries without a training row.
V92_INDEX_KEY, V92_INDEX_ROWS = "4b14e8af50ca0634d4a2", 2_927_035
FROZEN_CACHE = W / "tmp" / "proxy_frozen"        # hashes of the frozen training images, candidate sign matrices
# unseen_v92's Pass-1 cap per entry. Its 12 entries (10 with records left after the reference dedup) hold 935 Pass-1 items
# at unseen_v91's 110 (its v92_status 'unseen' rows); 7 are limited by their groups (3 per group and task) below 300. At
# 450 with the class shares (class_shares) the set holds about 2,050 (2,053 simulated on the build's clean pools:
# 1,602 at 300, 1,915 at 400; without the shares 1,874 at 300, but garden_femoral_neck_ct, for one, Type IV 165 of 300).
PER_DATASET_V92 = 450


@dataclass(frozen=True)
class ProxySet:
    """One unseen-source proxy set: the lineage whose training data its rows avoid, and its Pass-1 / Pass-2 quotas."""
    name: str
    tag: str                 # 'v9.1' | 'v9.2'
    per_dataset: int
    meta_per_dataset: int
    purpose: str
    class_share: bool = False   # class_shares: each class takes at most its equal share of the per-dataset quota


SETS = {
    "unseen_v91": ProxySet(SET_NAME, "v9.1", PER_DATASET, META_PER_DATASET,
                           "unseen-source proxy for v9.1-lineage decisions (docs/strategy_update_2026-12-04.md, S5); no "
                           "model scored"),
    "unseen_v92": ProxySet("unseen_v92", "v9.2", PER_DATASET_V92, META_PER_DATASET,
                           "unseen-source proxy for v9.2-lineage decisions (docs/strategy_update_2026-12-04.md, rule S3' "
                           "of 2026-12-06: the successor of unseen_v91's v92_status 'unseen' rows, built the same way "
                           "before any v9.2 replicate is scored); no model scored", class_share=True),
}


def repo_rel(p: Path) -> str:
    """A repository file as its repository path (e.g. data_engine/msv/v91_entries.txt), not this checkout's."""
    try:
        return Path(p).resolve().relative_to(REPO).as_posix()
    except ValueError:
        return str(p)


# --- entries --------------------------------------------------------------------------------------------------------
def v91_entries(path: Path = V91_LIST) -> list[str]:
    return sorted({x.strip() for x in path.read_text().splitlines() if x.strip() and not x.startswith("#")})


def source_keys(i: str, entries: dict, src) -> set[str]:
    """The keys under which entry i's groups take their train / holdout side (eval.msv source identity)."""
    from eval.msv import core_key
    keys = {src.namespace.get(i, i), core_key(entries[i])} | set(src.prefixed.get(i, ()))
    for kind, key, _ in (src.mapped.get(i) or {}).values():
        keys.add(src.namespace.get(key, key) if kind == "entry" else key)
    return keys


def training_entries(ps: ProxySet) -> list[str]:
    """The frozen training list of the set's lineage (v9.1: V91_LIST; v9.2: V92_TRAIN_LIST)."""
    return v91_entries() if ps.tag == "v9.1" else v91_entries(V92_TRAIN_LIST)


def select_entries(entries: dict, ledger: dict, v91: list[str], state, src=None,
                   label: str = "v9.1") -> tuple[list[str], dict]:
    """(entries to use, {entry: reason} for every other entry outside the training list `v91` of lineage `label`).
    state(entry id) -> compact cache state."""
    if src is None:
        from eval.msv import load_sources
        src = load_sources()
    v91 = set(v91)
    owners = defaultdict(set)
    for d in sorted(v91 & set(entries)):
        for k in source_keys(d, entries, src):
            owners[k].add(d)
    use, why = [], {}
    for i in sorted(set(entries) - v91):
        e = entries[i]
        role, status = e.get("role", "train"), (ledger.get(i) or {}).get("status") or "missing"
        shared = sorted({d for k in source_keys(i, entries, src) for d in owners.get(k, ())})
        linked = sorted(set(src.unfollowed.get(i) or {}) & v91)
        if status != "approved":
            why[i] = f"ledger {status}"
        elif role not in ("train", "msv_ood"):
            why[i] = f"role {role}"
        elif e.get("training_hold"):
            why[i] = f"training_hold since {(e['training_hold'] or {}).get('since')}"
        elif not any(t["type"] in MSV_KINDS for t in e.get("tasks") or []):
            why[i] = "no MSV task type"
        elif shared:
            why[i] = (f"shares its source with {label} entries ({', '.join(shared[:4])}"
                      f"{', ...' if len(shared) > 4 else ''})")
        elif linked:
            why[i] = f"tied to {label} entries by a link the identity cannot follow ({', '.join(linked[:4])})"
        else:
            st = state(i)
            if st.startswith("verified"):
                use.append(i)
            else:
                why[i] = f"compact cache {st.split(' (')[0]}"
    return use, why


def cache_states():
    from data_engine.compact import cache_state
    from data_engine.download import raw_dir
    from data_engine.registry.ledger import load_entries
    entries = load_entries()
    return lambda i: cache_state(entries[i], raw_dir(entries[i], W / "raw"))


# --- selection ------------------------------------------------------------------------------------------------------
def proxy_rule(entry: dict, rec: dict) -> str:
    if entry.get("role") == "msv_ood":
        return "msv_ood"
    return "holdout" if rec["split"] == "holdout" else "train_split"


def seen_by_text(lineage: str) -> str:
    """Who has not seen a training-split row of a selected entry (the set's lineage and the earlier ones)."""
    return ("unseen by v9.1-lineage models only" if lineage == "v9.1"
            else "unseen by v9.1- and v9.2-lineage models: neither trains the entry")


def unseen_until(entry: dict, rule: str, lineage: str = "v9.1") -> str:
    if rule == "msv_ood":
        return "never trained (role msv_ood)"
    i = entry["id"]
    if lineage != "v9.1":
        if rule == "holdout":
            return f"source seen once a later data round trains {i}; the image stays held out"
        return f"stops being unseen once a later data round trains {i} ({seen_by_text(lineage)})"
    if i in V92_ADDED:
        if rule == "holdout":
            return f"source seen from {V92_ROUND} on, which trains {i}; the image stays held out"
        return f"seen by {V92_ROUND}, which trains {i} on its training split (unseen by v9.1-lineage models only)"
    if rule == "holdout":
        return f"source seen once a later data round trains {i}; the image stays held out"
    return f"stops being unseen once a later data round trains {i} (unseen by v9.1-lineage models only)"


def v92_status(entry: dict, rule: str) -> str:
    if entry["id"] not in V92_ADDED or rule == "msv_ood":
        return "unseen"
    return "source_seen" if rule == "holdout" else "seen"


def holdout_first(pool: list[dict], rng: random.Random) -> list[dict]:
    hold = [r for r in pool if r["split"] == "holdout"]
    rest = [r for r in pool if r["split"] != "holdout"]
    rng.shuffle(hold)
    rng.shuffle(rest)
    return hold + rest


def task_cells(entry: dict, recs: list[dict], rng: random.Random) -> dict:
    """{task kind: {class: records, holdout first}} for the entry's MSV tasks (registry order)."""
    from data_engine.build_shards import class_key, eligible, task_labels
    out = {}
    for t in entry["tasks"]:
        kind = t["type"]
        if kind not in MSV_KINDS or kind in out:
            continue
        el = [r for r in recs if eligible(r, kind)]
        freq = Counter(lab for r in el for lab in task_labels(r, kind))
        by = defaultdict(list)
        for r in el:
            by[class_key(r, kind, freq)].append(r)
        out[kind] = {c: holdout_first(by[c], rng) for c in sorted(by)}
    return out


def draft(cells: dict, max_per_group: int, limit: int | None = None,
          class_cap: dict | None = None) -> list[tuple[str, str, dict]]:
    """(task, class, record) picks: round robin over tasks and, within a task, over its classes; each class gives its next
    record whose group has fewer than max_per_group picks in that task. All available picks when limit is None.
    class_cap {task: n}: a class of that task stops after n picks (class_shares)."""
    st = {}
    for kind, by in cells.items():
        classes = [c for c in by if by[c]]
        if classes:
            st[kind] = {"classes": classes, "next": 0, "pos": Counter(), "used": Counter(), "taken": Counter()}
    picks, tasks = [], list(st)
    while tasks and (limit is None or len(picks) < limit):
        alive = []
        for kind in tasks:
            if limit is not None and len(picks) >= limit:
                break
            s = st[kind]
            while s["classes"]:
                j = s["next"] % len(s["classes"])
                c = s["classes"][j]
                pool, i = cells[kind][c], s["pos"][c]
                if class_cap is not None and s["taken"][c] >= class_cap.get(kind, len(pool)):
                    i = len(pool)                                   # the class has its share: exhausted for the draft
                while i < len(pool) and s["used"][pool[i]["group"]] >= max_per_group:
                    i += 1
                if i < len(pool):
                    picks.append((kind, c, pool[i]))
                    s["taken"][c] += 1
                    s["pos"][c] = i + 1
                    s["used"][pool[i]["group"]] += 1
                    s["next"] = j + 1
                    alive.append(kind)
                    break
                del s["classes"][j]                     # exhausted in this task; the next class moved into slot j
                s["next"] = j
        tasks = [k for k in alive if st[k]["classes"]]
    return picks


def class_shares(cells: dict, per_dataset: int) -> dict:
    """{task: ceil(per_dataset / (tasks x classes of the task))}: the equal share of an entry's Pass-1 quota that one class
    of one task may take, so that a raised per-dataset cap (unseen_v92) does not fill an entry with its majority class;
    classes with fewer available picks keep all of them."""
    tasks = [k for k, by in cells.items() if any(by.values())]
    return {k: -(-per_dataset // (len(tasks) * sum(1 for v in cells[k].values() if v))) for k in tasks}


def meta_pick(recs: list[dict], rng: random.Random, n: int, max_per_group: int) -> list[dict]:
    used, out = Counter(), []
    for r in holdout_first(list(recs), rng):
        if len(out) >= n:
            break
        if used[r["group"]] < max_per_group:
            out.append(r)
            used[r["group"]] += 1
    return out


# --- rendering (data_engine.msv.build_msv, single-concept masks) ----------------------------------------------------
def _store(img, out_dir: Path, key: str, rng: random.Random) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{key}.jpg"
    img.convert("RGB").save(path, format="JPEG", quality=rng.randint(70, 95))
    return str(path)


def render_item(entry: dict, rec: dict, kind: str, cls: str, bank: dict, rng: random.Random, img_dir: Path,
                stats: Counter) -> dict | None:
    """One Pass-1 item as build_msv.build_dataset_items renders it; a mask item outlines the one class `cls`."""
    from data_engine.harness_view import ViewConfig, storage_resize
    from data_engine.msv.build_msv import TASK_STRINGS, label_set, label_variants
    from data_engine.overlay import draw_boxes, draw_mask, sample_box_style, sample_mask_style
    from data_engine.render import _region_mask, _resize_mask, load_image
    ctx = entry["question"]["context"].rstrip(". ") + "."
    img = load_image(rec["image"])
    raw_size = img.size
    img, sboxes = storage_resize(img, [tuple(b) for b in rec.get("boxes") or []], ViewConfig(native_prob=0.0), rng)
    key = hashlib.sha1(f"{entry['id']}|{rec['relpath']}|{kind}".encode()).hexdigest()[:16]
    item = {"id": f"{entry['id']}-{key}", "dataset_id": entry["id"], "group": rec["group"], "msv_split": "ood",
            "task": f"{TASK_STRINGS[kind]} | {entry['id']}"}
    if kind == "detection":
        target = cls if cls in rec["box_labels"] else sorted(set(rec["box_labels"]))[0]
        item["gt_boxes"] = [[int(round(v)) for v in b] for b, lab in zip(sboxes, rec["box_labels"]) if lab == target]
        q = rng.choice(bank["detection"]).format(context=ctx, target=label_variants(entry, target)[0])
        item.update(answer="", options=[])
    else:
        opt = entry["question"]["options_name"]
        if kind == "ungrounded_classification":
            answers = [label_variants(entry, rec["labels"][0])[0]]
            q = rng.choice(bank["classification"]).format(context=ctx, opt=opt)
        elif kind == "grounded_box":
            want = [j for j, lab in enumerate(rec["box_labels"]) if lab == cls]
            i = rng.choice(want) if want else rng.randrange(len(sboxes))
            img = draw_boxes(img, [sboxes[i]], sample_box_style(rng))
            answers = [label_variants(entry, rec["box_labels"][i])[0]]
            q = rng.choice(bank["grounded"]).format(context=ctx, opt=opt, region=rng.choice(bank["region_phrases_box"]))
        else:
            present = sorted(set(rec.get("mask_labels") or [s["label"] for s in rec.get("segments") or []]))
            one = cls if cls in present else rng.choice(present)
            mask = _resize_mask(_region_mask(rec, {one}, raw_size), img.size)
            if not mask.any():
                stats["skip:empty_mask"] += 1
                return None
            img = draw_mask(img, mask, sample_mask_style(rng))
            answers = [label_variants(entry, one)[0]]
            q = rng.choice(bank["grounded"]).format(context=ctx, opt=opt, region=rng.choice(bank["region_phrases_mask"]))
        synonyms = sorted({s for a in answers for s in label_variants(entry, a)[1]})
        item.update(answer=", ".join(answers), synonyms=synonyms, options=label_set(entry, answers, rng))
    item.update(question=q, image=_store(img, img_dir, key, rng))
    return item


def render_meta(entry: dict, rec: dict, bank: dict, rng: random.Random, img_dir: Path) -> dict | None:
    from data_engine.harness_view import ViewConfig, storage_resize
    from data_engine.msv.build_msv import META_FIELDS
    from data_engine.render import load_image
    meta = dict(entry["metadata"])
    m = dict(meta)
    m.update((meta.get("per_class_overrides") or {}).get((rec.get("labels") or [None])[0], {}))
    gt = {f: (", ".join(m[f]) if isinstance(m.get(f), list) else m.get(f)) for f in META_FIELDS if m.get(f)}
    if not gt:
        return None
    key = hashlib.sha1(f"{entry['id']}|{rec['relpath']}|meta".encode()).hexdigest()[:16]
    img, _ = storage_resize(load_image(rec["image"]), [], ViewConfig(native_prob=0.0), rng)
    return {"id": f"{entry['id']}-{key}-meta", "dataset_id": entry["id"], "group": rec["group"],
            "image": _store(img, img_dir, key + "_m", rng),
            "question": rng.choice(bank["metadata"]).format(fields=", ".join(sorted(gt))), "metadata_gt": gt}


def assemble(entry: dict, clean: list[dict], bank: dict, out_dir: Path, per_dataset: int = PER_DATASET,
             max_per_group: int = MAX_PER_GROUP, meta_n: int = META_PER_DATASET,
             lineage: str = "v9.1", class_share: bool = False) -> tuple[list, list, Counter]:
    """Pass-1 and Pass-2 items of one entry from its hash-clean records (class_share: class_shares caps each class)."""
    stats = Counter()
    sel_rng, rng = random.Random(f"{SEED}:{entry['id']}:select"), random.Random(f"{SEED}:{entry['id']}:render")
    img_dir = out_dir / "images" / entry["id"]
    items = []
    cells = task_cells(entry, clean, sel_rng)
    shares = class_shares(cells, per_dataset) if class_share else None
    for kind, n in (shares or {}).items():
        stats[f"class_share:{kind}"] = n
    for kind, cls, _ in draft(cells, max_per_group):                     # eligible picks per class (group cap only)
        stats[f"eligible:{kind}:{cls}"] += 1
    for kind, cls, rec in draft(cells, max_per_group, None, shares):
        if len(items) >= per_dataset:
            break
        it = render_item(entry, rec, kind, cls, bank, rng, img_dir, stats)
        if it is None:
            continue
        rule = proxy_rule(entry, rec)
        it.update(proxy_rule=rule, unseen_until=unseen_until(entry, rule, lineage), v92_status=v92_status(entry, rule))
        items.append(it)
        stats[f"items:{kind}"] += 1
        stats[f"rule:{rule}"] += 1
        stats[f"class:{kind}:{cls}"] += 1
    meta = []
    for rec in meta_pick(clean, sel_rng, meta_n, max_per_group):
        m = render_meta(entry, rec, bank, rng, img_dir)
        if m is not None:
            rule = proxy_rule(entry, rec)
            m.update(proxy_rule=rule, unseen_until=unseen_until(entry, rule, lineage),
                     v92_status=v92_status(entry, rule))
            meta.append(m)
            stats[f"meta_rule:{rule}"] += 1
    return items, meta, stats


# --- hashes and the two indexes -------------------------------------------------------------------------------------
def _hash_file(path: str) -> tuple:
    """(path, sha1 of the bytes, data_engine.decontam.index._hash_one tuple) or (path, None, None) if unreadable."""
    from data_engine.decontam.index import _hash_one, open_image
    try:
        sha = hashlib.sha1(Path(path).read_bytes()).hexdigest()
    except OSError:
        return path, None, None
    h = _hash_one((open_image, path))
    return path, (sha if h is not None else None), h


def _enc(h) -> list | None:
    if h is None:
        return None
    return [int(h[1]), int(h[2]), bytes(np.asarray(h[3], np.uint8)).hex(),
            [[str(v[0]), int(v[1]), int(v[2]), bytes(np.asarray(v[3], np.uint8)).hex()] for v in (h[4] or [])]]


def _dec(e) -> tuple | None:
    if e is None:
        return None
    lh = lambda s: np.frombuffer(bytes.fromhex(s), np.uint8)       # noqa: E731
    return ("raw", np.uint64(e[0]), np.uint64(e[1]), lh(e[2]), [(v[0], np.uint64(v[1]), np.uint64(v[2]), lh(v[3]))
                                                                 for v in e[3]])


def hash_paths(paths: list[str], workers: int) -> dict:
    """{path: (sha1, hash tuple)} (sha1 None for an unreadable image)."""
    from concurrent.futures import ProcessPoolExecutor
    from data_engine.msv import build_proxy as bp       # importable by the workers also when run as __main__
    out = {}
    if workers > 1 and len(paths) > 64:
        with ProcessPoolExecutor(workers) as ex:
            for p, sha, h in ex.map(bp._hash_file, paths, chunksize=32):
                out[p] = (sha, h)
    else:
        for p in paths:
            _, sha, h = _hash_file(p)
            out[p] = (sha, h)
    return out


def v91_training_index():
    """RefIndex of the raw hashes of every v9.1 training candidate (ref_set 'train_v9'), as v9/msv_v9.py builds it; its
    sign matrix is the read-only memory map in V91_SIGNS when one exists for the same content, else private."""
    return candidate_index(v91_entries(), (V91_INDEX_KEY, V91_INDEX_ROWS), "v9.1")


def candidate_index(want: list[str], expect: tuple[str, int], tag: str, signs_dir: Path | None = None):
    """RefIndex of the raw hashes of every training candidate of the entries `want` (plan V91_PLAN's signatures),
    refused unless its content is `expect` (sha1 prefix of the packed long hashes, rows). Sign matrix: the read-only map
    in V91_SIGNS for the same content, else a shared map in signs_dir (shared_signs), else private."""
    from data_engine.decontam.index import RefIndex, _signs, shared_signs
    plan = json.loads(V91_PLAN.read_text())
    lack = sorted(set(want) - set(plan["datasets"]))
    if lack:
        raise SystemExit(f"plan {V91_PLAN} lacks {lack}")
    ph, dh, lh, owner, unread = [], [], [], [], 0
    for k, ds in enumerate(want):
        info = plan["datasets"][ds]
        for a in range(0, info["n"], plan["chunk"]):
            f = V91_SIGS / f"{ds}.{a:08d}.npz"
            with np.load(f, allow_pickle=False) as z:
                if str(z["ds_digest"]) != info["digest"]:
                    raise SystemExit(f"{f}: signatures of other training candidates than plan {V91_PLAN.name}")
                ok = z["ok"]
                unread += int((~ok).sum())
                ph.append(z["ph"][ok])
                dh.append(z["dh"][ok])
                lh.append(z["lh"][ok])
                owner.append(np.full(int(ok.sum()), k, np.int32))
    packed = np.ascontiguousarray(np.concatenate(lh), dtype=np.uint8)
    n = len(packed)
    key = hashlib.sha1(packed.tobytes()).hexdigest()[:20]
    if (key, n) != tuple(expect):
        raise SystemExit(f"{tag} training index: content {key} ({n:,} rows), not {tag}'s {expect[0]} "
                         f"({expect[1]:,}): a later round re-signed a {tag} entry; nothing matched")
    idx = RefIndex(np.concatenate(ph), np.concatenate(dh), packed, np.full(n, "train_v9"),
                   np.concatenate(owner).astype(str), np.full(n, "raw"))   # ref_id: the entry's index in `want`
    cached = V91_SIGNS / f"signs_{key}_{n}.npy"
    if cached.exists():
        idx._signs, where = np.load(cached, mmap_mode="r"), str(cached)
    elif signs_dir is not None:
        idx._signs, where = shared_signs(packed, signs_dir), str(Path(signs_dir) / f"signs_{key}_{n}.npy")
    else:
        idx._signs, where = _signs(packed), "private"
    return idx, {"rows": n, "entries": len(want), "unreadable_candidates": unread, "plan": str(V91_PLAN),
                 "signs": where, "content_key": key}


class _Serial:
    """In-process stand-in for a process pool (small inputs, tests)."""
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    @staticmethod
    def map(fn, xs, chunksize=1):
        return map(fn, xs)


def _raw_hash(path: str) -> tuple | None:
    """(phash, dhash, packed long hash) of an image's raw variant, None when unreadable."""
    from data_engine.decontam.index import _hash_one, open_image
    h = _hash_one((open_image, path))
    return None if h is None else (int(h[1]), int(h[2]), np.asarray(h[3], np.uint8))


def frozen_images(freeze_dir: Path) -> tuple[list[str], dict]:
    """Every training image of a frozen SFT set (<freeze_dir>/full.jsonl 'images'), refused unless full.jsonl is the
    frozen file (FREEZE_MANIFEST.json verify 'frozen_full.jsonl_sha256')."""
    man = json.loads((freeze_dir / "FREEZE_MANIFEST.json").read_text())
    want = (man.get("verify") or {}).get("frozen_full.jsonl_sha256")
    full = freeze_dir / "full.jsonl"
    got = _sha256(full)
    if not want or got != want:
        raise SystemExit(f"{full}: sha256 {got}, not the frozen {want}: nothing matched")
    paths = set()
    with open(full) as f:
        for line in f:
            if line.strip():
                paths.update(json.loads(line).get("images") or [])
    return sorted(paths), {"dir": str(freeze_dir), "rows": man.get("rows"), "full_sha256": got}


def frozen_index(freeze_dir: Path, cache_dir: Path = FROZEN_CACHE, workers: int = 16):
    """RefIndex of the raw hashes of every rendered training image of a frozen SFT set (ref_set 'train_frozen', ref_id:
    the image's entry directory), the images a model of that lineage was trained on. Hashes are cached in cache_dir,
    keyed by the frozen full.jsonl and the image count."""
    from data_engine.decontam.index import RefIndex
    paths, info = frozen_images(freeze_dir)
    cache = Path(cache_dir) / f"frozen_{freeze_dir.name}_{info['full_sha256'][:16]}_{len(paths)}.npz"
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as z:
            if z["paths"].tolist() != paths:
                raise SystemExit(f"{cache}: other images than {freeze_dir}/full.jsonl")
            ok, ph, dh, lh = z["ok"], z["ph"], z["dh"], z["lh"]
    else:
        from concurrent.futures import ProcessPoolExecutor
        from data_engine.msv import build_proxy as bp
        n = len(paths)
        ok, ph, dh = np.zeros(n, bool), np.zeros(n, np.uint64), np.zeros(n, np.uint64)
        lh = np.zeros((n, 128), np.uint8)
        t0 = time.time()
        with ProcessPoolExecutor(workers) if workers > 1 and n > 64 else _Serial() as ex:
            for i, h in enumerate(ex.map(bp._raw_hash, paths, chunksize=512)):
                if h is not None:
                    ph[i], dh[i], lh[i], ok[i] = h[0], h[1], h[2], True
                if i % 100_000 == 0:
                    print(json.dumps({"stage": "frozen_hash", "dir": str(freeze_dir), "done": i, "of": n,
                                      "s": round(time.time() - t0)}), flush=True)
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(cache.stem + f".{os.getpid()}.tmp.npz")
        np.savez(tmp, paths=np.array(paths), ok=ok, ph=ph, dh=dh, lh=lh)
        os.replace(tmp, cache)
    owner = np.array([Path(p).parent.name for p in paths])
    k = int(ok.sum())
    idx = RefIndex(ph[ok], dh[ok], lh[ok], np.full(k, "train_frozen"), owner[ok], np.full(k, "raw"))
    return idx, {**info, "images": len(paths), "unreadable": len(paths) - k, "cache": str(cache)}


def training_indexes(ps: ProxySet, cache_dir: Path = FROZEN_CACHE, workers: int = 16, frozen: bool | None = None):
    """[(name, RefIndex, info)] the set's rows must not match: v9.1, the v9.1 training candidates (V91_INDEX_KEY; with
    frozen=True also every rendered image of sft/v91); v9.2, the v9.2 training candidates (V92_INDEX_KEY) and every
    rendered training image of sft/v92."""
    if ps.tag == "v9.1":
        out = [("v91_training", *v91_training_index())]
        if frozen:
            out.append(("v91_frozen", *frozen_index(V91_FREEZE_DIR, cache_dir, workers)))
        return out
    out = [("v92_training", *candidate_index(v91_entries(V92_TRAIN_LIST), (V92_INDEX_KEY, V92_INDEX_ROWS), "v9.2"))]
    if frozen is not False:
        out.append(("v92_frozen", *frozen_index(V92_FREEZE_DIR, cache_dir, workers)))
    return out


def reference_index():
    from data_engine.build_shards import required_reference_sets
    from data_engine.decontam.index import RefIndex
    refs = sorted(REFS_DIR.glob("*.npz"))
    missing = sorted(required_reference_sets() - {p.stem for p in refs})
    if missing:
        raise SystemExit(f"reference hashes missing for {missing} (docs/compliance.md section 4)")
    os.environ.setdefault("MMBU_REF_SIGNS_CACHE", str(REF_SIGNS_CACHE))
    idx = RefIndex.load(refs)
    idx.signs_matrix()
    return idx, {"files": [p.name for p in refs], "rows": len(idx),
                 "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in refs}}


def index_key(ps: ProxySet | None = None) -> str:
    """Content key of the reference files and of the lineage's training indexes (cached matches stay valid while it
    holds; a candidate index is checked against its pinned content key whenever it is built, so later rounds' plan and
    signature files of other entries leave the key unchanged)."""
    h = hashlib.sha1()
    for p in sorted(REFS_DIR.glob("*.npz")):
        st = p.stat()
        h.update(f"{p.name}\t{st.st_size}\t{st.st_mtime_ns}\n".encode())
    if ps is None or ps.tag == "v9.1":
        h.update(f"v91\t{_sha256(V91_LIST)}\t{V91_INDEX_KEY}\t{V91_INDEX_ROWS}\n".encode())
    else:
        man = json.loads((V92_FREEZE_DIR / "FREEZE_MANIFEST.json").read_text())
        h.update(f"v92\t{_sha256(V92_TRAIN_LIST)}\t{V92_INDEX_KEY}\t{V92_INDEX_ROWS}\t"
                 f"{(man.get('verify') or {}).get('frozen_full.jsonl_sha256')}\n".encode())
    return h.hexdigest()


def rule_text(entry: dict, st: Counter, lineage: str = "v9.1") -> str:
    """How the entry's Pass-1 rows were drawn (manifest 'rule')."""
    partial = "" if st.get("checked", 0) >= st.get("usable_records", 0) else (
        f"; hash-checked: the {st['checked']} drafted candidates of {st['usable_records']} records (above "
        f"{FULL_CHECK_MAX:,}), so the own-training check of holdout rows saw those candidates only")
    if entry.get("role") == "msv_ood":
        return f"role msv_ood (evaluation-only entry): every record, holdout slice first{partial}"
    hold, train = st.get("rule:holdout", 0), st.get("rule:train_split", 0)
    if not st.get("split:holdout"):
        text = f"no holdout slice: training-split records only ({train} rows, {seen_by_text(lineage)})"
    elif not train:
        text = f"holdout slice only ({hold} rows)"
    else:
        text = (f"holdout slice first ({hold} rows), then training-split records where the holdout lacked records or "
                f"groups ({train} rows, {seen_by_text(lineage)})")
    return text + partial


def match_hits(index, hashes: list) -> list[bool]:
    """hit per hash tuple (Deduper.hits: raw hashes on the index's set rules, de-padded hashes on the candidate rule).
    Larger matrix products than the library default (MATCH_BLOCK_CELLS): the same exact comparisons, ~20% faster on
    the 2.9M-row indexes; about 8 GB of working memory."""
    import data_engine.decontam.index as dindex
    saved, dindex.BLOCK_CELLS = dindex.BLOCK_CELLS, max(dindex.BLOCK_CELLS, MATCH_BLOCK_CELLS)
    try:
        hit = dindex.Deduper(index).hits([{}] * len(hashes), hashes)
    finally:
        dindex.BLOCK_CELLS = saved
    return [i in hit for i in range(len(hashes))]


# --- build ----------------------------------------------------------------------------------------------------------
def _load_records(entry: dict, work: Path, stats: Counter) -> list[dict]:
    from data_engine.adapters.core import iter_dataset
    from data_engine.build_shards import apply_exclusions
    from data_engine.download import raw_dir
    recs = list(iter_dataset(entry, raw_dir(entry, W / "raw"), work, stats))
    recs = apply_exclusions(entry, recs, stats)
    ok = [r for r in recs if r.get("msv_ok", True)]
    stats["msv_ok_excluded"] += len(recs) - len(ok)
    return ok


def check_set(entry: dict, recs: list[dict], per_dataset: int = PER_DATASET,
              meta_n: int = META_PER_DATASET) -> list[dict]:
    """Every record, or for an entry above FULL_CHECK_MAX records its drafted candidates (OVERSAMPLE x the quotas)."""
    if len(recs) <= FULL_CHECK_MAX:
        return recs
    rng = random.Random(f"{SEED}:{entry['id']}:oversample")
    picked = {id(r): r for _, _, r in draft(task_cells(entry, recs, rng), MAX_PER_GROUP * OVERSAMPLE,
                                            per_dataset * OVERSAMPLE)}
    picked.update({id(r): r for r in meta_pick(recs, rng, meta_n * OVERSAMPLE, MAX_PER_GROUP * OVERSAMPLE)})
    return [r for r in recs if id(r) in picked]


def clean_records(entry: dict, recs: list[dict], hashed: dict, hits: dict, stats: Counter,
                  tag: str = "v91") -> list[dict]:
    """Drop unreadable records, every group with a reference or training hit, and (role train) every holdout group
    with a near-duplicate among the entry's own training images. hits: sha1 -> (reference hit, hit on any of the
    lineage's training indexes, ...per-index hits)."""
    from data_engine.decontam.index import RefIndex
    bad, readable = set(), []
    for r in recs:
        sha, _ = hashed[r["image"]]
        if sha is None:
            stats["unreadable"] += 1
            continue
        readable.append(r)
        ref_hit, tr_hit = hits[sha][:2]
        stats["ref_hit_images"] += ref_hit
        stats[f"{tag}_train_hit_images"] += tr_hit
        if ref_hit or tr_hit:
            bad.add(r["group"])
    stats[f"groups_dropped_ref_or_{tag}"] = len(bad)
    keep = [r for r in readable if r["group"] not in bad]
    if entry.get("role") != "msv_ood":
        train = [r for r in readable if r["split"] == "train"]       # every training image of the entry
        hold = [r for r in keep if r["split"] == "holdout"]
        if train and hold:
            idx = RefIndex.from_rows([("train", r["relpath"], "raw", *hashed[r["image"]][1][1:4]) for r in train])
            hit = match_hits(idx, [hashed[r["image"]][1] for r in hold])
            near = {r["group"] for r, h in zip(hold, hit) if h}
            stats["holdout_groups_dropped_own_training_copy"] = len(near)
            keep = [r for r in keep if not (r["split"] == "holdout" and r["group"] in near)]
    stats["clean_records"] = len(keep)
    return keep


def build(out: Path, datasets: list[str] | None, workers: int, ps: ProxySet | None = None,
          cache_dir: Path = FROZEN_CACHE) -> int:
    from data_engine.msv.build_msv import BANK
    from data_engine.registry.ledger import load_entries, load_ledger
    ps = ps or SETS[SET_NAME]
    tag = ps.tag.replace(".", "")
    entries, ledger = load_entries(), load_ledger()
    use, why = select_entries(entries, ledger, training_entries(ps), cache_states(), label=ps.tag)
    if datasets:
        unknown = sorted(set(datasets) - set(use))
        if unknown:
            raise SystemExit(f"not selectable: {unknown} ({[why.get(d, ps.tag + ' entry') for d in unknown]})")
        use = [d for d in use if d in set(datasets)]
    bank = yaml.safe_load(BANK.read_text())
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    t0, started = time.time(), time.strftime("%Y-%m-%dT%H:%M:%S%z")
    plan, recs_of, stats_of = {}, {}, {}
    for ds in use:                                                 # 1. records and the images to check
        st = Counter()                                             # 'records', 'split:*': the adapter's counts
        recs = _load_records(entries[ds], work / "adapter" / ds, st)
        chk = check_set(entries[ds], recs, ps.per_dataset, ps.meta_per_dataset)
        st["usable_records"], st["checked"] = len(recs), len(chk)
        recs_of[ds], stats_of[ds], plan[ds] = chk, st, sorted({r["image"] for r in chk})
    hashed = {}
    for ds in use:                                                 # 2. hashes (cached per entry; missing ones added)
        f = work / f"hash_{ds}.json"
        got = {p: (v[0], _dec(v[1])) for p, v in json.loads(f.read_text()).items()} if f.exists() else {}
        missing = [p for p in plan[ds] if p not in got]
        if missing:
            got.update(hash_paths(missing, workers))
            f.write_text(json.dumps({p: [v[0], _enc(v[1])] for p, v in got.items()}))
        hashed.update(got)
        print(json.dumps({"stage": "hash", "dataset": ds, "images": len(got), "s": round(time.time() - t0)}), flush=True)
    key = index_key(ps)                                            # cached matches are valid for these indexes only
    info_file = work / "index_info.json"
    info = json.loads(info_file.read_text()) if info_file.exists() else {}
    if info and info.get("key") != key:
        raise SystemExit(f"{work}: matches were made against other reference / training files; use a new --out")
    memo = {}
    for f in sorted(work.glob("match_*.json")):
        memo.update({k: tuple(v) for k, v in json.loads(f.read_text()).items()})
    todo = sorted({hashed[p][0] for ds in use for p in plan[ds]} - {None} - set(memo))
    if todo:                                                       # 3. match distinct contents (cached per entry)
        ref_idx, ref_info = reference_index()
        trs = training_indexes(ps, cache_dir, workers)
        info = {"key": key, "reference_index": ref_info, **{f"{n}_index": i for n, _, i in trs}}
        info_file.write_text(json.dumps(info, indent=1) + "\n")
        print(json.dumps({"stage": "indexes", "references": ref_info["rows"], **{n: len(x) for n, x, _ in trs},
                          "to_match": len(todo), "s": round(time.time() - t0)}), flush=True)
        by_sha = {}
        for p, (sha, h) in hashed.items():
            if sha is not None:
                by_sha.setdefault(sha, h)
        for ds in use:
            mine = sorted({hashed[p][0] for p in plan[ds]} - {None} - set(memo))
            res = {}
            for s in range(0, len(mine), 2048):
                part = mine[s:s + 2048]
                hs = [by_sha[k] for k in part]
                rh, ths = match_hits(ref_idx, hs), [match_hits(x, hs) for _, x, _ in trs]
                res.update({k: (bool(rh[j]), any(t[j] for t in ths), *(bool(t[j]) for t in ths))
                            for j, k in enumerate(part)})
                print(json.dumps({"stage": "match", "dataset": ds, "done": len(res), "of": len(mine),
                                  "s": round(time.time() - t0)}), flush=True)
            if res:                                                # merged into the entry's cache file, never replaced
                f = work / f"match_{ds}.json"
                old = json.loads(f.read_text()) if f.exists() else {}
                old.update({k: list(v) for k, v in res.items()})
                f.write_text(json.dumps(old))
            memo.update(res)
    all_items, all_meta, comp = [], [], {}
    for ds in use:                                                 # 4. clean pools, selection, rendering
        e, st = entries[ds], stats_of[ds]
        clean = clean_records(e, recs_of[ds], hashed, memo, st, tag)
        # Pass-1 items the clean pool allows without a cap (the rules' group cap and class round robin): eligible picks
        st["available_picks"] = len(draft(task_cells(e, clean, random.Random(f"{SEED}:{ds}:select")), MAX_PER_GROUP))
        shas = {hashed[r["image"]][0] for r in recs_of[ds]} - {None}
        for j, n in enumerate(k[:-6] for k in info if k.endswith("_index") and k != "reference_index"):
            st[f"{n}_hit_contents"] = sum(1 for s in shas if len(memo[s]) > 2 + j and memo[s][2 + j])
        items, meta, s2 = assemble(e, clean, bank, out, ps.per_dataset, MAX_PER_GROUP, ps.meta_per_dataset, ps.tag,
                                   ps.class_share)
        st.update(s2)
        st.update({"items": len(items), "metadata_items": len(meta)})
        all_items += items
        all_meta += meta
        comp[ds] = {"rule": rule_text(e, st, ps.tag), **dict(st)}
        print(json.dumps({"stage": "items", "dataset": ds, **{k: v for k, v in st.items()
                                                               if not k.startswith(("drop", "class:"))}}), flush=True)
    (out / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in all_items))
    (out / "metadata_items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in all_meta))
    man = manifest_base(entries, ledger, use, why, bank, ps)
    man.update(composition=comp, n_items=len(all_items), n_metadata_items=len(all_meta),
               counts=counts(all_items, all_meta, entries), build_seconds=round(time.time() - t0),
               built={"started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                      "seconds": round(time.time() - t0),
                      "matches_cached_since": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(
                          info_file.stat().st_mtime)) if info_file.exists() else None},
               reference_index=info.get("reference_index"),
               **{k: v for k, v in info.items() if k.endswith("_index") and k != "reference_index"})
    (out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(f"MSV proxy {ps.name}: {len(all_items)} items, {len(all_meta)} metadata items, {len(use)} entries -> {out}")
    print("MSV-PROXY-BUILD-DONE", flush=True)
    return 0


def _sha256(p: Path) -> str | None:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def v91_info() -> dict:
    """The frozen v9.1 list, with v9.1's rows from sft/v91/FREEZE_MANIFEST.json and, only while v9/verify_v9.json is
    still v9.1's (it lists exactly the v9.1 entries), that file's counts; a later round's assemble step rewrites it."""
    v91 = v91_entries()
    out = {"list": repo_rel(V91_LIST), "list_sha256": _sha256(V91_LIST), "entries": len(v91)}
    try:
        per = json.loads(V91_VERIFY.read_text()).get("per_dataset") or {}
    except (OSError, ValueError):
        per = None
    if per is not None and set(per) == set(v91):
        out["verify"] = {"entries_with_rows": sum(1 for d in v91 if (per.get(d) or {}).get("rows", 0) > 0),
                         "rows": sum((per.get(d) or {}).get("rows", 0) for d in v91)}
    elif per is not None:
        out["verify"] = {"note": f"{V91_VERIFY} lists {len(per)} entries: a later round's file, not v9.1's (v9.1's rows "
                                 "are freeze_rows)"}
    freeze = json.loads(V91_FREEZE.read_text()) if V91_FREEZE.is_file() else {}
    out.update(freeze_rows=freeze.get("rows"),
               frozen_full_sha256=(freeze.get("verify") or {}).get("frozen_full.jsonl_sha256"))
    return out


def v92_info() -> dict:
    """The frozen v9.2 training list (V92_TRAIN_LIST) with sft/v92's rows and frozen full.jsonl sha256."""
    v92 = v91_entries(V92_TRAIN_LIST)
    f = V92_FREEZE_DIR / "FREEZE_MANIFEST.json"
    freeze = json.loads(f.read_text()) if f.is_file() else {}
    rows = (freeze.get("data") or {}).get("rows_per_dataset") or {}
    return {"list": repo_rel(V92_TRAIN_LIST), "list_sha256": _sha256(V92_TRAIN_LIST), "entries": len(v92),
            "list_equals_freeze_datasets": set(v92) == set(rows), "freeze_manifest": str(f),
            "freeze_rows": freeze.get("rows"), "copied_at": freeze.get("copied_at"),
            "frozen_full_sha256": (freeze.get("verify") or {}).get("frozen_full.jsonl_sha256"),
            "candidate_index": {"content_key": V92_INDEX_KEY, "rows": V92_INDEX_ROWS, "plan": str(V91_PLAN)}}


def lineage_info(ps: ProxySet) -> tuple[str, dict]:
    return ("v91", v91_info()) if ps.tag == "v9.1" else ("v92_training", v92_info())


def manifest_base(entries: dict, ledger: dict, use: list[str], why: dict, bank: dict,
                  ps: ProxySet | None = None) -> dict:
    from data_engine.msv.build_msv import BANK
    from eval.msv import load_sources
    ps = ps or SETS[SET_NAME]
    src = load_sources()
    ds = {}
    for d in use:
        e = entries[d]
        md = e.get("metadata") or {}
        ds[d] = {"role": e.get("role", "train"), "modality": md.get("modality"), "submodality": md.get("submodality"),
                 "source": src.namespace.get(d, d), "tier": (ledger.get(d) or {}).get("tier"),
                 "mmbu_source_risk": e.get("mmbu_source_risk"),
                 "tasks": [t["type"] for t in e["tasks"] if t["type"] in MSV_KINDS]}
    dest = MSV_ROOT / ps.name
    how = (f"scorers read the filtered files only (eval.msv resolve), e.g. eval/eval_checkpoint.sh <run> <gpu> <pass1> "
           f"<sibling> {ps.name}, or eval.harness_replica.run_official --items <pass1> --meta-items <pass2>")
    man = {"set": ps.name, "builder": "data_engine.msv.build_proxy", "purpose": ps.purpose,
           "use": {"pass1": str(dest / "items_f2.jsonl"), "pass2": str(dest / "metadata_items_f2.jsonl"), "how": how}}
    if ps.tag == "v9.1":
        man["use"]["scope"] = ("v9.1-lineage models only; for a model trained on any of these entries keep only the rows "
                               "whose entry it never trained (proxy_rule msv_ood, or entries outside its data): for a "
                               "v9.2-lineage model the rows with v92_status 'unseen'")
        man["v92"] = {"round": V92_ROUND, "adds_to_training": sorted(V92_ADDED & set(use)),
                      "not_trained_by_v92": sorted(set(use) - V92_ADDED), "v92_status": V92_STATUS,
                      "frozen_list_equals_round_list": (set(v91_entries(V92_LIST)) == set(V92_ADDED)
                                                        if V92_LIST.is_file() else None)}
    else:
        man["use"]["scope"] = ("v9.2-lineage models (trained on sft/v92 or a subset of it): every row's entry is outside "
                               "the v9.2 training data and no row's image matches a v9.2 training image; it stops being "
                               "unseen for a model trained on any of its entries (per-row unseen_until)")
    man.update({
        "bank_status": bank.get("status"), "bank_sha256": _sha256(BANK),
        "rules": {"per_dataset": ps.per_dataset, "max_per_group_per_task": MAX_PER_GROUP,
                  "class_share": ("each class of a task takes at most ceil(per_dataset / (tasks x classes)) Pass-1 items "
                                  "(composition 'class_share:<task>'), so that the raised cap does not fill an entry with "
                                  "its majority class; a class with fewer available picks keeps all of them"
                                  if ps.class_share else None),
                  "metadata_per_dataset": ps.meta_per_dataset, "full_check_max_records": FULL_CHECK_MAX,
                  "oversample": OVERSAMPLE, "seed": SEED, "mask_items": "single concept, one label",
                  "order": "round robin over tasks, then classes; holdout records first, then training split",
                  "proxy_rule": PROXY_RULES},
        lineage_info(ps)[0]: lineage_info(ps)[1],
        "datasets": ds, "excluded": dict(sorted(why.items()))})
    return man


def counts(items: list[dict], meta: list[dict], entries: dict) -> dict:
    mod = lambda d: (entries[d].get("metadata") or {}).get("modality")            # noqa: E731
    kind = lambda it: it["task"].split(" | ")[0]                                    # noqa: E731
    n = len(items)
    out = {"pass1": n, "pass2": len(meta), "entries": len({i["dataset_id"] for i in items}),
           "sources": len({entries[i["dataset_id"]].get("source", {}).get("download_group") or i["dataset_id"]
                           for i in items}),
           "groups": len({(i["dataset_id"], i["group"]) for i in items}),
           "modalities": len({mod(i["dataset_id"]) for i in items}),
           "per_modality": dict(Counter(mod(i["dataset_id"]) for i in items).most_common()),
           "per_task": dict(Counter(kind(i) for i in items).most_common()),
           "per_rule": dict(Counter(i["proxy_rule"] for i in items).most_common()),
           "per_v92_status": dict(Counter(i.get("v92_status") for i in items).most_common()),
           "per_v92_status_pass2": dict(Counter(m.get("v92_status") for m in meta).most_common()),
           "per_dataset": {d: dict(sorted(Counter(kind(i) for i in items if i["dataset_id"] == d).items()))
                           for d in sorted({i["dataset_id"] for i in items})},
           "per_dataset_rule": {d: dict(Counter(i["proxy_rule"] for i in items if i["dataset_id"] == d))
                                for d in sorted({i["dataset_id"] for i in items})},
           "per_dataset_meta": dict(Counter(m["dataset_id"] for m in meta)),
           # build_msv.label_set: a single-label entry has no same-dataset distractor, so its options are the answer
           # then 'None of the above', and the answer is always 'A)'
           "two_option_items_answer_A": sum(1 for i in items if len(i.get("options") or []) == 2
                                            and i["options"][0] == f"A) {i.get('answer')}"),
           "two_option_items_by_dataset": dict(Counter(i["dataset_id"] for i in items
                                                       if len(i.get("options") or []) == 2)),
           "binomial_se_points": {str(p): round(100 * (p * (1 - p) / n) ** 0.5, 3) for p in SE_P} if n else {},
           "items_for_se_0.5pt": {str(p): int(np.ceil(round(p * (1 - p) / 0.005 ** 2, 6))) for p in SE_P}}
    return out


# --- verify, install, summarize -------------------------------------------------------------------------------------
def image_check(items: list[dict], ps: ProxySet, workers: int, cache_dir: Path, frozen: bool | None) -> dict:
    """Stored item images against the lineage's training indexes (the zero-hit proof) and the reference sets (counts
    only; the reference filter at install is the gate)."""
    paths = sorted({i["image"] for i in items})
    hashed = hash_paths(paths, workers)
    ok = [p for p in paths if hashed[p][0] is not None]
    hit_tr, by_index, infos = set(), {}, {}
    for name, idx, info in training_indexes(ps, cache_dir, workers, frozen):
        hit = {p for p, h in zip(ok, match_hits(idx, [hashed[p][1] for p in ok])) if h}
        del idx
        hit_tr |= hit
        by_index[name], infos[f"{name}_index"] = len(hit), info
    ref_idx, _ = reference_index()
    rf = match_hits(ref_idx, [hashed[p][1] for p in ok])
    tag = ps.tag.replace(".", "")
    return {"stored_images": len(paths), "unreadable": len(paths) - len(ok), "training_hits": len(hit_tr),
            f"{tag}_training_hits": len(hit_tr), "training_hits_by_index": by_index, "reference_hits": int(sum(rf)),
            **infos, "training_hit_items": sorted(i["id"] for i in items if i["image"] in hit_tr)}


def verify(build_dir: Path, workers: int, ps: ProxySet | None = None, cache_dir: Path = FROZEN_CACHE) -> int:
    """Stored item images (Pass 1 and Pass 2) of a build against the lineage's training indexes (image_check)."""
    ps = ps or SETS[SET_NAME]
    items = [json.loads(x) for x in (build_dir / "items.jsonl").read_text().splitlines() if x.strip()]
    meta = [json.loads(x) for x in (build_dir / "metadata_items.jsonl").read_text().splitlines() if x.strip()]
    rep = image_check(items + meta, ps, workers, cache_dir, None)
    (build_dir / "verify.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if not k.endswith("_index")}))
    good = not rep["training_hits"] and not rep["unreadable"]
    print("MSV-PROXY-VERIFY-OK" if good else "MSV-PROXY-VERIFY-FAILED", flush=True)
    return 0 if good else 1


def proof(root: Path, wait: float, workers: int, ps: ProxySet | None = None, cache_dir: Path = FROZEN_CACHE) -> int:
    """The installed set's filtered files (as scorers read them) against the lineage's training candidates AND every
    rendered image of its frozen training data (sft/v91 or sft/v92); the result goes into manifest.json 'proof'."""
    from eval.msv import read_items, root_lock
    ps = ps or SETS[SET_NAME]
    dest = root / ps.name
    rows = read_items(dest / "items.jsonl", root) + read_items(dest / "metadata_items.jsonl", root)
    shas = {n: _sha256(dest / n) for n in ("items_f2.jsonl", "metadata_items_f2.jsonl")}
    rep = image_check(rows, ps, workers, cache_dir, True)
    good = not rep["training_hits"] and not rep["unreadable"]
    with root_lock(root, wait):
        if {n: _sha256(dest / n) for n in shas} != shas:
            raise SystemExit(f"{dest}: a filtered file changed during the check; run proof again")
        man = json.loads((dest / "manifest.json").read_text())
        man["proof"] = {"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "files_sha256": shas, "ok": good, **rep}
        (dest / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if not k.endswith("_index")}))
    print("MSV-PROXY-PROOF-OK" if good else "MSV-PROXY-PROOF-FAILED", flush=True)
    return 0 if good else 1


def _filter_cmd(report: Path, files: list[Path]) -> list[str]:
    from eval.msv import FILTER_TOOL
    return [sys.executable, "-I", FILTER_TOOL, str(report), *map(str, files)]


def install(build_dir: Path, root: Path, wait: float, ps: ProxySet | None = None) -> int:
    """Copy the built set into <root>/<set> and run the reference filter, holding the root's lock throughout."""
    from eval.msv import root_lock
    ps = ps or SETS[SET_NAME]
    repo = REPO
    ver = json.loads((build_dir / "verify.json").read_text())
    if ver.get("training_hits", ver.get("v91_training_hits")) or ver["unreadable"]:
        raise SystemExit(f"{build_dir}/verify.json: not clean; run verify first")
    man = json.loads((build_dir / "manifest.json").read_text())
    if man.get("set") != ps.name:
        raise SystemExit(f"{build_dir}: a build of {man.get('set')}, not {ps.name}")
    dest = root / ps.name
    with root_lock(root, wait) as lock:
        print(f"build_proxy: holding {lock}", file=sys.stderr, flush=True)
        if dest.exists():
            raise SystemExit(f"{dest} exists: nothing written")
        src_images, dst_images = str(build_dir / "images") + "/", str(dest / "images") + "/"
        shutil.copytree(build_dir / "images", dest / "images")
        for name in ("items.jsonl", "metadata_items.jsonl"):
            rows = [json.loads(x) for x in (build_dir / name).read_text().splitlines() if x.strip()]
            for r in rows:
                if not r["image"].startswith(src_images):
                    raise SystemExit(f"{name}: image outside the build: {r['image']}")
                r["image"] = dst_images + r["image"][len(src_images):]
                if not Path(r["image"]).is_file():
                    raise SystemExit(f"{name}: missing {r['image']}")
            (dest / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
        man["verify"] = {k: v for k, v in ver.items() if not k.endswith("hit_items")}
        man["installed"] = {"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "from": str(build_dir), "root": str(root)}
        (dest / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
        report = build_dir / "filter_report.json"
        env = {**os.environ, "MMBU_REPO": str(repo), "PYTHONDONTWRITEBYTECODE": "1",
               "MMBU_REF_SIGNS_CACHE": str(REF_SIGNS_CACHE)}
        cmd = _filter_cmd(report, [dest / "items.jsonl", dest / "metadata_items.jsonl"])
        print("build_proxy: " + " ".join(cmd), file=sys.stderr, flush=True)
        code = subprocess.call(cmd, env=env, cwd=repo)
        if code == 0:
            shutil.copy2(report, dest / "filter_report.json")
    print(f"MSV-PROXY-INSTALL-{'DONE' if code == 0 else 'FILTER-FAILED'} {dest}", flush=True)
    return code


def shared_with_sets(root: Path, name: str, items: list[dict], meta: list[dict]) -> dict:
    """Per other MSV set under the root (and, as 'a+b', for the union of the older OOD sets (ood_*) sharing entries with
    this set's msv_ood rows): the rows this set shares with that set's filtered files by item id (Pass 1, Pass 2; the same
    record and task, rendered by its own builder), the (dataset_id, group) keys both hold and their entries; sets sharing
    nothing are left out."""
    from eval.msv import _set_name, is_filtered, item_files
    mine1, mine2 = {i["id"] for i in items}, {m["id"] for m in meta}
    groups = {(r["dataset_id"], str(r["group"])) for r in items + meta}
    ids_of, keys_of = defaultdict(set), defaultdict(set)
    r = root.resolve()
    for f in item_files(r):
        s = _set_name(f.relative_to(r))
        if not is_filtered(f) or s == name:
            continue
        for line in f.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                ids_of[s].add(row.get("id"))
                keys_of[s].add((row.get("dataset_id"), str(row.get("group"))))

    def share(sets: list[str]) -> dict:
        ids, keys = set().union(*(ids_of[s] for s in sets)), set().union(*(keys_of[s] for s in sets)) & groups
        return {"pass1_ids": len(ids & mine1), "pass2_ids": len(ids & mine2), "groups": len(keys),
                "entries": sorted({d for d, _ in keys})}
    out = {s: share([s]) for s in sorted(ids_of)}
    out = {s: v for s, v in out.items() if v["groups"] or v["pass1_ids"] or v["pass2_ids"]}
    ood = {i["dataset_id"] for i in items + meta if i.get("proxy_rule") == "msv_ood"}
    with_ood = sorted(s for s, v in out.items() if s.startswith("ood_") and set(v["entries"]) & ood)
    if len(with_ood) > 1:
        out["+".join(with_ood)] = share(with_ood)
    return out


def disclosures(man: dict, items: list[dict]) -> dict:
    """What a reader of the set's scores must know: msv_ood rows shared with older OOD sets, and the two-option items
    whose answer is always 'A)' (both read off the filtered files)."""
    out = {}
    ood = sorted({i["dataset_id"] for i in items if i.get("proxy_rule") == "msv_ood"})
    sh = man.get("shared_with_other_sets") or {}
    union = next((s for s in sh if "+" in s), None) or next(
        (s for s, v in sh.items() if s.startswith("ood_") and set(v["entries"]) & set(ood)), None)
    if ood and union:
        v = sh[union]
        per = "; ".join(f"{s}: {sh[s]['pass1_ids']} / {sh[s]['pass2_ids']} / {sh[s]['groups']}" for s in union.split("+"))
        out["msv_ood_entries"] = (
            f"the {len(ood)} msv_ood entries ({', '.join(ood)}) are the entries of {union.replace('+', '/')}: "
            f"{v['pass1_ids']} Pass-1 items and {v['pass2_ids']} Pass-2 items are shared with "
            f"{union.replace('+', ' and ')} by id, and {v['groups']} groups (dataset_id, group) by key (Pass-1 ids / "
            f"Pass-2 ids / groups per set: {per}); the other rows of these entries are new draws from the same sources, "
            "so their scores are not independent of the older OOD sets' scores")
    other = {s: v for s, v in sh.items() if "+" not in s and not (union and s in union.split("+"))}
    if other:
        out["shared_rows"] = "; ".join(
            f"{s}: {v['pass1_ids']} Pass-1 and {v['pass2_ids']} Pass-2 items shared by id, {v['groups']} groups by key "
            f"({len(v['entries'])} entries)" for s, v in other.items())
    two = (man.get("filtered") or {}).get("two_option_items_answer_A") or 0
    if two:
        by = (man.get("filtered") or {}).get("two_option_items_by_dataset") or {}
        out["two_option_items"] = (
            f"{two} two-option items always answer 'A)' (data_engine.msv.build_msv.label_set by design: a single-label "
            "entry has no same-dataset distractor, so the options are the answer and 'None of the above', the answer "
            f"first): {', '.join(f'{d} {n}' for d, n in sorted(by.items()))}; a model that always picks 'A)' scores "
            "100% on them")
    return out


def summarize(root: Path, wait: float, ps: ProxySet | None = None) -> int:
    """manifest.json 'filtered': counts of the filtered files as scorers read them (eval.msv.read_items), their sha256,
    the rows shared with other MSV sets and the build time."""
    from data_engine.registry.ledger import load_entries
    from eval.msv import read_items, root_lock
    ps = ps or SETS[SET_NAME]
    entries, dest = load_entries(), root / ps.name
    with root_lock(root, wait):
        items = read_items(dest / "items.jsonl", root)
        meta = read_items(dest / "metadata_items.jsonl", root)
        man = json.loads((dest / "manifest.json").read_text())
        key, info = lineage_info(ps)
        man[key] = info                                 # also corrects a build-time block read from a later round's file
        man["filtered"] = {"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                           "sha256": {n: _sha256(dest / n) for n in ("items_f2.jsonl", "metadata_items_f2.jsonl")},
                           **counts(items, meta, entries)}
        man["shared_with_other_sets"] = shared_with_sets(root, ps.name, items, meta)
        man["disclosures"] = disclosures(man, items + meta)
        if "built" not in man and man.get("build_seconds") is not None:
            man["built"] = {"seconds": man["build_seconds"], "installed_at": (man.get("installed") or {}).get("at")}
        (dest / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps({k: v for k, v in man["filtered"].items() if not k.startswith("per_dataset")}, indent=1))
    print(json.dumps({"shared_with_other_sets": man["shared_with_other_sets"]}))
    return 0


def _lock_is_held(root: Path) -> bool:
    """True while another open description holds <root>/.msv.lock (as `eval.msv locked -- <this command>` does)."""
    import fcntl
    from eval.msv import LOCK_NAME
    fd = os.open(root / LOCK_NAME, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(fd)                                    # also releases the lock if this call took it
    return False


def _rewrite(path: Path, keep) -> list[dict]:
    """Keep the lines of a JSONL file for which keep(row) holds (kept lines byte for byte, mode kept, atomic replace);
    return the removed rows."""
    data, kept, gone = path.read_bytes(), [], []
    for line in data.split(b"\n"):
        if line.strip():
            (kept if keep(json.loads(line)) else gone).append(line + b"\n")
    if gone:
        tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
        tmp.write_bytes(b"".join(kept))
        os.chmod(tmp, path.stat().st_mode & 0o7777)
        os.replace(tmp, path)
    return [json.loads(x) for x in gone]


def msv_set_files(root: Path, name: str, unpaired=()) -> list[Path]:
    """The item files of an ordinary MSV set directory <root>/<name> (one directory level, e.g. new_v9_ext4 built by
    v9/msv_v9.py), for `drop`: every raw file with its filtered copy (eval.msv.pairs). Refused unless the directory holds
    a manifest.json and every item file directly in it belongs to such a pair, so that no copy of a dropped row stays.
    `unpaired` (drop --unpaired; 2026-12-10, v1cu): raw item files directly in the set directory without a filtered copy
    of their own and without provenance, each named by the operator, e.g. v1cu/items_hard.jsonl, the pre-filter source
    of the pair items_hard_f.jsonl / items_hard_f_f2.jsonl, which scorers never read (eval.msv refuses it). They lose
    the same rows as the pairs; any other name is refused, and an unpaired item file left unnamed still refuses the
    set."""
    from eval.msv import SKIP_DIRS, is_filtered, pairs, provenance
    dest = root / name
    if not name or Path(name).name != name or name in SKIP_DIRS or name.startswith(".") or not dest.is_dir():
        raise SystemExit(f"{dest}: not an MSV set directory directly under {root}")
    if not (dest / "manifest.json").is_file():
        raise SystemExit(f"{dest}: no manifest.json to record the removal in")
    r = root.resolve()
    files = sorted({p for pr in pairs(r) if pr.set == name for p in (pr.raw, pr.filtered)})
    loose = sorted(p.name for p in (r / name).glob("*.jsonl") if p not in files and provenance(p) is None)
    named = sorted({str(u) for u in unpaired})
    bad = [u for u in named if u not in loose or is_filtered(u)]
    if bad:
        raise SystemExit(f"{dest}: --unpaired names only raw item files of the set without a filtered copy, not {bad} "
                         f"(unpaired item files here: {loose or 'none'})")
    rest = [u for u in loose if u not in named]
    if not files or rest:
        raise SystemExit(f"{dest}: drop needs every item file of the set in a raw / filtered pair or named with "
                         f"--unpaired (unpaired: {rest or 'no pair at all'})")
    return files + [r / name / u for u in named]


def drop_groups(root: Path, ps: "ProxySet | str", keys: list[tuple[str, str]], reason: str, unpaired=()) -> int:
    """Remove whole (dataset_id, group) keys from the set's raw AND filtered Pass-1 / Pass-2 files and record it in
    manifest.json 'removed'. A removal at the builder's level (as a training-image hit drops a group at build time), not
    a reference-filter drop: both files of each pair lose the rows, so the closure (eval.msv) reads no dropped group
    and other sets keep theirs. Writes only under the root's lock held by `uv run python -m eval.msv locked -- ...`
    (EXTENSION_PROCEDURE step 5b a); run close and leaks after it.
    `ps` is a proxy set (SETS: its four item files) or, as a name, an ordinary MSV set directory under the root
    (msv_set_files: every raw / filtered pair of the set; 2026-12-07, new_v9_ext4's freiburg_specular_gradability group
    71887, which matches frozen v9.1 and v9.2 training images near the long-hash cutoff), plus the unpaired raw files
    named in `unpaired` (2026-12-10, v1cu's items_hard.jsonl: cholecseg8k video24, a Cholec80-CVS baseline test
    video)."""
    if not _lock_is_held(root):
        raise SystemExit(f"{root}: the root's lock is free; run this under `uv run python -m eval.msv locked -- ...`")
    if isinstance(ps, str) and ps in SETS:
        ps = SETS[ps]
    name = ps if isinstance(ps, str) else ps.name
    named = sorted({str(u) for u in unpaired})
    if named and not isinstance(ps, str):
        raise SystemExit(f"{name}: a proxy set has exactly its four item files; --unpaired is for an ordinary MSV set "
                         "directory")
    dest, want = root / name, {(d, str(g)) for d, g in keys}
    if isinstance(ps, str):
        files = [p.relative_to(root.resolve() / name).as_posix() for p in msv_set_files(root, name, named)]
    else:
        files = ["items.jsonl", "items_f2.jsonl", "metadata_items.jsonl", "metadata_items_f2.jsonl"]
    gone = {}
    for fname in files:
        rows = _rewrite(dest / fname, lambda r: (r.get("dataset_id"), str(r.get("group"))) not in want)
        gone[fname] = sorted(r["id"] for r in rows)
    man = json.loads((dest / "manifest.json").read_text())
    rec = {"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "groups": sorted(map(list, want)), "reason": reason,
           "rows": gone,
           "how": "removed from the raw and the filtered files (a builder-level exclusion, not a reference-filter "
                  "drop: the closure propagates nothing); image files left in place"}
    if named:
        rec["unpaired"] = named
        rec["how"] += "; also from the named raw files without a filtered copy (never scored)"
    man.setdefault("removed", []).append(rec)
    tmp = dest / f".manifest.json.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(man, indent=1) + "\n")
    os.chmod(tmp, (dest / "manifest.json").stat().st_mode & 0o7777)
    os.replace(tmp, dest / "manifest.json")
    print(json.dumps({"set": name, "removed": {k: len(v) for k, v in gone.items()}, "ids": gone}))
    return 0


def no_hugepage_madvise() -> None:
    """numpy madvises transparent huge pages for large arrays; with THP defrag 'madvise' on this node every match
    block's multi-GB temporaries then wait for synchronous compaction (on 2026-12-05 the match stage ran ~10x slower
    until NUMPY_MADVISE_HUGEPAGE=0, as train/sft.sh and data_engine/adapters/custom/tiger.py set it)."""
    try:
        from numpy._core.multiarray import _set_madvise_hugepage
    except ImportError:                                     # numpy < 2
        from numpy.core.multiarray import _set_madvise_hugepage
    _set_madvise_hugepage(False)


def main(argv=None) -> int:
    no_hugepage_madvise()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--json", type=Path)
    b = sub.add_parser("build")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--datasets", nargs="*")
    b.add_argument("--workers", type=int, default=4)
    v = sub.add_parser("verify")
    v.add_argument("--build", type=Path, required=True)
    v.add_argument("--workers", type=int, default=4)
    i = sub.add_parser("install")
    i.add_argument("--build", type=Path, required=True)
    i.add_argument("--wait", type=float, default=600)
    m = sub.add_parser("summarize")
    m.add_argument("--wait", type=float, default=600)
    pr = sub.add_parser("proof")
    pr.add_argument("--wait", type=float, default=600)
    pr.add_argument("--workers", type=int, default=16)
    d = sub.add_parser("drop")
    d.add_argument("--group", nargs=2, action="append", required=True, metavar=("DATASET_ID", "GROUP"))
    d.add_argument("--reason", required=True)
    d.add_argument("--unpaired", action="append", default=[], metavar="FILE",
                   help="an ordinary set's raw item file without a filtered copy (e.g. v1cu's items_hard.jsonl) that "
                        "loses the same rows; every such file of the set must be named, or drop refuses")
    for p in (i, m, pr, d):
        p.add_argument("--root", type=Path, default=MSV_ROOT)
    for p in sub.choices.values():
        if p is d:                  # a proxy set or an ordinary MSV set directory under the root (msv_set_files)
            p.add_argument("--set", default=SET_NAME, help=f"{', '.join(sorted(SETS))} or an MSV set directory name")
        else:
            p.add_argument("--set", default=SET_NAME, choices=sorted(SETS))
    for p in (b, v, pr):
        p.add_argument("--cache-dir", type=Path, default=FROZEN_CACHE)
    a = ap.parse_args(argv)
    if a.cmd == "drop":
        return drop_groups(a.root, SETS.get(a.set, a.set), [tuple(g) for g in a.group], a.reason, a.unpaired)
    ps = SETS[a.set]
    if a.cmd == "select":
        from data_engine.registry.ledger import load_entries, load_ledger
        use, why = select_entries(load_entries(), load_ledger(), training_entries(ps), cache_states(), label=ps.tag)
        res = {"use": use, "excluded": why}
        if a.json:
            a.json.write_text(json.dumps(res, indent=1) + "\n")
        print("\n".join([f"USE {d}" for d in use] + [f"NOT {d}: {r}" for d, r in sorted(why.items())]))
        print(f"{len(use)} entries selected, {len(why)} other entries outside {ps.tag}")
        return 0
    if a.cmd == "build":
        return build(a.out, a.datasets, a.workers, ps, a.cache_dir)
    if a.cmd == "verify":
        return verify(a.build, a.workers, ps, a.cache_dir)
    if a.cmd == "install":
        return install(a.build, a.root, a.wait, ps)
    if a.cmd == "proof":
        return proof(a.root, a.wait, a.workers, ps, a.cache_dir)
    return summarize(a.root, a.wait, ps)


if __name__ == "__main__":
    import multiprocessing as _mp
    _mp.set_start_method("forkserver", force=True)
    raise SystemExit(main())
