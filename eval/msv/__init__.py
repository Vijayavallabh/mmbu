"""MSV item files that scorers, runners and reports may read: filtered files only (docs/compliance.md sections 1, 4).

Every MSV item set is matched against the reference hash sets (/home/prachh/work/mmbu/reference_hashes/*.npz: the public
MMBU dev set, the benchmark sets of section 1 and the test-split sets of section 4) by msv_filter.py
(/home/prachh/work/mmbu/v9/msv_filter.py; a round runs it through msv_round_v9.sh): an item whose image matches, and
every other item of the same (dataset, group), is dropped, and the kept items are written next to the file as
<stem>_f2.jsonl.

Group closure by source sample. msv_filter.py drops a group only inside the file whose image matched, and only under
that item's dataset id, so the other files of a set, the other sets and the SIBLING datasets built from the same source
kept the case (until 2026-12-03 v1cu/metadata_items_f2.jsonl held 13 rows of 4 cases that v1cu items_f2 had dropped;
new_v9_ext2/metadata_items_f2.jsonl held the mhsma_tail item of the MHSMA sperm image whose mhsma_head and
mhsma_acrosome groups were dropped; and five v1cu files held 173 rows of FLARE22 case FLARE22_Tr_0002, which is the
voxel-identical MSD Task07 scan pancreas_004 that v1cu items_f2 dropped, and of pancreas_300 = FLARE22_Tr_0043).
docs/compliance.md section 4 drops the whole case on a hit, so a dropped group is dropped as a SOURCE SAMPLE: every row
with the same source identity is dropped from EVERY filtered file under the root (the other files of its set, the
filtered files of other sets, and the rows of every dataset built from that source).
The source identity of a row (dataset_id, group) is the key under which the data engine puts that group on the train
or holdout side, the identity that keeps a patient or case of a shared source on one side in every registry entry
built from it (data_engine.adapters.core.Context.assign hashes '<source.download_group or entry id>::<group>', so the
four mhsma_* label spaces, amos22_ct/_mri, the bbbc048 channels ... share it; a custom adapter hashes
'<adapter_args.holdout_namespace>::<group>' instead, so the ISIC, TCGA, Cholec80, PI-CAI and LIDC families share one
namespace across download groups). It is read from the registry (data_engine/registry/datasets, `Sources`):
  (adapter_args.holdout_namespace, else source.download_group, else the entry id; group), except that
  - a group listed in adapter_args.holdout_groups ({own group: the other entry's group}; promise12's Case13, 14, 17, 20,
    21, 23 and 24 are the MSD Task05 training scans prostate_00 ... prostate_17) is (holdout_namespace, the other entry's
    group): the key the adapter hashes for it, i.e. the other entry's own identity. How far holdout_namespace reaches in
    an adapter that reads holdout_groups is HOLDOUT_GROUPS_SCOPE: in promise12 (holdout_side) it keys the listed groups
    only and the entry's other groups keep core's key (its download group), in pediatric_ct_seg (holdout_side) it keys
    every group when set. holdout_groups without holdout_namespace, or read by an adapter not in HOLDOUT_GROUPS_SCOPE,
    is a registry problem (an empty holdout_groups, ctorg's, maps nothing);
  - a group '<ns>:<g>' of an entry that matches its images to a source entry (adapter_args.sources.*.holdout_namespace,
    or adapter_args.holdout_namespace with adapter_args.source_entries: fetal_head_biometry, focus_fetal_heart; or
    adapter_args.ead2020_copies with ead2020_namespace, default 'ead2020': edd2020's groups of frames that are
    ead2020_artefacts frames are named 'ead2020:<EAD group>' and hashed as that EAD group) is (ns, g), the source
    entry's own group, whose side it takes;
  - an entry that takes each case's side from another entry's scan (adapter_args.holdout_from {entry, image, cases}:
    flare22 from msd_task07_pancreas) has that scan's identity: the other entry's group of image.format(case=...).
  Renames that an adapter applies before it records a group (group_aliases, group_merge, group_prefix, case_namespace,
  prostatex's group_map_source: the PI-CAI patient_id hashed under picai_c) need nothing here: the row carries the final
  group, which is the string the adapter hashes.
Links the identity cannot follow (UNFOLLOWED_LINKS; decided 2026-12-04, msvfix fix 4). Three registry mechanisms tie
entries through a per-image or per-patient map that the registry entries do not hold: adapter_args.holdout_mirror
(kvasir_seg, kvasir_instrument and kvasir_v2 take each image's side from its copy in hyperkvasir / kvasir_seg, matched by
md5, NCC or long hash at build time and kept only in the entry's <raw>/_derived/holdout_mirror_map.json, which went with
the raw release), adapter_args.crosswalk (the brain-tumour family: data_engine/fetch_lists/brain_tumour_crosswalk.json
ties BraTS 2021 IDs to UCSF-PDGM and UPENN-GBM patients and to the msd_task01_braintumour training cases its msd01_cache
names) and adapter_args.holdout_follow (glenda_endometriosis and the lapgyn4_* entries). Each link is closed into a
family: an entry tied to a member through another member (kvasir_v2 and kvasir_seg both copy hyperkvasir images), or
sharing a member's download group or holdout namespace, belongs to it too. These links fail closed: when a filter run
drops a group of one member, every scored file holding rows of a member of another download group is refused (code
'unfollowed') and `leaks` fails, until a person checks those rows against the dropped case and decides (CLAUDE.md
escalation). The reference filter still drops every byte-identical or near copy of a matched
image wherever an MSV file holds it (it matches the same reference image); what such a link leaves open is the rest of
the case. On 2026-12-04 no group of the kvasir or glenda / lapgyn4 families is dropped; the brain-tumour family lost
msd_task01_braintumour's BRATS_026 (v1cu_msd01), and the MSV holds no row of that family's other entries, so no scored
file is refused. adapter_args.holdout_by_source (ctpelvic1k_pelvic_bones) keys each source of an entry
separately, which a row does not record: a used source (adapter_args.sources) hashed under another key than the entry's
own is a registry problem (only 'clinic', keyed ctpelvic1k, is used).
The closure is therefore as strong as the train/holdout separation itself: rows linked in no way the registry records
(e.g. ChestX-Det's renamed NIH images, a FETAL_PLANES_DB patient filed under two numbers in fetal_planes_db_plane) are
covered by the reference sets of section 4 instead, not by this closure. A dataset id that the registry lacks keeps
(dataset_id, group), and `leaks` fails until the registry knows it; so does any registry problem.
The dropped groups are read off the files themselves: the (dataset_id, group) keys of <stem>.jsonl that its
<stem>_f2.jsonl no longer holds at all (a key of which only some rows are gone, i.e. rows dropped for an unreadable
image, is not a dropped group, as in msv_filter.py), so the closure applies to the output of any filter run. `close`
rewrites the filtered files (kept lines byte for byte), `leaks` proves that no scored file holds a dropped source sample,
and every read below refuses a file that does.
Single-concept mask items (organizer reply 2026-12-04, docs/office_hours_log.md: "Mask grounded is judged as a single
label per item"). A mask-grounded Pass-1 item whose reference names several labels (label_set_item: its task routes to
segmentation, its answer is none of its options and holds several comma-separated parts; data_engine.msv.build_msv
made such items for records with several classes until then) leaves selection: `close` removes it from every filtered
file, and with it the raw file's label-set rows of every group the filter kept, so that a pair still shows exactly the
filter's group drops (a group whose rows were all label-set items leaves both files and is not read as dropped; the
label-set rows of a group the filter dropped stay in the raw file, so that drop stays visible to the closure). The raw
lines it removes are appended to <root>/work/single_concept/<raw file>.removed (not item files: work/ is skipped).
resolve() refuses a filtered file or a derived set that holds such an item (until `close` has run, or the set is
rebuilt from the closed file), and `leaks` fails while a scored file holds one. A checkout without this rule reads the
closed files consistently too: the label-set rows are simply gone from both files of a pair.
Close and filter runs never overlap: both hold the exclusive lock <root>/.msv.lock (fcntl.flock; `close` takes it, and
`python -m eval.msv locked -- <command>` runs a filter run or a whole MSV round under it, LOCK_HELP). close reads every
file once, computes everything from those bytes, writes every replacement first, then re-hashes EVERY file it read
(filtered and raw) before the first replace and replaces nothing if one changed (all or nothing), and hashes each file
once more just before its own replace. A writer that ignores the lock can still land between that last check and the
rename (a few system calls): the lock is the rule, the hashes are the fallback.

Section 1 forbids selecting on the denylisted benchmarks, so every MSV scorer, runner and report reads item files only
through resolve():
  - a filtered file (<stem>_f2.jsonl) under the MSV root is read as it is, unless it holds a source sample that the
    closure drops (refused until `close` has run, e.g. after a filter run that skipped it);
  - a set derived from a filtered file (eval.devsize's low-resolution copies, eval.rotation_probe's rotated copies,
    package/compat_official.sh's picks) is read as it is when its directory's msv_source.json lists the file with a
    filtered source under the MSV root whose sha256 is still the recorded one and which holds no dropped source sample
    (write_provenance); otherwise the set is refused until it is rebuilt;
  - a raw file under the MSV root is read as its filtered copy <stem>_f2.jsonl (same checks), and refused without one;
  - any other item file (outside the MSV root, without an msv_source.json record: e.g. the compat matrix's or a smoke
    run's own copies of MSV items, which may hold items the filter dropped) is refused, unless the caller states a
    non-selection use: --non-selection compat (engine compatibility: load, parse and agreement checks) or smoke (a
    pipeline smoke run). Its result then selects no checkpoint and no data; scorers record the use in their report.
    package/compat_matrix.sh passes --non-selection compat to every runner and scorer it calls; the selection scripts
    (eval/eval_official.sh, eval_checkpoint.sh, robustness.sh, eval_devsize.sh) never pass the flag
    (tests/test_msv_filtered.py checks every shell caller).
A refusal is a ComplianceError (UnfilteredMSVError): never catch and ignore it.

Callers outside the repository (not edited; status 2026-12-04). These scripts under /home/prachh/work/mmbu run gated
modules on item COPIES outside the MSV root without --non-selection, so a rerun now stops with a refusal ('without
provenance'); rerun one only with --non-selection compat (engine, packaging and parse checks) or smoke added to each
gated call, and never select on its numbers:
  - release/trim_work/run_dry.sh, run_after.sh, run_pair.sh: package.dry_run, eval.harness_replica.run_vllm and
    eval.metadata_eval on trim_work/p1_items_50, p2_items_50 (and p1/p2_items_300 for train.trim_vocab greedy, a direct
    reader that is not gated);
  - compat/hf_runner/run_all.sh, run_q3.sh: eval.harness_replica.run_hf_official on trim_work/p1/p2_items_50.jsonl and
    compat/hf_runner/stress_p1/p2.jsonl;
  - eval/prune_ffn_smoke/run.sh: run_vllm and harness_replica.score on prune_ffn_smoke/items_first200.jsonl;
  - scratch/t2probe/run_probe.sh: run_hf and harness_replica.score on a concatenation of two smoke item files;
  - scratch/refcache/v6jobs/*.sh (the v6 chains, scheduler.sh, common.sh): they name raw MSV files (msv/v1cu/items.jsonl,
    items_det_f.jsonl, metadata_items.jsonl, new_v5.jsonl, ood_v1/*), which resolve() now reads as their filtered copies
    (or refuses while one is missing or leaks), so their numbers are not comparable with the runs made before
    2026-12-03; eval/eval_checkpoint.sh, which they call, checks its items first.

Direct readers: the modules below read MSV item files without resolve(), because they score nothing
(tests/test_msv_filtered.py keeps this list complete, so a new direct reader fails the tests):
  - package/identity_check.py `run --p1/--p2`: each item's question, task, image and Pass-2 field names go to an export
    and to its packaged copy, one request at a time; `compare` counts identical token ids between the two runs. It reads
    no answer and computes no accuracy: it checks that one fixed checkpoint was packaged without change.
  - train/trim_vocab.py `build`/`verify --msv`: every item file under the MSV root (raw and filtered) is a string corpus
    (string leaves and the prompts built from them) for the kept-token set and the proof that each corpus string
    tokenizes identically after trimming; `greedy --items` and `compare` check token identity of the source and the
    trimmed model. The strings are our own registry labels and question templates; nothing is scored or ranked, and
    the output is a lossless re-indexing of the same checkpoint.
  - package/compat_official.sh's generated compat_driver.py reads its own picks ($OUT/items, picked by its pick.py
    through resolve() and recorded with write_provenance) to measure load, strict parse rates and output agreement
    across vLLM environments; it never compares an output with a gold answer.
data_engine/msv/build_msv.py writes MSV sets (--out) from registry records and reads no item file.

  uv run python -m eval.msv resolve [--non-selection compat|smoke] <items.jsonl> [...]  # what scorers read; 1: refused
  uv run python -m eval.msv inventory [--json out.json]   # every MSV set and file: items, kind, what scorers read
  uv run python -m eval.msv leaks [--json out.json]      # the closure proof: 1 when a scored file holds a dropped case
  uv run python -m eval.msv close [--dry-run] [--wait S] [--json out.json]   # apply the closure to every filtered file
  uv run python -m eval.msv locked [--wait S] -- <command ...>   # run a filter run (or a whole round) under the lock
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from data_engine.guard import ComplianceError
from eval.harness_replica.prompts import TaskKind, route_task

MSV_ROOT = Path("/home/prachh/work/mmbu/msv")
REGISTRY = Path(__file__).resolve().parents[2] / "data_engine" / "registry" / "datasets"
SUFFIX = "_f2"                                   # msv_filter.py's default output suffix (<stem>_f2.jsonl)
PROVENANCE = "msv_source.json"                   # {"files": {"<name>": {"source", "source_sha256", "builder"}}}
FILTER_TOOL = "/home/prachh/work/mmbu/v9/msv_filter.py"
SKIP_DIRS = {"images", "panel", "work"}          # never item files: images, panel predictions, build work
NON_SELECTION = ("compat", "smoke")              # the uses that may read an item file without provenance
CLOSE_CMD = "uv run python -m eval.msv close"
LOCK_NAME = ".msv.lock"                          # <root>/.msv.lock: close and filter runs hold it exclusively (flock)
LOCK_HELP = ("run every filter run under the lock (`uv run python -m eval.msv locked -- <msv_filter.py or "
             "msv_round_v9.sh command>`), then `uv run python -m eval.msv close` once it has ended")
# Adapters that read adapter_args.holdout_groups ({own group: the other entry's group}) and how far holdout_namespace
# reaches in them: 'mapped' = only the listed groups are hashed under it and the entry's other groups keep core's key
# (data_engine/adapters/custom/promise12.py holdout_side); 'all' = every group is hashed under it when it is set
# (pediatric_ct_seg.py holdout_side). tests/test_msv_filtered.py checks both against the adapters' own functions.
HOLDOUT_GROUPS_SCOPE = {"promise12": "mapped", "pediatric_ct_seg": "all"}
# adapter_args keys that tie an entry to other entries through a map the registry entries do not hold (module docstring)
UNFOLLOWED_LINKS = {
    "holdout_mirror": "each image takes the side of its copy in the mirror entry (md5 / NCC / long-hash matches kept in "
                      "<raw>/_derived/holdout_mirror_map.json, not in the registry)",
    "crosswalk": "one side per patient from the brain-tumour crosswalk (BraTS 2021 IDs, UCSF-PDGM and UPENN-GBM patients, "
                 "msd_task01_braintumour training cases; data_engine/fetch_lists)",
    "holdout_follow": "sides follow the linked entries' held-out groups through a union-find over shared case numbers"}
# Modules that read MSV item files without resolve() (module docstring) and modules that only write them.
DIRECT_READERS = {
    "package/identity_check.py": "token identity of an export and its package; no answer read, nothing scored",
    "train/trim_vocab.py": "string corpus for the kept-token set; token identity of source and trimmed model",
}
WRITERS = {"data_engine/msv/build_msv.py": "builds MSV sets from registry records"}
_YAML = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
ARCHIVE = Path("work") / "single_concept"        # <root>/work/single_concept/<raw file>.removed: label-set rows close took
_OPTION_PREFIX = re.compile(r"^\s*[A-Za-z][\)\.]\s*")


class UnfilteredMSVError(ComplianceError):
    """An MSV set without its filtered file, a filtered file holding a source sample the closure drops, a derived set
    whose filtered source is missing or changed, or an item file without provenance read for scoring."""


@dataclass(frozen=True)
class Decision:
    kind: str                     # "filtered", "derived", "raw" (read as its filtered copy) or "unrecorded"
    read: Path | None             # the file a scorer reads; None = refused
    reason: str = ""
    code: str = ""                # refusals: no_filtered, missing, closure, stale, unrecorded


def _root(root) -> Path:
    return Path(root) if root is not None else MSV_ROOT


def is_filtered(path) -> bool:
    return Path(path).name.endswith(SUFFIX + ".jsonl")


def filtered_name(path) -> Path:
    """<stem>_f2.jsonl next to an item file (the name msv_filter.py writes); a filtered file maps to itself."""
    p = Path(path)
    return p if is_filtered(p) else p.with_name(p.stem + SUFFIX + ".jsonl")


def under_root(path, root=None) -> bool:
    p, r = Path(path).resolve(), _root(root).resolve()
    return p == r or r in p.parents


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def add_non_selection_arg(ap: argparse.ArgumentParser) -> None:
    """--non-selection {compat,smoke} for a CLI that reads MSV item files (module docstring)."""
    ap.add_argument("--non-selection", choices=NON_SELECTION, default=None,
                    help="read an item file without MSV provenance as it is, for an engine-compatibility (compat) or "
                         "smoke run whose result selects no checkpoint and no data (eval.msv); never for selection")


# --- source identity (module docstring) -------------------------------------------------------------------------------
@dataclass(frozen=True)
class Sources:
    """Source identity of a (dataset_id, group), read from the registry entries."""
    namespace: dict               # dataset_id -> the key its own groups are hashed under for the holdout side
    prefixed: dict                # dataset_id -> source namespaces its groups name as '<namespace>:<group>'
    mapped: dict                  # dataset_id -> {own group: ('entry', other dataset_id, its group) (holdout_from) |
                                  #                ('key', namespace, group) (holdout_groups)}
    problems: tuple = ()          # entries whose identity could not be derived (leaks() fails on them)
    unfollowed: dict = field(default_factory=dict)   # dataset_id -> {linked dataset_id: adapter_args key} (UNFOLLOWED_LINKS)

    def known(self, dataset_id) -> bool:
        return dataset_id in self.namespace

    def identity(self, dataset_id, group, _hops: int = 0) -> tuple:
        if isinstance(group, str):
            link = (self.mapped.get(dataset_id) or {}).get(group)
            if link is not None and _hops < 8:
                kind, key, other = link
                return self.identity(key, other, _hops + 1) if kind == "entry" else (key, other)
            for ns in self.prefixed.get(dataset_id, ()):
                if group.startswith(ns + ":"):
                    return (ns, group[len(ns) + 1:])
        return (self.namespace.get(dataset_id, dataset_id), group)


def group_of(entry: dict, relpath: str) -> str:
    """The group data_engine.adapters.core.Context.group gives a file of `entry` without a table row (adapter_args
    group_from 'image', 'parent' or 're:<regex>'; 'col:' needs a row: ValueError). Restated here rather than imported:
    core pulls in numpy and scipy, which the compat environments lack, and every runner there reads its items through
    this module (tests/test_msv_filtered.py checks both against each other)."""
    spec = (entry.get("adapter_args") or {}).get("group_from", "image")
    if spec == "image":
        return relpath
    if spec == "parent":
        return Path(relpath).parent.as_posix()
    if isinstance(spec, str) and spec.startswith("re:"):
        m = re.search(spec[3:], relpath)
        if not m:
            raise ValueError(f"group regex {spec[3:]!r} did not match {relpath!r}")
        return m.groupdict().get("g") or m.group(0)
    raise ValueError(f"group_from {spec!r} needs a table row")


def core_key(entry: dict) -> str:
    """The key data_engine.adapters.core.Context.assign hashes a group under: the download group, else the entry id."""
    return str((entry.get("source") or {}).get("download_group") or entry["id"])


def adapter_module(entry: dict) -> str:
    """The name of the custom adapter module of `entry` (core.get_adapter: adapter_args.module, else the module named
    after the download group or the entry id)."""
    a = entry.get("adapter_args") or {}
    return str(a.get("module") or core_key(entry)).rsplit(".", 1)[-1]


def _names(value) -> list[str]:
    return [str(value)] if isinstance(value, str) else [str(v) for v in (value or [])]


def _crosswalk_entry(registry_dir: Path, name: str) -> str:
    """The registry entry whose training cases a brain-tumour crosswalk ties to its patients (its msd01_cache dir is
    compact/<entry id>); ValueError when the file does not say."""
    doc = json.loads((registry_dir.resolve().parents[1] / "fetch_lists" / name).read_text())
    return Path(str(doc["sources"]["msd01_cache"]["dir"])).name


def load_sources(registry=None) -> Sources:
    """Sources of every registry entry (data_engine/registry/datasets/*.yaml, or `registry`); YAML and the standard
    library only."""
    d = Path(registry) if registry is not None else REGISTRY
    entries = {}
    for p in sorted(d.glob("*.yaml")):
        e = yaml.load(p.read_text(encoding="utf-8"), Loader=_YAML)
        if isinstance(e, dict) and e.get("id"):
            entries[str(e["id"])] = e
    namespace, prefixed, mapped, problems = {}, {}, {}, []
    links: dict = defaultdict(dict)
    families: dict = defaultdict(set)                                  # crosswalk file -> its entries

    def link(a: str, b: str, why: str) -> None:
        """a and b share images or patients through a map the registry does not hold (UNFOLLOWED_LINKS); _families closes
        the links and drops the pairs of one download group (one group space, which the identity follows itself)."""
        if a in entries and b in entries and a != b:
            links[a][b] = links[b][a] = why

    for i, e in entries.items():
        a = e.get("adapter_args") or {}
        ns = a.get("holdout_namespace")
        own = core_key(e)
        groups = a.get("holdout_groups") or {}
        scope = HOLDOUT_GROUPS_SCOPE.get(adapter_module(e))
        if groups and not ns:
            problems.append(f"{i}: adapter_args.holdout_groups without holdout_namespace (the adapter refuses it)")
        elif groups and scope is None:
            problems.append(f"{i}: adapter_args.holdout_groups is read by adapter {adapter_module(e)!r}, whose "
                            "holdout_namespace scope eval.msv does not know (add it to HOLDOUT_GROUPS_SCOPE)")
        elif groups:
            mapped.setdefault(i, {}).update({str(g): ("key", str(ns), str(o)) for g, o in groups.items()})
        namespace[i] = own if groups and scope != "all" else str(ns or own)
        pre = set()
        if ns and a.get("source_entries"):
            pre.add(str(ns))
        if isinstance(a.get("sources"), dict):
            pre |= {str(v["holdout_namespace"]) for v in a["sources"].values()
                    if isinstance(v, dict) and v.get("holdout_namespace")}
        if a.get("ead2020_copies"):
            pre.add(str(a.get("ead2020_namespace") or "ead2020"))
        if pre:
            prefixed[i] = tuple(sorted(pre))
        hf = a.get("holdout_from")
        if hf:
            try:
                other = entries[str(hf["entry"])]
                mapped.setdefault(i, {}).update({
                    str(own_case): ("entry", str(hf["entry"]), group_of(other, str(hf["image"]).format(case=case)))
                    for own_case, case in hf["cases"].items()})
            except Exception as ex:                                   # noqa: BLE001  (reported, fails the proof)
                problems.append(f"{i}: adapter_args.holdout_from gives no source identity ({type(ex).__name__}: {ex})")
        for m in _names(a.get("holdout_mirror")):
            if m not in entries:
                problems.append(f"{i}: adapter_args.holdout_mirror names {m!r}, which the registry lacks")
            link(i, m, "holdout_mirror")
        follow = a.get("holdout_follow")
        for m in _names(follow.get("entries") if isinstance(follow, dict) else None):
            if m not in entries:
                problems.append(f"{i}: adapter_args.holdout_follow names {m!r}, which the registry lacks")
            link(i, m, "holdout_follow")
        if a.get("crosswalk"):
            families[str(a["crosswalk"])].add(i)
        by_source = a.get("holdout_by_source")
        if isinstance(by_source, dict):
            for s in _names(a.get("sources")) if isinstance(a.get("sources"), list) else []:
                if str(by_source.get(s)) != namespace[i]:
                    problems.append(f"{i}: source {s!r} is hashed under {by_source.get(s)!r} (holdout_by_source), not "
                                    f"under the entry's own key {namespace[i]!r}; a row does not record its source")
    for name, members in sorted(families.items()):
        try:
            members = members | {_crosswalk_entry(d, name)}
        except Exception as ex:                                       # noqa: BLE001  (reported, fails the proof)
            problems.append(f"crosswalk {name} ({', '.join(sorted(members))}): the entry of its MSD Task01 cases "
                            f"cannot be read ({type(ex).__name__}: {ex})")
        for x in sorted(members):
            for y in sorted(members):
                link(x, y, "crosswalk")
    return Sources(namespace, prefixed, mapped, tuple(problems), _families(entries, namespace, links))


def _families(entries: dict, namespace: dict, links: dict) -> dict:
    """The links the identity cannot follow, closed into families: an entry tied to a member directly, through another
    member (kvasir_v2 and kvasir_seg both copy hyperkvasir images) or through the identity (the same download group or
    holdout namespace as a member) is tied to every member of another download group, with the family's adapter_args
    keys as the reason."""
    parent = {x: x for x in links}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a in sorted(links):
        for b in sorted(links[a]):
            parent[find(a)] = find(b)
    comps: dict = defaultdict(set)
    for x in parent:
        comps[find(x)].add(x)
    out: dict = defaultdict(dict)
    for comp in comps.values():
        keys = {core_key(entries[x]) for x in comp} | {namespace[x] for x in comp}
        comp = comp | {y for y in entries if core_key(entries[y]) in keys or namespace[y] in keys}
        why = "+".join(sorted({w for x in comp for w in links.get(x, {}).values()}))
        for x in sorted(comp):
            for y in sorted(comp):
                if core_key(entries[x]) != core_key(entries[y]):
                    out[x][y] = links.get(x, {}).get(y, why)
    return {k: dict(v) for k, v in out.items()}


def _registry_fingerprint(d: Path) -> tuple:
    out = []
    for p in sorted(d.glob("*.yaml")):
        st = p.stat()
        out.append((p.name, st.st_size, st.st_mtime_ns))
    return tuple(out)


_SOURCES: dict = {}


def sources(registry=None) -> Sources:
    """load_sources, cached per registry directory until one of its files changes."""
    d = (Path(registry) if registry is not None else REGISTRY).resolve()
    fp = _registry_fingerprint(d)
    hit = _SOURCES.get(d)
    if hit is None or hit[0] != fp:
        hit = _SOURCES[d] = (fp, load_sources(d))
    return hit[1]


# --- group closure ----------------------------------------------------------------------------------------------------
def group_key(row: dict) -> tuple:
    """The unit the reference filter drops: (dataset_id, group), i.e. one patient or case of one dataset."""
    return (row.get("dataset_id"), row.get("group"))


def _parse(data: bytes) -> list[tuple[bytes, dict]]:
    """(line bytes with their newline, row) for every non-empty line of JSONL bytes; lines end only at b'\\n'."""
    out = []
    for line in data.split(b"\n"):
        if line.strip():
            out.append((line + b"\n", json.loads(line)))
    return out


def _lines(path) -> list[tuple[bytes, dict]]:
    return _parse(Path(path).read_bytes())


def _set_name(rel: Path) -> str:
    if rel.parent != Path("."):
        return rel.parent.as_posix()
    stem = rel.stem
    return stem[: -len(SUFFIX)] if stem.endswith(SUFFIX) else stem


def set_of(path, root=None) -> str:
    """The MSV set of a file under the root: its directory, or for a file in the root itself its stem without _f2."""
    r = _root(root).resolve()
    return _set_name(Path(path).resolve().relative_to(r))


@dataclass(frozen=True)
class Pair:
    set: str
    raw: Path
    filtered: Path


@dataclass(frozen=True)
class Closure:
    root: Path
    pairs: tuple[Pair, ...]
    dropped: dict                 # source identity -> frozenset of the sets whose filtered file dropped a group of it
    groups: dict                  # (dataset_id, group) a filtered file dropped -> frozenset of those sets
    sources: Sources
    exposed: dict = field(default_factory=dict)   # dataset_id -> sorted dropped groups 'd:g' of entries linked to it
                                                  # through a link the identity cannot follow (UNFOLLOWED_LINKS)

    def key(self, row: dict) -> tuple:
        """The source identity of a row (module docstring)."""
        return self.sources.identity(row.get("dataset_id"), row.get("group"))


def pairs(root=None, files=None) -> list[Pair]:
    """Every (raw item file, its <stem>_f2.jsonl) under the root (`files`: the item files to consider, default every
    one on disk); derived sets and raw files without a filtered copy are not pairs."""
    r = _root(root).resolve()
    have = set(item_files(r)) if files is None else set(files)
    out = []
    for p in sorted(have):
        if is_filtered(p) or provenance(p) is not None:
            continue
        f = filtered_name(p)
        if f in have:
            out.append(Pair(_set_name(p.relative_to(r)), p, f))
    return out


def _reader(snapshot):
    """Rows of a file: from `snapshot` (path -> bytes read once) when it holds the file, else from disk."""
    return (lambda p: _parse(snapshot[p]) if p in snapshot else _lines(p)) if snapshot else _lines


def pair_dropped(pair: Pair, read=_lines) -> set:
    """(dataset_id, group) keys of the raw file that its filtered file no longer holds at all."""
    return ({group_key(row) for _, row in read(pair.raw)}
            - {group_key(row) for _, row in read(pair.filtered)})


def build_closure(root=None, snapshot: dict | None = None) -> Closure:
    r = _root(root).resolve()
    read = _reader(snapshot)
    ps = tuple(pairs(r, None if snapshot is None else [p for p in snapshot]))
    groups: dict = defaultdict(set)
    for pr in ps:
        for k in pair_dropped(pr, read):
            groups[k].add(pr.set)
    src = sources()
    dropped: dict = defaultdict(set)
    exposed: dict = defaultdict(set)
    for k, sets in groups.items():
        dropped[src.identity(k[0], k[1])] |= sets
        for other in src.unfollowed.get(k[0], ()):
            exposed[other].add(f"{k[0]}:{k[1]}")
    return Closure(r, ps, {k: frozenset(v) for k, v in dropped.items()}, {k: frozenset(v) for k, v in groups.items()},
                   src, {k: sorted(v) for k, v in exposed.items()})


_CACHE: dict = {}


def _fingerprint(root: Path) -> tuple:
    out = []
    for p in item_files(root):
        st = p.stat()
        out.append((str(p), st.st_size, st.st_mtime_ns, st.st_ino))
    return tuple(out)


def closure(root=None) -> Closure:
    """build_closure, cached per root until an item file under it or the registry changes."""
    r = _root(root).resolve()
    fp = _fingerprint(r)
    src = sources()
    hit = _CACHE.get(r)
    if hit is None or hit[0] != fp or hit[1].sources is not src:
        hit = _CACHE[r] = (fp, build_closure(r))
    return hit[1]


def drop_keys(path, cl: Closure) -> set:
    """The source identities to remove from a filtered file: every one the closure drops (any file, set or dataset)."""
    return set(cl.dropped)


def held_dropped(path, root=None) -> list[tuple]:
    """(id, (dataset_id, group), source identity) of every row of `path` whose source sample the closure drops."""
    cl = closure(root)
    keys = drop_keys(path, cl)
    out = []
    for _, row in _lines(path):
        k = cl.key(row)
        if k in keys:
            out.append((row.get("id"), group_key(row), k))
    return out


def held_exposed(path, root=None) -> list[tuple]:
    """(id, dataset_id) of every row of `path` whose dataset is linked to a dropped group through a link the identity
    cannot follow (UNFOLLOWED_LINKS): the closure cannot tell whether such a row is the dropped case."""
    cl = closure(root)
    if not cl.exposed:
        return []
    return [(row.get("id"), row.get("dataset_id")) for _, row in _lines(path) if row.get("dataset_id") in cl.exposed]


def _exposed_refusal(f: Path, rows: list, root) -> str:
    cl = closure(root)
    by_ds = dict(Counter(ds for _, ds in rows).most_common())
    drops = sorted({g for ds in by_ds for g in cl.exposed[ds]})
    why = sorted({cl.sources.unfollowed[g.split(":", 1)[0]][ds] for ds in by_ds for g in cl.exposed[ds]
                  if ds in cl.sources.unfollowed.get(g.split(":", 1)[0], {})})
    return (f"{f}: holds {len(rows)} rows of {by_ds}, entries linked to the dropped group(s) {drops} through "
            f"adapter_args {', '.join(why)} ({'; '.join(UNFOLLOWED_LINKS.get(w, w) for w in why)}), a link the closure "
            "cannot follow (eval.msv UNFOLLOWED_LINKS): it cannot tell whether these rows are the dropped case. Refused "
            "until a person checks them against that case and decides (CLAUDE.md escalation; docs/compliance.md "
            "section 4 drops the whole case)")


def _closure_refusal(f: Path, held: list, root) -> str:
    cl = closure(root)
    sets = sorted({s for _, _, k in held for s in cl.dropped[k]})
    by_ds = dict(Counter(g[0] for _, g, _ in held).most_common())
    sib = sum(1 for _, g, _ in held if g not in cl.groups)
    return (f"{f}: holds {len(held)} rows of {len({k for _, _, k in held})} source samples {by_ds} that the reference "
            f"filter dropped from a filtered file under the MSV root (set(s) {', '.join(sets)})"
            + (f", {sib} of them through a sibling dataset built from the same source" if sib else "")
            + f". A case dropped in one file is dropped from every filtered file and from every dataset built from it "
              f"(docs/compliance.md section 4: the whole case): run `{CLOSE_CMD}` before scoring")


# --- single-concept mask items (module docstring) ---------------------------------------------------------------------
def label_set_item(row: dict) -> bool:
    """A mask-grounded Pass-1 item whose reference names more than one label: its task routes to segmentation
    (eval.harness_replica.prompts.route_task), and its answer is none of its options (build_msv lists every label of a
    set as an option of its own) and holds several comma-separated parts. A one-label answer that holds a comma (e.g.
    'transition zone, central zone and anterior stroma') is an option, so it stays."""
    task = row.get("task")
    if not isinstance(task, str) or route_task(task) is not TaskKind.SEG_MULTI:
        return False
    answer = str(row.get("answer") or "").strip()
    if answer in {_OPTION_PREFIX.sub("", str(o)).strip() for o in row.get("options") or []}:
        return False                               # one label, listed as an option (it may hold a comma)
    return sum(1 for part in answer.split(",") if part.strip()) > 1


def held_label_sets(path) -> list[tuple]:
    """(id, dataset_id) of every label-set mask item of `path`."""
    return [(row.get("id"), row.get("dataset_id")) for _, row in _lines(path) if label_set_item(row)]


def _label_set_refusal(f: Path, rows: list) -> str:
    by_ds = dict(Counter(ds for _, ds in rows).most_common())
    return (f"{f}: holds {len(rows)} mask-grounded items whose reference is a label set {by_ds}. The organizers judge a "
            "mask-grounded item as a single label (reply of 2026-12-04, docs/office_hours_log.md), so these items leave "
            "selection")


# --- what a scorer may read -------------------------------------------------------------------------------------------
def provenance(path) -> dict | None:
    """The msv_source.json entry of a derived item file, or None when its directory records none for it."""
    p = Path(path)
    rec = p.parent / PROVENANCE
    if not rec.is_file():
        return None
    return (json.loads(rec.read_text()).get("files") or {}).get(p.name)


def _derived(path, root=None) -> tuple[Path | None, str]:
    """(validated filtered source, '') of a derived item file, (None, '') when it is not one, (None, reason) when its
    record does not hold."""
    entry = provenance(path)
    if entry is None:
        return None, ""
    src = Path(str(entry.get("source") or ""))
    if not is_filtered(src) or not under_root(src, root):
        return None, f"{path}: derived from {src}, which is not a filtered MSV file under {_root(root)}"
    if not src.is_file():
        return None, f"{path}: its filtered source {src} is missing"
    if sha256(src) != entry.get("source_sha256"):
        return None, (f"{path}: its filtered source {src} changed after the set was built (re-filtered or closed?); "
                      "rebuild the set from the current filtered file")
    held = held_dropped(src, root)
    if held:
        return None, (f"{path}: built from a filtered file that holds source samples dropped elsewhere. "
                      + _closure_refusal(src, held, root) + ", then rebuild the set")
    own = held_dropped(path, root)
    if own:
        return None, (f"{path}: holds {len(own)} rows of source samples that the closure drops although its source "
                      f"{src} does not (built from an older version of it?); rebuild the set from the current filtered "
                      "file")
    exposed = held_exposed(path, root)
    if exposed:
        return None, f"{path}: derived set. " + _exposed_refusal(path, exposed, root)
    own_sets = held_label_sets(path)
    if own_sets:
        return None, (f"{path}: derived set. " + _label_set_refusal(path, own_sets)
                      + ": rebuild the set from the closed filtered file")
    return src, ""


def _read_filtered(f: Path, kind: str, root) -> Decision:
    if not f.is_file():
        return Decision(kind, None, f"{f}: no such filtered file", "missing")
    held = held_dropped(f, root)
    if held:
        return Decision(kind, None, _closure_refusal(f, held, root), "closure")
    exposed = held_exposed(f, root)
    if exposed:
        return Decision(kind, None, _exposed_refusal(f, exposed, root), "unfollowed")
    sets = held_label_sets(f)
    if sets:
        return Decision(kind, None, _label_set_refusal(f, sets) + f": run `{CLOSE_CMD}` before scoring", "label_set")
    return Decision(kind, f)


def decide(path, root=None, non_selection: str | None = None) -> Decision:
    """What an MSV scorer may read for `path` (module docstring); never raises for a refusal."""
    if non_selection is not None and non_selection not in NON_SELECTION:
        raise ValueError(f"non_selection must be one of {NON_SELECTION}, not {non_selection!r}")
    p = Path(path)
    inside = under_root(p, root)
    if inside and is_filtered(p):
        return _read_filtered(p, "filtered", root)
    src, why = _derived(p, root)
    if src is not None:
        return Decision("derived", p)
    if why:
        return Decision("derived", None, why, "stale")
    if inside:
        f = filtered_name(p)
        if f.is_file():
            return _read_filtered(f, "raw", root)
        return Decision("raw", None, (
            f"{p}: MSV set without its filtered file {f.name}. docs/compliance.md section 1 forbids selecting on the "
            f"denylisted benchmarks, so MSV items are scored only after the reference filter: run {FILTER_TOOL} "
            f"<report.json> <items.jsonl> (all reference files, suffix _f2), then `{CLOSE_CMD}`"), "no_filtered")
    if non_selection is not None:
        return Decision("unrecorded", p, f"{p}: read as it is for a {non_selection} run (selects nothing)")
    return Decision("unrecorded", None, (
        f"{p}: an item file outside the MSV root ({_root(root)}) without provenance (no {PROVENANCE} record naming "
        "the filtered MSV file it was derived from). Such a copy may hold items that the reference filter dropped, and "
        "docs/compliance.md section 1 forbids selecting on them: score the filtered MSV file or a set derived from it "
        "(eval.msv.write_provenance), or pass --non-selection compat|smoke for an engine-compatibility or smoke run "
        "whose result selects no checkpoint and no data"), "unrecorded")


def resolve(path, root=None, non_selection: str | None = None) -> Path:
    """The file an MSV scorer, runner or report reads for `path`; UnfilteredMSVError when it may not (module
    docstring). `non_selection` (compat or smoke) admits an item file without provenance, and only that."""
    d = decide(path, root, non_selection)
    if d.read is None:
        raise UnfilteredMSVError(d.reason)
    if d.read != Path(path):
        print(f"eval.msv: {path} -> {d.read} (filtered copy)", file=sys.stderr)
    elif d.kind == "unrecorded":
        print(f"eval.msv: {path} read without MSV provenance for a {non_selection} run: not for any selection",
              file=sys.stderr)
    return d.read


def require_derived(path, root=None) -> Path:
    """The filtered source of a derived item file (eval.devsize, eval.rotation_probe); refuses a set without a valid
    msv_source.json record, e.g. one built before 2026-12-03 or from a raw file."""
    src, why = _derived(path, root)
    if src is None:
        raise UnfilteredMSVError(why or f"{path}: no {PROVENANCE} record: a set derived from MSV items is scored only "
                                        "when it was built from a filtered file; rebuild it")
    return src


def write_provenance(directory, files: dict[str, str | os.PathLike], builder: str, root=None) -> Path:
    """Record in <directory>/msv_source.json that each derived item file (name -> filtered source) was built from that
    filtered file (with its sha256); existing records of other files are kept. A source must be a filtered file under
    the MSV root that resolve() reads as it is."""
    rec = Path(directory) / PROVENANCE
    data = json.loads(rec.read_text()) if rec.is_file() else {"files": {}}
    for name, src in sorted(files.items()):
        src = Path(src)
        d = decide(src, root) if is_filtered(src) else None
        if d is None or d.kind != "filtered" or d.read is None:
            raise UnfilteredMSVError(f"{name}: source {src} is not an existing filtered MSV file that scorers read"
                                     + (f" ({d.reason})" if d is not None and d.reason else ""))
        data["files"][name] = {"source": str(src), "source_sha256": sha256(src), "builder": builder}
    tmp = rec.with_name(rec.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    tmp.replace(rec)
    return rec


def read_items(path, root=None, non_selection: str | None = None) -> list[dict]:
    """Rows of the file resolve() names for `path`."""
    with open(resolve(path, root, non_selection)) as f:
        return [json.loads(line) for line in f if line.strip()]


# --- inventory --------------------------------------------------------------------------------------------------------
def item_files(root=None) -> list[Path]:
    """Every item file (*.jsonl) under the MSV root; image folders, panel predictions and build work are skipped."""
    r = _root(root)
    out = []
    for d, dirs, files in os.walk(r):
        dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS)
        out += [Path(d) / f for f in files if f.endswith(".jsonl")]
    return sorted(out)


def _count(path: Path) -> tuple[int, int]:
    """(rows, unique ids)."""
    ids = [row.get("id") for _, row in _lines(path)]
    return len(ids), len(set(ids))


REFUSED_TEXT = {"no_filtered": "no filtered file", "missing": "filtered file missing",
                "closure": "holds dropped source samples: run close", "stale": "derived set stale",
                "unrecorded": "no provenance", "unfollowed": "linked to a dropped case outside the identity: ask",
                "label_set": "holds label-set mask items: run close"}


def inventory(root=None) -> list[dict]:
    """One row per item file: set, file, items, unique ids, kind and what MSV scorers read for it (or the refusal)."""
    r = _root(root)
    rows = []
    for p in item_files(r):
        rel = p.relative_to(r)
        n, uniq = _count(p)
        d = decide(p, r)
        row = {"set": _set_name(rel), "file": rel.as_posix(), "items": n, "unique_ids": uniq, "kind": d.kind}
        if d.read is None:
            row.update(scorers_read=None, refused=d.reason, refused_code=d.code)
        else:
            row["scorers_read"] = d.read.relative_to(r).as_posix() if under_root(d.read, r) else str(d.read)
            row["scorers_read_items"] = n if d.read == p else _count(d.read)[0]
        rows.append(row)
    return rows


def format_inventory(rows: list[dict]) -> str:
    lines = [f"{'set':<22} {'file':<42} {'items':>6}  scorers read"]
    for r in rows:
        if r["scorers_read"] is None:
            what = f"REFUSED ({REFUSED_TEXT.get(r.get('refused_code'), 'refused')})"
        elif r["scorers_read"] == r["file"]:
            what = f"this file ({r['kind']})"
        else:
            what = f"{r['scorers_read']} ({r['scorers_read_items']})"
        lines.append(f"{r['set']:<22} {r['file']:<42} {r['items']:>6}  {what}")
    refused = sorted({r["set"] for r in rows if r["scorers_read"] is None})
    lines.append(f"{len(rows)} item files in {len({r['set'] for r in rows})} sets; sets with a refused file: "
                 f"{len(refused)}")
    return "\n".join(lines)


# --- the closure proof and the closure itself -------------------------------------------------------------------------
def _canon(row: dict) -> str:
    return json.dumps(row, sort_keys=True, ensure_ascii=False)


def pair_problems(cl: Closure, snapshot: dict | None = None) -> list[dict]:
    """Pairs whose filtered file holds a row its raw file does not (the raw file changed after filtering): the dropped
    groups read off such a pair are not the filter's, so `close` refuses to run on them."""
    read = _reader(snapshot)
    out = []
    for pr in cl.pairs:
        raw = Counter(_canon(row) for _, row in read(pr.raw))
        extra = Counter(_canon(row) for _, row in read(pr.filtered)) - raw
        if extra:
            out.append({"set": pr.set, "raw": str(pr.raw), "filtered": str(pr.filtered),
                        "rows_not_in_raw": sum(extra.values())})
    return out


def _scored_files(r: Path) -> list[tuple[Path, str, str]]:
    """(file, kind, set it belongs to for the closure) of every item file under the root that a scorer may read as it
    is: filtered files, and derived sets whose record still matches its source (a derived set belongs to its source's
    set). Raw files are read as their filtered copy, which is listed itself; a derived set whose source changed is
    refused anyway ('stale')."""
    out = []
    for p in item_files(r):
        if is_filtered(p):
            out.append((p, "filtered", _set_name(p.relative_to(r))))
            continue
        entry = provenance(p)
        if entry is not None:
            src = Path(str(entry.get("source") or ""))
            current = (is_filtered(src) and under_root(src, r) and src.is_file()
                       and sha256(src) == entry.get("source_sha256"))
            out.append((p, "derived" if current else "stale", set_of(src, r) if under_root(src, r) else "?"))
    return out


def leaks(root=None) -> dict:
    """The closure proof: for every scored file under the root the rows of source samples that a filtered file dropped
    (in its own set: cross-file; only in other sets: cross-set; reached only through another dataset of the same source:
    sibling rows), the rows of entries tied to a dropped group by a link the identity cannot follow (unfollowed rows,
    UNFOLLOWED_LINKS), how many samples span several sets and datasets, the raw/filtered pairs that are inconsistent,
    and the dataset ids the registry lacks. ok = no such row in a scored file, no unfollowed row, no inconsistent pair,
    no unknown dataset id and no registry problem. Derived sets whose source changed are listed as stale (scorers
    refuse them until they are rebuilt) and not counted."""
    r = _root(root).resolve()
    cl = build_closure(r)
    src = cl.sources
    files = []
    scored = _scored_files(r)
    unknown: Counter = Counter()
    exposure: dict = defaultdict(Counter)                             # dataset_id -> {file: rows} (unfollowed links)
    for p, kind, own in scored:
        rows = _lines(p)
        held = []
        unf = 0
        for _, row in rows:
            if not src.known(row.get("dataset_id")):
                unknown[row.get("dataset_id")] += 1
            k = cl.key(row)
            if k in cl.dropped:
                held.append((row.get("id"), group_key(row), k))
            elif row.get("dataset_id") in cl.exposed:
                unf += 1
                if kind != "stale":
                    exposure[row.get("dataset_id")][p.relative_to(r).as_posix()] += 1
        own_rows = [h for h in held if own in cl.dropped[h[2]]]
        files.append({"set": _set_name(p.relative_to(r)), "file": p.relative_to(r).as_posix(), "kind": kind,
                      "rows": len(rows), "leak_rows": len(held), "leak_samples": len({k for _, _, k in held}),
                      "cross_file_rows": len(own_rows), "cross_set_rows": len(held) - len(own_rows),
                      "sibling_rows": sum(1 for _, g, _ in held if g not in cl.groups), "unfollowed_rows": unf,
                      "leak_by_dataset": dict(Counter(g[0] for _, g, _ in held).most_common()),
                      "label_set_rows": sum(1 for _, row in rows if label_set_item(row))})
    for pr in cl.pairs:
        for _, row in _lines(pr.raw):
            if not src.known(row.get("dataset_id")):
                unknown[row.get("dataset_id")] += 1
    # source samples that span sets and datasets: every item file under the root, the refused ones included
    owners: dict = defaultdict(set)
    datasets: dict = defaultdict(set)
    read_as_is = {p for p, kind, _ in scored if kind != "stale"}
    set_for = {p: own for p, kind, own in scored if kind != "stale"}       # a derived set counts as its source's set
    in_scored: dict = defaultdict(set)
    for p in item_files(r):
        s = set_for.get(p) or _set_name(p.relative_to(r))
        for _, row in _lines(p):
            k = cl.key(row)
            owners[k].add(s)
            datasets[k].add(row.get("dataset_id"))
            if p in read_as_is:
                in_scored[k].add(s)
    elsewhere = {k: owners.get(k, set()) - set(v) for k, v in cl.dropped.items()}
    elsewhere = {k: v for k, v in elsewhere.items() if v}
    elsewhere_scored = {k: in_scored.get(k, set()) - set(cl.dropped[k]) for k in elsewhere}
    elsewhere_scored = {k: v for k, v in elsewhere_scored.items() if v}
    problems = pair_problems(cl)
    total = sum(f["leak_rows"] for f in files if f["kind"] != "stale")
    label_sets = sum(f["label_set_rows"] for f in files if f["kind"] != "stale")
    multi = {k: v for k, v in datasets.items() if len(v) > 1}
    return {
        "root": str(r), "pairs": len(cl.pairs), "sets_with_pairs": len({pr.set for pr in cl.pairs}),
        "dropped_groups": len(cl.groups), "dropped_samples": len(cl.dropped),
        "dropped_by_set": dict(Counter(s for v in cl.dropped.values() for s in v).most_common()),
        "dropped_samples_in_several_datasets": [
            {"source": list(k), "datasets": sorted(map(str, datasets.get(k, ()))),
             "dropped_as": sorted(f"{g[0]}:{g[1]}" for g in cl.groups if src.identity(g[0], g[1]) == k)}
            for k in sorted(cl.dropped, key=str) if len(datasets.get(k, ())) > 1],
        "files": files, "leak_rows": total,
        "cross_file_leak_rows": sum(f["cross_file_rows"] for f in files if f["kind"] != "stale"),
        "cross_set_leak_rows": sum(f["cross_set_rows"] for f in files if f["kind"] != "stale"),
        "sibling_leak_rows": sum(f["sibling_rows"] for f in files if f["kind"] != "stale"),
        "stale_derived_files": [f["file"] for f in files if f["kind"] == "stale"],
        "spans": {"samples": len(owners), "samples_in_several_sets": sum(1 for v in owners.values() if len(v) > 1),
                  "samples_in_several_datasets": len(multi),
                  "dropped_samples_in_other_sets": len(elsewhere),
                  "dropped_samples_in_other_sets_scored_files": len(elsewhere_scored),
                  "examples": [{"source": list(k), "dropped_in": sorted(cl.dropped[k]), "also_in": sorted(v),
                                "also_in_scored": sorted(elsewhere_scored.get(k, ()))}
                               for k, v in sorted(elsewhere.items(), key=lambda kv: str(kv[0]))[:20]]},
        "unknown_datasets": dict(unknown.most_common()), "registry_problems": list(src.problems),
        "inconsistent_pairs": problems,
        "unfollowed_exposure": [
            {"dataset": ds, "linked_dropped_groups": cl.exposed[ds], "rows_in_scored_files": sum(fs.values()),
             "files": dict(sorted(fs.items()))} for ds, fs in sorted(exposure.items())],
        "unfollowed_links": {ds: dict(sorted(v.items())) for ds, v in sorted(src.unfollowed.items())},
        "label_set_rows": label_sets,
        "ok": total == 0 and not problems and not unknown and not src.problems and not exposure and label_sets == 0,
    }


def format_leaks(rep: dict) -> str:
    lines = [f"{'set':<22} {'file':<42} {'kind':<8} {'rows':>6} {'leaks':>6}  (cross-file / cross-set; sibling)"]
    for f in rep["files"]:
        note = "  [stale: scorers refuse it until it is rebuilt]" if f["kind"] == "stale" else ""
        note += f"  [{f['label_set_rows']} label-set mask items]" if f.get("label_set_rows") else ""
        lines.append(f"{f['set']:<22} {f['file']:<42} {f['kind']:<8} {f['rows']:>6} {f['leak_rows']:>6}  "
                     f"({f['cross_file_rows']} / {f['cross_set_rows']}; {f['sibling_rows']}){note}")
    sp = rep["spans"]
    lines += [
        f"{rep['pairs']} raw/filtered pairs in {rep['sets_with_pairs']} sets; {rep['dropped_groups']} dropped groups = "
        f"{rep['dropped_samples']} dropped source samples (by set: {rep['dropped_by_set']}); dropped samples held by "
        f"several datasets: {len(rep['dropped_samples_in_several_datasets'])}",
        f"scored files: {len(rep['files'])}; rows of dropped source samples in them: {rep['leak_rows']} (cross-file "
        f"{rep['cross_file_leak_rows']}, cross-set {rep['cross_set_leak_rows']}; through a sibling dataset "
        f"{rep['sibling_leak_rows']})",
        f"source samples in several sets: {sp['samples_in_several_sets']} of {sp['samples']}; in several datasets: "
        f"{sp['samples_in_several_datasets']}; dropped samples that another set also holds: "
        f"{sp['dropped_samples_in_other_sets']} (in a file scorers read: "
        f"{sp['dropped_samples_in_other_sets_scored_files']})",
        f"dataset ids without a registry entry (siblings cannot be followed): {rep['unknown_datasets'] or 'none'}; "
        f"registry problems: {rep['registry_problems'] or 'none'}",
        f"inconsistent raw/filtered pairs: {len(rep['inconsistent_pairs'])}",
        f"links the identity cannot follow: {len(rep['unfollowed_links'])} entries; rows of a linked entry next to a "
        f"dropped group (ask before scoring): "
        + (", ".join(f"{x['dataset']} {x['rows_in_scored_files']} (dropped {x['linked_dropped_groups']})"
                     for x in rep["unfollowed_exposure"]) or "none"),
        f"label-set mask items in scored files (one label per mask item, organizer reply 2026-12-04; run close): "
        f"{rep['label_set_rows']}",
        "MSV-LEAKS-OK" if rep["ok"] else "MSV-LEAKS-FOUND"]
    return "\n".join(lines)


class MSVBusyError(UnfilteredMSVError):
    """Another close or a filter run holds the MSV root's lock (<root>/.msv.lock)."""


@contextmanager
def root_lock(root=None, wait: float = 0.0):
    """Hold the exclusive lock <root>/.msv.lock (fcntl.flock, released when the descriptor closes, also if the process
    dies) for a close or a filter run; MSVBusyError when another holder keeps it for longer than `wait` seconds."""
    path = _root(root) / LOCK_NAME
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o664)
    try:
        deadline = time.monotonic() + max(0.0, float(wait))
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise MSVBusyError(f"{path} is held by another close or a filter run (eval.msv locked): nothing was "
                                       "read or written; run again once it has ended (or pass --wait SECONDS)") from None
                time.sleep(0.2)
        yield path
    finally:
        os.close(fd)


def _sha_now(path: Path) -> str | None:
    try:
        return sha256(path)
    except FileNotFoundError:
        return None


def _snapshot(r: Path) -> dict:
    """path -> bytes of every filtered file under the root and of every raw file with a filtered copy, each read once:
    `close` computes the closure and every rewrite from these bytes and replaces a file only while it still has them."""
    snap = {}
    for p in item_files(r):
        if is_filtered(p) or filtered_name(p).is_file():
            snap[p] = p.read_bytes()
    return snap


def close(root=None, dry_run: bool = False, wait: float = 0.0) -> dict:
    """Drop every source sample the closure drops from every filtered file under the root (kept lines byte for byte, mode
    kept, atomic replace; files with nothing to drop are left untouched) and return the per-file rows before and after.
    Label-set mask items (label_set_item) leave every filtered file too, and the raw file's label-set rows of the groups
    its filter kept leave the raw file (archived under <root>/work/single_concept/; module docstring); a pair's raw file
    is replaced before its filtered file. Runs under the root's lock (root_lock: MSVBusyError while a filter run or
    another close holds it; `wait` seconds of patience). Every file is read once, before anything is computed, and the
    closure and the kept lines come from those bytes. All replacements are written first; then EVERY file read (filtered
    and raw) is hashed again and, if one no longer has the bytes read, nothing is replaced (all or nothing); each file
    is hashed once more just before its own replace. A writer ignoring the lock can still land between that last check
    and the rename (module docstring). Refuses when a raw/filtered pair is inconsistent. Idempotent: the closure of the
    result is the same."""
    r = _root(root).resolve()
    with root_lock(r, wait):
        snap = _snapshot(r)
        digest = {p: hashlib.sha256(b).hexdigest() for p, b in snap.items()}
        cl = build_closure(r, snap)
        problems = pair_problems(cl, snap)
        if problems:
            raise UnfilteredMSVError(f"inconsistent raw/filtered pairs (re-filter them first): {problems}")
        raw_of = {pr.filtered: pr.raw for pr in cl.pairs}
        files, plan, archive = [], [], {}
        for f in sorted(p for p in snap if is_filtered(p)):
            own = _set_name(f.relative_to(r))
            keys = drop_keys(f, cl)
            lines = [(t, row, cl.key(row)) for t, row in _parse(snap[f])]
            keep = [t for t, row, k in lines if k not in keys and not label_set_item(row)]
            gone = [(row, k) for _, row, k in lines if k in keys]
            sets = [(t, row) for t, row, k in lines if k not in keys and label_set_item(row)]
            rec = {"set": own, "file": f.relative_to(r).as_posix(), "rows_before": len(lines), "rows_after": len(keep),
                   "removed": len(gone), "removed_samples": len({k for _, k in gone}),
                   "removed_cross_file": sum(1 for _, k in gone if own in cl.dropped[k]),
                   "removed_sibling": sum(1 for row, _ in gone if group_key(row) not in cl.groups),
                   "removed_by_dataset": dict(Counter(row.get("dataset_id") for row, _ in gone).most_common()),
                   "removed_label_sets": len(sets),
                   "removed_label_sets_by_dataset": dict(Counter(row.get("dataset_id") for _, row in sets).most_common()),
                   "sha256_before": digest[f], "sha256_after": digest[f], "written": False,
                   "raw_file": None, "raw_removed_label_sets": 0, "raw_written": False}
            rec["removed_cross_set"] = rec["removed"] - rec["removed_cross_file"]
            raw, raw_keep, raw_gone = raw_of.get(f), None, []
            if raw is not None:                          # the label-set rows of the groups this filter kept and the
                held = {group_key(row) for _, row, k in lines if k not in keys}      # closure keeps leave the raw file
                raw_lines = _parse(snap[raw])
                strip = [label_set_item(row) and group_key(row) in held for _, row in raw_lines]
                raw_gone = [t for (t, _), x in zip(raw_lines, strip) if x]
                raw_keep = [t for (t, _), x in zip(raw_lines, strip) if not x]
                rec.update(raw_file=raw.relative_to(r).as_posix(), raw_rows_before=len(raw_lines),
                           raw_rows_after=len(raw_keep), raw_removed_label_sets=len(raw_gone),
                           raw_sha256_before=digest[raw], raw_sha256_after=digest[raw])
            files.append(rec)
            if (gone or sets or raw_gone) and not dry_run:
                if raw_gone:                             # a pair's raw file is replaced before its filtered file
                    plan.append((raw, rec, raw_keep, "raw"))
                    archive[raw] = raw_gone
                elif sets and raw is None:
                    archive[f] = [t for t, _ in sets]
                if gone or sets:
                    plan.append((f, rec, keep, "filtered"))
        tmps: dict = {}
        try:
            for f, _, keep, _ in plan:
                tmp = tmps[f] = f.with_name(f.name + ".close.tmp")
                with open(tmp, "wb") as w:
                    w.writelines(keep)
                shutil.copymode(f, tmp)
            if plan:                                     # all or nothing: every file read, before the first replace
                changed = sorted(str(p) for p in snap if _sha_now(p) != digest[p])
                if changed:
                    raise UnfilteredMSVError(
                        f"{len(changed)} files changed while close was running (a filter run?): {changed[:5]}; nothing "
                        f"was replaced. {LOCK_HELP}")
            for src, removed in archive.items():         # the removed label-set lines, kept for the record
                dest = r / ARCHIVE / (src.relative_to(r).as_posix() + ".removed")
                dest.parent.mkdir(parents=True, exist_ok=True)
                with open(dest, "ab") as w:
                    w.writelines(removed)
            done = []
            for f, rec, _, side in plan:
                if _sha_now(f) != digest[f]:             # compare-and-swap: never undo a write made after the read
                    raise UnfilteredMSVError(
                        f"{f} changed while close was running (a writer that ignored {LOCK_NAME}); it was not replaced, "
                        f"{len(done)} files before it were ({[str(x) for x in done]}). {LOCK_HELP}")
                os.replace(tmps[f], f)                   # a failed replace leaves the tmp to the cleanup below
                del tmps[f]
                if side == "raw":
                    rec.update(raw_sha256_after=sha256(f), raw_written=True)
                else:
                    rec.update(sha256_after=sha256(f), written=True)
                done.append(f)
        finally:
            for tmp in tmps.values():
                tmp.unlink(missing_ok=True)
            _CACHE.pop(r, None)
        rep = {"root": str(r), "dry_run": dry_run, "pairs": len(cl.pairs), "dropped_groups": len(cl.groups),
               "dropped_samples": len(cl.dropped), "files": files,
               "rows_before": sum(f["rows_before"] for f in files), "rows_after": sum(f["rows_after"] for f in files),
               "files_changed": sum(1 for f in files if f["removed"] or f["removed_label_sets"]),
               "label_sets_removed": sum(f["removed_label_sets"] for f in files),
               "raw_label_sets_removed": sum(f["raw_removed_label_sets"] for f in files),
               "raw_files_changed": sum(1 for f in files if f["raw_removed_label_sets"])}
        if not dry_run:
            after = leaks(r)
            rep.update(leaks_after=after["leak_rows"], leaks_ok=after["ok"])
        return rep


def format_close(rep: dict) -> str:
    lines = [f"{'set':<22} {'file':<42} {'before':>6} {'after':>6}  "
             "removed (cross-file / cross-set; sibling) by dataset"]
    for f in rep["files"]:
        what = (f"-{f['removed']} ({f['removed_cross_file']} / {f['removed_cross_set']}; {f['removed_sibling']}) "
                f"{f['removed_by_dataset']}" if f["removed"] else "")
        if f.get("removed_label_sets") or f.get("raw_removed_label_sets"):
            what += ("; " if what else "") + (f"label sets -{f['removed_label_sets']} (raw -{f['raw_removed_label_sets']}"
                                              f") {f['removed_label_sets_by_dataset']}")
        lines.append(f"{f['set']:<22} {f['file']:<42} {f['rows_before']:>6} {f['rows_after']:>6}  {what or 'unchanged'}")
    verb = "to change" if rep["dry_run"] else "changed"
    lines.append(f"{len(rep['files'])} filtered files, {rep['files_changed']} {verb}; rows {rep['rows_before']} -> "
                 f"{rep['rows_after']}; {rep['dropped_groups']} dropped groups = {rep['dropped_samples']} source "
                 f"samples from {rep['pairs']} pairs; label-set mask items {rep['label_sets_removed']} (raw files: "
                 f"{rep['raw_label_sets_removed']} rows in {rep['raw_files_changed']} files)"
                 + ("" if rep["dry_run"] else f"; leaks after: {rep['leaks_after']}"))
    return "\n".join(lines)


def main(argv=None) -> int:
    global REGISTRY
    ap = argparse.ArgumentParser(description="MSV item files: filtered files only (see the module docstring).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("resolve", help="print the file MSV scorers read for each argument; exit 1 on a refusal")
    r.add_argument("files", nargs="+")
    add_non_selection_arg(r)
    for name, text in (("inventory", "every MSV set and file with item counts and what scorers read"),
                       ("leaks", "prove the closure: exit 1 when a scored file holds a dropped source sample"),
                       ("close", "drop every dropped source sample from every filtered file under the MSV root")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--root", type=Path, default=None)
        p.add_argument("--json", type=Path, default=None, help="also write the result as JSON")
        if name == "close":
            p.add_argument("--dry-run", action="store_true", help="report what would change; write nothing")
            p.add_argument("--wait", type=float, default=0.0, help="seconds to wait for the root's lock (default 0)")
    lk = sub.add_parser("locked", help="run a command (a filter run, a whole MSV round) under the root's lock, so that it "
                                       "never overlaps a close; exit status = the command's")
    lk.add_argument("--root", type=Path, default=None)
    lk.add_argument("--wait", type=float, default=0.0, help="seconds to wait for the lock (default 0)")
    lk.add_argument("command", nargs=argparse.REMAINDER, help="-- <command> [args ...]")
    for p in sub.choices.values():
        p.add_argument("--registry", type=Path, default=None,
                       help="registry entries the source identity is read from (default: "
                            "data_engine/registry/datasets)")
    a = ap.parse_args(argv)
    saved = REGISTRY
    if a.registry is not None:
        REGISTRY = a.registry
    try:
        return _run(a)
    finally:
        REGISTRY = saved


def _run(a) -> int:
    if a.cmd == "resolve":
        bad = 0
        for f in a.files:
            d = decide(f, non_selection=a.non_selection)
            if d.read is None:
                print(f"REFUSED {d.reason}", file=sys.stderr)
                bad += 1
            else:
                print(d.read)
        return 1 if bad else 0
    if a.cmd == "locked":
        cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
        if not cmd:
            print("eval.msv locked: no command given (usage: python -m eval.msv locked -- <command> [args ...])",
                  file=sys.stderr)
            return 2
        with root_lock(a.root, a.wait) as path:
            print(f"eval.msv: holding {path} for: {' '.join(cmd)}", file=sys.stderr)
            return subprocess.call(cmd)
    if a.cmd == "inventory":
        res = inventory(a.root)
        text, code = format_inventory(res), 0
    elif a.cmd == "leaks":
        res = leaks(a.root)
        text, code = format_leaks(res), 0 if res["ok"] else 1
    else:
        res = close(a.root, a.dry_run, a.wait)
        text, code = format_close(res), 0 if a.dry_run or res["leaks_ok"] else 1
    if a.json:
        a.json.write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(text)
    return code
