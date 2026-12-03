"""MSV item files that scorers, runners and reports may read: filtered files only (docs/compliance.md sections 1, 4).

Every MSV item set is matched against the reference hash sets (/home/prachh/work/mmbu/reference_hashes/*.npz: the public
MMBU dev set, the benchmark sets of section 1 and the test-split sets of section 4) by msv_filter.py
(/home/prachh/work/mmbu/v9/msv_filter.py; a round runs it through msv_round_v9.sh): an item whose image matches, and
every other item of the same (dataset, group), is dropped, and the kept items are written next to the file as
<stem>_f2.jsonl.

Group closure. msv_filter.py drops a group only inside the file whose image matched, so the other files of a set kept
that patient or case (until 2026-12-03 v1cu/metadata_items_f2.jsonl held 13 rows of 4 cases that v1cu items_f2 had
dropped). A group (dataset_id, group) dropped from any filtered file under the MSV root is therefore dropped from EVERY
filtered file under the root: every other file of its set and, since a case is the same case in whichever set it
reappears, the filtered files of other sets as well (section 4: on a hit, drop the whole case). The dropped groups are
read off the files themselves: the groups of <stem>.jsonl that its <stem>_f2.jsonl no longer holds at all (a group of
which only some rows are gone, i.e. rows dropped for an unreadable image, is not a dropped group, as in msv_filter.py),
so the closure applies to the output of any filter run. `close` rewrites the filtered files (kept lines byte for byte),
`leaks` proves that no scored file holds a dropped group, and every read below refuses a file that does.

Section 1 forbids selecting on the denylisted benchmarks, so every MSV scorer, runner and report reads item files only
through resolve():
  - a filtered file (<stem>_f2.jsonl) under the MSV root is read as it is, unless it holds a group that the closure
    drops (refused until `close` has run, e.g. after a filter run that skipped it);
  - a set derived from a filtered file (eval.devsize's low-resolution copies, eval.rotation_probe's rotated copies,
    package/compat_official.sh's picks) is read as it is when its directory's msv_source.json lists the file with a
    filtered source under the MSV root whose sha256 is still the recorded one and which holds no dropped group
    (write_provenance); otherwise the set is refused until it is rebuilt;
  - a raw file under the MSV root is read as its filtered copy <stem>_f2.jsonl (same checks), and refused without one;
  - any other item file (outside the MSV root, without an msv_source.json record: e.g. the compat matrix's or a smoke
    run's own copies of MSV items, which may hold items the filter dropped) is refused, unless the caller states a
    non-selection use: --non-selection compat (engine compatibility: load, parse and agreement checks) or smoke (a
    pipeline smoke run). Its result then selects no checkpoint and no data; scorers record the use in their report.
A refusal is a ComplianceError (UnfilteredMSVError): never catch and ignore it.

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
  uv run python -m eval.msv leaks [--json out.json]      # the closure proof: 1 when a scored file holds a dropped group
  uv run python -m eval.msv close [--dry-run] [--json out.json]   # apply the closure to every filtered file
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from data_engine.guard import ComplianceError

MSV_ROOT = Path("/home/prachh/work/mmbu/msv")
SUFFIX = "_f2"                                   # msv_filter.py's default output suffix (<stem>_f2.jsonl)
PROVENANCE = "msv_source.json"                   # {"files": {"<name>": {"source", "source_sha256", "builder"}}}
FILTER_TOOL = "/home/prachh/work/mmbu/v9/msv_filter.py"
SKIP_DIRS = {"images", "panel", "work"}          # never item files: images, panel predictions, build work
NON_SELECTION = ("compat", "smoke")              # the uses that may read an item file without provenance
CLOSE_CMD = "uv run python -m eval.msv close"
# Modules that read MSV item files without resolve() (module docstring) and modules that only write them.
DIRECT_READERS = {
    "package/identity_check.py": "token identity of an export and its package; no answer read, nothing scored",
    "train/trim_vocab.py": "string corpus for the kept-token set; token identity of source and trimmed model",
}
WRITERS = {"data_engine/msv/build_msv.py": "builds MSV sets from registry records"}


class UnfilteredMSVError(ComplianceError):
    """An MSV set without its filtered file, a filtered file holding a group the closure drops, a derived set whose
    filtered source is missing or changed, or an item file without provenance read for scoring."""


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


# --- group closure ----------------------------------------------------------------------------------------------------
def group_key(row: dict) -> tuple:
    """The unit the reference filter drops: (dataset_id, group), i.e. one patient or case of one dataset."""
    return (row.get("dataset_id"), row.get("group"))


def _lines(path) -> list[tuple[str, dict]]:
    """(line text with its newline, row) for every non-empty line of a JSONL file."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append((line if line.endswith("\n") else line + "\n", json.loads(line)))
    return out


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
    dropped: dict                 # group key -> frozenset of the sets whose filtered file dropped it


def pairs(root=None) -> list[Pair]:
    """Every (raw item file, its <stem>_f2.jsonl) under the root; derived sets and raw files without a filtered copy
    are not pairs."""
    r = _root(root).resolve()
    out = []
    for p in item_files(r):
        if is_filtered(p) or provenance(p) is not None:
            continue
        f = filtered_name(p)
        if f.is_file():
            out.append(Pair(_set_name(p.relative_to(r)), p, f))
    return out


def pair_dropped(pair: Pair) -> set:
    """Groups of the raw file that its filtered file no longer holds at all."""
    return ({group_key(row) for _, row in _lines(pair.raw)}
            - {group_key(row) for _, row in _lines(pair.filtered)})


def build_closure(root=None) -> Closure:
    r = _root(root).resolve()
    ps = tuple(pairs(r))
    dropped: dict = defaultdict(set)
    for pr in ps:
        for k in pair_dropped(pr):
            dropped[k].add(pr.set)
    return Closure(r, ps, {k: frozenset(v) for k, v in dropped.items()})


_CACHE: dict = {}


def _fingerprint(root: Path) -> tuple:
    out = []
    for p in item_files(root):
        st = p.stat()
        out.append((str(p), st.st_size, st.st_mtime_ns, st.st_ino))
    return tuple(out)


def closure(root=None) -> Closure:
    """build_closure, cached per root until an item file under it changes."""
    r = _root(root).resolve()
    fp = _fingerprint(r)
    hit = _CACHE.get(r)
    if hit is None or hit[0] != fp:
        hit = _CACHE[r] = (fp, build_closure(r))
    return hit[1]


def drop_keys(path, cl: Closure) -> set:
    """The groups to remove from a filtered file: every group the closure drops (any file, any set)."""
    return set(cl.dropped)


def held_dropped(path, root=None) -> list[tuple[str, tuple]]:
    """(id, group key) of every row of `path` whose group the closure drops."""
    cl = closure(root)
    keys = drop_keys(path, cl)
    return [(row.get("id"), group_key(row)) for _, row in _lines(path) if group_key(row) in keys]


def _closure_refusal(f: Path, held: list, root) -> str:
    cl = closure(root)
    sets = sorted({s for _, k in held for s in cl.dropped[k]})
    by_ds = dict(Counter(k[0] for _, k in held).most_common())
    return (f"{f}: holds {len(held)} rows of {len({k for _, k in held})} groups {by_ds} that the reference filter "
            f"dropped from another filtered file under the MSV root (set(s) {', '.join(sets)}). A group (patient or "
            f"case) dropped in one file is dropped in every filtered file (docs/compliance.md section 4: the whole "
            f"case): run `{CLOSE_CMD}` before scoring")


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
        return None, (f"{path}: built from a filtered file that holds groups dropped elsewhere. "
                      + _closure_refusal(src, held, root) + ", then rebuild the set")
    own = held_dropped(path, root)
    if own:
        return None, (f"{path}: holds {len(own)} rows of groups that the closure drops although its source {src} does "
                      "not (built from an older version of it?); rebuild the set from the current filtered file")
    return src, ""


def _read_filtered(f: Path, kind: str, root) -> Decision:
    if not f.is_file():
        return Decision(kind, None, f"{f}: no such filtered file", "missing")
    held = held_dropped(f, root)
    if held:
        return Decision(kind, None, _closure_refusal(f, held, root), "closure")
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
                "closure": "holds dropped groups: run close", "stale": "derived set stale",
                "unrecorded": "no provenance"}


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


def pair_problems(cl: Closure) -> list[dict]:
    """Pairs whose filtered file holds a row its raw file does not (the raw file changed after filtering): the dropped
    groups read off such a pair are not the filter's, so `close` refuses to run on them."""
    out = []
    for pr in cl.pairs:
        raw = Counter(_canon(row) for _, row in _lines(pr.raw))
        extra = Counter(_canon(row) for _, row in _lines(pr.filtered)) - raw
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
    """The closure proof: for every scored file under the root the rows of groups that a filtered file dropped (in its
    own set: cross-file leaks; only in other sets: cross-set leaks), how many groups span several sets, and the
    raw/filtered pairs that are inconsistent. ok = no such row in a scored file and no inconsistent pair. Derived sets
    whose source changed are listed as stale (scorers refuse them until they are rebuilt) and not counted."""
    r = _root(root).resolve()
    cl = build_closure(r)
    files = []
    scored = _scored_files(r)
    for p, kind, own in scored:
        rows = _lines(p)
        held = [(row.get("id"), group_key(row)) for _, row in rows if group_key(row) in cl.dropped]
        own_rows = [h for h in held if own in cl.dropped[h[1]]]
        files.append({"set": _set_name(p.relative_to(r)), "file": p.relative_to(r).as_posix(), "kind": kind,
                      "rows": len(rows), "leak_rows": len(held), "leak_groups": len({k for _, k in held}),
                      "cross_file_rows": len(own_rows), "cross_set_rows": len(held) - len(own_rows),
                      "leak_by_dataset": dict(Counter(k[0] for _, k in held).most_common())})
    # groups that span sets: every item file under the root, the refused ones included
    owners: dict = defaultdict(set)
    read_as_is = {p for p, kind, _ in scored if kind != "stale"}
    in_scored: dict = defaultdict(set)
    for p in item_files(r):
        s = _set_name(p.relative_to(r))
        for _, row in _lines(p):
            owners[group_key(row)].add(s)
            if p in read_as_is:
                in_scored[group_key(row)].add(s)
    elsewhere = {k: owners.get(k, set()) - set(v) for k, v in cl.dropped.items()}
    elsewhere = {k: v for k, v in elsewhere.items() if v}
    elsewhere_scored = {k: in_scored.get(k, set()) - set(cl.dropped[k]) for k in elsewhere}
    elsewhere_scored = {k: v for k, v in elsewhere_scored.items() if v}
    problems = pair_problems(cl)
    total = sum(f["leak_rows"] for f in files if f["kind"] != "stale")
    return {
        "root": str(r), "pairs": len(cl.pairs), "sets_with_pairs": len({pr.set for pr in cl.pairs}),
        "dropped_groups": len(cl.dropped),
        "dropped_by_set": dict(Counter(s for v in cl.dropped.values() for s in v).most_common()),
        "files": files, "leak_rows": total,
        "cross_file_leak_rows": sum(f["cross_file_rows"] for f in files if f["kind"] != "stale"),
        "cross_set_leak_rows": sum(f["cross_set_rows"] for f in files if f["kind"] != "stale"),
        "stale_derived_files": [f["file"] for f in files if f["kind"] == "stale"],
        "spans": {"groups": len(owners), "groups_in_several_sets": sum(1 for v in owners.values() if len(v) > 1),
                  "dropped_groups_in_other_sets": len(elsewhere),
                  "dropped_groups_in_other_sets_scored_files": len(elsewhere_scored),
                  "examples": [{"dataset_id": k[0], "group": k[1], "dropped_in": sorted(cl.dropped[k]),
                                "also_in": sorted(v), "also_in_scored": sorted(elsewhere_scored.get(k, ()))}
                               for k, v in sorted(elsewhere.items(), key=lambda kv: str(kv[0]))[:20]]},
        "inconsistent_pairs": problems, "ok": total == 0 and not problems,
    }


def format_leaks(rep: dict) -> str:
    lines = [f"{'set':<22} {'file':<42} {'kind':<8} {'rows':>6} {'leaks':>6}  (cross-file / cross-set)"]
    for f in rep["files"]:
        note = "  [stale: scorers refuse it until it is rebuilt]" if f["kind"] == "stale" else ""
        lines.append(f"{f['set']:<22} {f['file']:<42} {f['kind']:<8} {f['rows']:>6} {f['leak_rows']:>6}  "
                     f"({f['cross_file_rows']} / {f['cross_set_rows']}){note}")
    sp = rep["spans"]
    lines += [
        f"{rep['pairs']} raw/filtered pairs in {rep['sets_with_pairs']} sets; {rep['dropped_groups']} dropped groups "
        f"(by set: {rep['dropped_by_set']})",
        f"scored files: {len(rep['files'])}; rows of dropped groups in them: {rep['leak_rows']} (cross-file "
        f"{rep['cross_file_leak_rows']}, cross-set {rep['cross_set_leak_rows']})",
        f"groups in several sets: {sp['groups_in_several_sets']} of {sp['groups']}; dropped groups that another set "
        f"also holds: {sp['dropped_groups_in_other_sets']} (in a file scorers read: "
        f"{sp['dropped_groups_in_other_sets_scored_files']})",
        f"inconsistent raw/filtered pairs: {len(rep['inconsistent_pairs'])}",
        "MSV-LEAKS-OK" if rep["ok"] else "MSV-LEAKS-FOUND"]
    return "\n".join(lines)


def close(root=None, dry_run: bool = False) -> dict:
    """Drop every group the closure drops from every filtered file under the root (kept lines byte for byte, mode
    kept, atomic replace; files with nothing to drop are left untouched) and return the per-file rows before and after.
    Refuses when a raw/filtered pair is inconsistent, and stops without replacing a file that changed after it was read
    (a filter run writing at the same time: run close after it). Idempotent: the closure of the result is the same."""
    r = _root(root).resolve()
    cl = build_closure(r)
    problems = pair_problems(cl)
    if problems:
        raise UnfilteredMSVError(f"inconsistent raw/filtered pairs (re-filter them first): {problems}")
    files = []
    for f in item_files(r):
        if not is_filtered(f):
            continue
        own = _set_name(f.relative_to(r))
        keys = drop_keys(f, cl)
        lines = _lines(f)
        keep = [t for t, row in lines if group_key(row) not in keys]
        gone = [row for _, row in lines if group_key(row) in keys]
        before = sha256(f)
        rec = {"set": own, "file": f.relative_to(r).as_posix(), "rows_before": len(lines), "rows_after": len(keep),
               "removed": len(gone), "removed_groups": len({group_key(x) for x in gone}),
               "removed_cross_file": sum(1 for x in gone if own in cl.dropped[group_key(x)]),
               "removed_by_dataset": dict(Counter(x.get("dataset_id") for x in gone).most_common()),
               "sha256_before": before, "sha256_after": before, "written": False}
        if gone and not dry_run:
            tmp = f.with_name(f.name + ".close.tmp")
            with open(tmp, "w", encoding="utf-8") as w:
                w.writelines(keep)
            shutil.copymode(f, tmp)
            if sha256(f) != before:                      # rewritten since it was read: never undo another write
                tmp.unlink()
                _CACHE.pop(r, None)
                raise UnfilteredMSVError(f"{f} changed while close was running (a filter run?); nothing of it was "
                                         "replaced: run close again once no filter run writes under the MSV root")
            os.replace(tmp, f)
            rec.update(sha256_after=sha256(f), written=True)
        rec["removed_cross_set"] = rec["removed"] - rec["removed_cross_file"]
        files.append(rec)
    _CACHE.pop(r, None)
    rep = {"root": str(r), "dry_run": dry_run, "pairs": len(cl.pairs), "dropped_groups": len(cl.dropped),
           "files": files, "rows_before": sum(f["rows_before"] for f in files),
           "rows_after": sum(f["rows_after"] for f in files), "files_changed": sum(1 for f in files if f["removed"])}
    if not dry_run:
        after = leaks(r)
        rep.update(leaks_after=after["leak_rows"], leaks_ok=after["ok"])
    return rep


def format_close(rep: dict) -> str:
    lines = [f"{'set':<22} {'file':<42} {'before':>6} {'after':>6}  removed (cross-file / cross-set) by dataset"]
    for f in rep["files"]:
        what = (f"-{f['removed']} ({f['removed_cross_file']} / {f['removed_cross_set']}) {f['removed_by_dataset']}"
                if f["removed"] else "unchanged")
        lines.append(f"{f['set']:<22} {f['file']:<42} {f['rows_before']:>6} {f['rows_after']:>6}  {what}")
    verb = "to change" if rep["dry_run"] else "changed"
    lines.append(f"{len(rep['files'])} filtered files, {rep['files_changed']} {verb}; rows {rep['rows_before']} -> "
                 f"{rep['rows_after']}; {rep['dropped_groups']} dropped groups from {rep['pairs']} pairs"
                 + ("" if rep["dry_run"] else f"; leaks after: {rep['leaks_after']}"))
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="MSV item files: filtered files only (see the module docstring).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("resolve", help="print the file MSV scorers read for each argument; exit 1 on a refusal")
    r.add_argument("files", nargs="+")
    add_non_selection_arg(r)
    for name, text in (("inventory", "every MSV set and file with item counts and what scorers read"),
                       ("leaks", "prove the group closure: exit 1 when a scored file holds a dropped group"),
                       ("close", "drop every dropped group from every filtered file under the MSV root")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--root", type=Path, default=None)
        p.add_argument("--json", type=Path, default=None, help="also write the result as JSON")
        if name == "close":
            p.add_argument("--dry-run", action="store_true", help="report what would change; write nothing")
    a = ap.parse_args(argv)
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
    if a.cmd == "inventory":
        res = inventory(a.root)
        text, code = format_inventory(res), 0
    elif a.cmd == "leaks":
        res = leaks(a.root)
        text, code = format_leaks(res), 0 if res["ok"] else 1
    else:
        res = close(a.root, a.dry_run)
        text, code = format_close(res), 0 if a.dry_run or res["leaks_ok"] else 1
    if a.json:
        a.json.write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(text)
    return code
