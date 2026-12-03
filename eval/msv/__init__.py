"""MSV item files that scorers, runners and reports may read: filtered files only (docs/compliance.md sections 1, 4).

Every MSV item set is matched against the reference hash sets (/home/prachh/work/mmbu/reference_hashes/*.npz: the public
MMBU dev set, the benchmark sets of section 1 and the test-split sets of section 4) by msv_filter.py
(/home/prachh/work/mmbu/v9/msv_filter.py; a round runs it through msv_round_v9.sh): an item whose image matches, and
every other item of the same (dataset, group), is dropped, and the kept items are written next to the file as
<stem>_f2.jsonl. Section 1 forbids selecting on the denylisted benchmarks, so every MSV scorer, runner and report reads
MSV items only through resolve():

  - a filtered file (<stem>_f2.jsonl) is read as it is;
  - a set derived from a filtered file (eval.devsize's low-resolution copies, eval.rotation_probe's rotated copies) is
    read as it is when its directory's msv_source.json lists the file with a filtered source whose sha256 is still the
    recorded one (write_provenance); a source that changed since (re-filtered) refuses the set until it is rebuilt;
  - any other file is read as its filtered copy <stem>_f2.jsonl when that exists;
  - otherwise an item file under the MSV root is refused (UnfilteredMSVError): that set has no filtered file. Make it
    with msv_filter.py (default reference files, suffix _f2) before scoring the set.
Item files outside the MSV root without msv_source.json are not MSV sets (a harness smoke set, a test fixture) and are
read as they are. A refusal is a ComplianceError: never catch and ignore it.

  uv run python -m eval.msv resolve <items.jsonl> [...]   # the file MSV scorers read (one line each); 1 on a refusal
  uv run python -m eval.msv inventory [--json out.json]   # every MSV set and file: items, kind, what scorers read
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from data_engine.guard import ComplianceError

MSV_ROOT = Path("/home/prachh/work/mmbu/msv")
SUFFIX = "_f2"                                   # msv_filter.py's default output suffix (<stem>_f2.jsonl)
PROVENANCE = "msv_source.json"                   # {"files": {"<name>": {"source", "source_sha256", "builder"}}}
FILTER_TOOL = "/home/prachh/work/mmbu/v9/msv_filter.py"
SKIP_DIRS = {"images", "panel", "work"}          # never item files: images, panel predictions, build work


class UnfilteredMSVError(ComplianceError):
    """An MSV set without its filtered file, or a derived set whose filtered source is missing or changed."""


@dataclass(frozen=True)
class Decision:
    kind: str                     # "filtered", "derived", "raw" (has a filtered copy) or "other" (not an MSV set)
    read: Path | None             # the file a scorer reads; None = refused
    reason: str = ""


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


def provenance(path) -> dict | None:
    """The msv_source.json entry of a derived item file, or None when its directory records none for it."""
    p = Path(path)
    rec = p.parent / PROVENANCE
    if not rec.is_file():
        return None
    return (json.loads(rec.read_text()).get("files") or {}).get(p.name)


def _derived(path) -> tuple[Path | None, str]:
    """(validated filtered source, '') of a derived item file, (None, '') when it is not one, (None, reason) when its
    record does not hold."""
    entry = provenance(path)
    if entry is None:
        return None, ""
    src = Path(str(entry.get("source") or ""))
    if not is_filtered(src):
        return None, f"{path}: derived from {src}, which is not a filtered MSV file"
    if not src.is_file():
        return None, f"{path}: its filtered source {src} is missing"
    if sha256(src) != entry.get("source_sha256"):
        return None, (f"{path}: its filtered source {src} changed after the set was built (re-filtered?); rebuild the "
                      "set from the current filtered file")
    return src, ""


def decide(path, root=None) -> Decision:
    """What an MSV scorer may read for `path` (module docstring); never raises for a refusal."""
    p = Path(path)
    if is_filtered(p):
        return Decision("filtered", p) if p.is_file() else Decision("filtered", None, f"{p}: no such filtered file")
    src, why = _derived(p)
    if src is not None:
        return Decision("derived", p)
    if why:
        return Decision("derived", None, why)
    f = filtered_name(p)
    if f.is_file():
        return Decision("raw", f)
    if under_root(p, root):
        return Decision("raw", None, (
            f"{p}: MSV set without its filtered file {f.name}. docs/compliance.md section 1 forbids selecting on the "
            f"denylisted benchmarks, so MSV items are scored only after the reference filter: run {FILTER_TOOL} "
            "<report.json> <items.jsonl> (all reference files, suffix _f2) first"))
    return Decision("other", p)


def resolve(path, root=None) -> Path:
    """The file an MSV scorer, runner or report reads for `path`; UnfilteredMSVError when the set has no filtered
    file (module docstring)."""
    d = decide(path, root)
    if d.read is None:
        raise UnfilteredMSVError(d.reason)
    if d.read != Path(path):
        print(f"eval.msv: {path} -> {d.read} (filtered copy)", file=sys.stderr)
    return d.read


def require_derived(path) -> Path:
    """The filtered source of a derived item file (eval.devsize, eval.rotation_probe); refuses a set without a valid
    msv_source.json record, e.g. one built before 2026-12-03 or from a raw file."""
    src, why = _derived(path)
    if src is None:
        raise UnfilteredMSVError(why or f"{path}: no {PROVENANCE} record: a set derived from MSV items is scored only "
                                        "when it was built from a filtered file; rebuild it")
    return src


def write_provenance(directory, files: dict[str, str | os.PathLike], builder: str) -> Path:
    """Record in <directory>/msv_source.json that each derived item file (name -> filtered source) was built from that
    filtered file (with its sha256); existing records of other files are kept."""
    rec = Path(directory) / PROVENANCE
    data = json.loads(rec.read_text()) if rec.is_file() else {"files": {}}
    for name, src in sorted(files.items()):
        src = Path(src)
        if not is_filtered(src) or not src.is_file():
            raise UnfilteredMSVError(f"{name}: source {src} is not an existing filtered MSV file")
        data["files"][name] = {"source": str(src), "source_sha256": sha256(src), "builder": builder}
    tmp = rec.with_name(rec.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    tmp.replace(rec)
    return rec


def read_items(path, root=None) -> list[dict]:
    """Rows of the file resolve() names for `path`."""
    with open(resolve(path, root)) as f:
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
    ids = []
    with open(path) as f:
        for line in f:
            if line.strip():
                ids.append(json.loads(line).get("id"))
    return len(ids), len(set(ids))


def _set_name(rel: Path) -> str:
    if rel.parent != Path("."):
        return rel.parent.as_posix()
    stem = rel.stem
    return stem[: -len(SUFFIX)] if stem.endswith(SUFFIX) else stem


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
            row.update(scorers_read=None, refused=d.reason)
        else:
            row["scorers_read"] = d.read.relative_to(r).as_posix() if under_root(d.read, r) else str(d.read)
            row["scorers_read_items"] = n if d.read == p else _count(d.read)[0]
        rows.append(row)
    return rows


def format_inventory(rows: list[dict]) -> str:
    lines = [f"{'set':<22} {'file':<42} {'items':>6}  scorers read"]
    for r in rows:
        if r["scorers_read"] is None:
            what = "REFUSED (no filtered file)"
        elif r["scorers_read"] == r["file"]:
            what = f"this file ({r['kind']})"
        else:
            what = f"{r['scorers_read']} ({r['scorers_read_items']})"
        lines.append(f"{r['set']:<22} {r['file']:<42} {r['items']:>6}  {what}")
    refused = sorted({r["set"] for r in rows if r["scorers_read"] is None})
    lines.append(f"{len(rows)} item files in {len({r['set'] for r in rows})} sets; sets with a refused file: "
                 f"{len(refused)}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="MSV item files: filtered files only (see the module docstring).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("resolve", help="print the file MSV scorers read for each argument; exit 1 on a refusal")
    r.add_argument("files", nargs="+")
    i = sub.add_parser("inventory", help="every MSV set and file with item counts and what scorers read")
    i.add_argument("--root", type=Path, default=None)
    i.add_argument("--json", type=Path, default=None, help="also write the rows as JSON")
    a = ap.parse_args(argv)
    if a.cmd == "resolve":
        bad = 0
        for f in a.files:
            d = decide(f)
            if d.read is None:
                print(f"REFUSED {d.reason}", file=sys.stderr)
                bad += 1
            else:
                print(d.read)
        return 1 if bad else 0
    rows = inventory(a.root)
    if a.json:
        a.json.write_text(json.dumps(rows, indent=1) + "\n")
    print(format_inventory(rows))
    return 0
