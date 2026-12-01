"""HPA composite dedup (registry hpa_public_subcellular, notes 'Composite dedup plan'; user decision 2026-11-27).

  uv run python -m data_engine.decontam.hpa_composite_dedup hash [--workers 6]   # composites -> signatures (kept)
  uv run python -m data_engine.decontam.hpa_composite_dedup match               # vs every reference set -> drop list
  uv run python -m data_engine.decontam.hpa_composite_dedup delete              # delete the composites (after hash)
  uv run python -m data_engine.decontam.hpa_composite_dedup confirm-deleted     # none left; raw fingerprint = cache's
  uv run python -m data_engine.decontam.hpa_composite_dedup check               # registry pin = drop list (= cache)

HPA's display composites <prefix>_blue_red_green.jpg may sit in benchmark reference sets, while the compact cache holds
our own green + blue renders, which the standard dedup cannot link to a composite. The composites of the TRAINING fields
(data_engine/fetch_lists/hpa_public_composites.json; fetched by `hpa_public_images composites-fetch` into
<raw>/_dedup_only/composites/) are therefore hashed and matched here, never trained on, rendered, cached or shown:
- hash: each composite is hashed exactly as build_shards' Deduper hashes a training image (index._hash_one with
  index.open_image, i.e. hashing.candidate_hashes: pHash, dHash and the 1023-bit long hash of the file as read, plus
  those of its de-padded crop when depad crops something and leaves >= 16 px; the hash functions do their own grayscale
  downscaling). Each file's sha256 must equal its last composites-fetch log record. Signatures go to the store
  STATE_DIR/composite_sigs.npz (one row per listed field: relpath = the field's training record relpath
  images/<prefix>, group = Ensembl gene id, status ok / unreadable / missing (HTTP 404) / pending (not hashed yet), ph,
  dh, lh, sha256; de-padded rows dp_idx, dp_ph, dp_dh, dp_lh), so a later reference set is checked without a new
  fetch. Hashing is incremental: each run hashes the pending fields whose composite is on disk, so composites can be
  fetched, hashed and deleted in batches (composites-fetch skips every field the store covers), which keeps the raw
  staging budget (download.RAW_BUDGET_GB) when raw is nearly full.
- match: Deduper(RefIndex.load(every reference .npz)) as build_shards builds it (every set of
  build_shards.required_reference_sets() must be present; files in sorted order, so MMBU_REF_SIGNS_CACHE shares the
  data build's sign matrix), Deduper.hits on one pseudo-record per field {dataset_id, group = gene, image = composite
  path, relpath = training record relpath} with the stored signatures: every reference row (dihedral rows included)
  under its set's rule, the de-padded hash under CANDIDATE_DEPAD_RULE; refused while a field is still pending. Drop
  (plan step 5): every gene with a hit loses all its training fields (whole group, as build_shards.apply_exclusions
  drops groups); a field whose composite is missing or unreadable is dropped alone (Deduper's unreadable rule). The
  drop list holds training-side ids only (Ensembl gene ids and field prefixes; no reference id, set name or distance)
  and stays outside git, in STATE_DIR with the signatures and the counts (docs/compliance.md section 4: hit statistics
  are logged only as counts and never influence weighting or selection). The registry pins its file name and sha256,
  no count (adapter_args.composite_dedup), and the adapter (data_engine/adapters/custom/hpa_public.py) applies it,
  refusing to run when the file is missing or changed. The counts go to STATE_DIR/composite_dedup.json only.
- delete: every composite below <raw>/_dedup_only/composites whose signatures are stored (same sha256 as when hashed)
  is deleted, and every stale .part file; pending composites stay for the next hash run; any other file stops the
  deletion before anything is removed; empty folders are removed; one line in <raw>/download_log.jsonl.
- confirm-deleted: no file left below <raw>/_dedup_only, and the group's raw fingerprint equals the compact cache's
  again (the composites change it while they are on disk). Logged either way; raises when a file is left.
- check: the registry pin equals the drop list on disk and every listed id is a training id of the composite list; with
  the compact cache present, its train records are exactly the listed fields minus the dropped ones and its holdout
  records are untouched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from data_engine.fetch_lists import hpa_public_images as F

ENTRY = F.ENTRY
MODULE = "data_engine.decontam.hpa_composite_dedup"
REF_DIR = Path("/home/prachh/work/mmbu/reference_hashes")
SIGS = F.COMPOSITE_SIGS                      # signature store (composite_sigs.npz)
COUNTS = "composite_dedup.json"
DROP_LIST = "composite_drop.json"
MAX_WORKERS = 6
COMPOSITE_FILE = re.compile(r"^\d+/\d+_[A-Z]\d{1,2}_\d+_blue_red_green\.jpg(?:\.part)?$")
LOADER = "data_engine.decontam.index.open_image"


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


list_digest = F.composite_list_digest


def composite_path(raw: Path, field: str) -> Path:
    return F.composite_out_path(raw, F.composite_url(field))


def fetch_log_state(log_path: Path) -> dict[str, dict]:
    """{url: last record} of the composites-fetch log (status 'ok' with size and sha256, 'missing' = HTTP 404, or
    'error')."""
    out = {}
    if log_path.exists():
        for line in log_path.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("url"):
                out[r["url"]] = r
    return out


# ---- hash -----------------------------------------------------------------------------------------------------------
def _hash_job(path: str):
    from data_engine.decontam.index import _hash_one, open_image
    h = _hash_one((open_image, path))
    return ("ok" if h is not None else "unreadable"), h, file_digest(Path(path))


def empty_store(plan: dict) -> dict:
    """A signature store with every listed field 'pending' (not hashed yet)."""
    fields = list(plan["field_gene"])
    n = len(fields)
    return {"relpath": np.array([f"images/{f}" for f in fields]), "field": np.array(fields),
            "group": np.array([plan["field_gene"][f] for f in fields]), "status": np.array(["pending"] * n, dtype="<U10"),
            "ok": np.zeros(n, bool), "ph": np.zeros(n, np.uint64), "dh": np.zeros(n, np.uint64),
            "lh": np.zeros((n, 128), np.uint8), "dp_idx": np.zeros(0, np.int64), "dp_ph": np.zeros(0, np.uint64),
            "dp_dh": np.zeros(0, np.uint64), "dp_lh": np.zeros((0, 128), np.uint8),
            "sha256": np.array([""] * n, dtype="<U64"), "list_sha256": np.array(list_digest(plan)),
            "loader": np.array(LOADER), "created": np.array(now())}


def save_store(s: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name[:-4] + f".{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **{**s, "ok": s["status"] == "ok", "updated": np.array(now())})
    os.replace(tmp, path)


def hash_composites(raw: Path, plan: dict, state_dir: Path = F.STATE_DIR, workers: int = MAX_WORKERS) -> dict:
    """Hash the composites on disk of every listed field still 'pending' in the signature store state_dir/SIGS and
    merge them in (module docstring); a pending field without a file whose last fetch-log record is HTTP 404 becomes
    'missing'. Batches are allowed: composites hashed (and deleted) earlier are not needed again. Each file's sha256
    must equal its last 'ok' fetch-log record. Returns counts."""
    from data_engine.guard import assert_not_quarantined
    assert_not_quarantined(raw)
    assert_not_quarantined(state_dir)
    path = Path(state_dir) / SIGS
    s = load_sigs(path, plan) if path.exists() else empty_store(plan)
    s["status"] = s["status"].astype("<U10")
    s["sha256"] = s["sha256"].astype("<U64")
    last = fetch_log_state(Path(state_dir) / F.COMPOSITE_LOG)
    fields = list(plan["field_gene"])
    todo, newly_missing = [], 0
    for i, f in enumerate(fields):
        if s["status"][i] != "pending":
            continue
        p = composite_path(raw, f)
        if p.is_file():
            todo.append(i)
        elif last.get(F.composite_url(f), {}).get("status") == "missing":
            s["status"][i] = "missing"
            newly_missing += 1
    paths = [str(composite_path(raw, fields[i])) for i in todo]
    workers = max(1, min(MAX_WORKERS, workers))
    if workers > 1 and len(paths) > 64:
        with ProcessPoolExecutor(workers) as ex:
            res = list(ex.map(_hash_job, paths, chunksize=32))
    else:
        res = [_hash_job(p) for p in paths]
    bad = [fields[i] for i, (_, _, sha) in zip(todo, res)
           if last.get(F.composite_url(fields[i]), {}).get("status") != "ok"
           or last[F.composite_url(fields[i])].get("sha256") != sha]
    if bad:
        raise ValueError(f"{len(bad)} composite(s) differ from their last fetch log record (or have none), "
                         f"e.g. {bad[:3]}: refetch before hashing")
    keep = ~np.isin(s["dp_idx"], np.array(todo, np.int64))          # drop stale de-padded rows of re-hashed fields
    dpi, dpp, dpd = s["dp_idx"][keep].tolist(), s["dp_ph"][keep].tolist(), s["dp_dh"][keep].tolist()
    dpl = list(s["dp_lh"][keep])
    for i, (st, h, sha) in zip(todo, res):
        s["status"][i], s["sha256"][i] = st, sha
        if h is None:
            continue
        s["ph"][i], s["dh"][i], s["lh"][i] = h[1], h[2], h[3]
        for v in h[4]:
            dpi.append(i)
            dpp.append(v[1])
            dpd.append(v[2])
            dpl.append(v[3])
    order = np.argsort(np.array(dpi, np.int64), kind="stable")
    s["dp_idx"] = np.array(dpi, np.int64)[order]
    s["dp_ph"] = np.array(dpp, np.uint64)[order]
    s["dp_dh"] = np.array(dpd, np.uint64)[order]
    s["dp_lh"] = (np.stack(dpl).astype(np.uint8) if dpl else np.zeros((0, 128), np.uint8))[order]
    save_store(s, path)
    c = Counter(s["status"].tolist())
    return {"listed": len(fields), "hashed_now": len(todo), "missing_now": newly_missing, "ok": c.get("ok", 0),
            "unreadable": c.get("unreadable", 0), "missing": c.get("missing", 0), "pending": c.get("pending", 0),
            "depad_variants": int(len(s["dp_idx"])), "signatures": str(path)}


def load_sigs(path: Path, plan: dict | None = None) -> dict:
    with np.load(path, allow_pickle=False) as z:
        s = {k: z[k] for k in z.files}
    if plan is not None and (str(s["list_sha256"]) != list_digest(plan) or
                             list(s["field"]) != list(plan["field_gene"])):
        raise ValueError(f"{path}: signatures of another composite list; hash again")
    return s


def candidate_hashes_of(s: dict) -> list[tuple | None]:
    """The stored signatures in index._hash_one's format: ('raw', phash, dhash, long hash, [de-padded variants]) or
    None (missing / unreadable)."""
    extra: dict[int, list] = {}
    for j, i in enumerate(s["dp_idx"].tolist()):
        extra.setdefault(i, []).append(("depad", int(s["dp_ph"][j]), int(s["dp_dh"][j]), s["dp_lh"][j]))
    return [("raw", int(s["ph"][i]), int(s["dh"][i]), s["lh"][i], extra.get(i, [])) if s["status"][i] == "ok" else None
            for i in range(len(s["status"]))]


# ---- match ----------------------------------------------------------------------------------------------------------
def reference_files(ref_dir: Path = REF_DIR, required: set[str] | None = None) -> list[Path]:
    """Every reference .npz in ref_dir, sorted (build_shards' default); raises unless every required set is present."""
    from data_engine.build_shards import required_reference_sets
    from data_engine.guard import assert_not_quarantined
    assert_not_quarantined(ref_dir)
    files = sorted(Path(ref_dir).glob("*.npz"))
    required = required_reference_sets() if required is None else required
    missing = sorted(set(required) - {p.stem for p in files})
    if missing:
        raise SystemExit(f"reference hashes missing for {len(missing)} required set(s): refusing to match before full "
                         "decontamination (docs/compliance.md section 4)")
    return files


def match(raw: Path, plan: dict, sigs: dict, index) -> dict:
    """Deduper.hits on the pseudo-records with the stored signatures (module docstring). Returns the dropped training
    genes and fields and counts only."""
    from data_engine.decontam.index import Deduper, candidate_depad_rule
    pending = int((sigs["status"] == "pending").sum())
    if pending:
        raise ValueError(f"{pending} listed composite(s) not hashed yet: fetch and hash them before matching")
    fields = list(plan["field_gene"])
    genes = [plan["field_gene"][f] for f in fields]
    records = [{"dataset_id": ENTRY, "group": g, "image": str(composite_path(raw, f)), "relpath": f"images/{f}"}
               for f, g in zip(fields, genes)]
    hs = candidate_hashes_of(sigs)
    hit = Deduper(index).hits(records, hashes=hs)
    # rotation / flip attribution of the hits (a count only): match the hit images' own hashes again, row by row
    dih = index.is_dihedral()
    rows: dict[int, set] = {i: set() for i in hit}
    raw_items = [(i, hs[i]) for i in sorted(hit)]
    if raw_items:
        m = index.match(np.array([h[1] for _, h in raw_items], np.uint64), np.array([h[2] for _, h in raw_items],
                        np.uint64), np.stack([h[3] for _, h in raw_items]))
        for (i, _), r in zip(raw_items, m):
            rows[i] |= set(r)
        dp = [(i, v) for i, h in raw_items for v in h[4]]
        if dp:
            m = index.match(np.array([v[1] for _, v in dp], np.uint64), np.array([v[2] for _, v in dp], np.uint64),
                            np.stack([v[3] for _, v in dp]), **candidate_depad_rule())
            for (i, _), r in zip(dp, m):
                rows[i] |= set(r)
    if any(not r for r in rows.values()):
        raise RuntimeError("a Deduper hit has no matching row on re-match: inconsistent index")
    hit_genes = {genes[i] for i in hit}
    unchecked = [i for i, h in enumerate(hs) if h is None]
    alone = sorted({fields[i] for i in unchecked if genes[i] not in hit_genes})
    status = Counter(sigs["status"].tolist())
    dropped = sum(1 for f, g in zip(fields, genes) if g in hit_genes) + len(alone)
    counts = {"composites_listed": len(fields), "composites_hashed": status.get("ok", 0),
              "composites_missing": status.get("missing", 0), "composites_unreadable": status.get("unreadable", 0),
              "image_hits": len(hit), "image_hits_only_dihedral_rows": sum(1 for i in hit if all(dih[r] for r in rows[i])),
              "genes_listed": len(set(genes)), "genes_dropped": len(hit_genes),
              "fields_dropped_with_their_gene": dropped - len(alone), "fields_dropped_alone": len(alone),
              "records_dropped": dropped, "records_kept": len(fields) - dropped}
    return {"genes": sorted(hit_genes), "fields": alone, "counts": counts}


def write_drop_list(drop: dict, plan: dict, path: Path) -> dict:
    """The adapter's drop list (STATE_DIR/DROP_LIST, outside git): training-side ids only (raises on anything else).
    Returns the registry pin {drop_list, sha256}."""
    genes, fields = sorted(set(drop["genes"])), sorted(set(drop["fields"]))
    listed_genes = set(plan["field_gene"].values())
    bad = [g for g in genes if not F.GENE_ID.match(g) or g not in listed_genes] + \
        [f for f in fields if f not in plan["field_gene"]]
    if bad:
        raise ValueError(f"refused: {len(bad)} id(s) are not listed training genes or fields")
    if any(plan["field_gene"][f] in set(genes) for f in fields):
        raise ValueError("refused: a field is listed alone although its gene is dropped whole")
    d = {"entry": ENTRY,
         "description": "hpa_public_subcellular training ids dropped by the composite dedup: 'genes' = gene groups "
                        "(Ensembl gene ids) whose HPA red-green-blue composite of a training field matches a reference "
                        "set under build_shards' Deduper rule (every field of the gene is dropped); 'fields' = single "
                        "training fields whose composite was missing (HTTP 404) or unreadable (dropped alone). Applied "
                        "by data_engine/adapters/custom/hpa_public.py (registry adapter_args.composite_dedup pins this "
                        "file's sha256). Kept outside git: docs/compliance.md section 4.",
         "derivation": f"{MODULE} (signatures of the composites listed in "
                       f"data_engine/fetch_lists/{F.COMPOSITE_OUT.name}, fetched by "
                       f"data_engine.fetch_lists.hpa_public_images composites-fetch and deleted after hashing); "
                       "training-side ids only: no reference id, set name or distance",
         "list_sha256": list_digest(plan), "genes": genes, "fields": fields, "built": now()}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(d, indent=1) + "\n")
    os.replace(tmp, path)
    return {"drop_list": path.name, "sha256": file_digest(path)}      # no count: those stay in COUNTS (section 4)


def run_match(raw: Path, plan: dict, state_dir: Path = F.STATE_DIR, ref_dir: Path = REF_DIR,
              refs: list[Path] | None = None) -> dict:
    from data_engine.decontam.index import RefIndex
    sigs = load_sigs(Path(state_dir) / SIGS, plan)
    refs = reference_files(ref_dir) if refs is None else refs
    t0 = time.time()
    got = match(raw, plan, sigs, RefIndex.load(refs))
    pin = write_drop_list(got, plan, Path(state_dir) / DROP_LIST)
    summary = {"entry": ENTRY, "event": "composite_dedup", "module": MODULE, "counts": got["counts"],
               "registry_pin": pin, "reference_files": [{"file": p.name, "bytes": p.stat().st_size,
                                                         "mtime": int(p.stat().st_mtime)} for p in refs],
               "rule": "build_shards' Deduper: each reference row under build_reference_hashes.SET_MATCH_RULES, the "
                       "de-padded hash under CANDIDATE_DEPAD_RULE; a hit drops its whole gene group; a missing or "
                       "unreadable composite drops its own field",
               "drop_list": str(Path(state_dir) / DROP_LIST), "signatures": str(Path(state_dir) / SIGS),
               "seconds": round(time.time() - t0, 1), "time": now()}
    (Path(state_dir) / COUNTS).write_text(json.dumps(summary, indent=1) + "\n")
    return summary


# ---- registry / cache check -----------------------------------------------------------------------------------------
def check_registry(entry: dict, plan: dict, records: list[dict] | None = None, state_dir: Path | None = None) -> dict:
    """The registry pin (adapter_args.composite_dedup) equals the drop list on disk, every id is a training id of the
    composite list, and the compact cache's (or `records`') train records are exactly the listed fields minus the
    dropped ones, its holdout records the selection's holdout fields. Raises otherwise; returns counts."""
    from data_engine.adapters.custom import hpa_public as A
    args = dict(entry.get("adapter_args") or {})
    spec = dict(args.get("composite_dedup") or {})
    if not spec:
        raise ValueError(f"{ENTRY}: registry adapter_args has no composite_dedup")
    if state_dir is not None:
        spec["dir"] = str(state_dir)
    drop = A.load_composite_drop({"composite_dedup": spec})
    d = json.loads(A.composite_drop_path(spec).read_text())
    if d.get("list_sha256") != list_digest(plan):
        raise ValueError("the drop list was built from another composite list")
    listed = plan["field_gene"]
    if not drop.genes <= set(listed.values()) or not drop.fields <= set(listed):
        raise ValueError("the drop list names ids outside the composite list")
    keep = {f"images/{f}" for f, g in listed.items() if g not in drop.genes and f not in drop.fields}
    out = {"genes_dropped": len(drop.genes), "fields_dropped_alone": len(drop.fields), "train_kept": len(keep)}
    if records is None:
        from data_engine.adapters.core import compact_root
        cache = compact_root() / ENTRY / "records.jsonl"
        if not cache.exists():
            return {**out, "cache_checked": False}
        with open(cache) as f:
            records = [json.loads(line) for line in f]
    train = {r["relpath"] for r in records if r["split"] == "train"}
    if train != keep:
        raise ValueError(f"cache train records differ from the listed fields minus the drop list "
                         f"({len(train ^ keep)} relpaths differ)")
    holdout = {r["relpath"] for r in records if r["split"] == "holdout"}
    if holdout & {f"images/{f}" for f in listed}:
        raise ValueError("a listed training field is a holdout record")
    return {**out, "cache_checked": True, "cache_train": len(train), "cache_holdout": len(holdout)}


# ---- delete ---------------------------------------------------------------------------------------------------------
def delete_composites(raw: Path, plan: dict, state_dir: Path = F.STATE_DIR) -> dict:
    """Delete the composites below <raw>/COMPOSITE_DIR whose signatures are stored (status ok or unreadable, same sha256
    as when hashed) and every stale .part file; composites still 'pending' stay for the next hash run. Any other file,
    or a hashed composite whose bytes changed, stops the deletion before anything is removed. Logged in
    <raw>/download_log.jsonl."""
    from data_engine.fetch_lists import reference_only as R
    from data_engine.guard import assert_not_quarantined
    assert_not_quarantined(raw)
    s = load_sigs(Path(state_dir) / SIGS, plan)
    index = {f: i for i, f in enumerate(s["field"].tolist())}
    root = raw / F.COMPOSITE_DIR
    files = sorted(p for p in root.rglob("*") if p.is_file()) if root.exists() else []
    odd, gone, kept, changed = [], [], [], []
    for p in files:
        rel = p.relative_to(root).as_posix()
        field = rel.removesuffix(".part").removesuffix(f"_{F.COMPOSITE}.jpg")
        if not COMPOSITE_FILE.match(rel) or field not in index:
            odd.append(p)
        elif rel.endswith(".part"):
            gone.append(p)                                  # an interrupted request; the fetcher rewrites it
        elif s["status"][index[field]] in ("ok", "unreadable"):
            if file_digest(p) != s["sha256"][index[field]]:
                changed.append(p)
            gone.append(p)
        else:
            kept.append(p)
    if odd or changed:
        raise ValueError(f"{len(odd)} unexpected file(s) and {len(changed)} composite(s) changed since hashing below "
                         f"{root}, e.g. {(odd + changed)[:2]}: nothing deleted")
    sizes = sum(p.stat().st_size for p in gone)
    for p in gone:
        p.unlink()
    for d in sorted((p for p in root.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
        if not any(d.iterdir()):
            d.rmdir()
    for d in (root, root.parent):
        if d.exists() and not any(d.iterdir()):
            d.rmdir()
    line = {"dataset_id": ENTRY, "group": raw.name, "event": "dedup_only_deleted", "module": MODULE,
            "purpose": F.COMPOSITE_PURPOSE, "dest": F.COMPOSITE_DIR.as_posix(), "files_deleted": len(gone),
            "bytes_deleted": sizes, "files_kept_pending": len(kept), "signatures": str(Path(state_dir) / SIGS),
            "files": [], "human_actions": [], "skipped": [], "flags": [], "deferred": [], "time": now()}
    R.log(raw, line)
    return line


def confirm_deleted(raw: Path, entry_id: str = ENTRY) -> dict:
    """No file left below <raw>/_dedup_only; the raw fingerprint equals the compact cache's again (logged either way)."""
    from data_engine.adapters.core import compact_root, raw_fingerprint
    from data_engine.fetch_lists import reference_only as R
    top = raw / F.COMPOSITE_DIR.parts[0]
    left = R.files_left(top)
    fp = raw_fingerprint(raw)
    mf = compact_root() / entry_id / "manifest.json"
    match_ = (json.loads(mf.read_text()).get("raw_fingerprint") == fp) if mf.exists() else None
    line = {"dataset_id": entry_id, "group": raw.name, "module": MODULE, "purpose": F.COMPOSITE_PURPOSE,
            "dest": str(top), "event": "dedup_only_files_left" if left else "dedup_only_confirmed_deleted",
            "files_left": len(left), "raw_fingerprint": fp, "compact_raw_fingerprint_match": match_,
            "files": [], "human_actions": [], "skipped": [], "flags": [], "deferred": [], "time": now()}
    R.log(raw, line)
    if left:
        raise SystemExit(f"{len(left)} file(s) left below {top}, e.g. {left[:2]}")
    return line


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog=f"python -m {MODULE}", description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=["hash", "match", "delete", "confirm-deleted", "check"])
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    a = ap.parse_args(argv)
    from data_engine.download import raw_dir
    from data_engine.registry.ledger import load_entries
    entry = load_entries()[ENTRY]
    raw = raw_dir(entry)
    plan = F.load_composite_list()
    if a.action == "hash":
        F.check_training_only(plan, entry, raw)
        print(json.dumps(hash_composites(raw, plan, workers=a.workers), indent=1))
    elif a.action == "match":
        s = run_match(raw, plan)
        print(json.dumps({"registry_pin": s["registry_pin"], "counts_log": str(F.STATE_DIR / COUNTS)}, indent=1))
    elif a.action == "delete":
        print(json.dumps({k: v for k, v in delete_composites(raw, plan).items() if k != "purpose"}, indent=1))
    elif a.action == "confirm-deleted":
        print(json.dumps(confirm_deleted(raw), indent=1))
    else:                                       # pass / fail only: the counts stay in COUNTS (section 4)
        got = check_registry(entry, plan)
        print(json.dumps({"ok": True, "cache_checked": got["cache_checked"],
                          "counts_log": str(F.STATE_DIR / COUNTS)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
