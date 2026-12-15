"""RadImageNet-VQA (registry radimagenet_vqa_ct_mri_pathology; Hugging Face raidium/RadImageNet-VQA at revision 9add2548):
RadImageNet's native labels on the official training split (alignment/train-*.parquet, one row per image), trained as
ungrounded classification of the pathology class within its modality and region: '<modality> <location>: <pathology>'
(adapter_args.native_format). The release's generated captions and questions are never read: the conversations column
is never selected, and neither are the validation, instruct or benchmark files, which are never fetched.

Written as a draft on 2026-12-15 from the card's declared features; checked on the real files at the intake of
2026-12-15 (tier C, numbers only: no image was decoded for viewing or shown). What the files showed:
- one parquet schema in all 59 files: image {bytes, path}, conversations [{from, value}] (never selected), metadata
  {content_type, correct_text (null on every row), is_abnormal, location, modality, pathology, question_id}; 750,009 rows
  in 295 row groups;
- the metadata strings are RadImageNet's own: modality 'ct' / 'mri', eight locations, folder-style pathology strings
  (e.g. 'bil_dil', 'post_op', 'ca++_tendinosis', 'pituatary_lesion'); 150 classes, registered from the label pass;
- NORMAL ('normal') holds 196,507 rows and is_abnormal agrees with it on every row;
- no patient or study id: question_id and content_type each hold one value for all rows, and image.path is a bare file
  name with a per-image running index; each image is its own group (holdout_frac 0);
- every image is an 8-bit RGB PNG of 224 x 224 pixels; 35,071 groups of byte-identical images (70,321 rows), 1,060 of
  them under two or more classes. The keep step uses the hash index (`hashes`) to exclude every row of a group with
  conflicting classes or with more than adapter_args.dup_max_copies copies, and keeps one copy of a same-class group.

Every step refuses while the guard excludes the entry (configs/denylist.yaml: 'RadImageNet' in excluded_datasets, exact
id + name exceptions only) or while its ledger row is not approved (a placeholder permission counts as none). After the
user's stamp and gate acceptance (numbers only; tier C images are never viewed):
  uv run python -m data_engine.adapters.custom.radimagenet_vqa allow-list  # raw/<group>/_fetch/hf/allow_ids.json (59 ids)
  uv run python -m data_engine.download radimagenet_vqa_ct_mri_pathology   # those 59 files only (fetch_config allow_from)
  uv run python -m data_engine.adapters.custom.radimagenet_vqa verify      # bytes and git blob id of each file
  uv run python -m data_engine.adapters.custom.radimagenet_vqa labels      # label pass (label columns only) -> _index/
  uv run python -m data_engine.adapters.custom.radimagenet_vqa hashes      # sha1 of each row's image bytes -> _index/
  uv run python -m data_engine.adapters.custom.radimagenet_vqa keep        # stratified keep list -> _fetch/keep.json
Then data_engine.adapters.check and data_engine.compact, as for every entry. iter_records reads the image column only for
the row groups that hold kept rows, and writes each kept image once, byte for byte as stored, to _derived/images/.
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context

ENTRY_ID = "radimagenet_vqa_ct_mri_pathology"
REPO = "raidium/RadImageNet-VQA"
RAW = Path("/home/prachh/work/mmbu/raw")
TRAIN_RE = re.compile(r"alignment/train-(\d{5})-of-(\d{5})\.parquet")
DEFAULT_COLUMNS = {"modality": "metadata.modality", "location": "metadata.location", "pathology": "metadata.pathology",
                   "is_abnormal": "metadata.is_abnormal", "image": "image.bytes", "image_path": "image.path"}
LABEL_KEYS = ("modality", "location", "pathology", "is_abnormal", "image_path")
NORMAL = "normal"                     # the pathology string of normal images (196,507 rows = paper Table 5 'Normal')
MAGIC = ((b"\x89PNG\r\n\x1a\n", ".png"), (b"\xff\xd8\xff", ".jpg"))
VERIFIED = "files_verified.json"
LABELS = "labels.json"
HASHES = "image_sha1.json"
DUP_MAX_COPIES = 3                    # default of adapter_args.dup_max_copies


# ---- entry, gate and the 59 files --------------------------------------------------------------------------------------
def load_entry() -> dict:
    from data_engine.registry.ledger import DATASETS
    return yaml.safe_load((DATASETS / f"{ENTRY_ID}.yaml").read_text())


def gate(entry: dict, ledger: dict | None = None) -> None:
    """Refuses unless the guard lets this exact entry through (its id and name, an excluded_dataset_exceptions record
    taken whole) and its ledger row is approved with the permission recorded (no placeholder: ledger.permission_on_file)."""
    from data_engine.guard import assert_entry_not_excluded
    from data_engine.registry.ledger import assert_dataset_approved
    assert_entry_not_excluded(entry)
    assert_dataset_approved(entry["id"], ledger, {entry["id"]: entry})


def hf_ref(entry: dict) -> dict:
    refs = [r for r in entry["source"].get("download", []) if r.get("method") == "hf" and r.get("ref") == REPO]
    if len(refs) != 1:
        raise AdapterError(f"{entry['id']}: expected exactly one hf ref to {REPO}, found {len(refs)}")
    return refs[0]


def train_files(entry: dict) -> list[dict]:
    """The hf ref's only_files, which must be exactly the official training files alignment/train-NNNNN-of-MMMMM.parquet
    with NNNNN = 0 .. MMMMM - 1 and MMMMM = adapter_args.expected.files (59): no validation, instruct or benchmark file."""
    from data_engine.registry.validate import only_files_of
    ref = hf_ref(entry)
    names, problems = only_files_of(ref)
    if problems or not names:
        raise AdapterError(f"{entry['id']}: only_files: {problems[0] if problems else 'missing'}")
    n = int(entry["adapter_args"]["expected"]["files"])
    want = [f"alignment/train-{i:05d}-of-{n:05d}.parquet" for i in range(n)]
    if sorted(names) != want:
        raise AdapterError(f"{entry['id']}: only_files must be exactly the {n} files alignment/train-*-of-{n:05d}.parquet")
    return sorted(ref["only_files"], key=lambda f: f["filename"])


def allow_ids(entry: dict) -> list[str]:
    """The ids of fetch_config <group>.hf.allow_from ('00000' .. '00058'), one per training file."""
    return [TRAIN_RE.fullmatch(f["filename"]).group(1) for f in train_files(entry)]


def allow_patterns(entry: dict, hcfg: dict) -> list[str]:
    """What data_engine.download.hf_allow_patterns builds from allow_ids and this fetch_config block (same rule)."""
    ids = allow_ids(entry)
    return sorted(set(hcfg.get("allow_patterns") or []) | {t.replace("{id}", i) for i in ids
                                                            for t in hcfg.get("allow_templates") or []})


def write_allow_list(entry: dict, raw_root: Path = RAW, ledger: dict | None = None) -> Path:
    """Writes fetch_config allow_from for the downloader, after the gate, refusing unless the patterns it yields are
    exactly the ref's only_files."""
    gate(entry, ledger)
    from data_engine.download import group_file
    from data_engine.fetchers import load_config
    group = entry["source"]["download_group"]
    hcfg = (load_config().get(group) or {}).get("hf") or {}
    path = group_file(raw_root / group, hcfg.get("allow_from"))
    if path is None:
        raise AdapterError(f"fetch_config {group}.hf.allow_from is missing")
    if allow_patterns(entry, hcfg) != sorted(f["filename"] for f in train_files(entry)):
        raise AdapterError(f"fetch_config {group}.hf would not request exactly the ref's only_files; nothing written")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"entry": entry["id"], "revision": hf_ref(entry)["revision"],
                                "ids": allow_ids(entry)}, indent=1) + "\n")
    return path


# ---- files on disk -----------------------------------------------------------------------------------------------------
def snapshot_dir(raw: Path, args: dict) -> Path:
    return raw / str(args.get("snapshot_dir") or "_hf/raidium__RadImageNet-VQA")


def index_dir(raw: Path, args: dict) -> Path:
    return raw / str(args.get("index_dir") or "_index")


def local_parquets(snap: Path) -> list[str]:
    if not snap.is_dir():
        return []
    return sorted(p.relative_to(snap).as_posix() for p in snap.rglob("*.parquet")
                  if ".cache" not in p.relative_to(snap).parts)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def _only_digest(files: list[dict]) -> str:
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def verify_files(entry: dict, raw: Path, args: dict) -> dict:
    """Each of the 59 files: its size equals the ref's bytes, and the git blob id of its LFS pointer (fetchers.lfs_blob_oid,
    from its sha256) equals the ref's git_oid, the id the HF tree API listed at the pinned revision. A parquet file under
    the snapshot that is not an official training file stops everything, unread. Writes _index/files_verified.json."""
    from data_engine.fetchers import lfs_blob_oid
    files, snap = train_files(entry), snapshot_dir(raw, args)
    names = [f["filename"] for f in files]
    on_disk = local_parquets(snap)
    extra, missing = sorted(set(on_disk) - set(names)), sorted(set(names) - set(on_disk))
    if extra:
        raise AdapterError(f"{len(extra)} parquet files that are not official training files are on disk (never read; "
                           f"remove them and find out how they came): {extra[:3]}")
    if missing:
        raise AdapterError(f"{len(missing)} training files missing (rerun data_engine.download): {missing[:3]}")
    out = []
    for f in files:
        p = snap / f["filename"]
        size = p.stat().st_size
        if size != f["bytes"]:
            raise AdapterError(f"{f['filename']}: {size} bytes, the ref says {f['bytes']}")
        digest = _sha256(p)
        oid = lfs_blob_oid(digest, size)
        if oid != f["git_oid"]:
            raise AdapterError(f"{f['filename']}: git blob id {oid} of its LFS pointer differs from the ref's {f['git_oid']}")
        out.append({"filename": f["filename"], "bytes": size, "sha256": digest, "git_oid": oid})
    doc = {"entry": entry["id"], "revision": hf_ref(entry)["revision"], "only_files_sha256": _only_digest(files),
           "files": out, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    d = index_dir(raw, args)
    d.mkdir(parents=True, exist_ok=True)
    (d / VERIFIED).write_text(json.dumps(doc, indent=1) + "\n")
    return doc


def check_verified(entry: dict, raw: Path, args: dict) -> None:
    """Every read starts here: the verify record must name exactly the ref's only_files and nothing else may be on disk."""
    files = train_files(entry)
    p = index_dir(raw, args) / VERIFIED
    if not p.exists():
        raise AdapterError(f"{entry['id']}: {p.name} missing (run `... radimagenet_vqa verify` after the download)")
    doc = json.loads(p.read_text())
    if doc.get("entry") != entry["id"] or doc.get("only_files_sha256") != _only_digest(files):
        raise AdapterError(f"{entry['id']}: {p.name} was written for other files (rerun verify)")
    snap = snapshot_dir(raw, args)
    if local_parquets(snap) != sorted(f["filename"] for f in files):
        raise AdapterError(f"{entry['id']}: the parquet files on disk are not exactly the verified training files")
    for f in doc["files"]:
        if (snap / f["filename"]).stat().st_size != f["bytes"]:
            raise AdapterError(f"{f['filename']}: changed since verify (rerun verify)")


# ---- reading (column projection) ---------------------------------------------------------------------------------------
def columns(args: dict) -> dict:
    return {**DEFAULT_COLUMNS, **(args.get("columns") or {})}


def _leaf(table, dotted: str):
    """The pyarrow array of a dotted leaf path ('metadata.pathology') in a column-projected table."""
    top, *rest = dotted.split(".")
    arr = table.column(top).combine_chunks()
    for part in rest:
        arr = arr.field(part)
    return arr


def _parquet(path: Path):
    import pyarrow.parquet as pq
    return pq.ParquetFile(path)


def _check_columns(pf, path: Path, wanted: list[str]) -> None:
    leaves = {pf.schema.column(i).path for i in range(pf.metadata.num_columns)}
    missing = [c for c in wanted if c not in leaves]
    if missing:
        raise AdapterError(f"{path.name}: column paths {missing} are not in the file (CHECK adapter_args.columns)")


def read_labels(path: Path, cols: dict) -> list[tuple]:
    """(modality, location, pathology, is_abnormal, image path) per row in file order, reading ONLY these label columns
    (column projection): the image bytes and the generated text are never read here."""
    pf = _parquet(path)
    wanted = [cols[k] for k in LABEL_KEYS]
    _check_columns(pf, path, wanted)
    rows: list[tuple] = []
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=wanted)
        rows += list(zip(*(_leaf(t, c).to_pylist() for c in wanted)))
    return rows


def native_of(fmt: str, modality, location, pathology) -> str:
    vals = {"modality": modality, "location": location, "pathology": pathology}
    for k, v in vals.items():
        if not isinstance(v, str) or not v:
            raise AdapterError(f"a row without a {k} string ({v!r}); CHECK the metadata")
    return fmt.format(**vals)


def _path_shape(s: str | None) -> str:
    """The shape of an image path with digits and letters collapsed ('9' / 'a'), so path layouts can be compared and an
    id-like field spotted without printing any path."""
    if not s:
        return "<none>"
    return re.sub(r"a+", "a", re.sub(r"9+", "9", re.sub(r"[A-Za-z]", "a", re.sub(r"\d", "9", s))))


def label_pass(entry: dict, raw: Path, args: dict) -> dict:
    """Reads the label columns of the 59 verified files and writes _index/labels.json: per file its row count and each
    row's class code, the observed classes with counts, and numbers-only checks (row total, is_abnormal against the
    normal class, image-path counts and shapes). Refuses (no keep list can follow) if a class is not registered, the row
    total differs from adapter_args.expected.rows or is_abnormal disagrees with the class more often than allowed."""
    check_verified(entry, raw, args)
    cols, fmt = columns(args), args["native_format"]
    natives = {lab["native"] for lab in entry["labels"]}
    snap, code_of, per_file = snapshot_dir(raw, args), {}, []
    counts, shapes, path_seen = Counter(), Counter(), set()
    flags = Counter({"is_abnormal_disagrees": 0, "image_path_present": 0})   # reported even when zero
    for f in train_files(entry):
        codes = []
        for mod, loc, pat, abn, ipath in read_labels(snap / f["filename"], cols):
            nat = native_of(fmt, mod, loc, pat)
            codes.append(code_of.setdefault(nat, len(code_of)))
            counts[nat] += 1
            normal = isinstance(pat, str) and pat.lower() == NORMAL
            flags["is_abnormal_true" if abn is True else "is_abnormal_false" if abn is False else "is_abnormal_other"] += 1
            if (abn is True and normal) or (abn is False and not normal) or abn not in (True, False):
                flags["is_abnormal_disagrees"] += 1
            flags["image_path_present"] += bool(ipath)
            if ipath:
                path_seen.add(hashlib.sha1(str(ipath).encode()).hexdigest())
            shapes[_path_shape(ipath)] += 1
        per_file.append({"filename": f["filename"], "rows": len(codes), "codes": codes})
    classes = sorted(code_of, key=code_of.get)
    total = sum(f["rows"] for f in per_file)
    doc = {"entry": entry["id"], "native_format": fmt, "rows": total, "classes": classes,
           "class_counts": {c: counts[c] for c in classes},
           "unregistered": {c: counts[c] for c in classes if c not in natives},
           "registered_unseen": sorted(natives - set(classes)),
           "checks": dict(flags) | {"image_path_distinct": len(path_seen)},
           "image_path_shapes_top": [list(x) for x in shapes.most_common(10)], "files": per_file,
           "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    d = index_dir(raw, args)
    d.mkdir(parents=True, exist_ok=True)
    (d / LABELS).write_text(json.dumps(doc) + "\n")
    problems = []
    if doc["unregistered"]:
        problems.append(f"{len(doc['unregistered'])} classes are not registered (labels.json 'unregistered'; correct "
                        "the registry labels and per_class_overrides, then rerun)")
    if total != int(args["expected"]["rows"]):
        problems.append(f"{total} rows, adapter_args.expected.rows is {args['expected']['rows']}")
    if flags["is_abnormal_disagrees"] > int(args.get("abnormal_disagree_max", 0)):
        problems.append(f"is_abnormal disagrees with the class on {flags['is_abnormal_disagrees']} rows")
    if problems:
        raise AdapterError(f"{entry['id']}: label pass written to {d / LABELS}, but: " + "; ".join(problems))
    return doc


def hash_pass(entry: dict, raw: Path, args: dict) -> dict:
    """sha1 (first 16 hex digits) of every row's image bytes, per verified file in row order, reading ONLY the image
    column (column projection): the bytes are hashed, never decoded or shown. Writes _index/image_sha1.json, which the
    keep step uses to find byte-identical images (the release holds 35,071 such groups)."""
    check_verified(entry, raw, args)
    col, snap, per_file = columns(args)["image"], snapshot_dir(raw, args), []
    for f in train_files(entry):
        path = snap / f["filename"]
        pf = _parquet(path)
        _check_columns(pf, path, [col])
        hs: list[str] = []
        for i in range(pf.num_row_groups):
            arr = _leaf(pf.read_row_group(i, columns=[col]), col)
            for j in range(len(arr)):
                data = arr[j].as_py()
                if not data:
                    raise AdapterError(f"{path.name}: row {len(hs)} holds no image bytes")
                hs.append(hashlib.sha1(data).hexdigest()[:16])
        per_file.append({"filename": f["filename"], "rows": len(hs), "sha1_16": hs})
    sizes = Counter(Counter(h for f in per_file for h in f["sha1_16"]).values())
    doc = {"entry": entry["id"], "rows": sum(f["rows"] for f in per_file), "files": per_file,
           "identical_group_sizes": {str(k): v for k, v in sorted(sizes.items())}, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    d = index_dir(raw, args)
    d.mkdir(parents=True, exist_ok=True)
    (d / HASHES).write_text(json.dumps(doc) + "\n")
    return doc


# ---- keep list ---------------------------------------------------------------------------------------------------------
def _labels_doc(entry: dict, raw: Path, args: dict) -> tuple[dict, str]:
    p = index_dir(raw, args) / LABELS
    if not p.exists():
        raise AdapterError(f"{entry['id']}: {p.name} missing (run `... radimagenet_vqa labels`)")
    blob = p.read_bytes()
    doc = json.loads(blob)
    if doc.get("entry") != entry["id"] or doc.get("native_format") != args["native_format"]:
        raise AdapterError(f"{p.name} was written for another entry or native_format (rerun labels)")
    if [f["filename"] for f in doc["files"]] != [f["filename"] for f in train_files(entry)]:
        raise AdapterError(f"{p.name} does not cover exactly the ref's only_files (rerun labels)")
    return doc, hashlib.sha256(blob).hexdigest()


def _hashes_doc(entry: dict, raw: Path, args: dict, labels: dict) -> tuple[dict, str]:
    """The image hash index, refused unless it covers the label index's files with the same row counts."""
    p = index_dir(raw, args) / HASHES
    if not p.exists():
        raise AdapterError(f"{entry['id']}: {p.name} missing (run `... radimagenet_vqa hashes`)")
    blob = p.read_bytes()
    doc = json.loads(blob)
    if doc.get("entry") != entry["id"] or [(f["filename"], f["rows"]) for f in doc["files"]] != \
            [(f["filename"], f["rows"]) for f in labels["files"]] or \
            any(len(f["sha1_16"]) != f["rows"] for f in doc["files"]):
        raise AdapterError(f"{p.name} does not cover the label index's files and rows (rerun hashes)")
    return doc, hashlib.sha256(blob).hexdigest()


def member(filename: str, row: int) -> str:
    return f"{Path(filename).stem}:{row:06d}"


def identical_image_exclusions(entry: dict, labels: dict, hashes: dict, max_copies: int) -> dict[str, str]:
    """Rows left out of the keep list because their image bytes recur (sha1 index): every row of a byte-identical group
    under two or more classes ('conflicting_classes': one image cannot train two answers) or with more than max_copies
    rows ('over_max_copies'); in a same-class group, every row but the first in the keep order ('duplicate_copy')."""
    order = (lambda m: hashlib.sha1(f"{entry['id']}:{m}".encode()).hexdigest())
    groups: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for fl, fh in zip(labels["files"], hashes["files"]):
        for row, (code, h) in enumerate(zip(fl["codes"], fh["sha1_16"])):
            groups[h].append((member(fl["filename"], row), labels["classes"][code]))
    out: dict[str, str] = {}
    for rows in groups.values():
        if len(rows) < 2:
            continue
        if len(rows) > max_copies or len({c for _, c in rows}) > 1:
            why = "over_max_copies" if len(rows) > max_copies else "conflicting_classes"
            out.update((m, why) for m, _ in rows)
        else:
            out.update((m, "duplicate_copy") for m in sorted((m for m, _ in rows), key=order)[1:])
    return out


def build_keep(entry: dict, raw: Path, args: dict) -> dict:
    """Stratified keep list: per registered class at most adapter_args.per_class_cap rows, the first ones in a fixed hash
    order (sha1 of '<entry id>:<member>'), so the list does not depend on file order and is reproducible, after the
    identical-image exclusions (identical_image_exclusions, from the hash index). Writes adapter_args.keep_from
    ({members, sha256_of_names}, plus each member's class, the counts and the exclusions by reason)."""
    from data_engine.download import group_file, names_sha256
    doc, labels_sha = _labels_doc(entry, raw, args)
    natives = {lab["native"] for lab in entry["labels"]}
    bad = [c for c in doc["classes"] if c not in natives]
    if bad:
        raise AdapterError(f"{len(bad)} observed classes are not registered (e.g. {bad[0]!r}); no keep list")
    hashes, hashes_sha = _hashes_doc(entry, raw, args, doc)
    cap, max_copies = int(args["per_class_cap"]), int(args.get("dup_max_copies", DUP_MAX_COPIES))
    excluded = identical_image_exclusions(entry, doc, hashes, max_copies)
    by_class: dict[str, list[str]] = defaultdict(list)
    released: Counter = Counter()
    for f in doc["files"]:
        for row, code in enumerate(f["codes"]):
            cls, m = doc["classes"][code], member(f["filename"], row)
            released[cls] += 1
            if m not in excluded:
                by_class[cls].append(m)
    order = (lambda m: hashlib.sha1(f"{entry['id']}:{m}".encode()).hexdigest())
    classes = {}
    for cls in sorted(by_class):
        for m in sorted(by_class[cls], key=order)[:cap]:
            classes[m] = cls
    members = sorted(classes)
    keep = {"entry": entry["id"], "per_class_cap": cap, "dup_max_copies": max_copies, "labels_sha256": labels_sha,
            "image_sha1_sha256": hashes_sha, "members": members, "sha256_of_names": names_sha256(members),
            "classes": classes, "class_counts": dict(sorted(released.items())),
            "eligible_counts": {c: len(v) for c, v in sorted(by_class.items())},
            "excluded": dict(sorted(Counter(excluded.values()).items())),
            "kept_counts": dict(sorted(Counter(classes.values()).items())), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    path = group_file(raw, args.get("keep_from"))
    if path is None:
        raise AdapterError("adapter_args.keep_from is missing")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(keep) + "\n")
    return keep


def load_keep(entry: dict, raw: Path, args: dict) -> dict:
    """The keep list, refused if edited by hand (download.load_keep_list), built for another entry, cap or copy limit,
    or built from a label or image hash index other than the ones on disk."""
    from data_engine.download import group_file, load_keep_list
    path = group_file(raw, args.get("keep_from"))
    if path is None or not path.exists():
        raise AdapterError(f"{entry['id']}: keep list {args.get('keep_from')} missing (run `... radimagenet_vqa keep`)")
    try:
        load_keep_list(path)
    except ValueError as e:
        raise AdapterError(str(e)) from None
    keep = json.loads(path.read_text())
    labels, labels_sha = _labels_doc(entry, raw, args)
    _, hashes_sha = _hashes_doc(entry, raw, args, labels)
    if keep.get("entry") != entry["id"] or keep.get("per_class_cap") != int(args["per_class_cap"]) or \
            keep.get("dup_max_copies") != int(args.get("dup_max_copies", DUP_MAX_COPIES)) or \
            keep.get("labels_sha256") != labels_sha or keep.get("image_sha1_sha256") != hashes_sha or \
            set(keep.get("classes") or {}) != set(keep["members"]):
        raise AdapterError(f"{path.name} does not belong to this entry, cap, copy limit and indexes (rebuild it with keep)")
    return keep


# ---- images ------------------------------------------------------------------------------------------------------------
def _ext(data: bytes) -> str:
    for magic, ext in MAGIC:
        if data.startswith(magic):
            return ext
    raise AdapterError(f"an image that is neither PNG nor JPEG (first bytes {data[:4]!r}); CHECK the encodings")


def _derived(raw: Path, args: dict, stem: str, row: int) -> Path | None:
    base = raw / str(args.get("derived_dir") or "_derived/images") / stem
    for _, ext in MAGIC:
        p = base / f"{row:06d}{ext}"
        if p.exists():
            return p
    return None


def write_images(path: Path, cols: dict, rows: list[int], out_dir: Path) -> int:
    """Writes the image bytes of the given rows (file-global row numbers) exactly as stored, reading only the image column
    of the row groups that hold them (column projection plus row-group selection)."""
    pf = _parquet(path)
    _check_columns(pf, path, [cols["image"]])
    starts, n = [], 0
    for i in range(pf.num_row_groups):
        starts.append(n)
        n += pf.metadata.row_group(i).num_rows
    by_group: dict[int, list[int]] = defaultdict(list)
    for r in rows:
        if not 0 <= r < n:
            raise AdapterError(f"{path.name}: row {r} outside 0..{n - 1}")
        g = bisect.bisect_right(starts, r) - 1
        by_group[g].append(r)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for g in sorted(by_group):
        arr = _leaf(pf.read_row_group(g, columns=[cols["image"]]), cols["image"])
        for r in by_group[g]:
            data = arr[r - starts[g]].as_py()
            if not data:
                raise AdapterError(f"{path.name}: row {r} holds no image bytes")
            out = out_dir / f"{r:06d}{_ext(data)}"
            tmp = out.with_name(f".{out.name}.tmp")
            tmp.write_bytes(data)
            os.replace(tmp, out)
            written += 1
    return written


def iter_records(ctx: Context):
    entry, args, raw = ctx.entry, ctx.args, ctx.raw
    gate(entry)
    check_verified(entry, raw, args)
    keep = load_keep(entry, raw, args)
    natives = {lab["native"] for lab in entry["labels"]}
    cols, fmt = columns(args), args["native_format"]
    snap = snapshot_dir(raw, args)
    by_stem: dict[str, list[int]] = defaultdict(list)
    for m in keep["members"]:
        stem, row = m.rsplit(":", 1)
        by_stem[stem].append(int(row))
    files = {Path(f["filename"]).stem: f["filename"] for f in train_files(entry)}
    unknown = sorted(set(by_stem) - set(files))
    if unknown:
        raise AdapterError(f"keep list names files that are not official training files: {unknown[:3]}")
    for stem in sorted(by_stem):
        if not ctx.usable("train"):          # every file is official training material (only_files)
            return
        path, rows = snap / files[stem], sorted(by_stem[stem])
        labels = read_labels(path, cols)     # the keep list's class is checked against the file itself
        todo = [r for r in rows if _derived(raw, args, stem, r) is None]
        if todo:
            ctx.stats["images_written"] += write_images(path, cols, todo,
                                                        raw / str(args.get("derived_dir") or "_derived/images") / stem)
        for r in rows:
            mod, loc, pat, _, _ = labels[r]
            nat = native_of(fmt, mod, loc, pat)
            if nat != keep["classes"][member(files[stem], r)] or nat not in natives:
                raise AdapterError(f"{stem}:{r:06d}: class {nat!r} differs from the keep list or is not registered")
            img = _derived(raw, args, stem, r)
            with Image.open(img) as im:      # numbers only: size and mode, never shown
                w, h, mode = im.size[0], im.size[1], im.mode
            ctx.stats[f"image_mode:{mode}"] += 1
            ctx.stats[f"image_format:{img.suffix}"] += 1
            yield ctx.record(img, img.relative_to(raw).as_posix(), "train", labels=[nat], size=[w, h],
                             group_override=f"{stem}:{r:06d}")


# ---- CLI ---------------------------------------------------------------------------------------------------------------
def main(argv=None) -> int:
    from data_engine.guard import ComplianceError
    ap = argparse.ArgumentParser(description="RadImageNet-VQA intake steps (each refuses until the gates open)")
    ap.add_argument("command", choices=["allow-list", "verify", "labels", "hashes", "keep"])
    ap.add_argument("--raw", type=Path, default=RAW, help="raw root (the group dir is <raw>/<download_group>)")
    a = ap.parse_args(argv)
    entry = load_entry()
    args, raw = entry.get("adapter_args") or {}, a.raw / entry["source"]["download_group"]
    try:
        if a.command == "allow-list":
            out = {"written": str(write_allow_list(entry, a.raw)), "ids": len(allow_ids(entry))}
        else:
            gate(entry)
            if a.command == "verify":
                doc = verify_files(entry, raw, args)
                out = {"files": len(doc["files"]), "bytes": sum(f["bytes"] for f in doc["files"])}
            elif a.command == "labels":
                doc = label_pass(entry, raw, args)
                out = {k: doc[k] for k in ("rows", "checks", "registered_unseen")} | {"classes": len(doc["classes"])}
            elif a.command == "hashes":
                doc = hash_pass(entry, raw, args)
                out = {"rows": doc["rows"], "identical_group_sizes": doc["identical_group_sizes"]}
            else:
                keep = build_keep(entry, raw, args)
                out = {"members": len(keep["members"]), "classes": len(keep["kept_counts"]), "excluded": keep["excluded"],
                       "sha256_of_names": keep["sha256_of_names"]}
    except (AdapterError, ComplianceError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
