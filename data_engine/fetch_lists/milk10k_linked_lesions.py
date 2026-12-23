"""MILK10k (registry milk10k_diagnosis): the linked-lesion exclusion list and the extraction list.

  uv run python -m data_engine.fetch_lists.milk10k_linked_lesions build --since <date> [--column <table>:<field>] [--no-column] [--dry-run]
  uv run python -m data_engine.fetch_lists.milk10k_linked_lesions api        # ISIC Archive public API (facet counts)
  uv run python -m data_engine.fetch_lists.milk10k_linked_lesions members    # after the download pass that kept the zip

Nothing here runs before the ledger stamp: the three training tables and the image zip are download refs of the entry,
fetched by the guarded downloader (NA-11 of docs/overhaul_addendum_newdata_2026-12-21.md). No MILK10k Benchmark file is
ever fetched or read.

Why (addendum section 3.3 row 7, READY item 17): the release says that 'if a dermatoscopic image of the same lesion was
previously included in ISIC, its corresponding ISIC identifier' is in the metadata (DataCite doi:10.34970/648456 and
ISIC collection 425); the authors' Dataverse copy says 'its corresponding existing ISIC lesion identifier'. Such a lesion
was photographed earlier, possibly for an ISIC challenge test or validation split. Compliance text C-1 compares image
ids only, so the cautious default excludes every such lesion, with both its images:
  - linked by column: a lesion with a non-empty value in a reference column of the training metadata or supplement (a
    column, other than the image's own id and lesion id, whose non-empty values are all ISIC image ids ISIC_nnnnnnn or
    ISIC lesion ids IL_nnnnnnn; found from the values, or named with --column after reading the headers);
  - linked by lesion id: a lesion whose ISIC lesion id has public images outside MILK10k (collection 425), found on the
    ISIC Archive's public facet endpoint (the release may have attached the new images to the existing ISIC lesion).
The `api` step also records how many referenced ids and linked lesions sit in the ISIC 2016-2020 challenge test and
validation collections (61, 62, 64, 67, 68, 69, 71, 72, 73; names checked on the ISIC API on 2026-12-21), the training
collections (60, 63, 65, 66, 70, 74) and the MILK10k Benchmark (424). The exclusion does not depend on these counts.

Steps (download passes are `uv run python -m data_engine.download milk10k_diagnosis`; fetch_config
milk10k.extract.include_from = fetch_lists/milk10k_members.json):
  1. Pass 1: the three CSVs are fetched; the zip is deferred because the member list does not exist yet.
  2. `build` reads the ground truth, the metadata and the supplement once (the adapter's strict checks), writes
     milk10k_linked_lesions.json with the column-linked lesions and 'api': null, and an empty member list.
  3. `api` runs the facet counts (per lesion from the lesion_id buckets, 10 lesions per request), adds the
     lesions linked by lesion id and writes the 'api' section. The adapter refuses to run before this step.
  4. Pass 2: the zip is fetched whole; with the empty list nothing is written and the downloader keeps it (ExtractStop).
  5. `members` reads its central directory (names only, no member data) and lists the image members whose stem is a
     training image of a kept lesion, plus the release's own LICENSE / ATTRIBUTION / README text files.
  6. Pass 3: only the listed members are written and the zip is deleted.
Images of linked lesions, and any member that the training metadata does not list, are never written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from urllib.parse import quote, urlencode

import yaml

from data_engine.adapters.core import IMG_EXTS, AdapterError
from data_engine.adapters.custom.milk10k import (id_key, pick_column, read_csv, read_ground_truth, read_metadata)

HERE = Path(__file__).resolve().parent
ENTRY_ID = "milk10k_diagnosis"
ENTRY = HERE.parent / "registry" / "datasets" / f"{ENTRY_ID}.yaml"
RAW = Path("/home/prachh/work/mmbu/raw/milk10k")
LINKED_OUT = HERE / "milk10k_linked_lesions.json"
MEMBERS_OUT = HERE / "milk10k_members.json"
ZIP = "MILK10k_Training_Input.zip"
API = "https://api.isic-archive.com/api/v2/images/facets/"
MILK10K = 425
TEST_OR_VALIDATION = {61: "Challenge 2016: Test", 62: "Challenge 2018: Task 1-2: Validation",
                      64: "Challenge 2018: Task 1-2: Test", 67: "Challenge 2018: Task 3: Test", 68: "Challenge 2020: Test",
                      69: "Challenge 2017: Test", 71: "Challenge 2017: Validation", 72: "Challenge 2019: Test",
                      73: "Challenge 2018: Task 3: Validation"}
TRAINING = {60: "Challenge 2017: Training", 63: "Challenge 2018: Task 1-2: Training", 65: "Challenge 2019: Training",
            66: "Challenge 2018: Task 3: Training", 70: "Challenge 2020: Training", 74: "Challenge 2016: Training"}
BENCHMARK = {424: "MILK10k Benchmark"}
REF = re.compile(r"(?:ISIC|IL)_\d{7}")
LESION = re.compile(r"IL_\d{7}")
EXCLUDE_PATTERN = r"IL_\d{7}"          # training_exclude pattern: the lesion id in a record's group
CHUNK = 40
BUCKETS = 10                           # the facet endpoint lists the 10 largest lesion_id buckets of a query
DOC = re.compile(r"(?i)^(?:licen[cs]e|attribution|readme)[^/]*\.(?:txt|md|pdf|html?)$")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def names_sha(names) -> str:
    return hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest()


def entry() -> dict:
    return yaml.safe_load(ENTRY.read_text())


NULLS = {"", "na", "n/a", "nan", "none", "null", "-"}


def ref_tokens(value) -> list[str] | None:
    """The ISIC ids in a reference cell ([] when empty or a null token such as 'NaN'), or None when the cell holds
    anything else."""
    s = str(value or "").strip()
    if s.lower() in NULLS:
        return []
    toks = [id_key(t) for t in re.split(r"[;,|\s]+", s) if t]
    return toks if all(REF.fullmatch(t) for t in toks) else None


def candidate_columns(header: list[str], rows: list[dict], own: set[str]) -> list[str]:
    """Header fields, other than `own`, whose non-empty cells all hold ISIC image or lesion ids (at least one cell)."""
    out = []
    for h in header:
        if h in own:
            continue
        toks = [ref_tokens(r.get(h)) for r in rows]
        if any(t for t in toks) and all(t is not None for t in toks):
            out.append(h)
    return out


def load_tables(raw: Path, args: dict, natives: list[str]) -> dict:
    """The ground truth (lesion -> native), the metadata items and the supplement, with the adapter's strict checks."""
    lesions, gt_cols = read_ground_truth(raw / args["ground_truth"], natives, args)
    items, meta_cols = read_metadata(raw / args["metadata_table"], lesions, args)
    sup_path = raw / args["supplement_table"]
    sup_header, sup_rows = read_csv(sup_path, args.get("encoding", "utf-8-sig"))
    sup_cols = {"image": pick_column(sup_header, "image", args.get("columns"), sup_path.name),
                "lesion": pick_column(sup_header, "lesion", args.get("columns"), sup_path.name, required=False)}
    meta_header, meta_rows = read_csv(raw / args["metadata_table"], args.get("encoding", "utf-8-sig"))
    return {"lesions": lesions, "items": items, "gt_cols": gt_cols, "meta_cols": meta_cols, "meta_header": meta_header,
            "meta_rows": meta_rows, "sup_header": sup_header, "sup_rows": sup_rows, "sup_cols": sup_cols,
            "sha256": {p.name: sha256(p) for p in (raw / args["ground_truth"], raw / args["metadata_table"], sup_path)}}


def column_links(t: dict, columns: list[str] | None, no_column: bool) -> tuple[list[str], dict[str, list[str]]]:
    """(reference columns as '<table>:<field>', lesion -> sorted referenced ids)."""
    own_meta = {v for v in t["meta_cols"].values() if v}
    own_sup = {v for v in t["sup_cols"].values() if v}
    found = ([f"metadata:{h}" for h in candidate_columns(t["meta_header"], t["meta_rows"], own_meta)]
             + [f"supplement:{h}" for h in candidate_columns(t["sup_header"], t["sup_rows"], own_sup)])
    if columns:
        for c in columns:
            table, _, field = c.partition(":")
            header = {"metadata": t["meta_header"], "supplement": t["sup_header"]}.get(table)
            if header is None or field not in header:
                raise SystemExit(f"--column {c!r}: no field {field!r} in the {table or '?'} table")
        use = list(columns)
    elif found:
        use = found                       # every candidate: the cautious reading
    elif no_column:
        use = []
    else:
        raise SystemExit("no reference column found in the training metadata or supplement. Read the headers "
                         f"(metadata {t['meta_header']!r}; supplement {t['sup_header']!r}) and pass --column "
                         "<table>:<field>, or --no-column if the release links lesions only through the lesion id")
    lesion_of = {it["image"]: it["lesion"] for it in t["items"]}
    links: dict[str, set[str]] = {}
    for c in use:
        table, _, field = c.partition(":")
        rows = t["meta_rows"] if table == "metadata" else t["sup_rows"]
        img_col = t["meta_cols"]["image"] if table == "metadata" else t["sup_cols"]["image"]
        for i, r in enumerate(rows):
            toks = ref_tokens(r.get(field))
            if toks is None:
                raise SystemExit(f"{c}: row {i + 2} holds {r.get(field)!r}, not ISIC ids")
            if not toks:
                continue
            lesion = lesion_of.get(id_key(r.get(img_col)))
            if lesion is None:
                raise SystemExit(f"{c}: row {i + 2}: image {r.get(img_col)!r} is not a training-metadata image")
            links.setdefault(lesion, set()).update(toks)
    return use, {k: sorted(v) for k, v in sorted(links.items())}


def cmd_build(raw: Path = RAW, args: dict | None = None, since: str | None = None, columns: list[str] | None = None,
              no_column: bool = False, dry_run: bool = False, force: bool = False, linked_out: Path = LINKED_OUT,
              members_out: Path = MEMBERS_OUT) -> dict:
    e = entry()
    args = args if args is not None else dict(e["adapter_args"])
    if linked_out.exists() and not force and not dry_run:
        raise SystemExit(f"{linked_out.name} exists; use --force only to rebuild it from the same tables")
    t = load_tables(raw, args, [lab["native"] for lab in e["labels"]])
    bad = sorted(les for les in t["lesions"] if not LESION.fullmatch(les))
    if bad:
        raise SystemExit(f"{len(bad)} lesion id(s) are not ISIC lesion ids (IL_nnnnnnn), e.g. {bad[:3]}; the lesion-id "
                         "check of the `api` step needs them")
    use, links = column_links(t, columns, no_column)
    data = {"entry": ENTRY_ID, "since": since,
            "rule": "cautious default of addendum section 3.3 row 7 (READY item 17): every training lesion whose metadata "
                    "name an earlier ISIC image or lesion (reference columns), and every training lesion whose ISIC "
                    "lesion id has public images outside MILK10k (collection 425; the api step), is excluded with both "
                    "its images: never extracted (milk10k_members.json), never trained (adapter and training_exclude)",
            "tables": t["sha256"], "columns": {"ground_truth": t["gt_cols"]["lesion"], "metadata": t["meta_cols"],
                                               "supplement": t["sup_cols"]},
            "reference_columns": use, "headers": {"metadata": t["meta_header"], "supplement": t["sup_header"]},
            "n_lesions": len(t["lesions"]), "n_images": len(t["items"]),
            "n_linked_by_column": len(links), "linked_by_column": links, "api": None,
            "pattern": EXCLUDE_PATTERN, "count": len(links), "ids": sorted(links)}
    if not dry_run:
        linked_out.write_text(json.dumps(data, indent=0) + "\n")
        if not members_out.exists():
            members_out.write_text(json.dumps({"group": "milk10k", "note": "empty until `members` runs", "members": []},
                                              indent=0) + "\n")
    return {k: v for k, v in data.items() if k not in ("ids", "linked_by_column")}


# ---- ISIC Archive public API (facet counts only) -----------------------------------------------------------------------
def fetch_json(url: str, attempts: int = 5, pause: float = 0.2) -> dict:
    for i in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                data = json.load(r)
            time.sleep(pause)
            return data
        except OSError:
            if i == attempts - 1:
                raise
            time.sleep(5 * (i + 1))
    raise RuntimeError("unreachable")


def facet_url(ids: list[str], field: str, collections) -> str:
    params = {"query": " OR ".join(f"{field}:{i}" for i in ids)}
    if collections:
        params = {"collections": ",".join(str(c) for c in sorted(collections)), **params}
    return API + "?" + urlencode(params, quote_via=quote, safe=":,")


def facet_total(data: dict) -> int:
    meta = data["copyright_license"]["meta"]
    return int(meta["present_count"]) + int(meta["missing_count"])


class Api:
    def __init__(self, fetch=fetch_json, chunk: int = CHUNK):
        self.fetch, self.chunk, self.requests = fetch, chunk, 0

    def count(self, ids: list[str], field: str, collections=None) -> int:
        """Public images in `collections` (None: the whole public archive) whose `field` is one of `ids`."""
        self.requests += 1
        return facet_total(self.fetch(facet_url(ids, field, collections)))

    def lesion_counts(self, ids, collections=None) -> dict[str, int]:
        """{lesion id: public images in `collections`} for the lesions that have any, from the lesion_id buckets of
        queries of at most BUCKETS lesions. Raises when the buckets do not account for every matching image."""
        out: dict[str, int] = {}
        ids = sorted(set(ids))
        for i in range(0, len(ids), BUCKETS):
            group = ids[i:i + BUCKETS]
            self.requests += 1
            data = self.fetch(facet_url(group, "lesion_id", collections))
            got = {b["key"]: int(b["doc_count"]) for b in data["lesion_id"]["buckets"]
                   if int(b["doc_count"])}               # the endpoint pads the list with unrelated zero-count lesions
            total = facet_total(data)
            if not set(got) <= set(group) or sum(got.values()) != total:
                raise SystemExit(f"lesion_id buckets of {group[0]}..{group[-1]} do not account for the {total} matching "
                                 f"images: {got}")
            out.update(got)
        return out

    def positives(self, ids, field: str, collections=None, baseline: dict | None = None) -> dict[str, int]:
        """{id: matching images} for the ids with more matching images than baseline[id] (0 by default), from the
        lesion_id buckets, or for image ids by splitting every chunk whose total exceeds its baseline (group testing)."""
        base = baseline or {}
        if field == "lesion_id":
            return {g: n for g, n in self.lesion_counts(ids, collections).items() if n > base.get(g, 0)}
        out: dict[str, int] = {}

        def walk(group: list[str]) -> None:
            n = self.count(group, field, collections)
            if n <= sum(base.get(g, 0) for g in group):
                return
            if len(group) == 1:
                out[group[0]] = n
                return
            mid = len(group) // 2
            walk(group[:mid])
            walk(group[mid:])

        ids = sorted(set(ids))
        for i in range(0, len(ids), self.chunk):
            walk(ids[i:i + self.chunk])
        return out


def where(api: Api, ids: list[str], field: str) -> dict[str, list[str]]:
    """Which ids have public images in the challenge test/validation and training collections and the Benchmark."""
    groups = {"test_or_validation": TEST_OR_VALIDATION, "training": TRAINING, "benchmark": BENCHMARK}
    return {name: sorted(api.positives(ids, field, list(cols))) for name, cols in groups.items()} if ids else \
        {name: [] for name in groups}


def cmd_api(raw: Path = RAW, args: dict | None = None, fetch=fetch_json, linked_out: Path = LINKED_OUT,
            chunk: int = CHUNK) -> dict:
    e = entry()
    args = args if args is not None else dict(e["adapter_args"])
    data = json.loads(linked_out.read_text())
    t = load_tables(raw, args, [lab["native"] for lab in e["labels"]])
    if t["sha256"] != data["tables"]:
        raise SystemExit("the training tables changed since `build`; rerun `build --force` first")
    api = Api(fetch, chunk)
    local = Counter(it["lesion"] for it in t["items"])
    lesions = sorted(t["lesions"])
    for i in range(0, len(lesions), chunk):                 # the table's lesion ids are collection 425's lesion ids
        group = lesions[i:i + chunk]
        n = api.count(group, "lesion_id", [MILK10K])
        if n != sum(local[g] for g in group):
            raise SystemExit(f"ISIC collection {MILK10K} holds {n} images of lesions {group[0]}..{group[-1]}, the "
                             f"metadata {sum(local[g] for g in group)}: the table's lesion ids are not the archive's")
    outside = {les: n - local[les] for les, n in api.positives(lesions, "lesion_id", None, dict(local)).items()}
    refs = sorted({r for v in data["linked_by_column"].values() for r in v})
    by_field = {"isic_id": [r for r in refs if r.startswith("ISIC_")], "lesion_id": [r for r in refs if r.startswith("IL_")]}
    references = {}
    for field, ids in by_field.items():
        found = sorted(api.positives(ids, field, None)) if ids else []
        references[field] = {"n": len(ids), "found_public": len(found),
                             "not_found_public": sorted(set(ids) - set(found)), **where(api, ids, field)}
    lesion_where = where(api, sorted(outside), "lesion_id")
    touched = {}
    for name in ("test_or_validation", "training", "benchmark"):
        hit = {r for f in by_field for r in references[f][name]}
        by_col = {les for les, rs in data["linked_by_column"].items() if hit & set(rs)}
        touched[name] = sorted(by_col | set(lesion_where[name]))
    ids = sorted(set(data["linked_by_column"]) | set(outside))
    data["api"] = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "endpoint": API, "requests": api.requests, "chunk": chunk,
                   "collections": {"milk10k": MILK10K, "test_or_validation": TEST_OR_VALIDATION, "training": TRAINING,
                                   "benchmark": BENCHMARK},
                   "lesions_checked": len(lesions), "lesions_with_public_images_outside_milk10k": outside,
                   "outside_lesions_in": lesion_where, "references": references,
                   "linked_lesions_touching": touched,
                   "summary": {"linked_by_column": len(data["linked_by_column"]), "linked_by_lesion_id": len(outside),
                               "excluded_lesions": len(ids),
                               "touching_test_or_validation": len(touched["test_or_validation"]),
                               "touching_training": len(touched["training"]),
                               "touching_benchmark": len(touched["benchmark"])}}
    data["count"], data["ids"] = len(ids), ids
    linked_out.write_text(json.dumps(data, indent=0) + "\n")
    return data["api"]["summary"] | {"requests": api.requests}


# ---- the member list -----------------------------------------------------------------------------------------------------
def list_members(archive: Path, keep: set[str], linked_images: set[str], all_images: set[str]) -> tuple[list[str], dict]:
    """(listed member names, counts), from the zip's central directory only (no member data is read)."""
    with zipfile.ZipFile(archive) as z:
        names = [i.filename for i in z.infolist() if not i.is_dir()]
    c = Counter(members=len(names))
    listed = []
    for n in names:
        p = Path(n)
        if "__MACOSX" in p.parts or p.name.startswith("."):
            c["os_metadata"] += 1
        elif p.suffix.lower() in IMG_EXTS:
            stem = p.stem
            if stem in keep:
                listed.append(n)
                c["listed_images"] += 1
            elif stem in linked_images:
                c["linked_lesion_images_not_listed"] += 1
            elif stem not in all_images:
                c["images_not_in_training_metadata_not_listed"] += 1
        elif DOC.match(p.name):
            listed.append(n)
            c["listed_docs"] += 1
        else:
            c["other_not_listed"] += 1
    stems = Counter(Path(n).stem for n in listed if Path(n).suffix.lower() in IMG_EXTS)
    dup = sorted(s for s, k in stems.items() if k > 1)
    if dup:
        raise AdapterError(f"milk10k: {archive.name} holds {len(dup)} listed image stem(s) twice, e.g. {dup[:5]}")
    missing = sorted(keep - set(stems))
    if missing:
        raise AdapterError(f"milk10k: {archive.name} has no member for {len(missing)} kept training image(s), e.g. "
                           f"{missing[:5]}")
    return sorted(listed), dict(c)


def cmd_members(raw: Path = RAW, args: dict | None = None, linked_out: Path = LINKED_OUT,
                members_out: Path = MEMBERS_OUT) -> dict:
    e = entry()
    args = args if args is not None else dict(e["adapter_args"])
    data = json.loads(linked_out.read_text())
    if not data.get("api"):
        raise SystemExit("run `api` first: the lesions linked by lesion id are not known yet")
    t = load_tables(raw, args, [lab["native"] for lab in e["labels"]])
    if t["sha256"] != data["tables"]:
        raise SystemExit("the training tables changed since `build`; rerun `build --force` and `api`")
    linked = set(data["ids"])
    all_images = {it["image"] for it in t["items"]}
    linked_images = {it["image"] for it in t["items"] if it["lesion"] in linked}
    keep = all_images - linked_images
    archive = raw / "_downloads" / ZIP
    if not archive.is_file():
        raise SystemExit(f"{archive} is not kept (the downloader keeps it only when no listed member matched it)")
    listed, counts = list_members(archive, keep, linked_images, all_images)
    state = {"group": "milk10k", "archive": ZIP, "archive_bytes": archive.stat().st_size, "linked_count": data["count"],
             "linked_sha256": names_sha(data["ids"]), "keep_images": len(keep), "counts": counts,
             "names_sha256": names_sha(listed), "members": listed}
    members_out.write_text(json.dumps(state, indent=0) + "\n")
    return {k: v for k, v in state.items() if k != "members"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["build", "api", "members"])
    ap.add_argument("--since", default=None, help="date written into the list (build)")
    ap.add_argument("--column", action="append", default=None, help="<metadata|supplement>:<field> (build)")
    ap.add_argument("--no-column", action="store_true", help="the release has no reference column (build)")
    ap.add_argument("--dry-run", action="store_true", help="report, write nothing (build)")
    ap.add_argument("--force", action="store_true", help="rebuild the list from the same tables (build)")
    a = ap.parse_args(argv)
    if a.step == "build":
        out = cmd_build(since=a.since, columns=a.column, no_column=a.no_column, dry_run=a.dry_run, force=a.force)
    elif a.step == "api":
        out = cmd_api()
    else:
        out = cmd_members()
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
