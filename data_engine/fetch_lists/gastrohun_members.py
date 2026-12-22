"""Build the GastroHUN member list (fetch_config gastrohun.extract.include_from) AFTER the ledger stamp.

  uv run python -m data_engine.fetch_lists.gastrohun_members --review   # the member review: writes gastrohun_review.json
  uv run python -m data_engine.fetch_lists.gastrohun_members            # writes gastrohun_members.json

Registry gastrohun_stations: figshare 27308133 version 1 (the only version). Its three download refs are zips:
  official_splits.zip (416,311 bytes)       the official split files; image_classification.csv is the image split
  metadata.zip (2,081,802 bytes)            metadata JSONs; only gastrohun-image-metadata.json is ever listed
  Labeled Images.zip (2,820,524,449 bytes)  the 8,834 images of all 387 patients (Train, Validation and Testing)
None of them was opened, listed or range-read before the stamp (NA-11 of docs/overhaul_addendum_newdata_2026-12-21.md):
the layout below comes from the paper (PMC11742658: Data Records, Table 3, 'Stratified data partition') and is checked
here, after the stamp, before anything is listed.

Order of work. Every URL first passes the ledger gate (registry.ledger.assert_download_allowed for gastrohun_stations: an
unstamped row stops here, before any request). Then, by HTTP range requests through figshare's signed storage redirect
(fetchers.figshare_file_source) and only after a check that each file's size equals its registered bytes:
  1. official_splits.zip is read whole (416,311 bytes; its md5 must equal the registered md5) and image_classification.csv
     is parsed with the adapter's own reader (adapters.custom.gastrohun.training_rows): Validation and Testing rows are
     set aside unread apart from their split, patient and file name; the Train rows whose consensus value is a station
     code are selected;
  2. the central directories of metadata.zip and Labeled Images.zip are read (names and sizes only, no member data).
The list then holds: the split table's member, the image-metadata member, and the image members whose file names are the
selected Train rows. Raised before anything is written: a member layout the paper does not describe (no or several
image_classification.csv or gastrohun-image-metadata.json; a nested archive in Labeled Images.zip; two image members with
one file name; a selected Train image without a member; a listed name present in two of the archives), counts other than
the registry's adapter_args.expected, and in build mode a member review not yet recorded in the registry, a fetch_config
gastrohun.extract block without include_from, range_members and into_stem, or a listed member that its exclude globs
match.
With extract.range_members and into_stem, data_engine.download then streams exactly these members of each zip into
raw/gastrohun/<archive stem>/: no Validation or Testing image, no sequence or video, no other metadata file is transferred.

--review reads the same sources (gate first) and writes gastrohun_review.json: the archives' member names other than
images (the image members only as counts by folder and extension), the split table's header, its set_type values with row
and patient counts per split, and, for the Train rows only, the value counts of the label and agreement columns. It never
counts a label of a Validation or Testing row. The builder records the review in the registry (adapter_args:
no_agreement_values and any column or value spelling that differs from the paper) before the build.
"""
from __future__ import annotations

import csv
import fnmatch
import hashlib
import io
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

from data_engine.adapters.core import IMG_EXTS
from data_engine.adapters.custom import gastrohun as A

OUT = Path(__file__).with_name("gastrohun_members.json")
REVIEW = Path(__file__).with_name("gastrohun_review.json")
ENTRY = "gastrohun_stations"
GROUP = "gastrohun"
SPLITS_ZIP, METADATA_ZIP, IMAGES_ZIP = "official_splits.zip", "metadata.zip", "Labeled Images.zip"
SPLIT_TABLE = "image_classification.csv"                 # paper, 'Stratified data partition'
IMAGE_METADATA = "gastrohun-image-metadata.json"         # paper, 'Labeled Images'
NESTED = (".zip", ".rar", ".7z", ".tar", ".tgz", ".gz", ".bz2", ".xz", ".zipx")
AGREEMENT_COLUMNS = ("FG1 (Team A)", "FG2 (Team A)", "G1 (Team B)", "G2 (Team B)", "Complete agreement",
                     "Triple agreement", "FG agreement", "G agreement", "FG1-G1 agreement", "FG1-G2 agreement",
                     "FG2-G1 agreement", "FG2-G2 agreement")      # the file's header (member review 2026-12-22)


def _junk(name: str) -> bool:
    parts = name.split("/")
    return name.endswith("/") or parts[0] == "__MACOSX" or parts[-1].startswith("._") or parts[-1] in (".DS_Store",
                                                                                                       "Thumbs.db")


def one_member(names, basename: str, archive: str) -> str:
    hits = [n for n in names if not _junk(n) and A._basename(n) == basename]
    if len(hits) != 1:
        raise ValueError(f"{archive}: {len(hits)} members named {basename!r} (expected one): {hits[:3]}")
    return hits[0]


def select_images(names, wanted) -> tuple[list[str], dict]:
    """(sorted image members whose file name is in `wanted`, counts). Raises ValueError on a nested archive, two image
    members with one file name, or a wanted file name without a member."""
    wanted = set(wanted)
    counts: Counter = Counter()
    by_name: dict[str, str] = {}
    for n in names:
        if _junk(n):
            counts["skipped_folders_or_os_files"] += 1
            continue
        low = n.lower()
        if low.endswith(NESTED):
            raise ValueError(f"{IMAGES_ZIP}: nested archive {n!r}: member-wise reading needs a reviewed nested reader")
        suffix = Path(low).suffix
        if suffix not in IMG_EXTS:
            counts[f"other_file:{suffix or 'none'}"] += 1
            continue
        base = A._basename(n)
        if base in by_name:
            raise ValueError(f"{IMAGES_ZIP}: two image members named {base!r}: {by_name[base]!r}, {n!r}")
        by_name[base] = n
        counts[f"images{suffix}"] += 1
    missing = sorted(wanted - set(by_name))
    if missing:
        raise ValueError(f"{IMAGES_ZIP}: {len(missing)} selected Train images have no member, e.g. {missing[:3]}")
    keep = sorted(by_name[w] for w in wanted)
    counts["images_total"] = len(by_name)
    counts["images_selected"] = len(keep)
    return keep, dict(sorted(counts.items()))


def assemble(split_member: str, metadata_member: str, image_members, archives: dict[str, list[str]]) -> list[str]:
    """The list's names; every listed name must be a member of exactly one of the three archives."""
    names = [split_member, metadata_member] + list(image_members)
    if len(set(names)) != len(names):
        raise ValueError("a member is listed twice")
    for n in names:
        homes = [a for a, members in archives.items() if n in members]
        if len(homes) != 1:
            raise ValueError(f"listed member {n!r} is in {len(homes)} of the archives {sorted(archives)}")
    return sorted(names)


def review_table(text: str, args: dict) -> dict:
    """Counts for the member review: header, set_type values (rows, patients), and value counts of the label and agreement
    columns over Train rows only."""
    cols = dict(args.get("columns") or {})
    split_values = {str(k): str(v) for k, v in (args.get("split_values") or {}).items()}
    reader = csv.DictReader(io.StringIO(text), delimiter=str(args.get("sep") or ","))
    header = [h.strip() if h else h for h in (reader.fieldnames or [])]
    reader.fieldnames = header
    rows, patients, train_values = Counter(), {}, {}
    watch = [c for c in dict.fromkeys([cols.get("label"), *AGREEMENT_COLUMNS]) if c and c in header]
    for row in reader:
        s = A._value(row.get(cols.get("split", "")))
        rows[s] += 1
        patients.setdefault(s, set()).add(A._value(row.get(cols.get("patient", ""))))
        if split_values.get(s) != "train":        # never count a label of an evaluation row
            continue
        for c in watch:
            train_values.setdefault(c, Counter())[A._value(row.get(c))] += 1
    return {"header": header, "set_type_rows": dict(rows), "set_type_patients": {k: len(v) for k, v in patients.items()},
            "unknown_set_type_values": sorted(set(rows) - set(split_values)),
            "train_value_counts": {c: dict(sorted(v.items())) for c, v in train_values.items()}}


def excluded(name: str, exclude) -> bool:
    """Same matching as data_engine.download extract excludes: a glob also covers everything below it."""
    name = name.lstrip("/")
    return any(fnmatch.fnmatch(name, p) or fnmatch.fnmatch(name, p.rstrip("/") + "/*") for p in exclude)


def config_extract() -> dict:
    """fetch_config.yaml gastrohun.extract; the build refuses unless it is the reviewed block (the list is only ever used
    through include_from with range_members and into_stem)."""
    from data_engine.fetchers import load_config
    cfg = ((load_config().get(GROUP) or {}).get("extract") or {})
    if cfg.get("include_from") != f"fetch_lists/{OUT.name}" or cfg.get("range_members") is not True \
            or cfg.get("into_stem") is not True:
        raise SystemExit(f"fetch_config {GROUP}.extract must hold include_from fetch_lists/{OUT.name}, range_members "
                         f"and into_stem (got {cfg})")
    return cfg


def _refs(entry: dict) -> dict[str, dict]:
    refs = {r["filename"]: r for r in entry["source"]["download"]}
    if sorted(refs) != sorted([SPLITS_ZIP, METADATA_ZIP, IMAGES_ZIP]):
        raise SystemExit(f"{ENTRY}: download refs {sorted(refs)} are not the three registered zips")
    return refs


def _remote_zip(ref: dict, whole: bool = False):
    """A ZipFile over one figshare file by range requests (its size must equal the registered bytes); whole=True reads
    the file once and checks its md5 (the small split archive)."""
    from data_engine.fetchers import _RangeFile, figshare_file_source
    url = str(ref["ref"])
    fetch, size = figshare_file_source(url)
    if size != int(ref["bytes"]):
        raise SystemExit(f"{url}: {size} bytes, registered {ref['bytes']}: not reading a different file")
    if not whole:
        return zipfile.ZipFile(_RangeFile(size, fetch))
    data = fetch(0, size - 1)
    if hashlib.md5(data).hexdigest() != ref["md5"]:
        raise SystemExit(f"{url}: md5 differs from the registered {ref['md5']}")
    return zipfile.ZipFile(io.BytesIO(data))


def build(review: bool = False) -> dict:
    from data_engine.registry.ledger import assert_download_allowed, load_entries
    entry = load_entries()[ENTRY]
    refs = _refs(entry)
    for name in (SPLITS_ZIP, METADATA_ZIP, IMAGES_ZIP):     # before any request: an unstamped row stops here
        assert_download_allowed(ENTRY, str(refs[name]["ref"]))
    args = dict(entry.get("adapter_args") or {})
    natives = [lab["native"] for lab in entry["labels"]]
    if not review and A.review_missing(args):
        raise SystemExit(f"{ENTRY}: adapter_args {A.review_missing(args)} are not recorded; run --review first")
    cfg = None if review else config_extract()
    with _remote_zip(refs[SPLITS_ZIP], whole=True) as z:
        split_names = z.namelist()
        split_member = one_member(split_names, SPLIT_TABLE, SPLITS_ZIP)
        text = z.read(split_member).decode(args.get("encoding", "utf-8-sig"))
    with _remote_zip(refs[METADATA_ZIP]) as z:
        meta_names = z.namelist()
    with _remote_zip(refs[IMAGES_ZIP]) as z:
        infos = z.infolist()
    image_names = [i.filename for i in infos]
    if review:
        folders = Counter(n.rsplit("/", 1)[0] if "/" in n else "." for n in image_names if not _junk(n))
        suffixes = Counter(Path(n.lower()).suffix or "none" for n in image_names if not _junk(n))
        nested = [n for n in image_names if n.lower().endswith(NESTED)]
        names_count = Counter(A._basename(n) for n in image_names if not _junk(n))
        data = {"group": GROUP, "official_splits_members": split_names, "split_table_member": split_member,
                "metadata_members": meta_names, "images_archive_members": len(image_names),
                "images_archive_folders": dict(folders.most_common(60)), "images_archive_suffixes": dict(suffixes),
                "images_archive_nested_archives": nested[:20],
                "images_archive_repeated_file_names": sum(1 for c in names_count.values() if c > 1),
                "table": review_table(text, args)}
        try:
            rows, counts = A.training_rows(text, args, natives)
            data.update(training_rows_check="passed", training_counts=counts,
                        selected_train_images_with_member=len(set(rows) & set(names_count)))
        except Exception as e:                    # the review reports drift; the build refuses it
            data["training_rows_check"] = f"{type(e).__name__}: {e}"
        return data
    rows, counts = A.training_rows(text, args, natives)
    metadata_member = one_member(meta_names, IMAGE_METADATA, METADATA_ZIP)
    images, image_counts = select_images(image_names, set(rows))
    members = assemble(split_member, metadata_member, images, {SPLITS_ZIP: split_names, METADATA_ZIP: meta_names,
                                                               IMAGES_ZIP: image_names})
    hit = [n for n in members if excluded(n, cfg.get("exclude") or ())]
    if hit:
        raise SystemExit(f"{len(hit)} listed members match {GROUP}.extract.exclude, e.g. {hit[:3]}")
    by = {i.filename: i for i in infos}
    return {"group": GROUP, "entry": ENTRY, "sources": {k: str(r["ref"]) for k, r in refs.items()},
            "archive_bytes": {k: int(r["bytes"]) for k, r in refs.items()},
            "rule": f"{SPLITS_ZIP}: the one {SPLIT_TABLE}; {METADATA_ZIP}: the one {IMAGE_METADATA}; {IMAGES_ZIP}: the "
                    f"images of the Train rows whose {args['columns']['label']} value is a station code",
            "split_member": split_member, "metadata_member": metadata_member, "table_counts": counts,
            "image_counts": image_counts, "n_members": len(members),
            "images_compressed_bytes": sum(by[n].compress_size for n in images),
            "images_uncompressed_bytes": sum(by[n].file_size for n in images),
            "sha256_of_names": names_sha256(members), "members": members}


def names_sha256(names) -> str:
    """sha256 of the sorted names joined by newlines (as data_engine.download.names_sha256, which this module does not
    import: the downloader binds the ledger gate at import time)."""
    return hashlib.sha256("\n".join(sorted(str(n).lstrip("/") for n in names)).encode()).hexdigest()


def main(argv: list[str]) -> int:
    review = "--review" in argv
    data = build(review=review)
    out = REVIEW if review else OUT
    out.write_text(json.dumps(data, indent=0 if not review else 1) + "\n")
    print(json.dumps({k: v for k, v in data.items() if k != "members"})[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
