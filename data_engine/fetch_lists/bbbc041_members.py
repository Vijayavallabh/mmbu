"""Build the BBBC041 member list AFTER the ledger stamp (registry bbbc041_malaria, split.post_stamp).

  uv run python -m data_engine.fetch_lists.bbbc041_members --review      # central directory + the release's documents;
                                                                          # writes bbbc041_review.json
  uv run python -m data_engine.fetch_lists.bbbc041_members [--set-rule RULE.json]
      [--paper-check 'document: <member>: <quote>' | --paper-check 'ruling: <who, when, words>']
      [--no-split-ruling 'ruling: <who, when, words>']                    # writes bbbc041_members.json
  ... --whole   only if the host refuses range requests: the archive is fetched whole (after the same gate and a budget
                check) into raw/bbbc041/_downloads/member_list_whole/, read there and deleted at once; data_engine.download
                then fetches it whole again and extracts only the listed members (fetch_config range_members off).

BBBC041 (https://bbbc.broadinstitute.org/BBBC041, CC BY-NC-SA 3.0) is one archive, malaria.zip ('2.26 GB' on the page),
of three image sets: ex vivo samples from Brazil (Manaus) and from Southeast Asia (Thailand), and a time-course set. Its
release paper (Hung et al., BMC Bioinformatics 21:300, 2020) trains on the first two and holds out the third: 'We used the
time course images as our holdout set, and the others as training data.' Nothing of the archive was read before the stamp
(NA-11 of docs/overhaul_addendum_newdata_2026-12-21.md), so its layout is established here, under rules fixed in the
registry before the stamp (split.post_stamp):

  1. The ledger gate (registry.ledger.assert_download_allowed) passes before any request. The archive's size (one HEAD
     request) must round to the page's 2.26 GB, decimal or binary. Then the end records and the central directory are
     read by HTTP range requests on the ref's own host (fetchers._pinned_range: a redirect elsewhere stops the build).
  2. Members are classed by name: images, annotation files, documents (prose: a document suffix such as .md or .pdf, or
     a README, licence, datasheet, metadata, description or citation file without a suffix or with .txt; a tabular or
     JSON file is data, never a document, so a combined table is never read as a document), macOS metadata and others. A path token train / training / trainset /
     trainval / trn marks training material; test / tests / testing / testset / tst / val / valid / validation / valset /
     holdout / heldout / eval / evaluation / dev marks evaluation material (a member with both marks counts as
     evaluation material). Tokens are whole alphabetic runs, so 'testis' or 'validated' mark nothing.
  3. --review reads only the documents that carry no evaluation mark (each at most DOC_MAX_BYTES), saves them under
     raw/bbbc041/_review_docs/ and writes bbbc041_review.json: classes, counts, folders, the split-marked members and the
     documents' text. No annotation file and no image is read.
  4. Case 'release_partition' (any evaluation-marked member): only the training-marked annotation file(s) are read; no
     evaluation-marked member is ever read or listed, and a training pathname that resolves to an evaluation-marked image
     stops the build. Case 'combined' (no split-marked member): the unmarked JSON annotation file(s) are read, and rows are
     kept by set.
  5. Each annotation pathname must resolve to exactly one image member (exact path, else a unique path suffix, else a
     unique file name) and no member twice. Annotation files follow the release paper's 'Keras R-CNN Dataset Schema'
     (Supplementary Material): a list of {image: {checksum, pathname, shape: {r, c, channels}}, objects: [{bounding_box:
     {minimum: {r, c}, maximum: {r, c}}, category}]}; anything else stops the build.
  6. Set identity: --set-rule names a JSON {field: member | pathname | shape, regex (with a named group 'set'), map:
     {captured value: brazil | southeast_asia | time_course}, basis} that the reviewer records from member paths, the
     annotation pathnames or a quoted release document. Every row must map to one set; time_course rows are skipped (their
     images never listed, their categories never counted). Without a set rule the list is written only with a recorded
     basis: in 'release_partition' --paper-check (a release document's quote that the evaluation part is the time-course
     set, or the user's ruling that the release's training file is the paper's training part: registry needs_human 3a); in
     'combined' --no-split-ruling (the user's ruling that the no-split clause applies: needs_human 3b; every row is then
     kept and the registry gets split.disclosure). Otherwise nothing is written and the entry is not READY.
  7. The member list holds the read annotation file(s), the kept images and the documents without an evaluation mark. A
     listed member that matches fetch_config bbbc041.extract.exclude stops the build (once the block is integrated).
Category strings are counted only over kept rows, for the member review's adapter_args.label_values; the adapter maps
them and stops on an unknown one.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import re
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
OUT = HERE / "bbbc041_members.json"
REVIEW_OUT = HERE / "bbbc041_review.json"
GROUP = "bbbc041"
ENTRY = "bbbc041_malaria"
URL = "https://data.broadinstitute.org/bbbc/BBBC041/malaria.zip"
PAGE_GB = 2.26                     # BBBC041 page: 'malaria.zip (2.26 GB)' (no byte count or checksum is published)
PAPER_IMAGES = 1364                # page and paper: '1364 images (~80,000 cells)'
SETS = ("brazil", "southeast_asia", "time_course")
HOLDOUT_SETS = frozenset({"time_course"})   # paper: 'We used the time course images as our holdout set'
DOC_MAX_BYTES = 20_000_000
IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"})
ANNOTATION_SUFFIXES = frozenset({".json", ".csv", ".tsv", ".txt", ".xml"})
DOC_SUFFIXES = frozenset({".md", ".rst", ".pdf", ".doc", ".docx", ".html", ".htm", ".rtf", ".odt"})   # prose only
TEXT_DOC_SUFFIXES = frozenset({".md", ".rst", ".txt", ".html", ".htm", ""})
DOC_NAME = re.compile(r"readme|licen[cs]e|datasheet|metadata|description|citation|changelog|notice", re.I)
DOC_NAME_SUFFIXES = frozenset({".txt", ""})   # 'README', 'LICENSE.txt'; a metadata.csv / .json is data, not a document
META = re.compile(r"(^|/)(__MACOSX(/|$)|\._[^/]*$|\.DS_Store$|Thumbs\.db$)")
TRAIN_TOKENS = frozenset({"train", "training", "trainset", "trainval", "trn"})
EVAL_TOKENS = frozenset({"test", "tests", "testing", "testset", "tst", "val", "valid", "validation", "valset", "holdout",
                         "heldout", "eval", "evaluation", "dev"})
BASIS = re.compile(r"^(document|ruling):\s*\S")


class NotReady(SystemExit):
    """The partition cannot be applied with what is recorded: nothing is written (registry split.post_stamp (6))."""


# ---- names -------------------------------------------------------------------------------------------------------------
def names_sha256(names) -> str:
    return hashlib.sha256("\n".join(sorted(str(n) for n in names)).encode()).hexdigest()


def tokens(name: str) -> set[str]:
    """Whole alphabetic runs of the lower-cased path, plus each pair of adjacent runs joined ('hold-out' -> 'holdout')."""
    runs = re.findall(r"[a-z]+", name.lower())
    return set(runs) | {a + b for a, b in zip(runs, runs[1:])}


def split_mark(name: str) -> str | None:
    """'eval' if any path token marks evaluation material (also when a training token is present), 'train' if a token
    marks training material, else None."""
    t = tokens(name)
    if t & EVAL_TOKENS:
        return "eval"
    if t & TRAIN_TOKENS:
        return "train"
    return None


def member_kind(name: str) -> str:
    if META.search(name):
        return "meta"
    p = PurePosixPath(name)
    suf = p.suffix.lower()
    if suf in IMAGE_SUFFIXES:
        return "image"
    if suf in DOC_SUFFIXES or (DOC_NAME.search(p.name) and suf in DOC_NAME_SUFFIXES):
        return "document"
    if suf in ANNOTATION_SUFFIXES:
        return "annotation"
    return "other"


def file_members(infos) -> list[dict]:
    """[{name, size, csize, crc, kind, mark}] of the archive's file members (folder entries dropped). Raises on an
    encrypted member or an unsafe path."""
    out = []
    for i in infos:
        name = i.filename
        if name.startswith("/") or ".." in name.split("/"):
            raise ValueError(f"unsafe member path {name!r}")
        if i.flag_bits & 1:
            raise ValueError(f"encrypted member {name!r}")
        if name.endswith("/"):
            continue
        out.append({"name": name, "size": int(i.file_size), "csize": int(i.compress_size), "crc": int(i.CRC),
                    "kind": member_kind(name), "mark": split_mark(name)})
    return out


def layout(files: list[dict]) -> dict:
    """Counts by kind, mark, suffix and top two folder levels; the case the build would take."""
    folders = Counter()
    for f in files:
        parts = PurePosixPath(f["name"]).parts[:-1]
        folders["/".join(parts[:2]) or "."] += 1
    return {"files": len(files),
            "by_kind": dict(sorted(Counter(f["kind"] for f in files).items())),
            "by_mark": dict(sorted(Counter(str(f["mark"]) for f in files).items())),
            "by_suffix": dict(sorted(Counter(PurePosixPath(f["name"]).suffix.lower() for f in files).items())),
            "folders": dict(sorted(folders.items())),
            "split_marked": sorted(f["name"] for f in files if f["mark"] and f["kind"] != "image"),
            "split_marked_images": dict(sorted(Counter(f["mark"] for f in files
                                                       if f["mark"] and f["kind"] == "image").items())),
            "annotation_files": sorted(f["name"] for f in files if f["kind"] == "annotation"),
            "documents": sorted(f["name"] for f in files if f["kind"] == "document"),
            "other_files": sorted(f["name"] for f in files if f["kind"] == "other"),
            "case": case_of(files)}


def case_of(files: list[dict]) -> str:
    return "release_partition" if any(f["mark"] == "eval" for f in files if f["kind"] != "meta") else "combined"


# ---- the archive -------------------------------------------------------------------------------------------------------
def size_matches_page(size: int) -> bool:
    """The page states '2.26 GB': decimal (2.255e9 <= size < 2.265e9) or binary (GiB) rounding."""
    return round(size / 1e9, 2) == PAGE_GB or round(size / 2 ** 30, 2) == PAGE_GB


def gate(entries: dict | None = None) -> None:
    """The ledger gate for the one ref, before any request (an unstamped row raises ComplianceError here)."""
    from data_engine.registry import ledger
    ledger.assert_download_allowed(ENTRY, URL, None, entries)


def default_source(url: str) -> tuple:
    """(fetch, size): HTTP range requests on the ref's own host (a redirect elsewhere raises) and one HEAD request."""
    from data_engine import fetchers
    return fetchers._pinned_range(url), fetchers._http_size(url)


def open_archive(source=None, whole_dir: Path | None = None):
    """(zipfile.ZipFile, size, local copy or None) after the size check. Default: HTTP range requests, nothing stored.
    whole_dir (--whole): the archive is fetched whole there (download.fetch_http after download.check_budget) and deleted
    by the caller right after it was read."""
    from data_engine import fetchers
    if whole_dir is not None:
        from data_engine.download import check_budget, fetch_http
        out = whole_dir / "malaria.zip"
        check_budget(PAGE_GB * 1.1)
        fetch_http(URL, out)
        size = out.stat().st_size
        if not size_matches_page(size):
            out.unlink()
            raise SystemExit(f"{URL}: {size} bytes, not the page's {PAGE_GB} GB: not reading a different file (deleted)")
        return zipfile.ZipFile(out), size, out
    fetch, size = (source or default_source)(URL)
    if not size_matches_page(size):
        raise SystemExit(f"{URL}: {size} bytes, not the page's {PAGE_GB} GB: not reading a different file")
    return zipfile.ZipFile(fetchers._RangeFile(size, fetch)), size, None


# ---- annotations -------------------------------------------------------------------------------------------------------
def parse_rows(data: bytes, name: str) -> list[dict]:
    """Rows of one annotation file in the Keras R-CNN schema: [{pathname, checksum, shape: (r, c, channels), objects}].
    Category strings stay inside 'objects' and are read only for kept rows (categories())."""
    try:
        rows = json.loads(data.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"{name}: not a JSON annotation file ({e})") from None
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{name}: expected a non-empty JSON list of image records (Keras R-CNN schema)")
    out = []
    for k, row in enumerate(rows):
        img = row.get("image") if isinstance(row, dict) else None
        objs = row.get("objects") if isinstance(row, dict) else None
        if not isinstance(img, dict) or not isinstance(img.get("pathname"), str) or not img["pathname"].strip() \
                or not isinstance(objs, list):
            raise ValueError(f"{name}: row {k} is not {{image: {{pathname, ...}}, objects: [...]}}")
        shape = img.get("shape") if isinstance(img.get("shape"), dict) else {}
        out.append({"pathname": img["pathname"], "checksum": img.get("checksum"),
                    "shape": (shape.get("r"), shape.get("c"), shape.get("channels")), "objects": objs})
    return out


def categories(rows: list[dict]) -> Counter:
    c = Counter()
    for row in rows:
        for o in row["objects"]:
            if not isinstance(o, dict) or not isinstance(o.get("bounding_box"), dict) or "category" not in o:
                raise ValueError(f"{row['pathname']}: object {o!r} is not {{bounding_box, category}}")
            c[str(o["category"])] += 1
    return c


def _norm_path(p: str) -> str:
    q = p.replace("\\", "/").strip()
    while q.startswith("./"):
        q = q[2:]
    return q.lstrip("/")


def resolve(pathnames: list[str], images: list[str]) -> dict[str, str]:
    """{pathname: image member}: the exact member path, else the unique member ending in '/<path>', else the unique member
    with that file name. Raises when a pathname resolves to no member or to several, or two pathnames to one member."""
    names = set(images)
    by_base: dict[str, list[str]] = {}
    for n in images:
        by_base.setdefault(PurePosixPath(n).name, []).append(n)
    out, used = {}, {}
    for p in pathnames:
        q = _norm_path(p)
        if q in names:
            hit = [q]
        else:
            hit = [n for n in images if q and n.endswith("/" + q)]
            if not hit:
                hit = by_base.get(PurePosixPath(q).name, [])
        if len(hit) != 1:
            raise ValueError(f"annotation pathname {p!r} resolves to {len(hit)} image members {hit[:3]}")
        if hit[0] in used:
            raise ValueError(f"pathnames {used[hit[0]]!r} and {p!r} resolve to the same member {hit[0]!r}")
        used[hit[0]] = p
        out[p] = hit[0]
    return out


# ---- set identity ------------------------------------------------------------------------------------------------------
def check_rule(rule: dict) -> dict:
    """A recorded set rule: {field, regex, map, basis}, checked."""
    if not isinstance(rule, dict) or set(rule) != {"field", "regex", "map", "basis"}:
        raise ValueError("a set rule is exactly {field, regex, map, basis}")
    if rule["field"] not in ("member", "pathname", "shape"):
        raise ValueError(f"set rule field must be member, pathname or shape, not {rule['field']!r}")
    rx = re.compile(rule["regex"])
    if "set" not in rx.groupindex:
        raise ValueError("the set rule's regex needs a named group 'set'")
    if not isinstance(rule["map"], dict) or not rule["map"] or not set(rule["map"].values()) <= set(SETS):
        raise ValueError(f"the set rule's map must send captured values to {SETS}")
    if not isinstance(rule["basis"], str) or not rule["basis"].strip():
        raise ValueError("the set rule needs its basis (member paths, pathnames or a quoted release document)")
    return rule


def set_of(rule: dict, pathname: str, member: str, shape) -> str:
    value = {"member": member, "pathname": pathname, "shape": "x".join(str(v) for v in shape[:2])}[rule["field"]]
    m = re.search(rule["regex"], value)
    if not m or m.group("set") is None:
        raise ValueError(f"set rule does not match {value!r} ({pathname})")
    s = rule["map"].get(m.group("set"))
    if s not in SETS:
        raise ValueError(f"set rule maps {m.group('set')!r} ({pathname}) to no set")
    return s


def check_basis(text: str | None, what: str, allowed: tuple[str, ...]) -> str | None:
    if text is None:
        return None
    if not BASIS.match(text) or text.split(":", 1)[0] not in allowed:
        raise ValueError(f"{what} must start with {' or '.join(a + ':' for a in allowed)} and say what it rests on")
    return text


# ---- fetch_config ------------------------------------------------------------------------------------------------------
def excluded(name: str, exclude) -> bool:
    """Same matching as data_engine.download extract excludes: a glob also covers everything below it."""
    name = name.lstrip("/")
    return any(fnmatch.fnmatch(name, p) or fnmatch.fnmatch(name, p.rstrip("/") + "/*") for p in exclude)


def config_exclude() -> list[str]:
    from data_engine.fetchers import load_config
    return list(((load_config().get(GROUP) or {}).get("extract") or {}).get("exclude") or [])


# ---- review and build --------------------------------------------------------------------------------------------------
def _decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")


def review(entries: dict | None = None, source=None, whole_dir: Path | None = None, docs_dir: Path | None = None) -> dict:
    """--review: the central directory and the documents without an evaluation mark (saved under docs_dir); no annotation
    file, no image."""
    gate(entries)
    z, size, local = open_archive(source, whole_dir)
    docs = []
    try:
        with z:
            files = file_members(z.infolist())
            for f in files:
                if f["kind"] != "document" or f["mark"] == "eval":
                    continue
                d = {"name": f["name"], "bytes": f["size"]}
                if f["size"] > DOC_MAX_BYTES:
                    d["skipped"] = f"larger than {DOC_MAX_BYTES} bytes"
                else:
                    data = z.read(f["name"])
                    d["sha256"] = hashlib.sha256(data).hexdigest()
                    if docs_dir is not None:
                        out = docs_dir / f["name"]
                        out.parent.mkdir(parents=True, exist_ok=True)
                        out.write_bytes(data)
                        d["saved"] = str(out)
                    if PurePosixPath(f["name"]).suffix.lower() in TEXT_DOC_SUFFIXES:
                        d["text"] = _decode(data)[:50_000]
                docs.append(d)
    finally:
        if local is not None:
            local.unlink(missing_ok=True)
    return {"group": GROUP, "entry": ENTRY, "reviewed": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "source": URL,
            "archive_bytes": size, "layout": layout(files), "documents": docs,
            "sha256_of_names": names_sha256(f["name"] for f in files),
            "next": "record a set rule (registry split.post_stamp (5)) or a basis (6), then run without --review"}


def build(entries: dict | None = None, source=None, set_rule: dict | None = None, paper_check: str | None = None,
          no_split_ruling: str | None = None, check_exclude: bool = True, whole_dir: Path | None = None) -> dict:
    """The member list (registry split.post_stamp). `source(url) -> (fetch, size)` replaces the HTTP source in tests."""
    rule = check_rule(set_rule) if set_rule is not None else None
    paper_check = check_basis(paper_check, "--paper-check", ("document", "ruling"))
    no_split_ruling = check_basis(no_split_ruling, "--no-split-ruling", ("ruling",))
    gate(entries)                                              # before any request: an unstamped row stops here
    z, size, local = open_archive(source, whole_dir)
    try:
        with z:
            files = file_members(z.infolist())
            case = case_of(files)
            by = {f["name"]: f for f in files}
            if case == "release_partition":
                ann = sorted(f["name"] for f in files if f["kind"] == "annotation" and f["mark"] == "train")
                if not ann:
                    raise ValueError("the archive marks evaluation material but no training annotation file: review the "
                                     "--review output")
                if no_split_ruling is not None:
                    raise ValueError("--no-split-ruling applies only when the archive carries no partition")
                if paper_check is None and rule is None:
                    raise NotReady("case release_partition without a set rule or a --paper-check basis: not READY "
                                   "(registry needs_human 3a)")
            else:
                ann = sorted(f["name"] for f in files if f["kind"] == "annotation" and f["mark"] is None
                             and f["name"].lower().endswith(".json"))
                if not ann:
                    raise ValueError("no JSON annotation file in the archive: review the --review output")
                if paper_check is not None:
                    raise ValueError("--paper-check applies only when the archive carries its own partition")
                if rule is None and no_split_ruling is None:
                    raise NotReady("case combined without a set rule or a --no-split-ruling: the paper's time-course "
                                   "holdout cannot be separated; not READY (registry needs_human 3b)")
            rows_by_file = {a: parse_rows(z.read(a), a) for a in ann}   # the only members read besides the directory
    finally:
        if local is not None:
            local.unlink(missing_ok=True)
    rows = [r for a in ann for r in rows_by_file[a]]
    seen = Counter(r["pathname"] for r in rows)
    dup = sorted(p for p, n in seen.items() if n > 1)
    if dup:
        raise ValueError(f"{len(dup)} pathnames occur twice in the annotation file(s), e.g. {dup[:3]}")
    eval_images = sorted(f["name"] for f in files if f["kind"] == "image" and f["mark"] == "eval")
    images = sorted(f["name"] for f in files if f["kind"] == "image")
    member_of = resolve([r["pathname"] for r in rows], images)
    bad = sorted(p for p, mem in member_of.items() if by[mem]["mark"] == "eval")
    if bad:
        raise ValueError(f"{len(bad)} annotation rows resolve to evaluation-marked images, e.g. {bad[:3]}")
    sets = {}
    if rule is not None:
        sets = {r["pathname"]: set_of(rule, r["pathname"], member_of[r["pathname"]], r["shape"]) for r in rows}
    kept = [r for r in rows if sets.get(r["pathname"]) not in HOLDOUT_SETS]
    skipped = sorted(r["pathname"] for r in rows if sets.get(r["pathname"]) in HOLDOUT_SETS)
    if not kept:
        raise ValueError("no row is kept")
    cats = categories(kept)                                    # labels of kept rows only
    docs = sorted(f["name"] for f in files if f["kind"] == "document" and f["mark"] != "eval")
    kept_images = sorted(member_of[r["pathname"]] for r in kept)
    members = sorted(set(ann) | set(kept_images) | set(docs))
    if any(by[m]["mark"] == "eval" for m in members):
        raise ValueError("an evaluation-marked member was selected")
    if check_exclude:
        exclude = config_exclude()
        hit = [n for n in members if excluded(n, exclude)]
        if hit:
            raise SystemExit(f"{len(hit)} listed members match {GROUP}.extract.exclude, e.g. {hit[:3]}")
    listed = set(members)
    basis = {"set_rule": rule, "paper_check": paper_check, "no_split_ruling": no_split_ruling}
    return {
        "group": GROUP, "entry": ENTRY, "built": time.strftime("%Y-%m-%d"), "source": URL, "archive_bytes": size,
        "archive_files": len(files), "image_members": len(images), "paper_images": PAPER_IMAGES,
        "case": case, "basis": basis,
        "rule": "registry bbbc041_malaria split.post_stamp: the release paper's training part (ex vivo Brazil and "
                "Southeast Asia sets); time-course rows skipped; no evaluation-marked member read or listed",
        "annotation_files": ann, "annotation_rows": {a: len(rows_by_file[a]) for a in ann},
        "not_listed_files": sorted(f["name"] for f in files if f["name"] not in listed and f["kind"] != "image"),
        "evaluation_images_not_listed": len(eval_images),
        "skipped_row_images_not_listed": len(skipped),
        "unannotated_images": len(set(images) - set(member_of.values()) - set(eval_images)),
        "sets": dict(sorted(Counter(sets.values()).items())) if sets else None,
        "kept_rows": len(kept), "skip_pathnames": skipped,
        "category_counts": dict(sorted(cats.items())),
        "shapes": dict(sorted(Counter("x".join(str(v) for v in r["shape"]) for r in kept).items())),
        "images": {r["pathname"]: member_of[r["pathname"]] for r in kept},
        "documents": docs,
        "n_members": len(members), "compressed_bytes": sum(by[n]["csize"] for n in members),
        "uncompressed_bytes": sum(by[n]["size"] for n in members),
        "sha256_of_names": names_sha256(members), "members": members,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--review", action="store_true", help="central directory and documents only; writes the review")
    ap.add_argument("--set-rule", type=Path, help="JSON {field, regex, map, basis} recorded at the review")
    ap.add_argument("--paper-check", help="'document: <member>: <quote>' or 'ruling: <who, when, words>' (case "
                                          "release_partition without a set rule)")
    ap.add_argument("--no-split-ruling", help="'ruling: <who, when, words>' (case combined without a set rule)")
    ap.add_argument("--whole", action="store_true", help="only if the host refuses range requests (see the docstring)")
    a = ap.parse_args(argv)
    from data_engine.download import RAW
    whole_dir = RAW / GROUP / "_downloads" / "member_list_whole" if a.whole else None
    if a.review:
        data = review(whole_dir=whole_dir, docs_dir=RAW / GROUP / "_review_docs")
        REVIEW_OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
        print(json.dumps({k: v for k, v in data.items() if k != "documents"}, indent=1)[:20000])
        return 0
    rule = json.loads(a.set_rule.read_text()) if a.set_rule else None
    data = build(set_rule=rule, paper_check=a.paper_check, no_split_ruling=a.no_split_ruling, whole_dir=whole_dir)
    OUT.write_text(json.dumps(data, indent=0, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in data.items() if k not in ("members", "images", "skip_pathnames")}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
