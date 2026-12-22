"""Build the Kromp blastocyst member list and its NA-10 earlier-version comparison AFTER the ledger stamp.

  uv run python -m data_engine.fetch_lists.kromp_blastocyst_members --list   # both central directories only (names,
                                                                              # sizes, CRC-32; no member data), printed
  uv run python -m data_engine.fetch_lists.kromp_blastocyst_members          # writes kromp_blastocyst_members.json and
                                                                              # kromp_blastocyst_training_exclude.json
                                                                              # (once; a re-run derives both from the
                                                                              # saved read, with no new request)
  ... --whole   only if figshare refuses range requests: each archive is fetched whole (after the same gate, a budget
                check and a bytes + md5 check), read in place and deleted at once (plan row 4: 'if ranges are refused ...
                deleted'); the v3 images then come from data_engine.download without range_members (include list).

Registry entries kromp_blastocyst_expansion, kromp_blastocyst_icm and kromp_blastocyst_te (download_group
kromp_blastocyst) share two download refs of figshare article 20123153 (Kromp et al., Sci Data 10:271, 2023; CC BY 4.0):
  CURRENT  version 3 (2023-02-21)       https://ndownloader.figshare.com/files/39348899  Blastocyst_Dataset.zip  624,187,378 B
  EARLIER  versions 1 and 2 (2022-06-26) https://ndownloader.figshare.com/files/36039716  Blastocyst_dataset.zip  624,341,289 B
Every version's record says 'each image is assigned to one of two splits: a training- or a test set split' (DataCite
descriptions of the v1, v2 and v3 DOIs). The paper's Table 1 names the files: GTS = 'Gardner train silver.csv' (the
silver-standard training set), GTG = 'Gardner test gold.xlsx' (the 300-image gold-standard test set) and CA = 'Clinical
annotations.csv'; v3 adds an example prediction of an XCeption model (CSV) and an evaluation script.

What is read, and when. Nothing before the stamp (NA-11 of docs/overhaul_addendum_newdata_2026-12-21.md). After it, and
only after the ledger gate (registry.ledger.assert_download_allowed) has passed for at least one Kromp entry for BOTH
URLs, and only by HTTP range requests through figshare's signed storage redirect (fetchers.figshare_file_source), and
only after a check that each archive's size equals its registered bytes:
  - each archive's end records and central directory (member names, sizes, CRC-32; no member data);
  - one member of each archive: its silver-standard training CSV (TRAIN_CSV_KEY, else the single '.csv' member whose
    name holds 'train' and 'silver' and none of 'test', 'gold', 'clinic', 'predict', 'xception'); of it only the image
    column is parsed (the earlier version's labels are never read; NA-10 compares training id lists only).
Never read, in either archive: the gold-standard test file and its images, the clinical annotations, the example
prediction (a model output, never a label), the evaluation script (never run) and every image (the images are fetched
later by data_engine.download, member by member, from fetch_config kromp_blastocyst.extract.include_from).

One attempt (NA-10). build() saves what it read, before any check that can raise, under raw/kromp_blastocyst/_downloads/
member_list_read/ (saved_read): <file id>.central_directory.json (every member's name, sizes, CRC-32 and flags) as soon as
the archive is open, and <file id>.train.csv (the training CSV's bytes) as soon as that member is read. A re-run derives the
lists from that copy with no new request. An archive whose central directory was saved but whose training CSV was not (the
one attempt failed in between) stops the build: a person decides, it is never read again by itself.

The rule (NA-10; registry split.earlier_versions). A current training image is kept only if (a) its name is on the
earlier version's training CSV and (b) no image of the earlier archive that is NOT on that CSV (an earlier test image)
has the same CRC-32 and size (a byte copy under another name, as the zn_tb precedent of docs/compliance.md section 4
checks from central directories), and (c) no PNG member of the current archive that is NOT on the current training CSV
(a current test image) has the same CRC-32 and size (audit SF1; the CORN-Pro precedent), and (d) the current training
CSV lists it once (the release's own CSV repeats 838_02.png with two expansion grades, so one of the two rows is another
image's, and which one cannot be told: the image is dropped). Every other current training image goes on kromp_blastocyst_training_exclude.json
(ids = the image members' file names, with the reason) and is never fetched. The member list holds the current training
CSV and the kept images only; data_engine.download range-fetches exactly those (fetch_config range_members), so no test
image, no test file and no other member of either archive is ever transferred.

Checks that raise (layout drift; the entry is then not READY and a person reviews the --list output):
  - a size other than the registered bytes, an encrypted member, a member path with '..' or a leading '/';
  - no training CSV or more than one; a training CSV without exactly one image column (IMAGE_COLUMNS), an empty image
    name, or more than MAX_REPEATED repeated ones;
  - a current training name that matches no '.png' member, or more than one (by file name, case-insensitively as a
    fallback); a matched image below a folder whose name holds 'test' or 'gold';
  - more current training names than the archive's PNG members minus the paper's 300 test images;
  - a listed member that matches fetch_config kromp_blastocyst.extract.exclude (once the block is integrated);
  - an exclude-id pattern that does not find exactly each listed or excluded image's file name.
"""
from __future__ import annotations

import argparse
import csv
import fnmatch
import hashlib
import io
import json
import re
import sys
import time
import zipfile
from collections import namedtuple
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
OUT = HERE / "kromp_blastocyst_members.json"
EXCLUDE_OUT = HERE / "kromp_blastocyst_training_exclude.json"
GROUP = "kromp_blastocyst"
ENTRIES = ("kromp_blastocyst_expansion", "kromp_blastocyst_icm", "kromp_blastocyst_te")
CURRENT_URL = "https://ndownloader.figshare.com/files/39348899"     # v3, Blastocyst_Dataset.zip
EARLIER_URL = "https://ndownloader.figshare.com/files/36039716"     # v1 = v2, Blastocyst_dataset.zip
REGISTERED_BYTES = {CURRENT_URL: 624187378, EARLIER_URL: 624341289}  # figshare article API, read 2026-12-21
PAPER_TEST_IMAGES = 300            # paper, Consortium annotation: 'we selected a subset of 300 images, forming the test set'
PAPER_IMAGES = 2344                # paper, Data Records: 'The dataset contains 2,344 blastocyst images'
TRAIN_CSV_KEY = "gardnertrainsilver.csv"           # paper Table 1: GTS = 'Gardner train silver.csv'
NOT_TRAINING_WORDS = ("test", "gold", "clinic", "predict", "xception")
IMAGE_COLUMNS = ("image", "imagename", "imagefile", "imageid", "filename", "file")   # paper Table 1: 'Image'
DELIMITERS = (",", ";", "\t")
MAX_REPEATED = 3                   # image names a training CSV may repeat (each is excluded, rule (d)); more is layout drift
EVAL_FOLDER = re.compile(r"test|gold", re.I)
META = re.compile(r"(^|/)(__MACOSX(/|$)|\._[^/]*$|\.DS_Store$|Thumbs\.db$)")
EXCLUDE_PATTERN = r"[^/\s]+\.[Pp][Nn][Gg]"         # build_shards.apply_exclusions finds ids in group / relpath
# the registry training_exclude reason (package.model_card.split_phrase requires it to name test or validation material)
EXCLUDE_REASON = ("NA-10 (docs/overhaul_addendum_newdata_2026-12-21.md): version-3 training images that are not training "
                  "images of figshare versions 1 and 2 (an earlier version's test images, or images new in version 3), or "
                  "byte copies (CRC-32, size) of an earlier image outside its training list or of a version-3 "
                  "image outside the version-3 training list (a test image), or listed twice with different grades in the "
                  "version-3 training CSV; never fetched (not on "
                  "kromp_blastocyst_members.json)")


SavedInfo = namedtuple("SavedInfo", "filename file_size compress_size CRC flag_bits")       # zipfile.ZipInfo's names


def _key(name: str) -> str:
    """File name without folders, spaces, underscores and hyphens, case-folded ('Gardner train silver.csv' ->
    'gardnertrainsilver.csv')."""
    return re.sub(r"[\s_\-]+", "", PurePosixPath(name).name).casefold()


def names_sha256(names) -> str:
    return hashlib.sha256("\n".join(sorted(str(n) for n in names)).encode()).hexdigest()


def saved_dir() -> Path:
    """Where build() keeps its one read (download state: the adapter's on-disk guard skips _downloads/)."""
    from data_engine.download import RAW
    return RAW / GROUP / "_downloads" / "member_list_read"


def _atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def _saved_paths(url: str, saved: Path) -> tuple[Path, Path]:
    fid = url.rstrip("/").rsplit("/", 1)[-1]
    return saved / f"{fid}.central_directory.json", saved / f"{fid}.train.csv"


def saved_read(url: str, ref: dict, source, whole_dir: Path | None, saved: Path) -> tuple[int, list, bytes, bool]:
    """(archive bytes, member infos, training CSV bytes, whether they came from the saved copy) of one archive. The
    first call reads the archive (open_archive) and saves the raw central directory, then the training CSV's bytes, each
    before anything is checked; later calls read the saved copy and make no request. Raises SystemExit when an earlier
    attempt saved the central directory but not the training CSV (NA-10: one attempt)."""
    cd_path, csv_path = _saved_paths(url, saved)
    if cd_path.is_file():
        cd = json.loads(cd_path.read_text())
        if cd["url"] != url or cd["archive_bytes"] != ref["bytes"]:
            raise SystemExit(f"{cd_path}: saved from another file ({cd['url']}, {cd['archive_bytes']} bytes)")
        if not csv_path.is_file():
            raise SystemExit(f"{url}: an earlier attempt read its central directory but not its training CSV; NA-10 "
                             f"allows one attempt, so it is not read again by itself ({cd_path}): report it")
        infos = [SavedInfo(*row) for row in cd["members"]]
        return cd["archive_bytes"], infos, csv_path.read_bytes(), True
    z, size, local = open_archive(url, ref, source, whole_dir)
    try:
        with z:
            infos = z.infolist()
            rows = [[i.filename, i.file_size, i.compress_size, i.CRC, i.flag_bits] for i in infos]
            _atomic(cd_path, json.dumps({"url": url, "archive_bytes": size, "read": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                                         "columns": list(SavedInfo._fields), "members": rows}).encode())
            data = z.read(find_training_csv([f["name"] for f in file_members(infos)])[0])      # one member
            _atomic(csv_path, data)
    finally:
        if local is not None:
            local.unlink(missing_ok=True)                      # a --whole copy is deleted at once
    return size, infos, data, False


def file_members(infos) -> list[dict]:
    """[{name, size, csize, crc}] of the archive's file members (folders and macOS metadata dropped). Raises on an
    encrypted member or an unsafe path."""
    out = []
    for i in infos:
        name = i.filename
        if name.startswith("/") or ".." in name.split("/"):
            raise ValueError(f"unsafe member path {name!r}")
        if i.flag_bits & 1:
            raise ValueError(f"encrypted member {name!r}")
        if name.endswith("/") or META.search(name):
            continue
        out.append({"name": name, "size": int(i.file_size), "csize": int(i.compress_size), "crc": int(i.CRC)})
    return out


def find_training_csv(names: list[str]) -> tuple[str, str]:
    """(member name, rule) of the silver-standard training CSV: the single member whose _key is TRAIN_CSV_KEY, else the
    single '.csv' member whose _key holds 'train' and 'silver' and none of NOT_TRAINING_WORDS. Raises otherwise."""
    exact = [n for n in names if _key(n) == TRAIN_CSV_KEY]
    if len(exact) == 1:
        return exact[0], "exact: " + TRAIN_CSV_KEY
    if len(exact) > 1:
        raise ValueError(f"{len(exact)} members are named like the training CSV: {exact}")
    loose = [n for n in names if _key(n).endswith(".csv") and "train" in _key(n) and "silver" in _key(n)
             and not any(w in _key(n) for w in NOT_TRAINING_WORDS)]
    if len(loose) != 1:
        raise ValueError(f"no single silver-standard training CSV (found {loose}); review the --list output")
    return loose[0], "train+silver .csv"


def decode_table(data: bytes) -> str:
    """CSV bytes as text: UTF-16 with its byte-order mark, else UTF-8 (a leading byte-order mark dropped), else cp1252
    (a Windows export)."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252")


def read_training_ids(data: bytes) -> tuple[list[str], str, list[str], list[str]]:
    """(header, image column, distinct image names in file order, names listed more than once) of a training CSV. Only the
    image column is read. The delimiter is the one of DELIMITERS that splits the header into the most fields (at least
    two). Raises on no or several image columns, an empty name or more than MAX_REPEATED repeated names."""
    text = decode_table(data)
    first = text.splitlines()[0] if text.strip() else ""
    counts = {d: len(next(csv.reader([first], delimiter=d))) for d in DELIMITERS}
    best = max(counts.values())
    if best < 2 or list(counts.values()).count(best) > 1:
        raise ValueError(f"cannot tell the delimiter of the header {first[:120]!r}")
    delim = next(d for d, c in counts.items() if c == best)
    rows = list(csv.reader(io.StringIO(text, newline=""), delimiter=delim))
    header = [h.strip() for h in rows[0]]
    cols = [i for i, h in enumerate(header) if re.sub(r"[\s_\-]+", "", h).casefold() in IMAGE_COLUMNS]
    if len(cols) != 1:
        raise ValueError(f"no single image column in the header {header}")
    ids, seen, repeated = [], set(), []
    for k, row in enumerate(rows[1:], start=2):
        if not any(c.strip() for c in row):
            continue                                           # blank line
        name = row[cols[0]].strip() if cols[0] < len(row) else ""
        if not name:
            raise ValueError(f"line {k}: empty image name")
        if name in seen:
            repeated.append(name)
            continue
        seen.add(name)
        ids.append(name)
    if len(repeated) > MAX_REPEATED:
        raise ValueError(f"{len(repeated)} repeated image names, e.g. {repeated[:3]}")
    return header, header[cols[0]], ids, sorted(set(repeated))


def resolve_images(ids: list[str], files: list[dict]) -> dict[str, dict]:
    """{training name: member dict}: the single '.png' member whose file name is the name (or the name + '.png'),
    compared exactly, else case-insensitively. Raises on a name that matches none or several, and on a match below a
    folder whose name holds 'test' or 'gold'."""
    pngs = [f for f in files if f["name"].lower().endswith(".png")]
    by_name: dict[str, list[dict]] = {}
    by_fold: dict[str, list[dict]] = {}
    for f in pngs:
        base = PurePosixPath(f["name"]).name
        by_name.setdefault(base, []).append(f)
        by_fold.setdefault(base.casefold(), []).append(f)
    out = {}
    for n in ids:
        cand = [base for base in (n, n + ".png") if base in by_name]
        hits = [f for base in cand for f in by_name[base]]
        if not hits:
            hits = [f for base in (n.casefold(), (n + ".png").casefold()) for f in by_fold.get(base, [])]
        if len(hits) != 1:
            raise ValueError(f"training image {n!r} matches {len(hits)} PNG members")
        folders = PurePosixPath(hits[0]["name"]).parts[:-1]
        if any(EVAL_FOLDER.search(p) for p in folders):
            raise ValueError(f"training image {n!r} sits below an evaluation-like folder: {hits[0]['name']!r}")
        out[n] = hits[0]
    return out


def image_id(name: str) -> str:
    """Comparable image id: the file name without folders and without a '.png' suffix, case-folded ('x/IMG_1.PNG',
    'img_1.png' and 'IMG_1' are the same id)."""
    base = PurePosixPath(name).name.casefold()
    return base[:-4] if base.endswith(".png") else base


def compare(cur_ids: list[str], cur_images: dict[str, dict], early_ids: list[str], early_files: list[dict],
            cur_files: list[dict], cur_repeated=()) -> dict:
    """NA-10 for one earlier version. Returns {keep: [current names], exclude: {name: reason}, counts}. A current
    training name is kept only if it is on the earlier training list (image_id), no earlier PNG member that is not
    on that list has the same (CRC-32, size), and no current PNG member (cur_files) that is not the member of a current
    training name has the same (CRC-32, size), and it is not in cur_repeated (names the current CSV repeats). The first reason that holds is recorded."""
    early_norm = {image_id(n) for n in early_ids}
    early_pngs = [f for f in early_files if f["name"].lower().endswith(".png")]
    early_eval_bytes = {(f["crc"], f["size"]) for f in early_pngs if image_id(f["name"]) not in early_norm}
    early_train_bytes = {(f["crc"], f["size"]) for f in early_pngs if image_id(f["name"]) in early_norm}
    cur_train = {m["name"] for m in cur_images.values()}
    cur_outside = [f for f in cur_files if f["name"].lower().endswith(".png") and f["name"] not in cur_train]
    cur_eval_bytes = {(f["crc"], f["size"]) for f in cur_outside}
    keep, exclude = [], {}
    same_bytes = 0
    for n in cur_ids:
        m = cur_images[n]
        sig = (m["crc"], m["size"])
        if image_id(n) not in early_norm:
            exclude[n] = "not a training image of the earlier version (by name)"
        elif sig in early_eval_bytes:
            exclude[n] = "byte copy (CRC-32 and size) of an earlier-version image outside its training list"
        elif sig in cur_eval_bytes:
            exclude[n] = "byte copy (CRC-32 and size) of a current-version image outside the current training list"
        elif n in cur_repeated:
            exclude[n] = "listed more than once in the current training CSV (ambiguous grades)"
        else:
            keep.append(n)
            same_bytes += sig in early_train_bytes
    counts = {"current_training": len(cur_ids), "earlier_training": len(early_ids), "kept": len(keep),
              "excluded": len(exclude),
              "excluded_not_on_earlier_list": sum(r.startswith("not a training") for r in exclude.values()),
              "excluded_byte_copy_of_earlier_eval_image": sum("of an earlier-version image" in r for r in exclude.values()),
              "excluded_byte_copy_of_current_eval_image": sum("of a current-version image" in r for r in exclude.values()),
              "excluded_repeated_in_current_csv": sum(r.startswith("listed more than once") for r in exclude.values()),
              "current_png_outside_training_list": len(cur_outside),
              "kept_byte_identical_to_an_earlier_training_image": same_bytes,
              "earlier_training_not_current_training": len(early_norm - {image_id(n) for n in cur_ids}),
              "earlier_png_members": len(early_pngs),
              "earlier_png_outside_training_list": sum(image_id(f["name"]) not in early_norm for f in early_pngs)}
    same = {}
    for n in keep:
        same.setdefault((cur_images[n]["crc"], cur_images[n]["size"]), []).append(n)
    copies = sorted(sorted(v) for v in same.values() if len(v) > 1)       # kept images with identical bytes
    return {"keep": keep, "exclude": exclude, "counts": counts, "byte_copies": copies}


def check_pattern(pattern: str, member_names) -> None:
    """build_shards.apply_exclusions finds ids with re.findall(pattern, ...): each image member must yield exactly its
    file name."""
    rx = re.compile(pattern)
    for m in member_names:
        found = set(rx.findall(m))
        if found != {PurePosixPath(m).name}:
            raise ValueError(f"exclude pattern {pattern!r} finds {sorted(found)} in {m!r}")


def excluded(name: str, exclude) -> bool:
    """Same matching as data_engine.download extract excludes: a glob also covers everything below it."""
    name = name.lstrip("/")
    return any(fnmatch.fnmatch(name, p) or fnmatch.fnmatch(name, p.rstrip("/") + "/*") for p in exclude)


def config_exclude() -> list[str]:
    from data_engine.fetchers import load_config
    return list(((load_config().get(GROUP) or {}).get("extract") or {}).get("exclude") or [])


def registered_refs(entries: dict) -> dict[str, dict]:
    """{url: {bytes, md5}} of the Kromp refs, equal in every registered Kromp entry; the bytes equal REGISTERED_BYTES."""
    refs = None
    for eid in ENTRIES:
        if eid not in entries:
            continue
        got = {str(r["ref"]): {"bytes": int(r["bytes"]), "md5": r.get("md5")} for r in entries[eid]["source"]["download"]}
        if refs is not None and got != refs:
            raise SystemExit(f"{eid}: download refs differ from the other Kromp entries")
        refs = got
    if refs is None or {u: r["bytes"] for u, r in refs.items()} != REGISTERED_BYTES:
        raise SystemExit(f"registered Kromp refs {refs} differ from {REGISTERED_BYTES}")
    return refs


def gate(entries: dict) -> dict[str, list[str]]:
    """{url: [approved entry ids]}: registry.ledger.assert_download_allowed for each Kromp entry and both URLs, before
    any request. Raises the last refusal when no entry is approved for a URL."""
    from data_engine.guard import ComplianceError
    from data_engine.registry import ledger
    out = {}
    for url in (CURRENT_URL, EARLIER_URL):
        ok, last = [], None
        for eid in ENTRIES:
            if eid not in entries:
                continue
            try:
                ledger.assert_download_allowed(eid, url, None, entries)
            except ComplianceError as e:
                last = e
                continue
            ok.append(eid)
        if not ok:
            raise last or ComplianceError(f"no Kromp entry is registered for {url}")
        out[url] = ok
    return out


def open_archive(url: str, ref: dict, source=None, whole_dir: Path | None = None):
    """(zipfile.ZipFile, size, local copy or None) after the size check. Default: HTTP range requests through
    fetchers.figshare_file_source (nothing stored). whole_dir (--whole, only if figshare refuses ranges): the file is
    fetched whole into whole_dir (download.fetch_http, after download.check_budget), checked against its registered bytes
    and md5, and deleted by build() / listing() right after its central directory and training CSV were read."""
    from data_engine import fetchers
    if whole_dir is not None:
        from data_engine.download import _hash, check_budget, fetch_http
        out = whole_dir / (url.rstrip("/").rsplit("/", 1)[-1] + ".zip")
        check_budget(ref["bytes"] / 1e9)
        fetch_http(url, out)
        if out.stat().st_size != ref["bytes"] or (ref.get("md5") and _hash(out, "md5") != ref["md5"]):
            out.unlink()
            raise SystemExit(f"{url}: the whole file differs from its registered bytes / md5 (deleted)")
        return zipfile.ZipFile(out), ref["bytes"], out
    fetch, size = (source or fetchers.figshare_file_source)(url)
    if size != ref["bytes"]:
        raise SystemExit(f"{url}: {size} bytes, registered {ref['bytes']}: not reading a different file")
    return zipfile.ZipFile(fetchers._RangeFile(size, fetch)), size, None


def listing(entries: dict | None = None, source=None, whole_dir: Path | None = None) -> dict:
    """--list: both central directories (names, sizes, CRC-32), no member data. It also runs, on names alone, the
    checks that would make build() raise: the training CSV's name (train_csv) and the image names on which EXCLUDE_PATTERN
    raises, e.g. names with spaces (png_names_failing_exclude_pattern; must be 0 before the build)."""
    from data_engine.registry.ledger import load_entries
    entries = load_entries() if entries is None else entries
    refs = registered_refs(entries)
    approved = gate(entries)
    out = {"approved": approved}
    for url in (CURRENT_URL, EARLIER_URL):
        z, size, local = open_archive(url, refs[url], source, whole_dir)
        try:
            with z:
                files = file_members(z.infolist())
        finally:
            if local is not None:
                local.unlink(missing_ok=True)
        pngs = [f["name"] for f in files if f["name"].lower().endswith(".png")]
        bad = [n for n in pngs if set(re.findall(EXCLUDE_PATTERN, n)) != {PurePosixPath(n).name}]
        try:
            train_csv = list(find_training_csv([f["name"] for f in files]))
        except ValueError as e:
            train_csv = f"NOT RESOLVED: {e}"
        out[url] = {"archive_bytes": size, "files": len(files), "train_csv": train_csv,
                    "png_names_with_whitespace": sum(bool(re.search(r"\s", n)) for n in pngs),
                    "png_names_failing_exclude_pattern": len(bad), "failing_examples": bad[:5],
                    "png": sum(f["name"].lower().endswith(".png") for f in files),
                    "non_png": [f["name"] for f in files if not f["name"].lower().endswith(".png")],
                    "png_folders": sorted({str(PurePosixPath(f["name"]).parent) for f in files
                                           if f["name"].lower().endswith(".png")}),
                    "sha256_of_names": names_sha256(f["name"] for f in files)}
    return out


def build(entries: dict | None = None, source=None, check_exclude: bool = True,
          whole_dir: Path | None = None, saved: Path | None = None) -> tuple[dict, dict]:
    """(member list, training_exclude list). `source(url) -> (fetch, size)` replaces figshare_file_source in tests;
    whole_dir: see open_archive (--whole); saved: the folder of the one saved read (default saved_dir()). Both archives
    are read and saved before the first check on their content."""
    from data_engine.registry.ledger import load_entries
    entries = load_entries() if entries is None else entries
    refs = registered_refs(entries)
    approved = gate(entries)                                   # before any request: an unstamped row stops here
    saved = saved_dir() if saved is None else saved
    got = {url: saved_read(url, refs[url], source, whole_dir, saved) for url in (CURRENT_URL, EARLIER_URL)}
    side = {}
    for url, (size, infos, data, _) in got.items():
        files = file_members(infos)
        names = [f["name"] for f in files]
        csv_name, rule = find_training_csv(names)
        header, image_col, ids, repeated = read_training_ids(data)
        never = [n for n in names if n != csv_name and not n.lower().endswith(".png")]
        side[url] = {"size": size, "files": files, "csv": csv_name, "rule": rule, "header": header,
                     "image_column": image_col, "ids": ids, "repeated": repeated, "never_read": never}
    cur, early = side[CURRENT_URL], side[EARLIER_URL]
    pngs = sum(f["name"].lower().endswith(".png") for f in cur["files"])
    if len(cur["ids"]) > pngs - PAPER_TEST_IMAGES:
        raise ValueError(f"the training CSV lists {len(cur['ids'])} images, but the archive holds {pngs} PNG members, "
                         f"{PAPER_TEST_IMAGES} of them the paper's test set")
    images = resolve_images(cur["ids"], cur["files"])
    cmp = compare(cur["ids"], images, early["ids"], early["files"], cur["files"], cur["repeated"])
    keep_members = sorted(images[n]["name"] for n in cmp["keep"])
    excl_members = sorted(images[n]["name"] for n in cmp["exclude"])
    check_pattern(EXCLUDE_PATTERN, keep_members + excl_members)
    members = sorted([cur["csv"]] + keep_members)
    if check_exclude:
        exclude = config_exclude()
        hit = [n for n in members if excluded(n, exclude)]
        if hit:
            raise SystemExit(f"{len(hit)} listed members match {GROUP}.extract.exclude, e.g. {hit[:3]}")
    by = {f["name"]: f for f in cur["files"]}
    today = time.strftime("%Y-%m-%d")
    data = {
        "group": GROUP, "built": today, "approved_entries": approved,
        "rule": "the current (v3) silver-standard training CSV and the PNG members it names that are also training images "
                "of versions 1 and 2 (NA-10): by name, and not a byte copy (CRC-32, size) of an earlier image outside "
                "the earlier training list or of a current image outside the current training list, and listed once",
        "source": CURRENT_URL, "archive_bytes": cur["size"], "archive_files": len(cur["files"]), "png_members": pngs,
        "paper_images": PAPER_IMAGES, "paper_test_images": PAPER_TEST_IMAGES,
        "train_csv": cur["csv"], "train_csv_rule": cur["rule"], "train_csv_header": cur["header"],
        "image_column": cur["image_column"], "train_images": len(cur["ids"]), "repeated_in_train_csv": cur["repeated"],
        "never_read": cur["never_read"],
        "earlier_version": {"versions": [1, 2], "source": EARLIER_URL, "archive_bytes": early["size"],
                            "archive_files": len(early["files"]),
                            "png_members": sum(f["name"].lower().endswith(".png") for f in early["files"]),
                            "train_csv": early["csv"], "train_csv_rule": early["rule"],
                            "image_column": early["image_column"], "train_images": len(early["ids"]),
                            "train_ids_sha256": names_sha256(early["ids"]), "never_read": early["never_read"]},
        "counts": cmp["counts"],
        "byte_copies": cmp["byte_copies"],
        "images": {n: images[n]["name"] for n in cmp["keep"]},
        "n_members": len(members), "compressed_bytes": sum(by[n]["csize"] for n in members),
        "uncompressed_bytes": sum(by[n]["size"] for n in members),
        "sha256_of_names": names_sha256(members), "members": members,
    }
    excl = {"group": GROUP, "built": today, "since": today,
            "rule": EXCLUDE_REASON,
            "pattern": EXCLUDE_PATTERN, "count": len(excl_members),
            "ids": sorted(PurePosixPath(m).name for m in excl_members),
            "reasons": {PurePosixPath(images[n]["name"]).name: r for n, r in sorted(cmp["exclude"].items())},
            "counts": cmp["counts"]}
    return data, excl


def training_exclude_block(excl: dict) -> str:
    """The training_exclude block for the three Kromp registry YAMLs (added by the post-stamp agent, with the counts)."""
    return ("training_exclude:                    # data_engine.build_shards.apply_exclusions (NA-10; never fetched either)\n"
            f"  ids_file: {EXCLUDE_OUT.name}\n"
            f"  pattern: '{excl['pattern']}'\n"
            f"  since: \"{excl['since']}\"\n"
            f"  reason: \"{EXCLUDE_REASON} ({excl['count']} ids)\"\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--list", action="store_true", help="print both central directories (no member data); write nothing")
    ap.add_argument("--whole", action="store_true",
                    help="only if figshare refuses range requests: fetch each archive whole into "
                         "raw/kromp_blastocyst/_downloads/member_list_whole/, read it there and delete it at once")
    a = ap.parse_args(argv)
    whole_dir = None
    if a.whole:
        from data_engine.download import RAW
        whole_dir = RAW / GROUP / "_downloads" / "member_list_whole"
    if a.list:
        print(json.dumps(listing(whole_dir=whole_dir), indent=1))
        return 0
    data, excl = build(whole_dir=whole_dir)
    OUT.write_text(json.dumps(data, indent=0) + "\n")
    EXCLUDE_OUT.write_text(json.dumps(excl, indent=0) + "\n")
    print(json.dumps({k: v for k, v in data.items() if k not in ("members", "images")}))
    print(f"{EXCLUDE_OUT.name}: {excl['count']} excluded ids; add to the three Kromp YAMLs:")
    print(training_exclude_block(excl))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
