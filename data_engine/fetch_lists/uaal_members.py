"""UAAL clinical subset (registry uaal_clinical_landmarks, download_group uaal): the member list of the v4 clinical archive
and the NA-10 earlier-version check. Everything here runs only AFTER the user's ledger stamp: each network step passes
the ledger gate (registry.ledger.assert_download_allowed) first, and nothing of the release was read before it (NA-11 of
docs/overhaul_addendum_newdata_2026-12-21.md).

  uv run python -m data_engine.fetch_lists.uaal_members --list v4       # v4 central directory only -> uaal_members.json
  uv run python -m data_engine.fetch_lists.uaal_members --earlier v1    # v1: central directory + its training annotation
  uv run python -m data_engine.fetch_lists.uaal_members --earlier v3    # v3: the same
  uv run python -m data_engine.fetch_lists.uaal_members --compare       # training ids v4 vs v1, v3 -> uaal_training_exclude.json
  ... --compare --no-split v1    # only after --earlier v1 stopped on its layout and a person judged that v1 has no split
  uv run python -m data_engine.fetch_lists.uaal_members --docs          # only if uaal_members.json names documents
  ... --list v4 --whole / --earlier v1 --whole / --earlier v3 --whole   # only if figshare refuses HTTP range requests
  ... --docs --whole                                                    # documents from the copy --list v4 --whole left

Archives (registry source.download, sizes and md5 from the figshare article API): v4 coco_ins_clinical.zip (file 58388698,
the entry's data), v1 coco_ins_clinical_v1.zip (47823952) and v3 coco_ins_clinical_v3.zip (49855845), the earlier versions'
clinical archives (download refs for NA-10 only, optional: data_engine.download never fetches them).

Layout rule (paper, Data Records, Fig. 3 and Table 2: 'annotation' with two JSON files, 'train2017' and 'val2017'), checked
on the member NAMES of the central directory before any member byte is requested: every file member is
<prefix>train2017/<image>, <prefix>val2017/<image> or <prefix>annotations/<name>.json (the paper's text says
'annotation', its Table 2 'annotations': both are accepted), with one prefix, exactly one training annotation file (its
name has 'train' and no 'val') and one validation annotation file; macOS metadata (__MACOSX/, .DS_Store, ._*) is
ignored. README / licence files are counted and named in the output but not on the include list (--docs reads them).
Any other member raises, so a different layout is reviewed by a person before anything is fetched. For v4 the counts
must be the paper's (2,683 training and 1,131 validation images).
Earlier versions only (user ruling 2026-12-22 11:07:32 CET, tools/v96/AMENDMENTS.md, after both had stopped on their names
with no member requested): one images/ folder before train2017/ and val2017/ is accepted (v1), for every image member or for
none, and lock files named .~lock.*# are ignored (v3). Nothing else is relaxed, and the v4 rule is unchanged.
- --list v4 writes the include list of fetch_config uaal.extract (include_from): the training images and the training
  annotation file. data_engine.download then requests only those members by HTTP range requests. Validation members are
  counted by name and never listed, requested, extracted or opened.
- --earlier v1 / v3 requests exactly one member, the version's training annotation file, by HTTP range requests
  (fetchers.remote_zip_members, CRC-checked) into raw/uaal/_earlier_versions/<v>/ (outside the adapter's paths); no image
  and no validation member of that archive is requested. If that version's member names do not follow the layout rule
  (for example no train / validation partition), nothing more is requested or extracted: a summary of the names
  (image counts per folder and the names of the other members, no validation image name) is written to
  raw/uaal/_earlier_versions/<v>_central_directory.json for a person, who records whether that version defines a split
  (NA-10), and a whole archive fetched by --whole is deleted unopened.
- --docs (only if uaal_members.json names documents) requests exactly the README / licence members of the v4 archive
  that are outside the validation folder, by HTTP range requests, into raw/uaal/_docs/v4/ for the member review (a
  licence text other than CC BY 4.0 stops the entry for a ruling). With --whole it extracts them from the copy that
  --list v4 --whole left for data_engine.download (no request).
- --whole is the fallback for a host that refuses ranges (the plan's 'otherwise fetch the archive whole, extract with an
  include list and delete it'). The archive is fetched whole (ledger gate, budget check, md5 against the registered
  value) into raw/uaal/_downloads/<registered file name> and its central directory is read from that local copy, by
  names only, under the same layout rule. --earlier <v> --whole then extracts that one member and deletes the archive.
  --list v4 --whole writes the same include list and leaves the archive where data_engine.download looks for it: with
  fetch_config uaal.extract.range_members set to false, data_engine.download checks its md5 again, extracts only the
  listed members and deletes it (its whole-file route). No validation member is ever extracted or opened.
- --compare reads the training annotation files (v4 from the fetched training members, v1 and v3 from --earlier) and
  writes uaal_training_exclude.json: every v4 training image whose file name is not a training image of v1 and of v3
  (NA-10: 'the entry trains only on ids that are training ids in the current version and in every earlier version'), with
  the counts. Ids are the image file names (basename) of the COCO 'images' lists; a same-name image of another frame size
  counts as a different frame (excluded), and if more than 10% of the same-name, same-size images carry other annotated
  classes, 'review' is set: the names may not identify frames across versions and a person decides before READY. Every
  run appends one line to raw/uaal/download_log.jsonl.
- First reads: every central directory read (v4, v1, v3) is summarized in raw/uaal/_first_reads/<v>.json (sizes, image
  counts per folder, names of the non-image members; no validation image name) before any layout or count check can
  raise, so a stop never loses what was read. An existing record is kept: a later read goes to <v>.2.json, <v>.3.json, ...
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import zipfile
from pathlib import Path

ENTRY = "uaal_clinical_landmarks"
GROUP_DIR = Path("/home/prachh/work/mmbu/raw/uaal")
HERE = Path(__file__).resolve().parent
MEMBERS = HERE / "uaal_members.json"
EXCLUDE = HERE / "uaal_training_exclude.json"
FILENAMES = {"v4": "coco_ins_clinical.zip", "v1": "coco_ins_clinical_v1.zip", "v3": "coco_ins_clinical_v3.zip"}
EARLIER = ("v1", "v3")
EXPECTED_V4 = {"train_images": 2683, "val_images": 1131}        # paper, Methods, Split and packaging
MODULE = "data_engine.fetch_lists.uaal_members"

_P = r"(?P<p>(?:[^/]+/)*?)"
TRAIN_IMG = re.compile(rf"^{_P}train2017/(?P<n>[^/]+\.(?:png|jpe?g))$", re.I)
VAL_IMG = re.compile(rf"^{_P}val2017/(?P<n>[^/]+\.(?:png|jpe?g))$", re.I)
ANN = re.compile(rf"^{_P}annotations?/(?P<n>[^/]+\.json)$", re.I)     # paper: 'annotation' (text), 'annotations' (Table 2)
JUNK = re.compile(r"(^|/)(__MACOSX/|\.DS_Store$|\._[^/]*$)")
LOCK = re.compile(r"(^|/)\.~lock\.[^/]*#$")                       # earlier versions only (user ruling 2026-12-22)
DOC = re.compile(r"(^|/)(readme|license|licence)[^/]*$", re.I)   # documents: counted and named, never on the include list
VAL_PATH = re.compile(r"(^|/)val2017/", re.I)                     # a document inside the validation folder is never read
IMAGE = re.compile(r"\.(?:png|jpe?g)$", re.I)


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def names_sha256(names) -> str:
    return hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest()


def is_train_name(name: str) -> bool:
    low = Path(name).name.lower()
    return "train" in low and "val" not in low


def is_val_name(name: str) -> bool:
    low = Path(name).name.lower()
    return "val" in low and "train" not in low


def layout(names: list[str], earlier: bool = False) -> dict:
    """Classify the archive's member names (no member data is read). Raises ValueError on any member outside the
    layout rule (module docstring), on mixed prefixes, or on not exactly one training and one validation annotation
    file. earlier=True (v1, v3) also accepts <prefix>images/ before train2017/ and val2017/, for all image members or
    none, and ignores .~lock.*# files (user ruling 2026-12-22). Returns {prefix, train_images (sorted member names),
    val_images (count only), train_annotation, val_annotation (name only, never requested), junk}."""
    train, val, anns, other, prefixes, junk, docs = [], 0, [], [], set(), 0, []
    img_prefixes = set()
    for n in names:
        if n.endswith("/"):
            continue
        if JUNK.search(n) or (earlier and LOCK.search(n)):
            junk += 1
            continue
        if DOC.search(n):
            docs.append(n)
            continue
        m = TRAIN_IMG.match(n) or VAL_IMG.match(n) or ANN.match(n)
        if not m:
            other.append(n)
            continue
        (prefixes if ANN.match(n) else img_prefixes).add(m["p"])
        if TRAIN_IMG.match(n):
            train.append(n)
        elif VAL_IMG.match(n):
            val += 1
        else:
            anns.append(n)
    if other:
        raise ValueError(f"{len(other)} member(s) outside the layout rule, e.g. {sorted(other)[:3]}: review the names "
                         "(nothing was requested)")
    if earlier and len(img_prefixes) == 1 and len(prefixes) == 1 and img_prefixes == {next(iter(prefixes)) + "images/"}:
        img_prefixes = set(prefixes)                     # v1: <prefix>images/train2017/ and <prefix>images/val2017/
    prefixes |= img_prefixes
    if len(prefixes) != 1:
        raise ValueError(f"members under {len(prefixes)} different folders {sorted(prefixes)[:3]}; expected one")
    tr = [a for a in anns if is_train_name(a)]
    va = [a for a in anns if is_val_name(a)]
    if len(tr) != 1 or len(va) != 1 or len(anns) != 2:
        raise ValueError(f"annotation files {sorted(anns)}: expected exactly one training and one validation file")
    return {"prefix": next(iter(prefixes)), "train_images": sorted(train), "val_images": val, "train_annotation": tr[0],
            "val_annotation": va[0], "junk": junk, "docs": sorted(docs)}


def select_v4(names: list[str]) -> dict:
    """The v4 include list: the training images and the training annotation file, with the paper's counts checked."""
    lay = layout(names)
    got = {"train_images": len(lay["train_images"]), "val_images": lay["val_images"]}
    if got != EXPECTED_V4:
        raise ValueError(f"v4 counts {got}, the paper's are {EXPECTED_V4}: review before any fetch")
    members = sorted(lay["train_images"] + [lay["train_annotation"]])
    return {**lay, "members": members}


def select_earlier(names: list[str]) -> str:
    """The one member of an earlier version that is ever requested: its training annotation file."""
    return layout(names, earlier=True)["train_annotation"]


def layout_summary(names: list[str]) -> dict:
    """What a person needs to judge an archive whose names do not follow the layout rule, without any validation image
    name: image members counted per folder, and the names of every other (non-image, non-macOS) member."""
    folders: dict[str, int] = {}
    other = []
    for n in names:
        if n.endswith("/") or JUNK.search(n):
            continue
        if IMAGE.search(n):
            parent = n.rsplit("/", 1)[0] if "/" in n else "."
            folders[parent] = folders.get(parent, 0) + 1
        else:
            other.append(n)
    return {"image_folders": dict(sorted(folders.items())), "other_members": sorted(other)}


def save_first_read(lst: dict, group_dir: Path = GROUP_DIR) -> Path:
    """Record what a central directory held before anything can raise on it (NA-10: one attempt). Never overwrites."""
    folder = group_dir / "_first_reads"
    folder.mkdir(parents=True, exist_ok=True)
    path, k = folder / f"{lst['version']}.json", 1
    while path.exists():
        k += 1
        path = folder / f"{lst['version']}.{k}.json"
    path.write_text(json.dumps({"dataset_id": ENTRY, "version": lst["version"], "ref": lst["url"],
                                "archive_bytes": lst["size"], "archive_members": len(lst["names"]),
                                **layout_summary(lst["names"]), "time": now()}, indent=1) + "\n")
    return path


def registered_ref(version: str, entries: dict | None = None) -> dict:
    """The entry's download ref of `version` (by its registered file name)."""
    from data_engine.registry.ledger import load_entries
    entry = (entries if entries is not None else load_entries())[ENTRY]
    refs = [r for r in entry["source"]["download"] if r.get("filename") == FILENAMES[version]]
    if len(refs) != 1:
        raise SystemExit(f"{ENTRY}: no single download ref named {FILENAMES[version]}")
    return refs[0]


def listing(version: str, fetch=None, size: int | None = None) -> dict:
    """Ledger gate, then the archive's size (one-byte range request) and central directory only: no member data."""
    from data_engine import fetchers
    from data_engine.registry.ledger import assert_download_allowed
    ref = registered_ref(version)
    url = str(ref["ref"])
    assert_download_allowed(ENTRY, url)                  # refuses before the stamp: nothing is requested then
    if fetch is None:
        fetch, size = fetchers.figshare_file_source(url)
    if int(size) != int(ref["bytes"]):
        raise SystemExit(f"{url}: {size} bytes, registered {ref['bytes']}: not reading a different file")
    with zipfile.ZipFile(fetchers._RangeFile(int(size), fetch)) as z:
        infos = z.infolist()
    return _listed(version, url, int(size), infos, fetch)


def _listed(version: str, url: str, size: int, infos, fetch) -> dict:
    if any(i.flag_bits & 1 for i in infos):
        raise SystemExit(f"{url}: encrypted members")
    names = [i.filename for i in infos]
    sizes = {i.filename: i.file_size for i in infos}
    return {"version": version, "url": url, "size": int(size), "names": names, "sizes": sizes, "fetch": fetch}


def fetch_whole(version: str, group_dir: Path = GROUP_DIR) -> tuple[Path, str]:
    """The whole-archive fallback (a host that refuses ranges): ledger gate first, then the budget check, then the whole
    archive into group_dir/_downloads/<registered file name> (data_engine.download's own path for it), its md5 checked
    against the registered value (deleted on a mismatch). Returns (path, md5). Nothing in it is opened here."""
    from data_engine.download import _hash, check_budget, fetch_http
    from data_engine.registry.ledger import assert_download_allowed
    ref = registered_ref(version)
    url = str(ref["ref"])
    assert_download_allowed(ENTRY, url)                  # refuses before the stamp: nothing is requested then
    out = group_dir / "_downloads" / FILENAMES[version]
    if not out.exists():
        check_budget(float(ref["bytes"]) / 1e9)
        fetch_http(url, out)
    md5 = _hash(out, "md5")
    if md5 != ref["md5"]:
        out.unlink()
        raise SystemExit(f"{out.name}: md5 {md5} differs from the registered {ref['md5']}; deleted")
    return out, md5


def listing_local(version: str, path: Path) -> dict:
    """listing() from a local copy of the archive (the --whole fallback): its size must be the registered size, and only
    the central directory is read (member names and sizes, no member data)."""
    ref = registered_ref(version)
    size = Path(path).stat().st_size
    if size != int(ref["bytes"]):
        raise SystemExit(f"{path}: {size} bytes, registered {ref['bytes']}: not reading a different file")
    with zipfile.ZipFile(path) as z:
        infos = z.infolist()
    return _listed(version, str(ref["ref"]), size, infos, None)


def log(line: dict, group_dir: Path = GROUP_DIR) -> None:
    group_dir.mkdir(parents=True, exist_ok=True)
    with open(group_dir / "download_log.jsonl", "a") as f:
        f.write(json.dumps(line) + "\n")


def member_list(lst: dict) -> dict:
    sel = select_v4(lst["names"])
    return {"group": "uaal", "source": lst["url"], "archive_bytes": lst["size"], "archive_members": len(lst["names"]),
            "rule": "<prefix>train2017/* and the training annotation file only; never val2017/ or the validation "
                    "annotation file (counted by name only)",
            "prefix": sel["prefix"], "train_annotation": sel["train_annotation"],
            "counts": {"train:images": len(sel["train_images"]), "train:annotation": 1,
                       "skipped:val_images": sel["val_images"], "skipped:val_annotation": 1, "ignored:junk": sel["junk"],
                       "documents_not_listed": len(sel["docs"])},
            "documents": sel["docs"],
            "member_bytes": sum(lst["sizes"][n] for n in sel["members"]), "n_members": len(sel["members"]),
            "sha256_of_names": names_sha256(sel["members"]), "time": now(), "members": sel["members"]}


def list_v4(whole: bool = False, group_dir: Path = GROUP_DIR, out_path: Path = MEMBERS, fetch=None, size=None) -> dict:
    """--list v4: the include list (uaal_members.json) from the v4 central directory, read by range requests, or with
    whole=True from the local copy that fetch_whole leaves in group_dir/_downloads/ for data_engine.download (which,
    with fetch_config uaal.extract.range_members false, extracts only the listed members and deletes it)."""
    if whole:
        path, md5 = fetch_whole("v4", group_dir)
        lst = listing_local("v4", path)
    else:
        lst = listing("v4", fetch, size)
    save_first_read(lst, group_dir)
    data = member_list(lst)
    data["route"] = "whole_archive_kept_for_data_engine.download" if whole else "range_members"
    out_path.write_text(json.dumps(data, indent=0) + "\n")
    log({"dataset_id": ENTRY, "group": "uaal", "module": MODULE, "event": "member_list", "version": "v4",
         "ref": lst["url"], "route": data["route"], **({"archive_md5": md5} if whole else {}),
         **{k: data[k] for k in ("archive_members", "counts", "member_bytes", "n_members", "sha256_of_names", "prefix",
                                 "train_annotation")}, "time": data["time"]}, group_dir)
    return data


def fetch_earlier(version: str, whole: bool = False, group_dir: Path = GROUP_DIR, fetch=None, size=None) -> dict:
    """Receive the one training annotation member of an earlier version into group_dir/_earlier_versions/<version>/."""
    from data_engine import fetchers
    from data_engine.guard import assert_not_quarantined
    if version not in EARLIER:
        raise SystemExit(f"--earlier takes {EARLIER}, not {version!r}")
    dest = group_dir / "_earlier_versions" / version
    assert_not_quarantined(dest)
    if whole:                                            # ranges refused: the archive whole, listed from the local copy
        out, md5 = fetch_whole(version, group_dir)
        lst = listing_local(version, out)
    else:
        lst = listing(version, fetch, size)
    save_first_read(lst, group_dir)
    try:
        member = select_earlier(lst["names"])
    except ValueError as e:                              # e.g. no train/val partition in that version: a person decides
        review = group_dir / "_earlier_versions" / f"{version}_central_directory.json"   # outside <version>/ (--compare)
        review.parent.mkdir(parents=True, exist_ok=True)
        review.write_text(json.dumps({"dataset_id": ENTRY, "version": version, "ref": lst["url"],
                                      "archive_bytes": lst["size"], "archive_members": len(lst["names"]),
                                      "layout_error": str(e), **layout_summary(lst["names"]), "time": now()},
                                     indent=1) + "\n")
        if whole:                                        # never keep an archive that may hold validation material
            out.unlink()
        log({"dataset_id": ENTRY, "group": group_dir.name, "module": MODULE, "event": "earlier_version_layout_stop",
             "version": version, "ref": lst["url"], "route": "whole" if whole else "range_members",
             "archive_deleted": bool(whole), "review": str(review), "time": now()}, group_dir)
        gone = "; the whole archive was deleted unopened" if whole else ""
        raise SystemExit(f"{ENTRY} {version}: {e}. Nothing else was requested or extracted{gone}; a person reviews "
                         f"{review} and records whether this version defines a split (NA-10) before READY") from e
    line = {"dataset_id": ENTRY, "group": group_dir.name, "module": MODULE, "event": "earlier_version_annotation",
            "version": version, "ref": lst["url"], "member": member, "member_bytes": lst["sizes"][member],
            "archive_members": len(lst["names"]), "dest": str(dest), "time": now()}
    if not whole:
        rec = fetchers.remote_zip_members(lst["url"], [member], dest, dest / ".fetch_state.json", None,
                                          fetch=lst["fetch"], size=lst["size"], workers=1)
        line.update(route="range_members", range_bytes=rec["bytes"], fetched=rec["fetched"] + rec["already"])
    else:
        with zipfile.ZipFile(out) as z:                  # that one member only (CRC-checked by zipfile)
            z.extract(member, dest)
        out.unlink()
        line.update(route="whole", archive_md5=md5, archive_deleted=True)
    if not (dest / member).is_file():
        raise SystemExit(f"{dest / member} missing after the fetch")
    log(line, group_dir)
    return line


def fetch_docs(whole: bool = False, group_dir: Path = GROUP_DIR, fetch=None, size=None) -> dict:
    """--docs: the README / licence members of the v4 archive (layout()['docs']) that are outside the validation folder,
    into group_dir/_docs/v4/ for the member review. Range requests of those members only, after the ledger gate; with
    whole=True they are extracted from the copy that --list v4 --whole left in group_dir/_downloads/ (no request)."""
    from data_engine import fetchers
    from data_engine.guard import assert_not_quarantined
    from data_engine.registry.ledger import assert_download_allowed
    dest = group_dir / "_docs" / "v4"
    assert_not_quarantined(dest)
    path = group_dir / "_downloads" / FILENAMES["v4"]
    if whole:
        assert_download_allowed(ENTRY, str(registered_ref("v4")["ref"]))    # a local read is gated like a request
        if not path.is_file():
            raise SystemExit(f"{path} is missing: --docs --whole reads the copy that --list v4 --whole left")
        lst = listing_local("v4", path)
    else:
        lst = listing("v4", fetch, size)
    try:
        docs = [d for d in layout(lst["names"])["docs"] if not VAL_PATH.search(d)]
    except ValueError as e:
        raise SystemExit(f"{ENTRY} v4: {e}") from e
    line = {"dataset_id": ENTRY, "group": group_dir.name, "module": MODULE, "event": "documents", "version": "v4",
            "ref": lst["url"], "documents": docs, "dest": str(dest), "time": now()}
    if docs and not whole:
        rec = fetchers.remote_zip_members(lst["url"], docs, dest, dest / ".fetch_state.json", None, fetch=lst["fetch"],
                                          size=lst["size"], workers=1)
        line.update(route="range_members", range_bytes=rec["bytes"])
    elif docs:
        with zipfile.ZipFile(path) as z:                 # those members only (CRC-checked by zipfile)
            for d in docs:
                z.extract(d, dest)
        line.update(route="whole_local_copy")
    missing = [d for d in docs if not (dest / d).is_file()]
    if missing:
        raise SystemExit(f"{missing} missing after the fetch")
    log(line, group_dir)
    return line


def training_index(path: Path) -> dict[str, dict]:
    """{image file name (basename): {size: [w, h], classes: sorted category names of its annotations}} of a COCO training
    annotation file; names must be unique. Only this summary is compared across versions (no image is read)."""
    data = json.loads(Path(path).read_text())
    cats = {c["id"]: " ".join(str(c["name"]).lower().split()) for c in data.get("categories") or []}
    by_img: dict = {}
    for an in data.get("annotations") or []:
        by_img.setdefault(an["image_id"], []).append(cats.get(an["category_id"], str(an["category_id"])))
    out: dict[str, dict] = {}
    for im in data["images"]:
        name = Path(im["file_name"]).name
        if name in out:
            raise ValueError(f"{path}: repeated image file name {name!r}")
        out[name] = {"size": [im.get("width"), im.get("height")], "classes": sorted(by_img.get(im["id"], []))}
    return out


def training_ids(path: Path) -> list[str]:
    """Image file names (basenames) of a COCO training annotation file; they must be unique."""
    return sorted(training_index(path))


REVIEW_FRAC = 0.10          # same-name images whose annotated classes differ above this share: the names need review


def compare(current: dict[str, dict], earlier: dict[str, dict[str, dict]]) -> dict:
    """NA-10: the current training images that are not training images of every earlier version. An image counts as a
    training image of an earlier version when that version's training file lists the same file name with the same frame
    size; a same-name image of another size is a different frame and is excluded (renumbered exports reuse names). Among
    the same-name, same-size images, the share whose annotated classes differ is reported; above REVIEW_FRAC the names
    may not identify frames across versions and `review` is set (the entry is not READY until a person has looked)."""
    cur = dict(current)
    per, counts, review = {}, {"current_training_ids": len(cur)}, False
    for v, idx in sorted(earlier.items()):
        missing = sorted(n for n in cur if n not in idx)
        resized = sorted(n for n in cur if n in idx and idx[n]["size"] != cur[n]["size"])
        same = [n for n in cur if n in idx and idx[n]["size"] == cur[n]["size"]]
        changed = sum(idx[n]["classes"] != cur[n]["classes"] for n in same)
        per[v] = missing + resized
        counts.update({f"{v}_training_ids": len(idx), f"not_training_in_{v}": len(missing),
                       f"same_name_other_size_in_{v}": len(resized), f"kept_same_classes_{v}": len(same) - changed,
                       f"kept_other_classes_{v}": changed})
        review |= bool(same) and changed / len(same) > REVIEW_FRAC
    out = sorted(set().union(*per.values())) if per else []
    counts["excluded"] = len(out)
    return {"ids": out, "counts": counts, "review": review}


def compare_files(group_dir: Path = GROUP_DIR, members: Path = MEMBERS, no_split=()) -> dict:
    """--compare. `no_split` (--no-split v1 / v3): an earlier version that a person judged, from the layout stop record
    of --earlier (<v>_central_directory.json), to define no train / validation split; it adds no exclusion (NA-10 applies
    only to versions with an official split), and the output names it with its stop record."""
    lst = json.loads(members.read_text())
    cur = training_index(group_dir / lst["train_annotation"])
    earlier, judged = {}, {}
    for v in EARLIER:
        if v in no_split:
            stop = group_dir / "_earlier_versions" / f"{v}_central_directory.json"
            if not stop.is_file():
                raise SystemExit(f"{v}: --no-split needs that version's layout stop record {stop} (from --earlier {v})")
            judged[v] = f"_earlier_versions/{stop.name}"
            continue
        found = sorted(p for p in (group_dir / "_earlier_versions" / v).rglob("*.json") if not p.name.startswith("."))
        if len(found) != 1:
            raise SystemExit(f"{v}: expected its one training annotation file below _earlier_versions/{v}, found {len(found)}")
        earlier[v] = training_index(found[0])
    res = compare(cur, earlier)
    return {"what": "Current (v4) training images of uaal_clinical_landmarks that are not training images of every earlier "
                    "version with an official split (v1, v3): NA-10 of docs/overhaul_addendum_newdata_2026-12-21.md, applied "
                    "as evaluation-overlap exclusions (they may be validation images of an earlier version). Image file "
                    "names; build_shards.apply_exclusions drops their records. review true: the names may not "
                    "identify frames across versions; a person decides before READY.",
            "source": {"v4": lst["train_annotation"], **{v: f"_earlier_versions/{v}" for v in earlier}},
            "no_split_versions": judged, "time": now(), **res}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--list", choices=["v4"], help="central directory only; writes uaal_members.json")
    g.add_argument("--earlier", choices=list(EARLIER), help="the version's training annotation member only")
    g.add_argument("--compare", action="store_true", help="writes uaal_training_exclude.json")
    g.add_argument("--docs", action="store_true", help="the README / licence members that uaal_members.json names")
    ap.add_argument("--whole", action="store_true",
                    help="with --list v4, --earlier or --docs: whole-archive fallback (only if the host refuses ranges)")
    ap.add_argument("--no-split", action="append", choices=list(EARLIER), default=[],
                    help="with --compare: an earlier version a person judged, from its layout stop record, to define "
                         "no split")
    a = ap.parse_args(argv)
    if a.whole and a.compare:
        ap.error("--whole goes with --list v4, --earlier or --docs")
    if a.no_split and not a.compare:
        ap.error("--no-split goes with --compare")
    if a.list:
        data = list_v4(whole=a.whole)
        print(json.dumps({k: v for k, v in data.items() if k != "members"}))
        return 0
    if a.earlier:
        print(json.dumps(fetch_earlier(a.earlier, whole=a.whole)))
        return 0
    if a.docs:
        print(json.dumps(fetch_docs(whole=a.whole)))
        return 0
    data = compare_files(no_split=tuple(a.no_split))
    EXCLUDE.write_text(json.dumps(data, indent=1) + "\n")
    log({"dataset_id": ENTRY, "group": "uaal", "module": MODULE, "event": "na10_compare", "counts": data["counts"],
         "review": data["review"], "no_split_versions": data["no_split_versions"], "time": data["time"]})
    print(json.dumps({**data["counts"], "review": data["review"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
