"""Ziehl-Neelsen sputum smear set (Mendeley Data 34gymtj5yc, CC BY 4.0): the training members of version 9's
Raw_Sputum_Microscopy_Dataset.zip that registry entry zn_tb_sputum_bacilli uses (zn_tb_smear_members.json, the
include_from list of fetch_config group zn_tb_smear) and the entry's training_exclude list
(zn_tb_smear_training_exclude.json), built from central directories only: version 9's archive and every earlier archive
of the record, read by HTTP range requests through Mendeley's redirect (fetchers.mendeley_file_source; end records and
central directories, no member data).

  uv run python -m data_engine.fetch_lists.zn_tb_smear_members build [--drop val_and_test|test] [--cd-dir DIR]

--cd-dir: each archive's listing is read from DIR/<file uuid>.json when present, else by range requests and saved there.

Version 9 (central directory read 2026-12-04 and 2026-12-05, 3,096 entries): images/{train,val,test}/sputum_<split>_
<NNNN>.(jpg|png) and labels/{train,val,test}/sputum_<split>_<NNNN>.txt (YOLO, class 0). The archive holds 1,438
label files (train 1,149, val 142, test 147: the record's '1,438 raw microscopy images') but 1,650 images: 212 stems
(train 170, val 25, test 17) have two images, a .jpg and a .png. Every label file and exactly one image of each stem
carry the zip timestamp 2026-05-07 (the version-8 upload); the other image of the 212 stems is dated 2026-04-26, a
leftover of the version 5-7 archives. All 212 leftovers are byte-identical (size and CRC-32) to the current image of
ANOTHER stem, 67 of them filed in another split folder (e.g. images/train/sputum_train_0031.png =
images/test/sputum_test_0126.png), so the files were renamed and re-split between versions. Rule: the image of a stem
is the one whose timestamp equals its label file's; leftovers are never listed.

Earlier versions (EARLIER: every distinct archive of versions 1-7 in the record's public API file lists, read
2026-12-04): every earlier archive has an official split of its own. Versions 1-5 (Hayear.zip of version 1 and of
versions 2-4, Raw_Sputum_Microscopy_Dataset.zip of version 5): 1,338 images, train/val/test 856/214/268; versions 6-7
(Raw_Sputum_Microscopy_Dataset.zip): 1,438 images, 1,149/142/147, assigned differently from version 9. The
processed_cielab.zip archives (version 1: train and val folders only; versions 2-4: train/val/test) hold CIELAB-enhanced
images under the Hayear names, with label files byte-identical to Hayear's, so their split is Hayear's and their images
(never byte-identical to anything else) add no picture. Every image of every earlier raw archive is byte-identical to a
current version-9 image: byte identity accounts for every earlier image, so the match below is exact and no hashed
reference set is needed for it (build raises if a rebuild finds an earlier image without a version-9 copy). All 1,149
version-9 training images are byte-identical to version 6-7 images (918 train, 118 val, 113 test there); 294 were TEST
images of an earlier version (113 in versions 6-7, 216 in versions 1-5) and 530 were validation or test images.

Default: option (a) of the registry's needs_human (2), the user's ruling of 2026-12-06 (docs/compliance.md section 4,
its line of 2026-12-06 approved by the user; the RAM precedent of 2026-11-28: the validation and test images of
independently drawn splits of the same images are a reference set, and matching training items are dropped):
--drop val_and_test excludes every version-9 training pair whose image equals (size and CRC-32) a
validation or test image of any earlier raw archive (530 excluded, 619 listed); --drop test excludes only earlier TEST
images (294 excluded, 855 listed). The excluded stems go to zn_tb_smear_training_exclude.json ('ids' for registry
training_exclude, each with the version, partition and member name of every earlier copy as provenance) and are never
listed, so their bytes are never transferred.

Listed: labels/train/<stem>.txt and its current image for every kept training stem. Never listed: any val or test
member, every leftover image and every excluded training pair. build raises when the counts, names or timestamps differ
from the registration.

The Roboflow project's own split (registry license.needs_human (7) and (8); docs/compliance.md section 4, the addendum of
2026-12-13 that the user approved): 1,200 of the 1,338 images of versions 1-5 are Roboflow export copies of the Roboflow
Universe project 'Detection of Tuberculosis from phone Camera Images' (user achuka), whose own train/valid/test split was
drawn independently of the record's; its valid and test images count as evaluation images of the same set. The user
exported the project after the stamp and mirrored the zip to the user's Hugging Face dataset repo (RF_EXPORT, pinned
revision). Only its end record and central directory are read (export_central_directory: HTTP range requests on HF
storage through fetchers.hf_file_source, after the ledger gate and guard.assert_allowed_hf_repo, the file's size, LFS
sha256 and commit checked first; a request that would reach member data is refused before it is sent): member names,
sizes and CRC-32, nothing else. project_split maps every kept training image to its project copy: by size and CRC-32,
else by the source name Roboflow keeps before '.rf.' (that of the image's version-1 name). An image whose project copy
is in valid or test leaves training: build --project-listing adds it to the training_exclude list (with the export
evidence) and drops it from the member list, so its bytes are never transferred either. The Screenshot_* and frame*
images are not Roboflow copies and stay unless the export names them; the images first added in version 6 (no version-1
copy) stay only if the export's images are byte-identical to the record's Roboflow copies (then one without a byte copy
in the export is not a project image), else they are dropped. A later build without --project-listing re-applies the
committed project split (the 'project_split' block of zn_tb_smear_training_exclude.json).

  uv run python -m data_engine.fetch_lists.zn_tb_smear_members export-cd --save FILE   # read and save the export's listing
  uv run python -m data_engine.fetch_lists.zn_tb_smear_members build --project-listing FILE [--cd-dir DIR]
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import struct
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

DATASET, VERSION = "34gymtj5yc", 9
FILE_URL = "https://data.mendeley.com/public-files/datasets/" + DATASET + "/files/{}/file_downloaded"
ARCHIVE = {"name": "Raw_Sputum_Microscopy_Dataset.zip", "bytes": 565551183,
           "sha256": "b2eeb9113d7bc900289a7c1fb77c9b6a5b1d5ce19f05436a0da8c5639d655e14",
           "url": FILE_URL.format("1ce83ec1-c157-45f1-a32d-b5f6a745d6b1")}
NAME = re.compile(r"^(?P<kind>images|labels)/(?P<split>train|val|test)/(?P<stem>sputum_(?P=split)_\d{4})\."
                  r"(?P<ext>jpg|png|txt)$")
EXPECTED = {"entries": 3096, "labels": {"train": 1149, "val": 142, "test": 147},
            "images": {"train": 1319, "val": 167, "test": 164}, "two_images": {"train": 170, "val": 25, "test": 17}}
_V15 = {"train": 856, "val": 214, "test": 268}
# Every distinct archive of versions 1-7 (public API file lists of versions 1-9, read 2026-12-04; sizes and sha256 from
# there). kind 'raw': the images as captured; 'enhanced': CIELAB-processed copies of the raw archive of the same
# versions.
EARLIER = (
    {"versions": "1", "name": "Hayear.zip", "file": "82231d85-377a-44c6-a6c0-7cb6b03ac96b", "bytes": 395093917,
     "sha256": "6249a3843f582ac406a89e0131d677e0762124a7c336f4afe9ad14e9360d1307", "root": "Hayear/", "kind": "raw",
     "entries": 2687, "images": _V15},
    {"versions": "1", "name": "processed_cielab.zip", "file": "1f051a5a-a8dd-442f-803e-f41c037cf007",
     "bytes": 488404208, "sha256": "ec3e410a4ae0d41cdfa009d5eb263cc298425afd7bee361a74eb87d221d59ac0",
     "root": "processed_cielab/", "kind": "enhanced", "entries": 2149, "images": {"train": 856, "val": 214}},
    {"versions": "2-4", "name": "Hayear.zip", "file": "087e6d37-cfad-4c09-91c4-d3227fea3d43", "bytes": 395093917,
     "sha256": "ef786fa5f9f664c882e6ed69e3ed628c5aeb56402b72ed0f8c7b1ac13de69986", "root": "Hayear/", "kind": "raw",
     "entries": 2687, "images": _V15},
    {"versions": "2-4", "name": "processed_cielab.zip", "file": "2555df6b-049b-41e1-952a-6e499241da06",
     "bytes": 612404114, "sha256": "ff2da1e5ff0a65c389989c7f31274c0147ac5861f5bb4fc0290bde2dc47920bb",
     "root": "processed_cielab/", "kind": "enhanced", "entries": 2687, "images": _V15},
    {"versions": "5", "name": "Raw_Sputum_Microscopy_Dataset.zip", "file": "a95ccb83-5c6b-4ec7-b1fc-7bf7d2c3e6c2",
     "bytes": 394707747, "sha256": "36c1d03545c8f0279068ebc699323f800d8e7599fbe6afbf60af753b58c95c2e", "root": "",
     "kind": "raw", "entries": 2684, "images": _V15},
    {"versions": "6-7", "name": "Raw_Sputum_Microscopy_Dataset.zip", "file": "a68d641a-fc91-43f8-9432-03d6e965d4fe",
     "bytes": 419783696, "sha256": "10bc00ebe285e0b51c41b2fd026e1fc7420ece2adcc5d5273091d643b713037c", "root": "",
     "kind": "raw", "entries": 2884, "images": {"train": 1149, "val": 142, "test": 147}},
)
EARLY_NAME = re.compile(r"^(?P<kind>images|labels)/(?P<split>train|val|test)/(?P<stem>[^/]+)\.(?P<ext>jpg|png|txt)$")
YOLO_CACHE = re.compile(r"^labels/(train|val|test)\.cache$")      # Ultralytics label caches in the Hayear-era archives
DROP = {"val_and_test": ("val", "test"), "test": ("test",)}
OUT = Path(__file__).with_name("zn_tb_smear_members.json")
EXCLUDE_OUT = Path(__file__).with_name("zn_tb_smear_training_exclude.json")
ENTRY = "zn_tb_sputum_bacilli"
# The user's export of the Roboflow project (registry source.download manual ref; license.needs_human (8)), mirrored to
# the user's HF dataset repo: version 1 of the project ('v1i' in Roboflow's export name), COCO format. Pinned by commit,
# size and LFS sha256 (HF API, 2026-12-14).
RF_PROJECT = "https://universe.roboflow.com/achuka/detection-of-tuberculosis-from-phone-camera-images"
RF_EXPORT = {"repo": "jvv7/mmbu-user", "revision": "7e10beb704a33116b979e911d7f59fc9fbb7a846",
             "name": "Detection of Tuberculosis from phone Camera Images.v1i.coco.zip", "bytes": 32034406,
             "sha256": "2bb42dd5e422c32599696217a151b8b9600e0f75e009cda2982c06c53aa671a9",
             "commit_date": "2026-12-14T05:12:08Z", "project": RF_PROJECT, "project_version": 1, "format": "coco"}
RF_SPLITS = ("train", "valid", "test")
RF_IMAGE = re.compile(r"^(?P<split>train|valid|test)/(?P<source>[^/]+?)\.rf\.(?P<hash>[0-9a-f]{32})\.(?:jpg|jpeg|png)$")
RF_OTHER = re.compile(r"^(?:(?:train|valid|test)/_annotations\.coco\.json|README\.dataset\.txt|README\.roboflow\.txt)$")
RF_SOURCE_V1 = re.compile(r"^(?P<source>[^/]+?)\.rf\.[0-9a-f]{32}\.(?:jpg|jpeg|png)$")   # version 1-5 Roboflow copy names
EOCD = struct.Struct("<4s4H2LH")                     # zip end of central directory record (22 bytes, no comment)
MAX_AMBIGUOUS = 5                                    # more ambiguous mappings than this stop the build (a person decides)


class ListError(ValueError):
    """The central directories differ from the registration."""


def central_directory(url: str = ARCHIVE["url"], size: int = ARCHIVE["bytes"]) -> list[dict]:
    """Members of one archive of the record (range requests that follow Mendeley's redirect into its public-files
    bucket, no other)."""
    from data_engine.fetchers import _RangeFile, mendeley_file_source
    fetch, total = mendeley_file_source(url)
    if total != size:
        raise ListError(f"{url}: {total} bytes, expected {size}")
    with zipfile.ZipFile(_RangeFile(size, fetch)) as z:
        return [{"name": i.filename, "size": i.file_size, "crc": f"{i.CRC:08x}",
                 "date": "%04d-%02d-%02d" % i.date_time[:3]} for i in z.infolist()]


def listing(file_id: str, size: int, cd_dir: Path | None = None) -> list[dict]:
    """The central directory of record file `file_id`: from cd_dir/<file_id>.json when saved there, else read by range
    requests (and saved when cd_dir is given). Dates are kept to the day."""
    saved = cd_dir / f"{file_id}.json" if cd_dir else None
    if saved and saved.exists():
        members = json.loads(saved.read_text())["members"]
    else:
        url = FILE_URL.format(file_id)
        members = central_directory(url, size)
        if saved:
            saved.parent.mkdir(parents=True, exist_ok=True)
            saved.write_text(json.dumps({"url": url, "file": file_id, "bytes": size,
                                         "read": dt.date.today().isoformat(), "members": members}, indent=0))
    return [{"name": m["name"], "size": int(m["size"]), "crc": m["crc"], "date": m["date"][:10]} for m in members]


def export_central_directory(export: dict = RF_EXPORT, source=None, entries: dict | None = None,
                             ledger: dict | None = None) -> dict:
    """The member names, sizes and CRC-32 of the user's export of the Roboflow project, from its end record and central
    directory only. Gates first: the entry's name is not excluded, its ledger row is approved with unchanged terms, and
    the HF repo passes guard.assert_allowed_hf_repo. source(repo, name, revision) -> (fetch, size, meta) defaults to
    fetchers.hf_file_source with HF_TOKEN (sent only to huggingface.co); its size, LFS sha256 and commit must equal
    `export` before any byte is read. The first request is the file's last 22 bytes (the end record, no comment
    allowed); after it, every request must lie inside [central directory start, end of file): any other request is
    refused before it is sent, so no member data (no image, no annotation file) is ever read. Returns the listing with
    the requests made."""
    from data_engine.fetchers import _RangeFile, hf_file_source, hf_token
    from data_engine.guard import assert_allowed_hf_repo, assert_dataset_not_excluded
    from data_engine.registry.ledger import assert_dataset_approved, load_entries, load_ledger
    entries = load_entries() if entries is None else entries
    ledger = load_ledger() if ledger is None else ledger
    assert_dataset_not_excluded(entries[ENTRY]["name"])
    assert_dataset_approved(ENTRY, ledger, entries)
    assert_allowed_hf_repo(export["repo"], purpose="train")
    if source is None:
        def source(repo, name, revision):
            return hf_file_source(repo, name, revision, token=hf_token())
    fetch, size, meta = source(export["repo"], export["name"], export["revision"])
    if size != export["bytes"] or meta.get("sha256") != export["sha256"] or \
            meta.get("commit") not in (None, export["revision"]):
        raise ListError(f"{export['name']} @ {export['revision'][:12]}: {size} bytes, sha256 {meta.get('sha256')}, "
                        f"commit {meta.get('commit')}; pinned {export['bytes']} / {export['sha256']}: not read")
    reads: list[list[int]] = []
    floor = [size - EOCD.size]

    def guarded(start: int, end: int) -> bytes:
        if not floor[0] <= start <= end < size:
            raise ListError(f"{export['name']}: refused a read of bytes {start}-{end}, outside the end record and "
                            f"central directory [{floor[0]}, {size}): member data is never read")
        reads.append([start, end])
        return fetch(start, end)

    sig, disk, cd_disk, n_here, n_all, cd_bytes, cd_start, comment = EOCD.unpack(guarded(size - EOCD.size, size - 1))
    if sig != b"PK\x05\x06" or comment or disk or cd_disk or n_here != n_all or n_all == 0xFFFF or \
            0xFFFFFFFF in (cd_bytes, cd_start) or cd_start + cd_bytes != size - EOCD.size or cd_bytes < 20:
        raise ListError(f"{export['name']}: the last 22 bytes are not a plain end record directly after the central "
                        "directory (archive comment, zip64 or a gap): not read further")
    floor[0] = cd_start
    with zipfile.ZipFile(_RangeFile(size, guarded)) as z:
        infos = z.infolist()
    if len(infos) != n_all:
        raise ListError(f"{export['name']}: {len(infos)} central-directory entries, the end record says {n_all}")
    return {"export": dict(export), "resolved": {"bytes": size, "sha256": meta.get("sha256"),
                                                 "commit": meta.get("commit")},
            "central_directory": {"offset": cd_start, "bytes": cd_bytes, "entries": n_all},
            "reads": reads, "bytes_read": sum(e - s + 1 for s, e in reads),
            "members": [{"name": i.filename, "size": i.file_size, "crc": f"{i.CRC:08x}"} for i in infos]}


def _stem(name: str) -> str:
    return name.rsplit("/", 1)[-1].rsplit(".", 1)[0]


def select(members: list[dict]) -> dict:
    """Version 9: every training pair (the current image of each training stem and its label file), the leftovers, the
    current images of all three splits and where the leftovers' byte copies lie."""
    if len(members) != EXPECTED["entries"]:
        raise ListError(f"{len(members)} central-directory entries, expected {EXPECTED['entries']}")
    labels, images = {}, {}
    for m in members:
        if m["name"].endswith("/"):
            continue
        g = NAME.match(m["name"])
        if not g or (g["kind"] == "labels") != (g["ext"] == "txt"):
            raise ListError(f"unexpected member {m['name']!r}")
        key = (g["split"], g["stem"])
        if g["kind"] == "labels":
            labels[key] = m
        else:
            images.setdefault(key, []).append(m)
    for kind, got in (("labels", Counter(s for s, _ in labels)),
                      ("images", Counter(s for (s, _), v in images.items() for _ in v)),
                      ("two_images", Counter(s for (s, _), v in images.items() if len(v) == 2))):
        if dict(got) != EXPECTED[kind]:
            raise ListError(f"{kind} per split {dict(got)}, expected {EXPECTED[kind]}")
    if set(images) != set(labels):
        raise ListError("an image without a label file or a label file without an image")
    pairs, leftovers, current = [], [], {}
    for key in sorted(labels):
        cur = [m for m in images[key] if m["date"] == labels[key]["date"]]
        if len(cur) != 1:
            raise ListError(f"{key}: {len(cur)} images share the label file's timestamp")
        current[cur[0]["name"]] = cur[0]
        leftovers += [m for m in images[key] if m is not cur[0]]
        if key[0] == "train":
            pairs.append({"image": cur[0]["name"], "label": labels[key]["name"], "image_bytes": cur[0]["size"],
                          "image_crc32": cur[0]["crc"], "label_bytes": labels[key]["size"],
                          "label_crc32": labels[key]["crc"]})
    by_key = {(m["size"], m["crc"]): n for n, m in current.items()}
    if len(by_key) != len(current):
        raise ListError("two current images are byte-identical")
    copies = {m["name"]: by_key.get((m["size"], m["crc"])) for m in leftovers}
    return {"pairs": pairs, "leftovers": sorted(copies), "current": current, "leftover_copies": {
        "byte_identical_to_a_current_image": sum(c is not None for c in copies.values()),
        "of_another_stem": sum(c is not None and _stem(c) != _stem(n) for n, c in copies.items()),
        "in_another_split_folder": sum(c is not None and c.split("/")[1] != n.split("/")[1]
                                       for n, c in copies.items())}}


def earlier_images(members: list[dict], arc: dict) -> dict:
    """{"images": {name below the archive root: {split, size, crc}}, "labels": {name: (size, crc)}} of one earlier
    archive; raises when its entries, layout or per-split image counts differ from EARLIER."""
    tag = f"v{arc['versions']} {arc['name']}"
    if len(members) != arc["entries"]:
        raise ListError(f"{tag}: {len(members)} entries, expected {arc['entries']}")
    images, labels = {}, {}
    for m in members:
        if m["name"].endswith("/"):
            continue
        if not m["name"].startswith(arc["root"]):
            raise ListError(f"{tag}: member {m['name']!r} outside {arc['root']!r}")
        rel = m["name"][len(arc["root"]):]
        if YOLO_CACHE.match(rel):
            continue
        g = EARLY_NAME.match(rel)
        if not g or (g["kind"] == "labels") != (g["ext"] == "txt"):
            raise ListError(f"{tag}: unexpected member {m['name']!r}")
        if g["kind"] == "labels":
            labels[rel] = (m["size"], m["crc"])
        else:
            images[rel] = {"split": g["split"], "size": m["size"], "crc": m["crc"]}
    got = dict(Counter(v["split"] for v in images.values()))
    if got != arc["images"]:
        raise ListError(f"{tag}: images per split {got}, expected {arc['images']}")
    if sorted(n.split("/", 1)[1].rsplit(".", 1)[0] for n in images) != \
            sorted(n.split("/", 1)[1].rsplit(".", 1)[0] for n in labels):
        raise ListError(f"{tag}: images and label files do not pair up")
    return {"images": images, "labels": labels}


def cross_version(v9: dict, earlier: list[tuple[dict, dict]], drop: str = "val_and_test") -> dict:
    """The version-9 training pairs whose image equals (size and CRC-32) an image of an earlier raw archive's DROP[drop]
    partitions, with provenance, and the checks that make the byte match complete: every image of every earlier raw
    archive equals a current version-9 image, and every enhanced archive carries its raw archive's names, splits and
    label files."""
    current_keys = {(m["size"], m["crc"]) for m in v9["current"].values()}
    copies, raw, archives = defaultdict(list), {}, []
    for arc, lst in earlier:
        tag = f"v{arc['versions']} {arc['name']}"
        info = {k: arc[k] for k in ("versions", "name", "file", "bytes", "sha256", "kind", "entries", "images")}
        keys = {(v["size"], v["crc"]) for v in lst["images"].values()}
        if arc["kind"] == "raw":
            missing = sorted(n for n, v in lst["images"].items() if (v["size"], v["crc"]) not in current_keys)
            if missing:
                raise ListError(f"{tag}: {len(missing)} image(s) equal no current version-9 image (e.g. "
                                f"{missing[:3]}): byte identity does not account for every earlier image, so the "
                                "earlier validation and test images must be hashed as a reference set "
                                "(TEST_SPLIT_SETS) before this list is used")
            if len(keys) != len(lst["images"]):
                raise ListError(f"{tag}: two images are byte-identical")
            for n, v in sorted(lst["images"].items()):
                copies[(v["size"], v["crc"])].append({"versions": arc["versions"], "partition": v["split"],
                                                       "member": arc["root"] + n})
            raw[arc["versions"]] = (arc, lst)
            info["byte_identical_to_a_current_v9_image"] = len(lst["images"])
        else:
            if arc["versions"] not in raw:
                raise ListError(f"{tag}: no raw archive of the same versions before it in EARLIER")
            base_arc, base = raw[arc["versions"]]
            if any(n not in base["images"] or base["images"][n]["split"] != v["split"]
                   for n, v in lst["images"].items()):
                raise ListError(f"{tag}: an image name or split differs from {base_arc['name']}'s")
            if any(base["labels"].get(n) != k for n, k in lst["labels"].items()):
                raise ListError(f"{tag}: a label file differs from {base_arc['name']}'s")
            info["names_splits_and_label_files_of"] = f"v{arc['versions']} {base_arc['name']}"
            info["byte_identical_to_a_current_v9_image"] = len(keys & current_keys)
        archives.append(info)
    excluded, by_67 = {}, Counter()
    n_eval = n_test = test_67 = test_15 = 0
    for p in v9["pairs"]:
        found = copies.get((p["image_bytes"], p["image_crc32"]), [])
        parts = {c["partition"] for c in found}
        by_67.update(c["partition"] for c in found if c["versions"] == "6-7")
        n_eval += bool(parts & {"val", "test"})
        n_test += "test" in parts
        test_67 += any(c["partition"] == "test" and c["versions"] == "6-7" for c in found)
        test_15 += any(c["partition"] == "test" and c["versions"] != "6-7" for c in found)
        if parts & set(DROP[drop]):
            excluded[_stem(p["label"])] = {
                "image": p["image"], "image_bytes": p["image_bytes"], "image_crc32": p["image_crc32"],
                "earlier": [f"v{c['versions']} {c['partition']} {c['member']}" for c in found]}
    n = len(v9["pairs"])
    return {"archives": archives, "excluded": dict(sorted(excluded.items())), "counts": {
        "v9_train_pairs": n, "earlier_val_or_test": n_eval, "earlier_test": n_test,
        "earlier_test_in_versions_6_7": test_67, "earlier_test_in_versions_1_5": test_15,
        "v9_train_by_versions_6_7_partition": {s: by_67[s] for s in ("train", "val", "test")},
        "without_an_earlier_copy": sum(not copies.get((p["image_bytes"], p["image_crc32"])) for p in v9["pairs"]),
        "train_pairs_if_val_and_test_dropped": n - n_eval, "train_pairs_if_only_test_dropped": n - n_test}}


def build(v9_members: list[dict], earlier_members: list[list[dict]], drop: str = "val_and_test") -> tuple[dict, dict]:
    """(member list JSON, training_exclude JSON) from version 9's central directory and those of EARLIER (same
    order)."""
    if len(earlier_members) != len(EARLIER):
        raise ListError(f"{len(earlier_members)} earlier listings, expected {len(EARLIER)}")
    v9 = select(v9_members)
    xv = cross_version(v9, [(arc, earlier_images(m, arc)) for arc, m in zip(EARLIER, earlier_members)], drop)
    kept = [p for p in v9["pairs"] if _stem(p["label"]) not in xv["excluded"]]
    members_out = sorted([p["image"] for p in kept] + [p["label"] for p in kept])
    parts = " or ".join(DROP[drop])
    record = f"https://data.mendeley.com/datasets/{DATASET}/{VERSION}"
    counts = {**xv["counts"], "drop": drop, "excluded": len(xv["excluded"]), "train_pairs": len(kept),
              "empty_label_files": sum(p["label_bytes"] == 0 for p in kept),
              "leftover_images_never_listed": len(v9["leftovers"]),
              **{f"leftovers_{k}": v for k, v in v9["leftover_copies"].items()},
              "train_image_formats": dict(sorted(Counter(p["image"].rsplit(".", 1)[1] for p in kept).items()))}
    listing_json = {
        "record": record, "archive": ARCHIVE,
        "rule": "per stem, the image whose zip timestamp equals its label file's; training stems only; minus every "
                f"training pair whose image equals (size and CRC-32) a {parts} image of an earlier version's archive",
        "counts": counts, "earlier_archives": xv["archives"], "training_exclude": EXCLUDE_OUT.name, "pairs": kept,
        "leftovers": v9["leftovers"], "sha256_of_names": hashlib.sha256("\n".join(members_out).encode()).hexdigest(),
        "members": members_out}
    exclude_json = {
        "entry": "zn_tb_sputum_bacilli", "record": record, "drop": drop,
        "rule": f"version-9 training stems whose image equals (size and CRC-32 in the central directories) a {parts} "
                "image of an earlier version's archive (docs/compliance.md section 4, the RAM precedent of "
                "2026-11-28); never listed for extraction, and dropped at shard build (registry training_exclude)",
        "counts": {"ids": len(xv["excluded"]), **xv["counts"]}, "ids": list(xv["excluded"]),
        "provenance": xv["excluded"]}
    return listing_json, exclude_json


def export_images(members: list[dict]) -> dict:
    """{"images": {name: {split, size, crc, source}}, "other": [names]} of the export's listing; raises on a member
    outside the Roboflow COCO export layout (<split>/<source>.rf.<hash>.<ext>, <split>/_annotations.coco.json and the two
    README files; folder entries are skipped). Nothing but names, sizes and CRC-32 is used."""
    images, other = {}, []
    for m in members:
        n = m["name"]
        if n.endswith("/"):
            continue
        g = RF_IMAGE.match(n)
        if g:
            images[n] = {"split": g["split"], "size": int(m["size"]), "crc": m["crc"], "source": g["source"]}
        elif RF_OTHER.match(n):
            other.append(n)
        else:
            raise ListError(f"export member {n!r} is outside the Roboflow COCO export layout")
    return {"images": images, "other": sorted(other)}


def _rf_source(base: str | None) -> str | None:
    """The source name Roboflow keeps before '.rf.' in a version 1-5 name ('tuberculosis-phone-0531_jpg'), else None."""
    g = RF_SOURCE_V1.match(base or "")
    return g["source"] if g else None


def _upload_source(base: str) -> str:
    """The source name a Roboflow export would carry for an upload named `base` ('Screenshot_11.png' ->
    'Screenshot_11_png')."""
    return re.sub(r"\.(jpe?g|png)$", lambda g: "_" + g.group(1), base, flags=re.I)


def project_split(pairs: list[dict], v1: dict, members: list[dict], listing_sha256: str | None = None,
                  export: dict = RF_EXPORT, max_ambiguous: int = MAX_AMBIGUOUS) -> tuple[dict, dict]:
    """(block, provenance): the Roboflow project's own split applied to the kept training pairs (registry
    license.needs_human (8); docs/compliance.md section 4, addendum of 2026-12-13). v1 = earlier_images() of version 1's
    raw archive (each kept image's version-1 name, by size and CRC-32); members = the export's listing.
    Per kept image, its project copy: the export image with the same size and CRC-32, else the one whose source name
    (before '.rf.') equals that of the image's version-1 name (a Screenshot_* or frame* upload counts as named only if
    the export carries its upload name). Decision: project copy in valid or test -> excluded; in train -> kept. No
    project copy: a Roboflow copy (version-1 name with '.rf.') is excluded, because the export does not place it and
    the addendum's rule without an export applies to it; a Screenshot_* or frame* image stays (option (a)); an image
    first added in version 6 (no version-1 copy) stays only if the export's images are byte-identical to the record's
    Roboflow copies (then it is not a project image), else it is excluded. More than one candidate copy, or copies in
    different splits, is ambiguous: excluded, and more than max_ambiguous such images raise (a person decides)."""
    ex = export_images(members)
    imgs = ex["images"]
    by_bytes, by_source = defaultdict(list), defaultdict(list)
    for n, v in imgs.items():
        by_bytes[(v["size"], v["crc"])].append(n)
        by_source[v["source"]].append(n)
    v1_by_bytes = defaultdict(list)
    for rel, v in v1["images"].items():
        v1_by_bytes[(v["size"], v["crc"])].append(rel)
    # Are the export's images byte copies of the record's Roboflow copies? (decides the version-6 additions)
    rf_v1 = {rel: v for rel, v in v1["images"].items() if _rf_source(rel.rsplit("/", 1)[-1])}
    named = {rel: by_source[_rf_source(rel.rsplit("/", 1)[-1])] for rel in rf_v1
             if by_source.get(_rf_source(rel.rsplit("/", 1)[-1]))}
    same = [rel for rel, hits in named.items()
            if any((imgs[n]["size"], imgs[n]["crc"]) == (rf_v1[rel]["size"], rf_v1[rel]["crc"]) for n in hits)]
    any_byte_copy = sum(bool(by_bytes.get((v["size"], v["crc"]))) for v in rf_v1.values())
    byte_identical = bool(named) and len(same) == len(named)
    tag = f"{export['repo']}@{export['revision'][:12]}:{export['name']}"
    prov, decisions, ambiguous = {}, Counter(), []
    by_kind = defaultdict(Counter)
    for p in pairs:
        stem = _stem(p["label"])
        key = (int(p["image_bytes"]), p["image_crc32"])
        v1_names = v1_by_bytes.get(key, [])
        if len(v1_names) > 1:
            raise ListError(f"{stem}: {len(v1_names)} version-1 images share its size and CRC-32")
        base = v1_names[0].rsplit("/", 1)[-1] if v1_names else None
        if base is None:
            kind = "version6_addition"
        elif _rf_source(base):
            kind = "roboflow_copy"
        elif base.startswith(("Screenshot", "frame")):
            kind = "screenshot" if base.startswith("Screenshot") else "frame"
        else:
            raise ListError(f"{stem}: version-1 name {base!r} is neither a Roboflow copy nor Screenshot_* / frame*")
        hits, how = by_bytes.get(key, []), "size_and_crc32"
        if not hits and base is not None:
            hits, how = by_source.get(_rf_source(base) or _upload_source(base), []), "source_name"
        splits = sorted({imgs[n]["split"] for n in hits})
        row = {"image": p["image"], "image_bytes": key[0], "image_crc32": key[1],
               "record_v1": f"v1 {v1['images'][v1_names[0]]['split']} {EARLIER[0]['root']}{v1_names[0]}"
               if v1_names else None, "kind": kind}
        if len(hits) > 1:
            ambiguous.append(stem)
            row.update(decision="excluded", reason="ambiguous_project_copy", match=how,
                       project_copies=[f"{n} ({imgs[n]['size']} bytes, crc32 {imgs[n]['crc']})" for n in hits])
        elif hits:
            n = hits[0]
            row.update(match=how, project_copy=n, project_copy_bytes=imgs[n]["size"], project_copy_crc32=imgs[n]["crc"],
                       project_split=splits[0])
            if splits[0] in ("valid", "test"):
                row.update(decision="excluded", reason=f"project_{splits[0]}")
            else:
                row.update(decision="kept", reason="project_train")
        elif kind == "roboflow_copy":
            row.update(decision="excluded", reason="roboflow_copy_not_in_export", match=None,
                       note="the export has no image of this source name and none with its bytes, so it does not "
                            "place this Roboflow copy; the addendum's rule without an export applies to it")
        elif kind == "version6_addition" and not byte_identical:
            row.update(decision="excluded", reason="version6_addition_unverified", match=None,
                       note="no version-1 name and no byte copy in the export; the export's images are not byte "
                            "copies of the record's Roboflow copies, so whether it is a project image cannot be told")
        else:
            row.update(decision="kept", reason="not_a_project_image", match=None)
        if row["decision"] == "excluded":
            prov[stem] = {**row, "export": tag}
        decisions[row["reason"]] += 1
        by_kind[kind][row["reason"]] += 1
    if len(ambiguous) > max_ambiguous:
        raise ListError(f"{len(ambiguous)} kept images have an ambiguous project copy (e.g. {ambiguous[:3]}), more "
                        f"than {max_ambiguous}: a person decides")
    per_split = Counter(v["split"] for v in imgs.values())
    v1_x = Counter((v["split"], imgs[hits[0]]["split"] if len(hits) == 1 else ("none" if not hits else "several"))
                   for rel, v in rf_v1.items()
                   for hits in [by_source.get(_rf_source(rel.rsplit("/", 1)[-1]), [])])
    block = {
        "rule": "docs/compliance.md section 4, the addendum of 2026-12-13 (user approval; registry license.needs_human "
                "(8)): every kept training image whose copy in the Roboflow project 'Detection of Tuberculosis from "
                "phone Camera Images' (user achuka) is in the project's valid or test split is excluded by stem. The "
                "project copy is found by size and CRC-32, else by the source name before '.rf.' of the image's "
                "version-1 name, in the central directory of the user's export (names, sizes and CRC-32 only). A "
                "Roboflow copy that the export does not place falls under the addendum's rule without an export "
                "(excluded); Screenshot_* and frame* images stay unless the export names them; the images first "
                "added in version 6 stay only if the export's images are byte copies of the record's Roboflow copies",
        "export": {**{k: export[k] for k in ("repo", "revision", "name", "bytes", "sha256", "commit_date", "project",
                                             "project_version", "format")},
                   "listing_sha256": listing_sha256, "read": "central directory only (names, sizes, CRC-32)"},
        "export_layout": {
            "images_per_split": {s: per_split.get(s, 0) for s in RF_SPLITS}, "images": len(imgs),
            "other_members": ex["other"], "distinct_source_names": len(by_source),
            "max_images_per_source_name": max((len(v) for v in by_source.values()), default=0),
            "source_name_kinds": dict(Counter(re.sub(r"\d+", "<n>", s) for s in by_source))},
        "record_roboflow_copies_vs_export": {
            "record_v1_roboflow_copies": len(rf_v1), "named_in_export": len(named),
            "not_named_in_export": len(rf_v1) - len(named), "byte_identical_to_the_named_copy": len(same),
            "with_a_byte_copy_anywhere_in_export": any_byte_copy, "export_images_byte_identical": byte_identical,
            "record_v1_split_x_project_split": {f"{a}->{b}": c for (a, b), c in sorted(v1_x.items())}},
        "counts": {"kept_pairs_before": len(pairs), "excluded": len(prov), "kept_after": len(pairs) - len(prov),
                   "by_reason": dict(sorted(decisions.items())),
                   "by_kind": {k: dict(sorted(v.items())) for k, v in sorted(by_kind.items())},
                   "ambiguous": len(ambiguous)},
        "ids": sorted(prov)}
    return block, dict(sorted(prov.items()))


def apply_project_split(listing_json: dict, exclude_json: dict, block: dict, provenance: dict) -> tuple[dict, dict]:
    """The member list and training_exclude JSON of build() with the project split on top: every stem of block['ids']
    leaves the listing (pairs and members, so its bytes are never transferred) and joins the exclude ids with its
    provenance; the cross-version ids and their provenance are unchanged. Raises when a stem is not a kept pair of
    `listing_json` or its image differs from the provenance (e.g. a rebuild with another --drop)."""
    ids = list(block["ids"])
    pairs = {_stem(p["label"]): p for p in listing_json["pairs"]}
    if set(ids) != set(provenance) or len(set(ids)) != len(ids):
        raise ListError("project_split ids and provenance differ")
    stray = sorted(set(ids) - set(pairs))
    if stray or set(ids) & set(exclude_json["ids"]):
        raise ListError(f"project_split names stems that are not kept training pairs here (e.g. {stray[:3]})")
    for s in ids:
        p, v = pairs[s], provenance[s]
        if (p["image"], int(p["image_bytes"]), p["image_crc32"]) != (v["image"], int(v["image_bytes"]), v["image_crc32"]):
            raise ListError(f"{s}: the kept pair's image differs from the project_split provenance")
    kept = [p for p in listing_json["pairs"] if _stem(p["label"]) not in set(ids)]
    members_out = sorted([p["image"] for p in kept] + [p["label"] for p in kept])
    counts = {**listing_json["counts"], "train_pairs_before_project_split": len(listing_json["pairs"]),
              "project_split_excluded": len(ids), "train_pairs": len(kept),
              "empty_label_files": sum(p["label_bytes"] == 0 for p in kept),
              "train_image_formats": dict(sorted(Counter(p["image"].rsplit(".", 1)[1] for p in kept).items()))}
    listing = {**listing_json,
               "rule": listing_json["rule"] + "; minus every training pair that the Roboflow project's own split "
                       "excludes (zn_tb_smear_training_exclude.json project_split)",
               "counts": counts, "pairs": kept,
               "sha256_of_names": hashlib.sha256("\n".join(members_out).encode()).hexdigest(), "members": members_out}
    all_ids = sorted(set(exclude_json["ids"]) | set(ids))
    exclude = {**exclude_json,
               "rule": exclude_json["rule"] + "; plus project_split: every kept training stem whose copy in the "
                       "Roboflow project is in the project's valid or test split, or whose project copy cannot be "
                       "established (docs/compliance.md section 4, addendum of 2026-12-13)",
               "counts": {**exclude_json["counts"], "ids": len(all_ids), "cross_version_ids": len(exclude_json["ids"]),
                          "project_split_ids": len(ids)},
               "ids": all_ids, "provenance": dict(sorted({**exclude_json["provenance"], **provenance}.items())),
               "project_split": block}
    return listing, exclude


def load(path: Path = OUT) -> dict:
    return json.loads(path.read_text())


def save_export_listing(cd: dict, path: Path) -> str:
    """Write the export's listing (export_central_directory: member names, sizes and CRC-32, with the pinned source and
    the requests made) to `path`; returns the sha256 of the written file."""
    data = {"export": cd["export"], "resolved": cd["resolved"], "central_directory": cd["central_directory"],
            "reads": cd["reads"], "bytes_read": cd["bytes_read"],
            "read": dt.datetime.now().astimezone().isoformat(timespec="seconds"), "members": cd["members"]}
    text = json.dumps(data, indent=0) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(text)
    tmp.replace(path)
    return hashlib.sha256(text.encode()).hexdigest()


def load_export_listing(path: Path, export: dict = RF_EXPORT) -> tuple[list[dict], str]:
    """(members, sha256 of the file) of a listing saved by save_export_listing; it must name the pinned export."""
    raw = path.read_bytes()
    data = json.loads(raw)
    pinned = {k: export[k] for k in ("repo", "revision", "name", "bytes", "sha256")}
    if {k: data["export"].get(k) for k in pinned} != pinned or data["resolved"]["sha256"] != export["sha256"]:
        raise ListError(f"{path}: not the listing of the pinned export {export['name']} @ {export['revision'][:12]}")
    if any(set(m) != {"name", "size", "crc"} for m in data["members"]):
        raise ListError(f"{path}: a member carries more than its name, size and CRC-32")
    return data["members"], hashlib.sha256(raw).hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "export-cd"])
    ap.add_argument("--drop", choices=sorted(DROP), default="val_and_test",
                    help="earlier partitions whose byte copies leave training (default: validation and test)")
    ap.add_argument("--cd-dir", type=Path,
                    help="saved central directories, <file uuid>.json (read and saved if absent)")
    ap.add_argument("--save", type=Path, help="export-cd: where to write the export's listing (names, sizes, CRC-32)")
    ap.add_argument("--project-listing", type=Path,
                    help="build: the export's listing (export-cd --save); applies the Roboflow project's split. "
                         "Without it, build re-applies the committed project split")
    a = ap.parse_args(argv)
    if a.cmd == "export-cd":
        if not a.save:
            ap.error("export-cd needs --save FILE")
        cd = export_central_directory()
        sha = save_export_listing(cd, a.save)
        n = Counter(m["name"].split("/", 1)[0] if "/" in m["name"] else "(root)" for m in cd["members"])
        print(json.dumps({"saved": str(a.save), "sha256": sha, "entries": len(cd["members"]),
                          "central_directory": cd["central_directory"], "reads": cd["reads"],
                          "bytes_read": cd["bytes_read"], "entries_by_top_folder": dict(sorted(n.items()))}))
        return 0
    v9 = listing(ARCHIVE["url"].split("/files/")[1].split("/")[0], ARCHIVE["bytes"], a.cd_dir)
    earlier = [listing(arc["file"], arc["bytes"], a.cd_dir) for arc in EARLIER]
    data, exclude = build(v9, earlier, a.drop)
    if a.project_listing:
        members, sha = load_export_listing(a.project_listing)
        v1 = earlier_images(earlier[0], EARLIER[0])
        block, prov = project_split(data["pairs"], v1, members, listing_sha256=sha)
        data, exclude = apply_project_split(data, exclude, block, prov)
    elif EXCLUDE_OUT.exists() and "project_split" in (old := json.loads(EXCLUDE_OUT.read_text())):
        block = old["project_split"]
        data, exclude = apply_project_split(data, exclude, block, {s: old["provenance"][s] for s in block["ids"]})
    OUT.write_text(json.dumps(data, indent=1) + "\n")
    EXCLUDE_OUT.write_text(json.dumps(exclude, indent=1) + "\n")
    print(json.dumps(data["counts"]))
    if "project_split" in exclude:
        print(json.dumps(exclude["project_split"]["counts"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
