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
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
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


def load(path: Path = OUT) -> dict:
    return json.loads(path.read_text())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--drop", choices=sorted(DROP), default="val_and_test",
                    help="earlier partitions whose byte copies leave training (default: validation and test)")
    ap.add_argument("--cd-dir", type=Path,
                    help="saved central directories, <file uuid>.json (read and saved if absent)")
    a = ap.parse_args(argv)
    v9 = listing(ARCHIVE["url"].split("/files/")[1].split("/")[0], ARCHIVE["bytes"], a.cd_dir)
    earlier = [listing(arc["file"], arc["bytes"], a.cd_dir) for arc in EARLIER]
    data, exclude = build(v9, earlier, a.drop)
    OUT.write_text(json.dumps(data, indent=1) + "\n")
    EXCLUDE_OUT.write_text(json.dumps(exclude, indent=1) + "\n")
    print(json.dumps(data["counts"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
