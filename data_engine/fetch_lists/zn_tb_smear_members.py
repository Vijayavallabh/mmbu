"""Ziehl-Neelsen sputum smear set (Mendeley Data 34gymtj5yc, version 9, CC BY 4.0): the training members of
Raw_Sputum_Microscopy_Dataset.zip that registry entry zn_tb_sputum_bacilli uses (zn_tb_smear_members.json, next to this
module), built from the zip's central directory only (HTTP range requests; no member data).

  uv run python -m data_engine.fetch_lists.zn_tb_smear_members build [--central-directory saved.json]

Layout (central directory read 2026-12-04, 3,096 entries): images/{train,val,test}/sputum_<split>_<NNNN>.(jpg|png) and
labels/{train,val,test}/sputum_<split>_<NNNN>.txt (YOLO, class 0). The archive holds 1,438 label files (train 1,149, val
142, test 147: the record's '1,438 raw microscopy images') but 1,650 images: 212 stems (train 170, val 25, test 17) have
two images, a .jpg and a .png. Every label file and exactly one image of each stem carry the zip timestamp 2026-05-07
(the version-8 upload); the other image of the 212 stems is dated 2026-04-26, a leftover of the version 5-7 archive,
and 106 of those leftovers are byte-identical (size and CRC-32) to an image filed under another name, some in another
split (e.g. images/train/sputum_train_0031.png = images/test/sputum_test_0126.png). Rule: the image of a stem is the
one whose timestamp equals its label file's; leftovers are never listed.

Listed: labels/train/<stem>.txt and its current image for every training stem (1,149 pairs). Never listed: any val or
test member and every leftover image. build raises when the counts, names or timestamps differ from the registration.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.parse
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

DATASET, VERSION = "34gymtj5yc", 9
ARCHIVE = {"name": "Raw_Sputum_Microscopy_Dataset.zip", "bytes": 565551183,
           "sha256": "b2eeb9113d7bc900289a7c1fb77c9b6a5b1d5ce19f05436a0da8c5639d655e14",
           "url": "https://data.mendeley.com/public-files/datasets/34gymtj5yc/files/"
                  "1ce83ec1-c157-45f1-a32d-b5f6a745d6b1/file_downloaded"}
STORAGE_HOST = "prod-dcd-datasets-public-files-eu-west-1.s3.eu-west-1.amazonaws.com"
NAME = re.compile(r"^(?P<kind>images|labels)/(?P<split>train|val|test)/(?P<stem>sputum_(?P=split)_\d{4})\."
                  r"(?P<ext>jpg|png|txt)$")
EXPECTED = {"entries": 3096, "labels": {"train": 1149, "val": 142, "test": 147},
            "images": {"train": 1319, "val": 167, "test": 164}, "two_images": {"train": 170, "val": 25, "test": 17}}
OUT = Path(__file__).with_name("zn_tb_smear_members.json")


class ListError(ValueError):
    """The central directory differs from the registration."""


def central_directory() -> list[dict]:
    """Members of the archive (range requests that follow Mendeley's redirect to its public S3 bucket, no other)."""
    def fetch(start: int, end: int) -> bytes:
        req = urllib.request.Request(ARCHIVE["url"], headers={"Range": f"bytes={start}-{end}",
                                                               "User-Agent": "mmbu-data-engine"})
        with urllib.request.urlopen(req, timeout=120) as r:
            if urllib.parse.urlparse(r.geturl()).netloc.lower() not in ("data.mendeley.com", STORAGE_HOST):
                raise ListError(f"redirected off Mendeley ({r.geturl()[:80]!r})")
            if r.status != 206:
                raise ListError(f"range ignored (HTTP {r.status})")
            return r.read()
    from data_engine.fetchers import _RangeFile
    with zipfile.ZipFile(_RangeFile(ARCHIVE["bytes"], fetch)) as z:
        return [{"name": i.filename, "size": i.file_size, "crc": f"{i.CRC:08x}",
                 "date": "%04d-%02d-%02d" % i.date_time[:3]} for i in z.infolist()]


def select(members: list[dict]) -> dict:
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
    pairs, leftovers = [], []
    for key in sorted(labels):
        current = [m for m in images[key] if m["date"] == labels[key]["date"]]
        if len(current) != 1:
            raise ListError(f"{key}: {len(current)} images share the label file's timestamp")
        leftovers += [m["name"] for m in images[key] if m is not current[0]]
        if key[0] == "train":
            pairs.append({"image": current[0]["name"], "label": labels[key]["name"], "image_bytes": current[0]["size"],
                          "image_crc32": current[0]["crc"], "label_bytes": labels[key]["size"],
                          "label_crc32": labels[key]["crc"]})
    current_keys = {(m["crc"], m["size"]) for key in labels for m in images[key] if m["date"] == labels[key]["date"]}
    if len(current_keys) != len(labels):
        raise ListError("two current images are byte-identical")
    members_out = sorted([p["image"] for p in pairs] + [p["label"] for p in pairs])
    return {"record": f"https://data.mendeley.com/datasets/{DATASET}/{VERSION}", "archive": ARCHIVE,
            "rule": "per stem, the image whose zip timestamp equals its label file's; training stems only",
            "counts": {"train_pairs": len(pairs), "empty_label_files": sum(p["label_bytes"] == 0 for p in pairs),
                       "leftover_images_never_listed": len(leftovers),
                       "train_image_formats": dict(Counter(p["image"].rsplit(".", 1)[1] for p in pairs))},
            "pairs": pairs, "leftovers": sorted(leftovers),
            "sha256_of_names": hashlib.sha256("\n".join(members_out).encode()).hexdigest(), "members": members_out}


def load(path: Path = OUT) -> dict:
    return json.loads(path.read_text())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--central-directory", type=Path, help="a saved listing: {members: [{name, size, crc, date}]}")
    a = ap.parse_args(argv)
    if a.central_directory:
        saved = json.loads(a.central_directory.read_text())
        cd = [{"name": m["name"], "size": m["size"], "crc": m["crc"], "date": m["date"][:10]}
              for m in saved.get("members", saved)]
    else:
        cd = central_directory()
    data = select(cd)
    OUT.write_text(json.dumps(data, indent=1) + "\n")
    print(json.dumps(data["counts"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
