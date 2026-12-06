"""Build the Tryp member list (fetch_config.yaml tryp.extract.include_from).

  uv run python -m data_engine.fetch_lists.tryp_members     # writes tryp_members.json beside it

Only the central directory of the figshare file Tryp.zip (figshare 22825787 v1, file 42415056, 4,649,777,630 bytes, md5
c8aec0e8...) is read, by HTTP range requests (fetchers.figshare_file_source; no member data). The list holds the official
TRAINING partition only (registry tryp_trypanosome_dic / tryp_trypanosome_phase, Anzaku et al., Sci Data 10:716, 2023,
Table 2: 'Train 1,893' images):
  Tryp/positive_images/train/images/<video>_<frame>.jpg     1,893 frames
  Tryp/positive_images/train/labels/<video>_<frame>.txt     1,893 YOLO label files (class 0 'tryp')
  Tryp/positive_images/train/train.json                     the same boxes in MS COCO format
Never requested: positive_images/validation/ and positive_images/test/ (official validation and test partitions),
negative_images/ (93 control frames outside the train / validation / test partition) and videos/ (the source recordings,
3.2 GB). A member of the training folder that matches none of the rules, an image without its label file (or the reverse)
or counts other than 1,893 raise.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

OUT = Path(__file__).with_name("tryp_members.json")
URL = "https://ndownloader.figshare.com/files/42415056"
ARCHIVE_BYTES = 4649777630
TRAIN = "Tryp/positive_images/train/"
IMAGE = re.compile(r"^Tryp/positive_images/train/images/(positive_video_\d{3}_\d{4,8})\.jpg$")
LABEL = re.compile(r"^Tryp/positive_images/train/labels/(positive_video_\d{3}_\d{4,8})\.txt$")
JSON_NAME = TRAIN + "train.json"
EXPECTED_FRAMES = 1893


def select(names: list[str]) -> tuple[list[str], dict]:
    keep, imgs, labs, counts = [], set(), set(), {}
    for n in names:
        top = n.split("/")[1] if n.count("/") >= 1 else n
        if n.endswith("/"):
            continue
        if not n.startswith(TRAIN):
            key = "skipped:" + ("/".join(n.split("/")[1:3]) if top == "positive_images" else top)
            counts[key] = counts.get(key, 0) + 1
            continue
        if n == JSON_NAME:
            keep.append(n)
            continue
        m_i, m_l = IMAGE.match(n), LABEL.match(n)
        if m_i:
            imgs.add(m_i.group(1))
        elif m_l:
            labs.add(m_l.group(1))
        else:
            raise ValueError(f"unexpected training member {n!r}")
        keep.append(n)
    if imgs != labs or len(imgs) != EXPECTED_FRAMES or JSON_NAME not in keep:
        raise ValueError(f"training members: {len(imgs)} images, {len(labs)} label files (expected {EXPECTED_FRAMES} "
                         f"pairs) and train.json {'present' if JSON_NAME in keep else 'missing'}")
    counts.update({"train:images": len(imgs), "train:labels": len(labs), "train:json": 1})
    return sorted(keep), dict(sorted(counts.items()))


def names_sha256(names: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest()


def build() -> dict:
    from data_engine import fetchers
    fetch, size = fetchers.figshare_file_source(URL)
    if size != ARCHIVE_BYTES:
        raise ValueError(f"{URL}: {size} bytes, registered {ARCHIVE_BYTES}")
    with zipfile.ZipFile(fetchers._RangeFile(size, fetch)) as z:
        names = [i.filename for i in z.infolist()]
        enc = sum(1 for i in z.infolist() if i.flag_bits & 1)
    if enc:
        raise ValueError(f"{enc} encrypted members")
    keep, counts = select(names)
    return {"group": "tryp", "source": URL, "archive_bytes": size, "archive_members": len(names),
            "rule": "Tryp/positive_images/train/{images/*.jpg, labels/*.txt, train.json}: the official training partition "
                    "only; never validation/, test/, negative_images/ or videos/",
            "counts": counts, "n_members": len(keep), "sha256_of_names": names_sha256(keep), "members": keep}


def main(argv: list[str] | None = None) -> int:
    data = build()
    OUT.write_text(json.dumps(data, indent=0) + "\n")
    print(f"{OUT.name}: {data['n_members']} members, {data['counts']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
