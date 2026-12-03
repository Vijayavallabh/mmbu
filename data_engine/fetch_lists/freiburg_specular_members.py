"""Member record of the Freiburg specular microscopy corpus (registry freiburg_specular_gradability), built at registration.

  uv run python -m data_engine.fetch_lists.freiburg_specular_members     # writes freiburg_specular_members.json

images_and_labels.zip of GitHub daboe01/SREP-18-33533B at commit 1f04db36917c5273b3aa9308c821c2879eff73ee (3,088,191
bytes, git blob d63043a0ac1b25db20346c2d5c9f042b7bffdd58; the repository's only data file, next to README.md). Only the end
records and the central directory are read (HTTP range requests on raw.githubusercontent.com at the pinned commit; no
member data), so this runs before the ledger stamp. It records each image and label file with its size and CRC-32, and
the label files that are the release's one 11-byte file (equal size and CRC-32, 61 of them: the paper's 61 ungradable
images, which carry no centroid; Daniel et al. 2019, Methods / Validation: 'Ungradable images from the corpus are defined
by the absence of manual dotting'). The adapter checks every file it reads against this record.
Layout (2026-12-03): 775 entries, images_and_labels/<id>.tiff and images_and_labels/<id>.txt for 385 ids (71866-72385, not
contiguous), the folder entry, and four __MACOSX entries (AppleDouble twins of 71866.tiff and 71866.txt). A member
outside this layout raises (layout drift).
"""
from __future__ import annotations

import hashlib
import json
import re
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

OUT = Path(__file__).with_name("freiburg_specular_members.json")
COMMIT = "1f04db36917c5273b3aa9308c821c2879eff73ee"
URL = f"https://raw.githubusercontent.com/daboe01/SREP-18-33533B/{COMMIT}/images_and_labels.zip"
BYTES = 3088191
N_IMAGES = 385
MEMBER = re.compile(r"^images_and_labels/(?P<id>\d+)\.(?P<ext>tiff|txt)$")
META = re.compile(r"^(__MACOSX/.*|images_and_labels/)$")


def select(rows: list[dict]) -> dict:
    """{'members': {name: {bytes, crc32}}, 'ids': [...], 'empty_label_ids': [...]} from central-directory rows
    [{name, bytes, crc32}]; raises ValueError on a member outside the layout or an id without both files."""
    members, kinds = {}, Counter()
    for r in rows:
        m = MEMBER.match(r["name"])
        if m:
            members[r["name"]] = {"bytes": int(r["bytes"]), "crc32": r["crc32"]}
            kinds[m["id"]] += 1
            continue
        if not META.match(r["name"]):
            raise ValueError(f"unexpected member {r['name']!r}")
    ids = sorted(kinds, key=int)
    unpaired = [i for i in ids if kinds[i] != 2]
    if unpaired or len(ids) != N_IMAGES:
        raise ValueError(f"{len(ids)} ids (expected {N_IMAGES}); without both .tiff and .txt: {unpaired[:5]}")
    txt = {i: members[f"images_and_labels/{i}.txt"] for i in ids}
    small = Counter((t["bytes"], t["crc32"]) for t in txt.values() if t["bytes"] < 40)
    if len(small) != 1:
        raise ValueError(f"expected one shared short label file, found {dict(small)}")
    (shared,) = small
    empty = [i for i in ids if (txt[i]["bytes"], txt[i]["crc32"]) == shared]
    return {"members": dict(sorted(members.items())), "ids": ids, "empty_label_ids": empty,
            "empty_label_file": {"bytes": shared[0], "crc32": shared[1]}}


def central_directory() -> list[dict]:
    from data_engine.fetchers import _RangeFile, _pinned_range
    req = urllib.request.Request(URL, method="HEAD", headers={"User-Agent": "mmbu-data-engine"})
    with urllib.request.urlopen(req, timeout=120) as r:
        size = int(r.headers["Content-Length"])
    if size != BYTES:
        raise SystemExit(f"{URL}: {size} bytes, registered {BYTES}: not listing a different file")
    with zipfile.ZipFile(_RangeFile(size, _pinned_range(URL))) as z:
        return [{"name": i.filename, "bytes": i.file_size, "crc32": f"{i.CRC:08x}"} for i in z.infolist()]


def build() -> dict:
    sel = select(central_directory())
    names = sorted(sel["members"])
    return {"source": URL, "commit": COMMIT, "archive_bytes": BYTES,
            "archive_git_blob_sha1": "d63043a0ac1b25db20346c2d5c9f042b7bffdd58",
            "read": "end records and central directory only (HTTP range requests), no member data",
            "n_images": len(sel["ids"]), "n_empty_label_files": len(sel["empty_label_ids"]),
            "empty_label_file": sel["empty_label_file"], "empty_label_ids": sel["empty_label_ids"],
            "sha256_of_names": hashlib.sha256("\n".join(names).encode()).hexdigest(), "members": sel["members"]}


def main() -> int:
    data = build()
    OUT.write_text(json.dumps(data, indent=0) + "\n")
    print(json.dumps({k: v for k, v in data.items() if k not in ("members", "empty_label_ids")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
