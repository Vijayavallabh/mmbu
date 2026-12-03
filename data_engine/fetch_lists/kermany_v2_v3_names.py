"""Kermany chest X-ray file names of Mendeley version 2 -> version 3 (registry v7labs_kermany_lungs), built at registration.

  uv run python -m data_engine.fetch_lists.kermany_v2_v3_names     # writes kermany_v2_v3_names.json

The v7labs lung annotations name each Kermany image by its version-2 / Kaggle file name (person<k>_bacteria_<n>.jpeg,
IM-<n>-<n>.jpeg, NORMAL2-IM-<n>-<n>.jpeg; v7labs README: 'sourced from https://data.mendeley.com/datasets/rscbjbr9sj/2').
Our images are kermany2018_cxr, read from version 3 (ZhangLabData.zip), which renamed every file to
<TOKEN>-<patient id>-<n>.jpeg. Both archives (Mendeley public API, files of versions 2 and 3, read 2026-12-03):
  v2 ChestXRay2017.zip   1,235,512,464 bytes, sha256 13efc055629733dbab07877f8b3c9f81097840dbcdaa326a8542322c2281ce36
  v3 ZhangLabData.zip    8,441,154,111 bytes, sha256 acbc42869440eec719361942d0ba560f132742230262f22e78bfb93eb5ea4563
Only their end records and central directories are read (HTTP range requests on the storage URL that Mendeley's download
link redirects to; no member data). The chest X-ray JPEGs are matched by (uncompressed size, CRC-32): the two versions
hold the same files under new names and in the same split and class folders (2026-12-03: 5,182 of the 5,232 training
images match one to one; the other 50 are byte-identical copies inside one patient, in v2 as in v3; no file matches
across the train / test split). The output maps every v2 TRAINING name to its v3 path, lists the v2 training names that
are byte-identical copies of each other (the adapter keeps the first of each group), and lists every v2 TEST name, so the
adapter drops an annotation of an official test image by its file name alone (round-5 ruling R7).
"""
from __future__ import annotations

import hashlib
import json
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path(__file__).with_name("kermany_v2_v3_names.json")
API = "https://data.mendeley.com/public-files/datasets/rscbjbr9sj/files/{}/file_downloaded"
V2 = {"file_id": "f12eaf6d-6023-432f-acc9-80c9d7393433", "name": "ChestXRay2017.zip", "bytes": 1235512464,
      "sha256": "13efc055629733dbab07877f8b3c9f81097840dbcdaa326a8542322c2281ce36", "prefix": "chest_xray/"}
V3 = {"file_id": "810b2ce2-11c3-4424-996e-3bef36600907", "name": "ZhangLabData.zip", "bytes": 8441154111,
      "sha256": "acbc42869440eec719361942d0ba560f132742230262f22e78bfb93eb5ea4563", "prefix": "CellData/chest_xray/"}
CLASSES = ("NORMAL", "PNEUMONIA")


def cxr(rows: list[dict], prefix: str) -> dict[str, dict]:
    """{member: {split, cls, name, bytes, crc32}} for <prefix><train|test>/<NORMAL|PNEUMONIA>/<name>.jpeg members."""
    out = {}
    for r in rows:
        n = r["name"]
        if not n.startswith(prefix) or not n.lower().endswith((".jpeg", ".jpg")):
            continue
        parts = n[len(prefix):].split("/")
        if len(parts) != 3 or parts[0] not in ("train", "test") or parts[1] not in CLASSES:
            raise ValueError(f"unexpected chest X-ray member {n!r}")
        out[n] = {"split": parts[0], "cls": parts[1], "name": parts[2], "bytes": r["bytes"], "crc32": r["crc32"]}
    return out


def match(v2rows: list[dict], v3rows: list[dict]) -> dict:
    """The name map (module docstring). Raises ValueError if a v2 training image has no v3 twin in the same split and
    class folder, if a v2 base name occurs twice, or if a content key crosses the train / test split."""
    v2, v3 = cxr(v2rows, V2["prefix"]), cxr(v3rows, V3["prefix"])
    names = Counter(d["name"] for d in v2.values())
    if any(c > 1 for c in names.values()):
        raise ValueError("a v2 file name occurs twice")
    key = lambda d: (d["bytes"], d["crc32"])  # noqa: E731
    by3, by2 = defaultdict(list), defaultdict(list)
    for p, d in v3.items():
        by3[key(d)].append(p)
    for p, d in v2.items():
        by2[key(d)].append(p)
    for k in set(by2) | set(by3):
        splits = {v2[p]["split"] for p in by2.get(k, [])} | {v3[p]["split"] for p in by3.get(k, [])}
        if len(splits) > 1:
            raise ValueError(f"identical content across the official split: {sorted(by2.get(k, []) + by3.get(k, []))[:4]}")
    train2 = {p: d for p, d in v2.items() if d["split"] == "train"}
    mapping, groups = {}, []
    for k in sorted({key(d) for d in train2.values()}):
        p2s = sorted(p for p in by2[k] if p in train2)
        p3s = sorted(by3.get(k, []))
        if not p3s or len(p3s) != len(p2s):
            raise ValueError(f"v2 training images {p2s} have {len(p3s)} v3 twins")
        for p2, p3 in zip(p2s, p3s):
            a, b = v2[p2], v3[p3]
            if (a["split"], a["cls"]) != (b["split"], b["cls"]):
                raise ValueError(f"{p2} -> {p3}: split or class folder differs")
            mapping[a["name"]] = p3
        if len(p2s) > 1:
            groups.append([v2[p]["name"] for p in p2s])
    test = sorted(d["name"] for d in v2.values() if d["split"] == "test")
    counts = {"v2_train": len(train2), "v2_test": len(test),
              "v2_train_by_class": dict(Counter(d["cls"] for d in train2.values())),
              "v3_train": sum(d["split"] == "train" for d in v3.values()),
              "train_one_to_one": sum(len(by2[key(d)]) == 1 for d in train2.values()),
              "train_identical_groups": len(groups), "train_in_identical_groups": sum(len(g) for g in groups)}
    return {"v2_train_to_v3": dict(sorted(mapping.items())), "v2_train_identical_groups": groups,
            "v2_test_names": test, "counts": counts}


def central_directory(spec: dict) -> list[dict]:
    from data_engine.fetchers import _RangeFile, _pinned_range
    req = urllib.request.Request(API.format(spec["file_id"]), headers={"Range": "bytes=0-0",
                                                                         "User-Agent": "mmbu-data-engine"})
    with urllib.request.urlopen(req, timeout=120) as r:                 # follows Mendeley's redirect to its storage
        final, total = r.geturl(), int(r.headers.get("Content-Range", "/-1").rsplit("/", 1)[1])
        r.read()
    if total != spec["bytes"]:
        raise SystemExit(f"{spec['name']}: {total} bytes, registered {spec['bytes']}: not listing a different file")
    with zipfile.ZipFile(_RangeFile(total, _pinned_range(final))) as z:
        return [{"name": i.filename, "bytes": i.file_size, "crc32": f"{i.CRC:08x}"} for i in z.infolist()
                if not i.is_dir()]


def build() -> dict:
    data = match(central_directory(V2), central_directory(V3))
    names = sorted(data["v2_train_to_v3"]) + data["v2_test_names"]
    return {"source": "https://data.mendeley.com/datasets/rscbjbr9sj (versions 2 and 3)",
            "archives": {"v2": {k: V2[k] for k in ("name", "bytes", "sha256")},
                         "v3": {k: V3[k] for k in ("name", "bytes", "sha256")}},
            "read": "end records and central directories only (HTTP range requests), no member data; "
                    "matched by (uncompressed size, CRC-32)",
            "sha256_of_names": hashlib.sha256("\n".join(names).encode()).hexdigest(), **data}


def main() -> int:
    data = build()
    OUT.write_text(json.dumps(data, indent=0) + "\n")
    print(json.dumps({k: v for k, v in data.items() if k not in ("v2_train_to_v3", "v2_test_names",
                                                                  "v2_train_identical_groups")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
