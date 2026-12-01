"""Build the African fetal planes member list (fetch_config.yaml african_fetal_planes.extract.include_from) for the
registry entry african_fetal_planes.

  uv run python -m data_engine.fetch_lists.african_fetal_planes_members     # writes african_fetal_planes_members.json

Read: the archive the coordinator placed in raw/african_fetal_planes/_downloads/ (Zenodo_dataset.tar.xz, the entry's one
download ref; the ledger gate and the declared bytes and md5 are checked first). The tar is walked once as a stream: every
member's name and size come from its header, and only the CSV member's bytes are read. No image member is written or
decoded.
Layout (verified 2026-12-01): Zenodo_dataset/African_planes_database.csv and 450 images
Zenodo_dataset/<Center>/patient<NNN>_<CCC>_plane<k>.png in the five centre folders (Algeria, Egypt, Ghana, Malawi,
Uganda). CSV header 'Patient_num,Plane,Train,Center,Filename', one row per image, Train '1' (training partition) or '0'
(testing partition: 'the partitioning in training and testing splits as used in the associated publication', Zenodo
description). The test images are not in test-named folders, so this list is what keeps them out of the extraction.
Selected: the CSV and the image of every Train == '1' row (217 images of 61 patients, measured 2026-12-01).
Checks (any failure raises): the header; Train in {'0', '1'}; every row names exactly one image member (the folder is
its Center, the file name its Filename + '.png') and every image member has exactly one row; the file name's patient
number and centre code equal the row's Patient_num and Center; the file name's plane index is one plane (plane0 Fetal
abdomen, plane1 Fetal brain, plane2 Fetal femur, plane3 Fetal thorax, as measured); no patient (Center, Patient_num) has
rows in both partitions; any other member raises (layout drift).
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from collections import Counter
from pathlib import Path

OUT = Path(__file__).with_name("african_fetal_planes_members.json")
ENTRY = "african_fetal_planes"
ROOT = "Zenodo_dataset"
CSV_MEMBER = f"{ROOT}/African_planes_database.csv"
HEADER = ["Patient_num", "Plane", "Train", "Center", "Filename"]
CENTRES = {"Algeria": "DZA", "Egypt": "EGY", "Ghana": "GHA", "Malawi": "MWI", "Uganda": "UGA"}
PLANES = {"0": "Fetal abdomen", "1": "Fetal brain", "2": "Fetal femur", "3": "Fetal thorax"}
IMAGE = re.compile(rf"^{ROOT}/(?P<centre>[A-Za-z]+)/patient(?P<n>\d+)_(?P<code>[A-Z]{{3}})_plane(?P<k>\d)\.png$")


def classify(name: str, is_dir: bool) -> str:
    """'dir', 'table' or 'image'; any other member raises."""
    if is_dir:
        if name.rstrip("/") == ROOT or (name.startswith(f"{ROOT}/") and name.rstrip("/").split("/")[-1] in CENTRES
                                        and name.rstrip("/").count("/") == 1):
            return "dir"
        raise ValueError(f"unexpected folder {name!r}")
    if name == CSV_MEMBER:
        return "table"
    m = IMAGE.match(name)
    if m and m["centre"] in CENTRES and CENTRES[m["centre"]] == m["code"]:
        return "image"
    raise ValueError(f"unexpected member {name!r}")


def select(members: list[tuple[str, int, bool]], table: str) -> tuple[list[str], dict]:
    """[(member name, size, is_dir)] and the CSV text -> (sorted selected members, counts)."""
    images = set()
    for name, _, is_dir in members:
        if classify(name, is_dir) == "image":
            images.add(name)
    rows = list(csv.reader(io.StringIO(table)))
    if not rows or rows[0] != HEADER:
        raise ValueError(f"unexpected CSV header {rows[0] if rows else None!r}")
    counts: Counter = Counter()
    seen, keep, partition = set(), [CSV_MEMBER], {}
    for row in rows[1:]:
        if not row:
            continue
        r = dict(zip(HEADER, (v.strip() for v in row)))
        if r["Train"] not in ("0", "1") or r["Center"] not in CENTRES:
            raise ValueError(f"unexpected row {row!r}")
        name = f"{ROOT}/{r['Center']}/{r['Filename']}.png"
        m = IMAGE.match(name)
        if name not in images or name in seen or not m:
            raise ValueError(f"row {row!r}: image member missing or named twice")
        if int(m["n"]) != int(r["Patient_num"]) or PLANES.get(m["k"]) != r["Plane"]:
            raise ValueError(f"row {row!r}: file name disagrees with Patient_num or Plane")
        seen.add(name)
        patient = (r["Center"], int(r["Patient_num"]))
        if partition.setdefault(patient, r["Train"]) != r["Train"]:
            raise ValueError(f"patient {patient} has rows in both partitions")
        counts[f"rows_train_{r['Train']}"] += 1
        if r["Train"] == "1":
            keep.append(name)
            counts[f"train:{r['Center']}:{r['Plane']}"] += 1
    if images - seen:
        raise ValueError(f"{len(images - seen)} image members without a CSV row, e.g. {sorted(images - seen)[:3]}")
    counts["images"] = len(images)
    counts["patients_train"] = sum(v == "1" for v in partition.values())
    counts["patients_test"] = sum(v == "0" for v in partition.values())
    counts["selected_images"] = len(keep) - 1
    return sorted(keep), dict(sorted(counts.items()))


def archive_path() -> tuple[Path, dict]:
    from data_engine.download import RAW
    from data_engine.registry.ledger import assert_dataset_approved, load_entries
    entry = load_entries()[ENTRY]
    assert_dataset_approved(ENTRY)
    refs = entry["source"]["download"]
    if len(refs) != 1:
        raise SystemExit(f"{ENTRY}: expected one download ref, found {len(refs)}")
    return RAW / (entry["source"].get("download_group") or ENTRY) / "_downloads" / refs[0]["filename"], refs[0]


def read_archive(path: Path) -> tuple[list[tuple[str, int, bool]], str]:
    """Walk the tar.xz once as a stream: (members, CSV text). Only the CSV member's bytes are read."""
    import tarfile
    members, table = [], None
    with tarfile.open(path, "r|xz") as t:
        for m in t:
            if not (m.isfile() or m.isdir()):
                raise ValueError(f"unsupported member {m.name!r} (link or device)")
            members.append((m.name + ("/" if m.isdir() else ""), m.size, m.isdir()))
            if m.name == CSV_MEMBER:
                table = t.extractfile(m).read().decode("utf-8-sig")
    if table is None:
        raise ValueError(f"{CSV_MEMBER} not in {path.name}")
    return members, table


def build() -> dict:
    from data_engine.guard import assert_not_quarantined
    path, ref = archive_path()
    assert_not_quarantined(path)
    data = path.read_bytes()
    md5 = hashlib.md5(data).hexdigest()
    if len(data) != int(ref["bytes"]) or md5 != ref["md5"]:
        raise SystemExit(f"{path.name}: {len(data)} bytes md5 {md5}, declared {ref['bytes']} / {ref['md5']}")
    members, table = read_archive(path)
    keep, counts = select(members, table)
    return {"entry": ENTRY, "source": {"file": path.name, "archive_bytes": len(data), "archive_md5": md5,
                                       "archive_members": len(members)},
            "rule": f"{CSV_MEMBER} and Zenodo_dataset/<Center>/<Filename>.png of every CSV row whose Train is '1'",
            "counts": counts, "n_members": len(keep),
            "sha256_of_names": hashlib.sha256("\n".join(keep).encode()).hexdigest(), "members": keep}


def main() -> int:
    data = build()
    OUT.write_text(json.dumps(data, indent=0) + "\n")
    print(json.dumps({k: v for k, v in data.items() if k != "members"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
