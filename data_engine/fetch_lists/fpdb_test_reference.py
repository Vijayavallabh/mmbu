"""Receive the FETAL_PLANES_DB official TEST images into a reference-only folder for the reference set fpdb_test (hash
only, never trained on; docs/compliance.md section 4, user approval 2026-11-28).

  uv run python -m data_engine.fetch_lists.fpdb_test_reference --list             # central directory + split table
  uv run python -m data_engine.fetch_lists.fpdb_test_reference                    # copy the 5,271 test images
  uv run python -m data_engine.fetch_lists.fpdb_test_reference --confirm-deleted  # after the deletion by hand

FETAL_PLANES_ZENODO.zip (Zenodo record 3904280; registry fetal_planes_db_plane / fetal_planes_db_brain_plane,
download_group fetal_planes_db) was downloaded, extracted and cached on 2026-10-11, and its raw released (RAW_RELEASED).
Zenodo blocks this server, so the user places the same archive again in raw/fetal_planes_db/_downloads/ by hand (round-3
manual downloads). It holds FETAL_PLANES_DB_data.csv (';'-separated: Image_name;Patient_num;Plane;Brain_plane;Operator;
US_Machine;'Train ', whose values are '1 ' / '0 '), the same table as .xlsx, README.md and Images/<Image_name>.png for all
12,400 images. The 5,271 rows whose 'Train ' value is '0 ' (896 patients, none in the training partition) are the official
test images. The FOCUS four-chamber set and the large-scale fetal head biometry set re-annotate FETAL_PLANES_DB images from
both partitions under new file names, so a test image can reappear in a training set; with the test images hashed as a
reference set (data_engine.decontam.build_reference_hashes kind 'images', staged by data_engine/decontam/
stage_fpdb_test.py), build_shards' dedup drops them.

Route (the local-archive counterpart of data_engine/fetch_lists/idrid_test_reference.py; `data_engine.download --local` is
not run on this archive, because it would extract all 12,400 images, test images included, into the released raw folder):
  1. the gate of both registry entries that declare the archive (assert_dataset_not_excluded, assert_dataset_approved);
     the archive must be the file downloaded on 2026-10-11: its bytes and sha256 (recomputed, with its md5) equal that
     download_log line of the registered ref, and its md5 equals the registered md5;
  2. the central directory (names, sizes, CRCs) and the split table: FETAL_PLANES_DB_data.csv is read from the archive and
     only its 'Image_name', 'Patient_num' and 'Train ' columns are kept (labels are dropped as each row is read); the
     table must have the expected rows per partition, disjoint patient sets, unique names, and every test name exactly one
     member Images/<name>.png (test_names raises on drift); the names (no labels) are written to MEMBERS for the stager;
  3. exactly those 5,271 members are read (zipfile checks each CRC) and written to REF_DIR/Images/<name>.png;
     copy_member refuses every other member (training images, the .xlsx, README). REF_DIR lies outside the csv adapter's
     image root (raw/fetal_planes_db/Images), so no adapter path reads the images;
  4. the images are deleted by hand (literal paths) once the reference .npz is written and checked (the round-3 note:
     the archive is deleted afterwards as well); --confirm-deleted then checks that no file is left below REF_DIR;
  5. every run appends one line to raw/fetal_planes_db/download_log.jsonl (method 'reference_only').
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
import zipfile
from pathlib import Path

from data_engine.fetch_lists import reference_only as R
from data_engine.guard import ComplianceError

SET_NAME = "fpdb_test"
ENTRY = "fetal_planes_db_plane"               # the registry id of the TEST_SPLIT_SETS spec
ENTRIES = ("fetal_planes_db_plane", "fetal_planes_db_brain_plane")
GROUP_DIR = Path("/home/prachh/work/mmbu/raw/fetal_planes_db")
REF_DIR = GROUP_DIR / "_reference_only" / SET_NAME
MEMBERS = GROUP_DIR / "_fetch" / "fpdb_test_members.json"
ARCHIVE = "FETAL_PLANES_ZENODO.zip"
TABLE = "FETAL_PLANES_DB_data.csv"
IMAGE_ROOT = "Images"
NAME_COL, PATIENT_COL, SPLIT_COL = "Image_name", "Patient_num", "Train "     # the header really ends in 'Train '
TEST_VALUES, TRAIN_VALUES = ("0 ", "0"), ("1 ", "1")
# registry fetal_planes_db_plane split.official and notes (checked on the released CSV, 2026-10-04)
EXPECTED = {"rows": 12400, "test": 5271, "train": 7129, "test_patients": 896, "train_patients": 896}
IMAGE_GLOB = f"{IMAGE_ROOT}/*.png"             # the images below REF_DIR (the build_reference_hashes 'images' glob)
TEST_IMAGE = re.compile(rf"^{IMAGE_ROOT}/[^/]+\.png$")
APPROVAL = "user approval 2026-11-28 (docs/compliance.md section 4)"
MODULE = "data_engine.fetch_lists.fpdb_test_reference"
PURPOSE = (f"reference-only: {SET_NAME} ({APPROVAL}): the official test images (CSV 'Train ' = '0 '), hashed as a "
           "reference set, then deleted; never trained on")
RULE = (f"{IMAGE_ROOT}/<Image_name>.png of the {EXPECTED['test']} rows whose 'Train ' value is '0 ' only; no training "
        "image, no .xlsx or README; only the name, patient and partition columns of the CSV are kept")


# ---- the split table ---------------------------------------------------------------------------------------------------
def split_rows(data: bytes) -> list[tuple[str, str, str]]:
    """(Image_name, Patient_num, 'Train ' value) of every row of FETAL_PLANES_DB_data.csv; every other column is dropped
    as its row is read. Raises ValueError when a column is missing."""
    reader = csv.reader(io.StringIO(data.decode("utf-8-sig")), delimiter=";")
    header = next(reader)
    try:
        cols = [header.index(c) for c in (NAME_COL, PATIENT_COL, SPLIT_COL)]
    except ValueError as e:
        raise ValueError(f"{TABLE}: columns {header} lack {NAME_COL!r} / {PATIENT_COL!r} / {SPLIT_COL!r}") from e
    return [tuple(row[c] for c in cols) for row in reader if row]


def test_names(rows: list[tuple[str, str, str]], members: list[str], expected: dict | None = None) -> list[str]:
    """The test images' member names (sorted, Images/<name>.png). Raises ValueError on a row count, partition count or
    patient count other than expected, an unknown partition value, a patient in both partitions, a repeated name, or a
    test name without exactly one image member."""
    exp = EXPECTED if expected is None else expected
    bad = sorted({s for _, _, s in rows if s not in TEST_VALUES + TRAIN_VALUES})
    if bad:
        raise ValueError(f"{TABLE}: unknown '{SPLIT_COL}' values {bad[:3]}")
    test = [(n, p) for n, p, s in rows if s in TEST_VALUES]
    train = [(n, p) for n, p, s in rows if s in TRAIN_VALUES]
    got = {"rows": len(rows), "test": len(test), "train": len(train), "test_patients": len({p for _, p in test}),
           "train_patients": len({p for _, p in train})}
    if got != exp:
        raise ValueError(f"{TABLE}: {got}, expected {exp}")
    if {p for _, p in test} & {p for _, p in train}:
        raise ValueError(f"{TABLE}: a patient is in both partitions")
    names = [n for n, _, _ in rows]
    if len(set(names)) != len(names):
        raise ValueError(f"{TABLE}: repeated image names")
    have = {}
    for m in members:
        have[m] = have.get(m, 0) + 1
    out = sorted(f"{IMAGE_ROOT}/{n}.png" for n, _ in test)
    missing = [m for m in out if have.get(m) != 1]
    if missing:
        raise ValueError(f"{len(missing)} test images without exactly one member, e.g. {missing[:2]}")
    return out


# ---- archive identity, listing, copy -----------------------------------------------------------------------------------
def registered_ref(entries: dict) -> dict:
    """The one download ref both entries declare (they must agree)."""
    refs = set()
    for eid in ENTRIES:
        (ref,) = entries[eid]["source"]["download"]
        refs.add((ref["ref"], ref.get("md5")))
    if len(refs) != 1:
        raise SystemExit(f"{ENTRIES} declare different refs: {sorted(refs)}")
    (url, md5), = refs
    return {"ref": url, "md5": md5}


def archive_check(group_dir: Path = GROUP_DIR, ledger=None, entries=None) -> dict:
    """Route step 1: the gate of both entries and the archive's identity with the file downloaded on 2026-10-11 (bytes
    and sha256 of that download_log line of the registered ref) and the registered md5. Returns {file, bytes, sha256,
    md5, entries}."""
    from data_engine.guard import assert_dataset_not_excluded, assert_not_quarantined
    from data_engine.registry.ledger import assert_dataset_approved, load_entries, load_ledger
    ledger = load_ledger() if ledger is None else ledger
    entries = load_entries() if entries is None else entries
    for eid in ENTRIES:
        assert_dataset_not_excluded(entries[eid]["name"])
        assert_dataset_approved(eid, ledger, entries)
        if entries[eid]["source"].get("download_group") != group_dir.name:
            raise SystemExit(f"{eid}: download group is not {group_dir.name}")
    ref = registered_ref(entries)
    logged = [f for ln in R.log_lines(group_dir) for f in ln.get("files") or []
              if isinstance(f, dict) and f.get("ref") == ref["ref"] and f.get("bytes") and f.get("sha256")]
    if not logged:
        raise SystemExit(f"no download_log line of {group_dir} records the registered ref's bytes and sha256")
    path = group_dir / "_downloads" / ARCHIVE
    assert_not_quarantined(path)
    if path.is_symlink() or not path.is_file():
        raise SystemExit(f"{path}: not a regular file (place the archive there first)")
    size = path.stat().st_size
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            sha.update(block)
            md5.update(block)
    sha, md5 = sha.hexdigest(), md5.hexdigest()
    if not any(f["bytes"] == size and f["sha256"] == sha for f in logged) or md5 != ref["md5"]:
        raise SystemExit(f"{ARCHIVE}: {size} bytes, sha256 {sha[:12]}..., md5 {md5[:12]}... differ from the registered "
                         "archive: not reading a different file")
    return {"file": ARCHIVE, "bytes": size, "sha256": sha, "md5": md5, "entries": list(ENTRIES)}


def listing(group_dir: Path = GROUP_DIR, ledger=None, entries=None, expected: dict | None = None) -> dict:
    """Route steps 1-2: {archive, archive_members, names, test_patients, selected_bytes, selected_compressed_bytes}."""
    arc = archive_check(group_dir, ledger, entries)
    with zipfile.ZipFile(group_dir / "_downloads" / ARCHIVE) as z:
        infos = z.infolist()
        rows = split_rows(z.read(TABLE))
    names = test_names(rows, [i.filename for i in infos if not i.is_dir()], expected)
    size = {i.filename: (i.file_size, i.compress_size) for i in infos}
    test_set = set(names)
    return {"archive": arc, "archive_members": sum(not i.is_dir() for i in infos), "names": names,
            "test_patients": len({p for n, p, s in rows if f"{IMAGE_ROOT}/{n}.png" in test_set}),
            "selected_bytes": sum(size[n][0] for n in names),
            "selected_compressed_bytes": sum(size[n][1] for n in names)}


def write_members(names: list[str], path: Path = MEMBERS) -> dict:
    """The test images' member names (no label, no patient) for the stager."""
    data = {"set": SET_NAME, "names": names, "names_count": len(names),
            "names_sha256": hashlib.sha256("\n".join(names).encode()).hexdigest(), "time": R.now()}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(data, indent=0) + "\n")
    tmp.replace(path)
    return data


def member_names(path: Path = MEMBERS) -> list[str]:
    """The test images' member names recorded by the listing (sorted)."""
    return sorted(json.loads(path.read_text())["names"])


def copy_member(z: zipfile.ZipFile, name: str, ref_dir: Path, allowed: set[str]) -> dict:
    """Write one test image member to ref_dir/<name> (zipfile checks its CRC): {member, bytes, sha256, crc32}. Every
    member that is not one of `allowed` (the test images) is refused before a byte of it is read."""
    if not TEST_IMAGE.match(name) or name not in allowed:
        raise ComplianceError(f"{name!r} is not a FETAL_PLANES_DB test image member: refused (training images, the "
                              ".xlsx, README and every other member are never read)")
    info = z.getinfo(name)
    out = ref_dir / name
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    h, n = hashlib.sha256(), 0
    with z.open(info) as src, open(tmp, "wb") as dst:
        for block in iter(lambda: src.read(1 << 20), b""):
            h.update(block)
            dst.write(block)
            n += len(block)
    if n != info.file_size:
        tmp.unlink()
        raise ValueError(f"{name}: {n} bytes read, {info.file_size} listed")
    tmp.replace(out)
    return {"member": name, "bytes": n, "sha256": h.hexdigest(), "crc32": f"{info.CRC:08x}"}


def images_on_disk(ref_dir: Path = REF_DIR) -> list[str]:
    """Member names of the test images below ref_dir."""
    return R.images_on_disk(ref_dir, IMAGE_GLOB)


def receive(ref_dir: Path = REF_DIR, group_dir: Path = GROUP_DIR, ledger=None, entries=None, check_disk: bool = True,
            expected: dict | None = None) -> dict:
    """Copy the test images into ref_dir (route steps 1-3), write MEMBERS and append the run to
    group_dir/download_log.jsonl. Returns the log line; raises if the images below ref_dir are not exactly the expected
    ones afterwards."""
    from data_engine.guard import assert_not_quarantined
    assert_not_quarantined(ref_dir)
    lst = listing(group_dir, ledger, entries, expected)
    if check_disk:
        from data_engine.download import check_budget
        check_budget(lst["selected_bytes"] / 1e9)
    members = write_members(lst["names"], group_dir / "_fetch" / MEMBERS.name)
    allowed = set(lst["names"])
    with zipfile.ZipFile(group_dir / "_downloads" / ARCHIVE) as z:
        files = [copy_member(z, name, ref_dir, allowed) for name in lst["names"]]
    on_disk = images_on_disk(ref_dir)
    line = {"dataset_id": ENTRY, "group": group_dir.name, "method": "reference_only", "event": "reference_only_copy",
            "purpose": PURPOSE, "approval": APPROVAL, "module": MODULE, "dest": str(ref_dir), "rule": RULE,
            "archive": {**lst["archive"], "archive_members": lst["archive_members"], "selected": len(files)},
            "names_count": len(files), "test_patients": lst["test_patients"], "bytes": sum(f["bytes"] for f in files),
            "names_sha256": members["names_sha256"], "files": files, "images_on_disk": len(on_disk),
            "human_actions": [], "skipped": [], "flags": [], "deferred": [], "time": R.now()}
    R.log(group_dir, line)
    if on_disk != lst["names"]:
        raise SystemExit(f"{len(set(lst['names']) - set(on_disk))} listed images missing below {ref_dir} "
                         f"({len(set(on_disk) - set(lst['names']))} unexpected)")
    return line


def confirm_deleted(ref_dir: Path = REF_DIR, group_dir: Path = GROUP_DIR, entries: tuple[str, ...] = ENTRIES) -> dict:
    """After the deletion by hand: no file may be left below ref_dir. Logged either way; raises when a file is left
    (reference_only.confirm_deleted; the group's raw was released, so the fingerprint comparison is informational)."""
    return R.confirm_deleted(ref_dir, group_dir, entries, ENTRY, MODULE, PURPOSE)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--list", action="store_true", help="central directory and split table: counts, no image data")
    g.add_argument("--confirm-deleted", action="store_true", help="after the deletion by hand: nothing left in REF_DIR")
    a = ap.parse_args(argv)
    if a.confirm_deleted:
        print(json.dumps(confirm_deleted()))
        return 0
    if a.list:
        lst = listing()
        members = write_members(lst["names"])
        line = {"dataset_id": ENTRY, "group": GROUP_DIR.name, "method": "reference_only",
                "event": "reference_only_listing", "purpose": PURPOSE, "approval": APPROVAL, "module": MODULE,
                "rule": RULE, "archive": {**lst["archive"], "archive_members": lst["archive_members"]},
                "names_count": len(lst["names"]), "test_patients": lst["test_patients"],
                "selected_bytes": lst["selected_bytes"], "names_sha256": members["names_sha256"], "time": R.now()}
        R.log(GROUP_DIR, line)
        print(json.dumps(line))
        return 0
    line = receive()
    print(json.dumps({k: v for k, v in line.items() if k not in ("files", "human_actions", "skipped", "flags",
                                                                 "deferred")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
