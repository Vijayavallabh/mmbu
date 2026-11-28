"""Receive the Chile ear imagery database's official TESTING images into a reference-only folder for the reference set
chile_ear_test (hash only, never trained on; docs/compliance.md section 4, user approval 2026-11-28).

  uv run python -m data_engine.fetch_lists.chile_ear_test_reference --list             # RAR headers only
  uv run python -m data_engine.fetch_lists.chile_ear_test_reference                    # copy the 160 testing images
  uv run python -m data_engine.fetch_lists.chile_ear_test_reference --confirm-deleted  # after the deletion by hand

Datos.rar (figshare file 21793293; registry chile_ear_imagery, download_group chile_ear) lies in raw/chile_ear/_downloads/,
checked by `data_engine.download --local` (bytes, md5; Datos.rar.members.txt), which extracted only the 720
'Datos/Training-validation' members (fetch_config chile_ear.extract skips every 'Testing' member). The archive also packs
the source study's official testing set: Datos/Testing/<class folder>/<prefix><n>.jpg, 40 frames per class (n = 1..40;
'Chronic otitis media'/o, 'Earwax plug'/e, Myringosclerosis/mi, Normal/n). A 2026 audit (Xu et al., PLOS ONE,
PMC13152134, Table 7) found a near-duplicate copy in the training images for 84 of the 160, so with the testing images
hashed as a reference set (data_engine.decontam.build_reference_hashes kind 'images', staged by
data_engine/decontam/stage_chile_ear_test.py) build_shards' dedup drops the matching training clusters.

Route (the RAR counterpart of data_engine/fetch_lists/idrid_test_reference.py):
  1. the gate of the registry entry that declares the archive (assert_dataset_not_excluded, assert_dataset_approved); the
     archive must be the file that data_engine.download --local checked: its bytes and sha256 (recomputed) equal its
     Datos.rar.done marker and a 'local' line of raw/chile_ear/download_log.jsonl;
  2. the RAR headers only (data_engine.download.list_members: names, sizes; refuses '..' paths, links and devices; no
     member data is written): the testing folder must hold exactly the expected 160 images (test_images raises on drift);
  3. the archive is read with libarchive, the reader data_engine.download uses for RAR (extract_rar): exactly those 160
     members are written to REF_DIR/<member name>; the data of every other member is skipped, never written (copy_members
     refuses a selection that names any other member before the archive is opened). REF_DIR lies outside the adapter root
     (raw/chile_ear/Datos, where data_engine/adapters/custom/chile_ear.py allows only 'Training-validation'), so no
     adapter path reads the images;
  4. the images are deleted by hand (literal paths) once the reference .npz is written and checked; --confirm-deleted then
     checks that no file is left below REF_DIR and that the group's raw fingerprint equals the compact cache's again (the
     images change it while they are on disk);
  5. every run appends one line to raw/chile_ear/download_log.jsonl (method 'reference_only': names count, bytes and
     sha256 per file, the user approval).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

from data_engine.fetch_lists import reference_only as R
from data_engine.guard import ComplianceError

SET_NAME = "chile_ear_test"
ENTRY = "chile_ear_imagery"                   # the registry id of the TEST_SPLIT_SETS spec
ENTRIES = (ENTRY,)
GROUP_DIR = Path("/home/prachh/work/mmbu/raw/chile_ear")
REF_DIR = GROUP_DIR / "_reference_only" / SET_NAME
ARCHIVE = "Datos.rar"
TEST_FOLDER = "Datos/Testing"
CLASSES = {"Chronic otitis media": "o", "Earwax plug": "e", "Myringosclerosis": "mi", "Normal": "n"}   # folder -> prefix
PER_CLASS = 40
IMAGE_GLOB = f"{TEST_FOLDER}/*/*.jpg"         # the images below REF_DIR (the build_reference_hashes 'images' glob)
TEST_IMAGE = re.compile(r"^Datos/Testing/(?P<folder>Chronic otitis media|Earwax plug|Myringosclerosis|Normal)/"
                        r"(?P<prefix>o|e|mi|n)(?P<n>[1-9]\d*)\.jpg$")
APPROVAL = "user approval 2026-11-28 (docs/compliance.md section 4)"
MODULE = "data_engine.fetch_lists.chile_ear_test_reference"
PURPOSE = (f"reference-only: {SET_NAME} ({APPROVAL}): the source study's official testing images, hashed as a reference "
           "set, then deleted; never trained on")
RULE = f"{TEST_FOLDER}/<class folder>/<prefix><1..{PER_CLASS}>.jpg only (4 x {PER_CLASS} images); no training member"


def member_names(folder: str | None = None) -> list[str]:
    """The expected testing-image members (sorted), of one class folder or of all four."""
    return sorted(f"{TEST_FOLDER}/{f}/{p}{n}.jpg" for f, p in CLASSES.items() if folder in (None, f)
                  for n in range(1, PER_CLASS + 1))


def test_images(names: list[str]) -> list[str]:
    """The testing-image members (sorted) among the archive's FILE member names. The testing folder must hold exactly the
    expected images (raises ValueError on a missing, extra or duplicated member there); nothing outside it is selected."""
    got = sorted(n.lstrip("/") for n in names if n.lstrip("/").startswith(f"{TEST_FOLDER}/"))
    want = member_names()
    if got != want:
        raise ValueError(f"{TEST_FOLDER}: {len(got)} file members, expected {len(want)} "
                         f"({len(set(want) - set(got))} missing, {len(set(got) - set(want))} unexpected, "
                         f"{len(got) - len(set(got))} duplicated)")
    return got


def archive_check(group_dir: Path = GROUP_DIR, ledger=None, entries=None) -> dict:
    """Route step 1: the gate of the entry declaring the archive and the archive's identity with the file
    data_engine.download --local checked. Returns {file, bytes, sha256, entries}."""
    from data_engine.download import _hash, declared_name
    from data_engine.guard import assert_dataset_not_excluded, assert_not_quarantined
    from data_engine.registry.ledger import assert_dataset_approved, load_entries, load_ledger
    ledger = load_ledger() if ledger is None else ledger
    entries = load_entries() if entries is None else entries
    for eid in ENTRIES:
        entry = entries[eid]
        assert_dataset_not_excluded(entry["name"])
        assert_dataset_approved(eid, ledger, entries)
        if entry["source"].get("download_group") != group_dir.name or \
                ARCHIVE not in {declared_name(r) for r in entry["source"].get("download", [])}:
            raise SystemExit(f"{eid}: does not declare {ARCHIVE} in download group {group_dir.name}")
    path = group_dir / "_downloads" / ARCHIVE
    assert_not_quarantined(path)
    if path.is_symlink() or not path.is_file():
        raise SystemExit(f"{path}: not a regular file")
    size, sha = path.stat().st_size, _hash(path, "sha256")
    marker = path.with_name(path.name + ".done")
    done = json.loads(marker.read_text()) if marker.exists() else {}
    if done.get("bytes") != size or done.get("sha256") != sha:
        raise SystemExit(f"{ARCHIVE}: {size} bytes, sha256 {sha[:12]}... differ from {marker.name}: not reading a "
                         "different file than data_engine.download --local checked")
    logged = [f for ln in R.log_lines(group_dir) if ln.get("method") == "local" for f in ln.get("files") or []
              if isinstance(f, dict) and f.get("file") == ARCHIVE]
    if not any(f.get("bytes") == size and f.get("sha256") == sha for f in logged):
        raise SystemExit(f"{ARCHIVE}: no 'local' line of {group_dir / 'download_log.jsonl'} logs these bytes")
    return {"file": ARCHIVE, "bytes": size, "sha256": sha, "entries": list(ENTRIES)}


def listing(group_dir: Path = GROUP_DIR, ledger=None, entries=None) -> dict:
    """Route steps 1-2 (headers only, no member data written): {archive, file_members, images, counts,
    selected_bytes}."""
    from data_engine.download import list_members
    arc = archive_check(group_dir, ledger, entries)
    members = list_members(group_dir / "_downloads" / ARCHIVE, "rar")
    files = [(n, s) for n, s, d in members if not d]
    names = test_images([n for n, _ in files])
    size = {n.lstrip("/"): s for n, s in files}
    return {"archive": arc, "file_members": len(files), "images": names,
            "counts": dict(Counter(TEST_IMAGE.match(n)["folder"] for n in names)),
            "selected_bytes": sum(size[n] for n in names)}


def _check_selection(names) -> list[str]:
    """The selection as a sorted list; ComplianceError if it names anything but an expected testing image."""
    want = set(member_names())
    bad = [n for n in names if not TEST_IMAGE.match(n) or n not in want]
    if bad:
        raise ComplianceError(f"{bad[:3]} not Chile ear testing-image members: refused (training members and every other "
                              "member are never written)")
    return sorted(names)


def copy_members(archive: Path, names, ref_dir: Path) -> list[dict]:
    """Write the selected testing-image members to ref_dir/<name> (libarchive, as data_engine.download.extract_rar):
    [{member, bytes, sha256}] in name order. The selection is checked before the archive is opened; the data of every
    other member is skipped (never written); links, devices and '..' paths raise, as in extract_rar."""
    import libarchive
    want = set(_check_selection(names))
    out, seen = {}, set()
    with libarchive.file_reader(str(archive)) as arc:
        for e in arc:
            name = e.pathname.lstrip("/")
            if ".." in Path(name).parts:
                raise ComplianceError(f"unsafe path in {archive.name}: {e.pathname!r}")
            if e.islnk or not (e.isdir or e.isreg):
                raise ComplianceError(f"unsupported member in {archive.name}: {e.pathname!r} (link or device)")
            if e.isdir or name not in want:
                continue                              # data skipped by libarchive, never written
            if name in seen:
                raise ValueError(f"{name}: listed twice in {archive.name}")
            seen.add(name)
            dst = ref_dir / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".part")
            h, n = hashlib.sha256(), 0
            with open(tmp, "wb") as f:
                for block in e.get_blocks():
                    h.update(block)
                    f.write(block)
                    n += len(block)
            if e.size is not None and n != int(e.size):
                tmp.unlink()
                raise ValueError(f"{name}: {n} bytes read, {e.size} listed")
            tmp.replace(dst)
            out[name] = {"member": name, "bytes": n, "sha256": h.hexdigest()}
    missing = want - seen
    if missing:
        raise ValueError(f"{len(missing)} selected members not found in {archive.name}, e.g. {sorted(missing)[:2]}")
    return [out[n] for n in sorted(out)]


def images_on_disk(ref_dir: Path = REF_DIR) -> list[str]:
    """Member names of the testing images below ref_dir."""
    return R.images_on_disk(ref_dir, IMAGE_GLOB)


def receive(ref_dir: Path = REF_DIR, group_dir: Path = GROUP_DIR, ledger=None, entries=None,
            check_disk: bool = True) -> dict:
    """Copy the 160 testing images into ref_dir (route steps 1-3) and append the run to group_dir/download_log.jsonl.
    Returns the log line; raises if the images below ref_dir are not exactly the expected ones afterwards."""
    from data_engine.guard import assert_not_quarantined
    assert_not_quarantined(ref_dir)
    lst = listing(group_dir, ledger, entries)
    if check_disk:
        from data_engine.download import check_budget
        check_budget(lst["selected_bytes"] / 1e9)
    files = copy_members(group_dir / "_downloads" / ARCHIVE, lst["images"], ref_dir)
    on_disk = images_on_disk(ref_dir)
    line = {"dataset_id": ENTRY, "group": group_dir.name, "method": "reference_only", "event": "reference_only_copy",
            "purpose": PURPOSE, "approval": APPROVAL, "module": MODULE, "dest": str(ref_dir), "rule": RULE,
            "archive": {**lst["archive"], "file_members": lst["file_members"], "selected": len(lst["images"])},
            "names_count": len(files), "counts": lst["counts"], "bytes": sum(f["bytes"] for f in files),
            "names_sha256": hashlib.sha256("\n".join(lst["images"]).encode()).hexdigest(), "files": files,
            "images_on_disk": len(on_disk), "human_actions": [], "skipped": [], "flags": [], "deferred": [],
            "time": R.now()}
    R.log(group_dir, line)
    if on_disk != lst["images"]:
        raise SystemExit(f"{len(set(lst['images']) - set(on_disk))} listed images missing below {ref_dir} "
                         f"({len(set(on_disk) - set(lst['images']))} unexpected)")
    return line


def archive_identity(group_dir: Path = GROUP_DIR) -> dict:
    """{archive: {bytes, sha256}} as recorded by the archive's .done marker (no re-hash; receive checks it)."""
    marker = group_dir / "_downloads" / f"{ARCHIVE}.done"
    done = json.loads(marker.read_text()) if marker.exists() else {}
    return {ARCHIVE: {"bytes": done.get("bytes"), "sha256": done.get("sha256"), "md5": done.get("md5")}}


def confirm_deleted(ref_dir: Path = REF_DIR, group_dir: Path = GROUP_DIR, entries: tuple[str, ...] = ENTRIES) -> dict:
    """After the deletion by hand: no file may be left below ref_dir, and the group's raw fingerprint should equal the
    compact cache's again (reference_only.confirm_deleted). Logged either way; raises when a file is left."""
    return R.confirm_deleted(ref_dir, group_dir, entries, ENTRY, MODULE, PURPOSE)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--list", action="store_true", help="RAR headers only: counts and bytes, no member data")
    g.add_argument("--confirm-deleted", action="store_true", help="after the deletion by hand: nothing left in REF_DIR")
    a = ap.parse_args(argv)
    if a.confirm_deleted:
        print(json.dumps(confirm_deleted()))
        return 0
    if a.list:
        lst = listing()
        line = {"dataset_id": ENTRY, "group": GROUP_DIR.name, "method": "reference_only",
                "event": "reference_only_listing", "purpose": PURPOSE, "approval": APPROVAL, "module": MODULE,
                "rule": RULE, "archive": {**lst["archive"], "file_members": lst["file_members"]},
                "names_count": len(lst["images"]), "counts": lst["counts"], "selected_bytes": lst["selected_bytes"],
                "names_sha256": hashlib.sha256("\n".join(lst["images"]).encode()).hexdigest(), "time": R.now()}
        R.log(GROUP_DIR, line)
        print(json.dumps(line))
        return 0
    line = receive()
    print(json.dumps({k: v for k, v in line.items() if k not in ("files", "human_actions", "skipped", "flags",
                                                                 "deferred")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
