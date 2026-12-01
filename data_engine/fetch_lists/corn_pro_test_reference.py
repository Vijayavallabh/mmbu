"""Receive the CORN-Pro official TEST images of both subsets into a reference-only folder for the reference set
corn_pro_test (hash only, never trained on; docs/compliance.md section 4, user approval 2026-12-01).

  uv run python -m data_engine.fetch_lists.corn_pro_test_reference --list             # central directory only
  uv run python -m data_engine.fetch_lists.corn_pro_test_reference                    # copy the 224 test images
  uv run python -m data_engine.fetch_lists.corn_pro_test_reference --confirm-deleted  # after the deletion by hand

CORN-Pro.zip (the file of the access-restricted Zenodo record 14263883; registry corn_pro_ccm_cells, download_group
corn_pro) lies in raw/corn_pro/_downloads/, placed from the user's HF mirror (download_log hf_mirror_placement: bytes,
sha256, md5) and checked and extracted by `data_engine.download --local` (training members only: fetch_config
corn_pro.extract skips every test member). The archive also packs the release's official test split:
subsets_for_CNs_and_LCs_seg/test/images_CNsLCs/CORN_Pro(CNs+LCs)_<n>.png and
subsets_for_SCs_seg/test/images_SCs/CORN_Pro(SCs)_<n>.png, n = 0449..0560 (112 per subset), next to the test masks
(labels_CNs, labels_LCs, labels_SCs) that are never read. The release's training folders hold byte copies of test images
(4 SC images, registry adapter_args.training_exclude, found from the central directory) and may hold re-encoded ones (the
CNsLCs training images are JPEG bitstreams, the CNsLCs test members another encoding), so with the test images hashed as
a reference set (data_engine.decontam.build_reference_hashes kind 'images', staged by
data_engine/decontam/stage_corn_pro_test.py) build_shards' dedup drops the matching training records.

Route (the CORN-Pro counterpart of data_engine/fetch_lists/idrid_test_reference.py and fpdb_test_reference.py):
  1. the gate of the registry entry that declares the archive (assert_dataset_not_excluded, assert_dataset_approved); the
     archive must be the registered file: its bytes and sha256 (recomputed, with its md5) equal the registered download
     ref, its <archive>.done marker and a 'local' line of raw/corn_pro/download_log.jsonl (the file data_engine.download
     --local checked), and its bytes, sha256 and md5 equal the placement line of that log (the restricted record
     publishes no md5, so the registered ref carries none);
  2. the central directory only (names, sizes, CRCs; no member data): each subset's test image folder must hold exactly
     the expected 112 images, and every other file below a test folder must lie in one of its mask folders
     (test_images raises on drift);
  3. exactly those 224 members are read (zipfile checks each CRC) and written to REF_DIR/<member name>; copy_member
     refuses every other member (test and training masks, training images) before a byte of it is read. REF_DIR lies
     outside the adapter's roots (raw/corn_pro/subsets_*/, where data_engine/adapters/custom/corn_pro.py reads only
     train/ and raises on a test folder), so no adapter path reads the images. No file is written into the raw group
     besides them, so once they are deleted the group's raw fingerprint equals the compact cache's again;
  4. the images are deleted by hand (literal paths) once the reference .npz is written and checked; --confirm-deleted
     then checks that no file is left below REF_DIR and that the group's raw fingerprint equals the compact cache's again
     (the images change it while they are on disk). The archive, the only other copy of the test images, goes with the
     group's raw release (data_engine.compact --release-raw corn_pro);
  5. every run appends one line to raw/corn_pro/download_log.jsonl (method 'reference_only': names count, bytes, sha256
     and CRC-32 per file, the user approval).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

from data_engine.fetch_lists import reference_only as R
from data_engine.guard import ComplianceError

SET_NAME = "corn_pro_test"
ENTRY = "corn_pro_ccm_cells"                  # the registry id of the TEST_SPLIT_SETS spec
ENTRIES = (ENTRY,)
GROUP_DIR = Path("/home/prachh/work/mmbu/raw/corn_pro")
REF_DIR = GROUP_DIR / "_reference_only" / SET_NAME
ARCHIVE = "CORN-Pro.zip"
# subset tag -> (test image folder in the archive, file-name prefix); the test masks lie in MASK_FOLDERS, never read
SUBSETS = {
    "CNsLCs": ("subsets_for_CNs_and_LCs_seg/test/images_CNsLCs", "CORN_Pro(CNs+LCs)_"),
    "SCs": ("subsets_for_SCs_seg/test/images_SCs", "CORN_Pro(SCs)_"),
}
MASK_FOLDERS = ("subsets_for_CNs_and_LCs_seg/test/labels_CNs", "subsets_for_CNs_and_LCs_seg/test/labels_LCs",
                "subsets_for_SCs_seg/test/labels_SCs")
TEST_FOLDERS = ("subsets_for_CNs_and_LCs_seg/test", "subsets_for_SCs_seg/test")
NUMBERS = range(449, 561)                     # _0449.._0560: the 112 test images of each subset (training: 0001..0448)
IMAGE_GLOB = "subsets_*/test/images_*/*.png"  # the images below REF_DIR (the build_reference_hashes 'images' glob)
TEST_IMAGE = re.compile(r"^(?:subsets_for_CNs_and_LCs_seg/test/images_CNsLCs/CORN_Pro\(CNs\+LCs\)|"
                        r"subsets_for_SCs_seg/test/images_SCs/CORN_Pro\(SCs\))_\d{4}\.png$")
APPROVAL = "user approval 2026-12-01 (docs/compliance.md section 4)"
MODULE = "data_engine.fetch_lists.corn_pro_test_reference"
PURPOSE = (f"reference-only: {SET_NAME} ({APPROVAL}): the official test images of both subsets, hashed as a reference "
           "set, then deleted; never trained on")
RULE = (f"subsets_*/test/images_*/CORN_Pro(<subset>)_0449..0560.png only (2 x {len(NUMBERS)} images); no test or "
        "training mask, no training image")


def member_names(subset: str | None = None) -> list[str]:
    """The expected test-image members (sorted), of one subset or of both."""
    return sorted(f"{folder}/{prefix}{n:04d}.png" for tag, (folder, prefix) in SUBSETS.items() if subset in (None, tag)
                  for n in NUMBERS)


def subset_of(name: str) -> str:
    """The subset tag of a test-image member name."""
    return next(tag for tag, (folder, _) in SUBSETS.items() if name.startswith(f"{folder}/"))


def test_images(names: list[str]) -> list[str]:
    """The test-image members (sorted) among the archive's FILE member names. Each subset's test image folder must hold
    exactly the expected images (raises ValueError on a missing, extra or duplicated member there), and every other file
    below a test folder must lie in one of its mask folders (raises ValueError on a file anywhere else, e.g. images moved
    to another folder); nothing outside the two image folders is ever selected."""
    image_dirs = tuple(f"{folder}/" for folder, _ in SUBSETS.values())
    got = sorted(n for n in names if n.startswith(image_dirs))
    want = member_names()
    if got != want:
        raise ValueError(f"test image folders: {len(got)} file members, expected {len(want)} "
                         f"({len(set(want) - set(got))} missing, {len(set(got) - set(want))} unexpected, "
                         f"{len(got) - len(set(got))} duplicated)")
    known = image_dirs + tuple(f"{m}/" for m in MASK_FOLDERS)
    stray = sorted(n for n in names if n.startswith(tuple(f"{t}/" for t in TEST_FOLDERS)) and not n.startswith(known))
    if stray:
        raise ValueError(f"{len(stray)} test-folder file members outside the image and mask folders, e.g. {stray[:2]}")
    return got


def registered_ref(entry: dict) -> dict:
    """The entry's one download ref that declares ARCHIVE: {ref, bytes, sha256}."""
    from data_engine.download import declared_name
    refs = [r for r in entry["source"].get("download", []) if declared_name(r) == ARCHIVE]
    if len(refs) != 1:
        raise SystemExit(f"{entry['id']}: {len(refs)} download refs declare {ARCHIVE}, expected 1")
    ref = refs[0]
    if not ref.get("bytes") or not ref.get("sha256"):
        raise SystemExit(f"{entry['id']}: the {ARCHIVE} ref registers no bytes / sha256")
    return {"ref": ref.get("ref"), "bytes": int(ref["bytes"]), "sha256": str(ref["sha256"])}


def archive_check(group_dir: Path = GROUP_DIR, ledger=None, entries=None) -> dict:
    """Route step 1: the gate of the entry declaring the archive and the archive's identity with the registered file
    (bytes and sha256 of the registered ref, the .done marker and a 'local' log line; bytes, sha256 and md5 of the
    placement log line). Returns {file, bytes, sha256, md5, entries}."""
    from data_engine.download import declared_name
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
    reg = registered_ref(entries[ENTRY])
    path = group_dir / "_downloads" / ARCHIVE
    assert_not_quarantined(path)
    if path.is_symlink() or not path.is_file():
        raise SystemExit(f"{path}: not a regular file")
    size = path.stat().st_size
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            sha.update(block)
            md5.update(block)
    sha, md5 = sha.hexdigest(), md5.hexdigest()
    if size != reg["bytes"] or sha != reg["sha256"]:
        raise SystemExit(f"{ARCHIVE}: {size} bytes, sha256 {sha[:12]}... differ from the registered ref "
                         f"({reg['bytes']} bytes, sha256 {reg['sha256'][:12]}...): not reading a different file")
    marker = path.with_name(path.name + ".done")
    done = json.loads(marker.read_text()) if marker.exists() else {}
    if done.get("bytes") != size or done.get("sha256") != sha:
        raise SystemExit(f"{ARCHIVE}: {size} bytes, sha256 {sha[:12]}... differ from {marker.name}: not reading a "
                         "different file than data_engine.download --local checked")
    logged = [(ln, f) for ln in R.log_lines(group_dir) for f in ln.get("files") or []
              if isinstance(f, dict) and f.get("file") == ARCHIVE]
    if not any(ln.get("method") == "local" and f.get("bytes") == size and f.get("sha256") == sha for ln, f in logged):
        raise SystemExit(f"{ARCHIVE}: no 'local' line of {group_dir / 'download_log.jsonl'} logs these bytes")
    if not any(f.get("md5") == md5 and f.get("bytes") == size and f.get("sha256") == sha for _, f in logged):
        raise SystemExit(f"{ARCHIVE}: md5 {md5[:12]}...: no line of {group_dir / 'download_log.jsonl'} records these "
                         "bytes, sha256 and md5 (the placement line)")
    return {"file": ARCHIVE, "bytes": size, "sha256": sha, "md5": md5, "entries": list(ENTRIES)}


def listing(group_dir: Path = GROUP_DIR, ledger=None, entries=None) -> dict:
    """Route steps 1-2 (central directory only, no member data): {archive, file_members, images, counts,
    selected_bytes, selected_compressed_bytes}."""
    arc = archive_check(group_dir, ledger, entries)
    with zipfile.ZipFile(group_dir / "_downloads" / ARCHIVE) as z:
        infos = [i for i in z.infolist() if not i.is_dir()]
    names = test_images([i.filename for i in infos])
    size = {i.filename: (i.file_size, i.compress_size) for i in infos}
    return {"archive": arc, "file_members": len(infos), "images": names,
            "counts": dict(Counter(subset_of(n) for n in names)),
            "selected_bytes": sum(size[n][0] for n in names),
            "selected_compressed_bytes": sum(size[n][1] for n in names)}


def copy_member(z: zipfile.ZipFile, name: str, ref_dir: Path) -> dict:
    """Write one test-image member to ref_dir/<name> (zipfile checks its CRC): {member, bytes, sha256, crc32}. Every
    member that is not an expected test image is refused before a byte of it is read."""
    if not TEST_IMAGE.match(name) or name not in member_names():
        raise ComplianceError(f"{name!r} is not a CORN-Pro test-image member: refused (test and training masks, training "
                              "images and every other member are never read)")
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


def receive(ref_dir: Path = REF_DIR, group_dir: Path = GROUP_DIR, ledger=None, entries=None,
            check_disk: bool = True) -> dict:
    """Copy the 224 test images into ref_dir (route steps 1-3) and append the run to group_dir/download_log.jsonl.
    Returns the log line; raises if the images below ref_dir are not exactly the expected ones afterwards."""
    from data_engine.guard import assert_not_quarantined
    assert_not_quarantined(ref_dir)
    lst = listing(group_dir, ledger, entries)
    if check_disk:
        from data_engine.download import check_budget
        check_budget(lst["selected_bytes"] / 1e9)
    with zipfile.ZipFile(group_dir / "_downloads" / ARCHIVE) as z:
        files = [copy_member(z, name, ref_dir) for name in lst["images"]]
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
    """{archive: {bytes, sha256, md5}}: bytes and sha256 of the archive's .done marker, md5 of the placement log line
    (no re-hash; receive checks them)."""
    marker = group_dir / "_downloads" / f"{ARCHIVE}.done"
    done = json.loads(marker.read_text()) if marker.exists() else {}
    md5 = next((f.get("md5") for ln in R.log_lines(group_dir) for f in ln.get("files") or []
                if isinstance(f, dict) and f.get("file") == ARCHIVE and f.get("md5")), None)
    return {ARCHIVE: {"bytes": done.get("bytes"), "sha256": done.get("sha256"), "md5": md5}}


def confirm_deleted(ref_dir: Path = REF_DIR, group_dir: Path = GROUP_DIR, entries: tuple[str, ...] = ENTRIES) -> dict:
    """After the deletion by hand: no file may be left below ref_dir, and the group's raw fingerprint should equal the
    compact cache's again (reference_only.confirm_deleted). Logged either way; raises when a file is left."""
    return R.confirm_deleted(ref_dir, group_dir, entries, ENTRY, MODULE, PURPOSE)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--list", action="store_true", help="central directory only: counts and bytes, no member data")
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
                "selected_compressed_bytes": lst["selected_compressed_bytes"],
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
