"""Receive the IDRiD official testing-set IMAGES of both parts into a reference-only folder for the reference set
idrid_test (hash only, never trained on; docs/compliance.md section 4, user approval 2026-11-27).

  uv run python -m data_engine.fetch_lists.idrid_test_reference --list             # central directories only
  uv run python -m data_engine.fetch_lists.idrid_test_reference                    # copy the 130 testing images
  uv run python -m data_engine.fetch_lists.idrid_test_reference --confirm-deleted  # after the deletion by hand

'A. Segmentation.zip' and 'B. Disease Grading.zip' (IEEE DataPort doi:10.21227/H25W98; registry idrid_segmentation and
idrid_dr_grading / idrid_dme_grading, download_group idrid) lie in raw/idrid/_downloads/, checked and extracted by
`data_engine.download --local` (training members only: fetch_config idrid.extract skips every Testing member). Each
archive also packs its part's official testing set (Set-B): 27 'A. Segmentation' and 103 'B. Disease Grading' fundus
images, next to groundtruth masks and a testing-labels CSV that are never read. The two parts share photographs under
different numbering (60 of the 81 segmentation photographs are copies of grading photographs; others appear only as
same-eye re-takes or not at all), so a training image of one part can be a testing image of the other; with the
testing images hashed as a reference set (data_engine.decontam.build_reference_hashes kind 'images', staged by
data_engine/decontam/stage_idrid_test.py), build_shards' dedup drops such training images.

Route (the local-archive counterpart of data_engine/fetch_lists/arcade_test_reference.py):
  1. the gate of every registry entry that declares the archive (assert_dataset_not_excluded, assert_dataset_approved);
     the archive must be the file that data_engine.download --local checked: its bytes and sha256 (recomputed) equal its
     <archive>.done marker and a 'local' line of raw/idrid/download_log.jsonl;
  2. the central directory only (names, sizes, CRCs; no member data): the part's testing-set image folder must hold
     exactly the expected images, '<part>/1. Original Images/b. Testing Set/IDRiD_<n>.jpg' with n = 55..81 for
     A. Segmentation and 001..103 for B. Disease Grading (test_images raises on drift);
  3. exactly those 130 members are read (zipfile checks each CRC) and written to REF_DIR/<member name>; copy_member
     refuses every other member (groundtruth masks, the labels CSVs, training and licence members). The part folder
     stays in the path because file names repeat across folders (B's Set-B 'IDRiD_001.jpg' ... are also Set-A names).
     REF_DIR lies outside both adapter roots (raw/idrid/'A. Segmentation', raw/idrid/'B. Disease Grading'), so no
     adapter path reads the images;
  4. the images are deleted by hand (literal paths) once the reference .npz is written and checked; --confirm-deleted
     then checks that no file is left below REF_DIR and that the group's raw fingerprint equals the compact caches'
     again (the images change it while they are on disk);
  5. every run appends one line to raw/idrid/download_log.jsonl (method 'reference_only': names count, bytes and sha256
     per file, the user approval).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

from data_engine.fetch_lists import reference_only as R
from data_engine.guard import ComplianceError

SET_NAME = "idrid_test"
ENTRY = "idrid_segmentation"                  # the registry id of the TEST_SPLIT_SETS spec
ENTRIES = ("idrid_segmentation", "idrid_dr_grading", "idrid_dme_grading")
GROUP_DIR = Path("/home/prachh/work/mmbu/raw/idrid")
REF_DIR = GROUP_DIR / "_reference_only" / SET_NAME
TEST_FOLDER = "1. Original Images/b. Testing Set"
# part folder -> (archive in raw/idrid/_downloads, registry entries declaring it, testing-set image numbers, digits)
PARTS = {
    "A. Segmentation": ("A. Segmentation.zip", ("idrid_segmentation",), range(55, 82), 2),
    "B. Disease Grading": ("B. Disease Grading.zip", ("idrid_dr_grading", "idrid_dme_grading"), range(1, 104), 3),
}
LABELS = {"A. Segmentation": "segmentation", "B. Disease Grading": "grading"}     # reference groups of the staged set
IMAGE_GLOB = f"*/{TEST_FOLDER}/*.jpg"         # the images below REF_DIR (the build_reference_hashes 'images' glob)
TEST_IMAGE = re.compile(r"^(A\. Segmentation|B\. Disease Grading)/1\. Original Images/b\. Testing Set/"
                        r"IDRiD_\d{2,3}\.jpg$")
APPROVAL = "user approval 2026-11-27 (docs/compliance.md section 4)"
MODULE = "data_engine.fetch_lists.idrid_test_reference"
PURPOSE = (f"reference-only: {SET_NAME} ({APPROVAL}): the official testing-set images of both parts, hashed as a "
           "reference set, then deleted; never trained on")
RULE = (f"<part>/{TEST_FOLDER}/IDRiD_<n>.jpg only (27 + 103 images); no groundtruth mask, no labels CSV, no training or "
        "licence member")


def member_names(part: str | None = None) -> list[str]:
    """The expected testing-set image members (sorted), of one part or of both."""
    return sorted(f"{p}/{TEST_FOLDER}/IDRiD_{n:0{w}d}.jpg" for p, (_, _, rng, w) in PARTS.items() if part in (None, p)
                  for n in rng)


def test_images(part: str, names: list[str]) -> list[str]:
    """The part's testing-set image members (sorted) among its archive's member names. The testing-set image folder must
    hold exactly the expected images (raises ValueError on a missing, extra or duplicated member there); nothing outside
    it is ever selected."""
    folder = f"{part}/{TEST_FOLDER}/"
    got = sorted(n for n in names if n.startswith(folder) and not n.endswith("/"))
    want = member_names(part)
    if got != want:
        raise ValueError(f"{part}: {len(got)} members in the testing-set image folder, expected {len(want)} "
                         f"({len(set(want) - set(got))} missing, {len(set(got) - set(want))} unexpected)")
    return got


def archive_check(part: str, group_dir: Path = GROUP_DIR, ledger=None, entries=None) -> dict:
    """Route step 1 for one part: the gate of the entries declaring its archive and the archive's identity with the
    file data_engine.download --local checked. Returns {file, bytes, sha256, entries}."""
    from data_engine.download import _hash, declared_name
    from data_engine.guard import assert_dataset_not_excluded, assert_not_quarantined
    from data_engine.registry.ledger import assert_dataset_approved, load_entries, load_ledger
    ledger = load_ledger() if ledger is None else ledger
    entries = load_entries() if entries is None else entries
    fname, eids, _, _ = PARTS[part]
    for eid in eids:
        entry = entries[eid]
        assert_dataset_not_excluded(entry["name"])
        assert_dataset_approved(eid, ledger, entries)
        if entry["source"].get("download_group") != group_dir.name or \
                fname not in {declared_name(r) for r in entry["source"].get("download", [])}:
            raise SystemExit(f"{eid}: does not declare {fname} in download group {group_dir.name}")
    path = group_dir / "_downloads" / fname
    assert_not_quarantined(path)
    if path.is_symlink() or not path.is_file():
        raise SystemExit(f"{path}: not a regular file")
    size, sha = path.stat().st_size, _hash(path, "sha256")
    marker = path.with_name(path.name + ".done")
    done = json.loads(marker.read_text()) if marker.exists() else {}
    if done.get("bytes") != size or done.get("sha256") != sha:
        raise SystemExit(f"{fname}: {size} bytes, sha256 {sha[:12]}... differ from {marker.name}: not reading a "
                         "different file than data_engine.download --local checked")
    logged = [f for ln in R.log_lines(group_dir) if ln.get("method") == "local" for f in ln.get("files") or []
              if isinstance(f, dict) and f.get("file") == fname]
    if not any(f.get("bytes") == size and f.get("sha256") == sha for f in logged):
        raise SystemExit(f"{fname}: no 'local' line of {group_dir / 'download_log.jsonl'} logs these bytes")
    return {"file": fname, "bytes": size, "sha256": sha, "entries": list(eids)}


def listing(group_dir: Path = GROUP_DIR, ledger=None, entries=None) -> dict:
    """Route steps 1-2 for both parts (no member data): {archives: [{file, bytes, sha256, entries, file_members,
    selected, selected_bytes, selected_compressed_bytes, names}], images, counts}."""
    archives, images = [], []
    for part in PARTS:
        arc = archive_check(part, group_dir, ledger, entries)
        with zipfile.ZipFile(group_dir / "_downloads" / arc["file"]) as z:
            infos = z.infolist()
        names = test_images(part, [i.filename for i in infos])
        size = {i.filename: (i.file_size, i.compress_size) for i in infos}
        arc.update(part=part, file_members=sum(not i.is_dir() for i in infos), selected=len(names),
                   selected_bytes=sum(size[n][0] for n in names),
                   selected_compressed_bytes=sum(size[n][1] for n in names), names=names)
        archives.append(arc)
        images += names
    return {"archives": archives, "images": sorted(images), "counts": {a["part"]: a["selected"] for a in archives}}


def copy_member(z: zipfile.ZipFile, name: str, ref_dir: Path) -> dict:
    """Write one testing-set image member to ref_dir/<name> (zipfile checks its CRC): {member, bytes, sha256, crc32}.
    Every member that is not an expected testing-set image is refused before a byte of it is read."""
    if not TEST_IMAGE.match(name) or name not in member_names():
        raise ComplianceError(f"{name!r} is not an IDRiD testing-set image member: refused (groundtruth masks, labels "
                              "and every other member are never read)")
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
    """Member names of the testing images below ref_dir."""
    return R.images_on_disk(ref_dir, IMAGE_GLOB)


def receive(ref_dir: Path = REF_DIR, group_dir: Path = GROUP_DIR, ledger=None, entries=None,
            check_disk: bool = True) -> dict:
    """Copy the 130 testing images into ref_dir (route steps 1-3) and append the run to group_dir/download_log.jsonl.
    Returns the log line; raises if the images below ref_dir are not exactly the expected ones afterwards."""
    from data_engine.guard import assert_not_quarantined
    assert_not_quarantined(ref_dir)
    lst = listing(group_dir, ledger, entries)
    if check_disk:
        from data_engine.download import check_budget
        check_budget(sum(a["selected_bytes"] for a in lst["archives"]) / 1e9)
    files = []
    for arc in lst["archives"]:
        with zipfile.ZipFile(group_dir / "_downloads" / arc["file"]) as z:
            files += [copy_member(z, name, ref_dir) for name in arc["names"]]
    on_disk = images_on_disk(ref_dir)
    line = {"dataset_id": ENTRY, "group": group_dir.name, "method": "reference_only", "event": "reference_only_copy",
            "purpose": PURPOSE, "approval": APPROVAL, "module": MODULE, "dest": str(ref_dir), "rule": RULE,
            "archives": [{k: a[k] for k in ("file", "bytes", "sha256", "entries", "file_members", "selected")}
                         for a in lst["archives"]],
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
    """{archive: {bytes, sha256}} as recorded by the archives' .done markers (no re-hash; receive checks them)."""
    out = {}
    for fname, *_ in PARTS.values():
        marker = group_dir / "_downloads" / f"{fname}.done"
        done = json.loads(marker.read_text()) if marker.exists() else {}
        out[fname] = {"bytes": done.get("bytes"), "sha256": done.get("sha256")}
    return out


def confirm_deleted(ref_dir: Path = REF_DIR, group_dir: Path = GROUP_DIR, entries: tuple[str, ...] = ENTRIES) -> dict:
    """After the deletion by hand: no file may be left below ref_dir, and the group's raw fingerprint should equal the
    compact caches' again (reference_only.confirm_deleted). Logged either way; raises when a file is left."""
    return R.confirm_deleted(ref_dir, group_dir, entries, ENTRY, MODULE, PURPOSE)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--list", action="store_true", help="central directories only: counts and bytes, no member data")
    g.add_argument("--confirm-deleted", action="store_true", help="after the deletion by hand: nothing left in REF_DIR")
    a = ap.parse_args(argv)
    if a.confirm_deleted:
        print(json.dumps(confirm_deleted()))
        return 0
    if a.list:
        lst = listing()
        line = {"dataset_id": ENTRY, "group": GROUP_DIR.name, "method": "reference_only",
                "event": "reference_only_listing", "purpose": PURPOSE, "approval": APPROVAL, "module": MODULE,
                "rule": RULE, "archives": [{k: v for k, v in x.items() if k != "names"} for x in lst["archives"]],
                "names_count": len(lst["images"]), "counts": lst["counts"],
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
