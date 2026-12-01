"""Receive the official TEST images of the SARS-CoV-2 CT-scan dataset (the files of the authors' test list) into a
reference-only folder for the reference set sars_cov2_ct_test (hash only, never trained on; docs/compliance.md section 4,
user approval 2026-12-01).

  uv run python -m data_engine.fetch_lists.sars_cov2_ct_test_reference --list             # lists and directory only
  uv run python -m data_engine.fetch_lists.sars_cov2_ct_test_reference                    # copy the 496 test images
  uv run python -m data_engine.fetch_lists.sars_cov2_ct_test_reference --confirm-deleted  # after the deletion by hand

The release (registry sars_cov2_ct, download_group sars_cov2_ct: Kaggle plameneduardo/sarscov2-ctscan-dataset version 2)
is fetched by `data_engine.download sars_cov2_ct --force-released` once a person has stamped the ledger row: the authors'
two split lists (imdsTrain_SARS.mat, imdsTest_SARS.mat; http refs pinned to the authors' commit, bytes and sha256
checked) into raw/sars_cov2_ct/_downloads/, and the Kaggle archive, extracted into raw/sars_cov2_ct/_fetch/kaggle/
{COVID,non-COVID}/ by fetchers.kaggle_fetch (its .done marker and the download_log line carry the archive's sha256). The
496 test-list images (250 COVID, 246 non-COVID) lie there beside the training images: the adapter
(data_engine/adapters/custom/sars_cov2_ct.py) decides the split from the two lists and file sizes only and never opens
one. The authors split slices, not patients, so the training list holds other slices of the test patients; with the
test images hashed as a reference set (data_engine.decontam.build_reference_hashes kind 'images', staged by
data_engine/decontam/stage_sars_cov2_ct_test.py), build_shards' dedup drops the training near-duplicate groups that match
them.

Route (the sars_cov2_ct counterpart of data_engine/fetch_lists/corn_pro_test_reference.py; here the images come from the
extracted release, not from an archive):
  1. the gate of the registry entry (assert_dataset_not_excluded, assert_dataset_approved), the raw group not released,
     and the identity of what data_engine.download wrote: each split list equals its registered http ref (bytes and
     sha256, recomputed), its .done marker and a download_log line; the extraction carries kaggle_fetch's .done marker
     for the registered Kaggle ref with the archive's sha256 (a marker from before 2026-12-01 holds none and is refused),
     and a download_log line of method 'kaggle' logs the same archive bytes and sha256;
  2. the two lists and the directory only (no image byte): the adapter's own readers and checks (read_split_lists: the
     authors' datastores, disjoint, no file twice; check_lists: every published number named, expected_list_counts;
     list_images: the class folders, names and numbering), every file of the release on a list with the list's byte
     size (a stat), and the test-list files all on disk, exactly expected_list_counts['test'] per class folder
     (test_images raises on any drift);
  3. exactly those files are read (a byte copy, sha256 while it streams, the list's byte size) and written to
     REF_DIR/<class folder>/<file name>; copy_image refuses every other file (a training-list image, anything off the
     lists) before a byte of it is read. REF_DIR lies beside, not below, the adapter's root (raw/sars_cov2_ct/
     _fetch/kaggle/), so no adapter path reads the copies, and nothing else is written into the raw group;
  4. the copies are deleted by hand (literal paths) once the reference .npz is written and checked; --confirm-deleted
     then checks that no file is left below REF_DIR and logs the group's raw fingerprint (the copies change it while
     they are on disk, so the cache is compacted after the deletion). The originals stay in the extraction, unread,
     until the group's raw release after compaction (data_engine.compact --release-raw sars_cov2_ct);
  5. every run appends one line to raw/sars_cov2_ct/download_log.jsonl (method 'reference_only': the user approval, the
     identity of step 1, names count, names_sha256, bytes and sha256 per file). The stager reads the expected names
     from the last copy line (received_names), so they stay known after the copies and the raw files are gone.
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

SET_NAME = "sars_cov2_ct_test"
ENTRY = "sars_cov2_ct"                        # the registry id of the TEST_SPLIT_SETS spec
ENTRIES = (ENTRY,)
GROUP_DIR = Path("/home/prachh/work/mmbu/raw/sars_cov2_ct")
REF_DIR = GROUP_DIR / "_reference_only" / SET_NAME
IMAGE_GLOB = "*/*.png"                        # the images below REF_DIR (the build_reference_hashes 'images' glob)
TEST_IMAGE = re.compile(r"^(?:COVID/Covid|non-COVID/Non-Covid) \([1-9]\d*\)\.png$")
APPROVAL = "user approval 2026-12-01 (docs/compliance.md section 4)"
MODULE = "data_engine.fetch_lists.sars_cov2_ct_test_reference"
PURPOSE = (f"reference-only: {SET_NAME} ({APPROVAL}): the official test images of the authors' test list, hashed as a "
           "reference set, then deleted; never trained on")
RULE = ("the files of the authors' test list imdsTest_SARS.mat only (COVID/'Covid (<n>).png', non-COVID/'Non-Covid "
        "(<n>).png'; adapter_args.expected_list_counts.test per folder); no training-list image, no other file")


def names_sha256(names: list[str]) -> str:
    """sha256 of the sorted names joined by newlines."""
    return hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def registered_lists(entry: dict) -> dict[str, dict]:
    """{split: {path, ref, bytes, sha256}}: each datastore of adapter_args.split_datastores with the one http download ref
    that data_engine.download saves under that path (_downloads/<file name of the ref>)."""
    from data_engine.download import _filename
    out = {}
    for split, rel in sorted(entry["adapter_args"]["split_datastores"].items()):
        refs = [r for r in entry["source"].get("download", []) if str(r.get("method", "http")).lower() == "http"
                and f"_downloads/{_filename(r)}" == rel]
        if len(refs) != 1:
            raise SystemExit(f"{entry['id']}: {len(refs)} http download refs save {rel}, expected 1")
        ref = refs[0]
        if not ref.get("bytes") or not ref.get("sha256"):
            raise SystemExit(f"{entry['id']}: the ref of {rel} registers no bytes / sha256")
        out[split] = {"path": rel, "ref": str(ref["ref"]), "bytes": int(ref["bytes"]), "sha256": str(ref["sha256"])}
    return out


def kaggle_ref(entry: dict) -> str:
    """The entry's one Kaggle download ref (owner/slug/version)."""
    refs = [str(r["ref"]) for r in entry["source"].get("download", []) if str(r.get("method")).lower() == "kaggle"]
    if len(refs) != 1:
        raise SystemExit(f"{entry['id']}: {len(refs)} kaggle download refs, expected 1")
    return refs[0]


def raw_check(group_dir: Path = GROUP_DIR, ledger=None, entries=None) -> dict:
    """Route step 1: the gate of the entry, the raw group on disk (not released), the split lists equal to their
    registered refs, .done markers and download_log lines, and the Kaggle extraction's archive sha256 (kaggle_fetch's
    .done marker = a 'kaggle' download_log line). Returns {lists, kaggle, entries}."""
    from data_engine.adapters.core import RAW_RELEASED
    from data_engine.adapters.custom.sars_cov2_ct import KAGGLE_MARKER
    from data_engine.guard import assert_dataset_not_excluded, assert_not_quarantined
    from data_engine.registry.ledger import assert_dataset_approved, load_entries, load_ledger
    ledger = load_ledger() if ledger is None else ledger
    entries = load_entries() if entries is None else entries
    entry = entries[ENTRY]
    assert_dataset_not_excluded(entry["name"])
    assert_dataset_approved(ENTRY, ledger, entries)
    if entry["source"].get("download_group") != group_dir.name:
        raise SystemExit(f"{ENTRY}: download group {entry['source'].get('download_group')!r}, not {group_dir.name!r}")
    assert_not_quarantined(group_dir)
    if (group_dir / RAW_RELEASED).exists() or not group_dir.is_dir():
        raise SystemExit(f"{group_dir}: raw files released or absent; fetch the release first "
                         f"(data_engine.download {ENTRY} --force-released, after the ledger stamp)")
    logged = [f for ln in R.log_lines(group_dir) for f in ln.get("files") or [] if isinstance(f, dict)]
    lists = {}
    for split, reg in registered_lists(entry).items():
        path = group_dir / reg["path"]
        if path.is_symlink() or not path.is_file():
            raise SystemExit(f"{path}: not a regular file (data_engine.download fetches the split lists)")
        size, sha = path.stat().st_size, _sha256(path)
        if size != reg["bytes"] or sha != reg["sha256"]:
            raise SystemExit(f"{path.name}: {size} bytes, sha256 {sha[:12]}... differ from the registered ref "
                             f"({reg['bytes']} bytes, sha256 {reg['sha256'][:12]}...): not reading a different list")
        done = _json(path.with_name(path.name + ".done"))
        if done.get("bytes") != size or done.get("sha256") != sha:
            raise SystemExit(f"{path.name}: differs from its .done marker: not the file data_engine.download fetched")
        if not any(f.get("file") == path.name and f.get("bytes") == size and f.get("sha256") == sha for f in logged):
            raise SystemExit(f"{path.name}: no line of {group_dir / 'download_log.jsonl'} logs these bytes and sha256")
        lists[split] = {"file": reg["path"], "bytes": size, "sha256": sha}
    kref = kaggle_ref(entry)
    marker = group_dir / entry["adapter_args"]["root"] / KAGGLE_MARKER
    done = _json(marker)
    if done.get("ref") != kref or not done.get("sha256") or not done.get("bytes"):
        raise SystemExit(f"{marker}: no archive sha256 for {kref} (a fetch from before 2026-12-01 records none; "
                         "fetch the release again)")
    if not any(f.get("method") == "kaggle" and f.get("ref") == kref and f.get("sha256") == done["sha256"]
               and f.get("bytes") == done["bytes"] for f in logged):
        raise SystemExit(f"{KAGGLE_MARKER}: no 'kaggle' line of {group_dir / 'download_log.jsonl'} logs archive sha256 "
                         f"{done['sha256'][:12]}...: not the extraction data_engine.download made")
    return {"lists": lists, "kaggle": {"ref": kref, "file": done.get("file"), "bytes": done["bytes"],
                                       "sha256": done["sha256"], "members": done.get("members")},
            "entries": list(ENTRIES)}


def release_table(group_dir: Path, entry: dict) -> tuple[dict[str, tuple[str, int]], dict[str, Path]]:
    """Route step 2 without the selection: ({'<class folder>/<file name>': (split, byte size)} of the authors' lists,
    {key: path} of the release on disk), with the adapter's own checks and a size check of every file (a stat). No image
    byte is read."""
    from data_engine.adapters.custom import sars_cov2_ct as A
    a = entry["adapter_args"]
    table = A.read_split_lists(group_dir, a["split_datastores"], a["list_folders"])
    A.check_lists(table, a["expected_list_counts"], a["expected_numbers"])
    folder_of = {native: folder for folder, native in a["folder_labels"].items()}
    on_disk = {f"{folder_of[native]}/{p.name}": p
               for native, _, p in A.list_images(group_dir / a["root"], dict(a["folder_labels"]), a["expected_numbers"])}
    for key, p in on_disk.items():
        if key not in table:
            raise SystemExit(f"{key} is on neither of the authors' lists")
        if p.stat().st_size != table[key][1]:
            raise SystemExit(f"{key} has {p.stat().st_size} bytes, the authors' {table[key][0]} list says {table[key][1]}")
    return table, on_disk


def test_images(table: dict[str, tuple[str, int]], on_disk, expected: dict) -> list[str]:
    """The test-list keys (sorted). Every one must be on disk, match TEST_IMAGE, and the class folders must hold exactly
    expected[folder] of them (raises ValueError otherwise); a training-list file is never selected."""
    keys = sorted(k for k, (split, _) in table.items() if split == "test")
    missing = [k for k in keys if k not in on_disk]
    if missing:
        raise ValueError(f"{len(missing)} test-list files are not on disk, e.g. {missing[:2]}")
    odd = [k for k in keys if not TEST_IMAGE.match(k)]
    if odd:
        raise ValueError(f"{len(odd)} test-list names outside the release's naming, e.g. {odd[:2]}")
    got, want = Counter(k.split("/")[0] for k in keys), Counter({f: int(n) for f, n in expected.items()})
    if got != want:
        raise ValueError(f"test list per class folder {dict(sorted(got.items()))}, expected {dict(sorted(want.items()))}")
    return keys


def listing(group_dir: Path = GROUP_DIR, ledger=None, entries=None) -> dict:
    """Route steps 1-2 (lists, markers, logs and directory only; no image byte): {raw, release_files, images, sizes,
    counts, selected_bytes, src_root}."""
    from data_engine.registry.ledger import load_entries
    entries = load_entries() if entries is None else entries
    ident = raw_check(group_dir, ledger, entries)
    entry = entries[ENTRY]
    table, on_disk = release_table(group_dir, entry)
    keys = test_images(table, on_disk, entry["adapter_args"]["expected_list_counts"]["test"])
    sizes = {k: table[k][1] for k in keys}
    return {"raw": ident, "release_files": len(on_disk), "images": keys, "sizes": sizes,
            "counts": dict(Counter(k.split("/")[0] for k in keys)), "selected_bytes": sum(sizes.values()),
            "src_root": str(group_dir / entry["adapter_args"]["root"])}


def copy_image(src_root: Path, key: str, ref_dir: Path, allowed: dict[str, int]) -> dict:
    """Copy one test-list image src_root/<key> to ref_dir/<key> (sha256 while it streams; the bytes read must equal the
    list's byte size): {file, bytes, sha256}. Every file that is not on the test list (allowed: {key: byte size}) is
    refused before a byte of it is read."""
    from data_engine.guard import assert_not_quarantined
    if not TEST_IMAGE.match(key) or key not in allowed:
        raise ComplianceError(f"{key!r} is not on the authors' test list: refused (training-list images and every other "
                              "file are never read here)")
    src = src_root / key
    assert_not_quarantined(src)
    if src.is_symlink() or not src.is_file():
        raise SystemExit(f"{src}: not a regular file")
    out = ref_dir / key
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    h, n = hashlib.sha256(), 0
    with open(src, "rb") as f, open(tmp, "wb") as dst:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
            dst.write(block)
            n += len(block)
    if n != allowed[key]:
        tmp.unlink()
        raise ValueError(f"{key}: {n} bytes read, the test list says {allowed[key]}")
    tmp.replace(out)
    return {"file": key, "bytes": n, "sha256": h.hexdigest()}


def images_on_disk(ref_dir: Path = REF_DIR) -> list[str]:
    """Paths of the test images below ref_dir (<class folder>/<file name>)."""
    return R.images_on_disk(ref_dir, IMAGE_GLOB)


def receive(ref_dir: Path = REF_DIR, group_dir: Path = GROUP_DIR, ledger=None, entries=None,
            check_disk: bool = True) -> dict:
    """Copy the test-list images into ref_dir (route steps 1-3) and append the run to group_dir/download_log.jsonl.
    Returns the log line; raises if the images below ref_dir are not exactly the selected ones afterwards."""
    from data_engine.guard import assert_not_quarantined
    assert_not_quarantined(ref_dir)
    lst = listing(group_dir, ledger, entries)
    if check_disk:
        from data_engine.download import check_budget
        check_budget(lst["selected_bytes"] / 1e9)
    src_root = Path(lst["src_root"])
    files = [copy_image(src_root, key, ref_dir, lst["sizes"]) for key in lst["images"]]
    on_disk = images_on_disk(ref_dir)
    line = {"dataset_id": ENTRY, "group": group_dir.name, "method": "reference_only", "event": "reference_only_copy",
            "purpose": PURPOSE, "approval": APPROVAL, "module": MODULE, "dest": str(ref_dir), "rule": RULE,
            "raw": lst["raw"], "release_files": lst["release_files"], "names_count": len(files),
            "counts": lst["counts"], "bytes": sum(f["bytes"] for f in files), "names_sha256": names_sha256(lst["images"]),
            "files": files, "images_on_disk": len(on_disk), "human_actions": [], "skipped": [], "flags": [],
            "deferred": [], "time": R.now()}
    R.log(group_dir, line)
    if on_disk != lst["images"]:
        raise SystemExit(f"{len(set(lst['images']) - set(on_disk))} selected images missing below {ref_dir} "
                         f"({len(set(on_disk) - set(lst['images']))} unexpected)")
    return line


def received_line(group_dir: Path = GROUP_DIR) -> dict:
    """The last copy line this module logged (raises when none is logged or its file list disagrees with it)."""
    line = R.last_event(group_dir, MODULE, "reference_only_copy")
    if line is None:
        raise SystemExit(f"no {SET_NAME} copy is logged in {group_dir / 'download_log.jsonl'}: receive the images first")
    names = [f.get("file") for f in line.get("files") or []]
    if len(names) != line.get("names_count") or names_sha256(names) != line.get("names_sha256"):
        raise SystemExit(f"{group_dir / 'download_log.jsonl'}: the logged {SET_NAME} copy's file list disagrees with its "
                         "names_count / names_sha256")
    return line


def received_names(group_dir: Path = GROUP_DIR) -> list[str]:
    """The test images' paths below REF_DIR (sorted), as the last copy line lists them."""
    return sorted(f["file"] for f in received_line(group_dir)["files"])


def confirm_deleted(ref_dir: Path = REF_DIR, group_dir: Path = GROUP_DIR, entries: tuple[str, ...] = ENTRIES) -> dict:
    """After the deletion by hand: no file may be left below ref_dir (reference_only.confirm_deleted: logged either way,
    raises when a file is left; it also logs whether the group's raw fingerprint equals the compact cache's)."""
    return R.confirm_deleted(ref_dir, group_dir, entries, ENTRY, MODULE, PURPOSE)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--list", action="store_true", help="lists and directory only: counts and bytes, no image byte")
    g.add_argument("--confirm-deleted", action="store_true", help="after the deletion by hand: nothing left in REF_DIR")
    a = ap.parse_args(argv)
    if a.confirm_deleted:
        print(json.dumps(confirm_deleted()))
        return 0
    if a.list:
        lst = listing()
        line = {"dataset_id": ENTRY, "group": GROUP_DIR.name, "method": "reference_only",
                "event": "reference_only_listing", "purpose": PURPOSE, "approval": APPROVAL, "module": MODULE,
                "rule": RULE, "raw": lst["raw"], "release_files": lst["release_files"], "names_count": len(lst["images"]),
                "counts": lst["counts"], "selected_bytes": lst["selected_bytes"],
                "names_sha256": names_sha256(lst["images"]), "time": R.now()}
        R.log(GROUP_DIR, line)
        print(json.dumps(line))
        return 0
    line = receive()
    print(json.dumps({k: v for k, v in line.items() if k not in ("files", "human_actions", "skipped", "flags",
                                                                 "deferred")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
