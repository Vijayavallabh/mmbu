"""Build the RIM-ONE DL member list (fetch_config.yaml rimone_dl.gdrive.include_from).

  uv run python -m data_engine.fetch_lists.rimone_dl_members     # writes rimone_dl_members.json beside it

Not run: the ledger row of rimone_dl is pending, for the user's rejection (registered 2026-12-01; user decision of
2026-12-02, registry license.needs_human). build() checks the row first (registry.ledger.assert_dataset_approved) and
refuses before any request while it is not approved.

Read: only the end records and the central directory of RIM-ONE_DL_images.zip (the Drive file of the registry entry's
source.download), by HTTP range requests on drive.usercontent.google.com (fetchers.gdrive_file_source): member names,
sizes and CRC-32s, no member data. The README: 'This ZIP file contains the two variants of the dataset (partitioned
randomly and by hospital)'; each variant has a training and a test set (paper, Evaluation Framework), and the class
folders are 'normal' and 'glaucoma' (the repository's generate_dir_binary_masks.py).

Selected: ONE copy (the by-hospital training copy) of every image that is in the TRAINING set of BOTH partitions, so
no image of either official test set is used. Never selected: any test-set member, and the second (random-partition)
copy of a selected image. The two copies of every image (one per partition) are matched by file name; they must agree
on class, size and CRC-32, otherwise the build raises. Test-set members are read by name only, to exclude them: their
names are not written to the list (only their counts).

Layout rules (a member that fits none raises, before anything is requested): <prefix>/<partition>/<split>/<class>/<file>
with one fixed <prefix> (possibly empty); <partition> is the folder whose name contains 'random' or 'hospital' (case
ignored), <split> a training folder (train, training, train_set, training_set) or a test folder (test, testing,
test_set, testing_set), <class> 'normal' or 'glaucoma' (case ignored) and <file> a .png. Folder entries, '__MACOSX/'
members and '.DS_Store' / 'Thumbs.db' files are ignored and counted.
Checks against the paper (Fumero Batista et al. 2020, doi:10.5566/ias.2346, Evaluation Framework and Table 1):
  * by hospital, training = the HUC images, '195 normal and 116 glaucoma'; test = HUMS + HCSC, '118 normal and 56
    glaucoma' (PAPER_COUNTS);
  * both partitions hold the same images (485: 313 normal, 172 glaucoma) with the same class, each image once;
  * version prefixes (Table 1: v1 = HCSC, HUMS; v2 = HUC, HUMS; v3 = HUC): no 'r1' image in the by-hospital training
    set (HUC) and no 'r3' image in its test set; a violation means the partitions were misread.
The random partition's training share (70:30 in the paper) and the size of the intersection are reported.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import zipfile
from collections import Counter
from pathlib import Path

DATASET = "rimone_dl"
OUT = Path(__file__).with_name("rimone_dl_members.json")
DRIVE_FILE_ID = "1teYi_smpLiNZNJcTWdxXgKKLW2fkUQr4"          # RIM-ONE_DL_images.zip (README: https://bit.ly/rim-one-dl-images)
CLASSES = ("glaucoma", "normal")
TRAIN_DIRS = {"train", "training", "train_set", "training_set"}
TEST_DIRS = {"test", "testing", "test_set", "testing_set"}
JUNK_FILES = {".ds_store", "thumbs.db"}
VERSION = re.compile(r"^(r[123])[_-]", re.I)
# Paper, Evaluation Framework: the by-hospital partition's training (HUC) and test (HUMS + HCSC) sets, per class.
PAPER_COUNTS = {("train", "normal"): 195, ("train", "glaucoma"): 116, ("test", "normal"): 118, ("test", "glaucoma"): 56}


def classify(name: str) -> tuple | None:
    """(prefix, partition, split, class, file) of one member; None for a folder or junk member; raises on any other."""
    if name.endswith("/") or name.startswith("__MACOSX/") or name.rsplit("/", 1)[-1].lower() in JUNK_FILES:
        return None
    parts = name.split("/")
    if len(parts) < 4 or ".." in parts or not parts[-1].lower().endswith(".png"):
        raise ValueError(f"unexpected member {name!r}")
    pdir, sdir, cdir = parts[-4].lower(), parts[-3].lower(), parts[-2].lower()
    partition = "random" if "random" in pdir else "hospital" if "hospital" in pdir else None
    split = "train" if sdir in TRAIN_DIRS else "test" if sdir in TEST_DIRS else None
    if partition is None or split is None or cdir not in CLASSES or ("random" in pdir and "hospital" in pdir):
        raise ValueError(f"unexpected member {name!r}")
    return "/".join(parts[:-4]), partition, split, cdir, parts[-1]


def select(members: list[tuple[str, int, int]], paper_counts: dict | None = PAPER_COUNTS) -> tuple[list[str], dict, dict]:
    """members [(member name, size, crc32)] -> (sorted members to fetch, {file: image info}, counts)."""
    seen: dict[str, dict[str, tuple]] = {"random": {}, "hospital": {}}       # partition -> file -> (split, class, ...)
    prefixes, junk = set(), 0
    for name, size, crc in members:
        c = classify(name)
        if c is None:
            junk += not name.endswith("/")
            continue
        prefix, partition, split, cls, fname = c
        prefixes.add(prefix)
        if fname in seen[partition]:
            raise ValueError(f"{fname}: listed twice in the {partition} partition "
                             f"({seen[partition][fname][0]}/{seen[partition][fname][1]} and {split}/{cls})")
        seen[partition][fname] = (split, cls, name, int(size), int(crc))
    if len(prefixes) > 1:
        raise ValueError(f"members under several root folders {sorted(prefixes)[:3]}")
    counts: dict = {"junk_members": junk}
    for partition, files in seen.items():
        c = Counter((v[0], v[1]) for v in files.values())
        if not all(c[(s, k)] for s in ("train", "test") for k in CLASSES):
            raise ValueError(f"{partition} partition: a training or test class folder is missing or empty {dict(c)}")
        counts[partition] = {f"{s}:{k}": c[(s, k)] for s in ("train", "test") for k in CLASSES}
    if set(seen["random"]) != set(seen["hospital"]):
        only = sorted(set(seen["random"]) ^ set(seen["hospital"]))
        raise ValueError(f"the two partitions hold different images ({len(only)}, e.g. {only[:3]})")
    differ = sorted(f for f in seen["random"] if seen["random"][f][1] != seen["hospital"][f][1])
    if differ:
        raise ValueError(f"{len(differ)} image(s) with a different class in the two partitions, e.g. {differ[:3]}")
    differ = sorted(f for f in seen["random"] if seen["random"][f][3:] != seen["hospital"][f][3:])
    if differ:                                      # the same name must be the same bytes in both partitions
        raise ValueError(f"{len(differ)} image(s) whose two copies differ in size or CRC-32, e.g. {differ[:3]}; the "
                         "same image cannot be confirmed")
    if paper_counts is not None:
        got = {f"{s}:{k}": n for (s, k), n in paper_counts.items()}
        if counts["hospital"] != got:
            raise ValueError(f"by-hospital counts {counts['hospital']} differ from the paper's {got}")
    versions = Counter()
    for fname, (split, cls, *_rest) in seen["hospital"].items():
        m = VERSION.match(fname)
        v = m.group(1).lower() if m else "none"
        versions[f"{split}:{v}"] += 1
    if versions["train:r1"] or versions["test:r3"]:
        raise ValueError(f"version prefixes contradict the paper's Table 1 (r1 = HCSC/HUMS only, r3 = HUC only) in the "
                         f"by-hospital partition: {dict(versions)}")
    counts["hospital_version_prefixes"] = dict(sorted(versions.items()))
    images, keep = {}, []
    for fname in sorted(seen["hospital"]):
        hs, cls, hname, hsize, hcrc = seen["hospital"][fname]
        rs, _, rname, rsize, rcrc = seen["random"][fname]
        if hs != "train" or rs != "train":
            continue
        if (hsize, hcrc) != (rsize, rcrc):
            raise ValueError(f"{fname}: the two training copies differ (size/CRC-32 {hsize}/{hcrc:08x} vs "
                             f"{rsize}/{rcrc:08x}); the same image cannot be confirmed")
        images[fname] = {"label": cls, "member": hname, "random_member": rname, "bytes": hsize, "crc32": f"{hcrc:08x}"}
        keep.append(hname)
    both = Counter(v["label"] for v in images.values())
    counts["both_training_sets"] = {k: both[k] for k in CLASSES}
    counts["both_training_sets_total"] = len(images)
    counts["images_total"] = len(seen["hospital"])
    return sorted(keep), images, counts


def document(members: list[tuple[str, int, int]], source: dict, paper_counts: dict | None = PAPER_COUNTS) -> dict:
    """The JSON written to OUT (also used by the tests): the members to fetch, the per-image record and the counts."""
    keep, images, counts = select(members, paper_counts)
    return {"group": DATASET, **source,
            "rule": "one copy (the by-hospital training copy) of every image in the TRAINING set of BOTH official "
                    "partitions (random and by hospital), matched by file name with equal class, size and CRC-32; "
                    "never a test-set member or the second copy",
            "counts": counts, "n_members": len(keep),
            "sha256_of_names": hashlib.sha256("\n".join(keep).encode()).hexdigest(),
            "members": keep, "images": images, "built": time.strftime("%Y-%m-%dT%H:%M:%S")}


def build(ledger: dict | None = None, entries: dict | None = None, source=None) -> dict:
    """Read the approved archive's central directory and select. Refuses (ComplianceError) before any request unless
    the ledger row of rimone_dl is approved with unchanged terms. `source` (tests) replaces fetchers.gdrive_file_source."""
    from data_engine.registry.ledger import assert_dataset_approved, load_entries
    assert_dataset_approved(DATASET, ledger, entries)
    entries = load_entries() if entries is None else entries
    refs = [r for r in entries[DATASET]["source"].get("download", []) if r.get("method") == "gdrive"]
    if len(refs) != 1 or DRIVE_FILE_ID not in str(refs[0].get("ref")):
        raise SystemExit(f"{DATASET}: expected one gdrive ref to Drive file {DRIVE_FILE_ID}, found {refs}")
    from data_engine.fetchers import _RangeFile, gdrive_file_source
    fetch, size = (source or gdrive_file_source)(refs[0]["ref"])
    with zipfile.ZipFile(_RangeFile(size, fetch)) as z:
        infos = z.infolist()
    members = [(i.filename, i.file_size, i.CRC) for i in infos]
    return document(members, {"source": refs[0]["ref"], "archive_bytes": size, "archive_members": len(infos)})


def main() -> int:
    data = build()
    OUT.write_text(json.dumps(data, indent=0) + "\n")
    print(json.dumps({k: v for k, v in data.items() if k not in ("members", "images")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
