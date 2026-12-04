"""Lists of the mouse-embryo high-frequency ultrasound entry (registry mouse_embryo_hfu_seg), built at registration.

  uv run python -m data_engine.fetch_lists.mouse_embryo_hfu_lists    # writes mouse_embryo_hfu_members.json and
                                                                     # mouse_embryo_hfu_biad686.json

Metadata only, so it runs before the ledger stamp:
1. mouse_embryo_hfu_members.json (fetch_config mouse_embryo_hfu.extract.include_from, range_members): the members of the
   S-BSST401 archive mouse_embryo_dataset.zip (1,962,457,845 bytes; BioStudies S-BSST401, 'Original submission (not
   curated)' of BioImage Archive S-BIAD686) that are ever requested: Segmentation_dataset/nii_train.zip (the official
   TRAINING volumes and masks) and ReadMe.txt. Read from the archive's end records and central directory by HTTP range
   requests; no member data. Segmentation_dataset/nii_test.zip (the official test set), Classification_dataset/ (552
   volumes of a later classification study that mixes automatic masks, mutant_names.txt) and macOS files are never
   listed, so their bytes are never requested.
2. mouse_embryo_hfu_biad686.json: the curated split of BioImage Archive S-BIAD686 (BioStudies files API, the 'Train-/
   Testset split' attribute of every file): 192 training volumes, 363 training masks (185 BODY, 178 BV, each naming its
   'source image') and the names of the 138 test files (50 volumes, 88 masks), which are never fetched. The adapter's
   member review checks the inner nii_train.zip against this list (round-5 ruling R4: the S-BSST401 zip is used only if
   its files map one to one onto the S-BIAD686 training split). test_overlap_exclude lists the training volumes whose
   acquisition date and embryo number (E<n>, letter ignored) also occur among the test volumes: possibly the same embryo
   on both sides of the official split, so they never train (module rule TEST_OVERLAP).
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
OUT_MEMBERS = HERE / "mouse_embryo_hfu_members.json"
OUT_SPLIT = HERE / "mouse_embryo_hfu_biad686.json"
ZIP_URL = "https://ftp.ebi.ac.uk/biostudies/fire/S-BSST/S-BSSTxxx401/S-BSST401/Files/mouse_embryo_dataset.zip"
ZIP_BYTES = 1962457845
FILES_API = "https://www.ebi.ac.uk/biostudies/api/v1/files/S-BIAD686?start=0&length=1000&metadata=true"
WANT = ("mouse_embryo_dataset/Segmentation_dataset/nii_train.zip", "mouse_embryo_dataset/ReadMe.txt")
NEVER = ("mouse_embryo_dataset/Segmentation_dataset/nii_test.zip",)
# <date>_<line>_..._E<n><letter>[_suffixes].nii: the last 'E<number>' token followed by a letter (or by '-', '_' or 'Mut')
EMBRYO = re.compile(r"(?:^|_)E(\d+)[a-zA-Z]?(?=[-_.]|Mut)")
TEST_OVERLAP = "a training volume whose (acquisition date, embryo number) also occurs among the official test volumes"


def embryo_key(name: str) -> tuple[str, str]:
    """(acquisition date, embryo number) of a volume file name, e.g. '20170619_En1_E12_Ex_E4b_Mut_reg.nii' ->
    ('20170619', '4'): the stage token (E12) comes first, the embryo token (E4b) last."""
    found = EMBRYO.findall(name)
    if not re.match(r"^\d{8}_", name) or not found:
        raise ValueError(f"no date / embryo token in {name!r}")
    return name[:8], found[-1]


def split_lists(rows: list[dict]) -> dict:
    """The S-BIAD686 lists (module docstring) from the BioStudies file rows; raises ValueError on drift."""
    imgs = [r for r in rows if r["Section"] == "StudyComponent-1"]
    masks = [r for r in rows if r["Section"] == "Annotations-1"]
    if len(imgs) + len(masks) != len(rows):
        raise ValueError("a file outside the image and annotation sections")
    for r in rows:
        split = r["Train-/Testset_split"]
        if split not in ("train", "test") or not r["path"].startswith(f"nii_{split}/"):
            raise ValueError(f"{r['path']}: split attribute {split!r} disagrees with its folder")
    by_path = {r["path"]: r for r in imgs}
    for m in masks:
        src = by_path.get(m.get("source_image"))
        if src is None or src["Train-/Testset_split"] != m["Train-/Testset_split"] or \
                m["Name"] != src["Name"].removesuffix(".nii") + f"_{m['label_type']}_labels.nii" or \
                m["path"].rsplit("/", 1)[0] != src["path"].rsplit("/", 1)[0]:
            raise ValueError(f"{m['path']}: does not pair with its source image {m.get('source_image')!r}")
    test_keys = {embryo_key(r["Name"]) for r in imgs if r["Train-/Testset_split"] == "test"}
    train_imgs = sorted((r for r in imgs if r["Train-/Testset_split"] == "train"), key=lambda r: r["path"])
    train_masks = sorted((r for r in masks if r["Train-/Testset_split"] == "train"), key=lambda r: r["path"])
    overlap = [r["path"] for r in train_imgs if embryo_key(r["Name"]) in test_keys]
    test = sorted(r["path"] for r in rows if r["Train-/Testset_split"] == "test")
    counts = {"train_volumes": len(train_imgs), "train_masks": dict(Counter(m["label_type"] for m in train_masks)),
              "train_volumes_with_body_mask": len({m["source_image"] for m in train_masks if m["label_type"] == "BODY"}),
              "test_files": len(test), "test_volumes": sum(r["Train-/Testset_split"] == "test" for r in imgs),
              "train_bytes": sum(r["Size"] for r in train_imgs + train_masks), "test_overlap_exclude": len(overlap)}
    return {"train_volumes": {r["path"]: {"bytes": r["Size"]} for r in train_imgs},
            "train_masks": {m["path"]: {"bytes": m["Size"], "label_type": m["label_type"],
                                        "source_image": m["source_image"]} for m in train_masks},
            "test_files": test, "test_overlap_exclude": overlap, "test_overlap_rule": TEST_OVERLAP, "counts": counts}


def outer_members(rows: list[dict]) -> dict:
    """The include list of the S-BSST401 zip from its central-directory rows [{name, bytes, csize, crc32}]."""
    by = {r["name"]: r for r in rows}
    missing = [n for n in WANT + NEVER if n not in by]
    if missing:
        raise ValueError(f"S-BSST401 zip lacks {missing}")
    return {"members": list(WANT), "member_facts": {n: {k: by[n][k] for k in ("bytes", "csize", "crc32")} for n in WANT},
            "never_requested": {n: {k: by[n][k] for k in ("bytes", "csize", "crc32")} for n in NEVER},
            "archive_entries": len(rows)}


def _zip_rows(attempts: int = 6) -> list[dict]:
    import time
    from data_engine.fetchers import _RangeFile, _http_size, _pinned_range
    for i in range(attempts):                            # ftp.ebi.ac.uk refuses connections now and then
        try:
            size = _http_size(ZIP_URL)
            break
        except OSError:
            if i == attempts - 1:
                raise
            time.sleep(30 * (i + 1))
    if size != ZIP_BYTES:
        raise SystemExit(f"{ZIP_URL}: {size} bytes, registered {ZIP_BYTES}: not listing a different file")
    with zipfile.ZipFile(_RangeFile(size, _pinned_range(ZIP_URL))) as z:
        return [{"name": i.filename, "bytes": i.file_size, "csize": i.compress_size, "crc32": f"{i.CRC:08x}"}
                for i in z.infolist()]


def _api_rows() -> list[dict]:
    req = urllib.request.Request(FILES_API, headers={"User-Agent": "mmbu-data-engine"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = json.loads(r.read())
    if data["recordsTotal"] != len(data["data"]):
        raise SystemExit("BioStudies returned a partial file list")
    return data["data"]


def main(argv: list[str]) -> int:
    """argv: optionally '--central-directory <json>', the archive's central directory as read earlier by range requests
    (a list of {name, bytes, csize, crc32}), for when ftp.ebi.ac.uk refuses connections (it does, for minutes at a time)."""
    if argv[:1] == ["--central-directory"]:
        rows = json.loads(Path(argv[1]).read_text())
    else:
        rows = _zip_rows()
    members = {"group": "mouse_embryo_hfu", "source": ZIP_URL, "archive_bytes": ZIP_BYTES,
               "read": "end records and central directory only (HTTP range requests), no member data",
               **outer_members(rows)}
    members["sha256_of_names"] = hashlib.sha256("\n".join(sorted(members["members"])).encode()).hexdigest()
    split = {"source": FILES_API, "study": "S-BIAD686", **split_lists(_api_rows())}
    OUT_MEMBERS.write_text(json.dumps(members, indent=1) + "\n")
    OUT_SPLIT.write_text(json.dumps(split, indent=0) + "\n")
    print(json.dumps({"members": members["members"], "counts": split["counts"],
                      "test_overlap_exclude": split["test_overlap_exclude"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
