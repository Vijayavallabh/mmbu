"""Build the TBX11K member list (fetch_config.yaml tbx11k.extract.include_from) AFTER the ledger stamp.

  uv run python -m data_engine.fetch_lists.tbx11k_members     # writes tbx11k_members.json beside it

TBX11K.zip (the authors' Google Drive file 1r-oNYTPiPCOUzSjChjCIYTdkjBTugqxR, 3,306,757,175 bytes, linked from
https://mmcheng.net/tb/ and github.com/yun-liu/Tuberculosis; registry tbx11k_cxr_class and tbx11k_tb_area, one download ref)
keeps the official training and validation images together in TBX11K/imgs/{health,sick,tb}/ (3,800 / 3,800 / 800 = train
3,000 / 3,000 / 600 + val 800 / 800 / 200, project page split table). Only the release's split list
TBX11K/lists/TBX11K_train.txt tells them apart, and it is member data, so it is read here, after the stamp. At registration
(2026-12-04) only the end records and the central directory were read: 13,119 entries, sha256 of the names in
central-directory order 5bac545a... (CD_NAMES_SHA256).

After the ledger gate (assert_download_allowed for tbx11k_cxr_class, whose 6,600 training images include tbx11k_tb_area's
600), this module reads the central directory again (entry count and name digest must equal the registered ones) and ONE
member, TBX11K/lists/TBX11K_train.txt (CRC-checked by zipfile), by HTTP range requests. The list holds the 6,600 images that
the training list names, plus TBX11K/README.md, TBX11K/lists/TBX11K_train.txt and TBX11K/annotations/json/TBX11K_train.json.
Never listed: the 1,800 validation images and TBX11K_val.* (the official validation split), imgs/test/ (3,302 challenge test
images, annotations unreleased), imgs/extra/ (images of other public sets), the all_* and trainval files, xml, code/ and the
PDF. A training-list line outside imgs/{health,sick,tb}, a repeated or absent image, per-folder counts other than
3,000 / 3,000 / 600, or a listed member that matches fetch_config tbx11k.extract.exclude raises. Until the list exists,
data_engine.download defers the archive ('include_from ... is not built yet').
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

OUT = Path(__file__).with_name("tbx11k_members.json")
GROUP = "tbx11k"
ENTRY = "tbx11k_cxr_class"
ARCHIVE_BYTES = 3306757175
CD_ENTRIES = 13119
CD_NAMES_SHA256 = "5bac545a36521e5564b79b3d75f3c0d43c39005bee1c6a777f88de249e88a49e"   # names in central-directory order
TRAIN_LIST = "TBX11K/lists/TBX11K_train.txt"
DOCS = ("TBX11K/README.md", TRAIN_LIST, "TBX11K/annotations/json/TBX11K_train.json")
FOLDERS = {"health": "h", "sick": "s", "tb": "tb"}
FOLDER_COUNTS = {"health": 3800, "sick": 3800, "tb": 800}      # training + validation images in the archive
TRAIN_COUNTS = {"health": 3000, "sick": 3000, "tb": 600}       # project page split table, train
IMAGE = re.compile(r"^TBX11K/imgs/(health|sick|tb)/(h|s|tb)\d+\.png$")


def cd_digest(names: list[str]) -> str:
    return hashlib.sha256("\n".join(names).encode()).hexdigest()


def train_rels(text: str) -> list[str]:
    """'health/h1.png' per line of TBX11K_train.txt (a leading imgs/ or TBX11K/imgs/ and trailing fields are tolerated)."""
    rels = []
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split()[0].replace("\\", "/").split("/")
        if len(parts) < 2 or parts[-2] not in FOLDERS:
            raise ValueError(f"tbx11k: training-list line {line!r} is not an image of imgs/{{health,sick,tb}}")
        rels.append("/".join(parts[-2:]))
    if len(set(rels)) != len(rels):
        raise ValueError("tbx11k: the training list repeats an image")
    return rels


def select(names: list[str], train_text: str) -> tuple[list[str], dict]:
    files = {n for n in names if not n.endswith("/")}
    per = Counter()
    for n in files:
        parts = n.split("/")
        if len(parts) >= 4 and parts[:2] == ["TBX11K", "imgs"] and parts[2] in FOLDERS:
            m = IMAGE.match(n)
            if not m or FOLDERS[m.group(1)] != m.group(2):
                raise ValueError(f"tbx11k: unexpected member in an image folder: {n!r}")
            per[m.group(1)] += 1
    if dict(per) != FOLDER_COUNTS:
        raise ValueError(f"tbx11k: image folders hold {dict(per)}; registered {FOLDER_COUNTS}")
    missing = [d for d in DOCS if d not in files]
    if missing:
        raise ValueError(f"tbx11k: archive lacks {missing}")
    rels = train_rels(train_text)
    images = [f"TBX11K/imgs/{r}" for r in rels]
    absent = [n for n in images if n not in files or not IMAGE.match(n)]
    if absent:
        raise ValueError(f"tbx11k: {len(absent)} training-list images are not in the archive, e.g. {absent[:3]}")
    got = Counter(r.split("/")[0] for r in rels)
    if dict(got) != TRAIN_COUNTS:
        raise ValueError(f"tbx11k: training list counts {dict(got)}; expected {TRAIN_COUNTS}")
    keep = sorted(set(images) | set(DOCS))
    counts = {**{f"train:{k}": got[k] for k in FOLDERS}, "docs": len(DOCS),
              "skipped:validation_images": sum(FOLDER_COUNTS.values()) - len(rels),
              "skipped:other_files": len(files) - sum(FOLDER_COUNTS.values()) - len(DOCS)}
    return keep, counts


def build() -> dict:
    from data_engine.download import _excluded, _extract_cfg
    from data_engine.fetchers import _RangeFile, _pinned_range
    from data_engine.registry.ledger import assert_download_allowed, load_entries
    (ref,) = load_entries()[ENTRY]["source"]["download"]
    url = str(ref["ref"])
    assert_download_allowed(ENTRY, url)                  # before any request: an unstamped row stops here
    if int(ref["bytes"]) != ARCHIVE_BYTES:
        raise SystemExit(f"registry bytes {ref['bytes']} differ from the registered archive {ARCHIVE_BYTES}")
    with zipfile.ZipFile(_RangeFile(ARCHIVE_BYTES, _pinned_range(url))) as z:
        infos = z.infolist()
        names = [i.filename for i in infos]
        if len(names) != CD_ENTRIES or cd_digest(names) != CD_NAMES_SHA256:
            raise SystemExit(f"{url}: central directory changed since registration ({len(names)} entries)")
        text = z.read(TRAIN_LIST).decode("utf-8")      # the one member read here (CRC-checked)
    keep, counts = select(names, text)
    exclude = _extract_cfg(GROUP).get("exclude") or []
    hit = [n for n in keep if _excluded(n, exclude)]
    if hit:
        raise SystemExit(f"{len(hit)} listed members match {GROUP}.extract.exclude, e.g. {hit[:3]}")
    by = {i.filename: i for i in infos}
    return {"group": GROUP, "source": url, "archive_bytes": ARCHIVE_BYTES, "archive_members": len(names),
            "cd_names_sha256": CD_NAMES_SHA256,
            "rule": "the 6,600 images of TBX11K/lists/TBX11K_train.txt, that list, TBX11K_train.json and README.md; never the "
                    "validation images or TBX11K_val.*, imgs/test, imgs/extra, all_* or trainval files, xml, code or the PDF",
            "counts": counts, "n_members": len(keep), "compressed_bytes": sum(by[n].compress_size for n in keep),
            "sha256_of_names": hashlib.sha256("\n".join(keep).encode()).hexdigest(), "members": keep}


def main(argv: list[str] | None = None) -> int:
    data = build()
    OUT.write_text(json.dumps(data, indent=0) + "\n")
    print(f"{OUT.name}: {data['n_members']} members, {data['counts']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
