"""Build the FedBCa member list (fetch_config.yaml fedbca.extract.include_from), pass 2.

  uv run python -m data_engine.fetch_lists.fedbca_members     # writes fedbca_members.json beside it

Pass 1 (2026-11-26): data_engine.download fetched FedBCa.rar (Zenodo 13622759, md5 350e81f66ed67413438eac544f1be70c)
with an empty member list, so nothing was written and the archive was kept for review. This module then reads the RAR
headers only (member names and sizes; libarchive skips the member data) and the four Center<k>_label.xlsx spreadsheets
(the only non-image members), before any image is opened:
  members      500 files: Center<k>/Center<k>/T2WI/<case>.nii.gz (221 images), Center<k>/Center<k>/Annotation/<case>.nii.gz
               or <case>_<j>.nii.gz (275 tumour masks) and Center<k>/Center<k>/Center<k>_label.xlsx (4).
  split        no member name or folder and no spreadsheet column carries a train / test / validation designation
               (columns: label, image_name|image, mask_name|mask_new, Age (years), Gender, Pathological T stage,
               Pathological grade, Type of patient's tumor number), so the release has no official split (registry
               batch 4 item 4d) and every member is written; any such name makes this builder fail.
Pass 2 re-runs data_engine.download fedbca_muscle_invasion: the kept archive is extracted by this list and deleted.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

OUT = Path(__file__).with_name("fedbca_members.json")
RAR = Path("/home/prachh/work/mmbu/raw/fedbca/_downloads/FedBCa.rar")
MEMBER = re.compile(r"^Center([1-4])/Center\1/(?:(T2WI|Annotation)/(\d{2,3})(?:_\d{1,2})?\.nii\.gz|Center\1_label\.xlsx)$")
SPLIT_WORDS = re.compile(r"train|test|valid", re.I)


def build(names: list[str]) -> dict:
    """names: the archive's FILE member names -> member list document (raises on any split-named or unknown member)."""
    counts: Counter = Counter()
    for n in names:
        if SPLIT_WORDS.search(n):
            raise ValueError(f"split-named member {n!r}: the include list must be rebuilt from the split")
        m = MEMBER.match(n)
        if not m:
            raise ValueError(f"unexpected member {n!r}")
        counts[f"Center{m.group(1)}:{m.group(2) or 'label_xlsx'}"] += 1
    return {"group": "fedbca", "pass": 2, "archive": RAR.name,
            "rule": "no official split in the release (no train/test/validation name in any member or spreadsheet "
                    "column, read 2026-11-26), so every file member is written: T2WI images, tumour masks, label sheets",
            "counts": dict(sorted(counts.items())), "n_members": len(names), "members": sorted(names)}


def list_rar(path: Path) -> list[str]:
    import libarchive
    with libarchive.file_reader(str(path)) as arc:
        return [e.pathname for e in arc if e.isreg]


def main() -> int:
    data = build(list_rar(RAR))
    OUT.write_text(json.dumps(data, indent=1) + "\n")
    print(json.dumps({k: v for k, v in data.items() if k != "members"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
