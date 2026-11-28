"""Build the RAM-H1200 allow list (fetch_config.yaml ram_h1200.hf.allow_from) from the Hugging Face file listing, after the
Metadata.xlsx centre check.

  uv run python -m data_engine.fetch_lists.ram_h1200_allow     # writes raw/ram_h1200/_fetch/hf/allow_ids.json

TokyoTechMagicYang/RAM-H1200-v1 (registry ram_h1200_hand_bones / ram_h1200_erosion_score / ram_h1200_jsn_score,
download_group ram_h1200). File NAMES are read with HfApi.dataset_info at the pinned revision. Checked 2026-11-28 at revision
4fd528bbf697dd5d7db293cbba0f849297ad536d: 38,421 files; Segmentation/{train,val,test} 793 / 140 / 267 images
JP_<centre>_P<patient>_<date>_<image>_<L|R>.bmp, and SvdH_Scoring/SvdH_{BE,JSN}_Scoring/{train,val,test}/<id>/ the same ids
(16 BE and 15 JSN joint crops each); no (centre, patient) pair in two splits.

Condition (batch-5 rank 68, user 'defaults' item 6: 'Check Metadata.xlsx for third-party image sources'; keep internal-site
images only): after the ledger download gate, and before any image is requested, Metadata.xlsx (40,787 bytes, one row per
radiograph: 'Mapped Image Stem' = the image id without the side, 'Center', 'LR', 'Normalized PatientID', ...) is fetched into
raw/ram_h1200/_precheck/Metadata.xlsx. Checked 2026-11-28: 790 rows = the 790 stems of the 1,200 images; centres SARC 368, HMCRD
346, SCGH 61, HU2 12, HU1 2, HU3 1 rows, all six internal (paper: six institutions in the Sapporo region of Japan), no
third-party row; every image's centre token equals its row's Center, its side is in the row's LR, and its patient number equals
the row's Normalized PatientID (numbered per centre: 45 numbers occur at two or more centres, so the group is centre + patient).

Rule: ids = the identifiers of Segmentation/train (which must equal those of both scoring train folders) whose centre token is
internal and whose Metadata.xlsx row names the same internal centre (793 at this revision). Nothing is written if a check fails or
if third-party rows are the majority of Metadata.xlsx. Expanded with fetch_config ram_h1200.hf.allow_templates the list selects
25,376 files (plus the eight allow_patterns files): none below a val/ or test/ folder.
"""
from __future__ import annotations

import json
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

REPO = "TokyoTechMagicYang/RAM-H1200-v1"
ENTRIES = ("ram_h1200_hand_bones", "ram_h1200_erosion_score", "ram_h1200_jsn_score")
INTERNAL = ("HMCRD", "SCGH", "SARC", "HU1", "HU2", "HU3")
ID = r"(?P<id>JP_(?P<centre>[A-Z0-9]+)_P(?P<patient>\d{4})_\d{8}_\d{4}_(?P<side>[LR]))"
PRECHECK = "_precheck"
EXPECTED = {"train": 793, "val": 140, "test": 267}
META_SHEET = "Sheet1"


def split_ids(files: list[str]) -> dict[str, dict[str, set[str]]]:
    """{'seg' | 'be' | 'jsn': {split: ids}} from repo file names."""
    out: dict[str, dict[str, set[str]]] = {"seg": {}, "be": {}, "jsn": {}}
    for s in ("train", "val", "test"):
        pats = {"seg": re.compile(rf"Segmentation/{s}/{ID}\.bmp"),
                "be": re.compile(rf"SvdH_Scoring/SvdH_BE_Scoring/{s}/{ID}/[^/]+\.bmp"),
                "jsn": re.compile(rf"SvdH_Scoring/SvdH_JSN_Scoring/{s}/{ID}/[^/]+\.bmp")}
        for task, pat in pats.items():
            out[task][s] = {m["id"] for f in files if (m := pat.fullmatch(f))}
    return out


def patient(i: str) -> str:
    """Group key: centre + patient number (Metadata 'Normalized PatientID' is numbered per centre)."""
    m = re.fullmatch(ID, i)
    return f"{m['centre']}_P{m['patient']}"


def metadata_rows(path: Path) -> dict[str, dict[str, str]]:
    from data_engine.adapters.custom.ram_common import read_xlsx, table_by
    return table_by(read_xlsx(path, META_SHEET), "Mapped Image Stem", path)


def check_metadata(ids: set[str], meta: dict[str, dict[str, str]]) -> dict:
    """Centre check of Metadata.xlsx: raises when third-party rows are the majority, or when an id has no row, a row with
    another or a non-internal centre, a side outside the row's LR, or a patient number other than Normalized PatientID."""
    centres = Counter(r["Center"] for r in meta.values())
    third = sum(n for c, n in centres.items() if c not in INTERNAL)
    if third * 2 > len(meta):
        raise ValueError(f"Metadata.xlsx: {third} of {len(meta)} rows name a non-internal centre ({dict(centres)})")
    bad = []
    for i in sorted(ids):
        m = re.fullmatch(ID, i)
        r = meta.get(i[:-2])
        if r is None or r["Center"] != m["centre"] or r["Center"] not in INTERNAL or m["side"] not in r["LR"] \
                or r["Normalized PatientID"] != str(int(m["patient"])):
            bad.append(i)
    if bad:
        raise ValueError(f"{len(bad)} training ids fail the Metadata.xlsx check, e.g. {bad[:3]}")
    return {"metadata_rows": len(meta), "metadata_centres": dict(centres.most_common()), "third_party_rows": third}


def select(files: list[str], meta: dict[str, dict[str, str]]) -> dict:
    """The allow list and its counts; raises ValueError when the listing or Metadata.xlsx disagree with the rule."""
    ids = split_ids(files)
    seg, be, jsn = ids["seg"], ids["be"], ids["jsn"]
    for s in ("train", "val", "test"):
        if not seg[s] == be[s] == jsn[s]:
            raise ValueError(f"{s}: the segmentation, BE and JSN folders hold different identifiers")
    pats = {s: {patient(i) for i in v} for s, v in seg.items()}
    if (pats["train"] & pats["val"]) or (pats["train"] & pats["test"]) or (pats["val"] & pats["test"]):
        raise ValueError("a (centre, patient) pair occurs in two splits")
    got = {s: len(v) for s, v in seg.items()}
    if got != EXPECTED:
        raise ValueError(f"split counts {got}, expected {EXPECTED}")
    foreign = sorted(i for i in seg["train"] if re.fullmatch(ID, i)["centre"] not in INTERNAL)
    if foreign:
        raise ValueError(f"{len(foreign)} training ids carry a non-internal centre token, e.g. {foreign[:3]}")
    checked = check_metadata(seg["train"], meta)
    allow = sorted(seg["train"])
    return {"ids": allow, "counts": {"train_ids": len(allow), "train_patients": len(pats["train"]),
                                     "train_centres": dict(Counter(re.fullmatch(ID, i)["centre"] for i in allow).most_common())},
            "split_counts": {t: {s: len(v) for s, v in sp.items()} for t, sp in ids.items()}, **checked}


def expand(ids: list[str], files: list[str], templates: list[str]) -> list[str]:
    """Repo files the hf allow patterns select (fnmatch, as huggingface_hub filters them)."""
    import fnmatch
    pats = [t.replace("{id}", i) for i in ids for t in templates]
    return [f for f in files if any(fnmatch.fnmatch(f, p) for p in pats)]


def gate(entries: dict) -> str:
    """Ledger download gate for every RAM-H1200 entry (approved row, unchanged terms, host on the allowlist; the repo passes
    the HF denylist); returns the revision all entries pin."""
    from data_engine.guard import assert_allowed_hf_repo
    from data_engine.registry.ledger import assert_download_allowed
    revs = set()
    for ds in ENTRIES:
        assert_allowed_hf_repo(REPO, purpose="train")
        assert_download_allowed(ds, f"https://huggingface.co/datasets/{REPO}", entries=entries)
        revs.add(entries[ds]["source"]["download"][0]["revision"])
    if len(revs) != 1:
        raise SystemExit(f"the RAM-H1200 entries pin different revisions: {sorted(revs)}")
    return revs.pop()


def fetch_metadata(raw: Path, rev: str) -> Path:
    """Metadata.xlsx at the pinned revision into <raw>/_precheck/Metadata.xlsx (call gate() first); nothing else is fetched.
    An existing copy is reused."""
    from huggingface_hub import hf_hub_download

    from data_engine.guard import assert_not_quarantined
    assert_not_quarantined(raw)
    out = raw / PRECHECK / "Metadata.xlsx"
    if out.exists():
        return out
    stage = raw / PRECHECK / "_stage"
    stage.mkdir(parents=True, exist_ok=True)
    got = Path(hf_hub_download(REPO, "Metadata.xlsx", repo_type="dataset", revision=rev, local_dir=stage))
    shutil.move(str(got), out)
    shutil.rmtree(stage)
    return out


def build(raw_root: Path | None = None) -> dict:
    from huggingface_hub import HfApi

    from data_engine.download import RAW
    from data_engine.fetchers import load_config
    from data_engine.registry.ledger import load_entries
    entries = load_entries()
    rev = gate(entries)
    raw = (raw_root or RAW) / "ram_h1200"
    info = HfApi().dataset_info(REPO, revision=rev)
    if info.sha != rev:
        raise SystemExit(f"listing answered revision {info.sha}, pinned {rev}")
    files = sorted(s.rfilename for s in info.siblings)
    meta_path = fetch_metadata(raw, rev)
    data = select(files, metadata_rows(meta_path))
    cfg = load_config()["ram_h1200"]["hf"]
    chosen = expand(data["ids"], files, cfg["allow_templates"])
    bad = [f for f in chosen if re.search(r"/(val|test)/", f)]
    if bad:
        raise SystemExit(f"{len(bad)} selected files lie in val/test folders, e.g. {bad[:3]}")
    data.update(repo=REPO, revision=rev, files_listed=len(files), files_selected=len(chosen),
                metadata_precheck=str(meta_path.relative_to(raw)),
                rule="Segmentation/train ids (= SvdH_BE_Scoring/train = SvdH_JSN_Scoring/train ids) with an internal centre token "
                     "and an internal Metadata.xlsx centre", built=time.strftime("%Y-%m-%dT%H:%M:%S"))
    out = raw / cfg["allow_from"]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    tmp.rename(out)
    data["written"] = str(out)
    return data


def main() -> int:
    data = build()
    print(json.dumps({k: v for k, v in data.items() if k != "ids"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
