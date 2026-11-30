"""Build the SAGES CVS Challenge 2024 allow list (fetch_config.yaml sages_cvs_2024.hf.allow_from) from the Hugging Face file
listing.

  uv run python -m data_engine.fetch_lists.sages_cvs_2024_allow     # writes raw/sages_cvs_2024/_fetch/hf/allow_ids.json

CAMMA-public/SAGES_CVS_Challenge_2024 (registry sages_cvs_2024_two_structures / _hepatocystic_triangle / _cystic_plate,
download_group sages_cvs_2024). File NAMES are read with HfApi.dataset_info at the pinned revision; no file is fetched here.
Checked 2026-11-30 at revision 60c3362d7d4ed32a7cd1189652cbf0573f06e374: 3,225 files; train/videos/<clip id>.mp4 for 700
clips (41,556,256,268 bytes), each with train/labels/<clip id>/frame.csv and video.csv; test/videos holds 300 clips (280 named
by a UUID, 20 otherwise) and test/labels their labels; splits/subchallenge_c_splits.json lists 10 robustness variant sets
(300 distinct ids, all test clips). No clip id occurs in both train/ and test/.

Rule: ids = the clip ids of train/videos that also have both label files in train/labels, minus any id that occurs anywhere
under test/ or in the subchallenge C split file (none at this revision). Expanded with fetch_config
sages_cvs_2024.hf.allow_templates the list selects 2,100 files (plus the three allow_patterns files), none below test/,
splits/ or tools/. Nothing is written if a check fails.
"""
from __future__ import annotations

import fnmatch
import json
import re
import shutil
import sys
import time
from pathlib import Path

REPO = "CAMMA-public/SAGES_CVS_Challenge_2024"
ENTRIES = ("sages_cvs_2024_two_structures", "sages_cvs_2024_hepatocystic_triangle", "sages_cvs_2024_cystic_plate")
GROUP = "sages_cvs_2024"
UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
EXPECTED_TRAIN = 700
SPLIT_FILE = "splits/subchallenge_c_splits.json"


def train_ids(files: list[str]) -> list[str]:
    """Clip ids with train/videos/<id>.mp4 and both train/labels/<id>/{frame,video}.csv."""
    names = set(files)
    vids = {m["id"] for f in files if (m := re.fullmatch(rf"train/videos/(?P<id>{UUID})\.mp4", f))}
    return sorted(i for i in vids if f"train/labels/{i}/frame.csv" in names and f"train/labels/{i}/video.csv" in names)


def test_tokens(files: list[str]) -> set[str]:
    """Every path component below test/ with its extension removed (clip ids of test videos and label folders)."""
    out = set()
    for f in files:
        if f.startswith("test/"):
            for part in f.split("/")[1:]:
                out.add(part.rsplit(".", 1)[0] if part.endswith(".mp4") else part)
    return out


def select(files: list[str], variant_ids: set[str] | None = None) -> dict:
    """The allow list and its counts; raises ValueError when the listing disagrees with the rule."""
    ids = train_ids(files)
    if len(ids) != EXPECTED_TRAIN:
        raise ValueError(f"{len(ids)} complete training clips, expected {EXPECTED_TRAIN}")
    clash = sorted((set(ids) & test_tokens(files)) | (set(ids) & (variant_ids or set())))
    if clash:
        raise ValueError(f"{len(clash)} training clip ids also occur under test/ or in {SPLIT_FILE}, e.g. {clash[:3]}")
    return {"ids": ids, "counts": {"train_clips": len(ids)}}


def expand(ids: list[str], files: list[str], templates: list[str], patterns: list[str]) -> list[str]:
    """Repo files the hf allow patterns select (fnmatch, as huggingface_hub filters them)."""
    pats = [t.replace("{id}", i) for i in ids for t in templates] + list(patterns)
    return [f for f in files if any(fnmatch.fnmatch(f, p) for p in pats)]


def gate(entries: dict) -> str:
    """Ledger download gate for every SAGES entry (approved row, unchanged terms, host on the allowlist; the repo passes the HF
    denylist); returns the revision all entries pin."""
    from data_engine.guard import assert_allowed_hf_repo, assert_dataset_not_excluded
    from data_engine.registry.ledger import assert_download_allowed
    revs = set()
    for ds in ENTRIES:
        assert_dataset_not_excluded(entries[ds]["name"])
        assert_allowed_hf_repo(REPO, purpose="train")
        assert_download_allowed(ds, f"https://huggingface.co/datasets/{REPO}", entries=entries)
        revs.add(entries[ds]["source"]["download"][0]["revision"])
    if len(revs) != 1:
        raise SystemExit(f"the SAGES entries pin different revisions: {sorted(revs)}")
    return revs.pop()


def build(raw_root: Path | None = None) -> dict:
    from huggingface_hub import HfApi, hf_hub_download

    from data_engine.download import RAW
    from data_engine.fetchers import load_config
    from data_engine.guard import assert_not_quarantined
    from data_engine.registry.ledger import load_entries
    entries = load_entries()
    rev = gate(entries)
    raw = (raw_root or RAW) / GROUP
    assert_not_quarantined(raw)
    info = HfApi().dataset_info(REPO, revision=rev, files_metadata=True)
    if info.sha != rev:
        raise SystemExit(f"listing answered revision {info.sha}, pinned {rev}")
    files = sorted(s.rfilename for s in info.siblings)
    sizes = {s.rfilename: s.size or 0 for s in info.siblings}
    stage = raw / "_fetch" / "hf" / "_split_check"          # the split file names test clips only; read, then deleted
    stage.mkdir(parents=True, exist_ok=True)
    split_path = Path(hf_hub_download(REPO, SPLIT_FILE, repo_type="dataset", revision=rev, local_dir=stage))
    variant_ids = {i for v in json.loads(split_path.read_text()).values() for i in v}
    shutil.rmtree(stage)
    data = select(files, variant_ids)
    cfg = load_config()[GROUP]["hf"]
    chosen = expand(data["ids"], files, cfg["allow_templates"], cfg.get("allow_patterns") or [])
    bad = [f for f in chosen if f.startswith(("test/", "splits/", "tools/"))]
    if bad:
        raise SystemExit(f"{len(bad)} selected files lie below test/, splits/ or tools/, e.g. {bad[:3]}")
    data.update(repo=REPO, revision=rev, files_listed=len(files), files_selected=len(chosen),
                bytes_selected=sum(sizes[f] for f in chosen), variant_ids_checked=len(variant_ids),
                rule="train/videos clip ids with both train/labels files, none under test/ or in the subchallenge C sets",
                built=time.strftime("%Y-%m-%dT%H:%M:%S"))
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
