"""Build the RAM-W600 allow list (fetch_config.yaml ram_w600.hf.allow_from) from the Hugging Face file listing.

  uv run python -m data_engine.fetch_lists.ram_w600_allow     # writes raw/ram_w600/_fetch/hf/allow_ids.json

TokyoTechMagicYang/RAM-W600 (registry ram_w600_wrist_bones / ram_w600_erosion_score, download_group ram_w600) keeps the images
of every split of a task in one folder, so data_engine.download fetches the snapshot only through an id list. Only file
NAMES are read here (HfApi.dataset_info at the pinned revision, readable without the gate). Checked 2026-11-27 at revision
98af1c15ce8b5ff907a180c5d6b883d29a76045f: 6,842 files; BoneSegmentation/masks/{train,val,test} 425 / 69 / 124 masks (331 / 55
/ 100 internal, the rest EXT_* external-centre images), BoneSegmentation/images 618 (= the three mask folders);
SvdHBEScoreClassification/{train,val,test} 559 / 81 / 160 hands (no EXT_*; six joint crops each), JointLocationDetection/images
800 (= the three erosion folders); no internal patient id in two splits of either task. Rule (registry adapter_args
train_rule, condition 'internal-site images only'): segmentation ids = internal ids of BoneSegmentation/masks/train that are
not erosion validation or test images (263); erosion ids = ids of SvdHBEScoreClassification/train that are not segmentation
validation or test images (460); the list is their union (554 ids). The dropped ids must equal both registry entries'
adapter_args.cross_task_drop (68 and 99), else nothing is written. Expanded with fetch_config ram_w600.hf.allow_templates the
list selects 3,746 files (plus the five allow_patterns files): no file below a val/ or test/ folder and no EXT_* file.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

REPO = "TokyoTechMagicYang/RAM-W600"
ENTRIES = ("ram_w600_wrist_bones", "ram_w600_erosion_score")
ID = r"(?P<id>(?:EXT_)?\d{4}_\d{4}_[LR])"
EXPECTED = {"seg": 263, "ero": 460, "union": 554}


def split_ids(files: list[str]) -> dict[str, dict[str, set[str]]]:
    """{'seg' | 'ero': {split: ids}} from repo file names."""
    out = {"seg": {}, "ero": {}}
    for s in ("train", "val", "test"):
        seg = re.compile(rf"BoneSegmentation/masks/{s}/{ID}\.npy")
        ero = re.compile(rf"SvdHBEScoreClassification/{s}/{ID}/[^/]+")
        out["seg"][s] = {m["id"] for f in files if (m := seg.fullmatch(f))}
        out["ero"][s] = {m["id"] for f in files if (m := ero.fullmatch(f))}
    return out


def select(files: list[str], drop_seg: set[str], drop_ero: set[str]) -> dict:
    """The allow list and its counts; raises ValueError when the listing or the registry drop lists disagree."""
    ids = split_ids(files)
    seg, ero = ids["seg"], ids["ero"]
    for task, sp in (("seg", seg), ("ero", ero)):
        pats = {s: {i.split("_")[0] for i in v if not i.startswith("EXT_")} for s, v in sp.items()}
        if (pats["train"] & pats["val"]) or (pats["train"] & pats["test"]) or (pats["val"] & pats["test"]):
            raise ValueError(f"{task}: an internal patient id occurs in two splits")
    seg_int = {i for i in seg["train"] if not i.startswith("EXT_")}
    seg_use = seg_int - ero["val"] - ero["test"]
    ero_use = {i for i in ero["train"] if not i.startswith("EXT_")} - seg["val"] - seg["test"]
    if seg_int - seg_use != drop_seg or ero["train"] - ero_use != drop_ero:
        raise ValueError("the cross-task drops differ from the registry adapter_args.cross_task_drop lists")
    allow = sorted(seg_use | ero_use)
    got = {"seg": len(seg_use), "ero": len(ero_use), "union": len(allow)}
    if got != EXPECTED:
        raise ValueError(f"counts {got}, expected {EXPECTED}")
    if any(i.startswith("EXT_") for i in allow):
        raise ValueError("an external-centre id was selected")
    return {"ids": allow, "segmentation_ids": sorted(seg_use), "erosion_ids": sorted(ero_use), "counts": got,
            "split_counts": {t: {s: len(v) for s, v in sp.items()} for t, sp in ids.items()}}


def expand(ids: list[str], files: list[str], templates: list[str]) -> list[str]:
    """Repo files the hf allow patterns select (fnmatch, as huggingface_hub filters them)."""
    import fnmatch
    pats = [t.replace("{id}", i) for i in ids for t in templates]
    return [f for f in files if any(fnmatch.fnmatch(f, p) for p in pats)]


def build(raw_root: Path | None = None) -> dict:
    from huggingface_hub import HfApi

    from data_engine.download import RAW
    from data_engine.fetchers import load_config
    from data_engine.guard import assert_allowed_hf_repo
    from data_engine.registry.ledger import assert_download_allowed, load_entries
    entries = load_entries()
    rev = entries[ENTRIES[0]]["source"]["download"][0]["revision"]
    for ds in ENTRIES:
        assert_allowed_hf_repo(REPO, purpose="train")
        assert_download_allowed(ds, f"https://huggingface.co/datasets/{REPO}", entries=entries)
        if entries[ds]["source"]["download"][0]["revision"] != rev:
            raise SystemExit("the two RAM-W600 entries pin different revisions")
    info = HfApi().dataset_info(REPO, revision=rev)
    if info.sha != rev:
        raise SystemExit(f"listing answered revision {info.sha}, pinned {rev}")
    files = sorted(s.rfilename for s in info.siblings)
    drop = [set(entries[ds]["adapter_args"]["cross_task_drop"]) for ds in ENTRIES]
    data = select(files, *drop)
    cfg = load_config()["ram_w600"]["hf"]
    chosen = expand(data["ids"], files, cfg["allow_templates"])
    bad = [f for f in chosen if re.search(r"/(val|test)/", f) or "EXT_" in f]
    if bad:
        raise SystemExit(f"{len(bad)} selected files lie in val/test folders or are external, e.g. {bad[:3]}")
    data.update(repo=REPO, revision=rev, files_listed=len(files), files_selected=len(chosen),
                rule="internal BoneSegmentation/masks/train ids minus erosion val/test ids, united with "
                     "SvdHBEScoreClassification/train ids minus segmentation val/test ids",
                built=time.strftime("%Y-%m-%dT%H:%M:%S"))
    out = (raw_root or RAW) / "ram_w600" / cfg["allow_from"]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    tmp.rename(out)
    data["written"] = str(out)
    return data


def main() -> int:
    data = build()
    print(json.dumps({k: v for k, v in data.items() if not k.endswith("ids")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
