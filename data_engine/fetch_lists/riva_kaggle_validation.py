"""ISBI 2026 RIVA challenge validation patches inside riva_pap_smear_cells (riva_kaggle_validation.json beside this file):
the patch-id list named by the registry `training_exclude` of riva_pap_smear_cells (docs/compliance.md section 4, added
2026-12-03: the organizers' reply of 2026-12-03 and the user's decision of that day on ruling 4 of 2026-12-01).

  uv run python -m data_engine.fetch_lists.riva_kaggle_validation           # (re)writes riva_kaggle_validation.json
  uv run python -m data_engine.fetch_lists.riva_kaggle_validation --check   # rebuilds it in memory; exit 1 if it differs
  uv run python -m data_engine.fetch_lists.riva_kaggle_validation --relist  # Kaggle API: (re)writes riva_kaggle_files.json
  uv run python -m data_engine.fetch_lists.riva_kaggle_validation --relist --check   # exit 1 if the live listing differs

Why. riva_pap_smear_cells trains on the authors' Zenodo record 17288879, whose images/ folder holds all 959 patches and
marks no split. The record is the ISBI 2026 RIVA challenge's 'official training dataset hosted on Zenodo'; the challenge's
Kaggle copy divides the same patches into a training split and a validation split (participants report 828 and 131,
arXiv:2604.13939). Ruling 4 of 2026-12-01 kept the release with a disclosure; after the organizers' reply of 2026-12-03
('only train on specifically released training sets') the user decided that 'the 131 RIVA validation patches are
identified from the challenge's Kaggle copy and excluded, so RIVA trains on its 828 training patches'. The listed
patches are dropped at shard build with their whole record groups (slides; data_engine.build_shards.apply_exclusions),
which removes exactly the validation patches because the challenge's validation split shares no slide with its
training split (checked here). The compact cache stays valid: neither training_exclude nor this file is part of the
compact config hash, and adapter_args are unchanged (the raw files are released).

Source. The Kaggle competition riva-cervical-cytology-challenge-isbi-2026 (Track A, preliminary phase), which the user
joined on 2026-12-03 with the account of the API token that data_engine.fetchers reads. --relist reads, through the
Kaggle API and for that competition only: the data file listing (data_engine.fetchers.kaggle_competition_files: names
and sizes, no file byte) and the competition's GetCompetition and ListCompetitionPages records (its licence field, its
'rules' page and the sha256 of Kaggle's generic 'foundational-rules' page). It keeps the names and sizes of
images/images/train/ and images/images/val/, the names and sizes of the annotation CSVs (never downloaded) and only the
NUMBER of files in every other folder (the test images' names are never kept), in riva_kaggle_files.json. Read
2026-12-03: 1,043 files (images/images/train 828, images/images/val 131, images/images/test 81 PNGs; annotations/
annotations train.csv, val.csv, sample_submission.csv), all created 2025-12-15. Per file the API gives name, size
(totalBytes), creationDate, ref, url and an empty description: no hash. GetCompetition gives licenseName 'Attribution
4.0 International (CC BY 4.0)'; the 'rules' page only refers to the challenge website, and the foundational rules hold
no data-use clause (5.d forbids private sharing of competition code or data outside teams).

Mapping. By name: the Kaggle copy names the patches as the Zenodo record does ('<category>_<sample>_<patch>.png'), so
an id is the Zenodo image stem. Sizes check the match: the compact cache keeps the exact Zenodo PNG bytes of every patch
record (data_engine.compact stores an 8-bit RGB PNG that needs no resize as is), and each cached patch must have its
listed size; the listed train and val sizes must sum to the Zenodo images/ total (ZENODO_IMAGES_BYTES, from the central
directory read of 2026-10-18 recorded in the registry's download note). Listed patches absent from the cache must be
adapter_args.exclude_patches or patches without any record (at most the manifest's skip:patch_without_box). No image or
annotation content is read: names and sizes only (os.stat on the cache).
Checks against the compact cache (read-only): every record's group, relpath and image_source hold exactly one id of
PATTERN (the registry training_exclude.pattern), its own patch's stem; a cached patch's group is its slide.

Result (2026-12-03): 828 training and 131 validation patches (959, all Zenodo stems; sizes equal for the 957 cached
patches, totals equal); the validation split is 11 whole slides. In the cache: 121 validation patches on our training
side (9 slides; 121 patch and 374 crop records dropped at shard build) and 9 in our slide holdout (2 slides, evaluation
only); HSIL_15_18 (validation) is excluded by adapter_args.exclude_patches and SCC_3_15 (training) yields no record.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "riva_kaggle_validation.json"
LISTING = HERE / "riva_kaggle_files.json"
REGISTRY = HERE.parent / "registry" / "datasets"
ENTRY = "riva_pap_smear_cells"
COMPETITION = "riva-cervical-cytology-challenge-isbi-2026"       # the only competition this module addresses
# Folders of the competition's data page: the two splits whose names are kept, the annotation CSVs (names and sizes) and
# the test images (counted only). Any other folder stops the listing.
PARTS = {"images/images/train": "train", "images/images/val": "val"}
ANNOTATIONS = "annotations/annotations"
COUNTED_ONLY = ("images/images/test",)
STEM = r"[A-Z]+(?:_[A-Z]+)?_\d+_\d+"                              # '<category>_<sample>_<patch>' (the adapter's STEM_RE)
# The registry training_exclude.pattern: a whole patch stem, never a piece of a longer one, and never a slide id
# (group 'HSIL_14') or a crop file name ('HSIL_14_1_x0000_y0000.jpg' in a crop record's image_source).
PATTERN = rf"(?<![A-Za-z0-9_]){STEM}(?![A-Za-z0-9_])"
ZENODO_PATCHES = 959
ZENODO_IMAGES_BYTES = 1_441_791_631     # images/ of riva_1.0.zip, uncompressed (registry source.download note, 2026-10-18)
RULE = ("docs/compliance.md section 4, added 2026-12-03: the organizers answered on 2026-12-03 'In general only train on "
        "specifically released training sets released (especially if you plan on release or publishing the model).'; "
        "the user decided the same day: 'For (4), the 131 RIVA validation patches are identified from the challenge's "
        "Kaggle copy and excluded, so RIVA trains on its 828 training patches.'")


# ---- the Kaggle listing ---------------------------------------------------------------------------------------------
def listing_from_api(files: list[dict], competition: dict, pages: list[dict], read: str) -> dict:
    """The listing document from the API answers: files [{'name', 'bytes'}] (data_engine.fetchers.
    kaggle_competition_files), the GetCompetition record and the ListCompetitionPages pages [{'name', 'content'}].
    Keeps the names and sizes of PARTS and ANNOTATIONS and the file counts of COUNTED_ONLY; refuses any other folder, a
    PARTS name that is not '<stem>.png', a name in two parts and another competition's record."""
    if competition.get("ref", "").rstrip("/").rsplit("/", 1)[-1] != COMPETITION:
        raise ValueError(f"GetCompetition answered for {competition.get('ref')!r}, not {COMPETITION}")
    folders, parts, annotations = Counter(), {p: {} for p in PARTS.values()}, {}
    for f in files:
        folder, _, base = f["name"].rpartition("/")
        if folder not in PARTS and folder != ANNOTATIONS and folder not in COUNTED_ONLY:
            raise ValueError(f"{COMPETITION}: unexpected folder {folder!r} in the file listing")
        folders[folder] += 1
        if folder in PARTS:
            m = re.fullmatch(rf"(?P<stem>{STEM})\.png", base)
            if not m:
                raise ValueError(f"{f['name']}: not a '<category>_<sample>_<patch>.png' patch name")
            parts[PARTS[folder]][m.group("stem")] = int(f["bytes"])
        elif folder == ANNOTATIONS:
            annotations[f["name"]] = int(f["bytes"])
    both = set(parts["train"]) & set(parts["val"])
    if both:
        raise ValueError(f"patches listed in both train and val: {sorted(both)[:5]}")
    by_name = {p.get("name"): p.get("content") or "" for p in pages}
    if "rules" not in by_name:
        raise ValueError(f"{COMPETITION}: no 'rules' page")
    foundational = by_name.get("foundational-rules", "")
    return {
        "description": f"Data file listing of the Kaggle competition {COMPETITION} (the ISBI 2026 RIVA challenge's copy "
                       "of the Zenodo record), read through the Kaggle API: names and sizes of the training and "
                       "validation patches and of the annotation CSVs, the number of files of every other folder (test "
                       "image names are not kept), and the competition's licence field and rules pages. No file content "
                       "was downloaded. Written by data_engine/fetch_lists/riva_kaggle_validation.py --relist.",
        "competition": COMPETITION,
        "read": read,
        "api": {"files": f"GET https://www.kaggle.com/api/v1/competitions/data/list/{COMPETITION} (paged)",
                "competition": "POST https://www.kaggle.com/api/v1/competitions.CompetitionApiService/GetCompetition",
                "pages": "POST https://www.kaggle.com/api/v1/competitions.CompetitionApiService/ListCompetitionPages"},
        "competition_record": {"title": competition.get("title"), "licence": competition.get("licenseName"),
                               "user_has_entered": competition.get("userHasEntered"),
                               "enabled": (competition.get("enabledDate") or "")[:10],
                               "deadline": (competition.get("deadline") or "")[:10]},
        "rules": {"rules_page": by_name["rules"],
                  "foundational_rules": {"chars": len(foundational),
                                         "sha256": hashlib.sha256(foundational.encode()).hexdigest()}},
        "folders": dict(sorted(folders.items())),
        "annotations": dict(sorted(annotations.items())),
        "files": {p: dict(sorted(v.items())) for p, v in parts.items()},
    }


def _post(url: str, body: dict, token: str) -> urllib.request.Request:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"User-Agent": "mmbu-data-engine", "Content-Type": "application/json"})
    req.add_unredirected_header("Authorization", f"Bearer {token}")     # never forwarded on a redirect
    return req


def fetch_listing(token: str | None = None, opener=None, read: str | None = None) -> dict:
    """listing_from_api on the live Kaggle API, for COMPETITION only: its data file listing (names and sizes;
    kaggle_competition_files), GetCompetition and ListCompetitionPages. The token (data_engine.fetchers.kaggle_token)
    goes only to www.kaggle.com in an unredirected header; no file is downloaded."""
    from data_engine.fetchers import KAGGLE_API, KAGGLE_TOKEN_FILE, FetchError, kaggle_competition_files, kaggle_token
    token = token or kaggle_token()
    if not token:
        raise FetchError(f"no Kaggle API token in {KAGGLE_TOKEN_FILE}")
    files = kaggle_competition_files(COMPETITION, token=token, opener=opener)
    service = f"{KAGGLE_API}/competitions.CompetitionApiService"
    answers = []
    for method in ("GetCompetition", "ListCompetitionPages"):
        with (opener or urllib.request.urlopen)(_post(f"{service}/{method}", {"competitionName": COMPETITION}, token),
                                                timeout=120) as r:
            answers.append(json.loads(r.read().decode()))
    return listing_from_api(files, answers[0], answers[1].get("pages") or [], read or time.strftime("%Y-%m-%d"))


# ---- the Zenodo side: the compact cache (read-only, names and sizes) ------------------------------------------------
def _stem_of(relpath: str) -> str:
    m = re.fullmatch(rf"images/(?P<stem>{STEM})\.png(?:#crop\d+_x\d+_y\d+)?", relpath)
    if not m:
        raise ValueError(f"{ENTRY}: unexpected record relpath {relpath!r}")
    return m.group("stem")


def cache_patches(root: Path | None = None) -> dict:
    """{'manifest': {config_hash, records, adapter_stats}, 'patches': {stem: {group, holdout, patch_records,
    crop_records, train_records, bytes}}} of the entry's compact cache: bytes is the size of the cached patch image (the
    Zenodo PNG as is; os.stat only). Every record's group / relpath / image_source must hold exactly one PATTERN id, the
    stem of its own patch."""
    from data_engine.adapters.core import compact_root
    from data_engine.guard import assert_not_quarantined
    cache = (root or compact_root()) / ENTRY
    for p in (cache / "manifest.json", cache / "records.jsonl"):
        assert_not_quarantined(p)
        if not p.is_file():
            raise FileNotFoundError(f"{ENTRY}: no complete compact cache ({p} is missing)")
    manifest = json.loads((cache / "manifest.json").read_text())
    pat, patches = re.compile(PATTERN), {}
    with open(cache / "records.jsonl") as f:
        for line in f:
            r = json.loads(line)
            stem = _stem_of(r["relpath"])
            found = set(pat.findall(" ".join(str(r.get(k) or "") for k in ("group", "relpath", "image_source"))))
            if found != {stem}:
                raise ValueError(f"{ENTRY}: record {r['relpath']!r} holds the ids {sorted(found)}, not just {stem!r}")
            p = patches.setdefault(stem, {"group": r["group"], "holdout": False, "patch_records": 0, "crop_records": 0,
                                          "train_records": 0, "bytes": None})
            if p["group"] != r["group"]:
                raise ValueError(f"{ENTRY}: patch {stem} has records in groups {p['group']!r} and {r['group']!r}")
            p["holdout"] |= r["split"] != "train"
            p["train_records"] += r["split"] == "train" and r.get("official_split", "train") == "train"
            if "#" in r["relpath"]:
                p["crop_records"] += 1
            else:
                p["patch_records"] += 1
                img = cache / r["image"]
                assert_not_quarantined(img)
                p["bytes"] = os.stat(img).st_size
    return {"manifest": {"config_hash": manifest.get("config_hash"), "records": manifest.get("records"),
                         "adapter_stats": manifest.get("adapter_stats") or {}},
            "patches": patches}


# ---- the list -------------------------------------------------------------------------------------------------------
def slide_of(stem: str) -> str:
    from data_engine.adapters.custom.riva_pap_smear import slide_of as adapter_slide_of
    return adapter_slide_of(stem)


def build(listing: dict, entry: dict, cache: dict, listing_sha256: str = "", images: int = ZENODO_PATCHES,
          images_bytes: int = ZENODO_IMAGES_BYTES) -> dict:
    """The JSON document from the Kaggle listing (listing_from_api), the registry entry and the compact cache
    (cache_patches); raises ValueError when they disagree (see the module docstring)."""
    train, val = listing["files"]["train"], listing["files"]["val"]
    listed = {**train, **val}
    patches = cache["patches"]
    problems = []
    if len(listed) != images:
        problems.append(f"{len(listed)} training and validation patches listed, the Zenodo record has {images}")
    if sum(listed.values()) != images_bytes:
        problems.append(f"listed patch sizes sum to {sum(listed.values())} bytes, the Zenodo images/ to {images_bytes}")
    unlisted = sorted(set(patches) - set(listed))
    if unlisted:
        problems.append(f"cached patches missing from the Kaggle listing: {unlisted[:5]}")
    sized = sorted(s for s, p in patches.items() if s in listed and p["bytes"] is not None)
    differ = sorted(s for s in sized if patches[s]["bytes"] != listed[s])
    if differ:
        problems.append(f"cached patches whose size differs from the listed one: {differ[:5]}")
    excluded = {str(k) for k in ((entry.get("adapter_args") or {}).get("exclude_patches") or {})}
    absent = sorted(set(listed) - set(patches))
    no_records = [s for s in absent if s not in excluded]
    allowed = int(cache["manifest"]["adapter_stats"].get("skip:patch_without_box", 0))
    if len(no_records) > allowed:
        problems.append(f"listed patches absent from the cache that are not adapter_args.exclude_patches: "
                        f"{no_records[:5]} (the manifest counts {allowed} patch(es) without a box)")
    slides = {part: {slide_of(s) for s in names} for part, names in (("train", train), ("val", val))}
    shared = sorted(slides["train"] & slides["val"])
    if shared:
        problems.append(f"slides with patches in both splits (a group drop would remove training patches): {shared}")
    wrong_group = sorted(s for s, p in patches.items() if p["group"] != slide_of(s))
    if wrong_group:
        problems.append(f"cached patches whose record group is not their slide: {wrong_group[:5]}")
    if problems:
        raise ValueError("; ".join(problems))

    held = {s: patches[s] for s in val if s in patches}
    side = {k: {s: p for s, p in held.items() if p["holdout"] == (k == "holdout")} for k in ("train", "holdout")}
    kept = {s: p for s, p in patches.items() if s in train and not p["holdout"]}
    contained = {
        "validation_patches_with_records": len(held),
        "train_side_patches": len(side["train"]), "holdout_patches": len(side["holdout"]),
        "train_side_slides": sorted({p["group"] for p in side["train"].values()}),
        "holdout_slides": sorted({p["group"] for p in side["holdout"].values()}),
        "train_side_patch_records": sum(p["patch_records"] for p in side["train"].values()),
        "train_side_crop_records": sum(p["crop_records"] for p in side["train"].values()),
        "holdout_records": sum(p["patch_records"] + p["crop_records"] for p in side["holdout"].values()),
        "train_side_official_train_records": sum(p["train_records"] for p in side["train"].values()),
        "kept_training_patches": len(kept),
        "kept_training_records": sum(p["train_records"] for p in kept.values()),
    }
    return {
        "description": "The ISBI 2026 RIVA challenge's validation patches, as Zenodo image stems of riva_pap_smear_cells: "
                       "the files of images/images/val/ in the challenge's Kaggle copy. The registry training_exclude of "
                       "riva_pap_smear_cells drops their record groups (whole slides; the validation split shares no "
                       "slide with the training split) at shard build (data_engine.build_shards.apply_exclusions). "
                       "Built by data_engine/fetch_lists/riva_kaggle_validation.py.",
        "rule": RULE,
        "source": {"kaggle_listing": {"file": LISTING.name, "sha256": listing_sha256, "competition": COMPETITION,
                                      "read": listing.get("read"),
                                      "licence": listing.get("competition_record", {}).get("licence")},
                   "zenodo": {"record": "https://zenodo.org/records/17288879", "patches": images,
                              "images_bytes": images_bytes},
                   "compact_cache": {"entry": ENTRY, "config_hash": cache["manifest"]["config_hash"],
                                     "records": cache["manifest"]["records"]}},
        "method": "by name (the Kaggle copy keeps the Zenodo file names); checked by size: every cached patch (the "
                  "Zenodo PNG bytes) has its listed size, and the listed training and validation sizes sum to the "
                  "Zenodo images/ total. Names and sizes only; no image or annotation content read.",
        "pattern": PATTERN,
        "counts": {"kaggle_train": len(train), "kaggle_val": len(val),
                   "kaggle_counted_only": {k: v for k, v in listing["folders"].items() if k in COUNTED_ONLY},
                   "listed_bytes": {"train": sum(train.values()), "val": sum(val.values())},
                   "cached_patches_size_checked": len(sized),
                   "cached_patches_name_only": len(patches) - len(sized),     # crop records only: no patch image size
                   "slides": {"train": len(slides["train"]), "val": len(slides["val"]), "both": 0}},
        "not_in_cache": {s: ("val" if s in val else "train") + (": adapter_args.exclude_patches" if s in excluded
                                                                  else ": no record (no box and no crop; manifest "
                                                                       "skip:patch_without_box)") for s in absent},
        "slides": sorted(slides["val"]),
        "contained_in": {ENTRY: contained},
        "ids": sorted(val),
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(root: Path | None = None) -> dict:
    """build() on the committed listing (LISTING), the registry entry and the compact cache under root (default
    compact_root)."""
    import yaml
    listing = json.loads(LISTING.read_text())
    if listing.get("competition") != COMPETITION:
        raise ValueError(f"{LISTING.name}: listing of {listing.get('competition')!r}, not {COMPETITION}")
    entry = yaml.safe_load((REGISTRY / f"{ENTRY}.yaml").read_text())
    return build(listing, entry, cache_patches(root), _sha256(LISTING))


def render(doc: dict) -> str:
    return json.dumps(doc, indent=1) + "\n"


def main(argv: list[str]) -> int:
    if set(argv) - {"--check", "--relist"}:
        print(__doc__.split("\n\n")[1], file=sys.stderr)
        return 2
    if "--relist" in argv:
        live = fetch_listing()
        old = json.loads(LISTING.read_text()) if LISTING.exists() else None
        same = old is not None and {**old, "read": None} == {**live, "read": None}
        if "--check" in argv:
            print(json.dumps({"file": LISTING.name, "listed": {k: len(v) for k, v in live["files"].items()},
                              "equal": same}))
            return 0 if same else 1
        LISTING.write_text(render(live))
        print(json.dumps({"wrote": LISTING.name, "folders": live["folders"], "unchanged_since_last_read": same}))
        return 0
    doc = load()
    text = render(doc)
    if "--check" in argv:
        equal = OUT.exists() and OUT.read_text() == text
        print(json.dumps({"file": OUT.name, "ids": len(doc["ids"]), "equal": equal}))
        return 0 if equal else 1
    OUT.write_text(text)
    print(json.dumps({"wrote": OUT.name, "ids": len(doc["ids"]), "contained_in": doc["contained_in"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
