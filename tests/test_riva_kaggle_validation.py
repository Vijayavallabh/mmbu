"""The ISBI 2026 RIVA challenge's validation patches excluded from riva_pap_smear_cells (docs/compliance.md section 4,
added 2026-12-03): the builder data_engine.fetch_lists.riva_kaggle_validation on synthetic inputs and its refusals, the
listing parser (names and sizes only, test image names never kept, one competition only), the training_exclude pattern,
the committed listing and list, the registry wiring (training_exclude, the split phrase; terms_hash and the compact
config hash unchanged) and, while the compact cache is on disk, the rebuilt list and the groups
build_shards.apply_exclusions drops from the cache."""
import copy
import hashlib
import json
import re
from collections import Counter

import pytest

from data_engine import build_shards as B
from data_engine.adapters.core import compact_config_hash, compact_root
from data_engine.adapters.custom.riva_pap_smear import slide_of
from data_engine.fetch_lists import riva_kaggle_validation as M
from data_engine.registry.ledger import REPO, load_entries, load_ledger, terms_hash
from package.model_card import source_split, split_disclosure, split_phrase

DOC = json.loads(M.OUT.read_text())
LISTED = json.loads(M.LISTING.read_text())
E = load_entries()
CACHED = (compact_root() / M.ENTRY / "records.jsonl").is_file()
needs_cache = pytest.mark.skipif(not CACHED, reason="compact cache of riva_pap_smear_cells not on disk")
# Before the exclusion (registry-v1 69f8019): the ledger row's terms_hash (approved 2026-10-19) and the compact config
# hash of the cache built 2026-10-19; adding training_exclude and rewording split must change neither.
TERMS_HASH = "bfc13c4cf2cd"
CONFIG_HASH = "6a85452a426cd8988139081c71866bde4d4f89e8"
# training side of the cache as audited on 2026-12-03: the validation split's slides, patch and crop records
TRAIN_SIDE = (9, 121, 374)


# ---- builder on synthetic inputs ------------------------------------------------------------------------------------
def _listing():
    return {"competition": M.COMPETITION, "read": "2026-12-03", "competition_record": {"licence": "CC BY 4.0"},
            "folders": {"annotations/annotations": 1, "images/images/test": 2, "images/images/train": 4,
                        "images/images/val": 2},
            "files": {"train": {"LSIL_1_1": 100, "LSIL_1_2": 110, "HSIL_2_1": 120, "SCC_3_1": 130},
                      "val": {"HSIL_LSIL_4_1": 140, "HSIL_LSIL_4_2": 150}}}


def _p(group, size, holdout=False, patch=1, crop=2):
    return {"group": group, "holdout": holdout, "patch_records": patch, "crop_records": crop,
            "train_records": 0 if holdout else patch + crop, "bytes": size}


def _cache():
    """HSIL_2 is in our holdout; SCC_3_1 has no record (one patch without a box); HSIL_LSIL_4_2 is excluded."""
    return {"manifest": {"config_hash": "c" * 40, "records": 12, "adapter_stats": {"skip:patch_without_box": 1}},
            "patches": {"LSIL_1_1": _p("LSIL_1", 100), "LSIL_1_2": _p("LSIL_1", 110),
                        "HSIL_2_1": _p("HSIL_2", 120, holdout=True), "HSIL_LSIL_4_1": _p("HSIL_LSIL_4", 140)}}


TOY_ENTRY = {"adapter_args": {"exclude_patches": {"HSIL_LSIL_4_2": "misaligned keypoints"}}}
TOY = {"images": 6, "images_bytes": 750}


def test_build_on_synthetic_inputs():
    """The validation names are the ids; contained_in counts the validation patches the cache holds, by side; patches
    absent from the cache are explained (excluded, or without any record)."""
    doc = M.build(_listing(), TOY_ENTRY, _cache(), "s" * 64, **TOY)
    assert doc["ids"] == ["HSIL_LSIL_4_1", "HSIL_LSIL_4_2"] and doc["slides"] == ["HSIL_LSIL_4"]
    assert doc["contained_in"][M.ENTRY] == {
        "validation_patches_with_records": 1, "train_side_patches": 1, "holdout_patches": 0,
        "train_side_slides": ["HSIL_LSIL_4"], "holdout_slides": [], "train_side_patch_records": 1,
        "train_side_crop_records": 2, "holdout_records": 0, "train_side_official_train_records": 3,
        "kept_training_patches": 2, "kept_training_records": 6}
    assert doc["not_in_cache"] == {"HSIL_LSIL_4_2": "val: adapter_args.exclude_patches",
                                   "SCC_3_1": "train: no record (no box and no crop; manifest skip:patch_without_box)"}
    c = doc["counts"]
    assert (c["kaggle_train"], c["kaggle_val"], c["kaggle_counted_only"]) == (4, 2, {"images/images/test": 2})
    assert c["listed_bytes"] == {"train": 460, "val": 290} and c["slides"] == {"train": 3, "val": 1, "both": 0}
    assert (c["cached_patches_size_checked"], c["cached_patches_name_only"]) == (4, 0)
    assert doc["pattern"] == M.PATTERN and doc["source"]["kaggle_listing"]["sha256"] == "s" * 64
    assert json.loads(M.render(doc)) == doc


@pytest.mark.parametrize("change, match", [
    (lambda li, en, ca, kw: li["files"]["val"].update(LSIL_1_3=0), "slides with patches in both splits"),
    (lambda li, en, ca, kw: ca["patches"].update(NILM_9_1=_p("NILM_9", 5)), "missing from the Kaggle listing"),
    (lambda li, en, ca, kw: ca["patches"]["LSIL_1_2"].update(bytes=111), "size differs"),
    (lambda li, en, ca, kw: kw.update(images_bytes=751), "sum to 750 bytes"),
    (lambda li, en, ca, kw: kw.update(images=7), "the Zenodo record has 7"),
    (lambda li, en, ca, kw: ca["manifest"]["adapter_stats"].pop("skip:patch_without_box"), "not adapter_args"),
    (lambda li, en, ca, kw: en["adapter_args"].pop("exclude_patches"), "not adapter_args"),
    (lambda li, en, ca, kw: ca["patches"]["LSIL_1_1"].update(group="LSIL_9"), "record group is not their slide"),
])
def test_build_refuses_inconsistent_inputs(change, match):
    listing, entry, cache, kw = _listing(), copy.deepcopy(TOY_ENTRY), _cache(), dict(TOY)
    change(listing, entry, cache, kw)
    with pytest.raises(ValueError, match=match):
        M.build(listing, entry, cache, "s" * 64, **kw)


def test_a_patch_with_crop_records_only_is_matched_by_name():
    cache = _cache()
    cache["patches"]["SCC_3_1"] = _p("SCC_3", None, patch=0)
    doc = M.build(_listing(), TOY_ENTRY, cache, **TOY)
    assert (doc["counts"]["cached_patches_size_checked"], doc["counts"]["cached_patches_name_only"]) == (4, 1)
    assert "SCC_3_1" not in doc["not_in_cache"]


# ---- the Kaggle listing: names and sizes, one competition -------------------------------------------------------------
COMPETITION_RECORD = {"ref": f"https://www.kaggle.com/competitions/{M.COMPETITION}", "title": "Track A",
                      "licenseName": "Attribution 4.0 International (CC BY 4.0)", "userHasEntered": True,
                      "enabledDate": "2025-12-15T18:11:02.107Z", "deadline": "2026-02-13T23:55:00Z"}
PAGES = [{"name": "rules", "content": "Please refer to the challenge website."},
         {"name": "foundational-rules", "content": "generic rules"},
         {"name": "abstract", "content": "the final evaluation competition is elsewhere"}]
FILES = [{"name": "images/images/train/LSIL_1_1.png", "bytes": 100},
         {"name": "images/images/val/HSIL_LSIL_4_1.png", "bytes": 140},
         {"name": "images/images/test/hidden_name_7.png", "bytes": 9},
         {"name": "annotations/annotations/val.csv", "bytes": 30}]


def test_listing_keeps_names_and_sizes_and_never_test_names():
    doc = M.listing_from_api(FILES, COMPETITION_RECORD, PAGES, "2026-12-03")
    assert doc["files"] == {"train": {"LSIL_1_1": 100}, "val": {"HSIL_LSIL_4_1": 140}}
    assert doc["folders"] == {"annotations/annotations": 1, "images/images/test": 1, "images/images/train": 1,
                              "images/images/val": 1}
    assert doc["annotations"] == {"annotations/annotations/val.csv": 30}
    assert doc["competition_record"] == {"title": "Track A", "licence": "Attribution 4.0 International (CC BY 4.0)",
                                         "user_has_entered": True, "enabled": "2025-12-15", "deadline": "2026-02-13"}
    assert doc["rules"] == {"rules_page": "Please refer to the challenge website.",
                            "foundational_rules": {"chars": 13,
                                                   "sha256": hashlib.sha256(b"generic rules").hexdigest()}}
    text = json.dumps(doc)
    assert "hidden_name_7" not in text and "elsewhere" not in text     # no test name, no other page kept


@pytest.mark.parametrize("files, record, pages, match", [
    (FILES + [{"name": "images/images/extra/LSIL_1_9.png", "bytes": 1}], COMPETITION_RECORD, PAGES, "unexpected folder"),
    (FILES + [{"name": "images/images/train/img_001.png", "bytes": 1}], COMPETITION_RECORD, PAGES, "patch name"),
    (FILES + [{"name": "images/images/val/LSIL_1_1.png", "bytes": 1}], COMPETITION_RECORD, PAGES, "both train and val"),
    (FILES, {**COMPETITION_RECORD, "ref": "https://www.kaggle.com/competitions/other"}, PAGES, "not riva"),
    (FILES, COMPETITION_RECORD, PAGES[1:], "no 'rules' page"),
])
def test_listing_refuses_another_layout_or_competition(files, record, pages, match):
    with pytest.raises(ValueError, match=match):
        M.listing_from_api(files, record, pages, "2026-12-03")


class _Answer:
    def __init__(self, body):
        self.body = json.dumps(body).encode()

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_fetch_listing_addresses_one_competition_and_downloads_nothing():
    """Every request names the competition, carries the token only in an unredirected header and asks for a listing or
    a record, never for a file (no 'download' endpoint)."""
    seen = []

    def opener(req, timeout=None):
        seen.append(req)
        url = req.full_url
        if "/competitions/data/list/" in url:
            return _Answer({"files": [{"name": f["name"], "totalBytes": f["bytes"]} for f in FILES], "nextPageToken": ""})
        if url.endswith("/GetCompetition"):
            return _Answer(COMPETITION_RECORD)
        if url.endswith("/ListCompetitionPages"):
            return _Answer({"pages": PAGES})
        raise AssertionError(f"unexpected request {url}")

    doc = M.fetch_listing(token="t0ken", opener=opener, read="2026-12-03")
    assert doc == M.listing_from_api(FILES, COMPETITION_RECORD, PAGES, "2026-12-03")
    assert len(seen) == 3
    for req in seen:
        assert "download" not in req.full_url and "t0ken" not in req.full_url
        assert req.unredirected_hdrs.get("Authorization") == "Bearer t0ken" and "Authorization" not in req.headers
        if req.data is not None:
            assert json.loads(req.data) == {"competitionName": M.COMPETITION}
        else:
            assert f"/competitions/data/list/{M.COMPETITION}?" in req.full_url


# ---- the pattern and the cache reader -------------------------------------------------------------------------------
@pytest.mark.parametrize("text, found", [
    ("images/HSIL_14_1.png", ["HSIL_14_1"]),
    ("images/HSIL_LSIL_4_12.png#crop256_x0_y512", ["HSIL_LSIL_4_12"]),
    ("/w/raw/riva_pap_smear/images/ASCUS_2_7.png", ["ASCUS_2_7"]),
    ("/w/raw/riva_pap_smear/_derived/crops256_q95/HSIL_14/HSIL_14_1_x0000_y0512.jpg", []),     # crop file, slide dir
    ("HSIL_14 HSIL_LSIL_4", []),                                                                # record groups (slides)
    ("aHSIL_14_1 HSIL_14_1a HSIL_14_1_2 hsil_14_1", []),
])
def test_pattern_finds_whole_patch_stems_only(text, found):
    assert re.findall(M.PATTERN, text) == found


def _write_cache(root, records, sizes):
    cache = root / M.ENTRY
    (cache / "images").mkdir(parents=True)
    (cache / "manifest.json").write_text(json.dumps({"config_hash": "h", "records": len(records),
                                                     "adapter_stats": {"skip:patch_without_box": 1}}))
    (cache / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    for name, n in sizes.items():
        (cache / "images" / name).write_bytes(b"\0" * n)


def _rec(stem, split="train", crop=None):
    slide = slide_of(stem)
    rel = f"images/{stem}.png" + (f"#crop256_x{crop[0]}_y{crop[1]}" if crop else "")
    src = (f"/w/raw/riva_pap_smear/_derived/crops256_q95/{slide}/{stem}_x{crop[0]:04d}_y{crop[1]:04d}.jpg" if crop
           else f"/w/raw/riva_pap_smear/images/{stem}.png")
    return {"group": slide, "relpath": rel, "image_source": src, "image": f"images/{stem}{'_c' if crop else ''}.png",
            "split": split, "official_split": "train"}


def test_cache_patches_reads_names_and_sizes(tmp_path):
    recs = [_rec("LSIL_1_1"), _rec("LSIL_1_1", crop=(0, 768)), _rec("HSIL_LSIL_4_2", split="holdout"),
            _rec("SCC_3_1", crop=(10, 20))]
    _write_cache(tmp_path, recs, {"LSIL_1_1.png": 7, "HSIL_LSIL_4_2.png": 9})
    got = M.cache_patches(tmp_path)
    assert got["manifest"] == {"config_hash": "h", "records": 4, "adapter_stats": {"skip:patch_without_box": 1}}
    assert got["patches"] == {
        "LSIL_1_1": {"group": "LSIL_1", "holdout": False, "patch_records": 1, "crop_records": 1, "train_records": 2,
                     "bytes": 7},
        "HSIL_LSIL_4_2": {"group": "HSIL_LSIL_4", "holdout": True, "patch_records": 1, "crop_records": 0,
                          "train_records": 0, "bytes": 9},
        "SCC_3_1": {"group": "SCC_3", "holdout": False, "patch_records": 0, "crop_records": 1, "train_records": 1,
                    "bytes": None}}


def test_cache_patches_refuses_a_record_naming_another_patch(tmp_path):
    rec = _rec("LSIL_1_1")
    rec["image_source"] = "/w/raw/riva_pap_smear/images/LSIL_1_2.png"
    _write_cache(tmp_path, [rec], {"LSIL_1_1.png": 7})
    with pytest.raises(ValueError, match="holds the ids"):
        M.cache_patches(tmp_path)
    with pytest.raises(FileNotFoundError):
        M.cache_patches(tmp_path / "elsewhere")


# ---- the committed listing and list ---------------------------------------------------------------------------------
def test_committed_listing():
    """The challenge's Kaggle copy as read on 2026-12-03: 828 training and 131 validation patches (the participants'
    report), 81 test images counted only, the annotation CSVs by name and size, the licence field and the rules page."""
    assert LISTED["competition"] == M.COMPETITION and set(LISTED["files"]) == {"train", "val"}
    assert LISTED["folders"] == {"annotations/annotations": 3, "images/images/test": 81, "images/images/train": 828,
                                 "images/images/val": 131}
    assert {k: len(v) for k, v in LISTED["files"].items()} == {"train": 828, "val": 131}
    assert set(LISTED["annotations"]) == {f"annotations/annotations/{n}.csv" for n in ("train", "val", "sample_submission")}
    assert all(re.fullmatch(M.STEM, s) for part in LISTED["files"].values() for s in part)
    assert sum(n for part in LISTED["files"].values() for n in part.values()) == M.ZENODO_IMAGES_BYTES
    assert LISTED["competition_record"]["licence"] == "Attribution 4.0 International (CC BY 4.0)"
    assert "lia-ditella.github.io/rivachallenge" in LISTED["rules"]["rules_page"]
    assert "test/" not in json.dumps(LISTED["files"]) and "images/images/test/" not in json.dumps(LISTED)


def test_committed_list():
    """The 131 validation stems, 11 whole slides; the list names the listing by sha256 and quotes the compliance text."""
    val, train = LISTED["files"]["val"], LISTED["files"]["train"]
    assert DOC["ids"] == sorted(val) and len(DOC["ids"]) == 131
    assert DOC["source"]["kaggle_listing"]["sha256"] == hashlib.sha256(M.LISTING.read_bytes()).hexdigest()
    slides = {slide_of(s) for s in val}
    assert DOC["slides"] == sorted(slides) and len(slides) == 11 and not slides & {slide_of(s) for s in train}
    assert DOC["counts"]["slides"] == {"train": 100, "val": 11, "both": 0}
    assert DOC["not_in_cache"] == {"HSIL_15_18": "val: adapter_args.exclude_patches",
                                   "SCC_3_15": "train: no record (no box and no crop; manifest skip:patch_without_box)"}
    held = DOC["contained_in"][M.ENTRY]
    assert (len(held["train_side_slides"]), held["train_side_patch_records"], held["train_side_crop_records"]) == TRAIN_SIDE
    assert (held["train_side_patches"], held["holdout_patches"], held["holdout_slides"]) == (121, 9, ["HSIL_28", "LSIL_29"])
    assert (held["kept_training_patches"], held["kept_training_records"]) == (783, 3380)
    compliance = " ".join((REPO / "docs" / "compliance.md").read_text().split())
    quote = ("For (4), the 131 RIVA validation patches are identified from the challenge's Kaggle copy and excluded, so "
             "RIVA trains on its 828 training patches.")
    assert quote in compliance and quote in DOC["rule"]
    assert f"{M.ZENODO_IMAGES_BYTES:,}" in E[M.ENTRY]["source"]["download"][0]["note"]


def test_registry_wiring():
    """training_exclude names the list with its pattern and a validation reason, so the card states the exclusion; the
    split reads as the challenge's training split; terms_hash and the compact config hash are those of before."""
    e = E[M.ENTRY]
    te = e["training_exclude"]
    assert te["ids_file"] == M.OUT.name and te["pattern"] == M.PATTERN == DOC["pattern"]
    assert te["since"] == "2026-12-03" and "validation" in te["reason"] and "2026-12-03" in te["reason"]
    assert split_phrase(e) == "official training split; holdout by slide; evaluation-overlap exclusion list applied"
    assert source_split(e) == "official" and "inseparable_eval" not in split_disclosure(e)
    assert split_disclosure(e)["since"] == "2026-12-03"
    assert e["adapter_args"]["exclude_patches"] == {"HSIL_15_18": "keypoints lie in a frame rotated by 90 degrees "
                                                                  "against the stored PNG (alignment_check)"}
    assert terms_hash(e) == TERMS_HASH == load_ledger()[M.ENTRY]["terms_hash"]
    assert load_ledger()[M.ENTRY]["status"] == "approved"
    assert compact_config_hash(e) == CONFIG_HASH


# ---- the compact cache (read-only) ----------------------------------------------------------------------------------
@needs_cache
def test_rebuilt_list_equals_the_committed_one():
    assert M.render(M.load()) == M.OUT.read_text()


@needs_cache
def test_compact_cache_stays_valid():
    manifest = json.loads((compact_root() / M.ENTRY / "manifest.json").read_text())
    assert manifest["config_hash"] == compact_config_hash(E[M.ENTRY]) == CONFIG_HASH


@needs_cache
def test_apply_exclusions_drops_exactly_the_validation_slides():
    """On the training records of the cache (train side, official 'train'), build_shards.apply_exclusions drops the
    validation split's slides and nothing else, so every kept record is a training-split patch."""
    with open(compact_root() / M.ENTRY / "records.jsonl") as f:
        recs = [r for r in map(json.loads, f) if r["split"] == "train" and r.get("official_split", "train") == "train"]
    stats = Counter()
    kept = B.apply_exclusions(E[M.ENTRY], recs, stats)
    gone = {r["group"] for r in recs} - {r["group"] for r in kept}
    assert gone == set(DOC["contained_in"][M.ENTRY]["train_side_slides"])
    slides, patch_records, crop_records = TRAIN_SIDE
    assert len(gone) == slides and len(recs) - len(kept) == patch_records + crop_records
    assert stats[f"training_exclude:{M.OUT.name}:groups"] == slides
    stem = re.compile(M.PATTERN)
    kept_stems = {stem.search(r["relpath"]).group(0) for r in kept}
    assert kept_stems <= set(LISTED["files"]["train"]) and not kept_stems & set(DOC["ids"])
    assert len({s for s in kept_stems}) == DOC["contained_in"][M.ENTRY]["kept_training_patches"]
