"""DMID-ESD (dmid_esd_object_class): registry entry (tier B: the authors' non-commercial statement applied over the record's
CC BY 4.0), ledger row, the RAR download and its extract rules, and the adapter on a synthetic release: folder labels, the
per-folder counts and name patterns, and the layout guards. The real-data test runs once the archive is extracted."""
import copy
import json
import shutil
from collections import Counter
from pathlib import Path

import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, compact_root, iter_dataset, raw_available
from data_engine.adapters.custom.identical_files import identical_groups, sha256_file
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.registry.ledger import DATASETS, load_ledger, terms_hash
from data_engine.registry.validate import validate_entry
from package.model_card import split_phrase

ENTRY = yaml.safe_load((DATASETS / "dmid_esd_object_class.yaml").read_text())
ROOT = "DMID-ESD"


def test_registry_entry():
    assert validate_entry(ENTRY, "dmid_esd_object_class") == []
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "dmid_esd"
    assert ENTRY["split"]["use"] == ["train"] and ENTRY["split"]["official"].startswith("none")
    lic = ENTRY["license"]
    assert lic["tier"] == "B" and lic["commercial_ok"] is False and lic["permission"] is None
    assert "non-commercial" in lic["terms"] and "CC BY 4.0" in lic["terms"]
    assert lic["needs_human"].startswith("(0) LEDGER STAMP PENDING") and "'dmid_esd_object_class - " in lic["needs_human"]
    # the 366 originals are the images of the GMAI-MMBench source 'Bacteria detection with darkfield microscopy' (verification
    # of 2026-12-04; user ruling 'Keep as tier B': tier B kept, origin disclosed), so the entry is a benchmark source
    assert ENTRY["mmbu_source_risk"] == "confirmed_source"
    assert all(s in lic["attribution"] for s in ("Bacteria detection with darkfield microscopy", "Heilbronn University",
                                                 "yangcaosb/darkfield-segnet", "GMAI-MMBench"))
    (ref,) = ENTRY["source"]["download"]
    assert (ref["method"], ref["ref"], ref["bytes"], ref["md5"]) == (
        "http", "https://ndownloader.figshare.com/files/40122634", 345550307, "98dff6aa7e901cd76766f8d123164f07")
    a = ENTRY["adapter_args"]
    assert sorted(a["expected"]) == sorted(lab["native"] for lab in ENTRY["labels"]) == ["erythrocytes", "spirochaete"]
    assert a["holdout_frac"] == 0 and a["prefixes"] == {"erythrocytes": "ero", "spirochaete": "spi"}
    assert split_phrase(ENTRY).startswith("no official split")


def test_inventory_line_carries_the_whole_origin_sentence(tmp_path):
    """tools/training_inventory.py keeps the first 400 characters of every attribution (a cap shared by all datasets and
    left unchanged); the origin of the images comes first in this entry's attribution, so the inventory line carries the
    whole origin sentence (verifier of 2026-12-06: after the citation it was cut to '...Origin of the images: th')."""
    import json
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import training_inventory as T
    att = ENTRY["license"]["attribution"]
    end = "(licence not stated)."
    assert att.startswith("Origin of the images: ") and end in att
    origin = att[: att.index(end) + len(end)]
    assert all(s in origin for s in ("366 original images", "GMAI-MMBench", "'Bacteria detection with darkfield microscopy'",
                                     "Heilbronn University", "CEUR-WS Vol-3611, paper 22",
                                     "the same files, by name and byte size, as the Kaggle upload yangcaosb/darkfield-segnet"))
    assert "also published on Kaggle" not in att
    assert all(s in att[len(origin):] for s in ("Lu G, Fan Z", "doi:10.1016/j.bspc.2025.108595", "doi:10.6084/m9.figshare.22179311.v2"))
    sh = tmp_path / "shards" / "dmid_esd_object_class"
    sh.mkdir(parents=True)
    (sh / "manifest.json").write_text(json.dumps({"dataset_id": "dmid_esd_object_class", "samples": 5,
                                                  "by_task": {"ungrounded_classification": 5}, "adapter_stats": {}}))
    (row,) = T.build(tmp_path / "shards", ["train"])
    assert row["attribution"] == att[:400] and row["attribution"].startswith(origin)


def test_ledger_row_pending_or_human_stamped():
    row = load_ledger()["dmid_esd_object_class"]
    assert row["terms_hash"] == terms_hash(ENTRY) and row["tier"] == "B" and row["status"] in ("pending", "approved")
    assert bool(row["approved_by"]) == bool(row["approved_date"]) == (row["status"] == "approved")


def test_crop_tolerant_check_ran_and_the_user_lifted_the_hold(tmp_path, monkeypatch):
    """needs_human (4) and (7): the crops are cut from the GMAI-MMBench source's own images, so a training_hold (since
    2026-12-05) kept the entry out of shard builds until the crop-tolerant check of their source images against
    GMAI-MMBench VAL and TEST and the whole-image check of the originals had run and their drops were in place. Both ran
    on 2026-12-13 (check version 3, under the user's approval record); the drops are in place through the
    training_exclude list that the check's apply wrote (Lizard's check, docs/compliance.md section 4); and the user lifted
    the hold on 2026-12-14 (chat, 04:37 CET; notes, HOLD LIFTED), so build_shards no longer refuses the entry."""
    from data_engine import build_shards as BS
    from data_engine.decontam import dmid_esd_crop_check as C
    nh = " ".join(ENTRY["license"]["needs_human"].split())
    assert all(s in nh for s in ("(4) ORIGIN", "366 of 366 equal", "keep tier B, disclose the origin",
                                 "(7) CROP-TOLERANT CHECK", "gmai_val and gmai_test", "dmid_esd_crop_drop.json"))
    assert "training_hold" not in ENTRY                    # lifted by the user's decision of 2026-12-14
    te = ENTRY["training_exclude"]                         # written only by the check's result (apply --write-registry)
    doc = json.loads(C.DROP_LIST.read_text())
    assert te["ids_file"] == C.DROP_LIST.name == "dmid_esd_crop_drop.json"
    assert te["pattern"] == doc["pattern"] == C.TRAINING_EXCLUDE_PATTERN and te["since"] == doc["date"] == "2026-12-13"
    c = doc["counts"]
    assert f"{c['crops_dropped']} of {c['crops']} crops dropped" in " ".join(te["reason"].split())
    held = {**ENTRY, "training_hold": {"since": "2026-12-05", "reason": "crop-tolerant check pending"}}
    with pytest.raises(SystemExit, match="training_hold"):  # the mechanism that kept it out until the lift
        BS.build_dataset(held, tmp_path, tmp_path, None)
    monkeypatch.setattr(BS, "iter_dataset", lambda *a, **k: iter(()))   # no records: only the refusal is in question
    man = BS.build_dataset(ENTRY, tmp_path / "raw", tmp_path / "out", BS.MixConfig(workers=1))
    assert man["dataset_id"] == "dmid_esd_object_class" and man["records_adapted_train"] == 0 and man["samples"] == 0


def test_the_users_lift_decision_is_recorded_with_its_counts():
    """The user's decision of 2026-12-14 04:37 CET ('2 yes': lift the DMID-ESD hold, 3,534 rows remaining after every drop
    the check tied to GMAI-MMBench) is recorded in notes after the run it rests on: the approval record of check version
    3, both crop-match sets and the whole-image check, the drop list's sha256 and size, the counts, and the v9.4 round
    under the moonshot per-dataset bar."""
    notes = " ".join(ENTRY["notes"].split())
    assert notes.index("CROP CHECK RUN 2026-12-13 (version 3") < notes.index("HOLD LIFTED 2026-12-14")
    lift = notes.split("HOLD LIFTED 2026-12-14", 1)[1]
    assert all(s in lift for s in (
        "the user's decision in chat, 2026-12-14 04:37 CET: '2 yes'", "'Lift the DMID-ESD hold: 3,534 rows remain",
        "approval_problems() == []", "docs/ledger_decisions/dmid_esd_crop_check_v3.json",
        "gmai_val (4,550 images read, 25 originals matched)", "gmai_test (21,281 images, 52 matched)",
        "19 reference sets, the dev set's included", "41 hits, all among the 52", "sha256 5d52eec0...", "5,377 ids",
        "cuts-only configuration", "197 of the 366 originals and 5,377 of the 11,062 crops dropped",
        "cuts only: 6,529 records, 3,534 rows after the exclusion (erythrocytes 2,996, spirochaete 538)",
        "standard reference-hash dedup of the crops runs in the shard build",
        "enters the v9.4 round subject to the moonshot per-dataset bar"))
    assert 2996 + 538 == 3534 and 6529 - 3534 == 2995


def test_crop_check_drop_list_is_complete_and_build_shards_drops_exactly_its_crops():
    """The committed drop list (dmid_esd_crop_check apply, version 3, run of 2026-12-13 after the builder's crop-match runs
    on gmai_val and gmai_test and the whole-image check) names crops of this release only, every crop of each dropped
    original and every untraced crop (the trace's links, ids only), and build_shards drops exactly those records."""
    from data_engine import build_shards as BS
    from data_engine.decontam import dmid_esd_crop_check as C
    doc = json.loads(C.DROP_LIST.read_text())
    c = doc["counts"]
    assert doc["entry"] == "dmid_esd_object_class" and doc["version"] == C.CHECK_VERSION == 3
    assert (c["crops"], c["originals"]) == (11062, 366) and len(doc["ids"]) == len(set(doc["ids"])) == c["crops_dropped"]
    assert c["crops_dropped"] == c["crops_dropped_with_their_original"] + c["crops_untraced"]
    assert c["crops_kept"] == c["crops"] - c["crops_dropped"] and len(doc["originals"]) == c["originals_dropped"]
    assert set(c["originals_matched_crop_match"]) == set(C.REQUIRED_SETS)
    every = [f"ero_{n}" for n in range(5397)] + [f"spi_{n}" for n in range(5665)]
    assert set(doc["ids"]) <= set(every)
    trace = C.STATE_DIR / C.TRACE
    if trace.is_file():                                    # the trace's links (ids only), when it is on disk
        tr = json.loads(trace.read_text())
        dropped = set(doc["originals"])
        want = {k for k, t in tr["crops"].items() if set(t["originals"]) & dropped} | set(tr["untraced"])
        assert set(doc["ids"]) == want and doc["trace_sha256"] == C.sha256_file(trace)
    recs = [{"group": f"{root}/sub-images/{folder}/{cid}.png", "relpath": f"{root}/sub-images/{folder}/{cid}.png",
             "image_source": f"{root}/sub-images/{folder}/{cid}.png"}
            for root in (ROOT,) for cid in every for folder in ("erythrocytes" if cid.startswith("ero") else "spirochaete",)]
    stats = Counter()
    kept = BS.apply_exclusions(ENTRY, recs, stats)
    assert {Path(r["relpath"]).stem for r in kept} == set(every) - set(doc["ids"])
    assert stats["training_exclude:dmid_esd_crop_drop.json:groups"] == len(doc["ids"])


def test_section_4_line_is_approved_and_adds_the_whole_image_check_of_the_originals():
    """docs/compliance.md section 4 carries the user-approved line of 2026-12-06 for this check, ending with the whole-image
    check of the 366 originals against every reference set (dev included). The stamp line, needs_human (7) and the
    post-stamp build plan say so and no longer call the line pending (prestamp fixes of 2026-12-07); the hold that said so
    too was lifted by the user on 2026-12-14 after both checks (notes, HOLD LIFTED)."""
    compliance = " ".join((Path(__file__).resolve().parents[1] / "docs" / "compliance.md").read_text().split())
    approved = ("Added 2026-12-06 (user approval): a crop-tolerant check of the source images of `dmid_esd_object_class` "
                "against GMAI-MMBench VAL and TEST, as for Lizard.")
    whole = ("The 366 originals are also hashed whole-image against every reference set, the dev set included, and the "
             "crops of a matching original are dropped.")
    assert approved in compliance and whole in compliance.split(approved, 1)[1].split("Added 2026-12-06", 1)[0]
    nh = " ".join(ENTRY["license"]["needs_human"].split())
    stamp = nh.split("Stamp line: ", 1)[1].split("' (1)", 1)[0]
    notes = " ".join(ENTRY["notes"].split())
    for text in (nh, notes):
        assert "to be added by the user" not in text and "once the user's section 4 line exists" not in text
        assert "after a section 4 line recording the user's approval" not in text
    assert "whole-image check of those 366 originals against every reference set, the dev set included" in stamp
    assert "docs/compliance.md section 4, user approval 2026-12-06" in stamp
    seven = nh.split("(7) CROP-TOLERANT", 1)[1]
    assert "its line of 2026-12-06 approved by the user" in seven and "approved by the user on 2026-12-06" in seven
    assert "(e) The same section 4 line has the 366 originals also hashed whole-image against every reference set, the dev " \
           "set included" in seven and "the dev quarantine itself is never read" in seven
    assert "lifted only after (d) and (e)" in seven
    assert "training_hold" not in ENTRY
    lift = notes.split("HOLD LIFTED 2026-12-14", 1)[1]
    assert "gmai_val" in lift and "gmai_test" in lift and "whole-image result (19 reference sets, the dev set's included" in lift
    plan = notes.split("Build after the stamp: ", 1)[1]
    assert plan.index("(3) the crop-tolerant check") < plan.index("(4) the whole-image check of the 366 originals against "
                                                                  "every reference set, the dev set included") \
        < plan.index("(5) hash-dedup of the crops") < plan.index("lift the training_hold") < plan.index("HOLD LIFTED")


def test_extract_rules():
    cfg = _extract_cfg("dmid_esd")
    for name in ("DMID-ESD/sub-images/erythrocytes/ero_1.png", "DMID-ESD/masks/001.png", "DMID-ESD/readme.docx",
                 "DMID-ESD/original images/001.png"):
        assert not _excluded(name, cfg["exclude"]), name
    for name in ("__MACOSX/DMID-ESD/._x", "DMID-ESD/.DS_Store", "DMID-ESD/Thumbs.db"):
        assert _excluded(name, cfg["exclude"]), name


# ---- synthetic release ---------------------------------------------------------------------------------------------------
def make_raw(tmp: Path, n_ery=3, n_spi=2) -> Path:
    raw = tmp / "raw"
    for folder, prefix, n in (("erythrocytes", "ero", n_ery), ("spirochaete", "spi", n_spi)):
        d = raw / ROOT / "sub-images" / folder
        d.mkdir(parents=True)
        for i in range(1, n + 1):                      # distinct crops: the adapter hashes every one (copy rule)
            Image.new("RGB", (24, 20), (10 * i, 20 if prefix == "ero" else 120, 30)).save(d / f"{prefix}_{i}.png")
    (raw / ROOT / "masks").mkdir()
    (raw / ROOT / "readme.docx").write_bytes(b"PK")
    return raw


def run(raw: Path, **args):
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"expected": {"erythrocytes": 3, "spirochaete": 2}, "identical_groups": [],
                              "expected_kept_counts": None, "resized_copies": None, "expected_record_counts": None,
                              **args})   # the release's copy list and resized range name real crops
    stats = Counter()
    return list(iter_dataset(e, raw, raw.parent / "work", stats, source="raw")), stats


def test_records(tmp_path):
    recs, st = run(make_raw(tmp_path))
    assert sorted((Path(r["relpath"]).name, r["labels"]) for r in recs) == [
        ("ero_1.png", ["erythrocytes"]), ("ero_2.png", ["erythrocytes"]), ("ero_3.png", ["erythrocytes"]),
        ("spi_1.png", ["spirochaete"]), ("spi_2.png", ["spirochaete"])]
    assert {r["split"] for r in recs} == {"train"} and all(r["official_split"] == "train" for r in recs)


@pytest.mark.parametrize("problem", ["count", "prefix", "folder", "top_level"])
def test_drift_raises(tmp_path, problem):
    raw = make_raw(tmp_path, n_ery=4 if problem == "count" else 3)
    if problem == "prefix":
        (raw / ROOT / "sub-images" / "spirochaete" / "spi_2.png").rename(raw / ROOT / "sub-images" / "spirochaete" / "ero_9.png")
    if problem == "folder":
        (raw / ROOT / "sub-images" / "leukocytes").mkdir()
    if problem == "top_level":
        (raw / "test").mkdir()
    with pytest.raises(AdapterError):
        run(raw)


# ---- copies (adapter docstring 'Copies'; the identical_files rule) ---------------------------------------------------------
def test_copies_keep_the_first_crop(tmp_path):
    raw = make_raw(tmp_path, n_spi=3)
    sub = raw / ROOT / "sub-images"
    shutil.copyfile(sub / "spirochaete" / "spi_1.png", sub / "spirochaete" / "spi_3.png")
    recs, st = run(raw, expected={"erythrocytes": 3, "spirochaete": 3},
                   identical_groups=[["spirochaete/spi_1.png", "spirochaete/spi_3.png"]],
                   expected_kept_counts={"erythrocytes": 3, "spirochaete": 2})
    assert sorted(Path(r["relpath"]).name for r in recs) == ["ero_1.png", "ero_2.png", "ero_3.png", "spi_1.png", "spi_2.png"]
    assert st["drop:identical_copy"] == 1 and st["label:spirochaete"] == 2


@pytest.mark.parametrize("problem", ["unrecorded", "across_folders", "kept_counts"])
def test_copy_drift_raises_or_drops_both(tmp_path, problem):
    raw = make_raw(tmp_path, n_spi=3)
    sub = raw / ROOT / "sub-images"
    src = sub / ("erythrocytes/ero_1.png" if problem == "across_folders" else "spirochaete/spi_1.png")
    shutil.copyfile(src, sub / "spirochaete" / "spi_3.png")
    args = {"expected": {"erythrocytes": 3, "spirochaete": 3},
            "identical_groups": [[f"{src.parent.name}/{src.name}", "spirochaete/spi_3.png"]],
            "expected_kept_counts": {"erythrocytes": 3, "spirochaete": 2}}
    if problem == "across_folders":                    # two answers for one crop: both dropped
        recs, st = run(raw, **dict(args, expected_kept_counts={"erythrocytes": 2, "spirochaete": 2}))
        assert st["drop:identical_label_conflict"] == 2 and len(recs) == 4
        return
    with pytest.raises(AdapterError):
        run(raw, **dict(args, **({"identical_groups": []} if problem == "unrecorded"
                                 else {"expected_kept_counts": {"erythrocytes": 3, "spirochaete": 3}})))


def test_registry_records_the_release_copies():
    a = ENTRY["adapter_args"]
    groups = a["identical_groups"]
    assert len(groups) == 286 and all(len(g) == 2 for g in groups) and len({k for g in groups for k in g}) == 572
    assert all(k.startswith("spirochaete/spi_") for g in groups for k in g)
    assert a["expected_kept_counts"] == {"erythrocytes": 5397, "spirochaete": 5665 - 286}


# ---- cuts only (adapter docstring 'Cuts only'; coordinator decision of 2026-12-13) ------------------------------------------
def test_resized_copies_are_not_records(tmp_path):
    """The crops adapter_args.resized_copies names are not records (stat drop:resized_copy, after the copy rule); every
    other crop is, and the record counts are checked."""
    raw = make_raw(tmp_path, n_spi=5)
    sub = raw / ROOT / "sub-images"
    shutil.copyfile(sub / "spirochaete" / "spi_3.png", sub / "spirochaete" / "spi_5.png")   # a copy inside the range
    recs, st = run(raw, expected={"erythrocytes": 3, "spirochaete": 5},
                   identical_groups=[["spirochaete/spi_3.png", "spirochaete/spi_5.png"]],
                   expected_kept_counts={"erythrocytes": 3, "spirochaete": 4},
                   resized_copies={"folder": "spirochaete", "first": 3, "last": 5},
                   expected_record_counts={"erythrocytes": 3, "spirochaete": 2})
    assert sorted(Path(r["relpath"]).name for r in recs) == ["ero_1.png", "ero_2.png", "ero_3.png", "spi_1.png", "spi_2.png"]
    assert st["drop:identical_copy"] == 1 and st["drop:resized_copy"] == 2 and st["label:spirochaete"] == 2
    assert st["label:erythrocytes"] == 3 and st["records"] == 5


@pytest.mark.parametrize("problem", ["beyond_release", "unknown_folder", "reversed", "malformed", "record_counts"])
def test_resized_copies_drift_raises(tmp_path, problem):
    raw = make_raw(tmp_path, n_spi=4)
    rc = {"folder": "spirochaete", "first": 3, "last": 4}
    counts = {"erythrocytes": 3, "spirochaete": 2}
    if problem == "beyond_release":
        rc["last"] = 5
    if problem == "unknown_folder":
        rc["folder"] = "leukocytes"
    if problem == "reversed":
        rc.update(first=4, last=3)
    if problem == "malformed":
        rc.pop("last")
    if problem == "record_counts":
        counts["spirochaete"] = 4
    with pytest.raises(AdapterError):
        run(raw, expected={"erythrocytes": 3, "spirochaete": 4}, resized_copies=rc, expected_record_counts=counts)


def test_registry_names_the_resized_copies_of_the_trace():
    """resized_copies is the range of the crop check's layer-C id-groups (RESIZED_FIRST, RESIZED_GROUP x RESIZED_GROUPS
    ids), and the record counts follow from the release counts and the copy rule: erythrocytes as kept, spirochaete the
    cuts spi_0 .. spi_1132 less the one copy among them (spi_689 of spi_578)."""
    from data_engine.decontam import dmid_esd_crop_check as C
    a = ENTRY["adapter_args"]
    rc = a["resized_copies"]
    assert a["prefixes"][rc["folder"]] == C.RESIZED_PREFIX and rc["first"] == C.RESIZED_FIRST
    assert rc["last"] == C.RESIZED_FIRST + C.RESIZED_GROUP * C.RESIZED_GROUPS - 1 == a["expected"][rc["folder"]] - 1
    num = lambda k: int(k.rsplit("_", 1)[1].split(".")[0])                     # noqa: E731
    inside = [g for g in a["identical_groups"] if all(rc["first"] <= num(k) <= rc["last"] for k in g)]
    cuts = [g for g in a["identical_groups"] if all(num(k) < rc["first"] for k in g)]
    assert len(inside) == 285 and len(cuts) == 1 and len(inside) + len(cuts) == len(a["identical_groups"])
    assert a["expected_record_counts"] == {"erythrocytes": a["expected_kept_counts"]["erythrocytes"],
                                           "spirochaete": rc["first"] - len(cuts)} == {"erythrocytes": 5397,
                                                                                         "spirochaete": 1132}


def test_trace_placed_exactly_the_resized_copies_through_layer_c():
    """On the real trace (ids and methods only; skipped without it): the crops layer C traced as resized or rotated
    copies, with the spirochaete crops it could not trace, are exactly resized_copies' range, and every other
    spirochaete crop is a cut (placed by a label-file box or the exact search)."""
    from data_engine.decontam import dmid_esd_crop_check as C
    path = C.STATE_DIR / C.TRACE
    if not path.is_file():
        pytest.skip("DMID-ESD trace not on disk")
    tr = json.loads(path.read_text())
    rc = ENTRY["adapter_args"]["resized_copies"]
    pre = ENTRY["adapter_args"]["prefixes"][rc["folder"]]
    want = {f"{pre}_{n}" for n in range(rc["first"], rc["last"] + 1)}
    layer_c = {c for c, t in tr["crops"].items() if t["method"] in ("resized_nn", "resized_rot")}
    untraced = {c for c in tr["untraced"] if c.startswith(f"{pre}_")}
    cuts = {c for c, t in tr["crops"].items() if c.startswith(f"{pre}_") and t["method"] in ("xml_box", "search")}
    assert layer_c | untraced == want and not layer_c & untraced and not cuts & want
    assert len(cuts) == rc["first"] and len(want) == 4532


REAL = raw_dir(ENTRY)


@pytest.mark.skipif(not raw_available(REAL) or not (REAL / ROOT / "sub-images").is_dir(), reason="DMID-ESD raw not on disk")
def test_real_counts():
    sub = REAL / ROOT / "sub-images"
    got = {d.name: sum(1 for _ in d.iterdir()) for d in sub.iterdir()}
    assert got == {k: int(v) for k, v in ENTRY["adapter_args"]["expected"].items()}


@pytest.mark.skipif(not raw_available(REAL) or not (REAL / ROOT / "sub-images").is_dir(), reason="DMID-ESD raw not on disk")
def test_real_copies():
    """The byte-identical crops of the release are exactly the recorded groups (sha256; numbers only)."""
    sub = REAL / ROOT / "sub-images"
    digests = {f"{d.name}/{p.name}": sha256_file(p) for d in sub.iterdir() for p in d.iterdir()}
    assert {frozenset(g) for g in identical_groups(digests)} == {frozenset(g) for g in ENTRY["adapter_args"]["identical_groups"]}


def test_build_recorded_and_hold_lifted():
    """Built 2026-12-07 (worktree w1b-xray), rebuilt 2026-12-10 with the copy rule and 2026-12-13 with the cuts only
    (resized_copies): the counts are recorded. The training_hold (since 2026-12-05; docs/compliance.md section 4, line of
    2026-12-06) was lifted by the user on 2026-12-14 after the crop check's drops were in place; adapter_args (and so the
    verified cuts-only cache, compact_config_hash) were left as they were."""
    a = ENTRY["adapter_args"]
    assert a["status"].startswith("BUILT 2026-12-07") and "no image of this entry was viewed" in a["status"]
    assert "REBUILT 2026-12-10" in a["status"] and "REBUILT 2026-12-13" in a["status"]
    assert a["verified_counts"] == {"records": {"train": 6529}, "groups": {"train": 6529},
                                    "erythrocytes": {"train": 5397}, "spirochaete": {"train": 1132}}
    assert {k: v["train"] for k, v in a["verified_counts"].items() if k in a["expected"]} == a["expected_record_counts"]
    assert "training_hold" not in ENTRY and "HOLD LIFTED 2026-12-14" in " ".join(ENTRY["notes"].split())


CACHE = compact_root() / "dmid_esd_object_class"


@pytest.mark.skipif(not (CACHE / "manifest.json").is_file(), reason="DMID-ESD compact cache not built")
def test_real_cache_counts():
    mf = json.loads((CACHE / "manifest.json").read_text())
    vc = ENTRY["adapter_args"]["verified_counts"]
    assert mf["records"] == 11062 - 286 - 4247 and mf["splits"] == vc["records"] and mf["n_errors"] == 0
    assert mf["adapter_stats"]["drop:identical_copy"] == 286 and mf["adapter_stats"]["drop:resized_copy"] == 4247
    assert mf["verified"]["ok"] is True and mf["verified"]["missing_in_cache"] == 0
    recs = [json.loads(line) for line in open(CACHE / "records.jsonl")]
    assert Counter(r["labels"][0] for r in recs) == {k: v["train"] for k, v in vc.items() if k in ("erythrocytes", "spirochaete")}
    assert len({r["group"] for r in recs}) == vc["groups"]["train"] and {r["split"] for r in recs} == {"train"}


@pytest.mark.skipif(not (CACHE / "manifest.json").is_file(), reason="DMID-ESD compact cache not built")
def test_real_cache_build_shards_exclusion_leaves_3534_train_rows(tmp_path, monkeypatch):
    """The user's lift of 2026-12-14 rests on this count: build_shards.build_dataset on the current compact cache (the
    cuts-only records; source 'compact', so the verified cache itself) keeps exactly 3,534 train-side rows after the crop
    check's training_exclude, erythrocytes 2,996 and spirochaete 538 (2,995 of the 6,529 records dropped). Sampling and
    rendering are stubbed out (no image is opened) and no deduper is passed: the standard reference-hash dedup runs in
    the real shard build."""
    from data_engine import build_shards as BS
    seen = {}

    def no_plan(entry, records, cfg, rng):              # the rows build_dataset would sample from, kept; nothing rendered
        seen["records"] = list(records)
        return []
    monkeypatch.setattr(BS, "plan_dataset", no_plan)
    monkeypatch.setattr(BS, "iter_dataset", lambda e, raw, work, stats: iter_dataset(e, raw, work, stats, source="compact"))
    man = BS.build_dataset(ENTRY, REAL, tmp_path, BS.MixConfig(workers=1))
    rows = seen["records"]
    assert man["records_adapted_train"] == man["records_after_dedup"] == len(rows) == 3534
    assert Counter(r["labels"][0] for r in rows) == {"erythrocytes": 2996, "spirochaete": 538}
    assert {r["split"] for r in rows} == {r["official_split"] for r in rows} == {"train"}
    st = man["adapter_stats"]
    assert st["compact_cache"] == 1 and st["records"] == st["split:train"] == 6529 and st["official_split_excluded"] == 0
    assert st["training_exclude:dmid_esd_crop_drop.json:groups"] == st["training_exclude:records"] == 6529 - 3534
    from data_engine.decontam import dmid_esd_crop_check as C
    dropped = set(json.loads(C.DROP_LIST.read_text())["ids"])
    assert not {Path(r["relpath"]).stem for r in rows} & dropped
