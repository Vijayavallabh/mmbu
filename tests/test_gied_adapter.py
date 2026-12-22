"""GIED (gied_gi_endoscopy; role msv_ood, the ood_v3 probe): the field-of-view crop and the near-duplicate links, the
adapter on a synthetic release (labels from the class folders, byte copies, near-duplicate groups, a conflicting-label
cluster dropped and counted, name-key groups, skipped classes, the refusals before the member review and the
calibration, the layout guards), the numeric calibration summary, the probe build through build_msv (one item per
group), build_shards' refusal, the registry entry and its pending ledger row, and the fetch_config block handed to the
integration worktree. Synthetic images only: nothing here touches the network or real data."""
import copy
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import gied
from data_engine.download import _excluded
from data_engine.guard import ComplianceError
from data_engine.registry.ledger import DATASETS, assert_download_allowed, load_ledger, terms_hash
from data_engine.registry.qa import check_entry
from data_engine.registry.validate import validate_entry

ENTRY = yaml.safe_load((DATASETS / "gied_gi_endoscopy.yaml").read_text())
NATIVES = ["Cancer", "GERD", "GERD Normal", "Polyp", "Polyp Normal", "Spot"]
COUNTS = {"Cancer": 402, "GERD": 996, "GERD Normal": 1132, "Polyp": 959, "Polyp Normal": 3565, "Spot": 445}
REFS = [("https://ndownloader.figshare.com/files/67187042", "GIED_Gestrology_Dataset.zip", 1510390792,
         "1e859f71e90ec8e5192e027a3e121646"),
        ("https://ndownloader.figshare.com/files/67187402", "Forwarding Letter.pdf", 275333,
         "3db296aff6bc3017b570130e40021fbb"),
        ("https://ndownloader.figshare.com/files/67187399", "IRB.pdf", 333492, "41909c7b5dc3e2808879518a07a24d85")]
DRAFTER_TERMS = ("CC BY 4.0 in DataCite (the figshare licence field is empty), but the record's description says 'The "
                 "images are released solely for research and educational purposes.'; registered under the stricter "
                 "reading as research-only (non-commercial) terms, as for dmid_*; the record lists deep learning, "
                 "transfer learning, foundation models and benchmarking among its intended uses. Used here for "
                 "evaluation only (MSV-OOD), never trained")

# The fetch_config block handed over as scratch/v96_prep/fetch_blocks/gied_gi_endoscopy.yaml (key = download group).
EXCLUDE = ["[tT][eE][sS][tT]*", "*/[tT][eE][sS][tT]*", "*[-_. (][tT][eE][sS][tT]*",
           "[vV][aA][lL]*", "*/[vV][aA][lL]*", "*[-_. (][vV][aA][lL]*",
           "*[hH][oO][lL][dD][oO][uU][tT]*", "*[hH][oO][lL][dD][-_ ][oO][uU][tT]*",
           "__MACOSX", "*/__MACOSX", "*/.DS_Store", ".DS_Store", "*/._*", "._*", "*Thumbs.db", "*desktop.ini"]
BLOCK = {"extract": {"manual_reviewed": False, "exclude": EXCLUDE}}

# ---- synthetic frames: a scene in a field of view on the right, on-screen text on the left, black elsewhere ------------
W, H = 160, 120
FOV = (50, 5, 155, 115)                                        # x0, y0, x1, y1
ROOT = "GIED"


def _scene(seed: int, w: int, h: int) -> np.ndarray:
    small = np.random.default_rng(seed).integers(60, 231, (6, 6, 3), dtype=np.uint8)
    return np.clip(np.asarray(Image.fromarray(small).resize((w, h), Image.BICUBIC)), 40, 220).astype(np.uint8)


def _frame(seed: int, text_seed: int = 0, bright: int = 0) -> np.ndarray:
    a = np.zeros((H, W, 3), np.uint8)
    x0, y0, x1, y1 = FOV
    a[y0:y1, x0:x1] = np.clip(_scene(seed, x1 - x0, y1 - y0).astype(int) + bright, 0, 255).astype(np.uint8)
    rng = np.random.default_rng(10_000 + text_seed)
    for row in (10, 22, 34, 46, 58):                           # five lines of white text of random lengths
        a[row:row + 2, 4:4 + int(rng.integers(8, 30))] = 255
    return a


def _save(path: Path, a: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(path, quality=95)


# ---- field of view ------------------------------------------------------------------------------------------------------
def test_fov_box_finds_the_field_of_view_and_leaves_out_the_text():
    grey = np.asarray(Image.fromarray(_frame(1, 3)).convert("L"), dtype=np.float32)
    assert gied.fov_box(grey, 20, 0.5) == FOV
    assert gied.fov_box(np.zeros((40, 60)), 20, 0.5) is None
    im = Image.fromarray(_frame(1, 3))
    assert gied.view_box(im, {"mode": "fov", "thresh": 20, "min_frac": 0.5}) == FOV
    assert gied.view_of(im, {"mode": "fov"}).size == (FOV[2] - FOV[0], FOV[3] - FOV[1])
    assert gied.view_box(im, {"mode": "whole"}) is None and gied.view_of(im, {"mode": "whole"}).size == (W, H)
    tiny = np.zeros((H, W, 3), np.uint8)
    tiny[50:60, 70:80] = 200                                   # under 10% of the frame: not a field of view
    assert gied.view_box(Image.fromarray(tiny), {"mode": "fov"}) is None
    big = Image.fromarray(np.repeat(np.repeat(_frame(1, 3), 4, axis=0), 4, axis=1))   # 640 x 480: found on a 256 px copy
    box = gied.view_box(big, {"mode": "fov"})
    assert all(abs(b - 4 * f) <= 4 for b, f in zip(box, FOV)), box
    for bad in ({"mode": "centre"}, {"mode": "fov", "min_frac": 0}, {"mode": "fov", "thresh": 300}):
        with pytest.raises(ValueError):
            gied.view_box(im, bad)


def test_view_pairs_link_the_same_view_across_text_and_brightness_and_cache(tmp_path):
    _save(tmp_path / "a.jpg", _frame(1, text_seed=1))
    _save(tmp_path / "b.jpg", _frame(1, text_seed=2, bright=10))     # same view, other text, brighter
    _save(tmp_path / "c.jpg", _frame(2, text_seed=1))                # another view, the same text
    paths = {p.name: p for p in sorted(tmp_path.glob("*.jpg"))}
    md5s = {k: gied._md5(p) for k, p in paths.items()}
    cache = tmp_path / "_derived" / "pairs.json"
    tiers = [[0.25, None], [0.40, 12.0]]
    pairs = gied.view_pairs(paths, md5s, tiers, 64, {"mode": "fov", "thresh": 20, "min_frac": 0.5}, cache)
    assert [(x, y) for x, y, _, _ in pairs] == [("a.jpg", "b.jpg")] and pairs[0][2] <= 0.1
    c = json.loads(cache.read_text())
    assert c["images"] == [[k, md5s[k]] for k in sorted(paths)] and c["settings"]["view"]["mode"] == "fov"
    assert gied.view_pairs(paths, md5s, tiers, 64, {"mode": "fov", "thresh": 20, "min_frac": 0.5}, cache) == pairs
    _save(tmp_path / "b.jpg", _frame(3, text_seed=2))                # b replaced: its md5 changes, the cache is rebuilt
    md5s["b.jpg"] = gied._md5(paths["b.jpg"])
    assert gied.view_pairs(paths, md5s, tiers, 64, {"mode": "fov", "thresh": 20, "min_frac": 0.5}, cache) == []


def test_name_links():
    rels = ["R/Polyp/P7_a.jpg", "R/Polyp Normal/P7_b.jpg", "R/GERD/P8_a.jpg", "R/GERD/x.jpg"]
    assert gied.name_links(rels, r"^(?P<k>P\d+)_") == [("R/Polyp Normal/P7_b.jpg", "R/Polyp/P7_a.jpg")]
    assert gied.name_links(rels, None) == []


# ---- adapter on a synthetic release ------------------------------------------------------------------------------------
N = 3                                                          # distinct views per class in the synthetic release


def make_raw(tmp: Path) -> Path:
    """Seeds 101-118: Cancer 101-103, GERD 104-106, GERD Normal 107-109, Polyp 110-112, Polyp Normal 113-115, Spot
    116-118; plus a byte copy in GERD (of 104), a near-duplicate in Polyp (of 110) and a GERD Normal view (107) filed
    again under Polyp Normal (a label conflict)."""
    raw = tmp / "raw"
    base = raw / ROOT
    seed = 100
    for c in NATIVES:
        for _ in range(N):
            seed += 1
            _save(base / c / f"IMG_{seed:04d}.jpg", _frame(seed, text_seed=seed))
    (base / "GERD" / "IMG_9001.jpg").write_bytes((base / "GERD" / "IMG_0104.jpg").read_bytes())
    _save(base / "Polyp" / "IMG_9002.jpg", _frame(110, text_seed=77, bright=10))
    _save(base / "Polyp Normal" / "IMG_9003.jpg", _frame(107, text_seed=78, bright=8))
    return raw


FILES = {c: N for c in NATIVES} | {"GERD": N + 1, "Polyp": N + 1, "Polyp Normal": N + 1}


def _entry(**args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"root": ROOT, "label_values": {c: c for c in NATIVES}, "expected_counts": dict(FILES),
                              "near_dup_calibrated": True, **args})
    return e


def _run(raw: Path, entry: dict | None = None):
    st = Counter()
    recs = list(iter_dataset(entry or _entry(), raw, raw.parent / "work", st, source="raw"))
    return {Path(r["relpath"]).name: r for r in recs}, st


def test_records_labels_copies_conflicts_and_groups(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw)
    assert len(by) == 6 * N + 3 - 1 - 2 == 18
    assert st["skip:duplicate_image"] == 1 and "IMG_9001.jpg" not in by and "IMG_0104.jpg" in by
    assert st["conflicting_label_clusters"] == 1 and st["skip:conflicting_label_cluster"] == 2
    assert "IMG_0107.jpg" not in by and "IMG_9003.jpg" not in by
    assert {r["official_split"] for r in by.values()} == {"train"}
    assert {tuple(r["labels"]) for r in by.values()} == {(c,) for c in NATIVES}
    assert by["IMG_9002.jpg"]["group"] == by["IMG_0110.jpg"]["group"] == f"{ROOT}/Polyp/IMG_0110.jpg"
    assert by["IMG_9002.jpg"]["cluster_size"] == 2 and by["IMG_0111.jpg"]["cluster_size"] == 1
    assert by["IMG_0101.jpg"]["relpath"] == f"{ROOT}/Cancer/IMG_0101.jpg" and by["IMG_0101.jpg"]["size"] == [W, H]
    assert len({r["group"] for r in by.values()}) == st["groups"] == 17 and st["largest_group"] == 2
    assert st["records_in_multi_record_groups"] == 2 and not st.get("invalid_records")
    assert all(r["count"] is None and not r["boxes"] and r["mask"] is None for r in by.values())   # no counting row
    assert (raw / "_derived" / "near_dup_pairs.json").exists()


def test_name_keys_join_groups_without_making_conflicts(tmp_path):
    raw = make_raw(tmp_path)
    _save(raw / ROOT / "Polyp" / "P7_a.jpg", _frame(201, 1))
    _save(raw / ROOT / "Polyp Normal" / "P7_b.jpg", _frame(202, 2))
    files = FILES | {"Polyp": N + 2, "Polyp Normal": N + 2}
    by, st = _run(raw, _entry(expected_counts=files, link_from=r"^(?P<k>P\d+)_"))
    assert by["P7_a.jpg"]["group"] == by["P7_b.jpg"]["group"] and by["P7_a.jpg"]["cluster_size"] == 2
    assert st["conflicting_label_clusters"] == 1 and len(by) == 20 and st["groups"] == 18


def test_skipped_classes_are_counted_and_never_opened(tmp_path):
    raw = make_raw(tmp_path)
    (raw / ROOT / "Spot" / "IMG_8888.jpg").write_bytes(b"not a jpeg")    # would fail if it were opened
    by, st = _run(raw, _entry(expected_counts=FILES | {"Spot": N + 1}, skip_classes=["Spot"]))
    assert len(by) == 18 - N and not any(r["labels"] == ["Spot"] for r in by.values())
    assert st["skip:class_not_used"] == N + 1


@pytest.mark.parametrize("missing", ["root", "label_values", "calibration"])
def test_refuses_before_the_member_review_and_the_calibration(tmp_path, missing):
    raw = make_raw(tmp_path)
    e = {"root": _entry(root=None), "label_values": _entry(label_values=None),
         "calibration": _entry(near_dup_calibrated=False)}[missing]
    with pytest.raises(AdapterError, match="member review" if missing != "calibration" else "calibrat"):
        _run(raw, e)
    if ENTRY["adapter_args"]["root"] is None:                  # the registry entry as committed (before the review)
        with pytest.raises(AdapterError, match="member review"):
            _run(raw, ENTRY)


@pytest.mark.parametrize("damage", ["extra_folder", "loose_file", "bad_name", "count", "missing_root", "label_values"])
def test_layout_drift_raises(tmp_path, damage):
    raw = make_raw(tmp_path)
    base = raw / ROOT
    e = _entry()
    if damage == "extra_folder":
        (base / "test").mkdir()
    elif damage == "loose_file":
        (base / "Spot" / "Thumbs.db").write_bytes(b"x")
    elif damage == "bad_name":
        sorted((base / "Cancer").iterdir())[0].rename(base / "Cancer" / "x.png")
    elif damage == "count":
        sorted((base / "Spot").iterdir())[0].unlink()
    elif damage == "missing_root":
        base.rename(raw / "Dataset")
    else:
        e = _entry(label_values={c: c for c in NATIVES[:-1]} | {"Spot": "Cancer"})
    with pytest.raises(AdapterError):
        _run(raw, e)


def test_no_usable_split_reads_nothing(tmp_path):
    e = _entry()
    e["split"]["use"] = ["val"]
    by, st = _run(tmp_path / "missing_raw", e)                 # the raw dir is never listed
    assert not by and st["skipped_split:train"] == 1


# ---- numeric calibration -----------------------------------------------------------------------------------------------
def test_calibrate_summarises_sizes_views_neighbours_and_tier_sets(tmp_path):
    raw = make_raw(tmp_path)
    images = gied.list_images(raw / ROOT, {c: c for c in NATIVES}, FILES)
    s = gied.calibrate(images, raw, {"mode": "fov", "thresh": 20, "min_frac": 0.5}, 64,
                       tier_sets=[[[0.25, None], [0.40, 12.0]], [[0.45, None]]])
    assert s["images"] == 21 and s["per_native"] == FILES
    size = s["sizes"][f"{W}x{H}"]
    assert size["images"] == 21 and size["whole_frame"] == 0
    want = [FOV[0] / W, FOV[1] / H, FOV[2] / W, FOV[3] / H]
    assert all(abs(a - b) <= 0.02 for a, b in zip(size["box_frac_median"], want)), size
    assert s["nearest"]["same_class"]["images"] + s["nearest"]["other_class"]["images"] == 21
    first = s["tier_sets"][0]
    assert first["tiers"] == [[0.25, None], [0.40, 12.0]] and first["linked_pairs"] == 3 and first["cross_class_pairs"] == 1
    assert (first["groups"], first["duplicate_images"], first["conflicting_label_clusters"]) == (17, 1, 1)
    assert first["records_in_conflicting_label_clusters"] == 2 and first["groups_per_native"]["GERD Normal"] == 2
    assert s["tier_sets"][1]["linked_pairs"] >= first["linked_pairs"]


def test_calibrate_cli_refuses_before_the_stamp():
    if load_ledger()["gied_gi_endoscopy"]["status"] == "approved":
        pytest.skip("the row is stamped")
    with pytest.raises(ComplianceError):
        gied.main(["--calibrate", "--raw", "/nonexistent"])


# ---- the probe build: build_msv uses every record, one item per group --------------------------------------------------
def test_build_msv_takes_every_record_and_one_item_per_group(tmp_path, monkeypatch):
    from data_engine.msv import build_msv
    monkeypatch.setenv("MMBU_COMPACT_ROOT", str(tmp_path / "compact"))
    raw = make_raw(tmp_path)
    bank = yaml.safe_load(build_msv.BANK.read_text())
    items, meta, st = build_msv.build_dataset_items(_entry(), raw, tmp_path / "out", bank, random.Random("t"),
                                                    per_class=2, max_items=240, max_per_group=1)
    assert st["holdout_records"] == 18                         # every record, whatever its group-hash side
    assert len(items) == 12 and len({i["group"] for i in items}) == 12
    assert {i["msv_split"] for i in items} == {"ood"}
    targets = {lab["target"] for lab in ENTRY["labels"]}
    assert {i["answer"] for i in items} == targets
    for m in meta:
        gt = m["metadata_gt"]
        assert gt["modality"] == "endoscopy" and gt["medical_domain"] == "gastroenterology"
        assert gt["body_part"] in {"esophagus", "stomach", "gastrointestinal tract"}
        assert ("submodality" in gt) == (gt["body_part"] != "gastrointestinal tract")


def test_build_shards_refuses_the_probe():
    from data_engine.build_shards import build_dataset
    with pytest.raises(SystemExit, match="evaluation-only"):
        build_dataset(ENTRY, Path("/nonexistent"), Path("/nonexistent"), None)


# ---- registry entry and ledger row -------------------------------------------------------------------------------------
def test_registry_entry():
    assert validate_entry(ENTRY) == [] and check_entry(ENTRY) == []
    assert ENTRY["role"] == "msv_ood" and ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "gied"
    assert ENTRY["split"]["use"] == ["train"] and ENTRY["split"]["group_key"] == "near_duplicate_cluster"
    assert ENTRY["split"]["official"]["test"] == "none" and "training_hold" not in ENTRY
    a = ENTRY["adapter_args"]
    assert a["expected_counts"] == COUNTS and sum(COUNTS.values()) == 7499
    assert [lab["native"] for lab in ENTRY["labels"]] == NATIVES
    assert 0 < a["holdout_frac"] == 0.08                       # NA-10: no new entry gets holdout_frac 0
    assert set(ENTRY["metadata"]["per_class_overrides"]) <= set(NATIVES)
    assert "specificity_provenance" not in ENTRY["metadata"]
    assert ENTRY["mmbu_source_risk"] == "nc_hidden_only" and ENTRY["source"]["paper"] is None
    assert [(r["ref"], r["filename"], r["bytes"], r["md5"]) for r in ENTRY["source"]["download"]] == REFS
    assert all(r["method"] == "http" for r in ENTRY["source"]["download"])
    lic = ENTRY["license"]
    assert lic["terms"] == DRAFTER_TERMS and lic["url"] == "https://creativecommons.org/licenses/by/4.0/"
    assert (lic["tier"], lic["redistribution_ok"], lic["derivatives_ok"], lic["commercial_ok"]) == ("B", False, True, False)
    assert lic["generator"] is None and lic["permission"] is None
    assert lic["needs_human"].startswith("(0) LEDGER STAMP PENDING") and "GastroEndoNet" in lic["needs_human"]
    if a["root"] is None:                                      # before the member review
        assert a["label_values"] is None and a["near_dup_calibrated"] is False
    else:
        assert sorted(a["label_values"].values()) == NATIVES


def test_ledger_row_is_pending_until_the_user_stamps_it():
    row = load_ledger()["gied_gi_endoscopy"]
    assert row["terms_hash"] == terms_hash(ENTRY) and row["tier"] == "B" and row["mmbu_source_risk"] == "nc_hidden_only"
    assert row["host"] == "doi.org ndownloader.figshare.com"
    assert row["download_refs"] == " ".join(f"http:{r[0]}" for r in REFS)
    assert row["split_policy"] == "use=train; group=near_duplicate_cluster"
    assert row["status"] in ("pending", "approved")
    if row["status"] == "pending":
        assert row["approved_by"] == row["approved_date"] == ""
        with pytest.raises(ComplianceError, match="human must approve"):
            assert_download_allowed("gied_gi_endoscopy", REFS[0][0])


def test_download_gate_keeps_to_the_entry_hosts():
    stamped = {"gied_gi_endoscopy": {"status": "approved", "approved_by": "x", "approved_date": "2026-12-22",
                                     "terms_hash": terms_hash(ENTRY)}}
    for ref, *_ in REFS:
        assert_download_allowed("gied_gi_endoscopy", ref, stamped, {"gied_gi_endoscopy": ENTRY})
    with pytest.raises(ComplianceError, match="allowlist"):
        assert_download_allowed("gied_gi_endoscopy", "https://figshare.com/ndownloader/files/67187042", stamped,
                                {"gied_gi_endoscopy": ENTRY})


# ---- fetch_config block ------------------------------------------------------------------------------------------------
def test_exclude_globs_keep_real_names_and_skip_split_and_os_metadata():
    for name in ("GIED_Gestrology_Dataset.zip", "IRB.pdf", "Forwarding Letter.pdf",                 # the drop itself
                 "GIED_Gestrology_Dataset/Cancer/IMG_0001.jpg", "GIED_Gestrology_Dataset/GERD Normal/1 (2).JPG",
                 "GIED Gastrointestinal Endoscopy Dataset/Polyp Normal/x.jpeg",                       # 'intesTinal'
                 "Gastrointestinal_Dataset/Spot/Spot_01.jpg", "GIED/GERD/Intestinal_view.jpg", "Polyp/a.jpg"):
        assert not _excluded(name, EXCLUDE), name
    for name in ("test/x.jpg", "Test/Cancer/x.jpg", "GIED/test/Cancer/x.jpg", "GIED/TEST_SET/x.jpg",
                 "GIED/Testing/x.jpg", "GIED/Cancer/test_1.jpg", "GIED/Cancer/img_test.jpg", "GIED/Cancer/a (test).jpg",
                 "val/x.jpg", "GIED/val/x.jpg", "GIED/Val/x.jpg", "GIED/valid/x.jpg", "GIED/Validation/x.jpg",
                 "GIED/Cancer/x_val.jpg", "GIED/holdout/x.jpg", "GIED/Hold-out/x.jpg", "GIED/HOLD_OUT/x.jpg",
                 "__MACOSX/GIED/._x.jpg", "GIED/.DS_Store", ".DS_Store", "GIED/Cancer/._x.jpg", "GIED/Spot/Thumbs.db",
                 "GIED/desktop.ini"):
        assert _excluded(name, EXCLUDE), name


def test_fetch_config_block_once_merged():
    from data_engine.download import _extract_cfg
    cfg = _extract_cfg("gied")
    if not cfg:
        pytest.skip("fetch_config block not merged yet (handed over as scratch/v96_prep/fetch_blocks)")
    assert cfg["exclude"] == EXCLUDE and isinstance(cfg["manual_reviewed"], bool)
    if cfg["manual_reviewed"]:                                 # the review records the layout in the registry entry
        assert ENTRY["adapter_args"]["root"] and ENTRY["adapter_args"]["label_values"]
