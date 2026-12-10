"""Tryp (tryp_trypanosome_dic, tryp_trypanosome_phase): registry entries, ledger rows, the committed member list (only the
official training partition; tied to the central directory read on 2026-12-04) and its range-request config, and the
adapter on a synthetic release: per-microscope selection by frame size, YOLO boxes in pixels, video groups, the frame-count
and label-line guards and the validation / test guards. The real-data test runs once the members are fetched."""
import copy
import json
from collections import Counter
from pathlib import Path

import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset, raw_available
from data_engine.adapters.custom import tryp as m
from data_engine.download import _excluded, _extract_cfg, include_names, names_sha256, raw_dir
from data_engine.fetch_lists import tryp_members as tm
from data_engine.registry.ledger import DATASETS, load_ledger, terms_hash
from data_engine.registry.validate import validate_entry
from package.model_card import split_phrase

IDS = ("tryp_trypanosome_dic", "tryp_trypanosome_phase")
ENTRIES = {i: yaml.safe_load((DATASETS / f"{i}.yaml").read_text()) for i in IDS}
LIST = json.loads(tm.OUT.read_text())


# ---- registry, ledger, member list, fetch_config ---------------------------------------------------------------------
@pytest.mark.parametrize("eid", IDS)
def test_registry_entry(eid):
    e = ENTRIES[eid]
    assert validate_entry(e, eid) == []
    assert m.MEMBERS == tm.OUT and m.MEMBERS.is_file()                 # the adapter reads the committed member list
    assert e["adapter"] == "custom" and e["source"]["download_group"] == "tryp"
    assert e["split"]["use"] == ["train"] and e["split"]["group_key"] == "video_id"
    lic = e["license"]
    assert lic["tier"] == "A" and lic["terms"].startswith("CC BY 4.0") and lic["permission"] is None
    assert lic["needs_human"].startswith("(0) LEDGER STAMP PENDING") and "tryp_trypanosome_dic + tryp_trypanosome_phase" in lic["needs_human"]
    (ref,) = e["source"]["download"]
    assert (ref["method"], ref["ref"], ref["bytes"], ref["md5"]) == (
        "http", "https://ndownloader.figshare.com/files/42415056", 4649777630, "c8aec0e86dda12ade5d122c302e9074d")
    assert [lab["native"] for lab in e["labels"]] == ["tryp"]
    # targets are the dataset-native strings (fix of 2026-12-05); the readable forms are synonyms
    assert all(lab["target"] == lab["native"] for lab in e["labels"]) and "trypanosome" in e["labels"][0]["synonyms"]
    assert split_phrase(e) == "official training split; holdout by video"
    a = e["adapter_args"]
    assert (a["microscope"], a["expected_frames"]) == {"tryp_trypanosome_dic": ("IX83", 392),
                                                       "tryp_trypanosome_phase": ("CKX53", 1501)}[eid]
    assert e["metadata"]["submodality"] == {"tryp_trypanosome_dic": "contrast", "tryp_trypanosome_phase": "phase contrast"}[eid]


@pytest.mark.parametrize("eid", IDS)
def test_ledger_row_pending_or_human_stamped(eid):
    row = load_ledger()[eid]
    assert row["terms_hash"] == terms_hash(ENTRIES[eid]) and row["tier"] == "A" and row["status"] in ("pending", "approved")
    assert bool(row["approved_by"]) == bool(row["approved_date"]) == (row["status"] == "approved")


def _lift_comment(eid: str) -> str:
    """The dated comment that replaced the training_hold block (flattened; comments are not YAML data)."""
    lines = (DATASETS / f"{eid}.yaml").read_text().splitlines()
    start = lines.index("# training_hold lifted 2026-12-10 (worktree refsets-1210). The hold, since 2026-12-05 (user "
                        "ruling of 2026-12-04 'Hash")
    block = []
    for line in lines[start:]:
        if not line.startswith("#"):
            break
        block.append(line[1:].strip())
    return " ".join(" ".join(block).split())


@pytest.mark.parametrize("eid", IDS)
def test_test_frames_ruling_hold_lifted_after_the_dedup(eid):
    """User ruling of 2026-12-04 ('Hash test frames'): the 612 official test images become the hash-only reference set
    tryp_test, and both entries stayed out of shard builds (training_hold, since 2026-12-05) until the dedup against it
    had run. Video overlap counts from the central-directory names (fix round 2026-12-05). Lifted 2026-12-10: tryp_test is
    registered with the stager's spec (so build_shards and train.prepare_data require it of every shard folder), the hold
    block is gone, and the dated comment and notes record the install and build_shards' counts against it."""
    from data_engine.build_shards import required_reference_sets
    from data_engine.decontam.build_reference_hashes import TEST_SPLIT_SETS
    from data_engine.decontam.stage_tryp_test import SPEC
    e = ENTRIES[eid]
    nh = " ".join(e["license"]["needs_human"].split())
    assert "of the 88 training videos, 83 also give frames to the validation and 85 to the test partition" in nh
    assert all(s in nh for s in ("Hash test frames", "tryp_test", "the 612 JPEG frames", "never the 612 label files"))
    assert "tryp_test" in e["split"]["official"]["test"] and "positive_images/test" in e["adapter_args"]["never_open"][1]
    assert TEST_SPLIT_SETS["tryp_test"] == SPEC and "tryp_test" in required_reference_sets()
    assert "training_hold" not in e and "stage_tryp_test left" in _lift_comment(eid)
    lift = " ".join(e["notes"].split()).split("TRAINING HOLD LIFTED 2026-12-10", 1)[1]
    assert "1a1cc0077263ab4f22d576b3f3e099ba1152367765d68e5dd5568b98d05d3523" in lift
    assert "registered in build_reference_hashes.TEST_SPLIT_SETS under the docs/compliance.md section 4 line of " \
           "2026-12-06" in lift and "stage_tryp_test left" in lift
    assert "361 records dropped, 0 kept" in lift and "1,374 records dropped, 3 kept" in lift   # both entries' counts


@pytest.mark.parametrize("eid", IDS)
def test_section_4_line_is_approved(eid):
    """docs/compliance.md section 4 carries the user-approved tryp_test line of 2026-12-06. The stamp line, needs_human (5),
    the post-stamp build plan and the comment that replaced the hold (lifted 2026-12-10) say so, no longer call the line
    pending, and name what was left: the stamp, the tryp_test reference set build and the dedup (wording of 2026-12-07)."""
    compliance = " ".join((Path(__file__).resolve().parents[1] / "docs" / "compliance.md").read_text().split())
    line = compliance.split("Added 2026-12-06 (user approval): the Tryp official test frames (`tryp_test`: the 612 JPEG "
                            "images of Tryp/positive_images/test/images/ in the approved Tryp.zip", 1)
    assert len(line) == 2 and "`tryp_trypanosome_dic` and `tryp_trypanosome_phase` enter training only after that " \
                              "dedup." in line[1].split("Added 2026-12-06", 1)[0]
    e = ENTRIES[eid]
    nh = " ".join(e["license"]["needs_human"].split())
    hold = _lift_comment(eid)
    notes = " ".join(e["notes"].split())
    for text in (nh, hold, notes):
        assert "to be added by the user" not in text and "after the user's section 4 line" not in text
        assert "section 4 line recording the user's approval" not in text and "after the stamp and the section 4" not in text
    stamp = nh.split("Stamp line (covers both Tryp rows): '", 1)[1].split("by video.'", 1)[0]
    assert "hashed, then deleted; user ruling 2026-12-04; docs/compliance.md section 4, user approval 2026-12-06)" in stamp
    zero = nh.split("(1) Licence", 1)[0]
    assert "The section 4 line for tryp_test was approved by the user on 2026-12-06 and is in docs/compliance.md" in zero
    assert "what remains is the stamp, then the tryp_test reference set build of (5) and the dedup of both entries " \
           "against it, after which the training_hold is lifted." in zero
    five = nh.split("(5) USER RULING 2026-12-04", 1)[1]
    assert five.startswith(" ('Hash test frames'; docs/compliance.md section 4, its line of 2026-12-06 approved by the user)")
    assert "range-fetched after the stamp (the section 4 line is in place since 2026-12-06)" in five
    assert "only when tryp_test is installed in reference_hashes/ and registered in TEST_SPLIT_SETS under the " \
           "docs/compliance.md section 4 line of 2026-12-06, and the dedup against it has run for both Tryp entries." in hold
    plan = notes.split("Build after the stamp: ", 1)[1]
    assert "(3) the test-frame reference set (license.needs_human (5); its docs/compliance.md section 4 line was approved " \
           "by the user on 2026-12-06, so what remains is the stamp, this build and the dedup of (4)): a reference-only " \
           "receiver" in plan
    assert plan.index("(3) the test-frame reference set") < plan.index("(4) hash-dedup against the reference sets including "
                                                                       "tryp_test") < plan.index("lift the training_hold")


def test_member_list_is_the_training_partition_only():
    names = LIST["members"]
    assert LIST["n_members"] == len(names) == 3787 and LIST["archive_members"] == 6455
    assert LIST["sha256_of_names"] == names_sha256(names) == tm.names_sha256(names)
    assert all(n.startswith("Tryp/positive_images/train/") for n in names)
    assert LIST["counts"]["train:images"] == LIST["counts"]["train:labels"] == 1893
    keep, counts = tm.select(names + ["Tryp/positive_images/test/images/positive_video_001_00000001.jpg",
                                      "Tryp/videos/positive/positive_video_001.MOV", "Tryp/negative_images/x.jpg"])
    assert keep == sorted(names) and counts["skipped:positive_images/test"] == 1
    with pytest.raises(ValueError):
        tm.select(names + ["Tryp/positive_images/train/images/odd.png"])
    with pytest.raises(ValueError):
        tm.select([n for n in names if not n.endswith("_00000608.jpg") or "positive_video_032" not in n])


def test_fetch_config_requests_only_listed_members():
    cfg = _extract_cfg("tryp")
    assert cfg["range_members"] is True and cfg["include_from"] == "fetch_lists/tryp_members.json"
    assert include_names(cfg) == frozenset(LIST["members"])
    assert not [n for n in LIST["members"] if _excluded(n, cfg["exclude"])]
    for name in ("Tryp/positive_images/test/images/a.jpg", "Tryp/positive_images/validation/validation.json",
                 "Tryp/videos/positive/positive_video_001.MOV", "Tryp/negative_images/negative_video_009_00000051.jpg"):
        assert _excluded(name, cfg["exclude"]), name


# ---- synthetic release ---------------------------------------------------------------------------------------------------
FRAMES = {"positive_video_001_00000001": (1360, 1024), "positive_video_001_00000002": (1360, 1024),
          "positive_video_002_00000005": (720, 404), "positive_video_003_00000009": (1920, 1080)}


def make_raw(tmp: Path, frames=None, label=None) -> tuple[Path, Path]:
    frames = frames or FRAMES
    raw = tmp / "raw"
    base = raw / m.TRAIN
    (base / "images").mkdir(parents=True)
    (base / "labels").mkdir(parents=True)
    names = [f"{m.TRAIN}/train.json"]
    for stem, size in frames.items():
        Image.new("RGB", size, (90, 90, 90)).save(base / "images" / f"{stem}.jpg")
        (base / "labels" / f"{stem}.txt").write_text(label or "0 0.5 0.5 0.1 0.2\n0 0.25 0.25 0.05 0.05\n")
        names += [f"{m.TRAIN}/images/{stem}.jpg", f"{m.TRAIN}/labels/{stem}.txt"]
    (base / "train.json").write_text("{}")
    (raw / "_downloads").mkdir()
    lst = tmp / "members.json"
    lst.write_text(json.dumps({"members": sorted(names)}))
    return raw, lst


def run(raw: Path, lst: Path, monkeypatch, eid="tryp_trypanosome_dic", **args):
    e = copy.deepcopy(ENTRIES[eid])
    e["adapter_args"].update({"expected_frames": 2 if eid.endswith("dic") else 2, "exclude_frames": {}, **args})
    monkeypatch.setattr(m, "MEMBERS", lst)
    monkeypatch.setattr(m, "expected_names", lambda path=lst: {n for n in json.loads(lst.read_text())["members"]})
    stats = Counter()
    return list(iter_dataset(e, raw, raw.parent / "work", stats, source="raw")), stats


def test_records_per_microscope(tmp_path, monkeypatch):
    raw, lst = make_raw(tmp_path)
    dic, st = run(raw, lst, monkeypatch)
    assert sorted(r["group"] for r in dic) == ["positive_video_001", "positive_video_001"]
    r = dic[0]
    assert r["labels"] == ["tryp"] and r["count"] == 2 and r["size"] == [1360, 1024]
    assert r["boxes"][0] == pytest.approx([612.0, 409.6, 136.0, 204.8])
    assert st["other_microscope:CKX53"] == 2
    phase, st2 = run(raw, lst, monkeypatch, eid="tryp_trypanosome_phase")
    assert sorted(x["group"] for x in phase) == ["positive_video_002", "positive_video_003"]


@pytest.mark.parametrize("problem", ["count", "line", "size", "mixed_video", "test", "extra"])
def test_drift_raises(tmp_path, monkeypatch, problem):
    frames = dict(FRAMES)
    if problem == "size":
        frames["positive_video_004_00000001"] = (640, 480)
    if problem == "mixed_video":
        frames["positive_video_001_00000003"] = (720, 404)
    raw, lst = make_raw(tmp_path, frames, label="1 0.5 0.5 0.1 0.1\n" if problem == "line" else None)
    if problem == "test":
        (raw / "Tryp" / "positive_images" / "test").mkdir(parents=True)
    if problem == "extra":
        (raw / m.TRAIN / "images" / "positive_video_009_00000001.jpg").write_bytes(b"x")
    with pytest.raises(AdapterError):
        run(raw, lst, monkeypatch, **({"expected_frames": 3} if problem == "count" else {}))


def test_no_usable_split_reads_nothing(tmp_path, monkeypatch):
    raw, lst = make_raw(tmp_path)
    e = copy.deepcopy(ENTRIES["tryp_trypanosome_dic"])
    e["split"]["use"] = ["val"]
    monkeypatch.setattr(m, "check_layout", lambda *a, **k: pytest.fail("the layout was read"))
    assert list(iter_dataset(e, raw, tmp_path / "work", Counter(), source="raw")) == []


REAL = raw_dir(ENTRIES["tryp_trypanosome_dic"])


@pytest.mark.skipif(not raw_available(REAL) or not (REAL / m.TRAIN / "images").is_dir(), reason="Tryp raw not on disk")
def test_real_layout():
    base = m.check_layout(REAL, ENTRIES["tryp_trypanosome_dic"]["adapter_args"]["never_open"], m.expected_names())
    assert len(list((base / "images").iterdir())) == 1893


# ---- excluded frames (build of 2026-12-07: positive_video_028_0000 is a 1,360 x 1,024 frame of a CKX53 video) -------------
def test_excluded_frame_leaves_both_entries_and_the_video_size_check(tmp_path, monkeypatch):
    frames = dict(FRAMES, positive_video_002_0000=(1360, 1024))  # an IX83-sized frame in the CKX53 video 002
    raw, lst = make_raw(tmp_path, frames)
    with pytest.raises(AdapterError, match="video positive_video_002 has frames of sizes"):
        run(raw, lst, monkeypatch, expected_frames=3)
    ex = {"positive_video_002_0000": "test"}
    dic, st = run(raw, lst, monkeypatch, expected_frames=3, exclude_frames=ex)   # counted by size (as Table 2), no record
    assert len(dic) == 2 and st["skip:excluded_frame"] == 1 and "positive_video_002" not in {r["group"] for r in dic}
    phase, st2 = run(raw, lst, monkeypatch, eid="tryp_trypanosome_phase", exclude_frames=ex)
    assert len(phase) == 2 and st2["skip:excluded_frame"] == 1
    assert all(not r["relpath"].endswith("positive_video_002_0000.jpg") for r in dic + phase)


def test_excluded_frame_must_be_in_the_training_partition(tmp_path, monkeypatch):
    raw, lst = make_raw(tmp_path)
    with pytest.raises(AdapterError, match="exclude_frames"):
        run(raw, lst, monkeypatch, exclude_frames={"positive_video_009_00000001": "test"})


def test_registered_excluded_frames_are_the_same_in_both_entries():
    ex = [ENTRIES[i]["adapter_args"]["exclude_frames"] for i in IDS]
    assert ex[0] == ex[1] and sorted(ex[0]) == ["positive_video_028_0000"]
    assert f"Tryp/positive_images/train/images/positive_video_028_0000.jpg" in LIST["members"]


# ---- tiny boxes (build of 2026-12-07: 29 single-click boxes, both sides under 5.2 px; adapter_args.min_box_px) -----------
def test_tiny_boxes_are_dropped_and_the_frame_kept(tmp_path, monkeypatch):
    raw, lst = make_raw(tmp_path, label="0 0.5 0.5 0.1 0.2\n0 0.25 0.25 0.0005 0.0005\n")  # 136 x 205 px and 0.7 x 0.5 px
    recs, st = run(raw, lst, monkeypatch, min_box_px=8)
    assert len(recs) == 2 and all(r["count"] == 1 and len(r["boxes"]) == 1 for r in recs)
    assert st["drop:tiny_box"] == 2 and st["frames_with_tiny_box"] == 2
    keep, _ = run(raw, lst, monkeypatch, min_box_px=0)              # without the rule the sub-pixel box invalidates its frame
    assert keep == []


def test_frame_with_only_tiny_boxes_is_skipped(tmp_path, monkeypatch):
    raw, lst = make_raw(tmp_path, label="0 0.25 0.25 0.001 0.001\n")
    recs, st = run(raw, lst, monkeypatch, min_box_px=8)
    assert recs == [] and st["skip:only_tiny_boxes"] == 2


def test_registered_min_box_px():
    assert [ENTRIES[i]["adapter_args"]["min_box_px"] for i in IDS] == [8, 8]


# ---- the compact caches of the build (numbers only; no image is shown) ------------------------------------------------
def _cache(eid):
    from data_engine.adapters.core import compact_root
    return compact_root() / eid


@pytest.mark.parametrize("eid", IDS)
def test_real_cache_matches_verified_counts(eid):
    """The caches of 2026-12-07 against adapter_args.verified_counts: records, videos and boxes per entry, the same videos
    held out in both entries, no record of the excluded frame, the manifest verified; the caches still match the entries
    after the training_hold was lifted on 2026-12-10 (the lift touched no field of compact_config_hash)."""
    from data_engine.adapters.core import compact_config_hash
    if not (_cache(eid) / "records.jsonl").is_file():
        pytest.skip(f"{eid} cache not built")
    e = ENTRIES[eid]
    recs = [json.loads(x) for x in (_cache(eid) / "records.jsonl").read_text().splitlines()]
    vc = e["adapter_args"]["verified_counts"]
    assert dict(Counter(r["split"] for r in recs)) == vc["records"] == vc["tryp"]
    groups = {}
    for r in recs:
        groups.setdefault(r["split"], set()).add(r["group"])
    assert {k: len(v) for k, v in groups.items()} == vc["groups"] and not groups["train"] & groups["holdout"]
    assert sum(len(r["boxes"]) for r in recs) == vc["boxes"] and all(r["count"] == len(r["boxes"]) > 0 for r in recs)
    assert not any("positive_video_028_0000.jpg" in r["relpath"] for r in recs)
    manifest = json.loads((_cache(eid) / "manifest.json").read_text())
    assert manifest["n_errors"] == 0 and manifest["verified"]["ok"] is True
    assert manifest["config_hash"] == compact_config_hash(e) and manifest["records"] == len(recs)
    assert "training_hold" not in e and "TRAINING HOLD LIFTED 2026-12-10" in e["notes"]


def test_real_caches_hold_out_videos_consistently():
    caches = {eid: _cache(eid) / "records.jsonl" for eid in IDS}
    if not all(p.is_file() for p in caches.values()):
        pytest.skip("Tryp caches not built")
    side = {}
    for eid, p in caches.items():
        for line in p.read_text().splitlines():
            r = json.loads(line)
            assert side.setdefault(r["group"], r["split"]) == r["split"]      # a video is on one side in both entries
