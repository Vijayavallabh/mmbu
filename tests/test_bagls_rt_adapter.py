"""BAGLS-RT (bagls_rt): registry entry, ledger row and member-review rules, and the adapter on a synthetic release: the
cross-entry check gate (pending refuses before anything is read; clear runs; linked needs the user's decision and applies
group_merge / drop_videos), grey-level maps thresholded and written as binary maps, frame selection, 'rt_video' groups merged
over a shared frame, sides under the shared holdout namespace 'bagls', and the layout / never-open / encoding guards. The
real-data tests run on the release extracted after the stamp (2026-12-01; skipped once its raw files are released) and on
its compact cache."""
import copy
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image, ImageDraw

from data_engine.adapters.core import AdapterError, Context, compact_root, iter_dataset
from data_engine.adapters.custom import bagls_rt as m
from data_engine.download import _excluded, _extract_cfg, _wanted, download_dataset, raw_dir
from data_engine.registry.ledger import DATASETS, load_ledger, terms_hash
from data_engine.registry.validate import validate_entry

ENTRY = yaml.safe_load((DATASETS / "bagls_rt.yaml").read_text())
REAL = raw_dir(ENTRY)


# ---- registry entry, ledger row, route ---------------------------------------------------------------------------------------
def test_registry_entry():
    assert validate_entry(ENTRY, "bagls_rt") == []
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "bagls_rt"
    assert ENTRY["split"]["use"] == ["train"] and ENTRY["split"]["group_key"] == "video_id"
    assert "2,800 frames of 56 videos" in ENTRY["split"]["official"]["test"]
    lic = ENTRY["license"]
    assert lic["tier"] == "A" and lic["terms"].startswith("CC BY 4.0") and lic["permission"] is None
    assert "api.datacite.org" in lic["evidence"] and "2026-12-01" in lic["evidence"]
    assert ENTRY["mmbu_source_risk"] == "possible_source"
    refs = ENTRY["source"]["download"]
    assert [(r["method"], r["filename"], r["bytes"], r["md5"]) for r in refs] == [
        ("manual", "training.zip", 1807990421, "d47d04c1fc909d31f7756403b09599fd")]
    assert refs[0]["ref"] == "https://zenodo.org/records/7113473/files/training.zip?download=1"
    assert not any("test" in str(r.get("ref", "")).lower() for r in refs)
    assert [lab["native"] for lab in ENTRY["labels"]] == ["glottis"]
    a = ENTRY["adapter_args"]
    assert (a["root"], a["expected_frames"], a["expected_videos"], a["frames_per_video"]) == ("training", 18250, 211, [50, 100])
    assert a["mask_threshold"] == 128 and a["mask_values"] == {"255": "glottis"} and a["min_area"] == 16
    assert a["max_per_video"] == 20 and a["near_dup_tiers"] == [[0.25, 4.0]] and a["group_prefix"] == "rt_video"
    assert a["holdout_namespace"] == "bagls" and a["holdout_frac"] == 0.08
    assert set(a["never_open"]) == {"test/", "test.zip"}
    chk = a["cross_entry_check"]
    assert chk["against"] == ["bagls_glottis", "fehling_glottis"] and chk["status"] in m.STATES
    if chk["status"] == "pending":                      # registered state: no result, no merge, nothing built
        assert chk["result"] is None and not a["group_merge"] and not a["drop_videos"]
        assert "verified_counts" not in a and "training_hold" not in ENTRY
    else:                                               # built: the check's summary and the counts are recorded
        assert chk["result"] and "verified_counts" in a and "training_hold" not in ENTRY
        vc = a["verified_counts"]
        assert sum(vc["records"].values()) == sum(vc["glottis"].values()) <= a["expected_videos"] * a["max_per_video"]
    if chk["status"] == "clear":                        # no shared recording: nothing joins a BAGLS group, nothing dropped
        assert not a["group_merge"] and not a["drop_videos"] and chk["user_decision"] is None
        assert "Verdict clear" in chk["result"] and "/home/prachh/work/mmbu/dedup_only/glottis_features" in chk["result"]


def test_ledger_row_pending_or_human_stamped():
    row = load_ledger()["bagls_rt"]
    assert row["terms_hash"] == terms_hash(ENTRY) and row["tier"] == "A"
    assert row["status"] in ("pending", "approved")
    if row["status"] == "approved":                     # a person's stamp, complete
        assert row["approved_by"] and row["approved_date"]
    else:
        assert not row["approved_by"] and not row["approved_date"]


def test_server_never_fetches_it(tmp_path):
    log = download_dataset("bagls_rt", raw_root=tmp_path, dry_run=True)
    assert not log.get("files") and not any(tmp_path.rglob("*.zip"))


def test_member_rules_keep_the_training_triples_and_stop_test_and_the_rar():
    cfg = _extract_cfg("bagls_rt")
    assert cfg["manual_reviewed"] is True and not cfg.get("include_from")
    for name in ("training/0.png", "training/0_seg.png", "training/0.meta", "training/18249.meta", "training/9999_seg.png"):
        assert _wanted(name, False, cfg["exclude"], None), name
    for name in ("test.zip", "test/0.png", "test/test/0.meta", "Test/0.png", "x/TEST/1.png", "BAGLS-RT.rar", "bagls-rt.RAR",
                 "val/0.png", "training/val/1.png", "Validation/0.png", "__MACOSX/training/._0.png", "training/.DS_Store",
                 "training/Thumbs.db"):
        assert _excluded(name, cfg["exclude"]), name


# ---- synthetic release -------------------------------------------------------------------------------------------------------
VIDEOS = {3: 6, 7: 6, 40: 6}                    # Video Id: frames (frames_per_video [6] in the test entry)
H, W = 64, 32


def _frame(seed: int) -> np.ndarray:
    small = np.random.default_rng(seed).integers(0, 256, (4, 2, 3), dtype=np.uint8)
    return np.asarray(Image.fromarray(small).resize((W, H), Image.BICUBIC))


def _map(width: int, speck: bool = False) -> Image.Image:
    """Grey-level map: a glottis core of 255 with a ring of 200 (kept) and an outer ring of 100 (dropped)."""
    im = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(im)
    if speck:
        d.point([(3, 3), (4, 3)], fill=255)                                  # 2 px, under min_area
    elif width:
        d.rectangle([12, 8, 16 + width, 52], fill=100)
        d.rectangle([13, 9, 15 + width, 51], fill=200)
        d.rectangle([14, 10, 14 + width, 50], fill=255)
    return im


def make_raw(tmp: Path) -> Path:
    raw = tmp / "raw"
    base = raw / "training"
    base.mkdir(parents=True)
    n = 0
    for vid, k in VIDEOS.items():
        for i in range(k):
            Image.fromarray(_frame(100 * vid + i)).save(base / f"{n}.png")
            width = 0 if i == 0 else i                                       # frame 0 of a video: closed glottis
            _map(width, speck=(vid == 40 and i == 1)).save(base / f"{n}_seg.png")
            (base / f"{n}.meta").write_text(json.dumps({"Video Id": vid, "Camera": "x", "Color": False}))
            n += 1
    (base / "9.png").write_bytes((base / "2.png").read_bytes())             # video 7 frame 3 = video 3 frame 2
    (raw / "_downloads").mkdir()
    (raw / "download_log.jsonl").write_text("{}\n")
    return raw


CLEAR = {"status": "clear", "against": ["bagls_glottis", "fehling_glottis"], "result": "synthetic: no shared recording",
         "user_decision": None}


def _entry(**args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"expected_frames": sum(VIDEOS.values()), "expected_videos": len(VIDEOS),
                              "frames_per_video": [6], "max_per_video": 3, "cross_entry_check": dict(CLEAR),
                              "group_merge": {}, "drop_videos": [], **args})
    return e


def _run(raw: Path, entry: dict | None = None, **args):
    st = Counter()
    recs = list(iter_dataset(entry or _entry(**args), raw, raw.parent / "work", st, source="raw"))
    return {r["frame"]: r for r in recs}, st


def _side(group: str) -> str:
    return Context({"id": "bagls"}, Path("."), Path("."), {"holdout_frac": 0.08}).assign(group)


def test_records_threshold_selection_groups_and_sides(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw)
    assert st["skip:empty_map"] == 3 and st["skip:glottis_below_min_area"] == 1
    assert len(by) == 9 and st["skip:not_sampled"] == 18 - 3 - 1 - 9 and st["videos_under_max_per_video"] == 0
    assert st["cross_video_links"] == 1 and st["groups"] == 2 and st["videos"] == 3
    assert {by[f]["group"] for f in by if by[f]["video_id"] in (3, 7)} == {"rt_video3"}
    assert {by[f]["group"] for f in by if by[f]["video_id"] == 40} == {"rt_video40"}
    for r in by.values():                       # the side is the shared namespace's hash, not this entry's own
        assert r["split"] == _side(r["group"])
    # thresholding: the 255 core and the 200 ring are glottis, the 100 ring is not
    for vid in VIDEOS:
        areas = sorted(r["glottal_area_px"] for r in by.values() if r["video_id"] == vid)
        assert len(areas) == 3 and areas[-1] == (5 + 3) * 43
    assert st["maps_with_grey_levels"] == 18 - 3 - 1 and st["grey_px"] > st["grey_px_at_or_above_threshold"] > 0
    r = by[max(by)]
    assert r["labels"] == r["mask_labels"] == ["glottis"] and r["mask_values"] == {"255": "glottis"}
    assert r["box_labels"] == ["glottis"] * len(r["boxes"]) == ["glottis"] and r["count"] == 1 and r["size"] == [W, H]
    assert r["official_split"] == "train" and r["relpath"] == f"training/{r['frame']}.png"
    written = np.asarray(Image.open(r["mask"]))
    assert Path(r["mask"]).parent == raw.parent / "work" / "masks" and set(np.unique(written)) == {0, 255}
    assert int((written == 255).sum()) == r["glottal_area_px"]
    assert r["boxes"] == [[13.0, 9.0, r["glottal_area_px"] / 43, 43.0]]      # the 200 ring's outline (x 13-20, y 9-51)
    assert not st.get("invalid_records") and (raw / "_derived" / "near_dup_pairs.json").exists()


@pytest.mark.parametrize("check", [{"status": "pending", "result": None}, {"status": "unknown", "result": "x"},
                                   {"status": "clear", "result": None},
                                   {"status": "linked", "result": "x", "user_decision": None}])
def test_cross_entry_gate_refuses_before_reading(tmp_path, check):
    raw = tmp_path / "missing_raw"                     # nothing on disk: the gate must refuse before any read
    with pytest.raises(AdapterError, match="cross_entry_check|hash check|shared recordings"):
        _run(raw, cross_entry_check={**CLEAR, **check})


def test_registered_entry_refuses_while_the_check_is_pending(tmp_path):
    if ENTRY["adapter_args"]["cross_entry_check"]["status"] != "pending":
        pytest.skip("the cross-entry check has been recorded")
    raw = make_raw(tmp_path)
    with pytest.raises(AdapterError, match="pending"):
        _run(raw, entry=copy.deepcopy(ENTRY))


def test_clear_check_refuses_merges(tmp_path):
    raw = make_raw(tmp_path)
    with pytest.raises(AdapterError, match="clear"):
        _run(raw, group_merge={"rt_video40": "video86"})
    with pytest.raises(AdapterError, match="clear"):
        _run(raw, drop_videos=[40])


def test_linked_merge_and_drop(tmp_path):
    raw = make_raw(tmp_path)
    linked = {**CLEAR, "status": "linked", "result": "synthetic: rt 7 ~ BAGLS 86", "user_decision": "synthetic ruling"}
    by, st = _run(raw, cross_entry_check=linked, group_merge={"rt_video7": "video86"})
    # video 7 shares a frame with video 3, so the whole component joins BAGLS video86 and takes its side
    assert {by[f]["group"] for f in by if by[f]["video_id"] in (3, 7)} == {"video86"}
    assert all(r["split"] == _side("video86") for r in by.values() if r["video_id"] in (3, 7))
    assert st["groups_merged_into_bagls"] == 1
    # dropped videos: their frames and maps are never read (a broken map there raises nothing)
    Image.new("L", (W, H), 1).save(raw / "training" / "13_seg.png")          # video 40, a 0 / 1 map
    by, st = _run(raw, cross_entry_check=linked, drop_videos=[40])
    assert {r["video_id"] for r in by.values()} == {3, 7} and st["skip:dropped_video_frames"] == 6
    _map(1, speck=True).save(raw / "training" / "13_seg.png")                # restored, so only the bad arguments can raise
    for bad, msg in (({"group_merge": {"rt_video99": "video86"}}, "not in the release"),
                     ({"drop_videos": [99]}, "not in the release"),
                     ({"group_merge": {"rt_video7": "86"}}, "maps"), ({"group_merge": {"video7": "video86"}}, "maps")):
        with pytest.raises(AdapterError, match=msg):
            _run(raw, cross_entry_check=linked, **bad)
    with pytest.raises(AdapterError, match="group_merge or drop_videos"):
        _run(raw, cross_entry_check=linked)


def test_merge_conflict_raises(tmp_path):
    raw = make_raw(tmp_path)
    linked = {**CLEAR, "status": "linked", "result": "x", "user_decision": "y"}
    with pytest.raises(AdapterError, match="conflict"):     # videos 3 and 7 form one component
        _run(raw, cross_entry_check=linked, group_merge={"rt_video3": "video1", "rt_video7": "video2"})


@pytest.mark.parametrize("damage", ["test_dir", "test_zip_dropped", "extra_top", "missing_meta", "extra_file", "no_video_id",
                                    "zero_one_map", "colour_map", "sixteen_bit_map", "size", "videos", "frames_per_video"])
def test_guards_raise(tmp_path, damage):
    raw = make_raw(tmp_path)
    base = raw / "training"
    args = {}
    if damage == "test_dir":
        (raw / "test").mkdir()
    elif damage == "test_zip_dropped":
        (raw / "_downloads" / "test.zip").write_bytes(b"PK")
    elif damage == "extra_top":
        (raw / "training.zip").write_bytes(b"PK")
    elif damage == "missing_meta":
        (base / "4.meta").unlink()
    elif damage == "extra_file":
        (base / "18.png").write_bytes((base / "0.png").read_bytes())
    elif damage == "no_video_id":
        (base / "5.meta").write_text(json.dumps({"Camera": "x"}))
    elif damage == "zero_one_map":
        a = np.zeros((H, W), np.uint8)
        a[10:50, 14:18] = 1
        Image.fromarray(a).save(base / "3_seg.png")
    elif damage == "colour_map":
        im = Image.new("RGB", (W, H), (0, 0, 0))
        ImageDraw.Draw(im).rectangle([14, 10, 18, 50], fill=(255, 0, 0))
        im.save(base / "3_seg.png")
    elif damage == "sixteen_bit_map":
        a = np.zeros((H, W), np.uint16)
        a[10:50, 14:18] = 65535
        Image.fromarray(a).save(base / "3_seg.png")
    elif damage == "size":
        Image.new("L", (W + 1, H), 0).save(base / "3_seg.png")
    elif damage == "videos":
        args = {"expected_videos": 4}
    else:
        args = {"frames_per_video": [50, 100]}
    with pytest.raises(AdapterError):
        _run(raw, **args)


def test_no_usable_split_reads_nothing(tmp_path):
    e = _entry()
    e["split"]["use"] = ["val"]
    st = Counter()
    assert not list(iter_dataset(e, tmp_path / "missing_raw", None, st, source="raw"))
    assert st["skipped_split:train"] == 1


# ---- real data (the release extracted after the ledger stamp, its cache, the cross-entry check's output) ---------------------
SPLIT_WORD = re.compile(r"test|valid|(^|[/_ -])val([/_ .-]|$)|\.rar$", re.I)
CROSSCHECK = Path("/home/prachh/work/mmbu/logs/bagls_rt_crosscheck/bagls_rt_crosscheck.json")


@pytest.mark.skipif(not (REAL / "training" / "0.meta").is_file(), reason="BAGLS-RT training set not extracted on disk")
def test_real_training_layout_and_videos():
    a = ENTRY["adapter_args"]
    base = m.check_layout(REAL, "training", a["expected_frames"], a["never_open"])
    top = sorted(p.name for p in REAL.iterdir() if p.name not in ("_downloads", "_derived"))
    assert top == ["download_log.jsonl", "training"]
    assert not [p.name for p in (REAL / "_downloads").iterdir() if SPLIT_WORD.search(p.name)]
    frames = Counter(m.read_video(base, n) for n in range(a["expected_frames"]))
    assert len(frames) == a["expected_videos"] and set(frames.values()) <= set(a["frames_per_video"])
    assert Counter(frames.values()) == {100: 154, 50: 57}                    # member review 2026-12-01
    members = (REAL / "_downloads" / "training.zip.members.txt").read_text().splitlines()
    rows = [x.split("\t") for x in members if not x.startswith("#")]
    assert len(rows) == 3 * a["expected_frames"] and {r[0] for r in rows} == {"keep"}    # 54,750 keep / 0 skip


@pytest.mark.skipif(not CROSSCHECK.is_file(), reason="BAGLS-RT cross-entry check output not on disk")
def test_real_cross_entry_check_matches_the_registry():
    r = json.loads(CROSSCHECK.read_text())
    chk = ENTRY["adapter_args"]["cross_entry_check"]
    assert (r["rt_frames"], r["rt_videos"], r["bagls_frames"], r["fehling_frames"]) == (18250, 211, 55750, 10000)
    assert r["same_recording_bound"] == 0.24 and r["verdict"] == chk["status"] == "clear" and r["flagged_rt_videos"] == []
    assert r["bagls_nn"]["min"] > 0.24 and r["fehling_nn"]["min"] > 0.24
    for value in (r["bagls_nn"]["min"], r["fehling_nn"]["min"]):             # the summary quotes the stored result
        assert f"{value:.4f}" in chk["result"]
    assert r["band"]["bound"] == [0.24, 0.3] and r["band"]["rt_videos"] == [16, 160]
    assert r["band"]["frames_bagls"] + r["band"]["frames_fehling"] == 23
    assert all(p["against"] == "bagls_glottis" for p in r["band"]["pairs"])


@pytest.mark.skipif(not (compact_root() / "bagls_rt" / "records.jsonl").is_file(), reason="BAGLS-RT cache not built")
def test_real_cache_matches_verified_counts():
    recs = [json.loads(x) for x in (compact_root() / "bagls_rt" / "records.jsonl").read_text().splitlines()]
    vc = ENTRY["adapter_args"]["verified_counts"]
    assert dict(Counter(r["split"] for r in recs)) == vc["records"]
    groups = defaultdict(set)
    for r in recs:
        groups[r["split"]].add(r["group"])
        assert r["official_split"] == "train" and r["relpath"].startswith("training/") and not SPLIT_WORD.search(r["relpath"])
        assert r["split"] == _side(r["group"])
    assert {k: len(v) for k, v in groups.items()} == vc["groups"]
