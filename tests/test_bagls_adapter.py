"""BAGLS (bagls): the member-review rules on real member names (all 167,250 kept, test / raw / videos material stopped),
frame selection over the glottal-area range, video groups merged over a shared frame, empty and speck-only maps skipped,
the never-open and layout guards, the registry entry and its ledger row. Real-data tests (skipped when the extracted
training set or its caches are not on disk) check the per-split counts, 20 frames per video, the merged videos 86 / 399,
and that no test, validation, raw or video member was ever written."""
import copy
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image, ImageDraw

from data_engine.adapters.core import AdapterError, compact_root, iter_dataset
from data_engine.adapters.custom import bagls as m
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_ledger

ENTRY = yaml.safe_load((DATASETS / "bagls_glottis.yaml").read_text())
REAL = raw_dir(ENTRY)


# ---- member review (fetch_config bagls.extract) -------------------------------------------------------------------------
def test_member_rules_keep_the_training_triples_and_stop_test_raw_and_videos():
    cfg = _extract_cfg("bagls")
    assert cfg["manual_reviewed"] is True
    for name in ("training/0.png", "training/0_seg.png", "training/0.meta", "training/55749.meta", "training/27.png"):
        assert not _excluded(name, cfg["exclude"]), name
    for name in ("test/0.png", "test/test/0.meta", "Test/0.png", "raw.zip", "videos.zip", "test.zip", "raw/raw/0.mp4",
                 "raw", "videos/1.mp4", "x/videos/1.png", "training/clip.mp4", "__MACOSX/training/._0.png",
                 "training/.DS_Store"):
        assert _excluded(name, cfg["exclude"]), name


# ---- frame selection ---------------------------------------------------------------------------------------------------------
def test_pick_frames_spreads_over_the_area_range():
    frames = [{"n": n, "area": a} for n, a in enumerate([50, 10, 10, 400, 30, 20, 90, 70, 60, 80])]
    got = m.pick_frames(frames, 4)
    assert [f["area"] for f in got] == [10, 30, 70, 400]                     # ranks 0, 3, 6, 9 of 10 10 20 30 50 60 70 80 90 400
    assert got[0]["n"] == 1                                                  # ties broken by frame number
    assert m.pick_frames(frames, 20) == sorted(frames, key=lambda f: (f["area"], f["n"]))
    assert len(m.pick_frames(frames, 1)) == 1


# ---- synthetic release -------------------------------------------------------------------------------------------------------
VIDEOS = {5: 6, 9: 6, 12: 6}                     # video id: frames (frames_per_video [6] in the test entry)
H, W = 64, 32


def _frame(seed: int) -> np.ndarray:
    small = np.random.default_rng(seed).integers(0, 256, (4, 2, 3), dtype=np.uint8)
    return np.asarray(Image.fromarray(small).resize((W, H), Image.BICUBIC))


def _map(width: int, speck: bool = False) -> Image.Image:
    im = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(im)
    if speck:
        d.point([(3, 3), (4, 3)], fill=255)                                  # 2 px, under min_area
    elif width:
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
            _map(width, speck=(vid == 12 and i == 1)).save(base / f"{n}_seg.png")
            (base / f"{n}.meta").write_text(json.dumps({"Video Id": vid, "Camera": "x", "Color": False}))
            n += 1
    (base / f"{6 + 3}.png").write_bytes((base / "2.png").read_bytes())       # video 9 frame 3 = video 5 frame 2
    (raw / "_downloads").mkdir()
    (raw / "download_log.jsonl").write_text("{}\n")
    return raw


def _entry(**args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"expected_frames": sum(VIDEOS.values()), "expected_videos": len(VIDEOS),
                              "frames_per_video": [6], "max_per_video": 3, **args})
    return e


def _run(raw: Path, **args):
    st = Counter()
    recs = list(iter_dataset(_entry(**args), raw, raw.parent / "work", st, source="raw"))
    return {r["frame"]: r for r in recs}, st


def test_records_selection_groups_and_skips(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw)
    assert st["skip:empty_map"] == 3 and st["skip:glottis_below_min_area"] == 1
    assert len(by) == 9 and st["skip:not_sampled"] == 18 - 3 - 1 - 9 and st["videos_under_max_per_video"] == 0
    assert st["cross_video_links"] == 1 and st["groups"] == 2
    assert {by[f]["group"] for f in by if by[f]["video_id"] in (5, 9)} == {"video5"}
    assert {by[f]["group"] for f in by if by[f]["video_id"] == 12} == {"video12"}
    for vid in VIDEOS:                           # 3 per video: smallest, middle and largest opening
        areas = sorted(r["glottal_area_px"] for r in by.values() if r["video_id"] == vid)
        assert len(areas) == 3 and areas[0] == min(areas) and areas[-1] == 5 * 41 + 41
    r = next(iter(by.values()))
    assert r["labels"] == r["mask_labels"] == ["glottis"] and r["mask_values"] == {"255": "glottis"}
    assert r["box_labels"] == ["glottis"] * len(r["boxes"]) == ["glottis"] and r["count"] == 1 and r["size"] == [W, H]
    assert Path(r["mask"]).name == f"{r['frame']}_seg.png" and r["official_split"] == "train"
    assert not st.get("invalid_records") and (raw / "_derived" / "near_dup_pairs.json").exists()


@pytest.mark.parametrize("damage", ["test_dir", "raw_zip_dropped", "extra_top", "missing_meta", "extra_file", "bad_value",
                                    "size", "videos", "frames_per_video"])
def test_guards_raise(tmp_path, damage):
    raw = make_raw(tmp_path)
    base = raw / "training"
    args = {}
    if damage == "test_dir":
        (raw / "test").mkdir()
    elif damage == "raw_zip_dropped":
        (raw / "_downloads" / "raw.zip").write_bytes(b"PK")
    elif damage == "extra_top":
        (raw / "readme.md").write_text("x")
    elif damage == "missing_meta":
        (base / "4.meta").unlink()
    elif damage == "extra_file":
        (base / "18.png").write_bytes((base / "0.png").read_bytes())
    elif damage == "bad_value":
        Image.new("L", (W, H), 128).save(base / "3_seg.png")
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


# ---- registry entry and ledger ------------------------------------------------------------------------------------------------
def test_registry_entry():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "bagls"
    assert ENTRY["split"]["use"] == ["train"] and ENTRY["split"]["group_key"] == "video_id"
    assert [lab["native"] for lab in ENTRY["labels"]] == ["glottis"] and a["mask_values"] == {"255": "glottis"}
    assert (a["root"], a["expected_frames"], a["expected_videos"], a["frames_per_video"]) == ("training", 55750, 570, [50, 100])
    assert a["max_per_video"] == 20 and a["min_area"] == 16 and a["near_dup_tiers"] == [[0.25, 4.0]]
    assert set(a["never_open"]) == {"test/", "raw/", "videos/", "test.zip", "raw.zip", "videos.zip"}
    assert a["holdout_frac"] == 0.08 and not a["status"].startswith("PROPOSED") and "training_hold" not in ENTRY
    vc = a["verified_counts"]
    assert sum(vc["records"].values()) == 570 * 20 == sum(vc["glottis"].values())
    lic = ENTRY["license"]
    assert lic["tier"] == "B" and lic["commercial_ok"] is False and ENTRY["mmbu_source_risk"] == "nc_hidden_only"
    ref = ENTRY["source"]["download"][0]
    assert ref["filename"] == "training.zip" and ref["md5"] == "600d2d75e7786c0c0c92e247e517b5ae" and len(ENTRY["source"]["download"]) == 1


def test_ledger_row_is_approved():
    row = load_ledger()["bagls_glottis"]
    assert row["status"] == "approved" and row["approved_by"]
    assert_dataset_approved("bagls_glottis")


# ---- real data (skipped when the training set or its caches are not on disk) ------------------------------------------
SPLIT_WORD = re.compile(r"test|valid|(^|[/_ -])val([/_ .-]|$)|(^|/)raw(/|$)|videos|\.mp4$", re.I)


@pytest.mark.skipif(not (REAL / "training" / "0.meta").is_file(), reason="BAGLS training set not extracted on disk")
def test_real_training_layout_and_videos():
    a = ENTRY["adapter_args"]
    base = m.check_layout(REAL, "training", a["expected_frames"], a["never_open"])
    top = sorted(p.name for p in REAL.iterdir() if p.name not in ("_downloads", "_derived"))
    assert top == ["download_log.jsonl", "training"]
    assert not [p.name for p in (REAL / "_downloads").iterdir() if SPLIT_WORD.search(p.name)]
    frames = Counter(json.loads((base / f"{n}.meta").read_text())["Video Id"] for n in range(a["expected_frames"]))
    assert len(frames) == 570 and Counter(frames.values()) == {100: 545, 50: 25}
    absent = set(range(640)) - set(frames)
    assert len(absent) == 70 and 27 in absent                                # the official test videos


@pytest.mark.skipif(not (REAL / "_derived" / "near_dup_pairs.json").is_file(), reason="BAGLS near-duplicate cache not built")
def test_real_cross_video_copies():
    c = json.loads((REAL / "_derived" / "near_dup_pairs.json").read_text())
    assert c["settings"]["tiers"] == [[0.25, 4.0]] and len(c["images"]) == 55750
    group = {rel: g for rel, _, g in c["images"]}
    assert {tuple(sorted((group[x], group[y]))) for x, y, _, _ in c["pairs"]} == {("video399", "video86")}
    frames = sorted(tuple(sorted((int(Path(x).stem), int(Path(y).stem)))) for x, y, _, _ in c["pairs"])
    assert frames == [(9849, 28539), (50464, 53425)]                         # the two frames viewed (2026-11-28)


@pytest.mark.skipif(not (compact_root() / "bagls_glottis" / "records.jsonl").is_file(), reason="BAGLS cache not built")
def test_real_cache_matches_verified_counts():
    recs = [json.loads(x) for x in (compact_root() / "bagls_glottis" / "records.jsonl").read_text().splitlines()]
    vc = ENTRY["adapter_args"]["verified_counts"]
    assert dict(Counter(r["split"] for r in recs)) == vc["records"] == vc["glottis"]
    groups = defaultdict(set)
    for r in recs:
        groups[r["split"]].add(r["group"])
        assert r["official_split"] == "train" and r["relpath"].startswith("training/") and not SPLIT_WORD.search(r["relpath"])
    assert {k: len(v) for k, v in groups.items()} == vc["groups"]
    assert set(Counter(r["video_id"] for r in recs).values()) == {20} and len({r["video_id"] for r in recs}) == 570
    assert sum(len(r["boxes"]) for r in recs) == vc["boxes"]
    assert {r["group"] for r in recs if r["video_id"] in (86, 399)} == {"video86"}
