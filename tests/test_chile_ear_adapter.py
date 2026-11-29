"""Ear imagery database (chile_ear): the member-review rules on the archive's real member names (880 = 720
Training-validation kept + 160 Testing skipped), the near-duplicate helpers (near_dup_tiers, near_dup_xcorr), the adapter on
a synthetic release (labels from the class folders, byte copies, hash, NCC and reviewed links, the testing-folder and layout
guards) and, when the release is on disk, the real records (counts, holdout, groups, no testing member)."""
import copy
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset, raw_available
from data_engine.adapters.custom import near_dup_tiers as ndt
from data_engine.adapters.custom import near_dup_xcorr as ndx
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "chile_ear_imagery.yaml").read_text())
CLASSES = {"Chronic otitis media": "o", "Earwax plug": "e", "Myringosclerosis": "mi", "Normal": "n"}


# ---- member review (fetch_config chile_ear.extract) -----------------------------------------------------------------
def _members(part: str, n: int) -> list[str]:
    return [f"Datos/{part}/{c}/{p}{i}.jpg" for c, p in CLASSES.items() for i in range(1, n + 1)]


def test_member_rules_keep_the_training_pool_and_skip_every_testing_member():
    cfg = _extract_cfg("chile_ear")
    assert cfg["manual_reviewed"] is True
    excl = cfg["exclude"]
    train, test = _members("Training-validation", 180), _members("Testing", 40)
    assert len(train) == 720 and len(test) == 160
    assert not [n for n in train if _excluded(n, excl)]
    assert all(_excluded(n, excl) for n in test)
    for name in ("Datos/Testing", "Datos/Validation/Normal/n1.jpg", "Datos/validation/x.jpg", "Datos/VALID/x.jpg",
                 "Datos/Prueba/Normal/n1.jpg", "Datos/evaluacion/n1.jpg", "__MACOSX/Datos/._n1.jpg"):
        assert _excluded(name, excl), name
    assert not _excluded("Datos.rar", excl)                 # the dropped archive itself passes the loose-file check
    assert ENTRY["adapter_args"]["never_open"] == ["Datos/Testing"]


# ---- near_dup_tiers ----------------------------------------------------------------------------------------------------
def test_linked_and_union_groups():
    tiers = ndt._tiers([[0.30, None], [0.40, 20], [0.45, 12]])
    assert ndt.linked(0.29, 99.0, tiers) and ndt.linked(0.39, 20.0, tiers) and ndt.linked(0.44, 11.9, tiers)
    assert not ndt.linked(0.39, 20.1, tiers) and not ndt.linked(0.44, 12.5, tiers) and not ndt.linked(0.46, 0.0, tiers)
    with pytest.raises(ValueError):
        ndt._tiers([[0.6, None]])
    g = ndt.union_groups(["a", "b", "c", "d", "e"], [("c", "a"), ("d", "e"), ("b", "b")])
    assert g == {"a": "a", "c": "a", "b": "b", "d": "d", "e": "d"}


def _smooth(seed: int, size=(84, 76)) -> np.ndarray:
    """A smooth random RGB frame (distinct structure per seed, so unrelated frames hash about 0.5 apart)."""
    small = np.random.default_rng(seed).integers(0, 256, (6, 7, 3), dtype=np.uint8)
    return np.asarray(Image.fromarray(small).resize(size, Image.BICUBIC))


def _save(path: Path, a: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(path, quality=95)


def test_tiered_pairs_links_brightness_copies_and_caches(tmp_path):
    a = _smooth(1)
    _save(tmp_path / "a.jpg", a)
    _save(tmp_path / "b.jpg", np.clip(a.astype(int) + 30, 0, 255).astype(np.uint8))   # same frame, brighter: MAD ~30
    _save(tmp_path / "c.jpg", _smooth(2))
    paths = {p.name: p for p in tmp_path.glob("*.jpg")}
    cache = tmp_path / "_derived" / "pairs.json"
    pairs = ndt.tiered_pairs(paths, [[0.30, None]], 64, cache)
    assert [(x, y) for x, y, _, _ in pairs] == [("a.jpg", "b.jpg")] and pairs[0][3] > 20
    assert ndt.tiered_pairs(paths, [[0.30, 5.0]], 64, cache) == []          # a MAD bound drops the brighter copy
    (tmp_path / "c.jpg").unlink()
    assert ndt.tiered_pairs({k: v for k, v in paths.items() if k != "c.jpg"}, [[0.30, None]], 64, cache)[0][:2] == \
        ["a.jpg", "b.jpg"]


# ---- near_dup_xcorr ----------------------------------------------------------------------------------------------------
def _scene(seed: int, size: int = 150) -> np.ndarray:
    """A smooth random grey scene larger than a frame, to cut shifted frames from."""
    small = np.random.default_rng(seed).integers(0, 256, (10, 10), dtype=np.uint8)
    return np.asarray(Image.fromarray(small).resize((size, size), Image.BICUBIC), dtype=np.float32)


def _vignette(frame: np.ndarray) -> np.ndarray:
    """A dark ring fixed to the 'camera' (the frame), as the speculum draws it."""
    h, w = frame.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot(yy - (h - 1) / 2, xx - (w - 1) / 2) / (min(h, w) / 2)
    return frame * np.clip(1.3 - r, 0.05, 1.0)


def test_xcorr_scores_link_shifted_frames_under_a_fixed_ring():
    sc = _scene(1)
    a = _vignette(sc[20:120, 20:120])
    b = _vignette(sc[28:128, 14:114])                                # the scene moved by (8, -6) px under the ring
    c = _vignette(_scene(2)[20:120, 20:120])                          # another scene, same ring
    t = ndx.template_scores([a, b, c], None, 64, 32, 12, 1.0)
    assert t[0, 1] > 0.95 and t[0, 2] < t[0, 1] - 0.25 and np.allclose(t, t.T)
    f = ndx.frame_scores([a, b, c], None, 64, 8)
    assert f[0, 1] > f[0, 2] and np.allclose(np.diag(f), 1.0, atol=1e-4)
    cross = ndx.template_scores([a], [b, c], 64, 32, 12, 1.0)        # query x reference form
    assert cross.shape == (1, 2) and abs(cross[0, 0] - t[0, 1]) < 1e-5


TPL = {"mode": "template", "res": 64, "tpl": 32, "max_shift": 12, "blur": 1.0}
FRAME = {"mode": "frame", "res": 64, "max_shift": 8}


@pytest.mark.parametrize("tiers", [
    [],                                                                       # no tier
    [{**FRAME, "min_score": 0.9}],                                            # a tier must be a list of conditions
    [[]],                                                                     # an empty tier
    [[{**FRAME, "max_shift": 64, "min_score": 0.9}]],                         # shift as large as the frame
    [[{**TPL, "max_shift": 17, "min_score": 0.9}]],                           # template search leaves the frame
    [[{k: v for k, v in TPL.items() if k != "blur"} | {"min_score": 0.9}]],   # template without blur
    [[{**FRAME, "min_score": 1.5}]],
    [[{**FRAME, "mode": "other", "min_score": 0.9}]],
    [[{**FRAME, "min_score": 0.9, "extra": 1}]],
    [[{**FRAME}]]])                                                           # no min_score
def test_xcorr_tier_validation(tiers):
    with pytest.raises(AdapterError):
        ndx.check_tiers(tiers)


def test_xcorr_links_cache_and_all_conditions_of_a_tier(tmp_path):
    sc = _scene(3)
    frames = {"a.png": sc[20:120, 20:120], "b.png": sc[26:126, 15:115], "c.png": _scene(4)[20:120, 20:120]}
    for name, frame in frames.items():
        Image.fromarray(_vignette(frame).astype(np.uint8)).save(tmp_path / name)
    paths = {p.name: p for p in tmp_path.glob("*.png")}
    tiers = [[{**TPL, "min_score": 0.9}]]
    cache = tmp_path / "_derived" / "x.json"
    links = ndx.xcorr_links(paths, tiers, cache)
    assert [(x, y, k) for x, y, k, _ in links] == [("a.png", "b.png", 0)] and links[0][3][0] >= 0.9 and cache.exists()
    (tmp_path / "a.png").unlink()                     # list and tiers unchanged: answered from the cache, no file read
    assert ndx.xcorr_links(paths, tiers, cache) == links
    with pytest.raises(FileNotFoundError):            # another tier setting: recomputed, so the missing file is read
        ndx.xcorr_links(paths, [[{**TPL, "min_score": 0.95}]], cache)
    Image.fromarray(_vignette(frames["a.png"]).astype(np.uint8)).save(tmp_path / "a.png")
    imgs = [ndx.load_grey(paths[k]) for k in ("a.png", "b.png")]
    f = round(float(ndx.frame_scores(imgs, None, 64, 8)[0, 1]), 4)
    t = round(float(ndx.template_scores(imgs, None, 64, 32, 12, 1.0)[0, 1]), 4)
    both = [[{**FRAME, "min_score": f}, {**TPL, "min_score": t}]]                 # both conditions hold: linked
    assert [x[:3] for x in ndx.xcorr_links(paths, both, cache)] == [["a.png", "b.png", 0]]
    assert ndx.xcorr_links(paths, both, cache)[0][3] == [f, t]
    assert f < 0.99 and t < 0.99                     # the scene moved under the fixed ring: neither score is a copy's 1.0
    one_fails = [[{**FRAME, "min_score": f}, {**TPL, "min_score": t + 0.005}]]    # the centre fails: no link
    assert ndx.xcorr_links(paths, one_fails, cache) == []
    two = [[{**FRAME, "min_score": f + 0.005}], [{**TPL, "min_score": t}]]         # the first tier that holds is recorded
    assert [x[2] for x in ndx.xcorr_links(paths, two, cache)] == [1]


# ---- adapter on a synthetic release -----------------------------------------------------------------------------------
N = 4                                                         # frames per class in the synthetic release


def make_raw(tmp: Path) -> Path:
    raw = tmp / "raw"
    base = raw / "Datos" / "Training-validation"
    seed = 10
    for c, p in CLASSES.items():
        for i in range(1, N + 1):
            seed += 1
            _save(base / c / f"{p}{i}.jpg", _smooth(seed))
    o1 = base / "Chronic otitis media" / "o1.jpg"
    (base / "Chronic otitis media" / "o3.jpg").write_bytes(o1.read_bytes())          # byte copy of o1
    n1 = np.asarray(Image.open(base / "Normal" / "n1.jpg"))
    _save(base / "Normal" / "n4.jpg", np.clip(n1.astype(int) + 25, 0, 255).astype(np.uint8))   # n1, brighter
    sc = np.random.default_rng(99).integers(0, 256, (9, 9, 3), dtype=np.uint8)
    sc = np.asarray(Image.fromarray(sc).resize((130, 120), Image.BICUBIC))
    _save(base / "Myringosclerosis" / "mi1.jpg", sc[10:86, 10:94])
    _save(base / "Myringosclerosis" / "mi3.jpg", sc[22:98, 2:86])                       # mi1's scene moved by (12, -8) px
    return raw


def _entry(**args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"expected_counts": {c: N for c in CLASSES}, "near_dup_manual": [], **args})
    return e


def _run(raw: Path, entry: dict | None = None):
    st = Counter()
    recs = list(iter_dataset(entry or _entry(), raw, raw.parent / "work", st, source="raw"))
    return {Path(r["relpath"]).name: r for r in recs}, st


def test_records_labels_copies_and_groups(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw)
    assert len(by) == 4 * N - 1 and "o3.jpg" not in by and st["skip:duplicate_image"] == 1
    assert by["o1.jpg"]["labels"] == ["Chronic otitis media"] and by["mi2.jpg"]["labels"] == ["Myringosclerosis"]
    assert by["n2.jpg"]["labels"] == ["Normal"] and {r["official_split"] for r in by.values()} == {"train"}
    assert by["e1.jpg"]["size"] == [84, 76] and by["e1.jpg"]["relpath"] == "Datos/Training-validation/Earwax plug/e1.jpg"
    assert by["n1.jpg"]["group"] == by["n4.jpg"]["group"] == "Datos/Training-validation/Normal/n1.jpg"
    assert by["n1.jpg"]["split"] == by["n4.jpg"]["split"] and by["n1.jpg"]["cluster_size"] == 2
    assert by["o1.jpg"]["group"] == "Datos/Training-validation/Chronic otitis media/o1.jpg" and by["o1.jpg"]["cluster_size"] == 1
    assert by["mi1.jpg"]["group"] == by["mi3.jpg"]["group"]                  # the moved scene: NCC tiers only
    pair = {k: raw / by[k]["relpath"] for k in ("mi1.jpg", "mi3.jpg")}
    assert ndt.tiered_pairs(pair, ENTRY["adapter_args"]["near_dup_tiers"], 64, tmp_path / "probe.json") == []
    assert len({r["group"] for r in by.values()}) == 4 * N - 3 and st["groups"] == 4 * N - 3
    assert sum(v for k, v in st.items() if k.startswith("xcorr_links:")) >= 1 and st["manual_links"] == 0
    assert (raw / "_derived" / "near_dup_pairs.json").exists() and (raw / "_derived" / "near_dup_xcorr.json").exists()
    assert not st.get("invalid_records")


def test_reviewed_links_join_groups_and_are_checked(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw, _entry(near_dup_manual=[["e1", "e2"]]))
    assert by["e1.jpg"]["group"] == by["e2.jpg"]["group"] == "Datos/Training-validation/Earwax plug/e1.jpg"
    assert st["manual_links"] == 1
    for bad in ([["e1", "e9"]], [["e1", "n2"]], [["e1"]]):            # unknown frame, across classes, not a pair
        with pytest.raises(AdapterError, match="near_dup_manual"):
            _run(raw, _entry(near_dup_manual=bad))


def test_testing_folder_on_disk_raises_before_listing(tmp_path):
    raw = tmp_path / "raw"
    (raw / "Datos" / "Testing").mkdir(parents=True)               # not even the training pool exists
    with pytest.raises(AdapterError, match="only 'Training-validation'"):
        _run(raw)


@pytest.mark.parametrize("damage", ["extra_file", "gap", "prefix", "class", "cross_class"])
def test_layout_drift_and_cross_class_links_raise(tmp_path, damage):
    raw = make_raw(tmp_path)
    base = raw / "Datos" / "Training-validation"
    if damage == "extra_file":
        (base / "Normal" / "Thumbs.db").write_bytes(b"x")
    elif damage == "gap":
        (base / "Normal" / "n2.jpg").rename(base / "Normal" / "n9.jpg")
    elif damage == "prefix":
        (base / "Normal" / "n2.jpg").rename(base / "Normal" / "x2.jpg")
    elif damage == "class":
        (base / "Otitis externa").mkdir()
    else:
        n2 = np.asarray(Image.open(base / "Normal" / "n2.jpg"))
        _save(base / "Earwax plug" / "e2.jpg", np.clip(n2.astype(int) + 20, 0, 255).astype(np.uint8))
    with pytest.raises(AdapterError):
        _run(raw)


def test_no_usable_split_reads_nothing(tmp_path):
    e = _entry()
    e["split"]["use"] = ["val"]
    by, st = _run(tmp_path / "missing_raw", e)                     # the raw dir is never listed
    assert not by and st["skipped_split:train"] == 1


def test_registry_entry():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "chile_ear"
    assert ENTRY["split"]["use"] == ["train"] and "Testing" in ENTRY["split"]["notes"]
    assert {lab["native"] for lab in ENTRY["labels"]} == set(a["label_values"].values()) == set(CLASSES)
    assert a["file_prefix"] == CLASSES and a["expected_counts"] == {c: 180 for c in CLASSES}
    assert a["root"] == "Datos" and a["train_folder"] == "Training-validation"
    assert a["near_dup_tiers"] == [[0.30, None], [0.40, 20.0], [0.45, 12.0]] and a["holdout_frac"] == 0.08
    tiers = ndx.check_tiers(a["near_dup_xcorr"])
    assert [[(c["mode"], c["min_score"]) for c in t] for t in tiers] == \
        [[("template", 0.94)], [("template", 0.95)], [("frame", 0.95)], [("frame", 0.94), ("template", 0.80)]]
    assert tiers[0][0] == {**tiers[3][1], "min_score": 0.94} and tiers[2][0] == {**tiers[3][0], "min_score": 0.95}
    stems = {f"{p}{i}" for p in CLASSES.values() for i in range(1, 181)}
    links = a["near_dup_manual"]
    assert len(links) == 94 and len({frozenset(x) for x in links}) == 94
    assert all(len(x) == 2 and set(x) <= stems for x in links)
    assert all(x[0].rstrip("0123456789") == x[1].rstrip("0123456789") for x in links)                # one class each
    # the hold of 2026-11-27 was lifted on 2026-11-28: the 160 testing frames are the installed reference set chile_ear_test,
    # and the one near-duplicate cluster the hash rule keeps is excluded (tests/test_chile_ear_test_reference.py)
    assert "training_hold" not in ENTRY and "lifted 2026-11-28" in ENTRY["notes"] and "chile_ear_test" in ENTRY["notes"]
    assert ENTRY["training_exclude"]["ids_file"] == "chile_ear_test_neardup.json"
    assert not a["status"].startswith("PROPOSED")


# ---- the real release (skipped when the raw files are not on disk) -----------------------------------------------------
REAL = raw_dir(ENTRY)


@pytest.mark.skipif(not raw_available(REAL) or not (REAL / "Datos" / "Training-validation").is_dir(),
                    reason="chile_ear raw release not on disk")
def test_real_records_holdout_groups_and_no_testing_member(tmp_path):
    names = [p.relative_to(REAL) for p in REAL.rglob("*") if p.relative_to(REAL).parts[0] != "_downloads"]
    assert sorted(p.name for p in (REAL / "Datos").iterdir()) == ["Training-validation"]
    assert not [n for n in names if any(x.lower().startswith(("test", "valid", "val", "prueba")) for x in n.parts)]
    assert sum(1 for n in names if n.suffix == ".jpg") == 720
    st = Counter()
    recs = list(iter_dataset(ENTRY, REAL, tmp_path / "work", st, source="raw"))
    by = {Path(r["relpath"]).stem: r for r in recs}
    vc = ENTRY["adapter_args"]["verified_counts"]
    assert len(recs) == 719 and "o103" not in by and st["skip:duplicate_image"] == 1 and not st.get("invalid_records")
    assert {r["official_split"] for r in recs} == {"train"} and all("Training-validation" in r["relpath"] for r in recs)
    per = Counter((r["labels"][0], r["split"]) for r in recs)
    assert {c: {"train": per[(c, "train")], "holdout": per[(c, "holdout")]} for c in CLASSES} == \
        {c: vc[c] for c in CLASSES}
    assert dict(Counter(r["split"] for r in recs)) == vc["records"]
    groups = {(r["group"], r["split"]) for r in recs}
    assert len({g for g, _ in groups}) == len(groups) == st["groups"] == 87                 # one side per group
    assert dict(Counter(s for _, s in groups)) == vc["groups"] and st["largest_group"] == 26
    assert all(len({by[x]["labels"][0] for x in by if by[x]["group"] == g}) == 1 for g, _ in groups)
    # the same-video pairs the batch-5 audit found across the split, and pairs only the NCC tiers or the review join
    for a, b in (("o91", "o90"), ("n178", "n177"), ("n98", "n97"), ("n159", "n158"), ("mi37", "mi59"), ("mi37", "mi48"),
                 ("o24", "o107"), ("mi143", "mi142"), ("o172", "o173"), ("n121", "n135"), ("o7", "o8"),
                 ("e100", "e115"), ("mi119", "mi125"), ("n172", "n177"), ("n168", "n170")):
        assert by[a]["group"] == by[b]["group"], (a, b)
    # different scenes that a large glare region lifted above the earlier 0.915 template threshold stay apart
    for a, b in (("o39", "o59"), ("o127", "o92"), ("o135", "o38")):
        assert by[a]["group"] != by[b]["group"], (a, b)
    assert st["manual_links"] == 94 and sum(v for k, v in st.items() if k.startswith("xcorr_links:")) > 1000
