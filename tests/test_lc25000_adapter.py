"""LC25000 (lc25000_lung, lc25000_colon): the adapter (data_engine/adapters/custom/lc25000.py) on a synthetic release whose
copies are made by an independent re-implementation of Augmentor's RotateRange + flips (groups = originals, angles
recovered, byte copies dropped, a cross-class original dropped, the reference check merging what the candidate stage
missed, shifted fields of one stretch of tissue joined into one group and dropped when filed under two classes, layout
drift raising, the cache reused), the exact geometry, the registry entries, and the real release when it is on disk."""
import copy
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

import data_engine.adapters.custom.lc25000 as lc
from data_engine.adapters.core import AdapterError, iter_dataset, raw_available
from data_engine.registry.ledger import DATASETS

LUNG = yaml.safe_load((DATASETS / "lc25000_lung.yaml").read_text())
COLON = yaml.safe_load((DATASETS / "lc25000_colon.yaml").read_text())
RAW = Path("/home/prachh/work/mmbu/raw/lc25000")


@pytest.fixture(autouse=True)
def _few_field_workers(request, monkeypatch):
    if "real_release" not in request.node.name:
        monkeypatch.setattr(lc, "FIELD_WORKERS", 2)      # a synthetic release needs no 32 fork workers
FOLDERS = {"colon_image_sets/colon_aca": "colonca", "colon_image_sets/colon_n": "colonn",
           "lung_image_sets/lung_aca": "lungaca", "lung_image_sets/lung_n": "lungn", "lung_image_sets/lung_scc": "lungscc"}
SIDE = 192


# ---- an independent Augmentor (Operations.py RotateRange.perform_operation and Flip, as published) -------------------
def augmentor_copy(img: Image.Image, rotation: int, lr: bool, tb: bool) -> Image.Image:
    x, y = img.size
    img = img.rotate(rotation, expand=True, resample=Image.BICUBIC)
    X, Y = img.size
    angle_a = abs(rotation)
    angle_b = 90 - angle_a
    a_rad, b_rad = math.radians(angle_a), math.radians(angle_b)
    E = (math.sin(a_rad)) / (math.sin(b_rad)) * (Y - X * (math.sin(a_rad) / math.sin(b_rad)))
    E = E / 1 - (math.sin(a_rad) ** 2 / math.sin(b_rad) ** 2)
    B = X - E
    A = (math.sin(a_rad) / math.sin(b_rad)) * B
    img = img.crop((int(round(E)), int(round(A)), int(round(X - E)), int(round(Y - A)))).resize((x, y), resample=Image.BICUBIC)
    if lr:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    if tb:
        img = img.transpose(Image.FLIP_TOP_BOTTOM)
    return img


def canonical_angle(rotation: int, lr: bool, tb: bool) -> int:
    """A flip after the rotation equals the opposite rotation of the flipped original (both flips: the same rotation)."""
    return -rotation if lr != tb else rotation


def original(seed: int, window: tuple[int, int] | None = None) -> Image.Image:
    """A synthetic photograph; with window (oy, ox), the SIDE x SIDE window at that offset of a larger field drawn from
    seed (two windows of one field are shifted fields of one stretch of tissue)."""
    big = SIDE if window is None else SIDE + 64
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:big, 0:big]
    img = np.zeros((big, big, 3), np.float32) + rng.uniform(150, 230, 3)
    for _ in range(60 if window is None else 80):
        cy, cx, r = rng.uniform(0, big), rng.uniform(0, big), rng.uniform(3, 14)
        img[(yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] = rng.uniform(40, 220, 3)
    img += rng.normal(0, 4, img.shape)
    if window is not None:
        img = img[window[0]:window[0] + SIDE, window[1]:window[1] + SIDE]
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


# per folder: (original seed, rotation, flip lr, flip tb) for files 1..8; three originals per folder
PLAN = [(0, 0, False, False), (0, 25, True, False), (0, -17, False, True), (1, -25, True, True), (1, 7, False, False),
        (2, 12, True, False), (2, 12, True, False), (2, -3, False, False)]       # files 6 and 7: identical draws
FIELD_A, FIELD_B = ("fieldA", 777, (0, 0)), ("fieldB", 777, (40, 24))        # two windows of one field: 62 % overlap


def make_raw(tmp_path: Path, plan_of=None) -> tuple[Path, dict]:
    """Five folders x 8 copies of 3 originals each; returns (raw, {relpath: (original key, canonical angle)}). A seed
    (name, field seed, (oy, ox)) is a window of a larger field (original key = name)."""
    raw = tmp_path / "raw" / "lc25000"
    truth = {}
    for k, (folder, prefix) in enumerate(FOLDERS.items()):
        d = raw / "lung_colon_image_set" / folder
        d.mkdir(parents=True)
        for n, (seed, rot, lr, tb) in enumerate((plan_of or {}).get(folder, PLAN), 1):
            if isinstance(seed, tuple):
                key, src = seed[0], original(seed[1], seed[2])
                augmentor_copy(src, rot, lr, tb).save(d / f"{prefix}{n}.jpeg", quality=75)
                truth[f"lung_colon_image_set/{folder}/{prefix}{n}.jpeg"] = (key, canonical_angle(rot, lr, tb))
                continue
            key = seed if isinstance(seed, str) else f"{folder}#{seed}"
            src = original(hash(key) % 2 ** 32 if isinstance(seed, str) else 10 * k + seed)
            augmentor_copy(src, rot, lr, tb).save(d / f"{prefix}{n}.jpeg", quality=75)
            truth[f"lung_colon_image_set/{folder}/{prefix}{n}.jpeg"] = (key, canonical_angle(rot, lr, tb))
    return raw, truth


def _entry(base: dict, **args) -> dict:
    e = copy.deepcopy(base)
    e["adapter_args"].update({"release_count": 8, "originals_per_folder": 3, **args})
    return e


def _run(raw: Path, entry: dict):
    st = Counter()
    recs = list(iter_dataset(entry, raw, raw.parent / "work", st, source="raw"))
    return {r["relpath"]: r for r in recs}, st


# ---- synthetic release -------------------------------------------------------------------------------------------
def test_groups_follow_the_originals_and_angles_are_recovered(tmp_path):
    raw, truth = make_raw(tmp_path)
    lung, st = _run(raw, _entry(LUNG))
    colon, _ = _run(raw, _entry(COLON))
    assert len(lung) == 3 * 7 and len(colon) == 2 * 7 and st["skip:duplicate_image"] == 3     # file 7 = file 6
    recs = {**lung, **colon}
    by_orig = defaultdict(set)
    for rel, r in recs.items():
        by_orig[truth[rel][0]].add(r["group"])
        assert r["augment_angle"] == truth[rel][1], rel
        assert r["official_split"] == "train" and r["size"] == [SIDE, SIDE] and not r["boxes"]
        assert r["labels"] == [rel.split("/")[2]]
    assert all(len(g) == 1 for g in by_orig.values()) and len({next(iter(g)) for g in by_orig.values()}) == 15
    for g in {r["group"] for r in recs.values()}:
        assert len({r["split"] for r in recs.values() if r["group"] == g}) == 1
        assert g == min(rel for rel in truth if truth[rel][0] == truth[g][0])           # the cluster's smallest relpath
    assert all(r["augment_cluster"] == r["group"] for r in recs.values())               # no shifted fields here
    assert st["augment_clusters"] == 9 and st["groups"] == 9 and st["label_conflict_groups"] == 0
    assert st["field_links"] == 0 and st["field_pairs"] == 36 + 15        # pairs within an organ: C(9, 2) + C(6, 2)
    assert (raw / "_derived" / "augment_clusters.json").is_file()


def test_byte_identical_copy_keeps_the_lowest_number(tmp_path):
    raw, _ = make_raw(tmp_path)
    by, st = _run(raw, _entry(LUNG))
    for prefix in ("lungaca", "lungn", "lungscc"):
        folder = {"lungaca": "lung_aca", "lungn": "lung_n", "lungscc": "lung_scc"}[prefix]
        assert f"lung_colon_image_set/lung_image_sets/{folder}/{prefix}6.jpeg" in by
        assert f"lung_colon_image_set/lung_image_sets/{folder}/{prefix}7.jpeg" not in by


def test_original_filed_under_two_classes_is_dropped(tmp_path):
    shared = "shared-original"
    plan_n = [p if p[0] != 2 else (shared,) + p[1:] for p in PLAN]                  # lung_n's third original = lung_aca's
    plan_a = [p if p[0] != 2 else (shared,) + p[1:] for p in PLAN]
    raw, truth = make_raw(tmp_path, {"lung_image_sets/lung_n": plan_n, "lung_image_sets/lung_aca": plan_a})
    by, st = _run(raw, _entry(LUNG))
    assert not any(truth[rel][0] == shared for rel in by)
    assert st["label_conflict_groups"] == 1 and st["label_conflict_clusters"] == 1 and st["skip:label_conflict"] == 6
    assert len(by) == 7 + 5 + 5                         # lung_scc whole (7 after the byte copy), files 1-5 of the others


def test_shifted_fields_of_one_stretch_share_a_group(tmp_path):
    """Two originals that are windows of one field (62 % overlap; B's representative copy is flipped both ways) form two
    augment clusters but one group; the other originals keep their own groups."""
    plan = PLAN[:3] + [(FIELD_A, 0, False, False), (FIELD_A, -4, True, False), (FIELD_B, 3, False, True),
                       (FIELD_B, 0, True, True), (FIELD_B, 9, False, False)]
    raw, truth = make_raw(tmp_path, {"lung_image_sets/lung_n": plan})
    by, st = _run(raw, _entry(LUNG))
    n = {rel: r for rel, r in by.items() if "/lung_n/" in rel}
    fields = {rel for rel in n if truth[rel][0] in ("fieldA", "fieldB")}
    assert len(n) == 8 and len(fields) == 5
    assert len({n[rel]["group"] for rel in fields}) == 1 and len({n[rel]["augment_cluster"] for rel in fields}) == 2
    assert {n[rel]["group"] for rel in set(n) - fields}.isdisjoint({n[rel]["group"] for rel in fields})
    assert all(r["augment_angle"] == truth[rel][1] for rel, r in n.items())
    assert st["field_links"] == 1 and st["augment_clusters"] == 9 and st["groups"] == 8
    assert st["groups_of_several_clusters"] == 1 and st["label_conflict_groups"] == 0


def test_shifted_fields_under_two_classes_are_dropped(tmp_path):
    aca = PLAN[:5] + [(FIELD_A, 0, False, False), (FIELD_A, -4, True, False), (FIELD_A, 6, False, True)]
    lung_n = PLAN[:5] + [(FIELD_B, 3, False, True), (FIELD_B, 0, True, True), (FIELD_B, 9, False, False)]
    raw, truth = make_raw(tmp_path, {"lung_image_sets/lung_aca": aca, "lung_image_sets/lung_n": lung_n})
    by, st = _run(raw, _entry(LUNG))
    assert not any(truth[rel][0] in ("fieldA", "fieldB") for rel in by)
    assert st["label_conflict_groups"] == 1 and st["label_conflict_clusters"] == 2 and st["skip:label_conflict"] == 6
    assert len(by) == 5 + 5 + 7


def test_reference_check_merges_missed_candidates(tmp_path, monkeypatch):
    raw, truth = make_raw(tmp_path)
    monkeypatch.setattr(lc, "lsh_candidates", lambda *a, **k: (set(), 0))           # no candidate pair at all
    by, st = _run(raw, _entry(LUNG))
    groups = defaultdict(set)
    for rel, r in by.items():
        groups[truth[rel][0]].add(r["group"])
        assert r["augment_angle"] in (truth[rel][1], None)
    assert all(len(g) == 1 for g in groups.values()) and len(groups) == 9 and st["augment_reference_merges"] > 0


def test_cache_is_reused(tmp_path, monkeypatch):
    raw, _ = make_raw(tmp_path)
    first, _ = _run(raw, _entry(LUNG))

    def boom(*a, **k):
        raise AssertionError("recomputed")
    monkeypatch.setattr(lc, "lsh_candidates", boom)
    again, _ = _run(raw, _entry(LUNG))
    assert {k: v["group"] for k, v in again.items()} == {k: v["group"] for k, v in first.items()}
    with pytest.raises(AssertionError):                                              # another setting recomputes
        _run(raw, _entry(LUNG, augment_match={**LUNG["adapter_args"]["augment_match"], "seed": 1}))
    with pytest.raises(AssertionError):
        _run(raw, _entry(LUNG, field_match={**LUNG["adapter_args"]["field_match"], "tiers": [[0.2, 0.5]]}))


@pytest.mark.parametrize("damage", ["folder", "file", "gap", "png", "size", "originals", "label", "match", "field",
                                    "cell"])
def test_layout_drift_raises(tmp_path, damage):
    raw, _ = make_raw(tmp_path)
    d = raw / "lung_colon_image_set" / "lung_image_sets" / "lung_n"
    kw = {}
    if damage == "folder":
        (raw / "lung_colon_image_set" / "lung_image_sets" / "lung_test").mkdir()
    elif damage == "file":
        (d / "Thumbs.db").write_bytes(b"x")
    elif damage == "gap":
        (d / "lungn8.jpeg").rename(d / "lungn9.jpeg")
    elif damage == "png":
        Image.open(d / "lungn2.jpeg").save(d / "lungn2.jpeg", format="PNG")
    elif damage == "size":
        Image.open(d / "lungn2.jpeg").resize((SIDE, SIDE - 2)).save(d / "lungn2.jpeg", quality=75)
    elif damage == "originals":
        kw["originals_per_folder"] = 4
    elif damage == "label":
        kw["label_values"] = {"lung_aca": "lung_aca", "lung_n": "lung_n"}
    elif damage == "match":
        kw["augment_match"] = {**LUNG["adapter_args"]["augment_match"], "grid": 2}
    elif damage == "field":
        kw["field_match"] = {k: v for k, v in LUNG["adapter_args"]["field_match"].items() if k != "tiers"}
    else:
        kw["field_match"] = {**LUNG["adapter_args"]["field_match"], "cell": 5}       # does not tile 192 px
    with pytest.raises(AdapterError):
        _run(raw, _entry(LUNG, **kw))


def test_no_usable_split_reads_nothing(tmp_path):
    e = _entry(LUNG)
    e["split"]["use"] = ["val"]
    by, st = _run(tmp_path / "missing_raw", e)                      # the raw dir is never listed
    assert not by and st["skipped_split:train"] == 1


# ---- geometry ----------------------------------------------------------------------------------------------------
def test_crop_box_is_augmentors():
    m, nw, nh = lc.pil_rotate_expand(768, 25)
    assert (nw, nh) == (1022, 1022) and lc.augmentor_crop_box(25, nw, nh) == (254, 358, 768, 664)     # 514 x 306
    m, nw, nh = lc.pil_rotate_expand(768, 5)
    assert lc.augmentor_crop_box(5, nw, nh) == (67, 67, 767, 767)


@pytest.mark.parametrize("rotation", [-25, -9, 4, 18])
def test_original_to_copy_matches_the_rendered_copy(rotation):
    """A bright dot drawn in the original lands where original_to_copy maps it in augmentor_copy's output."""
    img = np.zeros((SIDE, SIDE), np.uint8)
    for oy, ox in ((80, 110), (100, 85), (96, 96)):
        img[oy - 1:oy + 2, ox - 1:ox + 2] = 255
        out = np.asarray(augmentor_copy(Image.fromarray(img), rotation, False, False), dtype=np.float64)
        k, off = lc.original_to_copy(rotation, SIDE)
        cx, cy = k @ np.array([ox + 0.5, oy + 0.5]) + off               # continuous coordinates of the dot centre
        ys, xs = np.mgrid[0:SIDE, 0:SIDE]
        w = out * (out > 0.3 * out.max())
        assert abs((w * (xs + 0.5)).sum() / w.sum() - cx) < 0.6 and abs((w * (ys + 0.5)).sum() / w.sum() - cy) < 0.6
        img[:] = 0


def test_canonical_cells_lie_inside_every_copy():
    c = lc.Canon(768, LUNG["adapter_args"]["augment_match"])
    assert 400 < c.dim < 24 * 24 and np.array_equal(c.mask, c.mask[:, ::-1]) and np.array_equal(c.mask, c.mask[::-1])
    assert len(c.angles) == 51 and c.angles[25] == 0


# ---- registry ------------------------------------------------------------------------------------------------------
def test_registry_entries():
    for e, organ, natives in ((LUNG, "lung_image_sets", {"lung_aca", "lung_n", "lung_scc"}),
                              (COLON, "colon_image_sets", {"colon_aca", "colon_n"})):
        a = e["adapter_args"]
        assert e["adapter"] == "custom" and e["source"]["download_group"] == "lc25000" and a["root"] == organ
        assert e["split"]["official"] == "none" and "train" in e["split"]["use"]
        assert a["label_values"] == {n: n for n in natives} == {lab["native"]: lab["native"] for lab in e["labels"]}
        assert a["release_folders"] == FOLDERS and a["release_count"] == 5000 and a["originals_per_folder"] == 250
        assert a["augment_match"] == {"max_angle": 25, "grid": 24, "supersample": 3, "disk": 0.39, "min_ncc": 0.98,
                                      "lsh_tables": 8, "lsh_bits": 32, "seed": 0}
        assert a["field_match"] == {"cell": 4, "supersample": 4, "band": [1.5, 24.0], "tiers": [[0.2, 0.7], [0.1, 0.9]]}
        assert a["status"].startswith("WRITTEN") and a["holdout_frac"] == 0                    # 2026-11-30: no holdout (shifted fields cannot be fully linked)
    shared = ("release_root", "release_folders", "release_count", "originals_per_folder", "augment_match", "field_match")
    assert {k: LUNG["adapter_args"][k] for k in shared} == {k: COLON["adapter_args"][k] for k in shared}


# ---- the real release ----------------------------------------------------------------------------------------------
@pytest.mark.skipif(not raw_available(RAW) or not (RAW / "lung_colon_image_set").is_dir(), reason="LC25000 raw not on disk")
def test_real_release_clusters():
    lung, st = _run(RAW, LUNG)
    colon, stc = _run(RAW, COLON)
    for by, e, s in ((lung, LUNG, st), (colon, COLON, stc)):
        vc = e["adapter_args"]["verified_counts"]
        assert Counter(r["split"] for r in by.values()) == vc["records"]
        for key, field in (("groups", "group"), ("clusters", "augment_cluster")):
            assert {sp: len({r[field] for r in by.values() if r["split"] == sp}) for sp in vc[key]} == vc[key]
        for native in e["adapter_args"]["label_values"].values():
            assert Counter(r["split"] for r in by.values() if r["labels"] == [native]) == vc[native]
        assert s["label_conflict_groups"] == 0 and s["augment_reference_merges"] == 0
        assert s["augment_clusters"] == 250 * len(e["adapter_args"]["label_values"])
        assert s["field_links"] == 70 and s["field_unknown_angle"] == 0
        for g in {r["group"] for r in by.values()}:                         # a group never straddles the holdout
            assert len({r["split"] for r in by.values() if r["group"] == g}) == 1

    def joined(by: dict, a: str, b: str) -> bool:
        ga = {r["group"] for r in by.values() if r["augment_cluster"].endswith("/" + a)}
        gb = {r["group"] for r in by.values() if r["augment_cluster"].endswith("/" + b)}
        return len(ga) == 1 and ga == gb
    assert joined(colon, "colonn116.jpeg", "colonn1165.jpeg")             # shifted fields, 70 % overlap (tier 1)
    assert joined(lung, "lungaca1157.jpeg", "lungaca1209.jpeg")           # shifted fields, 15 % overlap (tier 2)
    assert not joined(colon, "colonn1030.jpeg", "colonn1425.jpeg")        # a 10 % strip at 0.825: below tier 2
    p = "lung_colon_image_set/lung_image_sets/lung_aca/lungaca"
    assert lung[f"{p}1.jpeg"]["group"] == lung[f"{p}2.jpeg"]["group"]                      # +17 / -22 degrees
    assert lung[f"{p}6.jpeg"]["group"] == lung[f"{p}7.jpeg"]["group"] == lung[f"{p}8.jpeg"]["group"]
    assert lung[f"{p}1.jpeg"]["group"] != lung[f"{p}3.jpeg"]["group"]
    assert (lung[f"{p}1.jpeg"]["augment_angle"], lung[f"{p}2.jpeg"]["augment_angle"]) == (17, -22)
    assert st["skip:duplicate_image"] + stc["skip:duplicate_image"] == 1280
