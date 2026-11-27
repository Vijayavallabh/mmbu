"""IDRiD adapter (idrid_dr_grading, idrid_dme_grading, idrid_segmentation): the training-only layout guard (a testing
folder or the testing-labels CSV raises before anything is read), groups shared by both parts and all three entries
(long-hash near-duplicates merged with the same-eye linker's masked-NCC links), the grading CSV (stripped header, pinned
counts, rows vs images), label conflicts and byte-identical copies in a group, the per-class masks (palette indices,
missing / small masks, overlap priority, boxes from each class's own mask, per-class box rules), the registry entries
and their training hold, and checks on the real extracted members and caches when they are on disk."""
import copy
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image, ImageDraw

from data_engine.adapters.core import AdapterError, iter_dataset, raw_available
from data_engine.adapters.custom import idrid as m
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.registry.ledger import DATASETS

IDS = ("idrid_dr_grading", "idrid_dme_grading", "idrid_segmentation")
E = {k: yaml.safe_load((DATASETS / f"{k}.yaml").read_text()) for k in IDS}
SEG_IMG, SEG_GT = Path(m.SEG_IMAGES), Path(m.SEG_MASKS)
GRAD_IMG, CSV = Path(m.GRAD_IMAGES), Path(m.GRAD_LABELS)
W, H = 64, 48
# grading fixture: image -> (DR grade, DME grade); 003 = byte copy of 001 (DR agrees, DME conflicts), 006 = darker copy of
# 004 (DR conflicts, DME agrees), 007 has no CSV row; seg 01 = byte copy of 002, seg 02 = re-encoded 005, seg 03 is unique
GRADES = {"001": ("1", "0"), "002": ("0", "0"), "003": ("1", "1"), "004": ("2", "2"), "005": ("4", "2"), "006": ("3", "2")}
# the registry's box rules scaled to the 64 x 48 fixture: Microaneurysms never boxed (registry), Hard Exudates need a
# shorter side >= 0.12 x 64 = 7.7 px, every other class >= 0.05 x 64 = 3.2 px
SEG_CLASSES = [dict(c, **({"min_box_side_frac": 0.12} if c["native"] == "Hard Exudates" else {}))
               for c in E["idrid_segmentation"]["adapter_args"]["mask_classes"]]
SMALL_SEG = {"min_mask_area_frac": 0.005, "min_box_side_frac": 0.05, "box_min_area": 4, "mask_classes": SEG_CLASSES,
             "expected_mask_files": {"Microaneurysms": 2, "Haemorrhages": 1, "Hard Exudates": 1, "Soft Exudates": 0,
                                     "Optic Disc": 3}}
FAST_EYE = {"max_deg": 1.0}                 # fixture runs: 5 rotations instead of the registry's 41


def _noise(seed: int) -> np.ndarray:
    """A random RGB image. Measured long-hash distances at 64 x 48: JPEG q95 vs q80 0.033, a 0.7x darker copy 0.014,
    independent images >= 0.477 (smooth random images are no good here: their re-encoded copies drift to 0.36)."""
    rng = np.random.default_rng(seed)
    return np.clip(rng.normal(128, 50, (H, W, 3)), 0, 255).astype(np.uint8)


def _jpg(path: Path, a: np.ndarray, quality: int = 95) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(path, format="JPEG", quality=quality)


def _mask(path: Path, rects=(), index: int = 1) -> None:
    """A palette TIFF like the release: index 0 black, 1 red; `rects` (x0, y0, x1, y1) set to `index`."""
    a = np.zeros((H, W), np.uint8)
    for x0, y0, x1, y1 in rects:
        a[y0:y1, x0:x1] = index
    im = Image.fromarray(a, mode="P")
    im.putpalette([0, 0, 0, 255, 0, 0] + [0, 0, 0] * 254)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, format="TIFF")


def _csv(path: Path, grades: dict) -> None:
    lines = ["Image name,Retinopathy grade,Risk of macular edema " + "," * 9]
    lines += [f"IDRiD_{k},{dr},{dme}" + "," * 9 for k, (dr, dme) in grades.items()]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(("\r\n".join(lines) + "\r\n").encode())


def make_raw(tmp: Path) -> Path:
    raw = tmp / "raw"
    for part in (m.SEG, m.GRAD):
        for name in m.LICENCE_FILES:
            (raw / part).mkdir(parents=True, exist_ok=True)
            (raw / part / name).write_text("CC BY 4.0\n")
    g = {k: _noise(int(k)) for k in ("001", "002", "004", "005", "007")}
    for k, a in g.items():
        _jpg(raw / GRAD_IMG / f"IDRiD_{k}.jpg", a)
    (raw / GRAD_IMG / "IDRiD_003.jpg").write_bytes((raw / GRAD_IMG / "IDRiD_001.jpg").read_bytes())
    _jpg(raw / GRAD_IMG / "IDRiD_006.jpg", (g["004"] * 0.7).astype(np.uint8))           # darker exposure of 004
    _csv(raw / CSV, GRADES)
    (raw / SEG_IMG).mkdir(parents=True, exist_ok=True)
    (raw / SEG_IMG / "IDRiD_01.jpg").write_bytes((raw / GRAD_IMG / "IDRiD_002.jpg").read_bytes())
    _jpg(raw / SEG_IMG / "IDRiD_02.jpg", g["005"], quality=80)                         # re-encoded copy of 005
    _jpg(raw / SEG_IMG / "IDRiD_03.jpg", _noise(99))
    gt = raw / SEG_GT
    _mask(gt / "1. Microaneurysms/IDRiD_01_MA.tif", [(2, 2, 7, 7), (10, 2, 12, 4)])     # 25 px + a 4-px speck
    _mask(gt / "1. Microaneurysms/IDRiD_02_MA.tif", [(30, 30, 33, 33)])                # 9 px < 20.5 px: left out
    _mask(gt / "2. Haemorrhages/IDRiD_01_HE.tif", [(36, 10, 46, 20)])                  # overlaps the disc
    _mask(gt / "3. Hard Exudates/IDRiD_02_EX.tif",                                     # 10 x 10 box; a 2-px streak and
          [(5, 30, 15, 40), (20, 30, 22, 44), (40, 40, 45, 45)])                       # a 5 x 5 spot: under 7.7 px
    for n in ("01", "02", "03"):
        _mask(gt / f"5. Optic Disc/IDRiD_{n}_OD.tif", [(40, 12, 56, 28)])
    (gt / "4. Soft Exudates").mkdir(parents=True)
    return raw


def _entry(kind: str, **args) -> dict:
    e = copy.deepcopy(E[kind])
    e["adapter_args"]["same_eye"].update(FAST_EYE)
    e["adapter_args"].update(args)
    if kind == "idrid_segmentation":
        e["adapter_args"].update({k: v for k, v in SMALL_SEG.items() if k not in args})
    elif "expected_counts" not in args:
        col = 0 if kind == "idrid_dr_grading" else 1
        e["adapter_args"]["expected_counts"] = {"train": dict(Counter(v[col] for v in GRADES.values()))}
    return e


def _run(raw: Path, kind: str, entry: dict | None = None):
    st = Counter()
    recs = list(iter_dataset(entry or _entry(kind), raw, raw.parent / "work", st, source="raw"))
    return {r["image_id"]: r for r in recs}, st


# ---- grading -------------------------------------------------------------------------------------------------------
def test_dr_grading_records_conflicts_and_copies(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw, "idrid_dr_grading")
    assert sorted(by) == ["IDRiD_001", "IDRiD_002", "IDRiD_005"]       # 003 = copy of 001; 004 / 006 conflict (2 vs 3)
    codes = E["idrid_dr_grading"]["adapter_args"]["label_codes"]
    assert by["IDRiD_001"]["labels"] == [codes[1]] and by["IDRiD_005"]["labels"] == [codes[4]]
    assert st["skip:duplicate_image"] == 1 and st["skip:cluster_label_conflict"] == 2 and st["skip:no_label_row"] == 1
    r = by["IDRiD_002"]
    assert r["official_split"] == "train" and r["size"] == [W, H] and r["relpath"] == f"{GRAD_IMG}/IDRiD_002.jpg"
    assert r["group"] == f"{SEG_IMG}/IDRiD_01.jpg"                     # the cluster's smallest relpath (seg part)
    assert st["groups_both_parts"] == 6 and st["images_in_shared_groups"] == 8


def test_dme_grading_keeps_agreeing_photographs_of_one_eye(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw, "idrid_dme_grading")
    assert sorted(by) == ["IDRiD_002", "IDRiD_004", "IDRiD_005", "IDRiD_006"]    # 001 / 003 conflict (0 vs 1)
    assert by["IDRiD_004"]["group"] == by["IDRiD_006"]["group"] == f"{GRAD_IMG}/IDRiD_004.jpg"
    assert by["IDRiD_004"]["split"] == by["IDRiD_006"]["split"]
    assert st["skip:cluster_label_conflict"] == 2 and not st.get("skip:duplicate_image")
    cache = json.loads((raw / "_derived/near_dup_groups.json").read_text())
    assert cache["max_dist"] == 0.18 and len(cache["images"]) == 10          # both parts, every training image


def test_header_is_stripped_and_counts_are_pinned(tmp_path):
    raw = make_raw(tmp_path)
    assert m.read_grades(raw / CSV, "Image name", "Risk of macular edema")["IDRiD_005"] == "2"
    e = _entry("idrid_dme_grading")
    e["adapter_args"]["expected_counts"]["train"]["2"] = 99
    with pytest.raises(AdapterError, match="expected_counts"):
        _run(raw, "idrid_dme_grading", e)
    with pytest.raises(AdapterError, match="no column"):
        m.read_grades(raw / CSV, "Image No", "DR Grade")


def test_rows_without_images_and_unknown_codes_raise(tmp_path):
    raw = make_raw(tmp_path)
    _csv(raw / CSV, {**GRADES, "008": ("0", "0")})
    with pytest.raises(AdapterError, match="CSV rows without an image"):
        _run(raw, "idrid_dr_grading", _entry("idrid_dr_grading", expected_counts=None))
    _csv(raw / CSV, {**GRADES, "007": ("5", "0")})
    with pytest.raises(AdapterError, match="not in adapter_args.label_codes"):
        _run(raw, "idrid_dr_grading", _entry("idrid_dr_grading", expected_counts=None))


def test_select_grading_unit():
    st = Counter()
    grade = {"a": "1", "b": "1", "c": "1", "d": "2", "e": "3"}
    group = {"a": "g1", "b": "g1", "c": "g1", "d": "g2", "e": "g2"}
    md5 = {"a": "x", "b": "x", "c": "y", "d": "p", "e": "q"}
    assert m.select_grading(list("abcde"), grade, group, md5, st) == ["a", "c"]
    assert st["skip:duplicate_image"] == 1 and st["skip:cluster_label_conflict"] == 2


# ---- segmentation --------------------------------------------------------------------------------------------------
def test_segmentation_masks_priority_and_boxes(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw, "idrid_segmentation")
    assert sorted(by) == ["IDRiD_01", "IDRiD_02", "IDRiD_03"]
    r1 = by["IDRiD_01"]
    assert r1["mask_labels"] == r1["labels"] == ["Haemorrhages", "Microaneurysms", "Optic Disc"]
    assert r1["mask_values"] == {"1": "Microaneurysms", "2": "Haemorrhages", "5": "Optic Disc"}
    lm = np.asarray(Image.open(r1["mask"]))
    assert lm.shape == (H, W) and lm[15, 42] == 2 and lm[20, 50] == 5 and lm[3, 3] == 1    # the lesion wins the overlap
    assert Path(r1["mask"]).parent.name.startswith("labelmaps_") and Path(r1["mask"]).parent.parent.name == "_derived"
    boxes = dict(zip(r1["box_labels"], r1["boxes"]))
    assert boxes["Optic Disc"] == [40.0, 12.0, 16.0, 16.0]             # the disc's own mask, not the priority-cut map
    assert boxes["Haemorrhages"] == [36.0, 10.0, 10.0, 10.0]
    assert "Microaneurysms" not in r1["box_labels"]                     # a mask label, never a detection target
    assert r1["count"] == 2 and r1["size"] == [W, H] and r1["official_split"] == "train"
    r2 = by["IDRiD_02"]
    assert r2["mask_labels"] == ["Hard Exudates", "Optic Disc"] and r2["box_labels"] == ["Hard Exudates", "Optic Disc"]
    assert r2["boxes"][0] == [5.0, 30.0, 10.0, 10.0]                   # the 5 x 5 spot passes 3.2 px, not 7.7 px
    assert by["IDRiD_03"]["mask_labels"] == ["Optic Disc"]
    assert st["small_mask:Microaneurysms"] == 1 and st["not_boxed:Microaneurysms"] == 1
    assert st["small_box:Hard Exudates"] == 2 and not st.get("small_box:Microaneurysms")
    assert st["missing_mask:Soft Exudates"] == 3 and st["missing_mask:Hard Exudates"] == 2
    by2, _ = _run(raw, "idrid_segmentation")                              # label maps are reused, output unchanged
    assert {k: (r["mask_values"], r["boxes"], r["group"]) for k, r in by2.items()} == \
        {k: (r["mask_values"], r["boxes"], r["group"]) for k, r in by.items()}


def test_groups_are_shared_by_all_three_entries(tmp_path):
    raw = make_raw(tmp_path)
    seg, _ = _run(raw, "idrid_segmentation")
    dr, _ = _run(raw, "idrid_dr_grading")
    dme, _ = _run(raw, "idrid_dme_grading")
    assert seg["IDRiD_01"]["group"] == dr["IDRiD_002"]["group"] == dme["IDRiD_002"]["group"]      # byte copy
    assert seg["IDRiD_02"]["group"] == dr["IDRiD_005"]["group"] == dme["IDRiD_005"]["group"]      # re-encoded copy
    assert seg["IDRiD_02"]["split"] == dr["IDRiD_005"]["split"] == dme["IDRiD_005"]["split"]
    assert seg["IDRiD_03"]["group"] == f"{SEG_IMG}/IDRiD_03.jpg"


def test_box_rules_need_known_mask_class_keys(tmp_path):
    raw = make_raw(tmp_path)
    bad = [dict(c, min_box_side=0.1) if c["native"] == "Hard Exudates" else c for c in SEG_CLASSES]
    with pytest.raises(AdapterError, match="unknown mask_classes keys"):
        _run(raw, "idrid_segmentation", _entry("idrid_segmentation", mask_classes=bad))


# ---- same-eye linker -----------------------------------------------------------------------------------------------
def _curves(seed: int, n: int = 70) -> list:
    """Random smooth dark polylines ('vessels') in a 536 x 356 frame: (points, width)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        x, y, a = rng.uniform(60, 440), rng.uniform(30, 326), rng.uniform(0, 2 * np.pi)
        pts = [(x, y)]
        for _ in range(10):
            a += rng.normal(0, 0.35)
            x, y = x + 12 * np.cos(a), y + 12 * np.sin(a)
            pts.append((x, y))
        out.append((pts, int(rng.integers(2, 6))))
    return out


def _fundus(path: Path, curves: list, rot: float = 0.0, shift=(0, 0), gain: float = 1.0, blobs: int = 0) -> None:
    """A fundus-like JPEG (536 x 356): the curves dark on a bright field, rotated by `rot` degrees about the
    field-of-view centre and shifted, with another exposure (`gain`) and `blobs` bright spots ('exudates', which change
    between visits); outside the field of view (radius 213 px around x 248, y 178, as in IDRiD) it is black."""
    im = Image.new("L", (536, 356), 175)
    d = ImageDraw.Draw(im)
    for pts, width in curves:
        d.line(pts, fill=70, width=width, joint="curve")
    im = im.rotate(rot, resample=Image.BILINEAR, center=(248, 178), translate=shift, fillcolor=175)
    a = np.asarray(im, np.float32) * gain
    rng = np.random.default_rng(len(curves) + blobs)
    yy, xx = np.mgrid[0:356, 0:536]
    for _ in range(blobs):
        cx, cy, r = rng.uniform(150, 350), rng.uniform(90, 270), rng.uniform(2, 5)
        a[(xx - cx) ** 2 + (yy - cy) ** 2 <= r * r] = 250
    a[(xx - 248) ** 2 + (yy - 178) ** 2 > 213 ** 2] = 0
    rgb = np.stack([a, a * 0.6, a * 0.3], -1).clip(0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path, format="JPEG", quality=90)


def test_same_eye_linker_links_another_photograph_of_one_eye(tmp_path):
    eye1, eye2 = _curves(1), _curves(2)
    files = {"a.jpg": (eye1, {}), "b.jpg": (eye1, {"rot": 2.0, "shift": (9, -6), "gain": 0.8, "blobs": 40}),
             "c.jpg": (eye2, {}), "d.jpg": (eye2, {"rot": -6.5, "shift": (-20, 12), "gain": 1.1})}
    paths = {}
    for name, (curves, kw) in files.items():
        _fundus(tmp_path / "img" / name, curves, **kw)
        paths[name] = tmp_path / "img" / name
    spec = E["idrid_segmentation"]["adapter_args"]["same_eye"]          # the registry settings, unchanged
    cache = tmp_path / "_derived" / "same_eye_links.json"
    links, n_scored = m.same_eye_links({"a.jpg": paths["a.jpg"], "b.jpg": paths["b.jpg"], "c.jpg": paths["c.jpg"],
                                        "d.jpg": paths["d.jpg"]}, spec, cache)
    found = {(a, b): (ncc, deg) for a, b, ncc, deg, _, _ in links}
    assert set(found) == {("a.jpg", "b.jpg"), ("c.jpg", "d.jpg")}, links       # different eyes stay apart
    assert all(ncc >= spec["min_ncc"] for ncc, _ in found.values())
    assert abs(abs(found[("a.jpg", "b.jpg")][1]) - 2.0) <= 0.5 and abs(abs(found[("c.jpg", "d.jpg")][1]) - 6.5) <= 0.5
    c = json.loads(cache.read_text())
    assert c["method"] == m.SAME_EYE_METHOD and c["pairs"] == 6 and len(c["images"]) == 4
    assert n_scored == len(c["scored"]) and all(s[2] >= spec["report_ncc"] for s in c["scored"])
    assert m.same_eye_links({"a.jpg": paths["a.jpg"]}, spec, tmp_path / "one.json") == ([], 0)   # no pair to score


def test_same_eye_cache_is_reused_and_invalidated(tmp_path, monkeypatch):
    raw = make_raw(tmp_path)
    _run(raw, "idrid_dme_grading")
    cache = raw / "_derived" / "same_eye_links.json"
    c = json.loads(cache.read_text())
    assert c["params"]["max_deg"] == 1.0 and len(c["images"]) == 10 and c["pairs"] == 45
    monkeypatch.setattr(m, "score_pairs", lambda *a, **k: (_ for _ in ()).throw(AssertionError("recomputed")))
    _run(raw, "idrid_segmentation")                                     # same images and settings: read from the cache
    _jpg(raw / SEG_IMG / "IDRiD_03.jpg", _noise(98), quality=70)        # another file under the same name
    with pytest.raises(AssertionError, match="recomputed"):
        _run(raw, "idrid_segmentation")


def test_merge_groups_unions_near_duplicates_and_links():
    near = {"a": "a", "b": "a", "c": "c", "d": "d", "e": "e", "f": "f"}
    links = [["d", "c", 0.7, 1.0, 0, 0], ["e", "b", 0.6, 0.0, 3, 1]]
    assert m.merge_groups(near, links) == {"a": "a", "b": "a", "c": "c", "d": "c", "e": "a", "f": "f"}
    with pytest.raises(AdapterError, match="min_ncc"):
        m.eye_params({**E["idrid_dr_grading"]["adapter_args"]["same_eye"], "min_ncc": 0.1})


def test_mask_drift_raises(tmp_path):
    raw = make_raw(tmp_path)
    with pytest.raises(AdapterError, match="expected_mask_files"):
        _run(raw, "idrid_segmentation", _entry("idrid_segmentation", expected_mask_files={"Microaneurysms": 54}))
    (raw / SEG_GT / "2. Haemorrhages" / "IDRiD_09_HE.tif").write_bytes(b"x")                     # no such image
    with pytest.raises(AdapterError, match="unexpected files"):
        _run(raw, "idrid_segmentation")
    (raw / SEG_GT / "2. Haemorrhages" / "IDRiD_09_HE.tif").unlink()
    _mask(raw / SEG_GT / "3. Hard Exudates/IDRiD_02_EX.tif", [(5, 30, 15, 40)], index=2)
    with pytest.raises(AdapterError, match="palette indices above 1"):
        _run(raw, "idrid_segmentation")


# ---- guards --------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("testing", [f"{m.SEG}/1. Original Images/b. Testing Set",
                                     f"{m.SEG}/2. All Segmentation Groundtruths/b. Testing Set",
                                     f"{m.GRAD}/1. Original Images/b. Testing Set",
                                     f"{m.GRAD}/2. Groundtruths/b. IDRiD_Disease Grading_Testing Labels.csv"])
def test_testing_material_raises_before_anything_is_read(tmp_path, testing):
    raw = make_raw(tmp_path)
    p = raw / testing
    if p.suffix == ".csv":
        p.write_text("Image name,Retinopathy grade\r\n")
    else:
        p.mkdir()
    for kind in IDS:
        with pytest.raises(AdapterError, match="official testing material"):
            _run(raw, kind)
    assert not (raw / "_derived").exists()                                # no image was hashed, no label map written


def test_layout_drift_raises(tmp_path):
    raw = make_raw(tmp_path)
    (raw / GRAD_IMG / "IDRiD_008.jpg.part").write_bytes(b"x")
    with pytest.raises(AdapterError, match="unexpected file"):
        _run(raw, "idrid_dme_grading")
    (raw / GRAD_IMG / "IDRiD_008.jpg.part").unlink()
    (raw / m.SEG / "notes.txt").write_text("x")
    with pytest.raises(AdapterError, match="unexpected entries"):
        _run(raw, "idrid_segmentation")


def test_no_usable_split_reads_nothing(tmp_path):
    e = _entry("idrid_segmentation")
    e["split"]["use"] = ["val"]
    by, st = _run(tmp_path / "missing_raw", "idrid_segmentation", e)
    assert not by and st["skipped_split:train"] == 1
    with pytest.raises(AdapterError, match="mode"):
        _run(tmp_path / "missing_raw", "idrid_segmentation", _entry("idrid_segmentation", mode="lesions"))


# ---- registry and fetch config -------------------------------------------------------------------------------------
def test_registry_entries():
    for kind, e in E.items():
        a = e["adapter_args"]
        assert e["adapter"] == "custom" and e["source"]["download_group"] == "idrid" and e["split"]["use"] == ["train"]
        assert a["mode"] in m.MODES and a["near_dup_max_dist"] == 0.18 and "holdout_namespace" not in a
        assert a["status"].startswith("WRITTEN 2026-11-27")
        # the cross-part test dedup is the installed reference set idrid_test: the hold of 2026-11-27 is lifted
        assert "training_hold" not in e and "lifted 2026-11-27" in e["notes"] and "idrid_test" in e["notes"]
    from data_engine.decontam.build_reference_hashes import TEST_SPLIT_SETS
    assert TEST_SPLIT_SETS["idrid_test"][:2] == ("images", "idrid_segmentation")
    assert [E[k]["adapter_args"]["mode"] for k in IDS] == list(m.MODES)
    for kind, col in (("idrid_dr_grading", "Retinopathy grade"), ("idrid_dme_grading", "Risk of macular edema")):
        a = E[kind]["adapter_args"]
        assert a["label_column"] == col and a["id_column"] == "Image name"
        assert set(a["label_codes"].values()) == {lab["native"] for lab in E[kind]["labels"]}
        assert sum(a["expected_counts"]["train"].values()) == 413
    s = E["idrid_segmentation"]["adapter_args"]
    natives = [c["native"] for c in s["mask_classes"]]
    assert set(natives) == {lab["native"] for lab in E["idrid_segmentation"]["labels"]}
    assert sorted(s["mask_priority"]) == sorted(natives) and s["mask_priority"][-1] == "Optic Disc"
    assert s["expected_mask_files"] == {"Microaneurysms": 54, "Haemorrhages": 53, "Hard Exudates": 54,
                                        "Soft Exudates": 26, "Optic Disc": 54}
    assert {t["type"] for t in E["idrid_segmentation"]["tasks"]} == {"grounded_mask", "detection"}
    # detection targets (audit 2026-11-27): no microaneurysm boxes; hard exudates >= 8 px once stored at 512 px
    rules = {c["native"]: c for c in s["mask_classes"]}
    assert rules["Microaneurysms"]["boxes"] is False and all(c.get("boxes", True) for n, c in rules.items()
                                                             if n != "Microaneurysms")
    assert rules["Hard Exudates"]["min_box_side_frac"] * 512 == 8 and s["min_box_side_frac"] == 0.004
    assert "Microaneurysms" in s["box_rule"] and "8 px" in s["box_rule"]
    # one same-eye linker for the three entries: the same groups (and holdout sides) in every entry
    assert E["idrid_dr_grading"]["adapter_args"]["same_eye"] == E["idrid_dme_grading"]["adapter_args"]["same_eye"] \
        == s["same_eye"]
    assert s["same_eye"]["min_ncc"] == 0.5 and m.eye_params(s["same_eye"])["max_shift"] == 60
    assert len(m.eye_angles(m.eye_params(s["same_eye"]))) == 41


def test_fetch_config_skips_every_testing_member():
    cfg = _extract_cfg("idrid")
    assert cfg["manual_reviewed"] is True
    for name in (f"{m.SEG}/1. Original Images/b. Testing Set/IDRiD_55.jpg",
                 f"{m.SEG}/2. All Segmentation Groundtruths/b. Testing Set/1. Microaneurysms/IDRiD_55_MA.tif",
                 f"{m.GRAD}/1. Original Images/b. Testing Set/IDRiD_001.jpg",
                 f"{m.GRAD}/2. Groundtruths/b. IDRiD_Disease Grading_Testing Labels.csv"):
        assert _excluded(name, cfg["exclude"]), name
    for name in (f"{m.SEG_IMAGES}/IDRiD_01.jpg", f"{m.SEG_MASKS}/5. Optic Disc/IDRiD_01_OD.tif",
                 f"{m.GRAD_IMAGES}/IDRiD_001.jpg", m.GRAD_LABELS, f"{m.SEG}/LICENSE.txt"):
        assert not _excluded(name, cfg["exclude"]), name


# ---- the real extracted members -------------------------------------------------------------------------------------
RAW = raw_dir(E["idrid_dr_grading"])


@pytest.mark.skipif(not raw_available(RAW) or not (RAW / m.GRAD_LABELS).is_file(), reason="IDRiD raw not on disk")
def test_real_layout_csv_and_masks():
    m.check_layout(RAW)
    seg = m.list_images(RAW, m.SEG_IMAGES, m.SEG_NAME)
    grad = m.list_images(RAW, m.GRAD_IMAGES, m.GRAD_NAME)
    assert len(seg) == 54 and len(grad) == 413
    for kind, col in (("idrid_dr_grading", "Retinopathy grade"), ("idrid_dme_grading", "Risk of macular edema")):
        grades = m.read_grades(RAW / m.GRAD_LABELS, "Image name", col)
        assert set(grades) == set(grad)                                   # one row per image, no unlabeled image
        want = {str(k): v for k, v in E[kind]["adapter_args"]["expected_counts"]["train"].items()}
        assert dict(Counter(grades.values())) == want
    s = E["idrid_segmentation"]["adapter_args"]
    where = {c["native"]: (c["folder"], c["suffix"]) for c in s["mask_classes"]}
    assert m.list_masks(RAW, seg, where) == s["expected_mask_files"]


NEAR_CACHE, EYE_CACHE = RAW / "_derived" / "near_dup_groups.json", RAW / "_derived" / "same_eye_links.json"


def _short(rel: str) -> str:
    """'S39' / 'G271' for a segmentation / grading image relpath."""
    return ("S" if rel.startswith(m.SEG) else "G") + rel.rsplit("_", 1)[1][:-4]


def _real_groups() -> tuple[dict, list, dict]:
    near = json.loads(NEAR_CACHE.read_text())["groups"]
    spec = E["idrid_dr_grading"]["adapter_args"]["same_eye"]
    c = json.loads(EYE_CACHE.read_text())
    assert c["method"] == m.SAME_EYE_METHOD and c["params"] == m.eye_params(spec) and len(c["images"]) == 467
    links = [s for s in c["scored"] if s[2] >= spec["min_ncc"]]
    return near, links, m.merge_groups(near, links)


@pytest.mark.skipif(not NEAR_CACHE.is_file() or not raw_available(RAW),
                    reason="IDRiD near-duplicate cache not built (an adapter run builds it)")
def test_real_long_hash_clusters():
    cache = json.loads(NEAR_CACHE.read_text())
    groups = cache["groups"]
    assert cache["max_dist"] == 0.18 and len(groups) == 467 and len(set(groups.values())) == 417
    clusters = cache["clusters"]
    assert len(clusters) == 50 and all(len(v) == 2 for v in clusters.values())
    seg_in_shared = {p for v in clusters.values() for p in v if p.startswith(m.SEG)}
    assert len(seg_in_shared) == 44                                       # 42 copies + 2 same-eye photographs


# pairs of other photographs of one eye (not copies); the first three are also within long-hash 0.18
KNOWN_SAME_EYE = {("G013", "G397"), ("S39", "G271"), ("S26", "G299")}
LINKER_ONLY = {("S25", "G347"), ("S11", "G083"), ("G319", "G338"), ("G133", "G282"), ("S40", "G133"),
               ("G038", "G126"), ("G043", "G401"), ("G046", "G404"), ("G339", "G354")}


@pytest.mark.skipif(not EYE_CACHE.is_file() or not NEAR_CACHE.is_file() or not raw_available(RAW),
                    reason="IDRiD same-eye cache not built (an adapter run builds it)")
def test_real_same_eye_links_and_merged_groups():
    near, links, groups = _real_groups()
    by_pair = {tuple(sorted((_short(a), _short(b)), key=lambda s: (s[0] != "S", s))): ncc for a, b, ncc, *_ in links}
    lh_pairs = {tuple(sorted((_short(a), _short(b)), key=lambda s: (s[0] != "S", s)))
                for a in near for b in near if a < b and near[a] == near[b]}
    assert len(lh_pairs) == 50 and lh_pairs <= set(by_pair)              # every long-hash pair, on the NCC alone
    assert KNOWN_SAME_EYE <= lh_pairs and min(by_pair[p] for p in KNOWN_SAME_EYE) > 0.79
    assert min(by_pair[p] for p in lh_pairs - KNOWN_SAME_EYE) > 0.98     # the 47 copies
    assert set(by_pair) - lh_pairs == LINKER_ONLY and min(by_pair[p] for p in LINKER_ONLY) > 0.55
    scored = json.loads(EYE_CACHE.read_text())["scored"]
    assert max(s[2] for s in scored if s[2] < 0.5) < 0.46                # the gap below the weakest link (0.555)
    sizes = Counter(groups.values())
    assert len(sizes) == 409 and Counter(sizes.values()) == {1: 352, 2: 56, 3: 1}
    g046 = groups[f"{m.GRAD_IMAGES}/IDRiD_046.jpg"]                      # straddled the holdout before the linker
    assert groups[f"{m.GRAD_IMAGES}/IDRiD_404.jpg"] == g046
    assert {_short(r) for r, g in groups.items() if sizes[g] == 3} == {"S40", "G133", "G282"}


@pytest.mark.skipif(not EYE_CACHE.is_file() or not NEAR_CACHE.is_file() or not raw_available(RAW),
                    reason="IDRiD group caches not built (an adapter run builds them)")
def test_real_grading_selection_on_merged_groups():
    _, _, groups = _real_groups()
    grad = m.list_images(RAW, m.GRAD_IMAGES, m.GRAD_NAME)
    md5 = {s: m._md5(p) for s, p in grad.items()}
    rel = {s: p.relative_to(RAW).as_posix() for s, p in grad.items()}
    for kind, col, want, conflicts in (
            ("idrid_dr_grading", "Retinopathy grade", {"0": 134, "1": 18, "2": 131, "3": 72, "4": 47}, 8),
            ("idrid_dme_grading", "Risk of macular edema", {"0": 171, "1": 37, "2": 193}, 8)):
        grades = m.read_grades(RAW / m.GRAD_LABELS, "Image name", col)
        st = Counter()
        keep = m.select_grading(sorted(grad), grades, {s: groups[rel[s]] for s in grad}, md5, st)
        assert dict(Counter(grades[s] for s in keep)) == want, kind
        assert st["skip:cluster_label_conflict"] == conflicts, kind
