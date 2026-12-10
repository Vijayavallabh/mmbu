"""Chákṣu optic disc / cup adapter (chaksu_optic_disc, chaksu_optic_cup; user ruling R15) on synthetic releases: it refuses
until the member review has set the masks' RGBA encoding; one record per kept photograph with its STAPLE mask as a 0 / 1
label map and component boxes; the text black-out and identical-pair rule of chaksu_glaucoma; layout and value drift raise;
the member-list builder adds a structure's masks only for an approved entry; the fetch_config rules list the STAPLE
masks and nothing else of folder 5.0; the registry entries share chaksu_glaucoma's release, photographs and holdout."""
import copy
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import chaksu_odoc as m
from data_engine.download import _excluded, _extract_cfg
from data_engine.fetch_lists import chaksu_members as cm
from data_engine.guard import ComplianceError
from data_engine.registry.ledger import DATASETS

DISC = yaml.safe_load((DATASETS / "chaksu_optic_disc.yaml").read_text())
CUP = yaml.safe_load((DATASETS / "chaksu_optic_cup.yaml").read_text())
GLAUCOMA = yaml.safe_load((DATASETS / "chaksu_glaucoma.yaml").read_text())

W, H = 40, 30
PHOTOS = {"Bosch": ["Image1.JPG", "Image2.JPG"], "Forus": ["13.png"], "Remidio": ["IMG_2459.JPG", "37749.jpg"]}
WHITE, BLACK = [255, 255, 255, 255], [0, 0, 0, 255]
ENC = {"structure": [WHITE], "background": [BLACK]}
BLACKOUT = {"frames": {"Bosch": {f"{W}x{H}": [[0, 0, 2, 2]]}}, "guard_px": 0, "jpeg_quality": 95}
MASKS = "5.0_OD_OC_Mean_Median_Majority_STAPLE"


def rgba_mask(box, size=(W, H)) -> Image.Image:
    a = np.zeros((size[1], size[0], 4), np.uint8)
    a[..., 3] = 255
    if box:
        x0, y0, x1, y1 = box
        a[y0:y1, x0:x1, :3] = 255
    return Image.fromarray(a, "RGBA")


def make_raw(tmp: Path, structure="Disc", photos=PHOTOS, boxes=None, copies=None) -> Path:
    raw = tmp / "raw"
    images = raw / "Train" / "1.0_Original_Fundus_Images"
    for k, (dev, names) in enumerate(photos.items()):
        (images / dev).mkdir(parents=True)
        (raw / "Train" / MASKS / dev / structure / "STAPLE").mkdir(parents=True)
        for i, n in enumerate(names):
            Image.fromarray(np.full((H, W, 3), 30 * (i + 1) + 7 * k, np.uint8)).save(
                images / dev / n, format="PNG" if n.endswith("png") else "JPEG")
            box = (boxes or {}).get(f"{dev}/{n}", (10 + i, 8, 20 + i, 16))
            rgba_mask(box).save(raw / "Train" / MASKS / dev / structure / "STAPLE" / f"{Path(n).stem}.png")
    for dst, src in (copies or {}).items():
        (images / dst).write_bytes((images / src).read_bytes())
    return raw


def entry(base=DISC, **over) -> dict:
    e = copy.deepcopy(base)
    e["adapter_args"].update({"devices": {k: len(v) for k, v in PHOTOS.items()}, "mask_encoding": ENC,
                              "text_blackout": BLACKOUT, "identical_groups": [], "expected_kept_counts": None,
                              "min_mask_area_frac": 0.0, "min_box_side_frac": 0.0, "box_min_area": 1, **over})
    return e


def run(raw: Path, base=DISC, **over):
    stats = Counter()
    return list(iter_dataset(entry(base, **over), raw, raw.parent / "work", stats, source="raw")), stats


def test_refuses_until_the_member_review(tmp_path):
    raw = make_raw(tmp_path)
    with pytest.raises(AdapterError, match="member review"):
        run(raw, mask_encoding=None)


def test_records_masks_boxes_and_blackout(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = run(raw)
    assert len(recs) == 5 and {r["labels"][0] for r in recs} == {"Disc"}
    by = {r["relpath"].split("/", 2)[2]: r for r in recs}
    r = by["Bosch/Image1.JPG"]
    assert r["mask_values"] == {"1": "Disc"} and r["mask_labels"] == ["Disc"] and r["boxes"] == [[10.0, 8.0, 10.0, 8.0]]
    assert r["box_labels"] == ["Disc"] and r["count"] == 1 and r["size"] == [W, H] and r["split"] == "train"
    lm = np.asarray(Image.open(r["mask"]))
    assert set(np.unique(lm).tolist()) == {0, 1} and int(lm.sum()) == 80
    assert "text_blackout" in r["image"] and np.asarray(Image.open(r["image"]))[:2, :2].max() <= 8   # JPEG copy
    assert "text_blackout" not in by["Forus/13.png"]["image"]                # no rectangles for Forus
    assert all(rec["group"] == rec["relpath"] for rec in recs) and st["device:Remidio"] == 2


def test_cup_entry_reads_the_cup_folder(tmp_path):
    raw = make_raw(tmp_path, structure="Cup")
    recs, _ = run(raw, base=CUP)
    assert len(recs) == 5 and {r["labels"][0] for r in recs} == {"Cup"} and "/odoc_cup_" in recs[0]["mask"]
    with pytest.raises(AdapterError, match="missing"):
        run(raw)                                                           # the disc entry finds no Disc folder


def test_identical_pair_keeps_the_first_copy_with_its_own_mask(tmp_path):
    photos = {"Bosch": ["Image102.JPG", "Image120.JPG", "Image5.JPG"], "Forus": ["13.png"], "Remidio": ["IMG_2459.JPG"]}
    raw = make_raw(tmp_path, photos=photos, copies={"Bosch/Image120.JPG": "Bosch/Image102.JPG"},
                   boxes={"Bosch/Image102.JPG": (5, 5, 15, 15), "Bosch/Image120.JPG": (6, 6, 16, 16)})
    recs, st = run(raw, devices={k: len(v) for k, v in photos.items()},
                   identical_groups=[["Bosch/Image102.JPG", "Bosch/Image120.JPG"]], expected_kept_counts={"Disc": 4})
    by = {r["relpath"].rsplit("/", 1)[1]: r for r in recs}
    assert "Image120.JPG" not in by and by["Image102.JPG"]["boxes"] == [[5.0, 5.0, 10.0, 10.0]]
    assert st["drop:identical_copy"] == 1
    with pytest.raises(AdapterError):                                     # the pair must be recorded
        run(raw, devices={k: len(v) for k, v in photos.items()})


def test_small_and_empty_masks_are_skipped(tmp_path):
    raw = make_raw(tmp_path, boxes={"Bosch/Image1.JPG": None, "Forus/13.png": (1, 1, 3, 3)})
    recs, st = run(raw, min_mask_area_frac=0.01)                           # 16 px needed at 40 px
    assert len(recs) == 3 and st["skip:empty_mask"] == 1 and st["skip:small_mask"] == 1


@pytest.mark.parametrize("problem", ["value", "size", "missing", "extra", "testdir", "native", "structure"])
def test_drift_raises(tmp_path, problem):
    raw = make_raw(tmp_path)
    d = raw / "Train" / MASKS / "Forus" / "Disc" / "STAPLE"
    over, base = {}, DISC
    if problem == "value":
        a = np.asarray(rgba_mask((1, 1, 5, 5))).copy()
        a[2, 2] = [128, 128, 128, 255]
        Image.fromarray(a, "RGBA").save(d / "13.png")
    elif problem == "size":
        rgba_mask((1, 1, 5, 5), size=(W + 1, H)).save(d / "13.png")
    elif problem == "missing":
        (d / "13.png").unlink()
    elif problem == "extra":
        rgba_mask((1, 1, 5, 5)).save(d / "99.png")
    elif problem == "testdir":
        (raw / "Test").mkdir()
    elif problem == "native":
        base = copy.deepcopy(DISC)
        base["labels"][0]["native"] = "Cup"
    else:
        over["structure"] = "Rim"
    with pytest.raises(AdapterError):
        run(raw, base=base, **over)


def test_no_usable_split_reads_nothing(tmp_path, monkeypatch):
    raw = make_raw(tmp_path)
    e = entry()
    e["split"]["use"] = ["val"]
    monkeypatch.setattr(m, "scan_photos", lambda *a, **k: pytest.fail("the release was listed"))
    assert list(iter_dataset(e, raw, tmp_path / "work", Counter(), source="raw")) == []


# ---- member list and fetch_config -----------------------------------------------------------------------------------
def names_with_masks(structures=("Disc", "Cup")) -> list[str]:
    names = []
    for d, n in cm.DEVICES.items():
        for i in range(n):
            names.append(f"Train/1.0_Original_Fundus_Images/{d}/{i}.png")
            for s in structures:
                names.append(f"Train/{MASKS}/{d}/{s}/STAPLE/{i}.png")
                names.append(f"Train/{MASKS}/{d}/{s}/Majority/{i}.tif")
                names.append(f"Train/{MASKS}/{d}/{s}/Overlay/{i}.png")
    return names + list(cm.TABLES)


def test_select_adds_only_the_requested_structures_masks():
    keep0, _ = cm.select(names_with_masks())
    assert not [k for k in keep0 if MASKS in k]
    keep, counts = cm.select(names_with_masks(), ("Disc",))
    masks = [k for k in keep if MASKS in k]
    assert len(masks) == 1009 and all("/Disc/STAPLE/" in k for k in masks) and counts["masks_Disc_Remidio"] == 810
    keep, _ = cm.select(names_with_masks(), ("Disc", "Cup"))
    assert len([k for k in keep if MASKS in k]) == 2018 and len(keep) == 1009 * 3 + 6


@pytest.mark.parametrize("problem", ["missing_mask", "stray_mask", "unknown"])
def test_select_refuses_mask_drift(problem):
    names = names_with_masks(("Disc",))
    structures = ("Disc",)
    if problem == "missing_mask":
        names.remove(f"Train/{MASKS}/Forus/Disc/STAPLE/3.png")
    elif problem == "stray_mask":
        names.append(f"Train/{MASKS}/Forus/Disc/STAPLE/999.png")
    else:
        structures = ("Rim",)
    with pytest.raises(ValueError):
        cm.select(names, structures)


def test_approved_structures_follow_each_entrys_own_gate(monkeypatch):
    calls = []

    def gate(eid, url, *a, **k):
        calls.append(eid)
        if eid != "chaksu_optic_cup":
            raise ComplianceError(f"{eid}: pending")
    monkeypatch.setattr("data_engine.registry.ledger.assert_download_allowed", gate)
    entries = {"chaksu_optic_disc": DISC, "chaksu_optic_cup": CUP}
    assert cm.approved_structures("https://ndownloader.figshare.com/files/37875672", entries) == ["Cup"]
    assert calls == ["chaksu_optic_disc", "chaksu_optic_cup"]


def test_fetch_config_lists_the_staple_masks_and_nothing_else_of_folder_5():
    exclude = _extract_cfg("chaksu")["exclude"]
    for s in ("Disc", "Cup"):
        assert not _excluded(f"Train/{MASKS}/Remidio/{s}/STAPLE/IMG_3509.png", exclude)
        for sub in ("Majority/IMG_3509.tif", "Mean/IMG_3509.png", "Median/IMG_3509.png", "Overlay/IMG_3509.png"):
            assert _excluded(f"Train/{MASKS}/Remidio/{s}/{sub}", exclude), sub
    assert _excluded(f"Train/{MASKS}/.DS_Store", exclude) and _excluded("Test/1.0_Original_Fundus_Images/x.JPG", exclude)


# ---- registry -------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("e,s", [(DISC, "Disc"), (CUP, "Cup")], ids=["disc", "cup"])
def test_registry_entries_share_chaksu_glaucomas_release_and_holdout(e, s):
    a, g = e["adapter_args"], GLAUCOMA["adapter_args"]
    assert e["adapter"] == "custom" and a["module"] == "data_engine.adapters.custom.chaksu_odoc"
    assert e["source"]["download_group"] == "chaksu" and e["source"]["download"][0]["ref"] == \
        GLAUCOMA["source"]["download"][0]["ref"] and e["source"]["download"][0]["md5"] == GLAUCOMA["source"]["download"][0]["md5"]
    for k in ("devices", "text_blackout", "identical_groups", "root", "images_dir", "holdout_frac"):
        assert a[k] == g[k], k
    assert a["holdout_frac"] == 0 and e["split"]["group_key"] == "image" and e["split"]["use"] == ["train"]
    assert a["structure"] == s and a["fusion"] == "STAPLE"
    assert [lab["native"] for lab in e["labels"]] == [s] and a["expected_kept_counts"] == {s: 1003}
    assert {t["type"] for t in e["tasks"]} == {"grounded_mask", "grounded_box", "detection"}
    assert e["license"]["tier"] == "A" and e["license"]["needs_human"].startswith("(0) LEDGER STAMP PENDING")
    assert "Stamp line:" in e["license"]["needs_human"] and set(cm.MASK_ENTRIES.values()) >= {e["id"]}


# ---- the build of 2026-12-07 (numbers only; no image is shown) ---------------------------------------------------------
@pytest.mark.parametrize("e", [DISC, CUP], ids=["disc", "cup"])
def test_member_review_encoding_is_the_grey_level_cut(e):
    """The STAPLE masks are opaque grey RGBA PNGs with soft levels: 128-255 are the structure, 0-127 background, and
    every other RGBA value (colour, transparency) still raises."""
    enc = e["adapter_args"]["mask_encoding"]
    assert enc["structure"] == [[v, v, v, 255] for v in range(128, 256)]
    assert enc["background"] == [[v, v, v, 255] for v in range(128)]
    s, bg = m.parse_encoding(enc)
    assert len(s) == len(bg) == 128 and not s & bg
    assert e["adapter_args"]["status"].startswith("BUILT 2026-12-07")


def test_soft_grey_levels_are_cut_at_128_and_other_values_raise(tmp_path):
    enc = DISC["adapter_args"]["mask_encoding"]
    a = np.zeros((H, W, 4), np.uint8)
    a[..., 3] = 255
    a[8:16, 10:20, :3] = 255
    a[8:16, 20, :3] = 200                                 # a soft outline level: structure
    a[8:16, 21, :3] = 40                                  # a faint halo level: background
    raw = make_raw(tmp_path)
    for dev, names in PHOTOS.items():
        for n in names:
            Image.fromarray(a, "RGBA").save(raw / "Train" / MASKS / dev / "Disc" / "STAPLE" / f"{Path(n).stem}.png")
    recs, _ = run(raw, mask_encoding=enc)
    lm = np.asarray(Image.open(recs[0]["mask"]))
    assert lm.sum() == 8 * 11 and lm[8:16, 20].all() and not lm[8:16, 21].any()
    a[0, 0] = [10, 20, 30, 255]                           # not grey
    Image.fromarray(a, "RGBA").save(raw / "Train" / MASKS / "Bosch" / "Disc" / "STAPLE" / "Image1.png")
    with pytest.raises(AdapterError, match="outside mask_encoding"):
        run(raw, mask_encoding=enc)


@pytest.mark.parametrize("e,s", [(DISC, "Disc"), (CUP, "Cup")], ids=["disc", "cup"])
def test_real_cache_matches_verified_counts_and_chaksu_glaucoma(e, s):
    import json
    from data_engine.adapters.core import compact_root
    cache, sib = compact_root() / e["id"], compact_root() / GLAUCOMA["id"]
    if not (cache / "records.jsonl").is_file() or not (sib / "records.jsonl").is_file():
        pytest.skip("Chaksu disc / cup cache not built")
    recs = [json.loads(x) for x in (cache / "records.jsonl").read_text().splitlines()]
    vc = e["adapter_args"]["verified_counts"]
    assert dict(Counter(r["split"] for r in recs)) == vc["records"] == {"train": 1003}
    assert len({r["group"] for r in recs}) == vc["groups"]["train"] == 1003
    assert dict(Counter(r["split"] for r in recs if r["labels"] == [s])) == vc[s]
    assert all(r["mask"] and r["mask_values"] == {"1": s} and r["mask_labels"] == [s] for r in recs)
    assert all(len(r["boxes"]) == 1 and r["box_labels"] == [s] for r in recs)
    assert Counter(r["relpath"].split("/")[2] for r in recs) == Counter(vc["devices"])
    second = {g[1] for g in e["adapter_args"]["identical_groups"]}
    assert not {r["relpath"].split("1.0_Original_Fundus_Images/")[1] for r in recs} & second
    glaucoma = {json.loads(x)["relpath"] for x in (sib / "records.jsonl").read_text().splitlines()}
    assert {r["relpath"] for r in recs} == glaucoma                # the same 1,003 photographs as chaksu_glaucoma
    manifest = json.loads((cache / "manifest.json").read_text())
    assert manifest["verified"]["ok"] and manifest["records"] == 1003 and manifest["n_errors"] == 0
