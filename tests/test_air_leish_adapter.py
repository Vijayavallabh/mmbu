"""AIR-LEISH (air_leish_infected_macrophages): registry entry, ledger row, the manual-drop rules (the earlier 67-image
archive never used; the member review of 2026-12-11 recorded) and the adapter on a synthetic release laid out like the
real one (Roboflow's project row named 'AM' like the amastigote class, a Roboflow export name and a doubled '.png.png'
name as in Set2): COCO images matched to Images/, tiles with clipped boxes and masks, and refusals for unmatched files,
unmapped categories and annotations on the project row. With the extracted release on disk: its intake facts and the
adapter's counts; with the compact cache built: the cache against adapter_args.verified_counts (numbers only: no
image is opened for viewing)."""
import copy
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, compact_config_hash, compact_root, iter_dataset
from data_engine.adapters.custom import air_leish
from data_engine.download import _excluded, _extract_cfg, download_dataset
from data_engine.registry.ledger import DATASETS, load_ledger, terms_hash
from data_engine.registry.validate import validate_entry
from package.model_card import split_phrase

EID = "air_leish_infected_macrophages"
ENTRY = yaml.safe_load((DATASETS / f"{EID}.yaml").read_text())
NATIVES = ["AM", "HC", "NU"]
REAL = Path("/home/prachh/work/mmbu/raw/air_leish")
CACHE = compact_root() / EID


def test_registry_entry():
    assert validate_entry(ENTRY, EID) == []
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "air_leish"
    assert [lab["native"] for lab in ENTRY["labels"]] == NATIVES
    assert [lab["target"] for lab in ENTRY["labels"]] == ["amastigote", "host cell", "nucleus"]
    a = ENTRY["adapter_args"]
    assert a["label_values"] == {"AM": "AM", "HC": "HC", "NU": "NU"} and a["mask_values"] == {1: "AM", 2: "HC", 3: "NU"}
    assert "holdout_frac" not in a and a["tile_grid"] == [2, 3]                      # default 0.08 holdout, by image
    lic = ENTRY["license"]
    assert lic["tier"] == "A" and lic["terms"].startswith("CC BY 4.0") and lic["permission"] is None
    assert lic["needs_human"].startswith("(0) LEDGER STAMP PENDING") and f"'{EID} - " in lic["needs_human"]
    (ref,) = ENTRY["source"]["download"]
    assert ref["method"] == "manual" and ref["filename"] == "AIR_LEISH_dataset_v1.zip" and ref["bytes"] == 997142744
    assert ref["md5"] == "467fc13e79fb0eefae5e83fbd46a48e2"
    assert split_phrase(ENTRY) == "no official split; the paper's split is unpublished; holdout by image"


def test_ledger_row_pending_or_human_stamped():
    row = load_ledger()[EID]
    assert row["terms_hash"] == terms_hash(ENTRY) and row["tier"] == "A" and row["status"] in ("pending", "approved")
    assert bool(row["approved_by"]) == bool(row["approved_date"]) == (row["status"] == "approved")


def test_server_never_fetches_it(tmp_path):
    log = download_dataset(EID, raw_root=tmp_path, dry_run=True)
    assert not log.get("files") and not any(tmp_path.rglob("*.zip"))


def test_member_rules():
    cfg = _extract_cfg("air_leish")
    assert cfg["manual_reviewed"] is True                                            # member review of 2026-12-11
    for name in ("AIR-Leish_dataset.zip", "AIR-Leish_dataset/Set1/Images/20250328_CCimage1.png",
                 "AIR-Leish_dataset/Set2/Set2_annotations.json", "__MACOSX/x", "a/.DS_Store"):
        assert _excluded(name, cfg["exclude"]), name
    for name in ("AIR_LEISH_dataset_v1.zip", "AIR LEISH dataset/Set1/Images/20250328_CCimage1.png",
                 "AIR LEISH dataset/Set2/Masks/20250203_CF6.png", "AIR LEISH dataset/Set1/_annotations.coco.json"):
        assert not _excluded(name, cfg["exclude"]), name


def test_tiles_and_box_rule():
    t = air_leish.tiles(1844, 2709, 2, 3)
    assert len(t) == 6 and t[0] == (0, 0, 922, 903) and t[-1] == (922, 1806, 1844, 2709)
    assert air_leish.box_in_tile([900, 10, 40, 10], (0, 0, 922, 903), 0.5) == [900, 10, 22, 10]
    assert air_leish.box_in_tile([910, 10, 40, 10], (0, 0, 922, 903), 0.5) is None      # 30% inside


def test_match_file():
    names = {"20250328_CCimage1.png", "20250203_CF65.png"}
    assert air_leish.match_file("20250328_CCimage1.png", names) == "20250328_CCimage1.png"
    assert air_leish.match_file("20250328_CCimage1_png.rf.0123abcd.jpg", names) == "20250328_CCimage1.png"
    assert air_leish.match_file("20250203_CF65.png.png", names) == "20250203_CF65.png"       # Set2 CF37-CF90
    assert air_leish.match_file("x.png.png", {"x.png", "x.png.png"}) == "x.png.png"          # the exact name first
    for bad in ("20250203_CF66.png.png", "20250203_CF65.png.jpg", "20250203_CF65.png.png.png"):
        with pytest.raises(AdapterError, match="matches no file"):
            air_leish.match_file(bad, names)


W, H = 40, 60                                                       # 2 x 3 tiles of 20 x 20
CATS = [{"id": 0, "name": "AM", "supercategory": "none"}, {"id": 1, "name": "AM", "supercategory": "AM"},
        {"id": 2, "name": "HC", "supercategory": "AM"}, {"id": 3, "name": "NU", "supercategory": "AM"}]   # the release's


def _coco_name(s: str, i: int, n: str) -> str:
    if s == "Set2":
        return n + ".png"                                           # '20250203_CF1.png.png', as CF37-CF90
    return n if i == 1 else n.replace(".png", "_png.rf.%08x.jpg" % i)


def _release(tmp: Path) -> Path:
    raw = tmp / "raw"
    for s, names in (("Set1", ["20250328_CCimage1.png", "20250328_CCimage2.png"]), ("Set2", ["20250203_CF1.png"])):
        root = raw / "AIR LEISH dataset" / s
        (root / "Images").mkdir(parents=True)
        (root / "Masks").mkdir(parents=True)
        images, anns = [], []
        for i, n in enumerate(names, 1):
            Image.new("RGBA", (W, H), (180, 120, 200, 255)).save(root / "Images" / n)       # RGBA, as the release
            m = np.zeros((H, W), dtype=np.uint8)
            m[2:8, 2:8] = 1                                          # an amastigote in tile 0
            m[25:39, 22:38] = 2                                      # a host cell in tile 3
            if not (s == "Set1" and i == 2):                         # Set1's second image has no mask (as CCimage49)
                Image.fromarray(m).save(root / "Masks" / n)
            images.append({"id": i, "file_name": _coco_name(s, i, n), "width": W, "height": H,
                           "extra": {"name": Path(_coco_name(s, i, n)).stem}})
            anns += [{"id": 10 * i + 1, "image_id": i, "category_id": 1, "bbox": [2, 2, 6, 6], "iscrowd": 0},
                     {"id": 10 * i + 2, "image_id": i, "category_id": 2, "bbox": [22, 25, 16, 14], "iscrowd": 0},
                     {"id": 10 * i + 3, "image_id": i, "category_id": 3, "bbox": [16, 15, 10, 4], "iscrowd": 0}]
        (root / "_annotations.coco.json").write_text(json.dumps({"images": images, "annotations": anns,
                                                                 "categories": CATS}))
    return raw


def _entry(**over) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update(over)
    return e


def test_adapter_tiles(tmp_path):
    raw = _release(tmp_path)
    stats = Counter()
    recs = list(iter_dataset(_entry(), raw, tmp_path / "w", stats, source="raw"))
    assert stats["images_without_mask"] == 1 and not stats["invalid_records"]
    by_img = Counter(r["group"] for r in recs)
    assert len(by_img) == 3 and set(by_img.values()) == {3}           # tiles 0, 1 (the nucleus box, 40% in tile 0) and 3
    t0 = [r for r in recs if r["relpath"].endswith("CF1.png#t0")][0]
    assert t0["box_labels"] == ["AM"] and t0["boxes"] == [[2, 2, 6, 6]] and t0["mask_labels"] == ["AM"]
    t1 = [r for r in recs if r["relpath"].endswith("CF1.png#t1")][0]
    assert t1["box_labels"] == ["NU"] and t1["boxes"] == [[0, 15, 6, 4]] and t1["mask"] is None   # 60% inside
    t3 = [r for r in recs if r["relpath"].endswith("CF1.png#t3")][0]
    assert t3["labels"] == ["HC"] and t3["boxes"] == [[2, 5, 16, 14]] and t3["size"] == [20, 20]
    assert np.unique(np.asarray(Image.open(t3["mask"]))).tolist() == [0, 2]
    assert Image.open(t3["image"]).mode == "RGB"
    assert {r["official_split"] for r in recs} == {"train"}
    assert len({r["split"] for r in recs if r["group"] == t3["group"]}) == 1   # all tiles of an image on one side
    assert {r["group"] for r in recs} == {"AIR LEISH dataset/Set1/Images/20250328_CCimage1.png",
                                          "AIR LEISH dataset/Set1/Images/20250328_CCimage2.png",
                                          "AIR LEISH dataset/Set2/Images/20250203_CF1.png"}


def test_adapter_refusals(tmp_path):
    raw = _release(tmp_path)
    Image.new("RGB", (W, H)).save(raw / "AIR LEISH dataset" / "Set2" / "Images" / "20250203_CF9.png")
    with pytest.raises(AdapterError, match="have no COCO entry"):
        list(iter_dataset(_entry(), raw, tmp_path / "w", Counter(), source="raw"))
    (raw / "AIR LEISH dataset" / "Set2" / "Images" / "20250203_CF9.png").unlink()
    e = _entry()
    del e["adapter_args"]["label_values"]["NU"]
    with pytest.raises(AdapterError, match="'NU' of .* is not in label_values"):
        list(iter_dataset(e, raw, tmp_path / "w", Counter(), source="raw"))
    coco = raw / "AIR LEISH dataset" / "Set2" / "_annotations.coco.json"
    data = json.loads(coco.read_text())
    data["annotations"][0]["category_id"] = 0                       # an instance on Roboflow's project row
    coco.write_text(json.dumps(data))
    with pytest.raises(AdapterError, match="project row"):
        list(iter_dataset(_entry(), raw, tmp_path / "w", Counter(), source="raw"))


# ---- the extracted release (numbers only; no image is shown) ----------------------------------------------------------
needs_raw = pytest.mark.skipif(not (REAL / "AIR LEISH dataset").is_dir(), reason="AIR-LEISH raw not on disk")


@needs_raw
def test_real_intake_facts():
    """What the intake of 2026-12-11 found in the COCO files and folders (registry adapter_args.status)."""
    counts = {"Set1": {1: 1394, 2: 428, 3: 660}, "Set2": {1: 6600, 2: 999, 3: 974}}
    for s in ("Set1", "Set2"):
        root = REAL / "AIR LEISH dataset" / s
        data = json.loads((root / "_annotations.coco.json").read_text())
        assert data["categories"] == CATS
        assert dict(Counter(a["category_id"] for a in data["annotations"])) == counts[s]
        assert {k for im in data["images"] for k in im} == {"id", "license", "file_name", "height", "width",
                                                            "date_captured", "extra"}          # no split field
        names = {p.name for p in (root / "Images").iterdir()}
        masks = {p.name for p in (root / "Masks").iterdir()}
        assert len(names) == len(data["images"]) == 90 and masks <= names
        doubled = sorted(int(im["file_name"][len("20250203_CF"):-8]) for im in data["images"]
                         if im["file_name"].endswith(".png.png"))
        assert doubled == (list(range(37, 91)) if s == "Set2" else [])
        assert sorted(names - masks) == (["20250328_CCimage49.png"] if s == "Set1" else [])


@needs_raw
def test_real_layout():
    stats = Counter()
    with tempfile.TemporaryDirectory(dir=compact_root(), prefix=".test_air_leish_") as work:   # on /home, removed after
        recs = list(iter_dataset(ENTRY, REAL, Path(work), stats, source="raw"))
    vc = ENTRY["adapter_args"]["verified_counts"]
    assert not stats["invalid_records"] and stats["skip:empty_tile"] == vc["skipped"]["empty_tile"] == 150
    assert stats["images_without_mask"] == vc["images_without_mask"] == 1
    assert len({r["group"] for r in recs}) == 180 and {r["official_split"] for r in recs} == {"train"}
    assert dict(Counter(r["split"] for r in recs)) == vc["records"]
    side = {}
    for r in recs:
        assert side.setdefault(r["group"], r["split"]) == r["split"]                  # every tile of an image on one side


# ---- the compact cache of the build (numbers only) -------------------------------------------------------------------
@pytest.mark.skipif(not (CACHE / "records.jsonl").is_file(), reason="air_leish cache not built")
def test_real_cache_matches_verified_counts():
    vc = ENTRY["adapter_args"]["verified_counts"]
    recs = [json.loads(x) for x in (CACHE / "records.jsonl").read_text().splitlines()]
    man = json.loads((CACHE / "manifest.json").read_text())
    assert man["config_hash"] == compact_config_hash(ENTRY) and man["n_errors"] == 0 and man["verified"]["ok"] is True

    def per(pred) -> dict:
        return dict(Counter(r["split"] for r in recs if pred(r)))
    assert per(lambda r: True) == vc["records"]
    groups = {}
    for r in recs:
        groups.setdefault(r["group"], set()).add(r["split"])
    assert all(len(v) == 1 for v in groups.values())
    assert dict(Counter(next(iter(v)) for v in groups.values())) == vc["groups"]
    for n in NATIVES:
        assert per(lambda r: n in r["labels"]) == vc[n]
        assert per(lambda r: n in (r.get("mask_labels") or [])) == vc["mask_rows"][n]
        boxes = Counter()
        for r in recs:
            boxes[r["split"]] += r["box_labels"].count(n)
        assert dict(boxes) == vc["boxes"][n]
    images = Counter((g.split("/")[1], next(iter(v))) for g, v in groups.items())
    assert {s: {sp: images[(s, sp)] for sp in ("train", "holdout")} for s in ("Set1", "Set2")} == vc["images"]
    assert {r["official_split"] for r in recs} == {"train"} and all(r["size"] == [922, 903] for r in recs)
