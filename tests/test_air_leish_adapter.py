"""AIR-LEISH (air_leish_infected_macrophages): registry entry, ledger row, the manual-drop rules (the earlier 67-image
archive never used, nothing extracted before the member review) and the adapter on a synthetic release: COCO images
matched to Images/ (Roboflow names too), tiles with clipped boxes and masks, and refusals for unmatched files or
categories."""
import copy
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import air_leish
from data_engine.download import _excluded, _extract_cfg, download_dataset
from data_engine.registry.ledger import DATASETS, load_ledger, terms_hash
from data_engine.registry.validate import validate_entry
from package.model_card import split_phrase

EID = "air_leish_infected_macrophages"
ENTRY = yaml.safe_load((DATASETS / f"{EID}.yaml").read_text())
NATIVES = ["amastigote", "host cell", "nucleus"]


def test_registry_entry():
    assert validate_entry(ENTRY, EID) == []
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "air_leish"
    assert [lab["native"] for lab in ENTRY["labels"]] == NATIVES
    lic = ENTRY["license"]
    assert lic["tier"] == "A" and lic["terms"].startswith("CC BY 4.0") and lic["permission"] is None
    assert lic["needs_human"].startswith("(0) LEDGER STAMP PENDING") and f"'{EID} - " in lic["needs_human"]
    (ref,) = ENTRY["source"]["download"]
    assert ref["method"] == "manual" and ref["filename"] == "AIR_LEISH_dataset_v1.zip" and ref["bytes"] == 997142744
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
    assert cfg["manual_reviewed"] is False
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
    assert air_leish.match_file("20250328_CCimage1_png.rf.0123abcd.jpg", {"20250328_CCimage1.png"}) == "20250328_CCimage1.png"


W, H = 40, 60                                                       # 2 x 3 tiles of 20 x 20


def _release(tmp: Path) -> Path:
    raw = tmp / "raw"
    for s, names in (("Set1", ["20250328_CCimage1.png", "20250328_CCimage2.png"]), ("Set2", ["20250203_CF1.png"])):
        root = raw / "AIR LEISH dataset" / s
        (root / "Images").mkdir(parents=True)
        (root / "Masks").mkdir(parents=True)
        images, anns = [], []
        for i, n in enumerate(names, 1):
            Image.new("RGB", (W, H), (180, 120, 200)).save(root / "Images" / n)
            m = np.zeros((H, W), dtype=np.uint8)
            m[2:8, 2:8] = 1                                          # an amastigote in tile 0
            m[25:39, 22:38] = 2                                      # a host cell in tile 3
            if not (s == "Set1" and i == 2):                         # Set1's second image has no mask (as CCimage49)
                Image.fromarray(m).save(root / "Masks" / n)
            images.append({"id": i, "file_name": n.replace(".png", "_png.rf.%08x.jpg" % i), "width": W, "height": H})
            anns += [{"id": 10 * i + 1, "image_id": i, "category_id": 1, "bbox": [2, 2, 6, 6], "iscrowd": 0},
                     {"id": 10 * i + 2, "image_id": i, "category_id": 2, "bbox": [22, 25, 16, 14], "iscrowd": 0},
                     {"id": 10 * i + 3, "image_id": i, "category_id": 3, "bbox": [16, 15, 10, 4], "iscrowd": 0}]
        cats = [{"id": 0, "name": "cells-AbCd", "supercategory": "none"}, {"id": 1, "name": "amastigote"},
                {"id": 2, "name": "host cell"}, {"id": 3, "name": "nucleus"}]
        (root / "_annotations.coco.json").write_text(json.dumps({"images": images, "annotations": anns,
                                                                 "categories": cats}))
    return raw


def _entry(**over) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"]["label_values"]["cells-AbCd"] = None          # Roboflow's supercategory row
    e["adapter_args"].update(over)
    return e


def test_adapter_tiles(tmp_path):
    raw = _release(tmp_path)
    stats = Counter()
    recs = list(iter_dataset(_entry(), raw, tmp_path / "w", stats, source="raw"))
    assert stats["images_without_mask"] == 1
    by_img = Counter(r["group"] for r in recs)
    assert len(by_img) == 3 and set(by_img.values()) == {3}           # tiles 0, 1 (the nucleus box, 40% in tile 0) and 3
    t0 = [r for r in recs if r["relpath"].endswith("CF1.png#t0")][0]
    assert t0["box_labels"] == ["amastigote"] and t0["boxes"] == [[2, 2, 6, 6]] and t0["mask_labels"] == ["amastigote"]
    t1 = [r for r in recs if r["relpath"].endswith("CF1.png#t1")][0]
    assert t1["box_labels"] == ["nucleus"] and t1["boxes"] == [[0, 15, 6, 4]] and t1["mask"] is None   # 60% inside
    t3 = [r for r in recs if r["relpath"].endswith("CF1.png#t3")][0]
    assert t3["labels"] == ["host cell"] and t3["boxes"] == [[2, 5, 16, 14]] and t3["size"] == [20, 20]
    assert np.unique(np.asarray(Image.open(t3["mask"]))).tolist() == [0, 2]
    assert {r["official_split"] for r in recs} == {"train"}
    assert len({r["split"] for r in recs if r["group"] == t3["group"]}) == 1   # all tiles of an image on one side


def test_adapter_refuses_unmatched_files_and_categories(tmp_path):
    raw = _release(tmp_path)
    Image.new("RGB", (W, H)).save(raw / "AIR LEISH dataset" / "Set2" / "Images" / "20250203_CF9.png")
    with pytest.raises(AdapterError, match="have no COCO entry"):
        list(iter_dataset(_entry(), raw, tmp_path / "w", Counter(), source="raw"))
    (raw / "AIR LEISH dataset" / "Set2" / "Images" / "20250203_CF9.png").unlink()
    e = _entry()
    del e["adapter_args"]["label_values"]["cells-AbCd"]
    with pytest.raises(AdapterError, match="not in label_values"):
        list(iter_dataset(e, raw, tmp_path / "w", Counter(), source="raw"))


def test_real_layout():
    raw = Path("/home/prachh/work/mmbu/raw/air_leish")
    if not (raw / "AIR LEISH dataset").is_dir():
        pytest.skip("AIR-LEISH raw not on disk (ledger row pending)")
    stats = Counter()
    recs = list(iter_dataset(ENTRY, raw, raw.parent / "air_leish__work", stats, source="raw"))
    assert len({r["group"] for r in recs}) == 180 and not stats["invalid_records"]
