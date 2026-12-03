"""v7labs lung adapter (v7labs_kermany_lungs): Kermany version-2 names -> version-3 training images, the ruling-R7 drops
(official test names, Cohen images), byte-identical copies used once, polygons scaled to the stored frame (raw and compact
cache), the holdout shared with kermany2018_cxr, the annotation checks, and the registry / name-map / fetch_config
consistency, on a synthetic release; a real-data check when the extracted release is on disk."""
import copy
import json
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset, raw_available
from data_engine.adapters.custom import v7labs_covid_cxr as m
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.registry.ledger import DATASETS

E = yaml.safe_load((DATASETS / "v7labs_kermany_lungs.yaml").read_text())
K = yaml.safe_load((DATASETS / "kermany2018_cxr.yaml").read_text())
NAMES = json.loads((m.FETCH_LISTS / E["adapter_args"]["name_map"]).read_text())
TRAIN = "CellData/chest_xray/train"
MAP = {"person1_bacteria_1.jpeg": f"{TRAIN}/PNEUMONIA/BACTERIA-111-0001.jpeg",
       "IM-0115-0001.jpeg": f"{TRAIN}/NORMAL/NORMAL-222-0001.jpeg",
       "person9_virus_5.jpeg": f"{TRAIN}/PNEUMONIA/VIRUS-333-0001.jpeg",
       "person9_virus_6.jpeg": f"{TRAIN}/PNEUMONIA/VIRUS-333-0002.jpeg"}          # byte-identical to virus_5
SIZES = {"person1_bacteria_1.jpeg": (40, 30), "IM-0115-0001.jpeg": (36, 36), "person9_virus_5.jpeg": (30, 40),
         "person9_virus_6.jpeg": (30, 40), "IM-0001-0001.jpeg": (20, 20), "covid-1.png": (20, 20)}


def lungs(w, h):
    """Two lung polygons (left and right halves) in a w x h frame."""
    return [[[2, 2, w / 2 - 2, 2, w / 2 - 2, h - 2, 2, h - 2]], [[w / 2 + 2, 2, w - 2, 2, w - 2, h - 2, w / 2 + 2, h - 2]]]


def make_release(tmp: Path, cached: dict | None = None) -> tuple[Path, Path]:
    """raw/v7labs_covid_cxr/output.json + the name map; the Kermany images in raw/kermany2018 (cached=None) or in a compact
    cache {v3 relpath: stored size}."""
    raw = tmp / "raw" / "v7labs_covid_cxr"
    raw.mkdir(parents=True)
    images, anns, k = [], [], 0
    for n, (name, (w, h)) in enumerate(SIZES.items(), start=1):
        images.append({"id": n, "file_name": f"some/folder/{name}", "width": w, "height": h})
        for poly in lungs(w, h):
            k += 1
            anns.append({"id": k, "image_id": n, "category_id": 1, "segmentation": poly})
    anns.append({"id": k + 1, "image_id": 1, "category_id": 2, "segmentation": [[1, 1, 5, 1, 5, 5]]})     # 'Ignore'
    coco = {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "Lung"}, {"id": 2, "name": "Ignore"}]}
    (raw / "output.json").write_text(json.dumps(coco))
    nm = tmp / "names.json"
    nm.write_text(json.dumps({"v2_train_to_v3": MAP, "v2_train_identical_groups": [["person9_virus_5.jpeg",
                                                                                     "person9_virus_6.jpeg"]],
                              "v2_test_names": ["IM-0001-0001.jpeg"]}))
    if cached is None:
        kr = tmp / "raw" / "kermany2018"
        for name, rel in MAP.items():
            (kr / rel).parent.mkdir(parents=True, exist_ok=True)
            w, h = SIZES[name]
            Image.fromarray(np.full((h, w), 90, np.uint8)).save(kr / rel)
    else:
        cache = tmp / "compact" / "kermany2018_cxr"
        (cache / "images").mkdir(parents=True)
        (cache / "manifest.json").write_text(json.dumps({"max_side": 32}))
        with open(cache / "records.jsonl", "w") as f:
            for i, (rel, size) in enumerate(cached.items()):
                Image.fromarray(np.full((size[1], size[0]), 90, np.uint8)).save(cache / "images" / f"{i}.jpg")
                f.write(json.dumps({"relpath": rel, "image": f"images/{i}.jpg", "official_split": "train",
                                    "size": list(size)}) + "\n")
    return raw, nm


def entry(nm: Path, path: Path | None = None, **over) -> dict:
    e = copy.deepcopy(E)
    data = (path or nm.parent / "raw" / "v7labs_covid_cxr" / "output.json").read_bytes()
    e["adapter_args"].update({"name_map": str(nm), "annotation_bytes": len(data),
                              "annotation_crc32": f"{zlib.crc32(data):08x}", "box_min_area": 4, **over})
    return e


def run(raw: Path, nm: Path, **over):
    stats = Counter()
    return list(iter_dataset(entry(nm, **over), raw, raw.parent / "work", stats, source="raw")), stats


def test_raw_images_masks_boxes_drops_and_shared_holdout(tmp_path):
    raw, nm = make_release(tmp_path)
    recs, st = run(raw, nm)
    by = {r["relpath"]: r for r in recs}
    assert sorted(by) == sorted([MAP["person1_bacteria_1.jpeg"], MAP["IM-0115-0001.jpeg"], MAP["person9_virus_5.jpeg"]])
    assert st["skip:official_test_name"] == 1 and st["skip:not_kermany_train"] == 1 and st["drop:identical_copy"] == 1
    assert st["other_category:Ignore"] == 1 and st["lung_annotations:2"] == 3 and st["images_from_raw"] == 1
    r = by[MAP["person1_bacteria_1.jpeg"]]
    assert r["size"] == [40, 30] and r["labels"] == ["Lung"] and r["mask_labels"] == ["Lung"] and r["count"] == 2
    assert r["box_labels"] == ["Lung", "Lung"] and r["boxes"][0][0] < r["boxes"][1][0]
    mask = np.asarray(Image.open(r["mask"]))
    assert mask.shape == (30, 40) and set(np.unique(mask)) == {0, 1} and mask[15, 10] == 1 and mask[15, 20] == 0
    assert r["group"] == "111" and {x["official_split"] for x in recs} == {"train"}
    kctx = Context(K, raw, raw.parent / "w", K["adapter_args"])                      # kermany2018_cxr's own holdout
    for x in recs:
        assert x["split"] == kctx.assign(x["group"])


def test_compact_cache_frame_scaling_and_size_mismatch(tmp_path, monkeypatch):
    cached = {MAP["person1_bacteria_1.jpeg"]: (32, 24),                              # 40 x 30 -> longest side 32
              MAP["IM-0115-0001.jpeg"]: (32, 31),                                    # 36 x 36 -> 32 x 32: mismatch
              MAP["person9_virus_5.jpeg"]: (24, 32)}
    raw, nm = make_release(tmp_path, cached=cached)
    monkeypatch.setenv("MMBU_COMPACT_ROOT", str(tmp_path / "compact"))
    recs, st = run(raw, nm)
    assert st["images_from_compact_cache"] == 1 and st["skip:image_size_mismatch"] == 1
    r = {x["relpath"]: x for x in recs}[MAP["person1_bacteria_1.jpeg"]]
    assert r["size"] == [32, 24] and str(tmp_path / "compact") in r["image"]
    mask = np.asarray(Image.open(r["mask"]))
    assert mask.shape == (24, 32)
    x0, y0, w, h = r["boxes"][0]
    assert x0 == pytest.approx(2 * 0.8) and y0 == pytest.approx(2 * 0.8) and w == pytest.approx((20 - 4) * 0.8)


def test_stored_size_matches_compaction():
    assert m.stored_size(2000, 1600, 1280) == (1280, 1024) and m.stored_size(900, 700, 1280) == (900, 700)
    assert m.stored_size(1857, 1317, 1280) == (1280, round(1317 * 1280 / 1857))


@pytest.mark.parametrize("problem", ["bytes", "crc", "category", "native", "expected_records", "no_map", "no_group",
                                     "no_annotation"])
def test_drift_raises(tmp_path, problem):
    raw, nm = make_release(tmp_path)
    over = {}
    if problem == "bytes":
        over = {"annotation_bytes": 1}
    elif problem == "crc":
        over = {"annotation_crc32": "00000000"}
    elif problem == "category":
        over = {"categories": {"Lungs": "Lung"}}
    elif problem == "native":
        over = {"categories": {"Lung": "lung"}}
    elif problem == "expected_records":
        over = {"expected_records": 4}
    elif problem == "no_map":
        over = {"name_map": None}
    elif problem == "no_group":
        over = {"images_group": None}
    else:
        e = entry(nm)
        (raw / "output.json").unlink()
        with pytest.raises(AdapterError):
            list(iter_dataset(e, raw, raw.parent / "work", Counter(), source="raw"))
        return
    with pytest.raises(AdapterError):
        run(raw, nm, **over)


def test_expected_records_when_recorded(tmp_path):
    raw, nm = make_release(tmp_path)
    recs, _ = run(raw, nm, expected_records=3)
    assert len(recs) == 3


def test_no_usable_split_reads_nothing(tmp_path, monkeypatch):
    raw, nm = make_release(tmp_path)
    e = entry(nm)
    e["split"]["use"] = ["val"]
    monkeypatch.setattr(m, "load_name_map", lambda ctx: pytest.fail("the release was read"))
    assert list(iter_dataset(e, raw, tmp_path / "work", Counter(), source="raw")) == []


def test_name_map_is_consistent():
    c = NAMES["counts"]
    assert c["v2_train"] == c["v3_train"] == len(NAMES["v2_train_to_v3"]) == 5232 and c["v2_test"] == 624
    assert c["train_one_to_one"] == 5182 and c["train_identical_groups"] == 24 == len(NAMES["v2_train_identical_groups"])
    assert sum(len(g) for g in NAMES["v2_train_identical_groups"]) == 50
    assert not set(NAMES["v2_test_names"]) & set(NAMES["v2_train_to_v3"])
    v3 = list(NAMES["v2_train_to_v3"].values())
    assert len(set(v3)) == len(v3) and all(p.startswith(TRAIN + "/") for p in v3)
    assert all(m.GROUP.search("/" + p) for p in v3)
    for g in NAMES["v2_train_identical_groups"]:                       # each group sits inside one patient
        assert len({m.GROUP.search("/" + NAMES["v2_train_to_v3"][n])["g"] for n in g}) == 1
    for name, rel in NAMES["v2_train_to_v3"].items():                  # the class folder carries over
        assert rel.split("/")[3] == ("NORMAL" if "bacteria" not in name and "virus" not in name else "PNEUMONIA")
    import hashlib
    names = sorted(NAMES["v2_train_to_v3"]) + NAMES["v2_test_names"]
    assert hashlib.sha256("\n".join(names).encode()).hexdigest() == NAMES["sha256_of_names"]


def test_registry_entry():
    a = E["adapter_args"]
    assert E["adapter"] == "custom" and E["source"]["download_group"] == "v7labs_covid_cxr"
    assert E["split"]["use"] == ["train"] and E["split"]["group_key"] == K["split"]["group_key"] == "patient_id"
    assert a["images_entry"] == "kermany2018_cxr" and a["images_group"] == K["source"]["download_group"]
    assert a["holdout_namespace"] == K["source"]["download_group"] and a["holdout_frac"] == K["adapter_args"]["holdout_frac"]
    assert m.GROUP.pattern == K["adapter_args"]["group_from"][3:]
    (ref,) = E["source"]["download"]
    commit = "51fca0d0d089b2fa7b0b95f0aed32ebaebd561f2"
    assert ref["ref"] == f"https://raw.githubusercontent.com/v7labs/covid-19-xray-dataset/{commit}/annotations/all-images-coco.zip"
    assert ref["bytes"] == 35212157 and a["annotation_bytes"] == 254357983 and a["annotation_crc32"] == "9410cec4"
    assert {lab["native"] for lab in E["labels"]} == set(a["categories"].values()) == {"Lung"}
    lic = E["license"]
    assert lic["tier"] == K["license"]["tier"] == "B" and lic["commercial_ok"] is False
    assert lic["needs_human"].startswith("(0) LEDGER STAMP PENDING") and "R7" in lic["needs_human"]
    assert "pending the user's confirmation at stamp time" in lic["needs_human"]
    assert E["mmbu_source_risk"] == K["mmbu_source_risk"] == "nc_hidden_only"
    for k in ("modality", "submodality", "specimen", "body_part", "medical_domain"):
        assert E["metadata"][k] == K["metadata"][k], k


def test_fetch_config_keeps_the_annotation():
    cfg = _extract_cfg("v7labs_covid_cxr")
    assert not _excluded("output.json", cfg["exclude"])
    for name in ("__MACOSX/._output.json", ".DS_Store"):
        assert _excluded(name, cfg["exclude"]), name


RAW = raw_dir(E)


@pytest.mark.skipif(not raw_available(RAW) or not (RAW / "output.json").is_file(), reason="v7labs annotations not on disk")
def test_real_annotation_file():
    a = E["adapter_args"]
    p = RAW / a["annotation"]
    assert p.stat().st_size == a["annotation_bytes"] and m.crc32_file(p) == a["annotation_crc32"]
