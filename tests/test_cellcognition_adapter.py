"""CellCognition demo data (cellcognition_demo: cellcognition_golgi, _h2b, _pcna, _tubulin): the member-review rules on
the archives' real member names (crops, annotations, frames kept; contour masks and macOS forks skipped), the crop-name
parser, the same-object box test, and the adapter on a synthetic release (labels from the class folders, one group per
movie position, every record in train, same-object duplicates dropped, a conflicting object dropped and counted, the
layout guards), plus the four registry entries and their ledger approvals. Real-data tests (skipped when the extracted
release or the compact caches are not on disk) check the per-class counts, that each entry's crops are exact copies of the
expected fluorescence channel of the raw frames (channel check) and that the caches match the verified counts."""
import copy
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, compact_root, iter_dataset
from data_engine.adapters.custom import cellcognition_demo as cc
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_ledger

IDS = ["cellcognition_golgi", "cellcognition_h2b", "cellcognition_pcna", "cellcognition_tubulin"]
ENTRIES = {i: yaml.safe_load((DATASETS / f"{i}.yaml").read_text()) for i in IDS}
REAL = raw_dir(ENTRIES["cellcognition_golgi"])
COUNTS = {   # crops per class folder (the zips' samples/ folders, member lists 2026-11-28)
    "GalT_10x_MD_exp835": {"inter": 179, "partly_diss": 75, "diffuse": 199, "ana": 94, "golgi_twin": 250},
    "H2b_20x_MD_exp911": {"inter": 251, "pro": 112, "prometa": 80, "meta": 110, "earlyana": 40, "lateana": 83, "telo": 136,
                          "apo": 199},
    "H2b_10x_MD_exp835": {"inter": 249, "pro": 53, "prometa": 62, "meta": 51, "earlyana": 53, "lateana": 78, "telo": 75,
                          "apo": 74},
    "PCNA_10x_MD1_MO_exp090_shift": {"G1": 378, "earlyS": 259, "midS": 159, "lateS": 126, "G2": 233, "M": 111},
    "Tub_20x_MD_exp911": {"inter": 171, "aster": 85, "prometa": 73, "bipolar": 117, "ana": 78, "midbody": 175},
}
# channel shown by each entry's crops and the raw-frame name pattern of that classifier's movie
CHANNEL = {"cellcognition_golgi": "gfp", "cellcognition_h2b": "rfp", "cellcognition_pcna": "gfp", "cellcognition_tubulin": "gfp"}
FRAMES = {
    "exp835": "H2b_GalT_MD10x_exp835_classifier/{pos}/PPase13_GalT_RTHP_01_P{pos}_T{t:05d}_C{ch}_Z1_S1.tif",
    "exp911": "H2b_aTub_MD20x_exp911_classifier/{pos}/tubulin_P{pos}_T{t:05d}_C{ch}_Z1_S1.tif",
    "exp090": "H2b_PCNA_MD10x_MOexp90_classifier/P{pos}__B10__S01/B10__S01__P{pos}__T{t:05d}__C{ch}__Z1__1.tif",
}


# ---- member review (fetch_config cellcognition_demo.extract) ------------------------------------------------------------
REAL_KEEP = [   # verbatim member names from the <archive>.members.txt lists (2026-11-28)
    "GalT_10x_MD_exp835/samples/ana/P0055_T00001_X0838_Y0801__img.png",
    "GalT_10x_MD_exp835/class_definition.txt", "GalT_10x_MD_exp835/annotations/exp835_P0055_T00001.tsv",
    "GalT_10x_MD_exp835/data/features.arff",
    "H2b_20x_MD_exp911/annotations/PLH2b_aTub_MD20x_exp911___P0046___T00019.xml",
    "H2b_10x_MD_exp835/annotations/exp835__P0055__T00001.xml",
    "PCNA_10x_MD1_MO_exp090_shift/annotations/exp090_P0015_T00001_T00240.xml",
    "PCNA_10x_MD1_MO_exp090_shift/samples/earlyS/P0015_T00001_X0108_Y0436__img.png",
    "H2b_GalT_MD10x_exp835_classifier/0055/PPase13_GalT_RTHP_01_P0055_T00001_Cgfp_Z1_S1.tif",
    "H2b_aTub_MD20x_exp911_classifier/0013/tubulin_P0013_T00001_Crfp_Z1_S1.tif",
    "H2b_PCNA_MD10x_MOexp90_classifier/P0015__B10__S01/B10__S01__P0015__T00001__Cgfp__Z1__1.tif",
]
REAL_SKIP = ["GalT_10x_MD_exp835/samples/ana/P0055_T00001_X0838_Y0801__msk.png",
             "__MACOSX/GalT_10x_MD_exp835/annotations/._exp835_P0055_T00001.tsv", "__MACOSX/._H2b_10x_MD_exp835"]


def test_member_rules():
    cfg = _extract_cfg("cellcognition_demo")
    assert cfg["manual_reviewed"] is True
    excl = cfg["exclude"]
    assert not [n for n in REAL_KEEP if _excluded(n, excl)]
    assert all(_excluded(n, excl) for n in REAL_SKIP)
    for name in ("GalT_10x_MD_exp835/test/x.png", "x/Test/y", "x/TEST.png", "x/val/y.png", "x/validation/y",
                 "val/x", "x/Val/y", "x/VAL/y", "x/.DS_Store", ".DS_Store"):
        assert _excluded(name, excl), name


# ---- helpers ----------------------------------------------------------------------------------------------------------
def test_parse_crop():
    assert cc.parse_crop("P0055_T00018_X1337_Y0853__img.png") == {"pos": "0055", "frame": 18, "x": 1337, "y": 853}
    for bad in ("P0055_T00018_X1337_Y0853__msk.png", "P55_T00018_X1337_Y0853__img.png", "x.png"):
        with pytest.raises(AdapterError):
            cc.parse_crop(bad)


def test_box_iou_and_same_object_links():
    assert cc.box_iou((100, 100, 30, 30), (100, 100, 30, 30)) == 1.0
    assert cc.box_iou((100, 100, 30, 30), (130, 100, 30, 30)) == 0.0
    assert round(cc.box_iou((100, 100, 30, 30), (101, 100, 30, 30)), 3) == round(29 / 31, 3)
    items = [("a", "exp835_P0055", 1, (100, 100, 30, 30)), ("b", "exp835_P0055", 1, (101, 101, 30, 28)),
             ("c", "exp835_P0055", 2, (100, 100, 30, 30)),        # next frame: never the same object
             ("d", "exp835_P0055", 1, (125, 100, 30, 30)),        # neighbour, IoU < 0.5
             ("e", "exp911_P0037", 1, (100, 100, 30, 30))]        # another movie
    assert cc.same_object_links(items, 0.5) == [("a", "b")]


# ---- adapter on a synthetic release ------------------------------------------------------------------------------------
def _crop(path: Path, seed: int, size=(30, 28)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    a = np.random.default_rng(seed).integers(0, 256, (size[1], size[0]), dtype=np.uint8)
    Image.fromarray(a).save(path)


def make_raw(tmp: Path, entry_id: str = "cellcognition_h2b", n: int = 2) -> tuple[Path, dict]:
    """Two crops per class per classifier of the entry, spread over its positions, far apart in frame coordinates."""
    raw = tmp / "raw"
    e = copy.deepcopy(ENTRIES[entry_id])
    seed = 0
    counts = {}
    for clf in e["adapter_args"]["classifiers"]:
        counts[clf["root"]] = {}
        for k, folder in enumerate(sorted(e["adapter_args"]["label_values"])):
            for i in range(n):
                seed += 1
                pos = clf["positions"][(k + i) % len(clf["positions"])]
                _crop(raw / clf["root"] / "samples" / folder / f"P{pos}_T{1 + i:05d}_X{100 + 60 * k:04d}_Y0500__img.png", seed)
            counts[clf["root"]][folder] = n
    e["adapter_args"]["expected_counts"] = counts
    return raw, e


def _run(raw: Path, entry: dict):
    st = Counter()
    recs = list(iter_dataset(entry, raw, raw.parent / "work", st, source="raw"))
    return recs, st


@pytest.mark.parametrize("entry_id", IDS)
def test_records_labels_groups_and_all_train(tmp_path, entry_id):
    raw, e = make_raw(tmp_path, entry_id)
    recs, st = _run(raw, e)
    n_classes = len(e["adapter_args"]["label_values"])
    assert len(recs) == 2 * n_classes * len(e["adapter_args"]["classifiers"]) and not st.get("invalid_records")
    assert {r["split"] for r in recs} == {"train"} and {r["official_split"] for r in recs} == {"train"}
    assert {r["labels"][0] for r in recs} == set(e["adapter_args"]["label_values"].values())
    cases = {f"{c['experiment']}_P{p}" for c in e["adapter_args"]["classifiers"] for p in c["positions"]}
    assert {r["group"] for r in recs} <= cases
    for r in recs:
        info = cc.parse_crop(Path(r["relpath"]).name)
        assert r["frame"] == info["frame"] and r["position"] == info["pos"] and r["size"] == [30, 28]
        assert r["group"].endswith(f"_P{info['pos']}") and r["object_crops"] == 1


def test_same_object_duplicates_and_conflicts(tmp_path):
    raw, e = make_raw(tmp_path, "cellcognition_golgi")       # sorted folders: ana, diffuse, golgi_twin, inter (X0280), ...
    s = raw / "GalT_10x_MD_exp835" / "samples"
    _crop(s / "inter" / "P0055_T00001_X0281_Y0501__img.png", 900)        # same object as inter T1 X0280 Y0500, same label
    _crop(s / "ana" / "P0055_T00002_X0281_Y0500__img.png", 901)          # same object as inter T2 X0280 Y0500, other label
    e["adapter_args"]["expected_counts"]["GalT_10x_MD_exp835"].update(inter=3, ana=3)
    recs, st = _run(raw, e)
    by = {Path(r["relpath"]).name: r for r in recs}
    assert st["same_object_links"] == 2 and st["conflicting_label_clusters"] == 1
    assert st["skip:same_object_duplicate"] == 1 and st["skip:conflicting_label_cluster"] == 2
    assert "P0055_T00001_X0280_Y0500__img.png" in by and "P0055_T00001_X0281_Y0501__img.png" not in by
    assert by["P0055_T00001_X0280_Y0500__img.png"]["object_crops"] == 2
    assert "P0055_T00002_X0280_Y0500__img.png" not in by and "P0055_T00002_X0281_Y0500__img.png" not in by
    assert len(recs) == 2 * 5 + 2 - 3


@pytest.mark.parametrize("damage", ["extra_folder", "loose_file", "other_position", "count", "missing_root", "mask"])
def test_layout_drift_raises(tmp_path, damage):
    raw, e = make_raw(tmp_path, "cellcognition_pcna")
    s = raw / "PCNA_10x_MD1_MO_exp090_shift" / "samples"
    if damage == "extra_folder":
        (s / "binuc").mkdir()
    elif damage == "loose_file":
        (s / "G1" / ".DS_Store").write_bytes(b"x")
    elif damage == "other_position":
        f = sorted((s / "G2").iterdir())[0]
        f.rename(f.with_name(f.name.replace("P0015", "P0016")))
    elif damage == "count":
        sorted((s / "M").iterdir())[0].unlink()
    elif damage == "mask":
        _crop(s / "G1" / "P0015_T00009_X0100_Y0100__msk.png", 5)
    else:
        (raw / "PCNA_10x_MD1_MO_exp090_shift").rename(raw / "PCNA")
    with pytest.raises(AdapterError):
        _run(raw, e)


def test_no_usable_split_reads_nothing(tmp_path):
    e = copy.deepcopy(ENTRIES["cellcognition_tubulin"])
    e["split"]["use"] = ["val"]
    recs, st = _run(tmp_path / "missing_raw", e)                  # the raw dir is never listed
    assert not recs and st["skipped_split:train"] == 1


# ---- registry entries and ledger -----------------------------------------------------------------------------------------
@pytest.mark.parametrize("entry_id", IDS)
def test_registry_entry(entry_id):
    e = ENTRIES[entry_id]
    a = e["adapter_args"]
    assert e["adapter"] == "custom" and e["source"]["download_group"] == "cellcognition_demo"
    assert e["split"]["use"] == ["train"] and e["split"]["group_key"] == "case_id" and a["holdout_frac"] == 0
    assert set(a["label_values"]) == set(a["label_values"].values()) == {lab["native"] for lab in e["labels"]}
    assert a["same_object_iou"] == 0.5 and not a["status"].startswith("PROPOSED")
    for clf in a["classifiers"]:
        assert a["expected_counts"][clf["root"]] == COUNTS[clf["root"]]
    vc = a["verified_counts"]
    assert vc["records"].get("holdout", 0) == 0 and sum(vc["records"].values()) == sum(sum(v.values()) for k, v in vc.items()
                                                                                       if k not in ("records", "groups"))
    lic = e["license"]
    assert lic["tier"] == "C" and "Daniel Gerlich" in lic["permission"] and lic["commercial_ok"] is False
    assert "channel_check" in a and CHANNEL[entry_id].upper() in a["channel_check"].upper()


@pytest.mark.parametrize("entry_id", IDS)
def test_ledger_row_is_approved(entry_id):
    row = load_ledger()[entry_id]
    assert row["status"] == "approved" and row["approved_by"] == "Vijayavallabh" and row["approved_date"] == "2026-11-28"
    assert "written permission is recorded in license.permission" in row["notes"]
    assert_dataset_approved(entry_id)


# ---- real data (skipped when the release or its caches are not on disk) ------------------------------------------------
SPLIT_WORD = re.compile(r"test|valid|(^|[/_ -])val([/_ .-]|$)", re.I)


@pytest.mark.skipif(not all((REAL / root / "samples").is_dir() for root in COUNTS), reason="CellCognition crops not on disk")
def test_real_layout_and_counts():
    for root, counts in COUNTS.items():
        got = {d.name: len(list(d.iterdir())) for d in (REAL / root / "samples").iterdir()}
        assert got == counts, root
    assert not list(REAL.rglob("*__msk.png")) and not list(REAL.rglob("__MACOSX"))
    names = [p.relative_to(REAL).as_posix() for p in REAL.rglob("*") if p.is_file()
             and p.relative_to(REAL).parts[0] not in ("_downloads", "_derived")]
    assert not [n for n in names if SPLIT_WORD.search(n)]


def _ncc_best(tpl: np.ndarray, img: np.ndarray) -> float:
    from scipy.signal import fftconvolve
    t = tpl - tpl.mean()
    num = fftconvolve(img, t[::-1, ::-1], mode="valid")
    ones = np.ones_like(t)
    s1, s2 = fftconvolve(img, ones, mode="valid"), fftconvolve(img * img, ones, mode="valid")
    return float((num / (np.sqrt((t * t).sum()) * np.sqrt(np.maximum(s2 - s1 * s1 / t.size, 1e-6)))).max())


@pytest.mark.skipif(not all((REAL / f.split("/")[0]).is_dir() for f in FRAMES.values()), reason="raw frames not on disk")
@pytest.mark.parametrize("entry_id", IDS)
def test_real_channel_check(entry_id):
    """Every sampled crop is an exact copy (NCC > 0.999) of the expected channel at its frame and position, and the other
    channel matches clearly worse: the image shows the marker its label space describes."""
    a = ENTRIES[entry_id]["adapter_args"]
    rng = random.Random(1)
    for clf in a["classifiers"]:
        crops = []
        for p in sorted((REAL / clf["root"] / "samples").glob("*/*__img.png")):
            info = cc.parse_crop(p.name)
            w, h = Image.open(p).size
            if w // 2 + 8 <= info["x"] <= 1392 - w // 2 - 8 and h // 2 + 8 <= info["y"] <= 1040 - h // 2 - 8:
                crops.append(p)                                   # boxes inside the 1392 x 1040 frame (edge crops are padded)
        for p in rng.sample(crops, 8):
            info = cc.parse_crop(p.name)
            crop = np.asarray(Image.open(p).convert("L"), dtype=np.float64)
            h, w = crop.shape
            score = {}
            for ch in ("gfp", "rfp"):
                f = REAL / FRAMES[clf["experiment"]].format(pos=info["pos"], t=info["frame"], ch=ch)
                img = np.asarray(Image.open(f), dtype=np.float64)
                y0, x0 = max(0, info["y"] - h // 2 - 8), max(0, info["x"] - w // 2 - 8)
                score[ch] = _ncc_best(crop, img[y0:y0 + h + 16, x0:x0 + w + 16])
            other = "rfp" if CHANNEL[entry_id] == "gfp" else "gfp"
            assert score[CHANNEL[entry_id]] > 0.997 and score[other] < score[CHANNEL[entry_id]] - 0.02, (p.name, score)


@pytest.mark.parametrize("entry_id", IDS)
def test_real_cache_matches_verified_counts(entry_id):
    path = compact_root() / entry_id / "records.jsonl"
    if not path.is_file():
        pytest.skip("cache not built")
    recs = [json.loads(x) for x in path.read_text().splitlines()]
    vc = ENTRIES[entry_id]["adapter_args"]["verified_counts"]
    per = defaultdict(Counter)
    groups = defaultdict(set)
    for r in recs:
        per[r["labels"][0]][r["split"]] += 1
        groups[r["split"]].add(r["group"])
        assert r["official_split"] == "train" and r["split"] == "train"
    assert {k: dict(v) for k, v in per.items()} == {k: v for k, v in vc.items() if k not in ("records", "groups")}
    assert {k: len(v) for k, v in groups.items()} == vc["groups"]
