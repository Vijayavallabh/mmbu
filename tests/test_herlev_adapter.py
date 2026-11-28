"""Herlev / DTU Pap smear database (herlev): the member-review rules on the archive's real member names (1,838 kept, the
redundant nested pictures zip skipped), the file-name helpers, the same-scale template links (a re-crop of one cell links,
another cell does not, the cache follows the md5s), and the adapter on a synthetic release (labels from the class
folders, groups over the shared file-name prefix and near-duplicate links, byte copies, a conflicting-label cluster dropped
and counted, the layout guards), plus the registry entry and its ledger approval. Real-data tests (skipped when the
extracted release, its link cache or its compact cache is not on disk) check the per-class counts, the links and that no
split-named member was ever written."""
import copy
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, compact_root, iter_dataset
from data_engine.adapters.custom import herlev as hv
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_ledger

ENTRY = yaml.safe_load((DATASETS / "herlev_pap_smear.yaml").read_text())
REAL = raw_dir(ENTRY)
ROOT = "smear2005/New database pictures"
CLASSES = ["carcinoma_in_situ", "light_dysplastic", "moderate_dysplastic", "normal_columnar", "normal_intermediate",
           "normal_superficiel", "severe_dysplastic"]
COUNTS = {"carcinoma_in_situ": 150, "light_dysplastic": 182, "moderate_dysplastic": 146, "normal_columnar": 98,
          "normal_intermediate": 70, "normal_superficiel": 74, "severe_dysplastic": 197}
NEAR_DUP = {"scale": 0.5, "template": 0.6, "max_area_ratio": 4.0, "min_ncc": 0.85, "max_residual": 4.5}


# ---- member review (fetch_config herlev.extract) ------------------------------------------------------------------------
REAL_NAMES = [   # verbatim member names from smear2005.zip.members.txt (2026-11-28)
    "smear2005/B22b_p_Jantzen.pdf", "smear2005/martin2003.pdf", "smear2005/norup2005.pdf",
    "smear2005/new_database_results.xls",
    "smear2005/New database pictures/carcinoma_in_situ/149143370-149143378-001.BMP",
    "smear2005/New database pictures/carcinoma_in_situ/149143370-149143378-001-d.bmp",
    "smear2005/New database pictures/normal_superficiel/153958345-153958392-001.BMP",
    "smear2005/New database pictures/normal_columnar/153956040-153956058-003-d.bmp",
    "smear2005/New database pictures/light_dysplastic/148494967-148494990-001.BMP",
]


def test_member_rules_keep_every_real_member_but_the_nested_copy():
    cfg = _extract_cfg("herlev")
    assert cfg["manual_reviewed"] is True
    excl = cfg["exclude"]
    assert not [n for n in REAL_NAMES if _excluded(n, excl)]
    assert _excluded("smear2005/New database pictures.zip", excl)          # an exact copy of the pictures folder
    for name in ("smear2005/test/x.BMP", "smear2005/Test/x.BMP", "smear2005/TEST.txt", "smear2005/val/x.BMP",
                 "smear2005/validation/x.BMP", "smear2005/Val/x", "smear2005/VAL/x", "val/x.BMP", "__MACOSX/x",
                 "smear2005/__MACOSX/x", "smear2005/.DS_Store", ".DS_Store"):
        assert _excluded(name, excl), name
    assert not _excluded("smear2005.zip", excl)


def test_name_helpers():
    assert hv.prefix_of("149143370-149143378-001.BMP") == "149143370"
    assert hv.frame_of("149143370-149143378-001.BMP") == "149143370-149143378"
    for bad in ("149143370-149143378-001-d.bmp", "149143370-149143378-001.bmp", "x.BMP", "14914337-149143378-001.BMP"):
        with pytest.raises(AdapterError):
            hv.prefix_of(bad)


# ---- same-scale template links ---------------------------------------------------------------------------------------
def _field(seed: int, h: int = 240, w: int = 300) -> np.ndarray:
    """A smooth random RGB scene (distinct structure per seed), standing in for a microscope field."""
    small = np.random.default_rng(seed).integers(0, 256, (10, 12, 3), dtype=np.uint8)
    return np.asarray(Image.fromarray(small).resize((w, h), Image.BICUBIC)).copy()


def _save_bmp(path: Path, a: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(path, format="BMP")


def test_settings_validation():
    assert hv._settings(None) == NEAR_DUP
    with pytest.raises(ValueError):
        hv._settings({"template": 1.5})
    with pytest.raises(ValueError):
        hv._settings({"max_area_ratio": 0.5})


def test_crop_links_join_a_recrop_only_and_follow_the_md5s(tmp_path):
    f1, f2 = _field(1), _field(2)
    _save_bmp(tmp_path / "a.BMP", f1[40:120, 60:150])            # one cell, cropped twice from the same field ...
    _save_bmp(tmp_path / "b.BMP", f1[48:132, 52:146])            # ... with another window (shifted, slightly larger)
    _save_bmp(tmp_path / "c.BMP", f2[40:120, 60:150])            # another field, same window
    paths = {p.name: p for p in sorted(tmp_path.glob("*.BMP"))}
    md5s = {k: hv._md5(p) for k, p in paths.items()}
    cache = tmp_path / "_derived" / "pairs.json"
    pairs = hv.crop_links(paths, md5s, NEAR_DUP, cache)
    assert [(x, y) for x, y, _, _ in pairs] == [("a.BMP", "b.BMP")]
    assert pairs[0][2] >= 0.95 and pairs[0][3] <= 2.0
    c = json.loads(cache.read_text())
    assert c["images"] == [[k, md5s[k]] for k in sorted(paths)] and c["settings"]["min_ncc"] == 0.85
    _save_bmp(tmp_path / "b.BMP", _field(3)[48:132, 52:146])     # b replaced: its md5 changes, so the cache is rebuilt
    md5s["b.BMP"] = hv._md5(paths["b.BMP"])
    assert hv.crop_links(paths, md5s, NEAR_DUP, cache) == []


def test_match_pair_returns_none_when_the_template_does_not_fit_or_is_flat():
    flat = np.full((20, 20), 7.0)
    small = (flat, np.stack([flat] * 3, -1))
    big = np.random.default_rng(0).random((30, 30))
    large = (big, np.stack([big] * 3, -1), hv._integral(big), hv._integral(big * big))
    assert hv.match_pair(small, large, 0.6) is None                # flat template
    tiny = np.random.default_rng(1).random((6, 6))
    tiny_l = (tiny, np.stack([tiny] * 3, -1), hv._integral(tiny), hv._integral(tiny * tiny))
    assert hv.match_pair((big, np.stack([big] * 3, -1)), tiny_l, 0.6) is None   # template larger than the image


# ---- adapter on a synthetic release ------------------------------------------------------------------------------------
N = 2                                                           # images per class in the synthetic release


def make_raw(tmp: Path) -> Path:
    raw = tmp / "raw"
    base = raw / ROOT
    seed = 10
    for k, c in enumerate(CLASSES):
        for i in range(1, N + 1):
            seed += 1
            stem = f"{200000000 + 1000 * k + 10 * i}-{200000005 + 1000 * k + 10 * i}-001"
            _save_bmp(base / c / f"{stem}.BMP", _field(seed)[40:120, 60:150])
            _save_bmp(base / c / f"{stem}-d.bmp", np.zeros((80, 90, 3), np.uint8))
    return raw


def _entry(**args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"expected_counts": {c: N for c in CLASSES}, **args})
    return e


def _run(raw: Path, entry: dict | None = None):
    st = Counter()
    recs = list(iter_dataset(entry or _entry(), raw, raw.parent / "work", st, source="raw"))
    return {Path(r["relpath"]).name: r for r in recs}, st


def _add(raw: Path, cls: str, stem: str, a: np.ndarray) -> None:
    _save_bmp(raw / ROOT / cls / f"{stem}.BMP", a)
    _save_bmp(raw / ROOT / cls / f"{stem}-d.bmp", np.zeros((8, 8, 3), np.uint8))


def test_records_labels_and_groups(tmp_path):
    raw = make_raw(tmp_path)
    col = sorted((raw / ROOT / "normal_columnar").glob("*.BMP"))[0]
    a = col.name.split("-")[0]
    _add(raw, "normal_columnar", f"{a}-{int(a) + 50}-002", _field(99)[0:80, 0:90])      # another cell, same prefix A
    src = np.asarray(Image.open(sorted((raw / ROOT / "severe_dysplastic").glob("*.BMP"))[0]))
    _add(raw, "severe_dysplastic", "300000000-300000010-001", src[4:76, 6:84].copy())  # a re-crop under another prefix
    counts = {c: N for c in CLASSES} | {"normal_columnar": N + 1, "severe_dysplastic": N + 1}
    by, st = _run(raw, _entry(expected_counts=counts))
    assert len(by) == 7 * N + 2 and st["conflicting_label_clusters"] == 0 and not st.get("invalid_records")
    assert {r["official_split"] for r in by.values()} == {"train"}
    assert {tuple(r["labels"]) for r in by.values()} == {(c,) for c in CLASSES}
    same_a = by[f"{a}-{int(a) + 50}-002.BMP"]
    assert same_a["group"] == by[col.name]["group"] == a and same_a["cluster_size"] == 2
    assert same_a["frame"] == f"{a}-{int(a) + 50}" and same_a["size"] == [90, 80]
    sev = sorted(n for n, r in by.items() if r["labels"] == ["severe_dysplastic"] and not n.startswith("3"))[0]
    assert by["300000000-300000010-001.BMP"]["group"] == by[sev]["group"] == sev.split("-")[0]   # smallest prefix names it
    assert st["near_dup_pairs"] == 1 and st["near_dup_cross_prefix_pairs"] == 1
    assert st["groups"] == len({r["group"] for r in by.values()}) == 7 * N
    assert (raw / "_derived" / "near_dup_pairs.json").exists()


def test_conflicting_label_cluster_is_dropped_and_counted(tmp_path):
    raw = make_raw(tmp_path)
    col = sorted((raw / ROOT / "normal_columnar").glob("*.BMP"))[0]
    src = np.asarray(Image.open(col))
    _add(raw, "severe_dysplastic", "300000000-300000010-001", src[2:78, 4:86].copy())   # the same cell filed as severe
    counts = {c: N for c in CLASSES} | {"severe_dysplastic": N + 1}
    by, st = _run(raw, _entry(expected_counts=counts))
    assert st["conflicting_label_clusters"] == 1 and st["skip:conflicting_label_cluster"] == 2
    assert col.name not in by and "300000000-300000010-001.BMP" not in by and len(by) == 7 * N - 1


def test_byte_copy_is_dropped_and_joins_the_group(tmp_path):
    raw = make_raw(tmp_path)
    inter = sorted((raw / ROOT / "normal_intermediate").glob("*.BMP"))[0]
    (raw / ROOT / "normal_intermediate" / "100000000-100000009-001.BMP").write_bytes(inter.read_bytes())
    (raw / ROOT / "normal_intermediate" / "100000000-100000009-001-d.bmp").write_bytes(b"BM")
    counts = {c: N for c in CLASSES} | {"normal_intermediate": N + 1}
    by, st = _run(raw, _entry(expected_counts=counts))
    assert st["skip:duplicate_image"] == 1 and "100000000-100000009-001.BMP" in by and inter.name not in by
    assert by["100000000-100000009-001.BMP"]["group"] == "100000000"


@pytest.mark.parametrize("damage", ["extra_folder", "loose_file", "missing_mask", "count", "missing_root", "bad_name"])
def test_layout_drift_raises(tmp_path, damage):
    raw = make_raw(tmp_path)
    base = raw / ROOT
    if damage == "extra_folder":
        (base / "test").mkdir()
    elif damage == "loose_file":
        (base / "normal_columnar" / "Thumbs.db").write_bytes(b"x")
    elif damage == "missing_mask":
        sorted((base / "light_dysplastic").glob("*-d.bmp"))[0].unlink()
    elif damage == "count":
        img = sorted((base / "moderate_dysplastic").glob("*.BMP"))[0]
        img.unlink()
        Path(str(img)[:-4] + "-d.bmp").unlink()
    elif damage == "bad_name":
        img = sorted((base / "carcinoma_in_situ").glob("*.BMP"))[0]
        img.rename(base / "carcinoma_in_situ" / "cell.BMP")
    else:
        (raw / "smear2005").rename(raw / "smear")
    with pytest.raises(AdapterError):
        _run(raw)


def test_no_usable_split_reads_nothing(tmp_path):
    e = _entry()
    e["split"]["use"] = ["val"]
    by, st = _run(tmp_path / "missing_raw", e)                     # the raw dir is never listed
    assert not by and st["skipped_split:train"] == 1


# ---- registry entry and ledger ------------------------------------------------------------------------------------------
def test_registry_entry():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "herlev"
    assert ENTRY["split"]["use"] == ["train"] and ENTRY["split"]["group_key"] == "near_duplicate_cluster"
    assert {lab["native"] for lab in ENTRY["labels"]} == set(a["label_values"].values()) == set(a["label_values"]) == set(CLASSES)
    assert a["expected_counts"] == COUNTS and sum(COUNTS.values()) == 917 and a["root"] == ROOT
    assert a["near_dup"] == NEAR_DUP and a["holdout_frac"] == 0.08 and not a["status"].startswith("PROPOSED")
    vc = a["verified_counts"]
    assert sum(vc["records"].values()) == sum(sum(vc[c].values()) for c in CLASSES)
    assert ENTRY["mmbu_source_risk"] == "possible_source" and "GMAI-MMBench" in ENTRY["license"]["needs_human"]
    lic = ENTRY["license"]
    assert lic["tier"] == "C" and lic["permission"] and "G. Dounias" in lic["permission"] and lic["commercial_ok"] is False
    ref = ENTRY["source"]["download"][0]
    assert ref["ref"] == "https://mde-lab.aegean.gr/images/stories/docs/smear2005.zip" and ref["bytes"] == 89310390
    assert ref["filename"] == "smear2005.zip"


def test_ledger_row_is_approved_on_the_user_instruction():
    row = load_ledger()["herlev_pap_smear"]
    assert row["status"] == "approved" and row["approved_by"] == "Vijayavallabh" and row["approved_date"] == "2026-11-28"
    assert "All the mails requesting permission were approved by them" in row["notes"]
    assert "written permission is recorded in license.permission" in row["notes"]
    assert_dataset_approved("herlev_pap_smear")


# ---- real data (skipped when the release or its caches are not on disk) ------------------------------------------------
SPLIT_WORD = re.compile(r"test|valid|(^|[/_ -])val([/_ .-]|$)|train|fold|hold", re.I)


@pytest.mark.skipif(not (REAL / ROOT).is_dir(), reason="Herlev release not extracted on disk")
def test_real_release_layout_and_counts():
    files = [p.relative_to(REAL).as_posix() for p in REAL.rglob("*") if p.is_file()
             and p.relative_to(REAL).parts[0] not in ("_downloads", "_derived", "download_log.jsonl")]
    assert len(files) == 1838 and not [f for f in files if SPLIT_WORD.search(f)]
    assert not (REAL / "smear2005" / "New database pictures.zip").exists()
    images = hv.list_images(REAL / ROOT, ENTRY["adapter_args"]["label_values"], COUNTS)
    assert dict(Counter(n for n, _ in images)) == COUNTS
    prefixes = {hv.prefix_of(p.name) for _, p in images}
    frames = {hv.frame_of(p.name) for _, p in images}
    assert len(prefixes) == 323 and len(frames) == 538
    by_frame = defaultdict(set)
    for n, p in images:
        by_frame[hv.frame_of(p.name)].add(n)
    assert all(len(v) == 1 for v in by_frame.values())               # no frame holds two classes


@pytest.mark.skipif(not (REAL / "_derived" / "near_dup_pairs.json").is_file(), reason="Herlev link cache not built")
def test_real_links():
    c = json.loads((REAL / "_derived" / "near_dup_pairs.json").read_text())
    assert {k: c["settings"][k] for k in NEAR_DUP} == NEAR_DUP and len(c["images"]) == 917
    vc = ENTRY["adapter_args"]["verified_counts"]
    pairs = c["pairs"]
    assert len(pairs) == vc["near_dup_pairs"]
    cross = [(x, y) for x, y, _, _ in pairs if hv.prefix_of(Path(x).name) != hv.prefix_of(Path(y).name)]
    assert sorted(cross) == [(f"{ROOT}/normal_columnar/153958154-153958248-003.BMP",
                              f"{ROOT}/normal_columnar/153958345-153958364-001.BMP")]
    assert all(Path(x).parent == Path(y).parent for x, y, _, _ in pairs)   # no link between classes
    assert all(p[2] >= 0.85 and p[3] <= 4.5 for p in pairs)


@pytest.mark.skipif(not (compact_root() / "herlev_pap_smear" / "records.jsonl").is_file(), reason="Herlev cache not built")
def test_real_cache_matches_verified_counts():
    recs = [json.loads(x) for x in (compact_root() / "herlev_pap_smear" / "records.jsonl").read_text().splitlines()]
    vc = ENTRY["adapter_args"]["verified_counts"]
    per = defaultdict(Counter)
    groups = defaultdict(set)
    for r in recs:
        per[r["labels"][0]][r["split"]] += 1
        groups[r["split"]].add(r["group"])
        assert r["official_split"] == "train" and not SPLIT_WORD.search(r["relpath"])
    assert {k: dict(v) for k, v in per.items()} == {c: vc[c] for c in CLASSES}
    assert {k: len(v) for k, v in groups.items()} == vc["groups"]
    assert not groups["train"] & groups["holdout"]
    assert dict(Counter(r["split"] for r in recs)) == vc["records"]
