"""Bass et al. two-photon axonal boutons (bass_2p_boutons): registry entry, ledger row and member rules (checked on the real
member names of Data.zip's central directory), and the adapter on a synthetic release: multi-page 16-bit stacks projected to
8 bit, boxes from filled and outlined label rectangles, an image with overlapping boxes kept box-grounded only, the
official-test guards and the layout checks. On the build host: the extracted training members (until the raw release) and
the compact cache against adapter_args.verified_counts (numbers only)."""
import copy
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, compact_config_hash, compact_root, iter_dataset, raw_available
from data_engine.adapters.custom import bass_2p_boutons as m
from data_engine.download import _excluded, _extract_cfg, _wanted, download_dataset, raw_dir
from data_engine.registry.ledger import DATASETS, load_ledger, terms_hash
from data_engine.registry.validate import validate_entry
from package.model_card import split_phrase

ENTRY = yaml.safe_load((DATASETS / "bass_2p_boutons.yaml").read_text())
TRAIN, TEST = range(21, 101), range(1, 21)
REAL_MEMBERS = ([f"Data/Training data/Image{n}.tif" for n in TRAIN] + [f"Data/Training data labels/Image{n}-labels.png"
                                                                       for n in TRAIN]
                + [f"Data/Test data/Image{n}.tif" for n in TEST] + [f"Data/Test data labels/Image{n}-labels.png" for n in TEST])


# ---- registry, ledger, fetch_config --------------------------------------------------------------------------------------
def test_registry_entry():
    assert validate_entry(ENTRY, "bass_2p_boutons") == []
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "bass_2p_boutons"
    assert ENTRY["split"]["use"] == ["train"] and ENTRY["split"]["group_key"] == "image"
    assert "Image1-Image20" in ENTRY["split"]["official"]["test"] and "Image21-Image100" in ENTRY["split"]["official"]["train"]
    lic = ENTRY["license"]
    assert lic["tier"] == "A" and lic["terms"].startswith("CC BY 4.0") and lic["permission"] is None
    assert lic["url"] == "https://creativecommons.org/licenses/by/4.0/" and "BY-SA" not in lic["evidence"]
    flat = " ".join(lic["needs_human"].split())
    assert lic["needs_human"].startswith("(0) STAMPED by the user on 2026-12-03") and "'bass_2p_boutons - " in flat
    assert "docs/ledger_decisions/2026-12-03k.json" in flat
    assert ENTRY["mmbu_source_risk"] == "possible_source"
    (ref,) = ENTRY["source"]["download"]
    assert (ref["method"], ref["filename"], ref["bytes"], ref["md5"], ref["sha256"]) == (
        "manual", "Data.zip", 584872065, "e15ab6244a85e8ebf744fb38c5906a51",
        "325d02babcac4eefd74949f63896b9749b027a304acdcc84fa298244d370bd55")
    assert ref["ref"] == "https://zenodo.org/records/215600/files/Data.zip?download=1"
    assert [lab["native"] for lab in ENTRY["labels"]] == ["bouton"]
    assert {t["type"] for t in ENTRY["tasks"]} == {"grounded_box", "detection"}
    a = ENTRY["adapter_args"]
    assert (a["root"], a["image_numbers"], a["expected_images"], a["image_size"]) == ("Data", [21, 100], 80, [512, 512])
    assert a["projection"] == "mean" and a["label_native"] == "bouton" and a["holdout_frac"] == 0
    assert set(a["never_open"]) == {"Test data", "Test data labels"}
    assert split_phrase(ENTRY) == "official training split; no holdout"
    assert ENTRY["metadata"]["submodality"] == "multiphoton" and ENTRY["metadata"]["medical_domain"] == ["neurology"]
    assert a["status"].startswith("BUILT 2026-12-04") and a["cross_entry_check"].startswith("done 2026-12-04")
    assert a["verified_counts"]["records"] == {"train": 80} and a["verified_counts"]["boxes"] == {"train": 477}
    assert "training_hold" not in ENTRY


def test_ledger_row_pending_or_human_stamped():
    row = load_ledger()["bass_2p_boutons"]
    assert row["terms_hash"] == terms_hash(ENTRY) and row["tier"] == "A" and row["status"] in ("pending", "approved")
    assert bool(row["approved_by"]) == bool(row["approved_date"]) == (row["status"] == "approved")


def test_server_never_fetches_it(tmp_path):
    log = download_dataset("bass_2p_boutons", raw_root=tmp_path, dry_run=True)
    assert not log.get("files") and log["human_actions"] and not any(tmp_path.rglob("*.zip"))


def test_member_rules_keep_the_training_members_and_skip_the_test_set():
    cfg = _extract_cfg("bass_2p_boutons")
    assert cfg["manual_reviewed"] is True and not cfg.get("include_from")
    keep = [n for n in REAL_MEMBERS if _wanted(n, False, cfg["exclude"], None)]
    assert len(keep) == 160 and all("/Training data" in n for n in keep)
    assert len(REAL_MEMBERS) - len(keep) == 40
    for name in ("Data/Test data/", "Data/Test data labels/", "__MACOSX/Data/._x", "Data/.DS_Store",
                 "Data/Training data/._Image21.tif", "Data/Training data/Thumbs.db"):
        assert _excluded(name, cfg["exclude"]), name
    assert not _excluded("Data.zip", cfg["exclude"])                        # the archive itself is the ref


# ---- synthetic release -----------------------------------------------------------------------------------------------------
NUMS = [21, 22, 23]
SIZE = [32, 32]


def _stack(n: int, pages: int = 4) -> list[Image.Image]:
    rng = np.random.default_rng(n)
    return [Image.fromarray(rng.integers(100, 4000, (SIZE[1], SIZE[0]), dtype=np.uint16)) for _ in range(pages)]


def _label(kind: str, fg: int = 255) -> Image.Image:
    a = np.zeros((SIZE[1], SIZE[0]), np.uint8)
    if kind in ("filled", "mixed", "overlap"):
        a[4:10, 3:8] = fg                      # filled 5 x 6 box at x=3, y=4
    if kind in ("outline", "mixed"):
        a[15:25, 15:27] = fg                   # 12 x 10 outlined box at x=15, y=15
        a[16:24, 16:26] = 0
    if kind == "overlap":
        a[20:28, 20:28] = fg                   # two filled boxes drawn over each other: not a rectangle
        a[24:31, 24:31] = fg
    if kind == "speck":
        a[4:10, 3:8] = fg
        a[30, 30] = fg
    return Image.fromarray(a)


def make_raw(tmp: Path, labels=None, pages: int = 4) -> Path:
    raw = tmp / "raw"
    img_dir, lab_dir = raw / "Data" / m.IMAGE_DIR, raw / "Data" / m.LABEL_DIR
    img_dir.mkdir(parents=True)
    lab_dir.mkdir(parents=True)
    labels = labels or {21: "filled", 22: "mixed", 23: "overlap"}
    for n in NUMS:
        st = _stack(n, pages)
        st[0].save(img_dir / f"Image{n}.tif", save_all=True, append_images=st[1:])
        _label(labels[n]).save(lab_dir / f"Image{n}-labels.png")
    (raw / "_downloads").mkdir()
    (raw / "download_log.jsonl").write_text("{}\n")
    return raw


def entry(**args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"image_numbers": [NUMS[0], NUMS[-1]], "expected_images": len(NUMS), "image_size": SIZE,
                              "pages": [2, 8], **args})
    return e


def run(raw: Path, **args):
    stats = Counter()
    return list(iter_dataset(entry(**args), raw, raw.parent / "work", stats, source="raw")), stats


def test_records_boxes_and_projection(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = run(raw)
    by = {r["relpath"]: r for r in recs}
    assert sorted(by) == [f"Data/Training data/Image{n}.tif" for n in NUMS]
    r21, r22, r23 = (by[f"Data/Training data/Image{n}.tif"] for n in NUMS)
    assert r21["boxes"] == [[3.0, 4.0, 5.0, 6.0]] and r21["detection_ok"] and r21["count"] == 1
    assert r22["boxes"] == [[15.0, 15.0, 12.0, 10.0], [3.0, 4.0, 5.0, 6.0]] and r22["count"] == 2   # largest first
    assert r23["boxes"] == [[3.0, 4.0, 5.0, 6.0]] and r23["detection_ok"] is False and r23["count"] is None
    assert all(r["labels"] == ["bouton"] and r["box_labels"] == ["bouton"] * len(r["boxes"]) for r in recs)
    assert all(r["split"] == "train" and r["official_split"] == "train" for r in recs)        # holdout_frac 0
    assert {r["group"] for r in recs} == {f"Image{n}" for n in NUMS} and all(r["pages"] == 4 for r in recs)
    assert st["component:filled"] == 3 and st["component:outline_1px"] == 1 and st["component:irregular"] == 1
    assert st["images_with_irregular_component"] == 1 and st["pages:4"] == 3
    img = np.asarray(Image.open(r21["image"]))
    assert img.shape == (SIZE[1], SIZE[0]) and img.dtype == np.uint8 and img.max() == 255 and img.min() == 0


def test_mean_projection_is_the_page_mean(tmp_path):
    raw = make_raw(tmp_path)
    st = np.stack([np.asarray(p).astype(np.float32) for p in _stack(21)])
    want = m.project(st, "mean", 0.5, 99.8)
    recs, _ = run(raw)
    got = np.asarray(Image.open(next(r for r in recs if r["group"] == "Image21")["image"]))
    assert np.array_equal(got, want)
    assert not np.array_equal(m.project(st, "max", 0.5, 99.8), want)


def test_specks_are_counted_not_boxed(tmp_path):
    raw = make_raw(tmp_path, labels={21: "speck", 22: "filled", 23: "filled"})
    recs, st = run(raw)
    assert st["component:speck"] == 1 and all(len(r["boxes"]) == 1 and r["detection_ok"] for r in recs)


@pytest.mark.parametrize("problem", ["test_dir", "test_dir_downloads", "extra_file", "missing_label", "page_size",
                                     "page_count", "grey_label", "rgb_stack", "extra_folder", "rootfile"])
def test_layout_drift_raises(tmp_path, problem):
    raw = make_raw(tmp_path)
    over = {}
    data = raw / "Data"
    if problem == "test_dir":
        (data / "Test data").mkdir()
    elif problem == "test_dir_downloads":
        (raw / "_downloads" / "Test data").mkdir()
    elif problem == "extra_file":
        (data / m.IMAGE_DIR / "Image24.tif").write_bytes(b"x")
    elif problem == "missing_label":
        (data / m.LABEL_DIR / "Image22-labels.png").unlink()
    elif problem == "page_size":
        over = {"image_size": [SIZE[0] + 1, SIZE[1]]}
    elif problem == "page_count":
        over = {"pages": [5, 8]}
    elif problem == "grey_label":
        Image.fromarray(np.full((SIZE[1], SIZE[0]), 7, np.uint8)).save(data / m.LABEL_DIR / "Image21-labels.png")
    elif problem == "rgb_stack":
        Image.fromarray(np.zeros((SIZE[1], SIZE[0], 3), np.uint8)).save(data / m.IMAGE_DIR / "Image21.tif")
    elif problem == "extra_folder":
        (data / "Readme").mkdir()
    else:
        (raw / "notes.txt").write_text("x")
    with pytest.raises(AdapterError):
        run(raw, **over)


def test_no_usable_split_reads_nothing(tmp_path, monkeypatch):
    raw = make_raw(tmp_path)
    e = entry()
    e["split"]["use"] = ["val"]
    monkeypatch.setattr(m, "check_layout", lambda *a, **k: pytest.fail("the layout was read"))
    assert list(iter_dataset(e, raw, tmp_path / "work", Counter(), source="raw")) == []


REAL = raw_dir(ENTRY)


@pytest.mark.skipif(not raw_available(REAL) or not (REAL / "Data" / m.IMAGE_DIR).is_dir(), reason="Bass raw not on disk")
def test_real_layout():
    a = ENTRY["adapter_args"]
    base = m.check_layout(REAL, a["root"], list(range(a["image_numbers"][0], a["image_numbers"][1] + 1)), a["never_open"])
    assert len(list((base / m.IMAGE_DIR).glob("*.tif"))) == 80


# ---- the compact cache of the build (numbers only; no image is shown) -------------------------------------------------
CACHE = compact_root() / "bass_2p_boutons"


@pytest.mark.skipif(not (CACHE / "records.jsonl").is_file(), reason="bass_2p_boutons cache not built")
def test_real_cache_matches_verified_counts():
    vc = ENTRY["adapter_args"]["verified_counts"]
    recs = [json.loads(x) for x in (CACHE / "records.jsonl").read_text().splitlines()]
    man = json.loads((CACHE / "manifest.json").read_text())
    assert man["config_hash"] == compact_config_hash(ENTRY) and man["n_errors"] == 0 and man["verified"]["ok"] is True
    assert dict(Counter(r["split"] for r in recs)) == vc["records"] == vc["bouton"]
    assert len({r["group"] for r in recs}) == vc["groups"]["train"] == 80
    assert {r["relpath"] for r in recs} == {f"Data/Training data/Image{n}.tif" for n in TRAIN}   # never a test stack
    assert {"train": sum(len(r["boxes"]) for r in recs)} == vc["boxes"]
    assert {"train": sum(bool(r["detection_ok"]) for r in recs)} == vc["detection_ok"]
    assert all(r["count"] == len(r["boxes"]) for r in recs if r["detection_ok"])
    assert all(r["count"] is None for r in recs if not r["detection_ok"])
    pages = [r["pages"] for r in recs]
    assert [min(pages), max(pages)] == vc["pages"] and all(r["size"] == [512, 512] for r in recs)
