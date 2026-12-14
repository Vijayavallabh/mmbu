"""Plasmodium / Trypanosoma / Babesia thin smears (ptb_thin_smear_parasites): registry entry, ledger row, the manual-drop
member rules (reviewed 2026-12-14: only images/train, labels/train and classes.txt are extracted; validation, test, the
zoomed test copy, the image list and model files never are) and the generic yolo configuration of the intake on a
synthetic release laid out like the real one (Plasmodium-v1/{images,labels}/<partition>/<smear uuid>/<image uuid>):
only the training folder gives records, validation and test files are never opened, classes.txt's order maps the class
indices, the smear folder is the group. With the extracted release on disk: its intake facts and the adapter's counts;
with the compact cache built: the cache against adapter_args.verified_counts (numbers only: no image is opened for
viewing)."""
import copy
import json
import tempfile
from collections import Counter
from pathlib import Path

import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, compact_config_hash, compact_root, iter_dataset
from data_engine.download import _excluded, _extract_cfg, _wanted, download_dataset
from data_engine.registry.ledger import DATASETS, load_ledger, terms_hash
from data_engine.registry.validate import validate_entry
from package.model_card import split_phrase

EID = "ptb_thin_smear_parasites"
ENTRY = yaml.safe_load((DATASETS / f"{EID}.yaml").read_text())
# the release's Plasmodium-v1/classes.txt in line order (= YOLO class index), read at intake 2026-12-14
RELEASE_NAMES = ["WBC", "RBC", "Platelets", "P. falciparum", "P. ovale", "P. malariae", "P. vivax", "Babesia",
                 "Trypanosoma brucei"]
# the paper's category names (the provisional natives of 2026-12-04), the targets, in the release's class order
TARGETS = ["white blood cells", "red blood cells", "platelets", "P. falciparum", "P. ovale", "P. malariae", "P. vivax",
           "Babesia divergens", "Trypanosoma brucei"]
REAL = Path("/home/prachh/work/mmbu/raw/ptb_rtdetr")
TOP = "Plasmodium-v1"
CACHE = compact_root() / EID
SMEAR_A, SMEAR_B = "0a1b2c3d-0000-4000-8000-00000000000a", "0a1b2c3d-0000-4000-8000-00000000000b"
SMEAR_V, SMEAR_T = "0a1b2c3d-0000-4000-8000-00000000000c", "0a1b2c3d-0000-4000-8000-00000000000d"


def test_registry_entry():
    assert validate_entry(ENTRY, EID) == []
    assert ENTRY["adapter"] == "yolo" and ENTRY["source"]["download_group"] == "ptb_rtdetr"
    assert ENTRY["split"]["use"] == ["train"] and ENTRY["split"]["group_key"] == "smear_id"
    a = ENTRY["adapter_args"]
    assert a["holdout_frac"] == 0.08 and a["images_root"] == f"{TOP}/images" and a["split_from"] == "dir"
    assert a["split_map"] == {"test-zoom": "test"} and a["split_default"] == "unknown"
    assert a["group_from"].startswith(f"re:^{TOP}/images/[^/]+/(?P<g>") and a["status"].startswith("BUILT 2026-12-14")
    lic = ENTRY["license"]
    assert lic["tier"] == "A" and lic["terms"].startswith("CC BY 4.0") and lic["permission"] is None
    assert lic["needs_human"].startswith("(0) LEDGER STAMP PENDING") and "'ptb_thin_smear_parasites - " in lic["needs_human"]
    (ref,) = ENTRY["source"]["download"]
    assert ref["method"] == "manual" and ref["ref"] == "https://zenodo.org/records/8358829"
    # natives: the release's class names in classes.txt order; the adapter's names list is the same list
    assert [lab["native"] for lab in ENTRY["labels"]] == RELEASE_NAMES == a["names"]
    # targets: the paper's category names (the fix of 2026-12-05 made the provisional natives the targets; kept)
    assert [lab["target"] for lab in ENTRY["labels"]] == TARGETS
    syn = {lab["native"]: set(lab["synonyms"]) for lab in ENTRY["labels"]}
    assert "WBC" in syn["WBC"] and "RBC" in syn["RBC"] and "Babesia" in syn["Babesia"]
    assert {"white blood cell", "red blood cell", "platelet"} <= {s for lab in ENTRY["labels"] for s in lab["synonyms"]}
    assert split_phrase(ENTRY) == "official training split; holdout by smear"


def test_ledger_row_pending_or_human_stamped():
    row = load_ledger()[EID]
    assert row["terms_hash"] == terms_hash(ENTRY) == "4e467f5f673d" and row["tier"] == "A"
    assert row["status"] in ("pending", "approved")
    assert bool(row["approved_by"]) == bool(row["approved_date"]) == (row["status"] == "approved")


def test_server_never_fetches_it(tmp_path):
    log = download_dataset(EID, raw_root=tmp_path, dry_run=True)
    assert not log.get("files") and not any(tmp_path.rglob("*.zip"))


def test_member_rules_keep_only_the_training_members():
    """The member review of 2026-12-14 (fetch_config ptb_rtdetr): the release's validation, test and test-zoom folders,
    image_list.xlsx and any model file are never extracted; the training folders and classes.txt are."""
    cfg = _extract_cfg("ptb_rtdetr")
    assert cfg["manual_reviewed"] is True
    ex = cfg["exclude"]
    u = SMEAR_A + "/" + SMEAR_B
    for name in (f"{TOP}/images/validation/{u}.jpg", f"{TOP}/labels/validation/{u}.txt", f"{TOP}/images/test/{u}.jpg",
                 f"{TOP}/labels/test/{u}.txt", f"{TOP}/images/test-zoom/{u}.jpg", f"{TOP}/labels/test-zoom/{u}.txt",
                 f"{TOP}/image_list.xlsx", "dataset/test/images/a.jpg", "Test/labels/a.txt", "TEST.zip", "weights/best.pt",
                 "rtdetr.pth", "model.onnx", "__MACOSX/x", "a/.DS_Store", "dataset/val/images/b.jpg", "valid/labels/b.txt",
                 "data/validation/b.jpg", "Validation.zip", "models.zip"):
        assert _excluded(name, ex), name
    for d in ("validation", "test", "test-zoom"):                    # folder entries too: nothing below them is written
        assert not _wanted(f"{TOP}/images/{d}/", True, ex, None) and not _wanted(f"{TOP}/labels/{d}/", True, ex, None)
    for name in (f"{TOP}/images/train/{u}.jpg", f"{TOP}/labels/train/{u}.txt", f"{TOP}/classes.txt"):
        assert not _excluded(name, ex), name


def test_split_zip_declares_the_record_parts():
    """The record's archive is five byte-split volumes; fetch_config declares them with the record API's bytes and md5
    (the same table as the placement script), so --local checks every part and reads them as one zip."""
    from data_engine.download import split_zip_cfg
    from data_engine.fetch_lists.ptb_rtdetr_zenodo import NEVER, PARTS, RECORD_FILES
    split = split_zip_cfg(_extract_cfg("ptb_rtdetr"))
    assert split["archive"] == "Plasmodium-v1.zip" and split["names"] == sorted(PARTS)
    assert {p["name"]: (p["bytes"], p["md5"]) for p in split["parts"]} == PARTS
    assert set(RECORD_FILES) - set(PARTS) == set(NEVER) == {"models.zip"}


# ---- the adapter on a synthetic release laid out like the real one ---------------------------------------------------
def _img(path: Path, size=(160, 90)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (200, 150, 150)).save(path)


def make_raw(tmp: Path) -> Path:
    raw = tmp / "raw"
    (raw / TOP).mkdir(parents=True)
    (raw / TOP / "classes.txt").write_bytes("\r\n".join(RELEASE_NAMES).encode() + b"\r\n")
    files = [("train", SMEAR_A, "11111111-0000-4000-8000-000000000001", "1 0.5 0.5 0.1 0.1\n3 0.2 0.2 0.1 0.1\n"
                                                                         "7 0.7 0.7 0.05 0.05\n8 0.3 0.6 0.2 0.3\n"),
             ("train", SMEAR_A, "11111111-0000-4000-8000-000000000002", "0 0.5 0.5 0.2 0.2\n2 0.1 0.1 0.04 0.04\n"),
             ("train", SMEAR_B, "11111111-0000-4000-8000-000000000003", ""),          # no box: skipped
             ("validation", SMEAR_V, "11111111-0000-4000-8000-000000000004", "1 0.5 0.5 0.1 0.1\n"),
             ("test", SMEAR_T, "11111111-0000-4000-8000-000000000005", "1 0.5 0.5 0.1 0.1\n"),
             ("test-zoom", SMEAR_T, "11111111-0000-4000-8000-000000000005", "1 0.5 0.5 0.1 0.1\n")]
    for part, smear, stem, lines in files:
        _img(raw / TOP / "images" / part / smear / f"{stem}.jpg")
        lab = raw / TOP / "labels" / part / smear / f"{stem}.txt"
        lab.parent.mkdir(parents=True, exist_ok=True)
        lab.write_text(lines)
    return raw


def test_yolo_config_reads_only_training_files(tmp_path, monkeypatch):
    raw = make_raw(tmp_path)
    opened = []
    real_read, real_open = Path.read_text, Image.open

    def spy(self, *a, **k):
        opened.append(self.as_posix())
        return real_read(self, *a, **k)

    def spy_open(fp, *a, **k):
        opened.append(str(fp))
        return real_open(fp, *a, **k)
    monkeypatch.setattr(Path, "read_text", spy)
    monkeypatch.setattr(Image, "open", spy_open)
    stats = Counter()
    recs = list(iter_dataset(copy.deepcopy(ENTRY), raw, tmp_path / "work", stats, source="raw"))
    assert sorted(Path(r["relpath"]).name for r in recs) == ["11111111-0000-4000-8000-000000000001.jpg",
                                                            "11111111-0000-4000-8000-000000000002.jpg"]
    r1 = [r for r in recs if r["relpath"].endswith("01.jpg")][0]
    assert r1["box_labels"] == ["RBC", "P. falciparum", "Babesia", "Trypanosoma brucei"]   # classes.txt order
    assert r1["boxes"][0] == pytest.approx([72.0, 40.5, 16.0, 9.0]) and r1["size"] == [160, 90]
    assert {r["group"] for r in recs} == {SMEAR_A} and {r["official_split"] for r in recs} == {"train"}
    assert [r for r in recs if r["relpath"].endswith("02.jpg")][0]["box_labels"] == ["WBC", "Platelets"]
    assert not [p for p in opened if "/validation/" in p or "/test/" in p or "/test-zoom/" in p]
    assert stats["skipped_split:val"] == 1 and stats["skipped_split:test"] == 2 and stats["skip:no_annotations"] == 1


def test_an_image_outside_a_smear_folder_stops_the_adapter(tmp_path):
    raw = make_raw(tmp_path)
    _img(raw / TOP / "images" / "train" / "loose.jpg")
    (raw / TOP / "labels" / "train" / "loose.txt").write_text("1 0.5 0.5 0.1 0.1\n")
    with pytest.raises(AdapterError, match="group regex"):
        list(iter_dataset(copy.deepcopy(ENTRY), raw, tmp_path / "work", Counter(), source="raw"))


# ---- the extracted release (numbers only; no image is shown) ----------------------------------------------------------
needs_raw = pytest.mark.skipif(not (REAL / TOP / "images" / "train").is_dir(), reason="PTB raw not on disk")


@needs_raw
def test_real_intake_facts():
    """What the member review and the intake of 2026-12-14 found (fetch_config ptb_rtdetr, adapter_args.status)."""
    assert (REAL / TOP / "classes.txt").read_bytes().decode().split("\r\n") == RELEASE_NAMES + [""]
    assert sorted(p.name for p in (REAL / TOP).iterdir()) == ["classes.txt", "images", "labels"]
    for kind in ("images", "labels"):
        assert [p.name for p in (REAL / TOP / kind).iterdir()] == ["train"]          # no other partition on disk
        assert sum(1 for _ in (REAL / TOP / kind / "train").iterdir()) == 403
    lines = [x.split("\t") for x in (REAL / "_downloads" / "Plasmodium-v1.zip.members.txt").read_text().splitlines()
             if x and not x.startswith("#")]
    assert len(lines) == 67474
    keep = [n for k, _, n in lines if k == "keep"]
    assert len(keep) == 41661 and sorted({n.split("/")[2] if n.count("/") == 4 else n for n in keep}) == [
        f"{TOP}/classes.txt", "train"]
    part = Counter(n.split("/")[2] for k, _, n in lines if n.count("/") == 4 and k == "skip")
    assert part == {"validation": 7780, "test": 9016, "test-zoom": 9016}
    assert [n for k, _, n in lines if n.count("/") != 4] == [f"{TOP}/classes.txt", f"{TOP}/image_list.xlsx"]


@needs_raw
def test_real_layout_matches_verified_counts():
    vc = ENTRY["adapter_args"]["verified_counts"]
    stats = Counter()
    with tempfile.TemporaryDirectory(dir=compact_root(), prefix=".test_ptb_") as work:     # on /home, removed after
        recs = list(iter_dataset(ENTRY, REAL, Path(work), stats, source="raw"))
    assert not stats["invalid_records"] and stats["skip:no_annotations"] == vc["skipped"]["no_annotations"] == 306
    assert {r["official_split"] for r in recs} == {"train"}
    assert dict(Counter(r["split"] for r in recs)) == vc["records"]
    side = {}
    for r in recs:
        assert side.setdefault(r["group"], r["split"]) == r["split"]                   # every image of a smear on one side
    assert dict(Counter(side.values())) == vc["groups"]
    for n in RELEASE_NAMES:
        boxes = Counter()
        for r in recs:
            boxes[r["split"]] += r["box_labels"].count(n)
        assert {k: v for k, v in boxes.items() if v} == {k: v for k, v in vc["boxes"][n].items() if v}, n


# ---- the compact cache of the build (numbers only) -------------------------------------------------------------------
@pytest.mark.skipif(not (CACHE / "records.jsonl").is_file(), reason="ptb cache not built")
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
    for n in RELEASE_NAMES:
        assert per(lambda r: n in r["labels"]) == vc["records_with"][n], n
        boxes = Counter()
        for r in recs:
            boxes[r["split"]] += r["box_labels"].count(n)
        assert {k: v for k, v in boxes.items() if v} == {k: v for k, v in vc["boxes"][n].items() if v}, n
    assert {r["official_split"] for r in recs} == {"train"} and max(max(r["size"]) for r in recs) <= 1280
