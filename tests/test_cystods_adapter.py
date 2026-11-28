"""CystoDS (cystods_class, cystods_subclass, cystods_morphology): the label-table parser, the three label spaces, the
adapter on a synthetic partial release (rows without an image skipped, pid groups, a near-duplicate link across patients,
a conflicting-label cluster dropped and counted, byte copies, layout guards), the route change to the truncated manual
zip (registry refs, fetch_config, re-stamped ledger rows), and checks on the real files when they are on disk."""
import copy
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset, raw_available
from data_engine.adapters.custom import cystods as m
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_entries, load_ledger

IDS = ("cystods_class", "cystods_subclass", "cystods_morphology")
ENTRIES = {i: yaml.safe_load((DATASETS / f"{i}.yaml").read_text()) for i in IDS}
MISSING = Path(m.__file__).resolve().parents[2] / "fetch_lists" / "cystods_missing.json"


def _row(stem, pid, cls="Normal mucosa", sub="NA", sub2="NA", morph="NA", modality="WLC", visit="NA", lesion="NA"):
    return {"filename": stem, "pid": str(pid), "visit": visit, "lesion": lesion, "multifocal": "NA", "bca": "No",
            "class": cls, "subclass": sub, "subclass2": sub2, "stage": "NA", "morphology": morph, "modality": modality,
            "json": "0"}


def _table(rows) -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=m.COLUMNS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode()


# ---- parser and label spaces --------------------------------------------------------------------------------------------
def test_read_table_guards():
    rows = m.read_table(_table([_row("0a0bca2b", 16)]))
    assert rows[0]["filename"] == "0a0bca2b" and rows[0]["class"] == "Normal mucosa"
    for bad in ([_row("0A0BCA2B", 16)], [_row("0a0bca2", 16)], [_row("0a0bca2b", "x")], [_row("0a0bca2b", 1), _row("0a0bca2b", 2)]):
        with pytest.raises(AdapterError):
            m.read_table(_table(bad))
    with pytest.raises(AdapterError, match="header"):
        m.read_table(b"filename,pid\n0a0bca2b,16\n")


def test_label_spaces():
    a = {i: ENTRIES[i]["adapter_args"] for i in IDS}
    nat = {i: {lab["native"] for lab in ENTRIES[i]["labels"]} for i in IDS}
    mal = _row("00000001", 1, "Malignant", "LowGradePapillary", morph="Papillary")
    two = _row("00000002", 1, "Malignant", "LowGradePapillary", "HighGradePapillary", morph="Papillary")
    bed = _row("00000003", 1, "Anatomical landmarks", "ResectionBed", morph="Papillary")
    norm = _row("00000004", 1)
    assert m.label_of(mal, "class", a["cystods_class"], nat["cystods_class"]) == ("Malignant", None)
    assert m.label_of(norm, "subclass", a["cystods_subclass"], nat["cystods_subclass"]) == ("Normal mucosa", None)
    assert m.label_of(two, "subclass", a["cystods_subclass"], nat["cystods_subclass"]) == (None, "two_subclasses")
    assert m.label_of(two, "class", a["cystods_class"], nat["cystods_class"]) == ("Malignant", None)
    assert m.label_of(mal, "morphology", a["cystods_morphology"], nat["cystods_morphology"]) == ("Papillary", None)
    assert m.label_of(bed, "morphology", a["cystods_morphology"], nat["cystods_morphology"]) == (None, "morphology_on_other_class")
    assert m.label_of(norm, "morphology", a["cystods_morphology"], nat["cystods_morphology"]) == (None, "no_morphology")
    with pytest.raises(AdapterError, match="label_values"):                       # the dictionary's short forms do not occur
        m.label_of(_row("00000005", 1, "NormalMucosa"), "class", a["cystods_class"], nat["cystods_class"])
    with pytest.raises(AdapterError, match="subclass NA"):
        m.label_of(_row("00000006", 1, "Malignant"), "subclass", a["cystods_subclass"], nat["cystods_subclass"])
    with pytest.raises(AdapterError, match="subclass_class"):
        m.label_of(_row("00000007", 1, "Malignant", "AirBubble"), "subclass", a["cystods_subclass"], nat["cystods_subclass"])
    with pytest.raises(AdapterError, match="label_values"):
        m.label_of(_row("00000008", 1, "Malignant", "CIS", morph="Flat"), "morphology", a["cystods_morphology"],
                   nat["cystods_morphology"])


# ---- adapter on a synthetic partial release -------------------------------------------------------------------------------
def _frame(seed: int, w: int = 96, h: int = 72) -> np.ndarray:
    small = np.random.default_rng(seed).integers(0, 256, (6, 6, 3), dtype=np.uint8)
    a = np.asarray(Image.fromarray(small).resize((w, h), Image.BICUBIC)).copy()
    yy, xx = np.mgrid[0:h, 0:w]
    a[((yy - (h - 1) / 2) / (h / 2)) ** 2 + ((xx - (w - 1) / 2) / (w / 2)) ** 2 > 1] = 0
    return a


def _bright(a, delta=25):
    return np.clip(a.astype(int) + delta, 0, 255).astype(np.uint8)


ROWS = [_row("00000001", 16), _row("00000002", 16, "Malignant", "HighGradePapillary", morph="Papillary", visit="1", lesion="L1"),
        _row("00000003", 23, "Foreign bodies", "AirBubble"), _row("00000004", 23, modality="BLC"),
        _row("00000005", 96, "Malignant", "CIS", morph="Non-papillary"), _row("00000006", 96),
        _row("00000007", 159, "Non-malignant", "BenignNOS", morph="Papillary"), _row("0000000a", 159),
        _row("0000000b", 167), _row("0000000c", 168, "Malignant", "LowGradePapillary", "HighGradePapillary", morph="Papillary"),
        _row("0000000d", 500)]
NOT_ON_DISK = {"00000007", "0000000d"}


def make_raw(tmp: Path, rows=ROWS) -> tuple[Path, str]:
    raw = tmp / "raw"
    root = raw / "_fetch" / "osf"
    (root / "images").mkdir(parents=True)
    data = _table(rows)
    (root / "cystods.csv").write_bytes(data)
    for k, r in enumerate(rows):
        if r["filename"] not in NOT_ON_DISK:
            Image.fromarray(_frame(200 + k)).save(root / "images" / f"{r['filename']}.png")
    img = root / "images"
    (img / "00000006.png").write_bytes((img / "00000005.png").read_bytes())        # byte copy, same pid, other label
    Image.fromarray(_bright(np.asarray(Image.open(img / "00000001.png")))).save(img / "0000000b.png")   # pid 167 = pid 16 image
    Image.fromarray(_bright(np.asarray(Image.open(img / "00000003.png")))).save(img / "00000004.png")   # AirBubble vs Normal
    return raw, hashlib.sha256(data).hexdigest()


def _entry(eid, sha, rows=ROWS, **args):
    e = copy.deepcopy(ENTRIES[eid])
    on_disk = sum(r["filename"] not in NOT_ON_DISK for r in rows)
    e["adapter_args"].update({"label_table_sha256": sha, "expected_counts": None, "images_on_disk": on_disk, **args})
    return e


def _run(raw, entry):
    st = Counter()
    recs = list(iter_dataset(entry, raw, raw.parent / "work", st, source="raw"))
    return {Path(r["relpath"]).stem: r for r in recs}, st


def test_class_records_groups_links_conflicts_and_copies(tmp_path):
    raw, sha = make_raw(tmp_path)
    by, st = _run(raw, _entry("cystods_class", sha))
    assert st["skip:image_not_in_drop"] == 2 and st["near_dup_cross_pid_pairs"] == 1
    # 00000005 / 00000006 are byte copies (Malignant vs Normal mucosa): one cluster with two labels -> both dropped
    # 00000003 / 00000004 are near duplicates (Foreign bodies vs Normal mucosa) -> both dropped
    assert st["conflicting_label_clusters"] == 2 and st["skip:conflicting_label_cluster"] == 4
    assert sorted(by) == ["00000001", "00000002", "0000000a", "0000000b", "0000000c"]
    assert by["00000001"]["group"] == by["0000000b"]["group"] == "pid16+pid167" == by["00000002"]["group"]
    assert by["0000000a"]["group"] == "pid159" and by["0000000c"]["labels"] == ["Malignant"]
    assert by["00000002"]["visit"] == "1" and by["00000002"]["lesion"] == "L1" and by["00000002"]["size"] == [96, 72]
    assert by["00000001"]["metadata_overrides"] == {"submodality": "white-light endoscopy"}
    assert by["00000001"]["relpath"] == "_fetch/osf/images/00000001.png" and not st.get("invalid_records")
    for g in {r["group"] for r in by.values()}:
        assert len({r["split"] for r in by.values() if r["group"] == g}) == 1


def test_subclass_and_morphology_spaces(tmp_path):
    raw, sha = make_raw(tmp_path)
    sub, st = _run(raw, _entry("cystods_subclass", sha))
    assert st["skip:two_subclasses"] == 1 and "0000000c" not in sub
    assert sub["00000002"]["labels"] == ["HighGradePapillary"] and sub["00000001"]["labels"] == ["Normal mucosa"]
    mor, st = _run(raw, _entry("cystods_morphology", sha))
    # 00000005 (CIS, Non-papillary) stays: its byte copy 00000006 is Normal mucosa, which has no morphology label
    assert sorted(mor) == ["00000002", "00000005", "0000000c"] and mor["0000000c"]["labels"] == ["Papillary"]
    assert st["skip:no_morphology"] >= 5 and st["conflicting_label_clusters"] == 0
    groups = {e: {s: r["group"] for s, r in recs.items()} for e, recs in (("sub", sub), ("mor", mor))}
    assert groups["sub"]["00000002"] == groups["mor"]["00000002"] == "pid16+pid167"   # one group naming for all modes


@pytest.mark.parametrize("damage, match", [("sha", "label_table_sha256"), ("count", "images_on_disk"), ("extra", "not table images"),
                                           ("expected", "expected_counts"), ("mode", "unknown adapter_args.mode")])
def test_layout_guards(tmp_path, damage, match):
    raw, sha = make_raw(tmp_path)
    e = _entry("cystods_class", sha)
    if damage == "sha":
        e["adapter_args"]["label_table_sha256"] = "0" * 64
    elif damage == "count":
        e["adapter_args"]["images_on_disk"] = 3844
    elif damage == "extra":
        (raw / "_fetch" / "osf" / "images" / "ffffffff.png").write_bytes(b"x")
    elif damage == "expected":
        e["adapter_args"]["expected_counts"] = ENTRIES["cystods_class"]["adapter_args"]["expected_counts"]
    else:
        e["adapter_args"]["mode"] = "stage"
    with pytest.raises(AdapterError, match=match):
        _run(raw, e)


def test_no_usable_split_reads_nothing(tmp_path):
    e = _entry("cystods_class", "0" * 64)
    e["split"]["use"] = ["val"]
    by, st = _run(tmp_path / "missing_raw", e)
    assert not by and st["skipped_split:train"] == 1


# ---- route change, fetch_config and ledger --------------------------------------------------------------------------------
def test_registry_route_change_and_shared_adapter_args():
    for eid, e in ENTRIES.items():
        refs = e["source"]["download"]
        assert [(r["method"], r.get("filename"), bool(r.get("optional"))) for r in refs] == \
            [("manual", "xvdhy-osfstorage-archive.zip", False), ("osf", None, True)], eid
        man = refs[0]
        assert man["bytes"] == 612289260 and man["sha256"] == "2325d0b2debc71465f8364fbb6815d882ac6ff69f2b667707e2db62f3f666502"
        assert e["source"]["download_group"] == "cystods" and e["license"]["tier"] == "A"
        assert "CC BY 4.0" in e["license"]["terms"] and e["split"]["use"] == ["train"] and e["split"]["group_key"] == "pid"
        a = e["adapter_args"]
        assert a["mode"] == eid.split("_", 1)[1] and a["root"] == "_fetch/osf" and a["images_on_disk"] == 3844
        assert a["near_dup_tiers"] == [[0.10, None], [0.15, 10.0], [0.20, 6.0]] and a["holdout_frac"] == 0.08
        assert a["label_table_sha256"] == "789eb367917a64e2f5ee163b83fce81041edb3b22f8659897b8e7ac6ca0ce6b5"
        assert a["status"].startswith("WRITTEN 2026-11-28") and "training_hold" not in e
        vc = a["verified_counts"]
        natives = {lab["native"] for lab in e["labels"]}
        assert set(vc) - {"records", "groups"} == natives
        assert sum(vc["records"].values()) == sum(sum(vc[n].values()) for n in natives)
    assert sum(ENTRIES["cystods_class"]["adapter_args"]["verified_counts"]["records"].values()) == 3818
    assert sum(ENTRIES["cystods_subclass"]["adapter_args"]["verified_counts"]["records"].values()) == 3805
    assert sum(ENTRIES["cystods_morphology"]["adapter_args"]["verified_counts"]["records"].values()) == 379


def test_fetch_config_truncated_zip_rules():
    cfg = _extract_cfg("cystods")
    assert cfg["manual_reviewed"] is True and cfg["truncated_zip"] is True and cfg["into"] == "_fetch/osf"
    for name in ("images/0a0bca2b.png", "images/4878a7d3.png", "cystods.csv", "cystods_dictionary.csv", "README.txt",
                 "xvdhy-osfstorage-archive.zip"):
        assert not _excluded(name, cfg["exclude"]), name
    for name in ("test/0a0bca2b.png", "images/test_1.png", "validation.csv", "Valid/x.png", "__MACOSX/x", ".DS_Store"):
        assert _excluded(name, cfg["exclude"]), name


def test_ledger_rows_re_stamped_for_the_route_change():
    led, entries = load_ledger(), load_entries()
    for eid in IDS:
        row = led[eid]
        assert row["status"] == "approved" and row["approved_by"] == "Vijayavallabh" and row["approved_date"] == "2026-11-28"
        assert row["notes"].startswith("re-approved in Claude Code session on user instruction (licence unchanged; route change:")
        assert "original approval Vijayavallabh 2026-11-27" in row["notes"]
        assert "manual:https://osf.io/xvdhy/" in row["download_refs"]
        assert_dataset_approved(eid, led, entries)


def test_missing_list():
    d = json.loads(MISSING.read_text())
    assert len(d["missing_images"]) == len(set(d["missing_images"])) == 4223 and d["missing_segmentations"] == 768
    assert d["zip"]["complete_images"] + len(d["missing_images"]) == d["osf_listing"]["images"] == 8067
    assert d["zip"]["cut_member"] == "images/4894e921.png" and "4894e921" in d["missing_images"]
    assert d["osf_listing"]["bytes"] == 1628191889 and d["zip"]["bytes"] == 612289260


# ---- the real files ---------------------------------------------------------------------------------------------------------
RAW = raw_dir(ENTRIES["cystods_class"])
ROOT = RAW / "_fetch" / "osf"
ZIP = RAW / "_downloads" / "xvdhy-osfstorage-archive.zip"


@pytest.mark.skipif(not raw_available(RAW) or not (ROOT / "images").is_dir(), reason="CystoDS raw not on disk")
def test_real_files():
    data = (ROOT / "cystods.csv").read_bytes()
    assert hashlib.sha256(data).hexdigest() == ENTRIES["cystods_class"]["adapter_args"]["label_table_sha256"]
    rows = {r["filename"]: r for r in m.read_table(data)}
    assert sorted(p.name for p in ROOT.iterdir()) == ["README.txt", "cystods.csv", "cystods_dictionary.csv", "images",
                                                      "segmentations"]
    on_disk = {p.stem for p in (ROOT / "images").iterdir()}
    assert len(on_disk) == 3844 and all((ROOT / "images" / f"{s}.png").is_file() for s in on_disk)
    missing = set(json.loads(MISSING.read_text())["missing_images"])
    assert not on_disk & missing and on_disk | missing == set(rows)              # the drop plus the list = the table
    assert Counter(rows[s]["class"] for s in on_disk) == {"Normal mucosa": 3265, "Malignant": 354, "Foreign bodies": 117,
                                                          "Anatomical landmarks": 83, "Non-malignant": 25}
    assert len({rows[s]["pid"] for s in on_disk}) == 127
    excl = _extract_cfg("cystods")["exclude"]                                  # no test / validation-named file on disk
    assert not [p for p in ROOT.rglob("*") if _excluded(p.relative_to(ROOT).as_posix(), excl)]


@pytest.mark.skipif(not ZIP.is_file(), reason="CystoDS manual zip not on disk")
def test_real_zip_walk():
    from data_engine.download import is_zip_stream, zipstream_walk
    assert is_zip_stream(ZIP)
    w = zipstream_walk(ZIP)
    assert len(w["members"]) == 3847 and w["cut"] == {"name": "images/4894e921.png", "offset": 611978450}
    lst = ZIP.with_name(ZIP.name + ".members.txt")
    if lst.is_file():
        marks = Counter(line.split("\t")[0] for line in lst.read_text().splitlines() if not line.startswith("#"))
        assert marks == {"keep": 3847}
