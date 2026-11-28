"""Open Kidney Ultrasound (open_kidney_us_anatomy, open_kidney_us_view, open_kidney_us_kidney_type): the VIA CSV parser,
the intra-rater copies rule, the view and anatomy label spaces on a synthetic release (copies dropped, study groups joined
by a near-duplicate link, view skips, a conflicting-label cluster of an original and its copies dropped and counted, the
capsule and regions masks), the blocked kidney-type mode, layout guards, the route change (registry refs, fetch_config,
re-stamped ledger rows) and checks on the real release when it is on disk."""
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
from data_engine.adapters.custom import open_kidney_us as m
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_entries, load_ledger

IDS = ("open_kidney_us_anatomy", "open_kidney_us_view", "open_kidney_us_kidney_type")
ENTRIES = {i: yaml.safe_load((DATASETS / f"{i}.yaml").read_text()) for i in IDS}
ZIP_NAME = "kidneyUS_images_14_june_2022.zip"
ZIP_SHA = "f8d665eb87375dbc4c18c9f7cd97b850085a261cedb750bd8809d8bbc1e46f1e"


# ---- synthetic release ----------------------------------------------------------------------------------------------------
W, H = 96, 72
CAPSULE = [(10, 10), (80, 10), (80, 60), (10, 60)]
CORTEX = [(12, 12), (78, 12), (78, 58), (12, 58)]       # the largest inner trace: painted first
CEC = [(35, 25), (55, 25), (55, 45), (35, 45)]
MEDULLA = [(20, 15), (45, 15), (45, 30), (20, 30)]      # smaller than the CEC: painted last, over their overlap
FULL = [("Capsule", CAPSULE), ("Cortex", CORTEX), ("Medulla", MEDULLA), ("Central Echo Complex", CEC)]
RECT = {"name": "rect", "x": 1, "y": 1, "width": 60, "height": 3}
T, L, O = "Transverse", "Longitudinal", "Other"
# file name: (quality, {CSV: view, or one view per row}, regions of CSV 1)
SPEC = {
    "1_IM-0001-0001_anon.png": ("Fair", {"1": L, "2": L}, FULL),
    "2_IM-0002-0005_anon.png": ("Fair", {"1": T, "2": T}, [("Capsule", CAPSULE), ("Central Echo Complex", CEC)]),
    "2_IM-0002-0009_anon.png": ("Fair", {"1": T, "2": T}, [("Capsule", CAPSULE)]),
    "3_IM-0003-0001_anon.png": ("Fair", {"1": L, "2": L}, FULL),          # original of the two copies below
    "400_IM-0003-0001_anon.png": ("Fair", {"1": O, "2": O}, FULL),        # copy: another view -> conflicting cluster
    "401_IM-0003-0001_anon.png": ("Fair", {"1": L, "2": L}, FULL),        # copy
    "400_IM-0010-0002_anon.png": ("Fair", {"1": T, "2": T}, FULL),        # an original under a copy-holding number
    "4_IM-0004-0001_anon.png": ("Fair", {"1": O, "2": O}, FULL),          # original; its copy agrees
    "402_IM-0004-0001_anon.png": ("Fair", {"1": O, "2": O}, FULL),
    "5_IM-0005-0001_anon.png": ("Fair", {"1": T, "2": L}, FULL),          # sonographers disagree
    "6_IM-0006-0001_anon.png": ("Fair", {"1": L, "2": [L, T, T, T]}, FULL),   # file 2's rows carry two views
    "7_IM-0007-0001_anon.png": ("Unsatisfactory", {"1": L, "2": L}, []),
    "8_IM-0008-0001_anon.png": ("Poor", {"1": T, "2": T}, []),
    "9_IM-0009-0001_anon.png": ("Poor", {"1": T, "2": T}, [("Capsule", RECT)]),
    "10_IM-0011-0001_anon.png": ("Fair", {"1": T, "2": T}, FULL),
    "11_IM-0012-0001_anon.png": ("Fair", {"1": T, "2": T}, FULL),         # brightened 10: near duplicate, other study
}
COPIES = {"400_IM-0003-0001_anon.png", "401_IM-0003-0001_anon.png", "402_IM-0004-0001_anon.png"}


def _frame(seed: int) -> np.ndarray:
    small = np.random.default_rng(seed).integers(0, 256, (6, 6), dtype=np.uint8)
    return np.asarray(Image.fromarray(small).resize((W, H), Image.BICUBIC))


def _shape(region):
    if isinstance(region, dict):
        return region
    return {"name": "polygon", "all_points_x": [x for x, _ in region], "all_points_y": [y for _, y in region]}


def _via(spec: dict, key: str) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(m.COLUMNS)
    for name, (quality, views, regions) in spec.items():
        regs = regions if key == "1" else [r for r in regions if not isinstance(r[1], dict)]
        view = views[key]
        if not regs:
            fa = {"Quality": quality, "View": view if isinstance(view, str) else view[0], "Comments": "n/a"}
            w.writerow([name, 1000, json.dumps(fa), 0, 0, "{}", "{}"])
        for i, (lab, reg) in enumerate(regs):
            fa = {"Quality": quality, "View": view if isinstance(view, str) else view[i], "Comments": "n/a"}
            w.writerow([name, 1000, json.dumps(fa), len(regs), i, json.dumps(_shape(reg)), json.dumps({"Anatomy": lab})])
    return buf.getvalue().encode()


def make_raw(tmp: Path, spec=SPEC) -> tuple[Path, dict]:
    raw = tmp / "raw"
    img = raw / m.IMAGE_DIR
    img.mkdir(parents=True)
    (raw / "_downloads").mkdir()
    originals = {}
    for k, name in enumerate(spec):
        stem = m.NAME.match(name)["stem"]
        if name in COPIES:
            continue
        originals[stem] = img / name
        Image.fromarray(_frame(300 + k)).save(img / name)
    for name in COPIES & set(spec):
        (img / name).write_bytes(originals[m.NAME.match(name)["stem"]].read_bytes())
    base = (_frame(999) // 2).astype(np.uint8)                       # 11 = 10 brightened (no clipping): a near duplicate
    Image.fromarray(base).save(img / "10_IM-0011-0001_anon.png")
    Image.fromarray(base + 40).save(img / "11_IM-0012-0001_anon.png")
    shas = {}
    for key in ("1", "2"):
        data = _via(spec, key)
        (raw / "_downloads" / f"reviewed_labels_{key}.csv").write_bytes(data)
        shas[key] = hashlib.sha256(data).hexdigest()
    return raw, shas


def _entry(eid, shas, n=len(SPEC), **args):
    e = copy.deepcopy(ENTRIES[eid])
    e["adapter_args"].update({"label_csv_sha256": shas, "expected_images": n, **args})
    return e


def _run(raw, entry):
    st = Counter()
    recs = list(iter_dataset(entry, raw, raw.parent / "work", st, source="raw"))
    return recs, st


# ---- parser and pure helpers ----------------------------------------------------------------------------------------------
def test_read_via_and_guards():
    via = m.read_via(_via({"1_IM-0001-0001_anon.png": ("Fair", {"1": L, "2": L}, FULL[:2])}, "1"))
    rows = via["1_IM-0001-0001_anon.png"]
    assert len(rows) == 2 and rows[0]["fa"] == {"Quality": "Fair", "View": L, "Comments": "n/a"}
    assert rows[1]["region"] == {"Anatomy": "Cortex"} and rows[1]["shape"]["name"] == "polygon"
    with pytest.raises(AdapterError, match="header"):
        m.read_via(b"filename,file_size\nx.png,1\n")
    with pytest.raises(AdapterError, match="fields"):
        m.read_via((",".join(m.COLUMNS) + "\nx.png,1,{}\n").encode())
    with pytest.raises(AdapterError, match="bad JSON"):
        m.read_via((",".join(m.COLUMNS) + "\nx.png,1,{oops},0,0,{},{}\n").encode())


def test_repeats_rule():
    names = ["102_IM-0262-0009_anon.png", "400_IM-0262-0009_anon.png", "404_IM-0262-0009_anon.png",
             "121_IM-0084-0022_anon.png", "404_IM-0084-0022_anon.png", "422_IM-0084-0022_anon.png",
             "400_IM-0160-1024_anon.png", "132_IM-0115-17408_anon.png", "115_IM-0474-0001-0002_anon.png"]
    assert m.repeats(names) == {"400_IM-0262-0009_anon.png": "102_IM-0262-0009_anon.png",
                                "404_IM-0262-0009_anon.png": "102_IM-0262-0009_anon.png",
                                "404_IM-0084-0022_anon.png": "121_IM-0084-0022_anon.png",     # 404 holds two originals' copies
                                "422_IM-0084-0022_anon.png": "121_IM-0084-0022_anon.png"}
    with pytest.raises(AdapterError, match="release pattern"):
        m.repeats(["IM-0001-0001.png"])


def test_view_of_and_conflicting_clusters():
    assert m.view_of({"1": T, "2": T}) == (T, None)
    assert m.view_of({"1": T, "2": L}) == (None, "view_disagreement")
    assert m.view_of({"1": T, "2": None}) == (None, "view_inconsistent")
    via = {k: m.read_via(_via(SPEC, k)) for k in ("1", "2")}
    members = {"a": ["3_IM-0003-0001_anon.png", "400_IM-0003-0001_anon.png", "401_IM-0003-0001_anon.png"],
               "b": ["4_IM-0004-0001_anon.png", "402_IM-0004-0001_anon.png"], "c": ["5_IM-0005-0001_anon.png"]}
    assert m.conflicting_clusters(members, via, "View") == {"a"}           # a single image's disagreement is not a cluster


def test_polygons_skip_rect_and_guard():
    st = Counter()
    rows = m.read_via(_via({"9_IM-0009-0001_anon.png": ("Poor", {"1": T, "2": T}, [("Capsule", RECT)] + FULL[1:2])}, "1"))
    assert set(m.polygons(rows["9_IM-0009-0001_anon.png"], st)) == {"Cortex"} and st["shape:rect"] == 1
    bad = [{"fa": {}, "shape": {"name": "polygon", "all_points_x": [1, 2], "all_points_y": [1, 2]}, "region": {"Anatomy": "Cortex"}}]
    with pytest.raises(AdapterError, match="bad polygon"):
        m.polygons(bad, Counter())


# ---- the adapter on the synthetic release -------------------------------------------------------------------------------
def test_view_records_skips_groups_and_conflicting_cluster(tmp_path):
    raw, shas = make_raw(tmp_path)
    recs, st = _run(raw, _entry("open_kidney_us_view", shas))
    by = {Path(r["relpath"]).name: r for r in recs}
    assert sorted(by) == sorted(["1_IM-0001-0001_anon.png", "2_IM-0002-0005_anon.png", "2_IM-0002-0009_anon.png",
                                 "400_IM-0010-0002_anon.png", "4_IM-0004-0001_anon.png", "8_IM-0008-0001_anon.png",
                                 "9_IM-0009-0001_anon.png", "10_IM-0011-0001_anon.png", "11_IM-0012-0001_anon.png"])
    assert Counter(r["labels"][0] for r in recs) == {T: 7, L: 1, O: 1}
    assert st["skip:intra_rater_repeat"] == 3 and st["skip:quality"] == 1
    assert st["skip:view_disagreement"] == 1 and st["skip:view_inconsistent"] == 1
    assert st["conflicting_label_clusters"] == 1 and st["skip:conflicting_label_cluster"] == 1   # 3 / 400 / 401
    assert st["near_dup_pairs"] == 1 and st["near_dup_cross_study_pairs"] == 1
    assert by["2_IM-0002-0005_anon.png"]["group"] == by["2_IM-0002-0009_anon.png"]["group"] == "study2"
    assert by["10_IM-0011-0001_anon.png"]["group"] == by["11_IM-0012-0001_anon.png"]["group"] == "study10+study11"
    assert by["400_IM-0010-0002_anon.png"]["group"] == "study400" and by["1_IM-0001-0001_anon.png"]["size"] == [W, H]
    assert by["8_IM-0008-0001_anon.png"]["quality"] == {"1": "Poor", "2": "Poor"}
    assert by["1_IM-0001-0001_anon.png"]["relpath"] == f"{m.IMAGE_DIR}/1_IM-0001-0001_anon.png"
    assert st["groups"] == 7 and not st.get("invalid_records")
    for g in {r["group"] for r in recs}:
        assert len({r["split"] for r in recs if r["group"] == g}) == 1


def test_near_duplicate_originals_with_two_views_are_dropped(tmp_path):
    spec = dict(SPEC)
    spec["11_IM-0012-0001_anon.png"] = ("Fair", {"1": L, "2": L}, FULL)
    raw, shas = make_raw(tmp_path, spec)
    recs, st = _run(raw, _entry("open_kidney_us_view", shas))
    names = {Path(r["relpath"]).name for r in recs}
    assert not names & {"10_IM-0011-0001_anon.png", "11_IM-0012-0001_anon.png"}
    assert st["conflicting_label_clusters"] == 2 and st["skip:conflicting_label_cluster"] == 3


def test_anatomy_capsule_and_regions_records(tmp_path):
    raw, shas = make_raw(tmp_path)
    recs, st = _run(raw, _entry("open_kidney_us_anatomy", shas))
    cap = {Path(r["relpath"].split("#")[0]).name: r for r in recs if r["structure_set"] == "capsule"}
    reg = {Path(r["relpath"]).name: r for r in recs if r["structure_set"] == "regions"}
    with_traces = ["1_IM-0001-0001_anon.png", "2_IM-0002-0005_anon.png", "2_IM-0002-0009_anon.png", "3_IM-0003-0001_anon.png",
                   "400_IM-0010-0002_anon.png", "4_IM-0004-0001_anon.png", "5_IM-0005-0001_anon.png", "6_IM-0006-0001_anon.png",
                   "10_IM-0011-0001_anon.png", "11_IM-0012-0001_anon.png"]
    assert sorted(cap) == sorted(with_traces) and sorted(reg) == sorted(set(with_traces) - {"2_IM-0002-0009_anon.png"})
    assert st["skip:quality"] == 1 and st["skip:no_traces"] == 2 and st["shape:rect"] == 1
    assert st["records:capsule"] == 10 and st["records:regions"] == 9 and st["conflicting_label_clusters"] == 0
    c = cap["1_IM-0001-0001_anon.png"]
    assert c["relpath"] == f"{m.IMAGE_DIR}/1_IM-0001-0001_anon.png#capsule" and c["mask_values"] == {"1": "Capsule"}
    assert c["boxes"] == [[10.0, 10.0, 71.0, 51.0]] and c["box_labels"] == ["Capsule"] and c["detection_ok"] is True
    cm = np.asarray(Image.open(c["mask"]))
    assert cm.shape == (H, W) and cm[30, 40] == 1 and cm[5, 5] == 0
    r = reg["1_IM-0001-0001_anon.png"]
    assert r["mask_values"] == {"3": "Cortex", "1": "Central Echo Complex", "2": "Medulla"}
    assert r["mask_labels"] == ["Central Echo Complex", "Cortex", "Medulla"] and r["detection_ok"] is False
    assert sorted(r["box_labels"]) == ["Central Echo Complex", "Cortex", "Medulla"]
    lm = np.asarray(Image.open(r["mask"]))
    assert lm[27, 40] == 2 and lm[40, 50] == 1 and lm[50, 15] == 3 and lm[5, 5] == 0    # medulla over the CEC overlap
    assert reg["2_IM-0002-0005_anon.png"]["mask_labels"] == ["Central Echo Complex"]
    assert c["group"] == r["group"] == "study1" and c["split"] == r["split"] and c["annotator"] == "1"
    view, _ = _run(raw, _entry("open_kidney_us_view", shas))
    split_of = {Path(v["relpath"]).name: v["split"] for v in view}
    for name, rec in cap.items():                             # one holdout over all label spaces (download_group key)
        if name in split_of:
            assert rec["split"] == split_of[name]


def test_kidney_type_mode_is_blocked(tmp_path):
    raw, shas = make_raw(tmp_path)
    with pytest.raises(AdapterError, match="no kidney-type field"):
        _run(raw, _entry("open_kidney_us_kidney_type", shas))


@pytest.mark.parametrize("damage, match", [("sha", "label_csv_sha256"), ("count", "expected_images"),
                                           ("extra", "unexpected entries"), ("unnamed", "CSV 1 names"),
                                           ("view_value", "label_values"), ("anatomy_value", "label_values"),
                                           ("mode", "unknown adapter_args.mode"), ("mask_values", "mask_values")])
def test_layout_guards(tmp_path, damage, match):
    spec = dict(SPEC)
    eid = "open_kidney_us_view"
    if damage == "view_value":
        spec["1_IM-0001-0001_anon.png"] = ("Fair", {"1": "Sagittal", "2": "Sagittal"}, FULL)
    if damage == "anatomy_value":
        spec["1_IM-0001-0001_anon.png"] = ("Fair", {"1": L, "2": L}, [("Pelvis", CEC)])
        eid = "open_kidney_us_anatomy"
    raw, shas = make_raw(tmp_path, spec)
    e = _entry(eid, shas)
    img = raw / m.IMAGE_DIR
    if damage == "sha":
        e["adapter_args"]["label_csv_sha256"] = {"1": "0" * 64, "2": shas["2"]}
    elif damage == "count":
        e["adapter_args"]["expected_images"] = 534
    elif damage == "extra":
        (img / "notes.txt").write_text("x")
    elif damage == "unnamed":
        Image.fromarray(_frame(1)).save(img / "99_IM-0099-0001_anon.png")
        e["adapter_args"]["expected_images"] = len(SPEC) + 1
    elif damage == "mode":
        e["adapter_args"]["mode"] = "quality"
    elif damage == "mask_values":
        e = _entry("open_kidney_us_anatomy", shas, mask_values={"capsule": {"1": "Capsule"}, "regions": {"1": "Cortex"}})
    with pytest.raises(AdapterError, match=match):
        _run(raw, e)


def test_no_usable_split_reads_nothing(tmp_path):
    e = _entry("open_kidney_us_view", {"1": "0" * 64, "2": "0" * 64})
    e["split"]["use"] = ["val"]
    recs, st = _run(tmp_path / "missing_raw", e)
    assert not recs and st["skipped_split:train"] == 1


# ---- registry, route change, fetch_config and ledger ------------------------------------------------------------------------
SHARED = ("label_csv", "label_csv_sha256", "image_dir", "expected_images", "group_from", "near_dup_tiers", "near_dup_thumb",
          "holdout_frac", "skip_quality", "holdout_namespace")


def test_registry_route_change_and_shared_args():
    for eid, e in ENTRIES.items():
        refs = e["source"]["download"]
        assert [(r["method"], r.get("filename"), r.get("bytes")) for r in refs] == [
            ("registration", ZIP_NAME, 129297553), ("http", "reviewed_labels_1.csv", 671170),
            ("http", "reviewed_labels_2.csv", 713917)], eid
        assert refs[0]["ref"] == "https://github.com/rsingla92/kidneyUS" and refs[0]["sha256"] == ZIP_SHA
        assert "route change, licence unchanged" in refs[0]["note"]
        text = (DATASETS / f"{eid}.yaml").read_text().lower()
        assert "1drv" not in text and "sharepoint" not in text and "onedrive.live" not in text   # the private link stays out
        assert e["source"]["download_group"] == "open_kidney_us" and e["license"]["tier"] == "B"
        assert "CC BY-NC-SA" in e["license"]["terms"] and e["license"]["commercial_ok"] is False
        assert e["split"] == {**e["split"], "official": "none", "use": ["train"], "group_key": "study_id"}
        a = e["adapter_args"]
        assert e["adapter"] == "custom" and a["mode"] == eid.removeprefix("open_kidney_us_") and "training_hold" not in e
        assert {k: a.get(k) for k in SHARED} == {k: ENTRIES["open_kidney_us_anatomy"]["adapter_args"].get(k) for k in SHARED}
        assert {lab["native"] for lab in e["labels"]} == set(a["label_values"]) == set(a["label_values"].values())
    a = ENTRIES["open_kidney_us_anatomy"]["adapter_args"]
    assert a["expected_images"] == 534 and a["near_dup_tiers"] == [[0.10, None]] and a["annotator"] == 1
    assert a["label_csv_sha256"] == {"1": "81ada086a1ad38e865c8d99629385c4f3b3849ba2425cbf07516ada15b991251",
                                     "2": "7682645a6ff25333bc378be0e420977d6999e4813b76771467364fef7c1088e8"}


def test_verified_counts():
    va = ENTRIES["open_kidney_us_anatomy"]["adapter_args"]["verified_counts"]
    vv = ENTRIES["open_kidney_us_view"]["adapter_args"]["verified_counts"]
    assert va["records"] == {"train": 849, "holdout": 73} and vv["records"] == {"train": 456, "holdout": 39}
    inner = ("Central Echo Complex", "Cortex", "Medulla")
    for split in ("train", "holdout"):              # a view record has one label; an anatomy record is capsule or regions
        assert sum(vv[n][split] for n in ("Transverse", "Longitudinal", "Other")) == vv["records"][split]
        regions = va["records"][split] - va["Capsule"][split]
        assert max(va[n][split] for n in inner) <= regions <= sum(va[n][split] for n in inner)
    assert sum(va["Capsule"].values()) == 468 and sum(va["Central Echo Complex"].values()) == 453
    assert sum(va["groups"].values()) == 459 and sum(vv["groups"].values()) == 484
    kt = ENTRIES["open_kidney_us_kidney_type"]["adapter_args"]
    assert kt["status"].startswith("BLOCKED 2026-11-28") and "verified_counts" not in kt


def test_fetch_config_member_rules():
    cfg = _extract_cfg("open_kidney_us")
    assert cfg["manual_reviewed"] is True and not cfg.get("include_from") and not cfg.get("into")
    for name in (f"{m.IMAGE_DIR}/1_IM-0001-0059_anon.png", f"{m.IMAGE_DIR}/115_IM-0474-0001-0002_anon.png", ZIP_NAME,
                 "reviewed_labels_1.csv", "reviewed_labels_2.csv"):
        assert not _excluded(name, cfg["exclude"]), name
    for name in (f"__MACOSX/{m.IMAGE_DIR}/._1_IM-0001-0059_anon.png", f"__MACOSX/._{m.IMAGE_DIR}", "test/1.png",
                 "imagesTs/1.png", "labelsTs/1.png", f"{m.IMAGE_DIR}/.DS_Store"):
        assert _excluded(name, cfg["exclude"]), name


def test_ledger_rows_re_stamped_for_the_route_change():
    led, entries = load_ledger(), load_entries()
    for eid in IDS:
        row = led[eid]
        assert row["status"] == "approved" and row["approved_by"] == "Vijayavallabh" and row["approved_date"] == "2026-11-28"
        assert row["notes"].startswith("re-approved in Claude Code session on user instruction (licence unchanged; route change:")
        assert ZIP_NAME in row["notes"] and "original approval Vijayavallabh 2026-11-27" in row["notes"]
        assert row["download_refs"].startswith("registration:https://github.com/rsingla92/kidneyUS ")
        assert_dataset_approved(eid, led, entries)


# ---- the real release ---------------------------------------------------------------------------------------------------------
RAW = raw_dir(ENTRIES["open_kidney_us_anatomy"])
IMG = RAW / m.IMAGE_DIR
MEMBERS = RAW / "_downloads" / f"{ZIP_NAME}.members.txt"


def _members():
    out = {}
    for line in MEMBERS.read_text().splitlines():
        if not line.startswith("#"):
            flag, size, name = line.split("\t", 2)
            out[name] = (flag, int(size))
    return out


@pytest.mark.skipif(not raw_available(RAW) or not IMG.is_dir() or not MEMBERS.is_file(), reason="Open Kidney US raw not on disk")
def test_real_release_files():
    members = _members()
    keep = {n for n, (f, _) in members.items() if f == "keep"}
    skip = {n for n, (f, _) in members.items() if f == "skip"}
    assert len(keep) == 534 and len(skip) == 535 and all(n.startswith("__MACOSX/") for n in skip)
    assert all(n.startswith(f"{m.IMAGE_DIR}/") and m.NAME.match(n.split("/", 1)[1]) for n in keep)
    excl = _extract_cfg("open_kidney_us")["exclude"]
    assert not [n for n in members if _excluded(n, excl) and not n.startswith("__MACOSX/")]   # no test / validation member
    on_disk = {p.relative_to(RAW).as_posix(): p.stat().st_size for p in RAW.rglob("*")
               if p.is_file() and p.relative_to(RAW).parts[0] not in ("_downloads", "_derived") and p.name != "download_log.jsonl"}
    assert on_disk == {n: members[n][1] for n in keep}                 # exactly the reviewed members, nothing skipped
    assert not (RAW / "__MACOSX").exists()
    a = ENTRIES["open_kidney_us_anatomy"]["adapter_args"]
    for k, name in a["label_csv"].items():
        assert hashlib.sha256((RAW / "_downloads" / name).read_bytes()).hexdigest() == a["label_csv_sha256"][k]
    files = sorted(p.name for p in IMG.iterdir())
    copies = m.repeats(files)
    assert len(copies) == 20 and len(set(copies.values())) == 10
    for c, o in copies.items():
        assert (IMG / c).read_bytes() == (IMG / o).read_bytes()


def _counts(recs):
    out = {"records": Counter(r["split"] for r in recs)}
    for r in recs:
        for lab in set(r["labels"]) | set(r.get("mask_labels") or []):
            out.setdefault(lab, Counter())[r["split"]] += 1
    groups = {}
    for r in recs:
        groups.setdefault(r["split"], set()).add(r["group"])
    out["groups"] = Counter({s: len(g) for s, g in groups.items()})
    return {k: {s: v.get(s, 0) for s in ("train", "holdout")} for k, v in out.items()}


@pytest.mark.skipif(not raw_available(RAW) or not IMG.is_dir(), reason="Open Kidney US raw not on disk")
@pytest.mark.parametrize("eid", ["open_kidney_us_view", "open_kidney_us_anatomy"])
def test_real_counts_per_split_and_class(eid):
    e = load_entries()[eid]
    st = Counter()
    recs = list(iter_dataset(e, RAW, None, st))                     # the compact cache when current, else the adapter
    assert _counts(recs) == e["adapter_args"]["verified_counts"]
    assert st["skip:intra_rater_repeat"] == 20 and st["skip:quality"] == 6 and not st.get("invalid_records")
    assert st["conflicting_label_clusters"] == (2 if eid.endswith("view") else 0)
    assert {r["official_split"] for r in recs} == {"train"}
