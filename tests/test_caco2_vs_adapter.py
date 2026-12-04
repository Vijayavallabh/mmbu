"""Caco-2 VirtualStaining adapter (caco2_vs_treatment, caco2_vs_staining): series folders -> treatment / staining labels,
the two-colour merge of the red and green channels, one group per field of view shared by both entries, the layout checks
(folders, member names, complete triplets, per-folder counts, sizes, split-folder guard), the registry entries, the
ledger rows and the fetch_config rules, on a synthetic release; a real-data check when the extracted release is on disk,
and the build's compact caches against adapter_args.verified_counts when they exist (numbers only)."""
import copy
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, compact_root, iter_dataset, raw_available
from data_engine.adapters.custom import caco2_vs as m
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.registry.ledger import DATASETS, LEDGER, terms_hash

T = yaml.safe_load((DATASETS / "caco2_vs_treatment.yaml").read_text())
S = yaml.safe_load((DATASETS / "caco2_vs_staining.yaml").read_text())
FOLDERS = {"Set_1_Cam_AO_PI_19_02_16": 2, "Set_2_Ctrl_Dio_PI_19_02_16": 1, "Set_4_Cam_DIO_PI_19_11_15": 2}
W, H = 12, 8


def _save(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path, format="PNG")        # PNG bytes under the .jpg name: exact values for the checks


def make_raw(tmp: Path, folders=FOLDERS, gaps=True) -> Path:
    """As the release (member review 2026-12-03): per field <k>.0.jpg grey-ish RGB, <k>.1.jpg pseudo-coloured green (cyan
    for the DiOC6 folders) = the green channel, <k>.2.jpg pseudo-coloured red = the red channel; field numbers with a gap."""
    raw = tmp / "raw"
    for i, (folder, n) in enumerate(folders.items()):
        ks = [1, 3, 4, 5][:n] if gaps else list(range(1, n + 1))
        for k in ks:
            base = (10 * i + k) % 200
            _save(raw / folder / f"{k}.0.jpg", np.full((H, W, 3), base, np.uint8))
            green = np.zeros((H, W, 3), np.uint8)
            green[..., 1] = np.arange(H, dtype=np.uint8)[:, None] + 2 * base + 20
            if "Dio" in folder or "DIO" in folder:
                green[..., 2] = green[..., 1] * 3 // 4                     # DiOC6: cyan-green, as stored
            _save(raw / folder / f"{k}.1.jpg", green)
            red = np.zeros((H, W, 3), np.uint8)
            red[..., 0] = np.arange(W, dtype=np.uint8)[None, :] + base
            _save(raw / folder / f"{k}.2.jpg", red)
    (raw / "_downloads").mkdir(parents=True)
    (raw / "download_log.jsonl").write_text("{}\n")
    return raw


def entry(base: dict, **over) -> dict:
    e = copy.deepcopy(base)
    e["adapter_args"].update({"folders": FOLDERS, "expected_size": [W, H], **over})
    return e


def run(base: dict, raw: Path, **over):
    stats = Counter()
    return list(iter_dataset(entry(base, **over), raw, raw.parent / "work", stats, source="raw")), stats


def test_treatment_and_staining_labels_groups_and_composites(tmp_path):
    raw = make_raw(tmp_path)
    t, st = run(T, raw)
    s, _ = run(S, raw)
    assert len(t) == len(s) == 5 and st["fields"] == 5
    assert Counter(r["labels"][0] for r in t) == {"Cam": 4, "Ctrl": 1}
    assert Counter(r["labels"][0] for r in s) == {"AO_PI": 2, "Dio_PI": 3}          # DIO_PI is read as Dio_PI
    assert [r["relpath"] for r in t] == [r["relpath"] for r in s]
    assert {r["relpath"] for r in t} == {"Set_1_Cam_AO_PI_19_02_16/1", "Set_1_Cam_AO_PI_19_02_16/3",
                                          "Set_2_Ctrl_Dio_PI_19_02_16/1", "Set_4_Cam_DIO_PI_19_11_15/1",
                                          "Set_4_Cam_DIO_PI_19_11_15/3"}
    assert all(r["group"] == r["relpath"] for r in t + s)                    # one group per field of view
    assert [r["split"] for r in t] == [r["split"] for r in s]                # the same holdout in both entries
    assert {r["official_split"] for r in t} == {"train"} and all(r["size"] == [W, H] for r in t)
    rec = next(r for r in t if r["relpath"] == "Set_4_Cam_DIO_PI_19_11_15/3")
    with Image.open(rec["image"]) as im:
        assert im.mode == "RGB" and im.size == (W, H)
        a = np.asarray(im)
    red = np.asarray(Image.open(raw / "Set_4_Cam_DIO_PI_19_11_15" / "3.2.jpg").convert("RGB")).max(axis=2)
    green = np.asarray(Image.open(raw / "Set_4_Cam_DIO_PI_19_11_15" / "3.1.jpg").convert("RGB")).max(axis=2)
    assert np.array_equal(a[..., 0], red) and np.array_equal(a[..., 1], green) and not a[..., 2].any()
    assert Path(rec["image"]).is_relative_to(raw.parent / "work")
    assert st["red_channel_not_red_dominant"] == 0


def test_grey_red_channel_jpegs_merge_the_same_way(tmp_path):
    raw = make_raw(tmp_path, folders={"Set_1_Cam_AO_PI_19_02_16": 1})
    grey = np.tile(np.arange(W, dtype=np.uint8) * 20, (H, 1))                # 7 red-channel files are stored grey
    Image.fromarray(grey, "L").save(raw / "Set_1_Cam_AO_PI_19_02_16" / "1.2.jpg", format="PNG")
    (rec,), st = run(T, raw, folders={"Set_1_Cam_AO_PI_19_02_16": 1})
    assert np.array_equal(np.asarray(Image.open(rec["image"]))[..., 0], grey) and st["red_channel_not_red_dominant"] == 1


@pytest.mark.parametrize("case", ["mapping_swapped", "release_in_descriptor_order", "green_file_grey", "no_mapping",
                                  "bad_mapping"])
def test_channel_mapping_and_pseudo_colour_check(tmp_path, case):
    """The registered mapping is checked against every field's pseudo-colours: a swapped mapping, a release whose .1 is
    red (the descriptor's Data Records order) or a green-channel file without its green pseudo-colour stops the adapter."""
    raw = make_raw(tmp_path)
    over = {}
    if case == "mapping_swapped":
        over = {"channels": {"red": 1, "green": 2}}
    elif case == "release_in_descriptor_order":
        f = raw / "Set_2_Ctrl_Dio_PI_19_02_16"
        (f / "1.1.jpg").rename(f / "x.jpg")
        (f / "1.2.jpg").rename(f / "1.1.jpg")
        (f / "x.jpg").rename(f / "1.2.jpg")
    elif case == "green_file_grey":
        _save(raw / "Set_1_Cam_AO_PI_19_02_16" / "3.1.jpg", np.full((H, W, 3), 90, np.uint8))
    elif case == "no_mapping":
        over = {"channels": None}
    else:
        over = {"channels": {"red": 2, "green": 2}}
    with pytest.raises(AdapterError, match="channels|pseudo-colours"):
        run(T, raw, **over)


@pytest.mark.parametrize("problem", ["folder", "member", "triplet", "counts", "size", "testdir", "rootfile", "missing",
                                     "mode", "native", "unregistered_name"])
def test_layout_drift_raises(tmp_path, problem):
    raw = make_raw(tmp_path)
    base, over = T, {}
    if problem == "folder":
        (raw / "Set_3_Cam_AO_PI_19_11_15").mkdir()
    elif problem == "member":
        (raw / "Set_1_Cam_AO_PI_19_02_16" / "1.0 (2).jpg").write_bytes(b"x")
    elif problem == "triplet":
        (raw / "Set_1_Cam_AO_PI_19_02_16" / "3.2.jpg").unlink()
    elif problem == "counts":
        over = {"folders": {**FOLDERS, "Set_2_Ctrl_Dio_PI_19_02_16": 2}}
    elif problem == "size":
        _save(raw / "Set_2_Ctrl_Dio_PI_19_02_16" / "1.2.jpg", np.zeros((H, W + 1, 3), np.uint8))
    elif problem == "testdir":
        (raw / "Set_1_Cam_AO_PI_19_02_16" / "test").mkdir()
    elif problem == "rootfile":
        (raw / "labels.csv").write_text("x\n")
    elif problem == "missing":
        over = {"folders": {**FOLDERS, "Set_3_Ctrl_AO_PI_19_11_15": 1}}
    elif problem == "mode":
        over = {"mode": "viability"}
    elif problem == "native":
        base = copy.deepcopy(S)
        base["labels"] = [lab for lab in base["labels"] if lab["native"] != "Dio_PI"]
    else:
        over = {"folders": {"Set_1_Cam_XX_19_02_16": 1}}
    with pytest.raises(AdapterError):
        run(base, raw, **over)


def test_os_metadata_and_downloader_files_are_ignored(tmp_path):
    raw = make_raw(tmp_path)
    (raw / ".DS_Store").write_bytes(b"\0")
    (raw / "Set_1_Cam_AO_PI_19_02_16" / "._1.0.jpg").write_bytes(b"\0")
    (raw / "_downloads" / "2022-09-06 Dataset Update.zip.done").write_text("{}")
    (raw / ".hidden_index.json").write_text("{}")
    (raw / "Set_2_Ctrl_Dio_PI_19_02_16" / ".directory").write_text("x")
    recs, _ = run(T, raw)
    assert len(recs) == 5


def test_no_usable_split_reads_nothing(tmp_path, monkeypatch):
    raw = make_raw(tmp_path)
    e = entry(T)
    e["split"]["use"] = ["val"]
    monkeypatch.setattr(m, "composite", lambda *a: pytest.fail("an image was opened"))
    assert list(iter_dataset(e, raw, tmp_path / "work", Counter(), source="raw")) == []


TABLE1 = {"Set_1_Cam_AO_PI_19_02_16": 34, "Set_1_Ctrl_AO_PI_19_02_16": 27, "Set_2_Cam_Dio_PI_19_02_16": 41,
          "Set_2_Ctrl_Dio_PI_19_02_16": 39, "Set_3_Cam_AO_PI_19_11_15": 31, "Set_3_Ctrl_AO_PI_19_11_15": 20,
          "Set_4_Cam_DIO_PI_19_11_15": 30, "Set_4_Ctrl_DIO_PI_19_11_15": 30}


@pytest.mark.parametrize("e", [T, S], ids=["treatment", "staining"])
def test_registry_entries(e):
    a = e["adapter_args"]
    assert e["adapter"] == "custom" and e["source"]["download_group"] == "caco2_vs" and e["split"]["use"] == ["train"]
    assert a["folders"] == TABLE1 and sum(TABLE1.values()) == 252 and a["expected_size"] == [1388, 1040]
    assert a["holdout_frac"] == 0 and e["split"]["group_key"] == "field of view"     # overlapping fields (build 2026-12-04)
    assert a["channels"] == {"red": 2, "green": 1} and m.channel_files(a) == ("2", "1")   # the files, not Data Records
    assert e["split"]["disclosure"]["kind"] == "unpublished"
    (ref,) = e["source"]["download"]
    assert ref["ref"] == "https://ndownloader.figshare.com/files/38982755" and ref["bytes"] == 505793307
    assert ref["md5"] == "4231cc57b26b8bf8c4e6114fc28584ed" and ref["filename"] == "2022-09-06 Dataset Update.zip"
    lic = e["license"]
    assert lic["tier"] == "A" and lic["terms"].startswith("CC BY 4.0") and lic["commercial_ok"] is True
    assert lic["needs_human"].startswith("(0) STAMPED by the user on 2026-12-03") and e["mmbu_source_risk"] == "possible_source"
    assert e["metadata"]["submodality"] == "differential fluorescent" and e["metadata"]["specimen"] == "homo sapiens"
    natives = {lab["native"] for lab in e["labels"]}
    assert natives == {m.native_of(f, a["mode"]) for f in TABLE1}
    by_class = Counter()
    for f, n in TABLE1.items():
        by_class[m.native_of(f, a["mode"])] += n
    want = {"Cam": 136, "Ctrl": 116} if a["mode"] == "treatment" else {"AO_PI": 112, "Dio_PI": 140}
    assert dict(by_class) == want


def test_staining_metadata_names_the_stain_per_class():
    o = S["metadata"]["per_class_overrides"]
    assert o == {"AO_PI": {"stain": "acridine orange and propidium iodide"},
                 "Dio_PI": {"stain": "DiOC6 and propidium iodide"}}
    assert T["metadata"]["stain"] is None and T["metadata"]["per_class_overrides"] == {}


def test_ledger_rows_stamped_with_the_registry_terms():
    with open(LEDGER, newline="") as f:
        rows = {r["dataset_id"]: r for r in csv.DictReader(f)}
    for e in (T, S):
        row = rows[e["id"]]
        assert row["status"] == "approved" and row["approved_by"] and row["approved_date"] == "2026-12-03"   # user stamp, batches 2026-12-03i/j/k
        assert row["terms_hash"] == terms_hash(e) and row["tier"] == "A"
        assert row["host"] == "doi.org ndownloader.figshare.com"


def test_fetch_config_keeps_every_real_member():
    cfg = _extract_cfg("caco2_vs")
    for name in ("Set_1_Cam_AO_PI_19_02_16/", "Set_1_Cam_AO_PI_19_02_16/1.0.jpg", "Set_2_Ctrl_Dio_PI_19_02_16/39.1.jpg",
                 "Set_3_Ctrl_AO_PI_19_11_15/11.2.jpg", "Set_4_Ctrl_DIO_PI_19_11_15/30.2.jpg"):
        assert not _excluded(name, cfg["exclude"]), name
    for name in ("__MACOSX/._x", "Set_1_Cam_AO_PI_19_02_16/.DS_Store", "Thumbs.db"):
        assert _excluded(name, cfg["exclude"]), name


RAW = raw_dir(T)


@pytest.mark.skipif(not raw_available(RAW) or not (RAW / "Set_1_Cam_AO_PI_19_02_16").is_dir(),
                    reason="Caco-2 VirtualStaining raw not on disk")
def test_real_layout():
    ctx = Context(T, RAW, RAW.parent / f"{RAW.name}__work", T["adapter_args"])
    fields = m.scan(ctx)
    assert Counter(f for f, _ in fields) == Counter(TABLE1)


# ---- the compact caches of the build (numbers only; no image is shown) ------------------------------------------------
CACHES = {e["id"]: compact_root() / e["id"] for e in (T, S)}


def cached(eid: str) -> list[dict]:
    return [json.loads(x) for x in (CACHES[eid] / "records.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("e", [T, S], ids=["treatment", "staining"])
def test_real_cache_matches_verified_counts(e):
    """The cache against adapter_args.verified_counts: records, groups and classes per split, Table 1 per folder, one
    group per field, every record train (holdout_frac 0), the manifest verified, and the 7 grey red-channel files."""
    if not (CACHES[e["id"]] / "records.jsonl").is_file():
        pytest.skip(f"{e['id']} cache not built")
    recs, vc = cached(e["id"]), e["adapter_args"]["verified_counts"]
    assert dict(Counter(r["split"] for r in recs)) == vc["records"] == {"train": 252}
    groups = {}
    for r in recs:
        groups.setdefault(r["split"], set()).add(r["group"])
    assert {k: len(v) for k, v in groups.items()} == vc["groups"]
    for lab in e["labels"]:
        assert dict(Counter(r["split"] for r in recs if r["labels"] == [lab["native"]])) == vc[lab["native"]]
    assert Counter(r["relpath"].split("/")[0] for r in recs) == Counter(TABLE1)
    assert all(r["group"] == r["relpath"] and r["official_split"] == "train" for r in recs)
    assert all(r["labels"] == [m.native_of(r["relpath"].split("/")[0], e["adapter_args"]["mode"])] for r in recs)
    assert all(r["size"] == [1280, 959] and not r["mask"] for r in recs)       # 1388 x 1040 at the 1280 cap
    manifest = json.loads((CACHES[e["id"]] / "manifest.json").read_text())
    assert manifest["n_errors"] == 0 and manifest["verified"]["ok"] is True
    assert manifest["adapter_stats"]["red_channel_not_red_dominant"] == 7


@pytest.mark.skipif(not all((CACHES[e["id"]] / "records.jsonl").is_file() for e in (T, S)), reason="caches not built")
def test_real_caches_hold_the_same_fields_and_groups():
    t, s = ({r["relpath"]: r for r in cached(e["id"])} for e in (T, S))
    assert set(t) == set(s) and all(t[k]["group"] == s[k]["group"] and t[k]["split"] == s[k]["split"] for k in t)
