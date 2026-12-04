"""MiniVess adapter (minivess_vessels_mouse, minivess_vessels_rat): optical sections with vessel masks from the training
recordings only, the section choice (vessel pixels, evenly spaced), the windowing, one holdout group per KG subject, the
guards (excluded recordings, missing files, shapes, mask values), the registry entries against the EBRAINS KG split and
bucket listing recorded at registration, the ledger rows and the fetch_config guard globs, on synthetic volumes; a
real-data check when the files are on disk, and the build's compact caches against adapter_args.verified_counts when
they exist (numbers only)."""
import copy
import csv
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, compact_root, iter_dataset, raw_available
from data_engine.adapters.custom import minivess as m
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.registry.ledger import DATASETS, LEDGER, _hosts, terms_hash

MOUSE = yaml.safe_load((DATASETS / "minivess_vessels_mouse.yaml").read_text())
RAT = yaml.safe_load((DATASETS / "minivess_vessels_rat.yaml").read_text())
XY = 8
VOLS = {"mv01": {"subject": "s1", "slices": 5}, "mv02": {"subject": "s1", "slices": 4}, "mv03": {"subject": "s2", "slices": 6}}


def vessel_volume(slices: int, vessel_rows: dict[int, int]) -> np.ndarray:
    """uint8 mask (x, y, z): section z holds vessel_rows[z] full rows of vessel (8 px each)."""
    seg = np.zeros((XY, XY, slices), np.uint8)
    for z, rows in vessel_rows.items():
        seg[:, :rows, z] = 1
    return seg


def write_pair(d: Path, vid: str, img: np.ndarray, seg: np.ndarray) -> None:
    d.mkdir(parents=True, exist_ok=True)
    nib.Nifti1Image(img, np.eye(4)).to_filename(str(d / f"{vid}.nii.gz"))
    nib.Nifti1Image(seg, np.eye(4)).to_filename(str(d / f"{vid}_y.nii.gz"))
    (d / f"{vid}.json").write_text("{}")


def make_raw(tmp: Path) -> Path:
    raw = tmp / "raw"
    d = raw / "_downloads"
    rng = np.random.default_rng(0)
    for vid, spec in VOLS.items():
        z = spec["slices"]
        img = rng.integers(100, 4095, size=(XY, XY, z)).astype(np.uint16)
        rows = {0: 0, 1: 1, 2: 3}                       # sections 0-2: 0, 8 and 24 vessel pixels; the rest 40
        seg = vessel_volume(z, {k: rows.get(k, 5) for k in range(z)})
        write_pair(d, vid, img, seg)
    (d / "Licence_CCBY-NC-SA.pdf").write_bytes(b"%PDF-1.5\n")
    (d / "mv01.nii.gz.done").write_text("{}")
    (raw / "download_log.jsonl").write_text("{}\n")
    return raw


def entry(base=MOUSE, **over) -> dict:
    e = copy.deepcopy(base)
    e["adapter_args"].update({"volumes": VOLS, "expected_xy": [XY, XY], "min_vessel_px": 8, "max_slices": 2, **over})
    return e


def run(raw: Path, base=MOUSE, **over):
    stats = Counter()
    return list(iter_dataset(entry(base, **over), raw, raw.parent / "work", stats, source="raw")), stats


def test_sections_masks_groups_and_windowing(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = run(raw)
    by_vol = Counter(r["relpath"].split(".")[0] for r in recs)
    assert by_vol == {"mv01": 2, "mv02": 2, "mv03": 2} and st["volumes"] == 3 and st["sections"] == 6
    # qualifying sections (>= 8 px): 1..z-1; two evenly spaced: the first and the last
    assert sorted(r["relpath"] for r in recs if r["relpath"].startswith("mv03")) == ["mv03.nii.gz#z1", "mv03.nii.gz#z5"]
    assert {r["group"] for r in recs if r["relpath"][:4] in ("mv01", "mv02")} == {"s1"}
    assert {r["group"] for r in recs if r["relpath"].startswith("mv03")} == {"s2"}
    assert len({r["split"] for r in recs if r["group"] == "s1"}) == 1          # one subject, one side of the holdout
    for r in recs:
        assert r["mask_labels"] == ["blood vessel"] and r["mask_values"] == {"1": "blood vessel"}
        assert r["labels"] == ["blood vessel"] and r["official_split"] == "train" and r["size"] == [XY, XY]
        img = np.asarray(Image.open(r["image"]))
        mask = np.asarray(Image.open(r["mask"]))
        assert img.dtype == np.uint8 and img.shape == (XY, XY) and set(np.unique(mask)) <= {0, 1}
    rec = next(r for r in recs if r["relpath"] == "mv03.nii.gz#z5")
    seg = np.asanyarray(nib.load(str(raw / "_downloads" / "mv03_y.nii.gz")).dataobj)
    assert np.array_equal(np.asarray(Image.open(rec["mask"])), (seg[:, :, 5] > 0).T.astype(np.uint8))
    vol = np.asanyarray(nib.load(str(raw / "_downloads" / "mv03.nii.gz")).dataobj)
    lo, hi = m.window(vol, 0.5, 99.5)
    assert np.array_equal(np.asarray(Image.open(rec["image"])), m.to_uint8(vol[:, :, 5].T, lo, hi))


def test_pick_sections():
    px = np.array([0, 10, 600, 700, 0, 800, 900, 1000])
    assert m.pick_sections(px, 500, 12) == [2, 3, 5, 6, 7]
    assert m.pick_sections(px, 500, 2) == [2, 7] and m.pick_sections(px, 500, 1) == [5]
    assert m.pick_sections(px, 2000, 3) == []


def test_a_volume_without_vessel_sections_is_skipped(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = run(raw, min_vessel_px=1000)
    assert recs == [] and st["skip:volume_without_vessel_sections"] == 3


def test_hidden_and_bookkeeping_files_are_ignored(tmp_path):
    raw = make_raw(tmp_path)
    d = raw / "_downloads"
    for name in (".manual_index.json", ".DS_Store", "mv02.nii.gz.lock", "mv03.json.part", "mv01_y.nii.gz.done"):
        (d / name).write_text("x")
    recs, _ = run(raw)
    assert len(recs) == 6


def test_other_entry_volumes_are_skipped(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = run(raw, volumes={"mv03": VOLS["mv03"]})
    assert {r["relpath"][:4] for r in recs} == {"mv03"} and st["other_entry_volumes"] == 2


@pytest.mark.parametrize("problem", ["excluded_test", "excluded_val", "unassigned", "nested_seg", "nested_raw_outside",
                                     "bucket_copy", "quoted_key", "partial_download", "nested_training_layout", "no_mask",
                                     "shape", "mask_values", "stray_file", "no_excluded_list", "natives",
                                     "registered_and_excluded"])
def test_guards_raise(tmp_path, problem):
    raw = make_raw(tmp_path)
    d, base, over = raw / "_downloads", MOUSE, {}

    def put(rel: str) -> None:
        (raw / rel).parent.mkdir(parents=True, exist_ok=True)
        (raw / rel).write_bytes(b"x")
    if problem == "excluded_test":
        (d / "mv04.nii.gz").write_bytes(b"x")
    elif problem == "excluded_val":
        (d / "mv48_y.nii.gz").write_bytes(b"x")
    elif problem == "unassigned":
        (d / "mv10.json").write_text("{}")
    elif problem == "nested_seg":                       # the bucket's own layout inside _downloads/
        put("_downloads/seg/mv18_y.nii.gz")
    elif problem == "nested_raw_outside":               # outside _downloads/, where the adapter reads nothing
        put("raw/mv04.nii.gz")
    elif problem == "bucket_copy":
        put("d-bf268b89-1420-476b-b428-b85a913eb523/json/mv58.json")
    elif problem == "quoted_key":
        put("_downloads/raw%2Fmv36.nii.gz")
    elif problem == "partial_download":
        put("_downloads/mv29.nii.gz.part")
    elif problem == "nested_training_layout":           # training files, but not the registered flat layout
        put("_downloads/raw/mv01.nii.gz")
    elif problem == "no_mask":
        (d / "mv02_y.nii.gz").unlink()
    elif problem == "shape":
        over = {"volumes": {**VOLS, "mv02": {"subject": "s1", "slices": 5}}}
    elif problem == "mask_values":
        seg = vessel_volume(4, {1: 2})
        seg[0, 0, 0] = 2
        nib.Nifti1Image(seg, np.eye(4)).to_filename(str(d / "mv02_y.nii.gz"))
    elif problem == "stray_file":
        (d / "notes.txt").write_text("x")
    elif problem == "no_excluded_list":
        over = {"excluded_volumes": {}}
    elif problem == "natives":
        base = copy.deepcopy(MOUSE)
        base["labels"][0]["native"] = "vessel"
    else:
        over = {"volumes": {**VOLS, "mv04": {"subject": "s3", "slices": 3}}}
    with pytest.raises(AdapterError):
        run(raw, base, **over)


def test_tree_guard_reads_no_volume_and_spares_training_names(tmp_path, monkeypatch):
    from urllib.parse import unquote
    raw = make_raw(tmp_path)
    (raw / "seg").mkdir()
    (raw / "seg" / "mv35_y.nii.gz").write_bytes(b"x")
    monkeypatch.setattr(m, "load_pair", lambda *a: pytest.fail("a volume was read"))
    with pytest.raises(AdapterError, match=r"seg/mv35_y\.nii\.gz.*\['mv35'\]"):
        run(raw)
    excluded = {v for vs in MOUSE["adapter_args"]["excluded_volumes"].values() for v in vs}
    for rel in ("mv40.nii.gz", "_downloads/mv41_y.nii.gz", "_downloads/mv01.nii.gz.done", "Licence_CCBY-NC-SA.pdf",
                "download_log.jsonl", "notes/mv401.txt", "_downloads/mv60.json"):
        assert not {v for v in m.RECORDING_ID.findall(unquote(rel)) if v in excluded}, rel
    for rel in ("raw/mv04.nii.gz", "seg/mv14_y.nii.gz", "json/mv15.json", "raw%2Fmv18.nii.gz", "mv28/x.nii.gz",
                "_downloads/mv32.json.part", "mv06"):
        assert {v for v in m.RECORDING_ID.findall(unquote(rel)) if v in excluded}, rel


def test_no_usable_split_reads_nothing(tmp_path, monkeypatch):
    raw = make_raw(tmp_path)
    e = entry()
    e["split"]["use"] = ["val"]
    monkeypatch.setattr(m, "load_pair", lambda *a: pytest.fail("a volume was read"))
    assert list(iter_dataset(e, raw, tmp_path / "work", Counter(), source="raw")) == []


# The EBRAINS KG split recorded at registration (2026-12-03): per recording 'used as training / validation / test data'.
VAL = ["mv06", "mv28", "mv35", "mv38", "mv44", "mv48", "mv58"]
TEST = ["mv04", "mv14", "mv15", "mv18", "mv29", "mv32", "mv36"]
RATS = {"mv40": "minivess_rat01", "mv56": "minivess_rat02", "mv57": "minivess_rat03", "mv59": "minivess_rat05",
        "mv60": "minivess_rat06", "mv61": "minivess_rat07"}


def test_registry_entries_split_and_refs():
    mv, rv = MOUSE["adapter_args"]["volumes"], RAT["adapter_args"]["volumes"]
    train = set(mv) | set(rv)
    assert len(mv) == 49 and len(rv) == 6 and not set(mv) & set(rv) and len(train) == 55
    assert train | set(VAL) | set(TEST) | {"mv10"} == {f"mv{i:02d}" for i in range(1, 71)}
    assert {v: s["subject"] for v, s in rv.items()} == RATS
    assert all(s["subject"].startswith("minivess_mouse") for s in mv.values()) and len({s["subject"] for s in mv.values()}) == 44
    assert sum(s["slices"] for s in mv.values()) == 2175 and sum(s["slices"] for s in rv.values()) == 155
    assert mv["mv01"]["subject"] == "minivess_mouse01" and mv["mv13"]["subject"] == mv["mv12"]["subject"]
    for e, vols, nbytes in ((MOUSE, mv, 704868285), (RAT, rv, 57162484)):
        a = e["adapter_args"]
        assert a["excluded_volumes"] == {"validation": VAL, "test": TEST, "unassigned": ["mv10"]}
        assert a["expected_xy"] == [512, 512] and a["max_slices"] == 12 and a["min_vessel_px"] == 500
        assert "holdout_frac" not in a and e["split"]["group_key"] == "subject" and e["split"]["use"] == ["train"]
        refs = e["source"]["download"]
        names = [r["filename"] for r in refs]
        assert names[0] == "Licence_CCBY-NC-SA.pdf" and refs[0]["md5"] == "368857ff4d0e4b14c745d94db7f7d3ff"
        assert sorted(names[1:]) == sorted(f"{v}{s}" for v in vols for s in (".nii.gz", "_y.nii.gz", ".json"))
        assert sum(r["bytes"] for r in refs[1:]) == nbytes
        assert all(r["method"] == "http" and len(r["md5"]) == 32 for r in refs)
        assert all(r["ref"].startswith("https://data-proxy.ebrains.eu/api/v1/buckets/d-bf268b89-1420-476b-b428-b85a913eb523/")
                   for r in refs)
        assert not any(r["filename"][:4] in set(VAL) | set(TEST) | {"mv10"} for r in refs)
        assert _hosts(e) == ["data-proxy.ebrains.eu", "doi.org"]
        lic = e["license"]
        assert lic["tier"] == "B" and "NC-SA" in lic["terms"] and lic["commercial_ok"] is False
        assert e["mmbu_source_risk"] == "nc_hidden_only" and lic["needs_human"].startswith("(0) STAMPED by the user on 2026-12-03")
        assert "R3 applied at its DEFAULT" in lic["needs_human"]
        assert e["metadata"]["submodality"] == "multiphoton" and e["metadata"]["medical_domain"] == ["neurology"]
    assert MOUSE["metadata"]["specimen"] == "mus musculus" and RAT["metadata"]["specimen"] == "rattus norvegicus"


def test_ledger_rows_stamped_with_the_registry_terms():
    with open(LEDGER, newline="") as f:
        rows = {r["dataset_id"]: r for r in csv.DictReader(f)}
    for e in (MOUSE, RAT):
        row = rows[e["id"]]
        assert row["status"] == "approved" and row["approved_by"] and row["approved_date"] == "2026-12-03"   # user stamp, batches 2026-12-03i/j/k
        assert row["terms_hash"] == terms_hash(e) and row["tier"] == "B"


# The bucket's layout (listing of 2026-12-03): raw/mvNN.nii.gz, seg/mvNN_y.nii.gz, json/mvNN.json
BUCKET = (("raw/", ".nii.gz"), ("seg/", "_y.nii.gz"), ("json/", ".json"))
PREFIXES = ("", "d-bf268b89-1420-476b-b428-b85a913eb523/", "minivess/_downloads/")


def test_fetch_config_guards_the_recordings_never_fetched():
    ex = _extract_cfg("minivess")["exclude"]
    train = list(MOUSE["adapter_args"]["volumes"]) + list(RAT["adapter_args"]["volumes"])
    for v in VAL + TEST + ["mv10"]:
        for folder, suffix in BUCKET:
            assert _excluded(v + suffix, ex), v + suffix                                  # flat (the http refs' names)
            for pre in PREFIXES:                                                          # nested, at any depth
                assert _excluded(f"{pre}{folder}{v}{suffix}", ex), f"{pre}{folder}{v}{suffix}"
            assert _excluded(f"/{folder}{v}{suffix}", ex)                                 # a '/'-rooted member name
    for v in train:
        for folder, suffix in BUCKET:
            for rel in [v + suffix] + [f"{pre}{folder}{v}{suffix}" for pre in PREFIXES]:
                assert not _excluded(rel, ex), rel
    assert not _excluded("Licence_CCBY-NC-SA.pdf", ex) and not _excluded("Licence (CCBY-NC-SA).pdf", ex)
    # every training ref's object key (as it sits in a copy of the bucket) passes; a never-fetched key does not
    for e in (MOUSE, RAT):
        for r in e["source"]["download"]:
            key = r["ref"].split("/buckets/", 1)[1]
            assert not _excluded(key, ex), key
    assert _excluded("d-bf268b89-1420-476b-b428-b85a913eb523/raw/mv36.nii.gz", ex)


def test_local_drop_in_the_bucket_layout_stops_the_group_unread(tmp_path, monkeypatch):
    """A person who copies the bucket's folders into _downloads/ (raw/, seg/, json/) for --local: the files of the
    recordings never fetched stop the group before anything is hashed; without them the training files are hashed."""
    from data_engine import download as DL
    from tests.test_download import _approved
    drop = tmp_path / "minivess" / "_downloads"
    for rel in ("raw/mv01.nii.gz", "seg/mv01_y.nii.gz", "json/mv01.json", "raw/mv04.nii.gz", "seg/mv48_y.nii.gz",
                "json/mv10.json"):
        (drop / rel).parent.mkdir(parents=True, exist_ok=True)
        (drop / rel).write_bytes(b"x")
    hashed = []
    monkeypatch.setattr(DL, "_hash", lambda p, algo: hashed.append(p) or "0" * 64)
    cfg = {"minivess": {"extract": _extract_cfg("minivess")}}
    entries = {MOUSE["id"]: MOUSE}
    log = DL.ingest_local(MOUSE["id"], tmp_path, _approved(MOUSE), entries, cfg)
    assert not hashed and not log["files"] and "3 file(s)" in log["flags"][0]
    for rel in ("raw/mv04.nii.gz", "seg/mv48_y.nii.gz", "json/mv10.json"):
        assert rel in log["flags"][0]
        (drop / rel).unlink()
    log = DL.ingest_local(MOUSE["id"], tmp_path, _approved(MOUSE), entries, cfg)
    assert sorted(f["file"] for f in log["files"]) == ["json/mv01.json", "raw/mv01.nii.gz", "seg/mv01_y.nii.gz"]
    assert {p.relative_to(drop).as_posix() for p in hashed} == {"json/mv01.json", "raw/mv01.nii.gz", "seg/mv01_y.nii.gz"}


RAW = raw_dir(MOUSE)


@pytest.mark.skipif(not raw_available(RAW) or not (RAW / "_downloads" / "mv01.nii.gz").is_file(),
                    reason="MiniVess raw not on disk")
def test_real_layout():
    for e in (MOUSE, RAT):
        ctx = Context(e, RAW, RAW.parent / f"{RAW.name}__work", e["adapter_args"])
        assert m.scan(ctx) == sorted(e["adapter_args"]["volumes"])


# ---- the compact caches of the build (numbers only; tier B: no image is shown) ----------------------------------------
CACHES = {e["id"]: compact_root() / e["id"] for e in (MOUSE, RAT)}
SHORT = {"minivess_vessels_mouse": {"mv39": 5, "mv66": 10, "mv67": 9}, "minivess_vessels_rat": {"mv40": 10, "mv56": 11}}
HELD = {"minivess_vessels_mouse": {"minivess_mouse07", "minivess_mouse39"}, "minivess_vessels_rat": {"minivess_rat01"}}


@pytest.mark.parametrize("e", [MOUSE, RAT], ids=["mouse", "rat"])
def test_real_cache_matches_verified_counts(e):
    """The cache against adapter_args.verified_counts: records, subject groups and the label per split, 12 sections per
    volume (fewer in the shortest), only this entry's training recordings, one side per subject, masks 0 / 1 only."""
    import json
    if not (CACHES[e["id"]] / "records.jsonl").is_file():
        pytest.skip(f"{e['id']} cache not built")
    recs = [json.loads(x) for x in (CACHES[e["id"]] / "records.jsonl").read_text().splitlines()]
    a, vc = e["adapter_args"], e["adapter_args"]["verified_counts"]
    assert dict(Counter(r["split"] for r in recs)) == vc["records"]
    groups: dict[str, set] = {}
    for r in recs:
        groups.setdefault(r["split"], set()).add(r["group"])
    assert {k: len(v) for k, v in groups.items()} == vc["groups"] and groups["holdout"] == HELD[e["id"]]
    assert not groups["train"] & groups["holdout"]
    assert dict(Counter(r["split"] for r in recs if r["mask_labels"] == ["blood vessel"])) == vc["blood vessel"]
    per_volume = Counter(r["relpath"].split(".")[0] for r in recs)
    assert set(per_volume) == set(a["volumes"]) and len(per_volume) == vc["volumes"]
    assert {v: n for v, n in per_volume.items() if n != a["max_slices"]} == SHORT[e["id"]]
    excluded = {v for vs in a["excluded_volumes"].values() for v in vs}
    assert not {m.RECORDING_ID.findall(r["relpath"])[0] for r in recs} & excluded
    assert all(r["group"] == a["volumes"][r["relpath"].split(".")[0]]["subject"] for r in recs)
    assert sum(v["slices"] for v in a["volumes"].values()) == vc["sections_in_volumes"]
    for r in recs[:: max(1, len(recs) // 40)]:                        # a spread of masks: values 0 / 1, the stored size
        lm = np.asarray(Image.open(CACHES[e["id"]] / r["mask"]))
        assert lm.shape == (512, 512) and set(np.unique(lm)) <= {0, 1} and lm.any() and r["size"] == [512, 512]
    manifest = json.loads((CACHES[e["id"]] / "manifest.json").read_text())
    assert manifest["n_errors"] == 0 and manifest["verified"]["ok"] is True
