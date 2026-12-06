"""CryoET Data Portal mask adapter (cryoet_pombe_organelles): blosc zarr v2 planes, level shape and scale checks, run and
annotation folders against the registry, slab/window images, one-label grounded_mask records, the registry entry, the
ledger row and the fetch_config include_keys, on a synthetic OME-Zarr release; a real-data check when it is on disk."""
import copy
import csv
import fnmatch
import json
from collections import Counter
from pathlib import Path

import numcodecs
import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset, raw_available
from data_engine.adapters.custom import cryoet_portal_masks as m
from data_engine.download import raw_dir
from data_engine.fetchers import load_config
from data_engine.registry.ledger import DATASETS, LEDGER, terms_hash

E = yaml.safe_load((DATASETS / "cryoet_pombe_organelles.yaml").read_text())
BLOSC = {"id": "blosc", "cname": "lz4", "clevel": 5, "shuffle": 1, "blocksize": 0}
RUN = {"dataset": 10001, "size_zyx": [16, 20, 24], "annotations": {"mitochondrion": 103, "vesicle": 104}}


def write_array(d: Path, arr: np.ndarray, chunks, compressor=BLOSC):
    d.mkdir(parents=True, exist_ok=True)
    meta = {"chunks": list(chunks), "compressor": compressor, "dimension_separator": "/", "dtype": arr.dtype.str,
            "fill_value": 0, "filters": None, "order": "C", "shape": list(arr.shape), "zarr_format": 2}
    (d / ".zarray").write_text(json.dumps(meta))
    codec = numcodecs.get_codec(compressor) if compressor else None
    for z in range(0, arr.shape[0], chunks[0]):
        for y in range(0, arr.shape[1], chunks[1]):
            for x in range(0, arr.shape[2], chunks[2]):
                block = np.zeros(chunks, arr.dtype)
                part = arr[z:z + chunks[0], y:y + chunks[1], x:x + chunks[2]]
                block[:part.shape[0], :part.shape[1], :part.shape[2]] = part
                if not block.any():
                    continue
                f = d / str(z // chunks[0]) / str(y // chunks[1]) / str(x // chunks[2])
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(codec.encode(block.tobytes()) if codec else block.tobytes())


def make_raw(tmp: Path, run="TS_0001", r=RUN, scale=26.96):
    raw = tmp / "raw"
    rec = raw / "_fetch" / "s3" / run / "Reconstructions" / "VoxelSpacing13.480"
    shape = [s // 2 for s in r["size_zyx"]]                       # level 1
    tomo = np.random.default_rng(0).normal(size=shape).astype("<f4")
    g = rec / "Tomograms" / "100" / f"{run}.zarr"
    write_array(g / "1", tomo, [4, 8, 8])
    (g / ".zattrs").write_text(json.dumps({"multiscales": [{"datasets": [
        {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [13.48] * 3}]},
        {"path": "1", "coordinateTransformations": [{"type": "scale", "scale": [scale] * 3}]}]}]}))
    mito = np.zeros(shape, np.int8)
    mito[:, 2:10, 3:12] = 1                                       # 72 px per plane (8 rows x 9 columns)
    ves = np.zeros(shape, np.int8)
    ves[:, 0:2, 0:2] = 1                                          # 4 px: below min_px
    for obj, arr in (("mitochondrion", mito), ("vesicle", ves)):
        aid = r["annotations"][obj]
        write_array(rec / "Annotations" / str(aid) / f"{obj}-1.0_segmentationmask.zarr" / "1", arr, [4, 8, 8])
    (raw / "download_log.jsonl").write_text("{}\n")
    return raw, tomo


def entry(runs=None, **over):
    e = copy.deepcopy(E)
    e["labels"] = [lab for lab in e["labels"] if lab["native"] in ("mitochondrion", "vesicle")]
    e["adapter_args"].update({"runs": runs or {"TS_0001": RUN}, "min_px": 20,
                              "object_files": {"mitochondrion": "mitochondrion", "vesicle": "vesicle"}})
    e["adapter_args"].update(over)
    return e


def run(raw: Path, e):
    stats = Counter()
    return list(iter_dataset(e, raw, raw.parent / "work", stats, source="raw")), stats


def test_records_masks_and_slab(tmp_path):
    raw, tomo = make_raw(tmp_path)
    recs, st = run(raw, entry())
    assert len(recs) == 3 and {r["labels"][0] for r in recs} == {"mitochondrion"} and st["skip:small_or_absent"] == 3
    r = sorted(recs, key=lambda r: r["relpath"])[0]
    assert r["relpath"] == "TS_0001/z0002#mitochondrion" and r["mask_values"] == {"1": "mitochondrion"}
    assert r["group"] == "run_TS_0001" and r["size"] == [12, 10] and r["official_split"] == "train"
    mask = np.array(Image.open(r["mask"]))
    assert mask.sum() == 72 and mask[2:10, 3:12].all()
    img = np.array(Image.open(r["image"]))
    mean = tomo[1:4].mean(axis=0)                                 # slab of 3 planes centred on z = 2
    lo, hi = np.percentile(mean, [1, 99])
    want = np.clip((mean - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
    assert img.shape == (10, 12) and np.abs(img.astype(int) - want.astype(int)).max() <= 1


def test_plane_reader_matches_the_array(tmp_path):
    arr = (np.arange(5 * 9 * 11) % 97).astype("<f4").reshape(5, 9, 11)
    write_array(tmp_path / "a", arr, [2, 4, 4])
    meta = m.zmeta(tmp_path / "a")
    for z in range(5):
        assert np.array_equal(m.read_plane(tmp_path / "a", meta, z), arr[z])


@pytest.mark.parametrize("problem", ["extra_run", "missing_run", "shape", "scale", "mask_missing", "extra_annotation",
                                     "compressor", "natives", "object_files"])
def test_drift_raises(tmp_path, problem):
    raw, _ = make_raw(tmp_path, scale=40.0 if problem == "scale" else 26.96)
    rec = raw / "_fetch" / "s3" / "TS_0001" / "Reconstructions" / "VoxelSpacing13.480"
    e = entry()
    if problem == "extra_run":
        (raw / "_fetch" / "s3" / "TS_0099").mkdir()
    elif problem == "missing_run":
        e = entry(runs={"TS_0001": RUN, "TS_0002": RUN})
    elif problem == "shape":
        e = entry(runs={"TS_0001": dict(RUN, size_zyx=[16, 20, 26])})
    elif problem == "mask_missing":
        import shutil
        shutil.rmtree(rec / "Annotations" / "104")
    elif problem == "extra_annotation":
        (rec / "Annotations" / "117").mkdir()
    elif problem == "compressor":
        p = rec / "Annotations" / "103" / "mitochondrion-1.0_segmentationmask.zarr" / "1" / ".zarray"
        p.write_text(p.read_text().replace('"blosc"', '"zstd"'))
    elif problem == "natives":
        e["labels"] = e["labels"][:1]
    elif problem == "object_files":
        e["adapter_args"]["object_files"] = {"mitochondrion": "mitochondrion"}
    with pytest.raises(AdapterError):
        run(raw, e)


def test_no_usable_split_reads_nothing(tmp_path, monkeypatch):
    raw, _ = make_raw(tmp_path)
    e = entry()
    e["split"]["use"] = ["val"]
    monkeypatch.setattr(m, "check_run", lambda *a: pytest.fail("the release was read"))
    assert list(iter_dataset(e, raw, tmp_path / "work", Counter(), source="raw")) == []


def test_registry_entry():
    a = E["adapter_args"]
    assert E["adapter"] == "custom" and a["module"] == "data_engine.adapters.custom.cryoet_portal_masks"
    assert E["source"]["download_group"] == "cryoet_pombe" and E["split"]["use"] == ["train"]
    assert sorted(r["ref"] for r in E["source"]["download"]) == ["s3://cryoet-data-portal-public/10000/",
                                                                 "s3://cryoet-data-portal-public/10001/"]
    assert len(a["runs"]) == 20 and sum(len(r["annotations"]) for r in a["runs"].values()) == 128
    natives = {lab["native"] for lab in E["labels"]}
    assert natives == set(a["object_files"]) == {o for r in a["runs"].values() for o in r["annotations"]}
    ids = {}
    for r in a["runs"].values():
        for o, i in r["annotations"].items():
            assert ids.setdefault(o, i) == i                       # one ground-truth annotation id per object
    assert E["license"]["tier"] == "A" and E["license"]["needs_human"].startswith("(0) LEDGER STAMP PENDING")
    assert all(lab["provenance"] for lab in E["labels"]) and E["mmbu_source_risk"] == "possible_source"


def test_ledger_row_matches_the_registry_and_is_not_agent_stamped():
    with open(LEDGER, newline="") as f:
        row = {r["dataset_id"]: r for r in csv.DictReader(f)}["cryoet_pombe_organelles"]
    assert row["terms_hash"] == terms_hash(E) and row["tier"] == "A"
    assert row["status"] == "pending" or (row["approved_by"] and row["approved_date"])


def test_include_keys_select_only_the_registered_level_and_annotations():
    keys = load_config()["cryoet_pombe"]["s3"]["include_keys"]
    a = E["adapter_args"]
    rec = "TS_0001/Reconstructions/VoxelSpacing13.480/"
    want = [rec + "Tomograms/100/TS_0001.zarr/.zattrs", rec + "Tomograms/100/TS_0001.zarr/1/.zarray",
            rec + "Tomograms/100/TS_0001.zarr/1/0/1/1", rec + "Annotations/103/mitochondrion-1.0_segmentationmask.zarr/1/0/0/0"]
    never = [rec + "Tomograms/100/TS_0001.zarr/0/0/0/0", rec + "Tomograms/100/TS_0001.mrc",
             rec + "Tomograms/101/TS_0001.zarr/1/0/0/0", rec + "Annotations/103/mitochondrion-1.0_segmentationmask.zarr/0/0/0/0",
             rec + "Annotations/122/mitochondrion-1.0_segmentationmask.zarr/1/0/0/0",
             rec + "Annotations/115/membrane-1.0_segmentationmask.zarr/1/0/0/0", "TS_0001/Frames/a.tiff"]
    assert all(any(fnmatch.fnmatchcase(k, p) for p in keys) for k in want)
    assert not any(fnmatch.fnmatchcase(k, p) for k in never for p in keys)
    for o, stem in a["object_files"].items():
        (i,) = {r["annotations"][o] for r in a["runs"].values() if o in r["annotations"]}
        assert any(p.endswith(f"Annotations/{i}/{stem}-1.0_segmentationmask.zarr/1/*") for p in keys)


RAW = raw_dir(E)


@pytest.mark.skipif(not raw_available(RAW) or not (RAW / "_fetch" / "s3").is_dir(), reason="cryo-ET subset not on disk")
def test_real_layout():
    ctx = Context(E, RAW, RAW.parent / f"{RAW.name}__work", E["adapter_args"])
    for run, r in E["adapter_args"]["runs"].items():
        m.check_run(ctx, run, r)


def test_excluded_ground_truth_is_documented_and_never_fetched():
    """Deposition 10000 holds 132 ground-truth masks in 14 classes (live GraphQL API, 2026-12-06): 129 in 13 classes on
    the 20 DS-10000/10001 runs and 3 'actin filament' masks on DS-10002 runs. The registry uses 128 in 12 classes and
    documents the 129th on the 20 runs ('membrane-enclosed lumen', TS_0008, annotation 113) as excluded."""
    a = E["adapter_args"]
    ex = a["excluded_ground_truth"]
    assert ex == {"TS_0008": {"membrane-enclosed lumen": {"annotation": 113, "reason": ex["TS_0008"]["membrane-enclosed lumen"]["reason"]}}}
    assert "membrane-enclosed lumen" not in a["runs"]["TS_0008"]["annotations"] and "membrane-enclosed lumen" not in a["object_files"]
    n_registered = sum(len(r["annotations"]) for r in a["runs"].values())
    n_excluded = sum(len(v) for v in ex.values())
    assert (n_registered, n_excluded) == (128, 1) and len(a["object_files"]) + n_excluded == 13
    keys = load_config()["cryoet_pombe"]["s3"]["include_keys"]
    lumen = "TS_0008/Reconstructions/VoxelSpacing13.480/Annotations/113/membrane_enclosed_lumen-1.0_segmentationmask.zarr/1/0/0/0"
    assert not any(fnmatch.fnmatchcase(lumen, p) for p in keys)
    nh = " ".join(E["license"]["needs_human"].split())
    assert "132 ground-truth masks in 14 classes" in nh and "129 ground-truth masks in 13 classes are on the 20" in nh
    assert "'actin filament' masks on DS-10002 runs 00004, 00011 and 00012" in nh and "128 masks in 12 classes are registered" in nh
    assert {r["dataset"] for r in a["runs"].values()} == {10000, 10001} and len(a["runs"]) == 20
