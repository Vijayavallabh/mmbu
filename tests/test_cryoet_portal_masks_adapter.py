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
    e["adapter_args"].update({"runs": runs or {"TS_0001": RUN}, "min_px": 20, "partial_masks": {},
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


# ---- partial masks (build of 2026-12-07: TS_0001 membrane and six TS_0010 masks are 927 x 927 at level 0 on 928 x 960
# tomograms, origin-anchored; adapter_args.partial_masks) --------------------------------------------------------------------
def narrow_mito(raw: Path, width: int):
    """Rewrite the synthetic mitochondrion mask with `width` level-1 columns (the tomogram has 12), origin-anchored."""
    import shutil
    d = raw / "_fetch" / "s3" / "TS_0001" / "Reconstructions" / "VoxelSpacing13.480" / "Annotations" / "103" / \
        "mitochondrion-1.0_segmentationmask.zarr" / "1"
    shutil.rmtree(d)
    mito = np.zeros((8, 10, width), np.int8)
    mito[:, 2:10, 3:width] = 1
    write_array(d, mito, [4, 8, 8])
    return mito


def test_partial_masks_crop_every_record_of_the_run(tmp_path):
    raw, tomo = make_raw(tmp_path)
    mito = narrow_mito(raw, 10)
    e = entry(partial_masks={"TS_0001": {"size_yx": [20, 20], "objects": ["mitochondrion"], "reason": "test"}})
    recs, st = run(raw, e)
    assert len(recs) == 3 and all(r["size"] == [10, 10] for r in recs) and st["skip:small_or_absent"] == 3
    r = sorted(recs, key=lambda r: r["relpath"])[0]
    mask = np.array(Image.open(r["mask"]))
    assert mask.shape == (10, 10) and np.array_equal(mask, mito[2][:10, :10].astype(np.uint8))
    img = np.array(Image.open(r["image"]))
    mean = tomo[1:4, :10, :10].mean(axis=0)                       # cropped before the window percentiles
    lo, hi = np.percentile(mean, [1, 99])
    want = np.clip((mean - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
    assert img.shape == (10, 10) and np.abs(img.astype(int) - want.astype(int)).max() <= 1


@pytest.mark.parametrize("problem", ["unregistered", "full_shape", "wrong_extent", "unknown_object", "no_objects", "whole"])
def test_partial_masks_drift_raises(tmp_path, problem):
    raw, _ = make_raw(tmp_path)
    if problem != "full_shape":
        narrow_mito(raw, 10)
    part = {"size_yx": [20, 20], "objects": ["mitochondrion"]}
    if problem == "unregistered":
        part = None
    elif problem == "wrong_extent":
        part["size_yx"] = [20, 18]
    elif problem == "unknown_object":
        part["objects"] = ["mitochondrion", "nucleus"]
    elif problem == "no_objects":
        part["objects"] = []
    elif problem == "whole":
        part["size_yx"] = [20, 24]
    e = entry(**({"partial_masks": {"TS_0001": part}} if part else {}))
    with pytest.raises(AdapterError):
        run(raw, e)


def test_registered_partial_masks():
    """The two runs whose ground truth the portal stores at 927 x 927 (level 0) on 928 x 960 tomograms, as read at the build
    (2026-12-07): the objects named are registered for the run, and both are 928 x 960 runs."""
    a = E["adapter_args"]
    part = a["partial_masks"]
    assert set(part) == {"TS_0001", "TS_0010"}
    assert part["TS_0001"]["objects"] == ["membrane"]
    assert part["TS_0010"]["objects"] == ["cytoplasm", "endoplasmic reticulum", "membrane", "nuclear envelope", "nucleus",
                                          "vesicle"]
    for run, p in part.items():
        assert p["size_yx"] == [927, 927] and a["runs"][run]["size_zyx"] == [1000, 928, 960]
        assert set(p["objects"]) <= set(a["runs"][run]["annotations"]) and p["reason"]
    assert part["TS_0010"]["objects"] == sorted(a["runs"]["TS_0010"]["annotations"])


def test_run_zarr_voxel_size_replaces_voxel_A_for_that_run(tmp_path):
    """TS_027 and TS_029 store 13.49 / 26.98 A in their tomograms' .zattrs (the portal metadata and the masks: 13.48); a
    registered zarr_voxel_A lets that run's scale check pass, and only that run's."""
    raw, _ = make_raw(tmp_path, scale=26.98)
    with pytest.raises(AdapterError, match="scale differs"):
        run(raw, entry())
    recs, _ = run(raw, entry(runs={"TS_0001": dict(RUN, zarr_voxel_A=13.49)}))
    assert len(recs) == 3
    a = E["adapter_args"]
    assert {k for k, r in a["runs"].items() if "zarr_voxel_A" in r} == {"TS_027", "TS_029"}
    assert all(r["zarr_voxel_A"] == 13.49 for r in a["runs"].values() if "zarr_voxel_A" in r)


# ---- slice_range 'annotated' (build of 2026-12-07: the lamella fills only a band of each tomogram's depth) ---------------
def band_masks(raw: Path, z0: int, z1: int):
    """Rewrite both synthetic masks so that they hold pixels only in level-1 planes z0..z1 (the tomogram has 8)."""
    import shutil
    rec = raw / "_fetch" / "s3" / "TS_0001" / "Reconstructions" / "VoxelSpacing13.480" / "Annotations"
    mito = np.zeros((8, 10, 12), np.int8)
    mito[z0:z1 + 1, 2:10, 3:12] = 1                               # 72 px per plane in the band
    ves = np.zeros((8, 10, 12), np.int8)
    ves[z1, 0:5, 0:6] = 1                                         # 30 px, last band plane only
    for aid, obj, arr in ((103, "mitochondrion", mito), (104, "vesicle", ves)):
        d = rec / str(aid) / f"{obj}-1.0_segmentationmask.zarr" / "1"
        shutil.rmtree(d)
        write_array(d, arr, [4, 8, 8])


def test_slices_rule():
    assert m.slices(8, [0.25, 0.5, 0.75], None, 20) == [2, 4, 6]
    c = [np.array([0, 0, 0, 30, 72, 72, 10, 0]), np.array([0, 0, 25, 0, 0, 0, 0, 0])]
    assert m.slices(8, [0.25, 0.5, 0.75], c, 20) == [3, 4, 5]     # annotated planes 2..5 (n = 4): 2 + 1, 2 + 2, 2 + 3
    assert m.slices(8, [0.25, 0.5, 0.75], [np.zeros(8, int)], 20) == []


def test_annotated_slices_follow_the_masks(tmp_path):
    raw, _ = make_raw(tmp_path)
    band_masks(raw, 4, 7)
    depth_recs, _ = run(raw, entry(slice_range="depth"))         # fractions of the whole depth: planes 2, 4, 6
    assert sorted(r["relpath"] for r in depth_recs) == ["TS_0001/z0004#mitochondrion", "TS_0001/z0006#mitochondrion"]
    recs, st = run(raw, entry(slice_range="annotated"))           # annotated planes 4..7: 5, 6, 7
    assert sorted(r["relpath"] for r in recs) == ["TS_0001/z0005#mitochondrion", "TS_0001/z0006#mitochondrion",
                                                 "TS_0001/z0007#mitochondrion", "TS_0001/z0007#vesicle"]
    assert all("_annotated" in Path(r["image"]).parent.parent.name for r in recs)


def test_annotated_slices_skip_a_run_without_annotation(tmp_path):
    raw, _ = make_raw(tmp_path)
    band_masks(raw, 4, 7)
    recs, st = run(raw, entry(slice_range="annotated", min_px=100))
    assert recs == [] and st["skip:run_without_annotated_plane"] == 1
    with pytest.raises(AdapterError, match="slice_range"):
        run(raw, entry(slice_range="middle"))


def test_registry_uses_annotated_slices():
    assert E["adapter_args"]["slice_range"] == "annotated" and E["adapter_args"]["slice_fracs"] == [0.25, 0.5, 0.75]
    assert "annotated" in E["tasks"][0]["label_source"]


# ---- the compact cache of the build (numbers only; no image is shown) ---------------------------------------------------
def _cache():
    from data_engine.adapters.core import compact_root
    return compact_root() / "cryoet_pombe_organelles"


@pytest.mark.skipif(not (_cache() / "records.jsonl").is_file(), reason="cryoet_pombe_organelles cache not built")
def test_real_cache_matches_verified_counts():
    """The cache of 2026-12-07 against adapter_args.verified_counts: records, runs and classes per split, one label and a
    binary mask per record, the cropped size of the partial-mask runs, the manifest verified for this configuration."""
    from collections import defaultdict
    from data_engine.adapters.core import compact_config_hash
    recs = [json.loads(x) for x in (_cache() / "records.jsonl").read_text().splitlines()]
    vc = E["adapter_args"]["verified_counts"]
    assert dict(Counter(r["split"] for r in recs)) == vc["records"]
    groups = defaultdict(set)
    for r in recs:
        groups[r["split"]].add(r["group"])
    assert {k: len(v) for k, v in groups.items()} == vc["groups"] and not groups["train"] & groups["holdout"]
    for lab in E["labels"]:
        assert dict(Counter(r["split"] for r in recs if r["labels"] == [lab["native"]])) == vc[lab["native"]]
    for r in recs:
        assert r["mask_values"] == {"1": r["labels"][0]} and r["mask_labels"] == r["labels"] and r["official_split"] == "train"
        run_id = r["group"][len("run_"):]
        assert r["size"] == ([464, 464] if run_id in E["adapter_args"]["partial_masks"] else [480, 464])
    manifest = json.loads((_cache() / "manifest.json").read_text())
    assert manifest["n_errors"] == 0 and manifest["verified"]["ok"] is True
    assert manifest["config_hash"] == compact_config_hash(E) and manifest["records"] == len(recs)
