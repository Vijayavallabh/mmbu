"""OpenOrganelle / CellMap adapter (openorganelle_cosem_human_cells, openorganelle_cosem_mouse_tissue): zstd zarr v2 chunk
reading, crop geometry checks (voxel size, EM offset, shape, bounds), class folders against the registry, one-label
grounded_mask records with unknown (255) pixels left out, the member-list selection, both registry entries, their ledger
rows and the fetch_config guard, on a synthetic release; a real-data check when the release is on disk."""
import copy
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset, raw_available
from data_engine.adapters.custom import openorganelle_cellmap as m
from data_engine.download import raw_dir
from data_engine.fetch_lists import openorganelle_cellmap_members as fl
from data_engine.fetchers import load_config
from data_engine.registry.ledger import DATASETS, LEDGER, terms_hash

IDS = ("openorganelle_cosem_human_cells", "openorganelle_cosem_mouse_tissue")
E = {i: yaml.safe_load((DATASETS / f"{i}.yaml").read_text()) for i in IDS}
DS = "jrc_test-1"
CROP = {"dataset": DS, "label_scale": "s1", "raw_scale": "s0", "voxel_nm": [8.0, 8.0, 8.0], "shape": [8, 12, 10],
        "raw_start": [4, 6, 2], "raw_chunks": [4, 8, 8], "classes": ["mito", "er"]}


def write_array(d: Path, arr: np.ndarray, chunks, compressor="zstd", skip_zero=True):
    d.mkdir(parents=True, exist_ok=True)
    meta = {"chunks": list(chunks), "compressor": {"id": compressor, "level": 3}, "dimension_separator": "/", "dtype": "|u1",
            "fill_value": 0, "filters": None, "order": "C", "shape": list(arr.shape), "zarr_format": 2}
    (d / ".zarray").write_text(json.dumps(meta))
    codec = pa.Codec("zstd")
    for z in range(0, arr.shape[0], chunks[0]):
        for y in range(0, arr.shape[1], chunks[1]):
            for x in range(0, arr.shape[2], chunks[2]):
                block = np.zeros(chunks, np.uint8)
                part = arr[z:z + chunks[0], y:y + chunks[1], x:x + chunks[2]]
                block[:part.shape[0], :part.shape[1], :part.shape[2]] = part
                if skip_zero and not block.any():
                    continue                                   # a missing chunk = the fill value
                f = d / str(z // chunks[0]) / str(y // chunks[1]) / str(x // chunks[2])
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(codec.compress(block.tobytes(), asbytes=True))


def zattrs(d: Path, levels: dict):
    d.mkdir(parents=True, exist_ok=True)
    ds = [{"path": p, "coordinateTransformations": [{"type": "scale", "scale": s}, {"type": "translation", "translation": t}]}
          for p, (s, t) in levels.items()]
    (d / ".zattrs").write_text(json.dumps({"multiscales": [{"datasets": ds}]}))


def make_raw(tmp: Path, crop=CROP):
    raw = tmp / "raw"
    root = raw / m.PREFIX / DS / f"{DS}.zarr" / "recon-1"
    em = (np.arange(16 * 24 * 16) % 251).astype(np.uint8).reshape(16, 24, 16)
    write_array(root / "em" / "fibsem-uint8" / "s0", em, crop["raw_chunks"], skip_zero=False)
    zattrs(root / "em" / "fibsem-uint8", {"s0": ([8.0, 8.0, 8.0], [10.0, 20.0, 30.0])})
    shape = crop["shape"]
    t = [10.0 + 8.0 * crop["raw_start"][0], 20.0 + 8.0 * crop["raw_start"][1], 30.0 + 8.0 * crop["raw_start"][2]]
    lab = root / "labels" / "groundtruth" / "crop7"
    mito = np.zeros(shape, np.uint8)
    mito[:, 2:10, 1:9] = 3                                       # instance id 3: 64 px per slice
    mito[:, 0, :] = 255                                          # unknown row: never part of the mask
    er = np.zeros(shape, np.uint8)
    er[:, 0:2, 0:3] = 1                                          # 6 px per slice: below min_px
    for cls, arr in (("mito", mito), ("er", er)):
        write_array(lab / cls / "s1", arr, [4, 4, 4])
        zattrs(lab / cls, {"s0": ([4.0, 4.0, 4.0], [0, 0, 0]), "s1": ([8.0, 8.0, 8.0], t)})
    (raw / "download_log.jsonl").write_text("{}\n")
    return raw, em


def entry(**over):
    e = copy.deepcopy(E[IDS[0]])
    e["labels"] = [lab for lab in e["labels"] if lab["native"] in ("mito", "er")]
    e["adapter_args"]["crops"] = {"7": dict(CROP, **over)}
    e["adapter_args"]["min_px"] = 20
    return e


def run(raw: Path, e):
    stats = Counter()
    return list(iter_dataset(e, raw, raw.parent / "work", stats, source="raw")), stats


def test_records_masks_and_em_plane(tmp_path):
    raw, em = make_raw(tmp_path)
    recs, st = run(raw, entry())
    assert len(recs) == 3 and {r["labels"][0] for r in recs} == {"mito"} and st["skip:small_or_absent"] == 3
    r = sorted(recs, key=lambda r: r["relpath"])[0]
    assert r["relpath"] == "crop7/z0002#mito" and r["mask_values"] == {"1": "mito"} and r["mask_labels"] == ["mito"]
    assert r["group"] == f"volume_{DS}" and r["size"] == [10, 12] and r["official_split"] == "train"
    img = np.array(Image.open(r["image"]))
    assert np.array_equal(img, em[4 + 2, 6:18, 2:12])           # label voxel + raw_start = EM voxel
    mask = np.array(Image.open(r["mask"]))
    assert mask.sum() == 64 and mask[0].sum() == 0 and set(np.unique(mask)) == {0, 1}


@pytest.mark.parametrize("problem", ["class_missing", "class_extra", "shape", "offset", "voxel", "compressor", "bounds",
                                     "natives", "no_crop", "em_chunk_missing"])
def test_drift_raises(tmp_path, problem):
    raw, _ = make_raw(tmp_path)
    lab = raw / m.PREFIX / DS / f"{DS}.zarr" / "recon-1" / "labels" / "groundtruth" / "crop7"
    e = entry()
    if problem == "class_missing":
        e = entry(classes=["mito", "er", "golgi"])
        e["labels"].append(dict(e["labels"][0], native="golgi"))
    elif problem == "class_extra":
        (lab / "ves").mkdir()
    elif problem == "shape":
        e = entry(shape=[8, 12, 11])
    elif problem == "offset":
        e = entry(raw_start=[4, 6, 3])
    elif problem == "voxel":
        e = entry(voxel_nm=[4.0, 8.0, 8.0])
    elif problem == "compressor":
        p = lab / "mito" / "s1" / ".zarray"
        p.write_text(p.read_text().replace('"zstd"', '"blosc"'))
    elif problem == "bounds":
        e = entry(raw_start=[12, 6, 2])
        for cls in ("mito", "er"):
            p = lab / cls / ".zattrs"
            p.write_text(p.read_text().replace("42.0", "106.0"))     # keep the translation consistent with the new start
    elif problem == "natives":
        e["labels"] = e["labels"][:1]
    elif problem == "em_chunk_missing":
        (raw / m.PREFIX / DS / f"{DS}.zarr" / "recon-1" / "em" / "fibsem-uint8" / "s0" / "1" / "1" / "0").unlink()
    else:
        import shutil
        shutil.rmtree(lab)
    with pytest.raises(AdapterError):
        run(raw, e)


def test_no_usable_split_reads_nothing(tmp_path, monkeypatch):
    raw, _ = make_raw(tmp_path)
    e = entry()
    e["split"]["use"] = ["val"]
    monkeypatch.setattr(m, "check_crop", lambda *a: pytest.fail("the release was read"))
    assert list(iter_dataset(e, raw, tmp_path / "work", Counter(), source="raw")) == []


def test_member_selection():
    P = fl.P
    em = f"{P}/{DS}/{DS}.zarr/recon-1/em/fibsem-uint8/"
    lab = f"{P}/{DS}/{DS}.zarr/recon-1/labels/groundtruth/crop7/"
    names = {em + ".zattrs", em + "s0/.zarray", em + "s0/1/0/0", em + "s0/1/1/0", em + "s0/9/9/9", em + "s1/1/0/0",
             lab + "mito/.zattrs", lab + "mito/s1/.zarray", lab + "mito/s1/0/0/0", lab + "mito/s1/", lab + "mito/s0/0/0/0",
             lab + "er/.zattrs", lab + "er/s1/.zarray", lab + "ves/s1/.zarray"}
    keep = fl.select(names, {"7": CROP})
    assert em + "s0/1/0/0" in keep and em + "s0/1/1/0" in keep and em + "s0/9/9/9" not in keep and em + "s1/1/0/0" not in keep
    assert lab + "mito/s1/0/0/0" in keep and lab + "mito/s0/0/0/0" not in keep and lab + "mito/s1/" not in keep
    assert not any("/ves/" in n for n in keep)
    with pytest.raises(ValueError):
        fl.select(names - {lab + "er/s1/.zarray"}, {"7": CROP})


def test_registry_entries():
    crops = {}
    for i, e in E.items():
        a = e["adapter_args"]
        assert e["adapter"] == "custom" and e["source"]["download_group"] == "openorganelle_cellmap" and e["split"]["use"] == ["train"]
        assert {c for v in a["crops"].values() for c in v["classes"]} == {lab["native"] for lab in e["labels"]}
        assert all(lab["provenance"] for lab in e["labels"]) and e["license"]["tier"] == "A"
        assert e["license"]["needs_human"].startswith("(0) LEDGER STAMP PENDING") and e["mmbu_source_risk"] == "possible_source"
        assert a["group_members_sha256"] == E[IDS[0]]["adapter_args"]["group_members_sha256"]
        assert e["source"]["download"] == E[IDS[0]]["source"]["download"]
        assert not set(crops) & set(a["crops"])
        crops.update(a["crops"])
    assert len(crops) == 28 and len({v["dataset"] for v in crops.values()}) == 8
    assert E[IDS[0]]["metadata"]["specimen"] == "homo sapiens" and E[IDS[1]]["metadata"]["specimen"] == "mus musculus"
    assert not any(v["dataset"].startswith(("jrc_ut21", "jrc_cos7")) for v in crops.values())


def test_ledger_rows_match_the_registry_and_are_not_agent_stamped():
    with open(LEDGER, newline="") as f:
        rows = {r["dataset_id"]: r for r in csv.DictReader(f)}
    for i, e in E.items():
        row = rows[i]
        assert row["terms_hash"] == terms_hash(e) and row["tier"] == "A"
        assert row["status"] == "pending" or (row["approved_by"] and row["approved_date"])


def test_fetch_config_guard():
    x = load_config()["openorganelle_cellmap"]["extract"]
    assert x["include_from"] == "fetch_lists/openorganelle_cellmap_members.json" and x["range_members"] is True


@pytest.mark.parametrize("eid", IDS)
def test_real_layout(eid):
    e = E[eid]
    raw = raw_dir(e)
    if not raw_available(raw) or not (raw / m.PREFIX).is_dir():
        pytest.skip("CellMap crops not on disk")
    ctx = Context(e, raw, raw.parent / f"{raw.name}__work", e["adapter_args"])
    for crop, c in e["adapter_args"]["crops"].items():
        m.check_crop(ctx, str(crop), c)
