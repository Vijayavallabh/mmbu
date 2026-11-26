"""CZII CryoET adapter (czii_cryoet_particles): MRC reading, ground-truth guards, slab visibility, box and classification
records on a synthetic tomogram, the one-run holdout, and the registry entry."""
import json
import struct
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import czii_cryoet as m

OBJS = {"ferritin_complex": "ferritin complex", "cytosolic_ribosome": "cytosolic ribosome"}
NX, NY, NZ, VS = 128, 128, 32, 10.0


def write_mrc(path: Path, vol: np.ndarray, voxel: float = VS, mode: int = 2) -> None:
    nz, ny, nx = vol.shape
    h = bytearray(1024)
    struct.pack_into("<4i", h, 0, nx, ny, nz, mode)
    struct.pack_into("<3i", h, 28, nx, ny, nz)
    struct.pack_into("<3f", h, 40, nx * voxel, ny * voxel, nz * voxel)
    struct.pack_into("<3i", h, 64, 1, 2, 3)
    h[208:212] = b"MAP "
    h[212:216] = b"\x44\x44\x00\x00"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(h) + vol.astype("<f4").tobytes())


def make_run(raw: Path, run: str, particles: dict, gt: bool = True, count_off: int = 0) -> None:
    rec = raw / "_fetch/s3" / run / "Reconstructions/VoxelSpacing10.0"
    vol = np.random.default_rng(0).normal(0, 1, (NZ, NY, NX)).astype(np.float32)
    zz, yy, xx = np.mgrid[:NZ, :NY, :NX]
    for obj, pts in particles.items():
        r = {"ferritin_complex": 3.0, "cytosolic_ribosome": 6.0}[obj]
        for x, y, z in pts:
            vol[(xx - x) ** 2 + (yy - y) ** 2 + (zz - z) ** 2 <= r * r] -= 5.0      # dark particles
    write_mrc(rec / f"Tomograms/100/{run}.mrc", vol)
    (rec / "Tomograms/100/tomogram_metadata.json").write_text(json.dumps(
        {"processing": "denoised", "voxel_spacing": VS, "size": {"x": NX, "y": NY, "z": NZ}}))
    for k, (obj, pts) in enumerate(particles.items()):
        d = rec / f"Annotations/{100 + k}"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{obj}-2.0_point.ndjson").write_text("".join(
            json.dumps({"type": "point", "location": {"x": x, "y": y, "z": z}}) + "\n" for x, y, z in pts))
        (d / f"{obj}-2.0.json").write_text(json.dumps({"ground_truth_status": gt, "object_count": len(pts) + count_off,
                                                       "annotation_object": {"name": OBJS[obj]}}))


PARTS = {"ferritin_complex": [(30.0, 30.0, 16.0), (40.0, 30.0, 16.2), (100.0, 100.0, 8.0)],
         "cytosolic_ribosome": [(60.0, 64.0, 16.0), (100.0, 30.0, 24.0)]}


def entry(**args) -> dict:
    a = {"root": "_fetch/s3", "runs": ["TS_1_1"], "voxel_A": VS, "voxel_dir": "10.0", "size_xyz": [NX, NY, NZ],
         "label_values": OBJS, "object_names": OBJS, "radius_A": {"ferritin_complex": 30, "cytosolic_ribosome": 60},
         "expected_points": {"ferritin_complex": 3, "cytosolic_ribosome": 2}, "group_from": r"re:^_fetch/s3/(?P<g>TS_\d+_\d+)/",
         "holdout_frac": 0, "slab": 3, "box_crop": 64, "box_margin": 8, "cls_crop": 32}
    a.update(args)
    return {"id": "czii_cryoet_particles", "adapter": "custom", "adapter_args": a, "source": {"download_group": "czii_cryoet"},
            "split": {"official": {"train": "x"}, "use": ["train"]}, "labels": [{"native": v} for v in OBJS.values()]}


def test_visibility_and_boxes():
    assert m.visibility(0.0, 6.0, 3, 0.5) == (True, True, 6.0)
    strong, vis, r = m.visibility(5.0, 6.0, 3, 0.5)
    assert not strong and vis and abs(r - np.sqrt(36 - 4)) < 1e-9
    assert m.visibility(9.0, 6.0, 3, 0.5)[1] is False
    b, keep = m.box_of(10.0, 10.0, 4.0, 0, 0, 64)
    assert b == [6.0, 6.0, 8.0, 8.0] and keep == 1.0
    b, keep = m.box_of(2.0, 10.0, 4.0, 0, 0, 64)
    assert b == [0.0, 6.0, 6.0, 8.0] and keep == 0.75
    assert m.overlap_share([0, 0, 10, 10], [5, 0, 10, 10]) == 0.5


def test_mrc_header_checks(tmp_path):
    vol = np.zeros((4, 6, 8), np.float32)
    write_mrc(tmp_path / "a.mrc", vol)
    assert m.open_volume(tmp_path / "a.mrc", VS, (8, 6, 4)).shape == (4, 6, 8)
    with pytest.raises(AdapterError, match="voxels"):
        m.open_volume(tmp_path / "a.mrc", VS, (8, 6, 5))
    with pytest.raises(AdapterError, match="voxel"):
        m.open_volume(tmp_path / "a.mrc", 5.0, (8, 6, 4))
    write_mrc(tmp_path / "b.mrc", vol, mode=1)
    with pytest.raises(AdapterError, match="mode"):
        m.open_volume(tmp_path / "b.mrc", VS, (8, 6, 4))


def test_records_boxes_and_classification(tmp_path):
    raw = tmp_path / "raw"
    make_run(raw, "TS_1_1", PARTS)
    st = Counter()
    recs = list(iter_dataset(entry(), raw, tmp_path / "w", st, source="raw"))
    assert recs and {r["official_split"] for r in recs} == {"train"} and {r["group"] for r in recs} == {"TS_1_1"}
    box = [r for r in recs if r["kind"] == "box"]
    cls = [r for r in recs if r["kind"] == "classification"]
    assert box and cls and all(r["detection_ok"] is False and not r["labels"] for r in box)
    for r in box:                                    # every boxed particle is strong in the record's slab
        for b, lab in zip(r["boxes"], r["box_labels"]):
            cx, cy = r["crop_xy"][0] + b[0] + b[2] / 2, r["crop_xy"][1] + b[1] + b[3] / 2
            obj = next(o for o, n in OBJS.items() if n == lab)
            near = [p for p in PARTS[obj] if abs(p[0] - cx) < 4 and abs(p[1] - cy) < 4]
            assert near and all(abs(p[2] - r["z0"]) <= 0.5 * {"ferritin_complex": 3, "cytosolic_ribosome": 6}[obj]
                                for p in near[:1])
        img = np.asarray(Image.open(r["image"]))
        assert img.shape == (64, 64) and img.dtype == np.uint8
    # the two ferritins at z 16 lie 10 px apart: one classification crop (near-duplicate rule) and no ribosome clash
    labs = Counter(r["labels"][0] for r in cls)
    assert labs["cytosolic ribosome"] == 2 and labs["ferritin complex"] == 2
    assert all(np.asarray(Image.open(r["image"])).shape == (32, 32) for r in cls)
    assert st["cls_skipped:near_duplicate"] == 1
    # deterministic: a second run gives the same records and writes nothing new
    st2 = Counter()
    again = list(iter_dataset(entry(), raw, tmp_path / "w", st2, source="raw"))
    assert [r["relpath"] for r in again] == [r["relpath"] for r in recs] and st2["crops_written"] == 0


def test_holdout_by_run(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    make_run(raw, "TS_1_1", PARTS)
    monkeypatch.setattr(Context, "assign", lambda self, g: "holdout" if g == "TS_1_1" else "train")
    recs = list(iter_dataset(entry(holdout_frac=0.5), raw, tmp_path / "w", Counter(), source="raw"))
    assert {r["split"] for r in recs} == {"holdout"}


@pytest.mark.parametrize("breakage", ["not_gt", "count", "extra_run", "expected", "processing"])
def test_guards(tmp_path, breakage):
    raw = tmp_path / "raw"
    make_run(raw, "TS_1_1", PARTS, gt=breakage != "not_gt", count_off=1 if breakage == "count" else 0)
    e = entry()
    if breakage == "extra_run":
        (raw / "_fetch/s3/TS_9_9").mkdir(parents=True)
    elif breakage == "expected":
        e = entry(expected_points={"ferritin_complex": 4, "cytosolic_ribosome": 2})
    elif breakage == "processing":
        meta = raw / "_fetch/s3/TS_1_1/Reconstructions/VoxelSpacing10.0/Tomograms/100/tomogram_metadata.json"
        meta.write_text(json.dumps({"processing": "filtered", "voxel_spacing": VS, "size": {"x": NX, "y": NY, "z": NZ}}))
    with pytest.raises(AdapterError):
        list(iter_dataset(e, raw, tmp_path / "w", Counter(), source="raw"))


def test_registry_entry_agrees_with_the_module():
    from data_engine.registry.ledger import DATASETS
    e = yaml.safe_load((DATASETS / "czii_cryoet_particles.yaml").read_text())
    a = e["adapter_args"]
    assert e["adapter"] == "custom" and e["source"]["download_group"] == "czii_cryoet"
    assert set(a["label_values"].values()) == {lab["native"] for lab in e["labels"]}
    assert set(a["radius_A"]) == set(a["label_values"]) == set(a["expected_points"]) == set(a["object_names"])
    assert sum(a["expected_points"].values()) == 1249 and len(a["runs"]) == 7 and a["holdout_frac"] == 0.2
    assert [t["type"] for t in e["tasks"]] == ["grounded_box", "ungrounded_classification"]
    assert e["split"]["use"] == ["train"] and a["voxel_A"] == 10.012 and a["size_xyz"] == [630, 630, 184]
    ctx = Context(e, Path("/x"), Path("/x"), a)
    held = [r for r in a["runs"] if ctx.assign(r) == "holdout"]
    assert held == ["TS_73_6"]
    assert ctx.group(f"_fetch/s3/TS_73_6/Reconstructions/VoxelSpacing10.012/Tomograms/100/TS_73_6.mrc") == "TS_73_6"
