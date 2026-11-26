"""ULS23 adapter: label zips, the DeepLesion3D official-split guard (a VOI off the training list is never opened), the
holdout namespace, the bone same-scan group check, slice picks and records through the core, and the registry entries."""
import copy
import gzip
import json
import zipfile
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import yaml

from data_engine.adapters.core import Context, iter_dataset
from data_engine.adapters.custom import uls23 as m
from data_engine.registry.ledger import DATASETS

E = {k: yaml.safe_load((DATASETS / f"uls23_{k}_lesion.yaml").read_text()) for k in ("bone", "pancreas", "deeplesion3d")}
MEMBERS = json.loads((m.LISTS / "uls23_members.json").read_text())


def _voi(raw: Path, e: dict, stem: str, offset=(0.0, 0.0, 0.0), seed=0, lesion_at=(10, 10, 6)) -> None:
    a = e["adapter_args"]
    rng = np.random.default_rng(seed)
    img = rng.integers(-200, 300, (32, 32, 16)).astype(np.int16)
    lab = np.zeros(img.shape, np.uint8)
    x, y, z = lesion_at
    lab[x:x + 8, y:y + 8, z - 3:z + 4] = 1
    lab[x + 2:x + 6, y + 2:y + 6, z] = 1
    aff = np.diag([0.8, 0.8, 1.5, 1.0])
    aff[:3, 3] = offset
    (raw / a["images_dir"]).mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(img, aff), raw / a["images_dir"] / f"{stem}.nii.gz")
    (raw / a["labels_dir"]).mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(raw / a["labels_dir"] / f"{stem}.nii.gz.zip", "w") as z:
        z.writestr(f"{stem}.nii.gz", gzip.compress(nib.Nifti1Image(lab, aff).to_bytes()))


def entry(k: str, **over) -> dict:
    e = copy.deepcopy(E[k])
    e["adapter_args"].update(workers=1, min_area=10, **over)
    return e


def test_bone_records_and_same_scan_merge(tmp_path):
    raw = tmp_path / "raw"
    e = entry("bone")
    _voi(raw, e, "bone_00002_lesion_01", seed=1)
    _voi(raw, e, "bone_00007_lesion_01", offset=(8 * 0.8, 0.0, 0.0), seed=1)      # same scan shifted 8 voxels
    _voi(raw, e, "bone_00009_lesion_01", seed=2)                               # same grid, other voxels
    (raw / e["adapter_args"]["images_dir"] / "bone_00011_lesion_01.nii.gz").write_bytes(b"no label: never opened")
    # make bone_00007 an exact shifted copy of bone_00002's voxels on the overlap
    a = e["adapter_args"]
    v2 = nib.load(raw / a["images_dir"] / "bone_00002_lesion_01.nii.gz")
    d2 = np.asanyarray(v2.dataobj)
    d7 = np.zeros_like(d2)
    d7[:-8] = d2[8:]
    nib.save(nib.Nifti1Image(d7, nib.load(raw / a["images_dir"] / "bone_00007_lesion_01.nii.gz").affine),
             raw / a["images_dir"] / "bone_00007_lesion_01.nii.gz")
    st = Counter()
    recs = list(iter_dataset(e, raw, tmp_path / "w", st, source="raw"))
    assert st["skip:no_label"] == 1 and st["group_check_merged"] == 1 and st["vois_sliced"] == 3
    groups = {r["voi"]: r["group"] for r in recs}
    assert groups["bone_00007_lesion_01"] == groups["bone_00002_lesion_01"] == "bone_00002"
    assert groups["bone_00009_lesion_01"] == "bone_00009"
    for r in recs:
        assert r["labels"] == r["box_labels"] == r["mask_labels"] == ["bone lesion"] and len(r["boxes"]) == 1
        assert not r["detection_ok"] and r["ct_window"] in [list(w) for w in a["ct_windows"]]
    per = Counter(r["voi"] for r in recs)
    assert max(per.values()) <= a["max_slices_per_lesion"] and sum(r["msv_ok"] for r in recs) == 3


def test_deeplesion3d_split_guard_and_namespace(tmp_path):
    raw = tmp_path / "raw"
    e = entry("deeplesion3d")
    stems = sorted(MEMBERS["dl3d"])[:2]
    for s in stems:
        _voi(raw, e, s)
    off = "999999_01_01_001_lesion_01"                 # not a DeepLesion official-training key slice
    _voi(raw, e, off)
    (raw / e["adapter_args"]["images_dir"] / f"{off}.nii.gz").write_bytes(b"never opened")
    st = Counter()
    recs = list(iter_dataset(e, raw, tmp_path / "w", st, source="raw"))
    assert st["skipped_split:test"] == 1 and {r["voi"] for r in recs} == set(stems)
    ns = Context({"id": "deeplesion_lesion"}, raw, raw, e["adapter_args"])
    for r in recs:
        info = MEMBERS["dl3d"][r["voi"]]
        assert r["group"] == r["voi"][:6] == info["patient"] and r["split"] == ns.assign(r["group"])
        assert r["ct_window"] == [float(x) for x in info["window"]] and r["deeplesion_key"] == m.dl_key(r["voi"])


def test_released_4d_float_vois_and_the_hu_offset_rule(tmp_path):
    """The released VOIs and masks are float32 (x, y, z, 1); a VOI with minimum >= 0 stores HU + 1024 (measured
    2026-11-26), one with a negative minimum is HU. Same lesion and window either way."""
    raw = tmp_path / "raw"
    e = entry("pancreas", ct_windows=[[40, 400]])                     # one window: both VOIs must render identically
    a = e["adapter_args"]
    rng = np.random.default_rng(3)
    hu = rng.integers(-1000, 400, (32, 32, 16)).astype(np.float32)
    lab = np.zeros(hu.shape, np.float32)
    lab[8:20, 8:20, 4:10] = 1
    aff = np.diag([0.8, 0.8, 1.5, 1.0])
    (raw / a["images_dir"]).mkdir(parents=True)
    (raw / a["labels_dir"]).mkdir(parents=True)
    for stem, vals, mask in (("diag_pancreas_0004_lesion_01", hu, lab[..., None]),
                             ("diag_pancreas_0009_lesion_01", hu + 1024, lab)):     # some masks lack the time axis
        nib.save(nib.Nifti1Image(vals[..., None], aff), raw / a["images_dir"] / f"{stem}.nii.gz")
        with zipfile.ZipFile(raw / a["labels_dir"] / f"{stem}.nii.gz.zip", "w") as z:
            z.writestr(f"{stem}.nii.gz", gzip.compress(nib.Nifti1Image(mask, aff).to_bytes()))
    st = Counter()
    recs = list(iter_dataset(e, raw, tmp_path / "w", st, source="raw"))
    assert st["hu_offset_1024"] == 1 and st["hu_as_stored"] == 1 and st["vois_sliced"] == 2 and not st["skip:not_3d"]
    assert st["mask_without_time_axis"] == 1 and not st["skip:shape_or_affine_mismatch"]
    by = {(r["voi"].split("_")[2], r["z"]): r for r in recs}
    assert {z for _, z in by} and all(r["labels"] == ["pancreas lesion"] for r in recs)
    from PIL import Image
    for (voi, z), r in by.items():                                     # both VOIs render to the same pixels
        twin = by[("0009" if voi == "0004" else "0004", z)]
        assert np.array_equal(np.asarray(Image.open(r["image"])), np.asarray(Image.open(twin["image"])))
    assert m.vol3(np.zeros((2, 2, 2, 3))) is None and m.to_hu(np.zeros(3, np.float32), None, Counter()).max() == 0


def test_label_zip_member_guard(tmp_path):
    p = tmp_path / "x.nii.gz.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("other.nii.gz", b"")
    with pytest.raises(Exception, match="unexpected members"):
        m.load_label(p, "x")


def test_registry_entries_agree_with_the_module():
    assert MEMBERS["counts"]["ULS23_Radboudumc_Bone:selected"] == 697
    assert MEMBERS["counts"]["ULS23_Radboudumc_Pancreas:selected"] == 120
    assert MEMBERS["counts"]["ULS23_DeepLesion3D:selected"] == 493 == len(MEMBERS["dl3d"])
    train = set(json.loads((m.LISTS / "deeplesion_lesion_members.json").read_text())["members"])
    assert all(m.dl_key(s) in train for s in MEMBERS["dl3d"])
    for k, e in E.items():
        a = e["adapter_args"]
        assert e["adapter"] == "custom" and e["source"]["download_group"] == "uls23" and a["mode"] == k
        assert m.SUBSET[k] in a["images_dir"] and m.SUBSET[k] in a["labels_dir"] and len(e["labels"]) == 1
        assert e["split"]["use"] == ["train"] and [t["type"] for t in e["tasks"]] == ["grounded_mask", "grounded_box"]
    assert E["deeplesion3d"]["adapter_args"]["holdout_namespace"] == "deeplesion_lesion"
    assert E["bone"]["adapter_args"]["group_check"] and not E["pancreas"]["adapter_args"].get("group_check")
