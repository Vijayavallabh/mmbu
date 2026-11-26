import fnmatch
import io
import tarfile
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

import data_engine.decontam.build_reference_hashes as B
from data_engine.decontam.hashing import DIHEDRAL
from data_engine.decontam.index import RefIndex


def test_local_test_split_hashes_only_test_images(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    (raw / "images").mkdir(parents=True)
    (raw / "_downloads").mkdir()
    names = ["a_000.png", "b_000.png", "c_000.png"]
    for i, n in enumerate(names):
        Image.new("L", (64, 64), 40 * (i + 1)).save(raw / "images" / n)
    (raw / "_downloads" / "train_val_list.txt").write_text("a_000.png\n")
    (raw / "_downloads" / "table.csv").write_text("Image Index,Finding Labels\n" + "".join(f"{n},No Finding\n" for n in names))
    monkeypatch.setitem(B.TEST_SPLIT_SETS, "toy_test", ("local", str(raw), "images", "_downloads/train_val_list.txt",
                                                        "_downloads/table.csv"))
    res = B.build_test_split("toy_test", scratch_root=tmp_path / "scratch", out_dir=tmp_path / "out")
    assert res["listed"] == 2 and res["images"] == 2                 # b and c only; a is train/val
    assert len(RefIndex.load([tmp_path / "out" / "toy_test.npz"])) > 0


def test_required_sets_include_test_split_sets():
    from data_engine.build_shards import required_reference_sets
    assert {"chestx_det_test", "nih_cxr14_test", "msd01_test"} <= required_reference_sets()


# ---- 'volumes' sets (MSD Task01 imagesTs) ------------------------------------------------------------------------------
LPS = np.array([[-1.0, 0, 0, 0], [0, -1.0, 0, 23.0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]])   # BraTS-like axis codes L, P, S


def _volume(path: Path, channels: int = 2) -> np.ndarray:
    """A 48 x 48 x 6 x channels volume: 1,600 brain pixels on slices 1-3, a 20-pixel blob on slice 4, slices 0 and 5
    empty."""
    import nibabel as nib
    rng = np.random.default_rng(len(path.name))
    v = np.zeros((48, 48, 6, channels), np.float32)
    v[4:44, 4:44, 1:4, :] = rng.uniform(50, 900, (40, 40, 3, channels))
    v[5:9, 5:10, 4, :] = 300.0
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(v, LPS), str(path))
    return v


def test_volume_slices_render_like_the_brats_adapter(tmp_path):
    import nibabel as nib
    from data_engine.adapters.custom import brats2021 as m
    v = _volume(tmp_path / "BRATS_900.nii.gz")
    got = dict(B.volume_slices(tmp_path / "BRATS_900.nii.gz"))
    assert sorted(got) == [f"BRATS_900.nii.gz:c{c}:z{z}" for c in range(2) for z in (1, 2, 3)]    # z4: 20 px only
    ras = nib.orientations.apply_orientation(v, nib.orientations.io_orientation(LPS))
    for c in range(2):
        brain = ras[..., c][ras[..., c] != 0]
        lo, hi = (float(np.percentile(brain, q)) for q in B.VOLUME_WINDOW)
        for z in (1, 2, 3):
            want = m.to_uint8(m.display(ras[:, :, z, c]), lo, hi)       # the adapter's display and 8-bit mapping
            assert np.array_equal(np.asarray(got[f"BRATS_900.nii.gz:c{c}:z{z}"]), want)
    assert len(dict(B.volume_slices(tmp_path / "BRATS_900.nii.gz", min_brain=20))) == 8          # z4 counts now


def test_volume_test_split_hashes_every_brain_slice(tmp_path, monkeypatch):
    folder = tmp_path / "raw" / "toy" / "_reference_only" / "toy_test"
    for n in ("BRATS_900", "BRATS_901"):
        _volume(folder / "Task" / "imagesTs" / f"{n}.nii.gz")
    _volume(folder / "Task" / "imagesTr" / "BRATS_001.nii.gz")           # not matched by the glob: never hashed
    monkeypatch.setitem(B.TEST_SPLIT_SETS, "toy_vol", ("volumes", "toy", str(folder), "Task/imagesTs/BRATS_*.nii.gz"))
    monkeypatch.setattr(B, "VOLUME_WORKERS", 2)                          # default min_brain: z4 (20 px) is not hashed
    res = B.build_test_split("toy_vol", scratch_root=tmp_path / "scratch", out_dir=tmp_path / "out")
    assert res["files"] == 2 and res["images"] == 2 * 2 * 3 and res["unreadable"] == 0
    idx = RefIndex.load([tmp_path / "out" / "toy_vol.npz"])
    # raw + depad variants + the 7 non-identity dihedral transforms of the raw slice (VOLUME_DIHEDRAL_BASES)
    assert len(idx) == (2 + 7) * res["images"] and set(idx.ref_set.tolist()) == {"toy_vol"}
    assert len(set(idx.ref_id.tolist())) == res["images"] and all(len(r) == 16 for r in idx.ref_id.tolist())
    (folder / "Task" / "imagesTs" / "BRATS_902.nii.gz").write_bytes(b"not a volume")
    assert B.build_test_split("toy_vol", out_dir=tmp_path / "out")["unreadable"] == 1
    monkeypatch.setitem(B.TEST_SPLIT_SETS, "toy_none", ("volumes", "toy", str(folder), "nothing/*.nii.gz"))
    with pytest.raises(FileNotFoundError, match="force-released"):
        B.build_test_split("toy_none", out_dir=tmp_path / "out")


def test_msd01_test_is_received_reference_only():
    """msd01_test reads MSD Task01's imagesTs from a folder that data_engine.download fills (fetch_config extract.into)
    and that the msd_task01_braintumour adapter never globs; only imagesTs members are written there."""
    from data_engine.download import RAW, _wanted, extract_dest
    from data_engine.registry.ledger import DATASETS
    kind, ds_id, folder, pattern = B.TEST_SPLIT_SETS["msd01_test"]
    assert kind == "volumes" and ds_id == "msd_task01_braintumour"
    group = RAW / ds_id
    cfg = yaml.safe_load((Path(B.__file__).resolve().parents[1] / "fetch_config.yaml").read_text())[ds_id]
    assert extract_dest(group, "Task01_BrainTumour.tar", cfg["extract"]) == Path(folder)
    member = "Task01_BrainTumour/imagesTs/BRATS_485.nii.gz"
    adapter_glob = yaml.safe_load((DATASETS / f"{ds_id}.yaml").read_text())["adapter_args"]["images"]
    rel = (Path(folder) / member).relative_to(group).as_posix()
    assert fnmatch.fnmatch(member, adapter_glob) and not fnmatch.fnmatch(rel, adapter_glob)    # outside the adapter
    assert fnmatch.fnmatch(member, pattern)
    excl = cfg["extract"]["exclude"]
    for name in ("Task01_BrainTumour/imagesTr/BRATS_001.nii.gz", "Task01_BrainTumour/labelsTr/BRATS_001.nii.gz",
                 "Task01_BrainTumour/imagesTr", "Task01_BrainTumour/dataset.json",
                 "Task01_BrainTumour/imagesTs/._BRATS_485.nii.gz", "._Task01_BrainTumour"):
        assert not _wanted(name, False, excl, None), name
    assert _wanted(member, False, excl, None) and _wanted("Task01_BrainTumour/imagesTs", True, excl, None)
    assert cfg["gdrive"]["exclude"] == ["*"]                              # no Drive file is ever requested


def test_extract_into_writes_only_the_kept_members_below_the_folder(tmp_path):
    from data_engine.download import ComplianceError, extract, extract_dest
    tar = tmp_path / "Task.tar"
    with tarfile.open(tar, "w") as t:
        for name in ("Task/dataset.json", "Task/imagesTr/BRATS_001.nii.gz", "Task/labelsTr/BRATS_001.nii.gz",
                     "Task/imagesTs/BRATS_485.nii.gz", "Task/imagesTs/._BRATS_485.nii.gz"):
            data = name.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    cfg = {"into": "_reference_only/toy", "exclude": ["*imagesTr*", "*labelsTr*", "*dataset.json", "*/._*", "._*"]}
    dest = extract_dest(tmp_path / "group", tar.name, cfg)
    assert dest == tmp_path / "group" / "_reference_only" / "toy"
    counts = {}
    assert extract(tar, dest, cfg["exclude"], None, counts) and counts == {"members": 5, "written": 1}
    assert sorted(p.relative_to(tmp_path).as_posix() for p in (tmp_path / "group").rglob("*") if p.is_file()) == \
        ["group/_reference_only/toy/Task/imagesTs/BRATS_485.nii.gz"]
    for bad in ({"into": "/abs"}, {"into": "../up"}, {"into": "x", "into_stem": True}):
        with pytest.raises(ComplianceError, match="extract.into"):
            extract_dest(tmp_path / "group", tar.name, bad)
    assert extract_dest(tmp_path / "group", "v_01.zip", {"into_stem": True}) == tmp_path / "group" / "v_01"
    assert extract_dest(tmp_path / "group", "v_01.zip", {}) == tmp_path / "group"


def test_msd01_test_reference_holds_hashes_only():
    """Once built, the reference set holds hashes, opaque ids and variant names only (no file names, no pixels); since
    2026-11-26 every slice also carries the 7 dihedral rows of its raw render."""
    out = B.OUT_DIR / "msd01_test.npz"
    if not out.exists():
        pytest.skip("msd01_test.npz not built yet")
    z = np.load(out, allow_pickle=False)
    assert sorted(z.files) == ["dh", "lh", "ph", "ref_id", "ref_set", "variant"]
    assert set(z["variant"].tolist()) == {"raw", "depad"} | {f"raw@{op}" for op in DIHEDRAL}
    assert set(z["ref_set"].tolist()) == {"msd01_test"} and z["lh"].shape[1] == 128 and len(z["ph"]) > 0
    assert all(len(r) == 16 and "BRATS" not in r for r in z["ref_id"][:1000].tolist())
