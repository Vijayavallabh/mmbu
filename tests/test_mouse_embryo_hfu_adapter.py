"""Mouse-embryo HFU adapter (mouse_embryo_hfu_seg): the R4 member review (the inner nii_train.zip must map one to one onto
the S-BIAD686 training list), the volume plan (test-overlap and same-name exclusions, unmasked volumes), the slicing
(BODY / BV label maps, BV inside the body, body boxes, date groups), the fallback file source, and the registry / list /
fetch_config consistency, on synthetic volumes; a real-data check when the inner archive is on disk."""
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
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset, raw_available
from data_engine.adapters.custom import mouse_embryo_hfu as m
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.fetch_lists import mouse_embryo_hfu_lists as L
from data_engine.registry.ledger import DATASETS

E = yaml.safe_load((DATASETS / "mouse_embryo_hfu_seg.yaml").read_text())
SPLIT = json.loads((m.FETCH_LISTS / E["adapter_args"]["split_list"]).read_text())
MEMBERS = json.loads((m.FETCH_LISTS / "mouse_embryo_hfu_members.json").read_text())
SHAPE = (14, 12, 10)
VOLS = {   # key -> (dtype, has BODY, has BV)
    "nii_train/E10/20170313_EN1_E10_E1a.nii": (np.uint8, True, True),
    "nii_train/E10/20170313_EN1_E10_E2a.nii": (np.float64, True, True),
    "nii_train/E12/20171009_En1_E12_E4a.nii": (np.uint8, True, True),           # kept twin
    "nii_train/E12.5/20171009_En1_E12_E4a.nii": (np.float64, True, True),       # same-name copy, dropped
    "nii_train/nii_hard/20180228_En1_E13p5_Ext_E1a_reg.nii": (np.uint8, True, False),
    "nii_train/nii_hard/20180228_En1_E13p5_Ext_E1a_reg_prebv.nii": (np.uint8, False, False),
    "nii_train/E11/20170320_En1_E11_E1a.nii": (np.uint8, True, True),           # test overlap, dropped
}
TEST = ["nii_test/E11/20170320_En1_E11_E1a.nii", "nii_test/E11/20170320_En1_E11_E1a_BODY_labels.nii"]
OVERLAP = ["nii_train/E11/20170320_En1_E11_E1a.nii"]
COPIES = {"nii_train/E12.5/20171009_En1_E12_E4a.nii": "nii_train/E12/20171009_En1_E12_E4a.nii"}


def volume(dtype) -> np.ndarray:
    z = np.arange(np.prod(SHAPE), dtype=np.float64).reshape(SHAPE) % 97
    return z.astype(dtype)


def body_mask(dtype=np.float32) -> np.ndarray:
    b = np.zeros(SHAPE, dtype)
    b[2:12, 2:10, 1:9] = 1
    return b


def bv_mask() -> np.ndarray:
    v = np.zeros(SHAPE, np.uint8)
    v[5:8, 4:7, 3:6] = 1
    return v


def nii_bytes(arr: np.ndarray) -> bytes:
    return nib.Nifti1Image(arr, np.eye(4)).to_bytes()


def release_files() -> dict[str, bytes]:
    files = {}
    for key, (dt, body, bv) in VOLS.items():
        files[key] = nii_bytes(volume(dt))
        stem = key.removesuffix(".nii")
        if body:
            files[f"{stem}_BODY_labels.nii"] = nii_bytes(body_mask())
        if bv:
            files[f"{stem}_BV_labels.nii"] = nii_bytes(bv_mask())
    return files


def split_list(files: dict[str, bytes]) -> dict:
    vols = {k: {"bytes": len(files[k])} for k in VOLS}
    masks = {}
    for k, data in files.items():
        if k in VOLS:
            continue
        t = "BODY" if k.endswith("_BODY_labels.nii") else "BV"
        masks[k] = {"bytes": len(data), "label_type": t, "source_image": k.replace(f"_{t}_labels.nii", ".nii")}
    return {"train_volumes": vols, "train_masks": masks, "test_files": TEST, "test_overlap_exclude": OVERLAP}


def make_raw(tmp: Path, files: dict | None = None, gz: bool = False, extra: dict | None = None) -> tuple[Path, Path]:
    files = files or release_files()
    raw = tmp / "raw"
    inner = raw / E["adapter_args"]["inner_zip"]
    inner.parent.mkdir(parents=True)
    with zipfile.ZipFile(inner, "w", zipfile.ZIP_DEFLATED) as z:
        for k, data in {**files, **(extra or {})}.items():
            if gz and k.endswith(".nii"):
                z.writestr(k + ".gz", gzip.compress(data))
            else:
                z.writestr(k, data)
        z.writestr("__MACOSX/nii_train/._x.nii", b"\0")
    lst = tmp / "split.json"
    lst.write_text(json.dumps(split_list(release_files())))
    (raw / "download_log.jsonl").write_text("{}\n")
    return raw, lst


def entry(lst: Path, **over) -> dict:
    e = copy.deepcopy(E)
    e["adapter_args"].update({"split_list": str(lst), "test_overlap_exclude": OVERLAP, "same_name_copies": COPIES,
                              "expected_volumes": 4, "min_area": 10, "min_px": {1: 4, 2: 2}, **over})
    return e


def run(raw: Path, lst: Path, **over):
    stats = Counter()
    return list(iter_dataset(entry(lst, **over), raw, raw.parent / "work", stats, source="raw")), stats


def test_pick_slices_rules():
    """'centres' (the registry's slice_rule since the member review of 2026-12-04) takes the centre of each of k equal
    parts of the run of slices with >= min_area body pixels; 'ends' would take the run's thin first and last slices."""
    area = np.array([0, 5, 20, 40, 80, 120, 100, 60, 30, 12, 0])           # run (>= 10): slices 2-9
    bv = np.zeros(11)
    bv[6] = 3
    assert m.pick_slices(area, None, 2, 10, "ends") == [2, 9]
    assert m.pick_slices(area, None, 2, 10, "centres") == [4, 8]            # centres of slices 2-5 and 6-9
    assert m.pick_slices(area, bv, 2, 10, "centres") == [4, 6, 8]           # + the largest-ventricle slice
    assert m.pick_slices(area, None, 2, 10) == [4, 8]                       # default rule: centres
    assert m.pick_slices(np.array([0, 50, 60, 0]), None, 2, 10, "centres") == [1, 2]    # a run of <= k slices: all
    assert m.pick_slices(np.zeros(5), bv[:5], 2, 10) == []
    with pytest.raises(AdapterError):
        m.pick_slices(area, None, 2, 10, "middle")
    assert E["adapter_args"]["slice_rule"] == "centres"


def test_slices_masks_boxes_groups_and_plan(tmp_path):
    raw, lst = make_raw(tmp_path)
    recs, st = run(raw, lst)
    vols = {r["relpath"].split("#")[0] for r in recs}
    assert vols == {"nii_train/E10/20170313_EN1_E10_E1a.nii", "nii_train/E10/20170313_EN1_E10_E2a.nii",
                    "nii_train/E12/20171009_En1_E12_E4a.nii", "nii_train/nii_hard/20180228_En1_E13p5_Ext_E1a_reg.nii"}
    assert st["drop:test_overlap"] == 1 and st["drop:same_name_copy"] == 1 and st["skip:no_mask"] == 1
    assert st["volumes"] == 4 and st["volumes_with_ventricles"] == 3 and st["slices"] == len(recs)
    for r in recs:
        lab = np.asarray(Image.open(r["mask"]))
        img = np.asarray(Image.open(r["image"]))
        assert lab.shape == img.shape and r["size"] == [img.shape[1], img.shape[0]]
        assert set(np.unique(lab)) <= {0, 1, 2} and r["mask_labels"] == r["labels"]
        assert {str(v) for v in np.unique(lab) if v} == set(r["mask_values"])
        ys, xs = np.nonzero(lab)
        assert r["boxes"] == [[float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)]]
        assert r["box_labels"] == ["BODY"] and r["group"] == Path(r["relpath"].split("#")[0]).name[:8]
        if 2 in lab:                                                       # the ventricles lie inside the body box
            vy, vx = np.nonzero(lab == 2)
            assert xs.min() <= vx.min() and vx.max() <= xs.max() and ys.min() <= vy.min() and vy.max() <= ys.max()
    hard = [r for r in recs if "nii_hard" in r["relpath"]]
    assert hard and all(r["labels"] == ["BODY"] for r in hard)
    assert any(r["labels"] == ["BODY", "BV"] for r in recs)
    per_axis = Counter((r["relpath"].split("#")[0], r["relpath"].split("#")[1][:3]) for r in recs)
    assert max(per_axis.values()) <= 3                                    # 2 by slice_rule + the largest-ventricle slice
    assert st["image_dtype:uint8"] == 3 and st["image_dtype:float64"] == 1
    assert st["bv_voxels"] == 3 * 27 and st["bv_voxels_outside_body"] == 0  # the synthetic ventricles lie inside the body


@pytest.mark.parametrize("problem", ["extra", "missing", "size", "test"])
def test_member_review_failures_stop_the_build(tmp_path, problem):
    files = release_files()
    extra = {}
    if problem == "extra":
        extra = {"nii_train/E10/20170313_EN1_E10_E9z.nii": b"x"}
    elif problem == "missing":
        files.pop("nii_train/E10/20170313_EN1_E10_E2a_BV_labels.nii")
    elif problem == "size":
        files["nii_train/E10/20170313_EN1_E10_E1a_BV_labels.nii"] += b"\0"
    else:
        extra = {TEST[0]: b"x"}
    raw, lst = make_raw(tmp_path, files=files, extra=extra)
    with pytest.raises(AdapterError, match="member review failed"):
        run(raw, lst)


def test_gzipped_members_and_the_file_source(tmp_path):
    raw, lst = make_raw(tmp_path, gz=True)
    recs, _ = run(raw, lst)
    assert {r["relpath"].split("#")[0] for r in recs} and all(Path(r["mask"]).exists() for r in recs)
    raw2 = tmp_path / "b" / "raw"
    for k, data in release_files().items():
        p = raw2 / "S-BIAD686" / k
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    (raw2 / "download_log.jsonl").write_text("{}\n")
    recs2, _ = run(raw2, lst, source="s_biad686_files", files_root="S-BIAD686")
    assert sorted(r["relpath"] for r in recs2) == sorted(r["relpath"] for r in recs)


@pytest.mark.parametrize("problem", ["overlap_list", "copy_pair", "copy_shape", "expected_volumes", "source", "no_list",
                                     "no_inner"])
def test_plan_and_setup_drift_raises(tmp_path, problem):
    files = release_files()
    over = {}
    if problem == "overlap_list":
        over = {"test_overlap_exclude": []}
    elif problem == "copy_pair":
        over = {"same_name_copies": {"nii_train/E12.5/20171009_En1_E12_E4a.nii": "nii_train/E10/20170313_EN1_E10_E1a.nii"}}
    elif problem == "copy_shape":
        files["nii_train/E12.5/20171009_En1_E12_E4a.nii"] = nii_bytes(np.zeros((3, 3, 3), np.float64))
    elif problem == "expected_volumes":
        over = {"expected_volumes": 5}
    elif problem == "source":
        over = {"source": "elsewhere"}
    elif problem == "no_list":
        over = {"split_list": None}
    else:
        over = {"inner_zip": "missing.zip"}
    raw, lst = make_raw(tmp_path, files=files)
    if problem == "copy_shape":                                            # the list records the copy's real size
        data = json.loads(lst.read_text())
        data["train_volumes"]["nii_train/E12.5/20171009_En1_E12_E4a.nii"]["bytes"] = \
            len(files["nii_train/E12.5/20171009_En1_E12_E4a.nii"])
        lst.write_text(json.dumps(data))
    with pytest.raises(AdapterError):
        run(raw, lst, **over)


def test_no_usable_split_reads_nothing(tmp_path, monkeypatch):
    raw, lst = make_raw(tmp_path)
    e = entry(lst)
    e["split"]["use"] = ["val"]
    monkeypatch.setattr(m, "load_split", lambda ctx: pytest.fail("the release was read"))
    assert list(iter_dataset(e, raw, tmp_path / "work", Counter(), source="raw")) == []


def test_builder_rules():
    assert L.embryo_key("20170619_En1_E12_Ex_E4b_Mut_reg.nii") == ("20170619", "4")
    assert L.embryo_key("20161128_En1_E14_E3R-filt.nii") == ("20161128", "3")
    assert L.embryo_key("20171211_En1_E13_E2aMut_ext.nii") == ("20171211", "2")
    assert L.embryo_key("20180302_En1_E14.5_Ext_E11a_reg_prebv.nii") == ("20180302", "11")
    row = {"Section": "StudyComponent-1", "Train-/Testset_split": "train", "path": "nii_test/E10/x.nii", "Name": "x.nii",
           "Size": 1}
    with pytest.raises(ValueError):
        L.split_lists([row])
    with pytest.raises(ValueError):
        L.outer_members([{"name": L.WANT[0], "bytes": 1, "csize": 1, "crc32": "0"}])


def test_lists_match_the_registry():
    a, c = E["adapter_args"], SPLIT["counts"]
    assert c["train_volumes"] == 192 and c["train_masks"] == {"BODY": 185, "BV": 178} and c["test_files"] == 138
    assert c["train_volumes_with_body_mask"] == 185 and c["test_volumes"] == 50
    assert len(SPLIT["train_volumes"]) == 192 and len(SPLIT["train_masks"]) == 363
    assert all(k.startswith("nii_train/") for k in list(SPLIT["train_volumes"]) + list(SPLIT["train_masks"]))
    assert all(k.startswith("nii_test/") for k in SPLIT["test_files"])
    assert a["test_overlap_exclude"] == SPLIT["test_overlap_exclude"]
    for drop, keep in a["same_name_copies"].items():
        assert drop.rsplit("/", 1)[1] == keep.rsplit("/", 1)[1] and drop != keep
        nd, nk = (SPLIT["train_volumes"][p]["bytes"] - 352 for p in (drop, keep))
        assert nd in (nk, 8 * nk) or nk in (nd, 8 * nd)                    # one voxel grid, uint8 or float64
    ctx = Context(E, Path("/nonexistent"), Path("/nonexistent"), a)
    assert len(m.plan(ctx, SPLIT)) == a["expected_volumes"] == 185 - 3 - 3
    assert MEMBERS["members"] == ["mouse_embryo_dataset/Segmentation_dataset/nii_train.zip", "mouse_embryo_dataset/ReadMe.txt"]
    assert MEMBERS["member_facts"][MEMBERS["members"][0]] == {"bytes": 1620857772, "csize": 1578763068, "crc32": "26859a86"}
    assert a["inner_zip"] == MEMBERS["members"][0] and a["source"] == "s_bsst401_zip"
    (ref,) = E["source"]["download"]
    assert ref["ref"] == L.ZIP_URL == MEMBERS["source"] and ref["bytes"] == MEMBERS["archive_bytes"] == 1962457845
    assert {lab["native"] for lab in E["labels"]} == set(m.VALUES.values()) == {"BODY", "BV"}
    lic = E["license"]
    assert lic["tier"] == "A" and lic["needs_human"].startswith("(0) STAMPED by the user on 2026-12-03") and "R4" in lic["needs_human"]
    assert "docs/ledger_decisions/2026-12-03j.json" in lic["needs_human"] and a["status"].startswith("BUILT")
    assert E["split"]["use"] == ["train"] and E["mmbu_source_risk"] == "possible_source"
    assert E["metadata"]["submodality"] == "3d ultrasound" and E["metadata"]["specimen"] == "mus musculus"


def test_fetch_config_requests_only_the_training_member():
    cfg = _extract_cfg("mouse_embryo_hfu")
    assert cfg["range_members"] is True and cfg["include_from"] == "fetch_lists/mouse_embryo_hfu_members.json"
    for name in MEMBERS["members"]:
        assert not _excluded(name, cfg["exclude"]), name
    for name in list(MEMBERS["never_requested"]) + ["mouse_embryo_dataset/Classification_dataset/bv_body_nii.zip",
                                                   "__MACOSX/mouse_embryo_dataset/._ReadMe.txt",
                                                   "mouse_embryo_dataset/.DS_Store"]:
        assert _excluded(name, cfg["exclude"]), name


RAW = raw_dir(E)


@pytest.mark.skipif(not raw_available(RAW) or not (RAW / E["adapter_args"]["inner_zip"]).is_file(),
                    reason="mouse-embryo training archive not on disk")
def test_real_member_review():
    ctx = Context(E, RAW, RAW.parent / f"{RAW.name}__work", E["adapter_args"])
    src = m.Source(ctx)
    src.review(SPLIT)                                                      # raises unless one to one (ruling R4)
    assert len(src.members) == 555 and all(n.endswith(".nii") and size is not None for n, size in src.members.values())
    assert set(src.members) == set(SPLIT["train_volumes"]) | set(SPLIT["train_masks"])   # member review 2026-12-04


CACHE = Path("/home/prachh/work/mmbu/compact") / E["id"]


@pytest.mark.skipif(not (CACHE / "records.jsonl").is_file(), reason="mouse-embryo compact cache not built")
def test_real_cache():
    """The build of 2026-12-04: 179 volumes (3 test-overlap volumes, 3 same-name copies and 7 unmasked volumes left out),
    the member review's numbers in the manifest, only official training slices, one acquisition date per group and no
    date on both sides of the holdout."""
    man = json.loads((CACHE / "manifest.json").read_text())
    st = man["adapter_stats"]
    assert st["volumes"] == 179 and st["volumes_with_ventricles"] == 172
    assert st["drop:test_overlap"] == 3 and st["drop:same_name_copy"] == 3 and st["skip:no_mask"] == 7
    assert st["image_dtype:uint8"] == 92 and st["image_dtype:float64"] == 87
    assert st["bv_voxels"] == 4430215 and st["bv_voxels_outside_body"] == 7932
    with open(CACHE / "records.jsonl") as f:
        recs = [json.loads(x) for x in f]
    a = E["adapter_args"]
    assert len(recs) == man["records"] == sum(a["verified_counts"]["records"].values())
    vols = {r["relpath"].split("#")[0] for r in recs}
    assert len(vols) == 179 and not vols & (set(a["test_overlap_exclude"]) | set(a["same_name_copies"]))
    assert all(r["official_split"] == "train" and r["group"] == Path(r["relpath"].split("#")[0]).name[:8] for r in recs)
    sides = {}
    for r in recs:
        sides.setdefault(r["group"], set()).add(r["split"])
    assert all(len(s) == 1 for s in sides.values())
