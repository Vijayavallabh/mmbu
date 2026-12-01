"""Human bony labyrinth adapter (bony_labyrinth_ct): records through the core on a synthetic release (three volume axes,
one union box per slice, integer enlargement, deterministic windows), the 3D speck cleanup, the guards, the split decided
from the folder name before any read, the member-review rules, the registry entry and the ledger row. Real-data tests
(skipped when the release or the cache are not on disk) check the release layout and the cache against the verified
counts."""
import copy
import json
from collections import Counter, defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, compact_root, iter_dataset
from data_engine.adapters.custom import bony_labyrinth as bl
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.guard import ComplianceError
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_entries, load_ledger, terms_hash

ENTRY = yaml.safe_load((DATASETS / "bony_labyrinth_ct.yaml").read_text())
NATIVE = ENTRY["labels"][0]["native"]
REAL = raw_dir(ENTRY)
SHAPE = (40, 36, 30)
ZOOMS = (0.15625, 0.15625, 0.2)


def labyrinth() -> np.ndarray:
    """A ring (cochlea-like) plus a separate canal joined to it through a bridge: one 3D component."""
    m = np.zeros(SHAPE, np.uint8)
    ii, jj = np.meshgrid(np.arange(SHAPE[0]), np.arange(SHAPE[1]), indexing="ij")
    ring = ((ii - 14) ** 2 + (jj - 18) ** 2 <= 64) & ((ii - 14) ** 2 + (jj - 18) ** 2 >= 16)
    m[:, :, 8:20][ring] = 1
    m[26:30, 8:28, 12:16] = 1                        # canal
    m[20:27, 16:20, 12:16] = 1                       # bridge to the ring
    return m


def write_specimen(raw: Path, sid: str, lab: np.ndarray | None = None, label_name: str | None = None,
                   ct_min: int = -1024, label_zooms=ZOOMS) -> None:
    lab = labyrinth() if lab is None else lab
    ct = np.full(SHAPE, 1600, np.int16)
    ct[lab > 0] = -700
    ct[:3] = ct_min                                  # air at one edge
    aff = np.diag([*ZOOMS, 1.0])
    aff[:3, 3] = [-10.0, -80.0, -60.0]
    laff = np.diag([*label_zooms, 1.0])
    laff[:3, 3] = aff[:3, 3]
    d = raw / sid
    (d / "CT").mkdir(parents=True, exist_ok=True)
    (d / "uCT").mkdir(exist_ok=True)
    nib.save(nib.Nifti1Image(ct, aff), str(d / "CT" / f"{sid}_CT_RAW.nii"))
    nib.save(nib.Nifti1Image(lab.astype(np.uint8), laff), str(d / "CT" / (label_name or f"{sid}_CT_LABELS.nii")))
    (d / "uCT" / f"{sid}_uCT_RAW.nii").write_bytes(b"never opened")
    (d / f"{sid}_DESC.json").write_text(json.dumps({"ID": sid, "SIDE": "LEFT"}))


def make_raw(tmp: Path) -> Path:
    raw = tmp / "raw"
    write_specimen(raw, "F01")
    write_specimen(raw, "F08", label_name="F08_CT_LABLES.nii")
    speck = labyrinth()
    speck[2, 2, 2] = 1                               # a stray voxel, cleared in 3D
    write_specimen(raw, "T01", speck)
    bad = raw / "X99" / "CT"                         # not a listed specimen: never opened
    bad.mkdir(parents=True)
    (bad / "X99_CT_RAW.nii").write_bytes(b"not a volume")
    (raw / "_downloads").mkdir()
    return raw


def entry(**over):
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"workers": 1, **over})
    return e


def run(raw: Path, tmp: Path, **over):
    st = Counter()
    recs = list(iter_dataset(entry(**over), raw, tmp / "w", st, source="raw"))
    return recs, st


def test_records_axes_boxes_and_enlargement(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = run(raw, tmp_path)
    # 23 listed, F12 skipped by the registry (no CT label), 3 present: 19 missing
    assert st["specimens_sliced"] == 3 and st["specimens_missing"] == 19 and st["skipped_split:unknown"] == 1
    assert {r["group"] for r in recs} == {"F01", "F08", "T01"} and all(r["split"] == "train" for r in recs)
    assert all(r["official_split"] == "train" for r in recs)
    per = Counter((r["group"], r["axis"]) for r in recs)
    assert set(per.values()) == {4} and len(per) == 9                # 4 slices per axis and specimen
    assert st["speck_voxels_cleared"] == 1
    for r in recs:
        assert r["labels"] == [NATIVE] == r["mask_labels"] == r["box_labels"] and len(r["boxes"]) == 1
        img, lab = np.asarray(Image.open(r["image"])), np.asarray(Image.open(r["mask"]))
        assert img.shape == lab.shape and max(img.shape) >= 512 and r["size"] == [img.shape[1], img.shape[0]]
        assert set(np.unique(lab).tolist()) == {0, 1} and r["enlarge"] >= 2
        x, y, w, h = r["boxes"][0]
        ys, xs = np.nonzero(lab)
        assert (x, y, x + w, y + h) == (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)   # one box around every piece
        assert img[lab > 0].mean() < img[lab == 0].mean()             # the lumen is darker than the bone
        assert r["ct_window"] in [list(map(float, w)) for w in ENTRY["adapter_args"]["ct_windows"]]
        assert r["scanner_axis"] in {"x", "y", "z"} and r["side"] == "LEFT"


def test_runs_are_deterministic(tmp_path):
    raw = make_raw(tmp_path)
    a, _ = run(raw, tmp_path)
    b, _ = run(raw, tmp_path)
    key = lambda r: (r["relpath"], r["ct_window"], r["boxes"])
    assert [key(r) for r in a] == [key(r) for r in b]


def test_clear_specks_keeps_the_labyrinth():
    lab = labyrinth()
    lab[0, 0, 0] = 1
    out, n = bl.clear_specks(lab, 10)
    assert n == 1 and out[0, 0, 0] == 0 and int(out.sum()) == int(labyrinth().sum())


@pytest.mark.parametrize("damage,match", [
    ("values", "label values"), ("empty", "empty label"), ("shape", "shapes differ"), ("affine", "affines differ"),
    ("missing", "missing")])
def test_guards_raise(tmp_path, damage, match):
    raw = tmp_path / "raw"
    if damage == "values":
        lab = labyrinth()
        lab[lab > 0] = 2
        write_specimen(raw, "F01", lab)
    elif damage == "empty":
        write_specimen(raw, "F01", np.zeros(SHAPE, np.uint8))
    elif damage == "shape":
        write_specimen(raw, "F01")
        nib.save(nib.Nifti1Image(np.zeros((5, 5, 5), np.uint8), np.eye(4)), str(raw / "F01" / "CT" / "F01_CT_LABELS.nii"))
    elif damage == "affine":
        write_specimen(raw, "F01", label_zooms=(0.2, 0.15625, 0.2))
    else:
        write_specimen(raw, "F01")
        (raw / "F01" / "CT" / "F01_CT_LABELS.nii").unlink()
    with pytest.raises(AdapterError, match=match):
        run(raw, tmp_path)


def test_ct_without_air_is_skipped(tmp_path):
    raw = tmp_path / "raw"
    write_specimen(raw, "F01", ct_min=0)
    lab = labyrinth()
    ct = np.full(SHAPE, 1600, np.int16)
    ct[lab > 0] = 100                                # no voxel below -500 HU
    nib.save(nib.Nifti1Image(ct, nib.load(str(raw / "F01" / "CT" / "F01_CT_RAW.nii")).affine),
             str(raw / "F01" / "CT" / "F01_CT_RAW.nii"))
    recs, st = run(raw, tmp_path)
    assert recs == [] and st["skip:no_air_not_hu"] == 1


def test_no_usable_split_reads_nothing(tmp_path):
    raw = make_raw(tmp_path)
    (raw / "F01" / "CT" / "F01_CT_RAW.nii").write_bytes(b"would raise if read")
    e = entry()
    e["split"]["use"] = ["val"]
    st = Counter()
    assert list(iter_dataset(e, raw, tmp_path / "w", st, source="raw")) == []
    assert st["skipped_split:train"] == 3 and st["skipped_split:unknown"] == 1


def test_specimen_list_is_checked(tmp_path):
    with pytest.raises(AdapterError, match="23 specimen ids"):
        run(make_raw(tmp_path), tmp_path, specimens=["F01", "F08"])


# ---- member review, registry and ledger ----------------------------------------------------------------------------------
def test_member_rules():
    cfg = _extract_cfg("bony_labyrinth")
    assert cfg["manual_reviewed"] is True
    keep = ["F01/CT/F01_CT_RAW.nii", "F01/CT/F01_CT_LABELS.nii", "F08/CT/F08_CT_LABLES.nii", "F01/F01_DESC.json",
            "T08/CT/T08_CT_RAW.nii"]
    assert not [n for n in keep if _excluded(n, cfg["exclude"])]
    never = ["T01/uCT/T1_uCT_SURF.ply", "T08/uCT/T08_uCT_LABELS.nii", "F01/uCT/F01_uCT_RAW.nii", "F01/CT/F01_CT_SURF.ply",
             "test/F01.nii", "F01/Validation/x.nii", "__MACOSX/F01/._x", "F01/.DS_Store"]
    for n in never:                                   # micro-CT and surface models are never written (CT-only rules)
        assert _excluded(n, cfg["exclude"]), n


def test_listed_skip_is_never_read(tmp_path):
    raw = make_raw(tmp_path)
    (raw / "T01" / "CT" / "T01_CT_LABELS.nii").write_bytes(b"would raise if read")
    recs, st = run(raw, tmp_path, skip_specimens={"T01": "no CT label in the release"})
    assert st["skip:listed_specimen"] == 1 and {r["group"] for r in recs} == {"F01", "F08"}
    assert st["specimens_missing"] == 20                              # the skipped specimen is not counted as missing
    with pytest.raises(AdapterError, match="skip_specimens"):
        run(raw, tmp_path, skip_specimens={"X99": "not a listed specimen"})


def test_label_that_copies_the_image_raises(tmp_path):
    raw = tmp_path / "raw"
    write_specimen(raw, "F01")
    ct = raw / "F01" / "CT"
    (ct / "F01_CT_LABELS.nii").write_bytes((ct / "F01_CT_RAW.nii").read_bytes())   # as F12 in the release
    with pytest.raises(AdapterError, match="label_is_image_copy"):
        run(raw, tmp_path)


def test_registry_entry_agrees_with_the_module():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "bony_labyrinth"
    assert ENTRY["split"]["use"] == ["train"] and ENTRY["split"]["group_key"] == "specimen_id"
    assert len(a["specimens"]) == a["expected_specimens"] == 23 and a["holdout_frac"] == 0
    assert set(a["label_files"]) <= set(a["specimens"]) and a["axes"] == [0, 1, 2]
    assert set(a["skip_specimens"]) == {"F12"} and "byte-identical" in a["skip_specimens"]["F12"]
    refs = ENTRY["source"]["download"]
    assert sorted(r["filename"] for r in refs) == sorted(f"{s}.zip" for s in a["specimens"])
    assert sum(r["bytes"] for r in refs) == 694732439 and all(len(r["md5"]) == 32 for r in refs)
    lic = ENTRY["license"]
    assert lic["tier"] == "A" and lic["commercial_ok"] is True and "CC BY 4.0" in lic["terms"]
    p = bl.params(Context(ENTRY, Path("/x"), Path("/x"), a))
    assert p["native"] == NATIVE and p["body_part"] == ENTRY["metadata"]["body_part"]


def test_ledger_row_matches_the_yaml_and_gates_downloads():
    """Ledger approvals are a human gate (2026-12-01): the row is pending until a person stamps it with
    tools/stamp_ledger_rows.py; while it is pending, placement, --local and compact refuse the entry."""
    ledger, entries = load_ledger(), load_entries()
    row = ledger["bony_labyrinth_ct"]
    assert row["terms_hash"] == terms_hash(entries["bony_labyrinth_ct"]) and row["tier"] == "A"
    assert row["status"] in ("pending", "approved")
    if row["status"] == "approved":
        assert row["approved_by"] and row["approved_date"]
        assert_dataset_approved("bony_labyrinth_ct", ledger, entries)
    else:
        assert not row["approved_by"] and not row["approved_date"]
        with pytest.raises(ComplianceError, match="human must approve"):
            assert_dataset_approved("bony_labyrinth_ct", ledger, entries)


# ---- real data (skipped when the release or its cache are not on disk) ------------------------------------------------
@pytest.mark.skipif(not (REAL / "T08" / "CT" / "T08_CT_RAW.nii").is_file(), reason="release not on disk")
def test_real_layout():
    a = ENTRY["adapter_args"]
    names = sorted(d.name for d in REAL.iterdir() if d.is_dir() and not d.name.startswith("_"))
    assert names == sorted(a["specimens"])
    for s in names:
        ct, lab = bl.case_files(REAL / s, a["label_files"])
        assert ct.is_file() and lab.is_file()


def test_real_cache_matches_verified_counts():
    path = compact_root() / "bony_labyrinth_ct" / "records.jsonl"
    if not path.is_file() or "verified_counts" not in ENTRY["adapter_args"]:
        pytest.skip("cache not built")
    recs = [json.loads(x) for x in path.read_text().splitlines()]
    vc = ENTRY["adapter_args"]["verified_counts"]
    splits, groups = Counter(r["split"] for r in recs), defaultdict(set)
    for r in recs:
        groups[r["split"]].add(r["group"])
        assert r["official_split"] == "train" and r["group"] in r["relpath"] and len(r["boxes"]) == 1
    assert dict(splits) == vc["records"] and {k: len(v) for k, v in groups.items()} == vc["groups"]
