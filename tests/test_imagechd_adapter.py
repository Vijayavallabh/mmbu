"""ImageCHD adapter: the split decided from the case id before any read (an id outside the release and an excluded case
are never opened), the key/value spacing table (its first row is a case), ignored label values set to background in a
cleaned copy (any other unexpected value raises), per-class slices and box rules on a synthetic case through the core,
the stored arrays rewritten with their true affine (radiological display), the vessel-extension rules (relative piece
floor: caval, venous and branch cross-sections cleared; cardiac band: no slice below the heart or above the pulmonary
arteries), and the registry entry."""
import copy
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import imagechd as m
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "imagechd_structures.yaml").read_text())
A = ENTRY["adapter_args"]
ROOT = A["root"]
V = {v: int(k) for k, v in A["mask_values"].items()}
IGNORED = int(A["ignore_values"][0])


def _case(raw: Path, cid: int, extra: int | None = None) -> None:
    lab = np.zeros((64, 64, 20), np.int8)
    img = np.zeros(lab.shape, np.int16)                   # 0 = air in the HU + 1024 storage
    img[4:60, 4:60] = 1064
    img[8:56, 8:56, 3:17] = 1600                          # contrast blood pool, 576 HU
    lab[30:44, 10:24, 3:12] = V["left ventricle"]
    lab[12:26, 10:24, 3:12] = V["right ventricle"]
    lab[29:45, 9:25, 3:12][(lab[29:45, 9:25, 3:12] == 0)] = V["myocardium"]
    lab[30:44, 30:44, 6:15] = V["left atrium"]
    lab[12:26, 30:44, 6:15] = V["right atrium"]
    lab[22:30, 46:54, 2:18] = V["aorta"]
    lab[34:42, 46:54, 8:18] = V["aorta"]                  # a second aortic segment on the same slices
    lab[44:52, 46:54, 10:18] = V["pulmonary artery"]
    if extra is not None:
        lab[4:8, 4:8, 5:10] = extra
    aff = np.diag([0.3, 0.3, 0.75, 1.0])
    for arr, name in ((img, f"ct_{cid}_image.nii.gz"), (lab, f"ct_{cid}_label.nii.gz")):
        (raw / ROOT).mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(arr, aff), raw / ROOT / name)


def make_raw(tmp: Path, extra: int | None = IGNORED) -> Path:
    raw = tmp / "raw"
    ids = [int(i) for i in A["case_ids"][:2]]
    _case(raw, ids[0], extra)
    _case(raw, ids[1])
    (raw / ROOT / "ct_9999_image.nii.gz").write_bytes(b"not a release case: never opened")
    (raw / ROOT / "ct_9999_label.nii.gz").write_bytes(b"x")
    return raw


@pytest.fixture
def spacing(monkeypatch):
    table = {int(i): (0.3, 0.75) for i in A["case_ids"]}
    monkeypatch.setattr(m, "spacing_table", lambda path: table)
    return table


def entry(**over):
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update(workers=1, **over)
    return e


def test_case_split():
    assert m.case_split(int(A["case_ids"][0]), A) == "train" and m.case_split(9999, A) == "unknown"


def _kv_row(idx: str, px: str, dz: str, birth: str = "20150927") -> list[str]:
    return ["idx", idx, "PatientBirthDate", birth, "AcquisitionDate", "20171017", "PatientSex", "M", "PixelSpacing", px,
            "calculate_z_thick", dz, "ManufacturerModelName", "SOMATOM Definition Flash"]


def test_spacing_table_rejoins_the_first_row(tmp_path, monkeypatch):
    import data_engine.adapters.custom.bmcells49 as b
    head = _kv_row("1", "0.29", "0.75")
    rows = [dict(zip(head, _kv_row("10", "0.30", "1", birth="20150213")))]   # read_xlsx: row 1 is taken as the header
    monkeypatch.setattr(b, "read_xlsx", lambda path: {"Sheet1": rows})
    assert m.spacing_table(tmp_path / "t.xlsx") == {1001: (0.29, 0.75), 1010: (0.30, 1.0)}
    head = _kv_row("1", "0.75", "0.75")                   # a repeated value in row 1 collapses two header keys
    rows = [dict(zip(head, _kv_row("10", "0.30", "1")))]
    monkeypatch.setattr(b, "read_xlsx", lambda path: {"Sheet1": rows})
    with pytest.raises(AdapterError, match="unexpected key/value row"):
        m.spacing_table(tmp_path / "t.xlsx")


def test_records_boxes_and_ignored_values(tmp_path, spacing):
    raw = make_raw(tmp_path)
    st = Counter()
    recs = list(iter_dataset(entry(), raw, tmp_path / "w", st, source="raw"))
    assert st["skipped_split:unknown"] == 1 and st["cases:train"] == 2 and not st.get("invalid_records")
    assert st[f"ignored_value_cases:{IGNORED}"] == 1 and st[f"ignored_voxels:{IGNORED}"] == 4 * 4 * 5
    ids = [int(i) for i in A["case_ids"][:2]]
    assert {r["group"] for r in recs} == {f"CHD_{i}" for i in ids}
    assert not (raw / "_derived" / "labels").exists()   # cleaned only in the temporary rewritten copy
    labs = Counter(lab for r in recs for lab in r["mask_labels"])
    assert set(labs) == set(V)
    for r in recs:
        assert "myocardium" not in r["box_labels"] and r["pixel_mm"] == 0.3 and r["slice_mm"] == 0.75
        assert r["ct_window"] in [list(w) for w in A["ct_windows"]] and r["official_split"] == "train"
        assert str(IGNORED) not in (r["mask_values"] or {})
    both = [r for r in recs if r["box_labels"].count("aorta") == 2]
    assert both                                           # two aortic segments on one slice: two boxes


def test_unexpected_value_raises_and_excluded_case_is_never_opened(tmp_path, spacing):
    raw = make_raw(tmp_path, extra=99)
    with pytest.raises(AdapterError, match="outside mask_values and ignore_values"):
        list(iter_dataset(entry(), raw, tmp_path / "w", Counter(), source="raw"))
    ids = [int(i) for i in A["case_ids"][:2]]
    st = Counter()
    recs = list(iter_dataset(entry(exclude_cases={f"CHD_{ids[0]}": "test"}), raw, tmp_path / "w", st, source="raw"))
    assert st["skip:excluded_case"] == 1 and {r["group"] for r in recs} == {f"CHD_{ids[1]}"}


def test_registry_entry_agrees_with_the_module():
    natives = {lab["native"] for lab in ENTRY["labels"]}
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "imagechd"
    assert set(A["mask_values"]) == set(range(1, 8)) and set(A["mask_values"].values()) == natives
    assert not set(int(v) for v in A["ignore_values"]) & set(A["mask_values"])
    assert all(int(v) > 7 for v in A["ignore_values"])
    assert A["hu_offset"] == -1024 and len(set(A["case_ids"])) == len(A["case_ids"]) == 110
    assert set(A["box_instances"]) | set(A["mask_only_labels"]) <= natives and A["mask_only_labels"] == ["myocardium"]
    assert set(A["piece_floor"]) | set(A["cardiac_band"]) <= natives and "aorta" not in A["piece_floor"]
    assert "right atrium" not in A["cardiac_band"] and "aorta" not in A["cardiac_band"]
    p = m.params(Context(ENTRY, Path("/x"), Path("/x"), A))
    assert p["box_rules"]["myocardium"] == "mask" and p["box_rules"]["aorta"].startswith("instances:")


def test_stored_axes_give_radiological_display(tmp_path, spacing):
    """With the registry's stored_axes, a marker stored on the patient's right-anterior side lands top-left in the
    rendered slice and one on the left-posterior side bottom-right."""
    from data_engine.adapters.custom.identity_affine import SIGN
    ax = A["stored_axes"]
    raw = tmp_path / "raw"
    cid = int(A["case_ids"][0])
    lab = np.zeros((64, 64, 12), np.int8)
    img = np.zeros(lab.shape, np.int16)
    img[4:60, 4:60] = 1064
    right = slice(6, 14) if SIGN[ax[0]] < 0 else slice(50, 58)        # i grows to the left when stored 'L'
    left = slice(50, 58) if SIGN[ax[0]] < 0 else slice(6, 14)
    ant = slice(6, 14) if SIGN[ax[1]] < 0 else slice(50, 58)          # j grows posteriorly when stored 'P'
    post = slice(50, 58) if SIGN[ax[1]] < 0 else slice(6, 14)
    lab[right, ant, 2:10] = V["left ventricle"]
    lab[left, post, 2:10] = V["aorta"]
    for arr, name in ((img, f"ct_{cid}_image.nii.gz"), (lab, f"ct_{cid}_label.nii.gz")):
        (raw / ROOT).mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(arr, np.eye(4)), raw / ROOT / name)
    recs = list(iter_dataset(entry(), raw, tmp_path / "w", Counter(), source="raw"))
    assert recs
    for r in recs:
        mask = np.asarray(Image.open(r["mask"]))
        h, w = mask.shape
        y, x = np.nonzero(mask == V["left ventricle"])
        assert y.mean() < h / 2 and x.mean() < w / 2
        y, x = np.nonzero(mask == V["aorta"])
        assert y.mean() > h / 2 and x.mean() > w / 2
        assert r["pixel_mm"] == 0.3 and r["slice_mm"] == 0.75


def test_piece_floor_is_relative_to_the_case_maximum_and_band_limits():
    lab = np.zeros((40, 40, 6), np.uint8)
    lab[5:25, 5:25, 2] = 4                                # 400 px: the chamber's largest cross-section
    lab[5:15, 5:15, 3] = 4                                # 100 px = 0.25 x max: kept at f 0.2
    lab[30:36, 30:36, 3] = 4                              # 36 px = 0.09 x max: cleared
    lab[30:36, 30:36, 5] = 4                              # a slice with only a small piece (a cava): cleared
    lab[1:4, 1:4, 0] = 7                                  # another class is untouched
    out, cleared, before = m.piece_floor(lab.copy(), {4: 0.2})
    assert cleared == {4: 72} and before == {4: 400 + 100 + 72}
    assert (out[:, :, 5] == 4).sum() == 0 and (out[:, :, 3] == 4).sum() == 100 and (out == 7).sum() == 9
    assert m.band_limits(out, [4]) == (2, 3) and m.band_limits(out, [7]) == (0, 0) and m.band_limits(out, [1]) is None
    same, cleared, _ = m.piece_floor(lab.copy(), {})
    assert np.array_equal(same, lab) and cleared == {}


def _vessel_case(raw: Path, cid: int) -> None:
    """Chambers on z 4-11, a small 'cava' piece of the right atrium above (z 12-16) and below (z 1-2) them, a 'vein'
    piece of the left atrium beside its body, a 'branch' piece of the pulmonary artery, the aorta on every slice."""
    lab = np.zeros((64, 64, 20), np.int8)
    img = np.zeros(lab.shape, np.int16)
    img[2:62, 2:62] = 1064
    img[4:60, 4:60, 1:19] = 1600
    lab[30:44, 8:22, 4:10] = V["left ventricle"]          # 196 px
    lab[10:24, 8:22, 4:10] = V["right ventricle"]
    lab[10:24, 26:40, 5:12] = V["right atrium"]           # 196 px body
    lab[14:20, 26:32, 12:17] = V["right atrium"]          # 36 px cava above the body: < 0.2 x 196
    lab[14:20, 26:32, 1:3] = V["right atrium"]            # and below
    lab[30:44, 26:40, 7:12] = V["left atrium"]            # 196 px body
    lab[52:58, 26:32, 7:12] = V["left atrium"]            # 36 px pulmonary vein beside it: cleared
    lab[24:44, 42:62, 10:14] = V["pulmonary artery"]      # 400 px trunk
    lab[4:10, 42:48, 10:14] = V["pulmonary artery"]       # 36 px branch: < 0.1 x 400
    lab[2:10, 52:60, 0:20] = V["aorta"]                   # 64 px on every slice (z 0-19)
    aff = np.diag([0.3, 0.3, 0.75, 1.0])
    for arr, name in ((img, f"ct_{cid}_image.nii.gz"), (lab, f"ct_{cid}_label.nii.gz")):
        (raw / ROOT).mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(arr, aff), raw / ROOT / name)


def test_vessel_extensions_are_cleared_and_slices_stay_in_the_cardiac_band(tmp_path, spacing):
    from scipy import ndimage
    raw = tmp_path / "raw"
    cid = int(A["case_ids"][0])
    _vessel_case(raw, cid)
    st = Counter()
    recs = list(iter_dataset(entry(per_class_slices=20, max_slices=40), raw, tmp_path / "w", st, source="raw"))
    band = [V[n] for n in A["cardiac_band"]]
    assert band and set(A["piece_floor"]) <= set(V)
    zs = sorted(r["z"] for r in recs)
    assert zs and zs[0] == 4 and zs[-1] == 13              # LV/RV bottom (z 4) to the pulmonary artery top (z 13)
    assert st[f"floor_voxels_cleared:{V['right atrium']}"] == 36 * 7
    assert st[f"floor_voxels_cleared:{V['left atrium']}"] == 36 * 5
    assert st[f"floor_voxels_cleared:{V['pulmonary artery']}"] == 36 * 4
    assert st["band_labelled_slices_outside"] == 10 and st["band_labelled_slices"] == 20   # aorta-only z 0-3, 14-19
    for r in recs:
        mask = np.asarray(Image.open(r["mask"]))
        if r["z"] >= 12:
            assert "right atrium" not in r["mask_labels"]  # the cava is never outlined as the atrium
        for name in ("left atrium", "pulmonary artery", "right atrium"):
            if name in r["mask_labels"]:
                _, n = ndimage.label(mask == V[name])
                assert n == 1                              # only the body / trunk, never the small vessel piece
        for b, name in zip(r["boxes"], r["box_labels"]):
            if name in ("left atrium", "right atrium"):
                assert b[2] * b[3] <= 14 * 14              # the box frames the chamber alone


def test_vessel_rules_name_mask_values_classes():
    ctx = Context(ENTRY, Path("/x"), Path("/x"), A)
    floors, band = m.vessel_rules(ctx)
    assert floors and band and set(floors) | set(band) <= set(int(k) for k in A["mask_values"])
    bad = copy.deepcopy(ENTRY)
    bad["adapter_args"]["piece_floor"] = {"superior vena cava": 0.2}
    with pytest.raises(AdapterError, match="not a mask_values class"):
        m.vessel_rules(Context(bad, Path("/x"), Path("/x"), bad["adapter_args"]))
    bad["adapter_args"]["piece_floor"] = {"left atrium": 1.5}
    with pytest.raises(AdapterError, match="fractions"):
        m.vessel_rules(Context(bad, Path("/x"), Path("/x"), bad["adapter_args"]))
