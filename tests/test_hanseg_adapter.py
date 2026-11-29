"""HaN-Seg adapter (hanseg_ct): the NRRD reader (axis order, encodings, refusals), the release guards (case files, OAR table
availability with the eye-column mapping, mask grid / binary / overlap checks), the split decided from the set folder
before any read, records through the core on a synthetic LPS release (display orientation, laterality skip, per-class
slices, windows, body crop, boxes per connected component), the member-review rules, and the registry entry. Real-data
tests (skipped when the extracted release or the compact cache are not on disk) check the release layout and the cache
against the verified counts."""
import copy
import gzip
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, compact_root, iter_dataset
from data_engine.adapters.custom import hanseg as hs
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.harness_view import ViewConfig
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_ledger

ENTRY = yaml.safe_load((DATASETS / "hanseg_ct.yaml").read_text())
NATIVES = [lab["native"] for lab in ENTRY["labels"]]
REAL = raw_dir(ENTRY)
# OAR_data.csv header of the release (set_1, verbatim order); the eye columns are renamed by oar_table_columns
TABLE_COLUMNS = ["Arytenoid", "Brainstem", "BuccalMucosa", "A_Carotid_L", "A_Carotid_R", "Esophagus_S", "Cochlea_L",
                 "Cochlea_R", "Cricopharyngeus", "Eye_L", "Eye_R", "Lens_L", "Lens_R", "Glnd_Lacrimal_L", "Glnd_Lacrimal_R",
                 "Glottis", "Larynx_SG", "Lips", "Bone_Mandible", "OpticChiasm", "OpticNrv_L", "OpticNrv_R", "Cavity_Oral",
                 "Parotid_L", "Parotid_R", "Pituitary", "SpinalCord", "Glnd_Submand_L", "Glnd_Submand_R", "Glnd_Thyroid"]
TO_NATIVE = {"Eye_L": "Eye_PL", "Eye_R": "Eye_PR", "Lens_L": "Eye_AL", "Lens_R": "Eye_AR"}
SHAPE = (64, 64, 12)                         # LPS voxel grid: i toward the patient's left, j posterior, k superior
SPACING = (0.8, 0.8, 2.0)


# ---- synthetic release ----------------------------------------------------------------------------------------------------
def write_nrrd(path: Path, arr: np.ndarray, kind: str = "short", encoding: str = "gzip", endian: str = "little",
               spacing=SPACING, origin=(-25.6, -25.6, -12.0), space: str = "left-posterior-superior", extra: str = "") -> None:
    dt = {"short": "i2", "int": "i4", "unsigned char": "u1", "float": "f4"}[kind]
    dt = np.dtype(dt).newbyteorder("<" if endian == "little" else ">") if np.dtype(dt).itemsize > 1 else np.dtype(dt)
    data = np.ascontiguousarray(np.asarray(arr).astype(dt).transpose(2, 1, 0)).tobytes()   # first axis fastest
    if encoding == "gzip":
        data = gzip.compress(data)
    sx, sy, sz = spacing
    head = ["NRRD0004", "# Complete NRRD file format specification at:", f"type: {kind}", "dimension: 3",
            f"space: {space}", "sizes: " + " ".join(str(s) for s in arr.shape),
            f"space directions: ({sx},0,0) (0,{sy},0) (0,0,{sz})", "kinds: domain domain domain"]
    if np.dtype(dt).itemsize > 1:
        head.append(f"endian: {endian}")
    head += [f"encoding: {encoding}", "space origin: ({},{},{})".format(*origin)]
    if extra:
        head.append(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(("\n".join(head) + "\n\n").encode() + data)


def organs(lateral_swap: bool = False) -> dict[str, np.ndarray]:
    """Binary masks on SHAPE (LPS: a larger i is further toward the patient's LEFT, a smaller j more anterior)."""
    def box(i0, i1, j0, j1, k0, k1):
        m = np.zeros(SHAPE, np.uint8)
        m[i0:i1, j0:j1, k0:k1] = 1
        return m
    left, right = (box(46, 52, 26, 38, 2, 8), box(12, 18, 26, 38, 2, 8))
    if lateral_swap:
        left, right = right, left
    mandible = box(12, 18, 12, 20, 0, 4) | box(46, 52, 12, 20, 0, 4)     # two separate pieces on one slice
    return {"Brainstem": box(28, 36, 34, 42, 6, 12), "Cochlea_L": box(44, 48, 35, 39, 8, 10),
            "Cochlea_R": box(16, 20, 35, 39, 8, 10), "Parotid_L": left, "Parotid_R": right,
            "SpinalCord": box(29, 36, 43, 50, 0, 6), "Bone_Mandible": mandible, "Eye_PL": box(40, 46, 6, 12, 9, 12)}


def ct_volume() -> np.ndarray:
    ii, jj = np.meshgrid(np.arange(SHAPE[0]), np.arange(SHAPE[1]), indexing="ij")
    head = ((ii - 32) ** 2 + (jj - 31) ** 2) <= 26 ** 2
    ct = np.full(SHAPE, -1000, np.int16)
    ct[head] = 40
    ct[:, 61:63, :] = 300                                         # couch under the head, a separate piece
    return ct


def write_case(sdir: Path, case: str, masks: dict[str, np.ndarray], kind: str = "short") -> None:
    d = sdir / case
    write_nrrd(d / f"{case}_IMG_CT.nrrd", ct_volume(), kind=kind)
    write_nrrd(d / f"{case}_IMG_MR_T1.nrrd", np.zeros((8, 8, 4), np.int16))
    for name, m in masks.items():
        write_nrrd(d / f"{case}_OAR_{name}.seg.nrrd", m, kind="unsigned char")


def write_table(sdir: Path, avail: dict[str, dict[str, float]]) -> None:
    lines = [";" + ";".join(TABLE_COLUMNS)]
    for case, a in sorted(avail.items()):
        vals = [a.get(TO_NATIVE.get(c, c), 0) for c in TABLE_COLUMNS]
        lines.append(case + ";" + ";".join(f"{v:g}" for v in vals))
    (sdir / "OAR_data.csv").write_text("\n".join(lines) + "\n")


def make_raw(tmp: Path) -> Path:
    raw = tmp / "raw"
    sdir = raw / "HaN-Seg" / "set_1"
    o = organs()
    write_case(sdir, "case_01", o)
    write_case(sdir, "case_02", {k: v for k, v in o.items() if k != "Eye_PL"}, kind="int")
    write_case(sdir, "case_03", organs(lateral_swap=True))
    avail = {c: {n: 1 for n in o} for c in ("case_01", "case_02", "case_03")}
    avail["case_02"].update(Eye_PL=0, Brainstem=0.5)
    write_table(sdir, avail)
    (raw / "HaN-Seg" / "README.md").write_text("# HaN-Seg\n")
    bad = raw / "HaN-Seg" / "set_2" / "case_43"                   # never opened: not a training set folder
    bad.mkdir(parents=True)
    (bad / "case_43_IMG_CT.nrrd").write_bytes(b"not an nrrd")
    (bad.parent / "OAR_data.csv").write_text("garbage")
    return raw


def entry(**over):
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"workers": 1, "min_mm2_default": 4, "min_mm2": {"Cochlea_L": 2, "Cochlea_R": 2},
                              "body_crop_margin_mm": 2, "max_slices": 30, **over})
    return e


def run(raw: Path, tmp: Path, **over):
    st = Counter()
    recs = list(iter_dataset(entry(**over), raw, tmp / "w", st, source="raw"))
    return recs, st


# ---- NRRD reader -------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind,encoding,endian", [("short", "gzip", "little"), ("int", "raw", "big"),
                                                  ("unsigned char", "gzip", "little"), ("float", "raw", "little")])
def test_read_nrrd_axis_order_and_encodings(tmp_path, kind, encoding, endian):
    arr = (np.arange(4 * 5 * 6).reshape(4, 5, 6) % 120).astype(np.int16)
    write_nrrd(tmp_path / "x.nrrd", arr, kind=kind, encoding=encoding, endian=endian, extra="Segment0_Name:=Brainstem")
    got, head = hs.read_nrrd(tmp_path / "x.nrrd")
    assert got.shape == (4, 5, 6) and np.array_equal(got, arr)
    assert head["sizes"] == [4, 5, 6] and head["space"] == "LPS"
    assert np.allclose(head["directions"], np.diag(SPACING)) and np.allclose(head["origin"], [-25.6, -25.6, -12.0])
    assert hs.read_nrrd(tmp_path / "x.nrrd", header_only=True)[0] is None


@pytest.mark.parametrize("extra,match", [("data file: x.raw", "detached"), ("line skip: 2", "line skip")])
def test_read_nrrd_refuses_detached_and_skips(tmp_path, extra, match):
    write_nrrd(tmp_path / "x.nrrd", np.zeros((2, 2, 2), np.int16), extra=extra)
    with pytest.raises(AdapterError, match=match):
        hs.read_nrrd(tmp_path / "x.nrrd")


def test_read_nrrd_refuses_bad_files(tmp_path):
    (tmp_path / "a.nrrd").write_bytes(b"PNG\n")
    with pytest.raises(AdapterError, match="not an NRRD"):
        hs.read_nrrd(tmp_path / "a.nrrd")
    write_nrrd(tmp_path / "b.nrrd", np.zeros((2, 2, 2), np.int16), space="scanner-xyz")
    with pytest.raises(AdapterError, match="unsupported space"):
        hs.read_nrrd(tmp_path / "b.nrrd")
    write_nrrd(tmp_path / "c.nrrd", np.zeros((2, 2, 2), np.int16))
    blob = (tmp_path / "c.nrrd").read_bytes()
    (tmp_path / "c.nrrd").write_bytes(blob[:-4])                  # truncated gzip stream
    with pytest.raises(Exception):
        hs.read_nrrd(tmp_path / "c.nrrd")


def test_ras_affine_and_canonical_axes():
    head = {"directions": np.diag([0.5, 0.5, 2.0]), "origin": np.array([-100.0, -50.0, -300.0]), "space": "LPS"}
    aff = hs.ras_affine(head)
    assert np.allclose(aff[:3, :3], np.diag([-0.5, -0.5, 2.0])) and np.allclose(aff[:3, 3], [100.0, 50.0, -300.0])
    a = np.zeros((4, 3, 2))
    a[0, 0, 0] = 1                                               # LPS voxel (0, 0, 0): the most right and anterior one
    (b,), aff2, zooms = hs.to_canonical([a], aff)
    assert b[3, 2, 0] == 1 and np.allclose(zooms, [0.5, 0.5, 2.0]) and (np.diag(aff2)[:3] > 0).all()


# ---- release layout and guards -----------------------------------------------------------------------------------------
def test_oar_table_maps_the_eye_columns(tmp_path):
    sdir = tmp_path / "s"
    sdir.mkdir()
    write_table(sdir, {"case_01": {"Eye_AL": 1, "Eye_PL": 0.5, "Brainstem": 1}})
    t = hs.read_oar_table(sdir / "OAR_data.csv", NATIVES, TO_NATIVE)
    assert t["case_01"]["Eye_AL"] == 1 and t["case_01"]["Eye_PL"] == 0.5 and t["case_01"]["Lips"] == 0
    with pytest.raises(AdapterError, match="differ from the natives"):
        hs.read_oar_table(sdir / "OAR_data.csv", NATIVES, {})
    (sdir / "OAR_data.csv").write_text(";" + ";".join(TABLE_COLUMNS) + "\ncase_01;" + ";".join(["2"] * 30) + "\n")
    with pytest.raises(AdapterError, match="1 / 0.5 / 0"):
        hs.read_oar_table(sdir / "OAR_data.csv", NATIVES, TO_NATIVE)


def test_case_files_refuse_strangers(tmp_path):
    d = tmp_path / "case_07"
    d.mkdir()
    for n in ("case_07_IMG_CT.nrrd", "case_07_IMG_MR_T1.nrrd", "case_07_OAR_Brainstem.seg.nrrd"):
        (d / n).write_bytes(b"")
    assert set(hs.case_files(d, set(NATIVES))) == {"CT", "MR", "Brainstem"}
    (d / "case_07_OAR_Lens_L.seg.nrrd").write_bytes(b"")          # not a registry native
    with pytest.raises(AdapterError, match="unexpected file"):
        hs.case_files(d, set(NATIVES))


def test_body_box_square_crop_around_the_patient():
    body = np.zeros((100, 120), bool)
    body[30:60, 40:70] = True                                     # patient
    body[90:95, :] = True                                         # couch: separate piece, no label
    lab = np.zeros_like(body)
    lab[40:45, 50:55] = True
    assert hs.body_box(body, lab, 5) == [35, 25, 40, 40]           # 30 x 30 patient + 5 px margin each side, no couch
    body2 = body.copy()
    body2[0:80, 0:3] = True                                       # a second piece holding a label: kept
    lab2 = lab.copy()
    lab2[50, 1] = True
    assert hs.body_box(body2, lab2, 5) == [0, 0, 90, 90]          # 70 x 80 + margins -> 90 x 90, shifted into the slice
    body3 = np.ones((50, 200), bool)                              # wider than tall: the square is cut by the slice
    lab3 = np.zeros_like(body3)
    lab3[20, 100] = True
    assert hs.body_box(body3, lab3, 0) == [0, 0, 200, 50]
    assert hs.body_box(np.zeros((30, 40), bool), np.zeros((30, 40), bool), 3) == [0, 0, 40, 30]


def test_pick_window_rules():
    p = {"ct_windows": [[40, 400]], "window_rules": [{"classes": ["Cochlea_L"], "windows": [[500, 2000]], "prob": 1.0},
                                                     {"classes": ["Brainstem"], "windows": [[40, 80]], "prob": 0.0}]}
    assert hs.pick_window({"Cochlea_L", "Brainstem"}, p, random.Random(0)) == [500.0, 2000.0]
    assert hs.pick_window({"Brainstem"}, p, random.Random(0)) == [40.0, 400.0]
    assert hs.pick_window(set(), p, random.Random(0)) == [40.0, 400.0]


# ---- records through the core ------------------------------------------------------------------------------------------
def test_records_split_groups_and_laterality(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = run(raw, tmp_path)
    assert st["skipped_split:unknown"] == 1                       # set_2 never opened
    assert st["skip:laterality"] == 1 and st["cases:train"] == 3 and st["cases_sliced"] == 2
    assert st["partial_oar:Brainstem"] == 1 and st["absent_oar:Eye_PL"] == 1
    assert {r["group"] for r in recs} == {"case_01", "case_02"} and not st["invalid_records"]
    natives = set(NATIVES)
    seen = Counter()
    for r in recs:
        assert r["official_split"] == "train" and r["split"] in ("train", "holdout")
        assert re.fullmatch(r"HaN-Seg/set_1/case_0[12]/case_0[12]_IMG_CT\.nrrd#axial\d+", r["relpath"])
        assert set(r["mask_labels"]) <= natives and r["labels"][0] in r["mask_labels"]
        assert sorted(set(r["box_labels"])) == r["mask_labels"] and r["detection_ok"]     # every piece >= 4 px here
        assert r["body_part"] == ENTRY["metadata"]["body_part"] and r["count"] is None
        lm = np.asarray(Image.open(r["mask"]))
        assert lm.shape == (r["size"][1], r["size"][0]) == Image.open(r["image"]).size[::-1]
        assert {int(v) for v in np.unique(lm) if v} == {int(k) for k in r["mask_values"]}
        seen.update(r["mask_labels"])
    assert set(seen) == set(organs()) and sum(r["msv_ok"] for r in recs) >= 2
    assert "Eye_PL" not in {n for r in recs if r["group"] == "case_02" for n in r["mask_labels"]}


def test_display_orientation_and_component_boxes(tmp_path):
    raw = make_raw(tmp_path)
    recs, _ = run(raw, tmp_path, body_crop_prob=0.0)
    lr = [r for r in recs if {"Parotid_L", "Parotid_R"} <= set(r["mask_labels"])]
    ap = [r for r in recs if {"Bone_Mandible", "SpinalCord"} <= set(r["mask_labels"])]
    assert lr and ap
    for r in lr:                                                  # patient left on the viewer's right
        lm = np.asarray(Image.open(r["mask"]))
        inv = {n: int(v) for v, n in r["mask_values"].items()}
        assert np.nonzero(lm == inv["Parotid_L"])[1].mean() > np.nonzero(lm == inv["Parotid_R"])[1].mean()
    for r in ap:                                                  # anterior up; the mandible's two pieces boxed apart
        lm = np.asarray(Image.open(r["mask"]))
        inv = {n: int(v) for v, n in r["mask_values"].items()}
        assert np.nonzero(lm == inv["Bone_Mandible"])[0].mean() < np.nonzero(lm == inv["SpinalCord"])[0].mean()
        mb = [b for b, n in zip(r["boxes"], r["box_labels"]) if n == "Bone_Mandible"]
        assert len(mb) == 2 and all(b[2] == 6 and b[3] == 8 for b in mb)
        assert r["crop"] is None and r["size"] == [64, 64]


def test_windows_follow_the_rules(tmp_path):
    raw = make_raw(tmp_path)
    recs, _ = run(raw, tmp_path)
    a = ENTRY["adapter_args"]
    soft = [list(map(float, w)) for w in a["ct_windows"]]
    for r in recs:
        allowed = list(soft)
        for rule in a["window_rules"]:
            if set(rule["classes"]) & set(r["mask_labels"]):
                allowed += [list(map(float, w)) for w in rule["windows"]]
        assert r["ct_window"] in allowed, (r["relpath"], r["ct_window"])
    # the cochlea rule (prob 0.5) gives some cochlea slices a bone window when the draw passes, never others
    bone = [list(map(float, w)) for w in a["window_rules"][0]["windows"]]
    assert not [r for r in recs if r["ct_window"] in bone and not {"Cochlea_L", "Cochlea_R"} & set(r["mask_labels"])]


def test_body_crop_excludes_the_couch_and_keeps_every_label(tmp_path):
    raw = make_raw(tmp_path)
    full, _ = run(raw, tmp_path / "a", body_crop_prob=0.0)
    crop, st = run(raw, tmp_path / "b", body_crop_prob=1.0)
    assert st["slices_cropped"] == len(crop) == len(full)
    by = {r["relpath"]: r for r in full}
    for r in crop:
        x0, y0, w, h = r["crop"]
        assert w == h == r["size"][0] == r["size"][1] and 0 <= x0 and x0 + w <= 64
        assert y0 + h <= 61                                       # the couch (display rows 61-62) is left out
        f = by[r["relpath"]]
        assert r["mask_labels"] == f["mask_labels"] and r["box_labels"] == f["box_labels"]
        assert [[b[0] + x0, b[1] + y0, b[2], b[3]] for b in r["boxes"]] == f["boxes"]


def test_slice_choice_keeps_every_class_and_is_deterministic(tmp_path):
    raw = make_raw(tmp_path)
    a, _ = run(raw, tmp_path / "a", max_slices=4)
    b, _ = run(raw, tmp_path / "b", max_slices=4)
    assert [r["relpath"] for r in a] == [r["relpath"] for r in b] and [r["ct_window"] for r in a] == [r["ct_window"] for r in b]
    per_case = defaultdict(set)
    for r in a:
        per_case[r["group"]].update(r["mask_labels"])
    assert per_case["case_01"] == set(organs())                    # the 8 classes still appear on the 4 slices kept
    assert Counter(r["group"] for r in a)["case_01"] == 4


def test_small_pieces_stay_mask_only(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = run(raw, tmp_path, box_min_side_px=5)              # the 4 x 4 px cochleae are too small to box
    coch = [r for r in recs if {"Cochlea_L", "Cochlea_R"} & set(r["mask_labels"])]
    assert coch and st["unboxed_small:Cochlea_L"] == sum("Cochlea_L" in r["mask_labels"] for r in recs)
    for r in coch:
        assert not {"Cochlea_L", "Cochlea_R"} & set(r["box_labels"]) and r["box_labels"] and r["detection_ok"]
    recs, st = run(raw, tmp_path / "b", min_mm2={"Cochlea_L": 11, "Cochlea_R": 11})    # 10.24 mm2 pieces: erased
    assert not [r for r in recs if {"Cochlea_L", "Cochlea_R"} & set(r["mask_labels"])]


@pytest.mark.parametrize("damage,match", [
    ("extra_mask", "present but OAR table availability 0"),
    ("missing_mask", "missing but OAR table availability 1"),
    ("off_grid", "not on the CT grid"),
    ("not_binary", "not a binary mask"),
    ("overlap", "shares"),
    ("empty", "is empty"),
    ("ct_range", "do not fit int16"),
    ("folder", "case folders differ"),
])
def test_guards_raise(tmp_path, damage, match):
    raw = make_raw(tmp_path)
    d = raw / "HaN-Seg" / "set_1" / "case_01"
    o = organs()
    if damage == "extra_mask":
        write_nrrd(d / "case_01_OAR_Lips.seg.nrrd", o["Brainstem"] * 0 + o["SpinalCord"], kind="unsigned char")
    elif damage == "missing_mask":
        (d / "case_01_OAR_Brainstem.seg.nrrd").unlink()
    elif damage == "off_grid":
        write_nrrd(d / "case_01_OAR_Brainstem.seg.nrrd", o["Brainstem"], kind="unsigned char", origin=(0, 0, 0))
    elif damage == "not_binary":
        write_nrrd(d / "case_01_OAR_Brainstem.seg.nrrd", o["Brainstem"] * 2, kind="unsigned char")
    elif damage == "overlap":
        write_nrrd(d / "case_01_OAR_Brainstem.seg.nrrd", o["Brainstem"] | o["SpinalCord"], kind="unsigned char")
    elif damage == "empty":
        write_nrrd(d / "case_01_OAR_Brainstem.seg.nrrd", o["Brainstem"] * 0, kind="unsigned char")
    elif damage == "ct_range":
        write_nrrd(d / "case_01_IMG_CT.nrrd", ct_volume().astype(np.int32) * 0 + 40000, kind="int")
    elif damage == "folder":
        (raw / "HaN-Seg" / "set_1" / "case_04").mkdir()
    with pytest.raises(AdapterError, match=match):
        run(raw, tmp_path)


def test_no_usable_split_reads_nothing(tmp_path):
    raw = make_raw(tmp_path)
    (raw / "HaN-Seg" / "set_1" / "OAR_data.csv").write_text("garbage")     # would raise if read
    e = entry()
    e["split"]["use"] = ["val"]
    st = Counter()
    assert list(iter_dataset(e, raw, tmp_path / "w", st, source="raw")) == []
    assert st["skipped_split:train"] == 1 and st["skipped_split:unknown"] == 1


# ---- member review, registry and ledger ----------------------------------------------------------------------------------
MEMBER = re.compile(r"HaN-Seg/(README\.md|LICENSE\.txt|set_1/(OAR_data|patient_data)\.csv|"
                    r"set_1/case_(\d\d)/case_(\d\d)_(IMG_CT\.nrrd|IMG_MR_T1\.nrrd|OAR_(\w+)\.seg\.nrrd))")


def test_member_rules():
    cfg = _extract_cfg("hanseg")
    assert cfg["manual_reviewed"] is True
    keep = ["HaN-Seg/README.md", "HaN-Seg/LICENSE.txt", "HaN-Seg/set_1/OAR_data.csv", "HaN-Seg/set_1/patient_data.csv",
            "HaN-Seg/set_1/case_19/case_19_IMG_CT.nrrd", "HaN-Seg/set_1/case_19/case_19_IMG_MR_T1.nrrd"]
    keep += [f"HaN-Seg/set_1/case_42/case_42_OAR_{n}.seg.nrrd" for n in NATIVES]
    assert not [n for n in keep if _excluded(n, cfg["exclude"])]
    for n in ("HaN-Seg/test/case_43/case_43_IMG_CT.nrrd", "HaN-Seg/set_2_Test/x.nrrd", "HaN-Seg/Validation/x.nrrd",
              "val/x.nrrd", "x/VAL/y", "__MACOSX/HaN-Seg/._README.md", "HaN-Seg/.DS_Store"):
        assert _excluded(n, cfg["exclude"]), n


@pytest.mark.skipif(not (REAL / "_downloads" / "HaN-Seg.zip.members.txt").is_file(), reason="member list not on disk")
def test_real_member_list_matches_the_review():
    rows = [ln.split("\t") for ln in (REAL / "_downloads" / "HaN-Seg.zip.members.txt").read_text().splitlines()
            if not ln.startswith("#")]
    assert len(rows) == 1347 and all(st == "keep" for st, _, _ in rows)
    cases, oars = set(), Counter()
    for _, _, name in rows:
        m = MEMBER.fullmatch(name)
        assert m and not re.search(r"(?i)test|valid|eval", name), name
        if m.group(3):
            assert m.group(3) == m.group(4) and 1 <= int(m.group(3)) <= 42
            cases.add(m.group(3))
            if m.group(6):
                assert m.group(6) in NATIVES
                oars[m.group(6)] += 1
    assert len(cases) == 42 and oars["OpticChiasm"] == 41 and all(oars[n] == 42 for n in NATIVES if n != "OpticChiasm")


def test_registry_entry_agrees_with_the_module():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "hanseg"
    assert ENTRY["split"]["use"] == ["train", "val"] and ENTRY["split"]["group_key"] == "patient_id"
    assert sorted(a["mask_values"].values()) == sorted(NATIVES) and sorted(a["mask_values"]) == list(range(1, 31))
    assert a["sets"] == {"set_1": "train"} and a["root"] == "HaN-Seg" and a["axes"] == ["axial"]
    assert set(a["oar_table_columns"].values()) <= set(NATIVES) and a["oar_table_columns"] == TO_NATIVE
    sided = {n for n in NATIVES if n.endswith(("_L", "_R")) or n.startswith("Eye_")}      # Eye_AL / Eye_PR ...
    assert {n for pair in a["lateral_pairs"] for n in pair} == sided and len(sided) == 16
    assert all(r[-1] == "R" and l[-1] == "L" and r[:-1] == l[:-1] for r, l in a["lateral_pairs"])
    assert set(a["min_mm2"]) <= set(NATIVES) and all(set(r["classes"]) <= set(NATIVES) for r in a["window_rules"])
    assert not a["status"].startswith("PROPOSED") and "MR" in a["images"]
    vc = a["verified_counts"]
    assert sum(vc["groups"].values()) == 42 and set(vc["records"]) <= {"train", "holdout"}
    assert set(vc["per_class"]) == set(NATIVES)
    assert all(set(c) <= set(vc["records"]) and all(c[s] <= vc["records"][s] for s in c) for c in vc["per_class"].values())
    lic = ENTRY["license"]
    assert lic["tier"] == "C" and "Podobnik" in lic["permission"] and lic["commercial_ok"] is False
    p = hs.params(Context(ENTRY, Path("/x"), Path("/x"), a))
    assert p["lateral_pairs"][0] == [2, 1] and p["body_part"] == "head and neck"
    assert p["box_storage_side"] == ViewConfig().max_side           # boxes are sized for the renderer's storage geometry


def test_ledger_row_is_approved():
    row = load_ledger()["hanseg_ct"]
    assert row["status"] == "approved" and row["approved_by"] == "Vijayavallabh" and row["approved_date"] == "2026-11-28"
    assert_dataset_approved("hanseg_ct")


# ---- real data (skipped when the release or its cache are not on disk) ------------------------------------------------
@pytest.mark.skipif(not (REAL / "HaN-Seg" / "set_1" / "OAR_data.csv").is_file(), reason="HaN-Seg release not on disk")
def test_real_layout_names_only():
    sdir = REAL / "HaN-Seg" / "set_1"
    table = hs.read_oar_table(sdir / "OAR_data.csv", sorted(NATIVES), ENTRY["adapter_args"]["oar_table_columns"])
    assert len(table) == 42 and table["case_19"]["OpticChiasm"] == 0
    assert {n for n, v in table["case_19"].items() if v == 0.5} == {"Brainstem", "OpticNrv_L", "OpticNrv_R", "Pituitary"}
    assert all(v == 1 for c, t in table.items() if c != "case_19" for v in t.values())
    for c in table:
        files = hs.case_files(sdir / c, set(NATIVES))
        assert set(files) - {"CT", "MR"} == {n for n, v in table[c].items() if v > 0}


def test_real_cache_matches_verified_counts():
    path = compact_root() / "hanseg_ct" / "records.jsonl"
    if not path.is_file():
        pytest.skip("cache not built")
    recs = [json.loads(x) for x in path.read_text().splitlines()]
    vc = ENTRY["adapter_args"]["verified_counts"]
    splits, groups, per_class = Counter(), defaultdict(set), defaultdict(Counter)
    for r in recs:
        splits[r["split"]] += 1
        groups[r["split"]].add(r["group"])
        for n in r["mask_labels"]:
            per_class[n][r["split"]] += 1
        assert r["official_split"] == "train" and r["group"] in r["relpath"]
    assert dict(splits) == vc["records"] and {k: len(v) for k, v in groups.items()} == vc["groups"]
    assert {k: dict(v) for k, v in per_class.items()} == vc["per_class"]
