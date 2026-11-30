"""VerSe adapter on synthetic NIfTI series: series discovery and its guards (training lists, Glocker / validation / test
names, a subject in both editions), the label-map clean-up (levels cut by the field of view), the anchor rule (C1 at the
skull base, the sacrum under L5 / L6, T13 runs split, L6 windows need T12), the vertebrae records (natives = mask values,
boxes, masks), the cross-subject near-duplicate groups, the fracture grading table (training rows only), the member-list
selection and the registry entries."""
import copy
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import yaml

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import verse as V
from data_engine.fetch_lists import verse_members as members
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "verse_vertebrae.yaml").read_text())
FRACTURE = yaml.safe_load((DATASETS / "verse_fracture_grade.yaml").read_text())
ROOTS = {"verse19": "dataset-verse19training/dataset-verse19training", "verse20": "dataset-verse20training/dataset-01training"}
STEP, BONE = 25, 20                     # voxels per level (vertebra + disc), vertebra height


def make_series(root: Path, sid: str, levels: list[int], below: int = 40, above: int = 30, seed: int = 0,
                name: str | None = None, width: int = 20) -> None:
    """A synthetic spine series: `levels` (mask values, cranial first) stacked along S with a body anterior and an arch
    posterior; `below` / `above` voxels of scan beyond the last / first level (1 mm voxels, RAS affine)."""
    n = len(levels)
    nz = below + (n - 1) * STEP + BONE + above
    hu = np.full((44, 48, nz), -100, np.int16)
    lab = np.zeros(hu.shape, np.uint8)
    rng = np.random.default_rng(seed)
    for k, v in enumerate(reversed(levels)):          # caudal-most level at the bottom (low S index)
        z0 = below + k * STEP
        i0 = 22 - width // 2
        lab[i0:i0 + width, 26:40, z0:z0 + BONE] = v           # body (anterior: high A index)
        lab[18:26, 8:18, z0 + 4:z0 + BONE - 2] = v            # arch / spinous process (posterior)
    hu[lab > 0] = 700 + rng.integers(0, 300, int((lab > 0).sum()))
    if below >= 25:
        hu[12:32, 24:42, max(0, below - 30):below - 5] = 900  # sacrum: bone, unlabelled
    stem = name or f"sub-{sid}"
    for area, arr, suffix, dt in (("rawdata", hu, "ct", np.int16), ("derivatives", lab, "seg-vert_msk", np.uint8)):
        d = root / area / f"sub-{sid}"
        d.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(arr.astype(dt), np.eye(4)), str(d / f"{stem}_{suffix}.nii.gz"))


L = {"C": list(range(1, 8)), "T": list(range(8, 20)), "L": list(range(20, 25))}


def make_raw(tmp: Path) -> Path:
    raw = tmp / "raw"
    r19, r20 = raw / ROOTS["verse19"], raw / ROOTS["verse20"]
    make_series(r19, "verse001", [20, 21, 22, 23, 24], seed=1)                       # L1-L5 + sacrum
    make_series(r19, "verse002", L["C"] + [8], above=40, below=10, seed=2)           # C1-T1 under the skull base
    make_series(r19, "verse003", [17, 18, 19, 20, 21, 22, 23], below=20, seed=3)     # T10-L4: no anchor
    make_series(r20, "verse501", [18, 19, 28, 20, 21, 22, 23, 24], seed=4, width=18)   # T11-T13-L5 (13 thoracic)
    make_series(r20, "verse502", [18, 19, 20, 21, 22, 23, 24, 25], seed=5, width=16)   # T11-L6 (6 lumbar)
    make_series(r20, "verse503", [21, 22, 23, 24], above=0, seed=6)                  # L2 cut by the top slice
    return raw


TRAIN = {"verse19": ["verse001", "verse002", "verse003"], "verse20": ["verse501", "verse502", "verse503"]}


def _entry(**args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"train_subjects": copy.deepcopy(TRAIN), "excluded_subjects": ["gl003"], "roots": ROOTS,
                              "workers": 1, "near_dup_max_dist": 0.02, "window_max": 12, "min_part_levels": 3, **args})
    return e


def _run(raw: Path, entry: dict | None = None):
    st = Counter()
    recs = list(iter_dataset(entry or _entry(), raw, raw.parent / "work", st, source="raw"))
    return recs, st


def test_vertebrae_records_anchors_and_cleanup(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = _run(raw)
    by = Counter(r["subject"] for r in recs)
    assert by["verse001"] > 0 and by["verse002"] > 0 and by["verse501"] > 0 and by["verse502"] > 0
    assert by["verse003"] == 0 and st["series_anchor:none"] == 1                     # T10-L4: no L5 above the sacrum
    assert st["vertebra_cut:scan_end_body_cut:L2"] == 1 and by["verse503"] > 0       # L2 erased, L3-L5 still anchored
    assert all("21" not in r["labels"] for r in recs if r["subject"] == "verse503")
    names = ENTRY["adapter_args"]["level_names"]
    for r in recs:
        assert r["official_split"] == "train" and r["labels"] == r["mask_labels"]
        assert set(r["box_labels"]) <= set(r["labels"]) and set(r["labels"]) == set(r["mask_values"].values())
        levels = [names[int(x)] for x in r["labels"]]
        assert sorted(levels) == sorted(r["levels"]) and r["anchors"]
    l1_l5 = [r for r in recs if r["subject"] == "verse001"]
    assert all(r["anchors"] == ["sacrum"] for r in l1_l5)
    assert {"20", "21", "22", "23", "24"} == {x for r in l1_l5 for x in r["labels"]}
    cerv = [r for r in recs if r["subject"] == "verse002"]
    assert all(r["anchors"] == ["C1"] and "1" in r["labels"] for r in cerv)
    t13 = [r for r in recs if r["subject"] == "verse501"]
    assert t13 and all("28" not in r["labels"] and not {"18", "19"} & set(r["labels"]) for r in t13)   # L1-L5 only
    l6 = [r for r in recs if r["subject"] == "verse502"]
    assert l6 and all("25" in r["labels"] and "19" in r["labels"] for r in l6)       # every L6 part shows T12
    assert not st.get("invalid_records") and st["series_loaded"] == 6


def test_masks_and_boxes_are_consistent(tmp_path):
    from PIL import Image
    raw = make_raw(tmp_path)
    recs, _ = _run(raw)
    r = next(x for x in recs if x["subject"] == "verse001" and x["plane"] == "sagittal")
    lm = np.asarray(Image.open(r["mask"]))
    assert lm.shape[::-1] == tuple(r["size"]) == Image.open(r["image"]).size
    assert {int(k) for k in r["mask_values"]} == {int(v) for v in np.unique(lm) if v}
    for b, lab in zip(r["boxes"], r["box_labels"]):
        x, y, w, h = b
        val = [int(k) for k, n in r["mask_values"].items() if n == lab][0]
        inside = lm[int(y):int(y + h), int(x):int(x + w)] == val
        assert inside.mean() > 0.5                                                    # the box sits on that level's body
    assert Path(r["image"]).parent.parent.name == "vertebrae" and r["group"] == "verse001"


def test_near_duplicate_subjects_share_a_group(tmp_path):
    raw = make_raw(tmp_path)
    r19 = raw / ROOTS["verse19"]
    for area in ("rawdata", "derivatives"):                                          # verse004 = a copy of verse001
        src = r19 / area / "sub-verse001"
        dst = r19 / area / "sub-verse004"
        dst.mkdir(parents=True)
        for f in src.iterdir():
            (dst / f.name.replace("verse001", "verse004")).write_bytes(f.read_bytes())
    e = _entry()
    e["adapter_args"]["train_subjects"]["verse19"].append("verse004")
    recs, st = _run(raw, e)
    g = {r["subject"]: r["group"] for r in recs}
    assert g["verse004"] == g["verse001"] == "verse001" and st["near_dup_series_pairs_across_subjects"] >= 1
    assert len({r["split"] for r in recs if r["subject"] in ("verse001", "verse004")}) == 1
    assert g["verse002"] == "verse002"


@pytest.mark.parametrize("damage", ["validation_zip_folder", "glocker_folder", "unlisted_subject", "both_editions",
                                    "missing_subject"])
def test_guards_raise(tmp_path, damage):
    raw = make_raw(tmp_path)
    e = _entry()
    if damage == "validation_zip_folder":
        (raw / "dataset-verse19validation").mkdir()
    elif damage == "glocker_folder":
        (raw / ROOTS["verse20"] / "rawdata" / "sub-gl003").mkdir()
    elif damage == "unlisted_subject":
        make_series(raw / ROOTS["verse19"], "verse099", [22, 23, 24])
    elif damage == "both_editions":
        make_series(raw / ROOTS["verse20"], "verse001", [22, 23, 24])
        e["adapter_args"]["train_subjects"]["verse20"].append("verse001")
    else:
        e["adapter_args"]["train_subjects"]["verse19"].append("verse098")
    with pytest.raises(AdapterError):
        _run(raw, e)


def test_unknown_mask_value_raises(tmp_path):
    raw = make_raw(tmp_path)
    make_series(raw / ROOTS["verse19"], "verse005", [22, 23, 26])                    # 26 = sacrum: never a label
    e = _entry()
    e["adapter_args"]["train_subjects"]["verse19"].append("verse005")
    with pytest.raises(AdapterError, match="level_names"):
        _run(raw, e)


def test_no_usable_split_reads_nothing(tmp_path):
    e = _entry()
    e["split"]["use"] = ["val"]
    raw = tmp_path / "raw"
    raw.mkdir()
    recs, st = _run(raw, e)
    assert not recs and st["skipped_split:train"] == 1


def test_fov_cuts_scan_end_and_faces():
    """(z, y, x) label maps, dense values: a body on the last axial slice is cut; a spinous-process tip on it is kept;
    a transverse-process tip on a lateral face is kept; a body sliced by a lateral face is cut."""
    p = {"level_names": ENTRY["adapter_args"]["level_names"], "box_min_area": 4, "edge_body_frac": 0.2,
         "edge_min_volume_ratio": 0.6, "fov_face_max_frac": 0.02}
    p["level_names"] = {int(k): v for k, v in p["level_names"].items()}
    order = V.subject_order({20, 21, 22})
    d = {v: order.index(v) + 1 for v in (20, 21, 22)}

    def spine(top_body_cut: bool, tip_on_top: bool, lateral: str | None):
        lab = np.zeros((90, 40, 60), np.uint8)                  # y runs anterior -> posterior
        for k, v in enumerate((22, 21, 20)):                    # L3 at the bottom, L1 at the top
            z0 = 5 + 28 * k
            lab[z0:z0 + 22, 4:18, 20:40] = d[v]                 # body (anterior)
            lab[z0 + 4:z0 + 18, 24:34, 27:33] = d[v]            # arch (posterior, behind the canal)
            lab[z0 + 8:z0 + 12, 24:28, 10:50] = d[v]            # transverse processes
        if top_body_cut:
            lab[61:90, 4:18, 20:40] = d[20]                     # L1's body runs into the last slice
        if tip_on_top:
            lab[75:90, 30:32, 29:31] = d[20]                    # only a spinous-process tip reaches it
        if lateral == "tip":
            lab[13:17, 24:28, 0:10] = d[22]                     # L3 transverse process reaches the lateral face
        if lateral == "body":
            lab[5:27, 4:18, 0:20] = d[22]                       # L3 body sliced by the lateral face
        return lab

    st = Counter()
    lab = spine(True, False, None)
    assert V.fov_cuts(lab, order, p, st) == {20: "scan_end_body_cut"} and not (lab == d[20]).any()
    st = Counter()
    lab = spine(False, True, "tip")
    assert V.fov_cuts(lab, order, p, st) == {} and st["vertebra_at_scan_end_kept:L1"] == 1
    assert st["vertebra_at_fov_face_kept:L3"] == 1
    lab = spine(False, False, "body")
    assert V.fov_cuts(lab, order, p, Counter()) == {22: "fov_face"}


def test_level_runs_split_t13_and_subject_order():
    order = V.subject_order({18, 19, 28, 20, 21})
    assert order[18:21] == [19, 28, 20] and 25 not in order
    assert V.subject_order({20, 21}) == list(range(1, 20)) + list(range(20, 25))
    present = [order.index(v) for v in (18, 19, 28, 20, 21)]
    assert V.level_runs(present, order) == [present[:3], present[3:]]


def test_fracture_grades_only_training_rows(tmp_path):
    csv_path = tmp_path / "grades.csv"
    csv_path.write_text("subject,level,grade\nverse001,L1,0\nverse001,L2,2\nverse777,L1,1\nsub-verse502,T12,3\n")
    a = {"grades_columns": {"subject": "subject", "level": "level", "grade": "grade"},
         "grade_values": {"0": "0", "1": "1", "2": "2", "3": "3"}}
    st = Counter()
    level_values = {n: int(v) for v, n in ENTRY["adapter_args"]["level_names"].items()}
    got = V.read_grades(csv_path, a, {"verse001", "verse502"}, level_values, st)
    assert got == {"verse001": {"L1": "0", "L2": "2"}, "verse502": {"T12": "3"}} and st["grade_rows_not_training_subject"] == 1


WIDE_HEADER = "ID;T1;T2;T3;T4;T5;T6;T7;T8;T9;T10;T11;T12;L1;L2;L3;L4;L5;L6;T13"


def _wide_row(sid: str, **grades) -> str:
    return ";".join([sid] + [str(grades.get(c, "")) for c in WIDE_HEADER.split(";")[1:]])


def _fracture_entry(raw: Path, rows: list[str], **args) -> dict:
    e = copy.deepcopy(FRACTURE)
    (raw / "grades.csv").write_text("\n".join(rows) + "\n")
    e["adapter_args"].update({"grades_file": "grades.csv", "workers": 1, **args})
    return e


def test_fracture_records_and_shared_groups(tmp_path, monkeypatch):
    raw = make_raw(tmp_path)
    vert = _entry()
    monkeypatch.setattr("data_engine.registry.ledger.load_entries", lambda *a, **k: {"verse_vertebrae": vert})
    frac = _fracture_entry(raw, [WIDE_HEADER, _wide_row("001", L1=0, L3=2, L4=5), _wide_row("777", L2=3),
                                 _wide_row("503", L2=1, L4=3)])          # the real table's format (registry adapter_args)
    recs, st = _run(raw, frac)
    got = sorted((r["subject"], r["vertebra"], r["box_labels"][0]) for r in recs)
    assert got == [("verse001", "L1", "0"), ("verse001", "L3", "2"), ("verse503", "L4", "3")]
    assert st["grade_rows_not_training_subject"] == 1                                 # verse777 is not a training subject
    assert st["grade_cells_unmapped_code:5"] == 1                                     # undocumented code: never a label
    assert st["graded_level_skipped:erased_at_scan_edge"] == 1                        # verse503 L2 was cut by the scan end
    for r in recs:
        assert r["labels"] == [] and r["mask_values"] == {"1": r["box_labels"][0]} and len(r["boxes"]) == 1
    vrecs, _ = _run(raw, vert)
    side = {(r["subject"], r["group"], r["split"]) for r in vrecs}
    assert {(r["subject"], r["group"], r["split"]) for r in recs} <= side             # same group and holdout side


def test_wide_grade_table_guards(tmp_path):
    a = copy.deepcopy(FRACTURE["adapter_args"])
    level_values = {n: int(v) for v, n in ENTRY["adapter_args"]["level_names"].items()}
    path = tmp_path / "g.csv"
    path.write_text("\n".join([WIDE_HEADER, _wide_row("201", T12=0, L1=1), _wide_row("004", L2=2)]) + "\n")
    st = Counter()
    assert V.read_grades(path, a, {"verse201", "verse401"}, level_values, st) == {"verse201": {"T12": "0", "L1": "1"}}
    path.write_text("\n".join([WIDE_HEADER, _wide_row("004", L2=4)]) + "\n")        # a code without a grade_values entry
    with pytest.raises(AdapterError, match="grade_values"):
        V.read_grades(path, a, {"verse004"}, level_values, Counter())
    path.write_text("ID;T1;S1\n004;0;0\n")                                           # a column that is no level name
    with pytest.raises(AdapterError, match="level names"):
        V.read_grades(path, a, {"verse004"}, level_values, Counter())


def _member_names(train19, train20, gl=("gl003",)):
    out = ["__MACOSX/dataset-verse19training/derivatives/sub-verse004/._x"]
    for s in train19:
        for area, sfx in (("rawdata", ("ct.nii.gz", "ct.json")),
                          ("derivatives", ("seg-vert_msk.nii.gz", "seg-subreg_ctd.json", "seg-vert_snp.png"))):
            out += [f"dataset-verse19training/{area}/sub-{s}/sub-{s}_{x}" for x in sfx]
    for s in list(train20) + list(gl):
        for area, sfx in (("rawdata", ("ct.nii.gz",) + (() if s.startswith("gl") else ("ct.json",))),
                          ("derivatives", ("seg-vert_msk.nii.gz", "seg-subreg_ctd.json", "seg-vert_snp.png"))):
            out += [f"dataset-01training/{area}/sub-{s}/sub-{s}_dir-ax_{x}" for x in sfx]
    return out + ["dataset-01training/.DS_Store", "dataset-01training/derivatives/sub-gl003/.DS_Store"]


def test_member_selection_and_layout_drift():
    names = _member_names(["verse004", "verse005"], ["verse500"])
    keep19, c19 = members.select("dataset-verse19training.zip", [n for n in names if "01training" not in n],
                                 {"verse004", "verse005"}, {"gl003"})
    assert len(keep19) == 8 and c19["skip:snapshot_png"] == 2 and c19["skip:macos_fork"] == 1
    keep20, c20 = members.select("dataset-verse20training.zip", [n for n in names if n.startswith("dataset-01")],
                                 {"verse500"}, {"gl003"})
    assert len(keep20) == 4 and c20["skip:glocker_subject"] == 4 and c20["skip:ds_store"] == 2
    assert not any("gl003" in n or n.endswith("snp.png") for n in keep19 + keep20)
    with pytest.raises(ValueError):                                                  # a subject not on the list
        members.select("dataset-verse19training.zip", names[:7] + ["dataset-verse19training/rawdata/sub-verse009/"
                                                                   "sub-verse009_ct.nii.gz"], {"verse004"}, {"gl003"})
    with pytest.raises(ValueError):                                                  # a training subject missing a file
        members.select("dataset-verse19training.zip", [n for n in names if "verse005_ct.json" not in n
                                                       and "01training" not in n], {"verse004", "verse005"}, {"gl003"})


def test_committed_member_list_and_fetch_config():
    import json
    from data_engine.download import _extract_cfg, include_names
    cfg = _extract_cfg("verse")
    data = json.loads(members.OUT.read_text())
    names = include_names(cfg)
    assert cfg["range_members"] is True and cfg["include_from"] == "fetch_lists/verse_members.json" and cfg["into_stem"]
    assert data["n_members"] == len(names) == 527
    assert not [n for n in names if members.excluded(n, cfg["exclude"])]
    assert not [n for n in names if "sub-gl" in n or "__MACOSX" in n or n.endswith("snp.png")]
    subjects = {n.split("/")[2].removeprefix("sub-") for n in names if "/sub-" in n}
    a = ENTRY["adapter_args"]
    assert subjects == set(a["train_subjects"]["verse19"]) | set(a["train_subjects"]["verse20"])
    refs = {r["ref"] for r in ENTRY["source"]["download"]}
    assert set(data["sources"]) == refs


def test_registry_entries():
    a, f = ENTRY["adapter_args"], FRACTURE["adapter_args"]
    assert ENTRY["adapter"] == FRACTURE["adapter"] == "custom" and ENTRY["split"]["use"] == FRACTURE["split"]["use"] == ["train"]
    assert ENTRY["source"]["download_group"] == FRACTURE["source"]["download_group"] == "verse"
    assert {int(k) for k in a["level_names"]} == set(V.ORDER)
    assert {lab["native"] for lab in ENTRY["labels"]} == {str(k) for k in a["level_names"]}
    assert len(a["train_subjects"]["verse19"]) == 67 and len(a["train_subjects"]["verse20"]) == 51
    assert not set(a["train_subjects"]["verse19"]) & set(a["train_subjects"]["verse20"])
    assert a["roots"] == ROOTS and set(a["excluded_subjects"]) == {f"gl{n}" for n in
                                                                    ("003", "016", "047", "090", "124", "240", "247",
                                                                     "295", "364", "453")}
    assert {"*validation*", "*test*", "*sub-gl*"} <= set(a["never_open"]) and 0 < a["near_dup_max_dist"] < 0.3
    assert a["mode"] == "vertebrae" and f["mode"] == "fracture"
    assert not a["status"].startswith(("PROPOSED", "PENDING"))
