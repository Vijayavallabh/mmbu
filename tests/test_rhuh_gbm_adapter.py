"""RHUH-GBM adapter: package layout parsing (the singular label-map name of RHUH-0035/2, unknown entries, two label maps),
the registry args of both entries against the module's guards, label-map value checks, radiological display, slice
picking, speck cleanup with frozen (dropped) pixels, boxes, the per-volume window, the signal guard (a sequence whose
brain misses the labelled region on a slice is skipped there), and tiny synthetic end-to-end runs of both modes. One
study is stored with a flipped RAS header and must render like its LPS twin. The ADC maps and an excluded patient's
files are unreadable bytes and must never be opened."""
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import rhuh_gbm as m

BAD = b"not a volume - must never be opened"
NATIVES_SUB = ("necrosis", "peritumoral signal alteration", "enhancing tumor")
NATIVES_TP = ("preoperative", "early postoperative", "follow-up")


# ---- layout --------------------------------------------------------------------------------------------------------
def test_parse_file_names_and_the_singular_label_map():
    assert m.parse_file("RHUH-0001/0/RHUH-0001_0_t1ce.nii.gz") == ("RHUH-0001", "0", "t1ce")
    assert m.parse_file("RHUH-0040/2/RHUH-0040_2_segmentations.nii.gz") == ("RHUH-0040", "2", "label")
    assert m.parse_file("RHUH-0035/2/segmentation.nii.gz") == ("RHUH-0035", "2", "label")
    assert m.parse_file("RHUH-0007/1/RHUH-0007_1_adc.nii.gz") == ("RHUH-0007", "1", "adc")
    for rel in ("RHUH-0001/0/RHUH-0001_1_t1ce.nii.gz",       # folder and file time point disagree
                "RHUH-0001/0/RHUH-0002_0_t1ce.nii.gz",       # folder and file patient disagree
                "RHUH-0001/3/RHUH-0001_3_t1ce.nii.gz",       # no such time point
                "RHUH-0001/0/t1ce.nii.gz",                   # the authors' README naming, not the package's
                "RHUH-0001/0/RHUH-0001_0_t1ce.nii",          # not gzipped
                "RHUH-0001/0/RHUH-0001_0_tumor.nii.gz",      # merged masks of the authors' newer pipeline
                "x/RHUH-0001/0/RHUH-0001_0_t1ce.nii.gz"):
        assert m.parse_file(rel) is None, rel


def test_discover_layout_markers_and_errors(tmp_path):
    root = tmp_path / "RHUH-GBM_nii_v1"
    for tp in "012":
        d = root / "RHUH-0001" / tp
        d.mkdir(parents=True)
        for kind in ("flair", "t1", "t1ce", "t2", "adc", "segmentations"):
            (d / f"RHUH-0001_{tp}_{kind}.nii.gz").write_bytes(b"")
    (root / "RHUH-0001.aspera_done").write_text("{}")             # fetcher marker beside the patient folders
    got = m.discover(root)
    assert sorted(got) == [("RHUH-0001", "0"), ("RHUH-0001", "1"), ("RHUH-0001", "2")]
    assert set(got[("RHUH-0001", "1")]) == {"flair", "t1", "t1ce", "t2", "adc", "label"}
    (root / "RHUH-0001" / "2" / "segmentation.nii.gz").write_bytes(b"")       # a second label map in one study
    with pytest.raises(AdapterError, match="two label files"):
        m.discover(root)
    (root / "RHUH-0001" / "2" / "segmentation.nii.gz").unlink()
    (root / "RHUH-0001" / "0" / "notes.txt").write_text("x")                  # anything else: stop and review
    with pytest.raises(AdapterError, match="unexpected entry"):
        m.discover(root)


# ---- registry entries ----------------------------------------------------------------------------------------------
def _load(name):
    import yaml

    from data_engine.registry.ledger import DATASETS
    return yaml.safe_load((DATASETS / f"{name}.yaml").read_text())


def test_registry_entries_match_the_module():
    """Both YAMLs pass the module's own guards; 'parts' would run the custom adapter once per part (duplicate records),
    and nifti_seg-only args (label_pair, images) would be silently ignored."""
    sub, tp = _load("rhuh_gbm_tumor_subregion"), _load("rhuh_gbm_timepoint")
    for e, mode in ((sub, "subregion"), (tp, "timepoint")):
        a = e["adapter_args"]
        assert e["adapter"] == "custom" and e["source"]["download_group"] == "rhuh_gbm" and a["mode"] == mode
        assert not {"parts", "split_from", "split_default", "module", "label_pair", "images", "holdout_frac"} & set(a)
        assert e["split"]["official"] == "none" and e["split"]["group_key"] == "patient_id"
        assert a["root"] == "_fetch/aspera/RHUH-GBM_nii_v1" and int(a["workers"]) <= m.MAX_WORKERS
        assert tuple(a["sequences"]) == m.SEQUENCES and float(a["min_signal_frac"]) == 0.5
        ctx = Context(e, Path("/nonexistent"), Path("/nonexistent"), a)
        rel = "_fetch/aspera/RHUH-GBM_nii_v1/RHUH-0035/2/RHUH-0035_2_t1ce.nii.gz"
        assert ctx.group(rel) == "RHUH-0035"
    ps = m.params_for(Context(sub, Path("/x"), Path("/x"), sub["adapter_args"]))
    assert ps["names"] == {1: "necrosis", 2: "peritumoral signal alteration", 3: "enhancing tumor"}
    assert ps["drop_values"] == {"2": [1]} and ps["select"] == {"0": [1, 2, 3], "1": [1, 2, 3], "2": [2, 3]}
    assert {lab["native"] for lab in sub["labels"]} == set(NATIVES_SUB)
    pt = m.params_for(Context(tp, Path("/x"), Path("/x"), tp["adapter_args"]))
    assert pt["timepoint_labels"] == dict(zip(m.TIMEPOINTS, NATIVES_TP)) and pt["allowed_values"] == [1, 2, 3]
    assert m._exclusions(tp["adapter_args"]) == ({"RHUH-0024"}, set())
    assert not sub["adapter_args"].get("exclude_patients")        # the previously treated patient stays here
    assert m.render_key(ps) == m.render_key(pt)                   # both entries share the slice PNGs


def test_params_guards():
    def ctx(args, natives=NATIVES_SUB):
        e = {"id": "t", "source": {"download_group": "g"}, "labels": [{"native": n} for n in natives]}
        return Context(e, Path("/x"), Path("/x"), args)
    names = {1: "necrosis", 2: "peritumoral signal alteration", 3: "enhancing tumor"}
    with pytest.raises(AdapterError, match="mode"):
        m.params_for(ctx({"mask_values": names}))
    with pytest.raises(AdapterError, match="mask_values"):
        m.params_for(ctx({"mode": "subregion", "mask_values": {1: "necrosis", 2: "peritumoral signal alteration"}}))
    with pytest.raises(AdapterError, match="drop_values"):
        m.params_for(ctx({"mode": "subregion", "mask_values": names, "drop_values": {"3": [1]}}))
    with pytest.raises(AdapterError, match="every mask value"):
        m.params_for(ctx({"mode": "subregion", "mask_values": names, "drop_values": {"1": [1, 2, 3]}}))
    with pytest.raises(AdapterError, match="speck_area"):
        m.params_for(ctx({"mode": "subregion", "mask_values": names, "box_min_area": 16, "speck_area": 4}))
    with pytest.raises(AdapterError, match="sequences"):
        m.params_for(ctx({"mode": "subregion", "mask_values": names, "sequences": ["adc"]}))
    with pytest.raises(AdapterError, match="min_signal_frac"):
        m.params_for(ctx({"mode": "subregion", "mask_values": names, "min_signal_frac": 1.5}))
    assert m.params_for(ctx({"mode": "subregion", "mask_values": names}))["min_signal_frac"] == 0.5   # house default
    tpl = {"0": "preoperative", "1": "early postoperative", "2": "follow-up"}
    with pytest.raises(AdapterError, match="select_values"):
        m.params_for(ctx({"mode": "timepoint", "label_values": tpl}, NATIVES_TP))
    with pytest.raises(AdapterError, match="label_values"):
        m.params_for(ctx({"mode": "timepoint", "select_values": [1], "label_values": {**tpl, "2": "early postoperative"}},
                         NATIVES_TP))
    with pytest.raises(AdapterError, match="carry no mask"):
        m.params_for(ctx({"mode": "timepoint", "select_values": [1], "label_values": tpl, "mask_values": names},
                         NATIVES_TP))
    with pytest.raises(AdapterError, match="exclude_patients"):
        m._exclusions({"exclude_patients": ["RHUH-24"]})
    with pytest.raises(AdapterError, match="exclude_patients"):
        m._exclusions({"exclude_studies": ["RHUH-0024"]})


# ---- volumes, slices, cleanup --------------------------------------------------------------------------------------
def test_label_volume_checks_values():
    lab, why = m.label_volume(np.array([[0, 1], [3, 2]], np.uint16), [1, 2, 3])
    assert why == "ok" and lab.dtype == np.uint8 and lab.tolist() == [[0, 1], [3, 2]]
    assert m.label_volume(np.array([0, 1, 4], np.uint16), [1, 2, 3]) == (None, "unlisted_mask_values")
    assert m.label_volume(np.array([0.0, 0.5]), [1]) == (None, "non_integral_mask")
    assert m.label_volume(np.array([0.0, 2.0], np.float32), [1, 2])[1] == "ok"


def test_display_is_radiological_and_zooms_follow_reorientation():
    s = np.zeros((4, 3), int)                     # RAS slice: axis 0 toward the patient's right, axis 1 toward anterior
    s[3, 2] = 1                                   # most right, most anterior
    s[0, 0] = 2                                   # most left, most posterior
    d = m.display(s)
    assert d.shape == (3, 4) and d[0, 0] == 1 and d[2, 3] == 2
    ornt = np.array([[1, 1], [0, -1], [2, 1]])
    assert m.canonical_zooms([0.5, 0.7, 2.0], ornt) == [0.7, 0.5, 2.0]
    assert m.square_shape((100, 200), 0.5, 1.0) == (100, 400) and m.square_shape((10, 20), 1.0, 1.0) == (10, 20)


def test_pick_slices_keeps_first_and_last():
    area = np.zeros(40, int)
    area[5:35] = 100
    area[20] = 10                                 # below min_area
    assert m.pick_slices(area, 30, 4) == [5, 14, 25, 34]      # 29 candidates: positions 0, 9, 19, 28
    assert m.pick_slices(area, 30, 100) == [i for i in range(5, 35) if i != 20]
    assert m.pick_slices(area, 500, 4) == [] and m.pick_slices(area, 30, 1) == [19]


def test_absorb_specks_with_frozen_pixels():
    lm = np.zeros((20, 20), np.int32)
    lm[2:12, 2:12] = 3                            # enhancing tumor
    lm[5, 5] = 2                                  # 1-px speck of another label inside it -> takes the ring value 3
    lm[8, 8] = 0                                  # pinhole -> filled with 3
    lm[16, 16] = 3                                # isolated speck -> erased
    out, n = m.absorb_specks(lm, [2, 3], speck_area=4)
    assert n == 3 and out[5, 5] == 3 and out[8, 8] == 3 and out[16, 16] == 0
    assert lm[5, 5] == 2                          # input untouched
    frozen = np.zeros_like(lm, bool)
    frozen[8, 8] = True                           # the hole is a dropped value: it stays background
    out2, n2 = m.absorb_specks(lm, [2, 3], speck_area=4, frozen=frozen)
    assert n2 == 2 and out2[8, 8] == 0 and out2[5, 5] == 3
    edge = np.zeros((6, 6), np.int32)
    edge[:, 3:] = 2
    edge[0, 4] = 0                                # background touching the border is not a hole
    same, n3 = m.absorb_specks(edge, [2], speck_area=4)
    assert same is edge and n3 == 0


def test_mask_fields_boxes_and_detection_ok():
    names = {1: "necrosis", 2: "peritumoral signal alteration", 3: "enhancing tumor"}
    lm = np.zeros((30, 40), np.int32)
    lm[2:12, 3:13] = 2                            # 100 px
    lm[20:24, 30:35] = 2                          # 20 px, second component
    lm[5:9, 6:10] = 3                             # 16 px inside the first
    f = m.mask_fields(lm, names, box_min_area=16)
    assert f["mask_values"] == {"2": names[2], "3": names[3]} and f["labels"] == f["mask_labels"]
    assert f["box_labels"] == [names[2], names[2], names[3]] and f["detection_ok"]
    assert f["boxes"][0] == [3.0, 2.0, 10.0, 10.0] and f["boxes"][1] == [30.0, 20.0, 5.0, 4.0]
    assert not m.mask_fields(lm, names, box_min_area=21)["detection_ok"]      # the 20 px component left unboxed


def test_volume_window_is_seeded_over_the_brain():
    data = np.full((10, 10, 10), -3.0, np.float32)          # z-scored background at the volume minimum
    data[2:8, 2:8, 2:8] = np.linspace(0, 10, 216).reshape(6, 6, 6)
    lo, hi = m.volume_window(data, random.Random("k"), [0.0, 1.0], [99.0, 99.9])
    assert 0.0 <= lo < 0.2 and 9.8 < hi <= 10.0             # background ignored
    assert (lo, hi) == m.volume_window(data, random.Random("k"), [0.0, 1.0], [99.0, 99.9])
    flat = np.full((4, 4, 4), 7.0, np.float32)
    lo2, hi2 = m.volume_window(flat, random.Random(0), [0.0, 1.0], [99.0, 99.9])
    assert hi2 > lo2
    assert m.to_uint8(np.array([[lo, hi, lo - 5]]), lo, hi).tolist() == [[0, 255, 0]]


# ---- synthetic end-to-end ------------------------------------------------------------------------------------------
X, Y, Z = 20, 16, 6
AFF_LPS = np.array([[-1.0, 0, 0, 0], [0, -1.0, 0, 15.0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]])   # CaPTk/BraTS-like header
AFF_RAS = np.array([[1.0, 0, 0, -19.0], [0, 1.0, 0, 0.0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]])  # same world, x/y flipped
ROOT = "_fetch/aspera/RHUH-GBM_nii_v1"


def _labels(tp):
    """LPS-indexed label maps: axis 0 toward the patient's left, axis 1 toward posterior; lesion on z 1-4."""
    lab = np.zeros((X, Y, Z), np.uint16)
    lab[1:13, 1:11, 1:5] = 2                      # peritumoral signal alteration
    if tp == "1":
        lab[4:6, 4:6, 1:5] = 3                    # 4 px residual enhancement
        return lab
    lab[3:10, 3:9, 1:5] = 3                       # enhancing tumor
    if tp == "0":
        lab[5:8, 5:7, 1:5] = 1                    # 6 px necrosis
        lab[4, 4, 2] = 0                          # 1 px pinhole in the enhancing tumor
        lab[15:17, 13, 3] = 3                     # 2 px isolated enhancing speck
    else:
        lab[6:8, 6, 1:5] = 1                      # 2 px necrosis, dropped on time point 2
    return lab


def _study(nib, raw, pid, tp, ras=False, label_name=None, cut=None):
    """cut {sequence: [z...]}: that sequence holds no brain on those slices (background only), as where SynthStrip's
    mask of one sequence misses the labelled region."""
    d = raw / ROOT / pid / tp
    d.mkdir(parents=True, exist_ok=True)
    lab = _labels(tp)
    for i, seq in enumerate(m.SEQUENCES):
        img = np.full((X, Y, Z), -3.0, np.float32)            # background constant at the minimum
        img[0:14, 0:12, :] = np.linspace(0.0, 1.0, 14 * 12 * Z).reshape(14, 12, Z) + 0.1 * i
        img[lab == 2] = 2.0
        img[lab == 3] = 4.0
        img[lab == 1] = 3.0
        for z in (cut or {}).get(seq, []):
            img[:, :, z] = -3.0
        arr, aff = (img[::-1, ::-1, :].copy(), AFF_RAS) if ras else (img, AFF_LPS)
        nib.save(nib.Nifti1Image(arr, aff), str(d / f"{pid}_{tp}_{seq}.nii.gz"))
    arr, aff = (lab[::-1, ::-1, :].copy(), AFF_RAS) if ras else (lab, AFF_LPS)
    nib.save(nib.Nifti1Image(arr, aff), str(d / (label_name or f"{pid}_{tp}_segmentations.nii.gz")))
    (d / f"{pid}_{tp}_adc.nii.gz").write_bytes(BAD)          # listed, never opened


def _package(nib, raw, excluded=(), cuts=None):
    """cuts {(patient, time point): {sequence: [z...]}} (see _study)."""
    cuts = cuts or {}
    for tp in "012":
        _study(nib, raw, "RHUH-0001", tp, cut=cuts.get(("RHUH-0001", tp)))
        _study(nib, raw, "RHUH-0002", tp, ras=(tp == "2"), label_name="segmentation.nii.gz" if tp == "2" else None,
               cut=cuts.get(("RHUH-0002", tp)))
    for pid in excluded:                          # unreadable files: the patient must be skipped unread
        for tp in "012":
            d = raw / ROOT / pid / tp
            d.mkdir(parents=True, exist_ok=True)
            for kind in ("flair", "t1", "t1ce", "t2", "adc", "segmentations"):
                (d / f"{pid}_{tp}_{kind}.nii.gz").write_bytes(BAD)
    (raw / ROOT / "RHUH-0001.aspera_done").write_text("{}")


def _entry(mode, extra=None):
    base = {"mode": mode, "root": ROOT, "group_from": "re:(?P<g>RHUH-\\d{4})", "sequences": list(m.SEQUENCES),
            "min_area": 4, "max_slices": 12, "workers": 1}
    if mode == "subregion":
        base.update(mask_values={1: "necrosis", 2: "peritumoral signal alteration", 3: "enhancing tumor"},
                    drop_values={"2": [1]}, box_min_area=4, speck_area=4,
                    timepoints={"0": "preoperative", "1": "early postoperative", "2": "follow-up"})
        natives = NATIVES_SUB
    else:
        base.update(label_values=dict(zip(m.TIMEPOINTS, NATIVES_TP)), select_values=[1, 2, 3])
        natives = NATIVES_TP
    return {"id": f"toy_rhuh_{mode}", "source": {"download_group": "toy_rhuh"}, "adapter": "custom",
            "labels": [{"native": n, "target": n, "provenance": "x"} for n in natives],
            "split": {"use": ["train", "val"], "group_key": "patient_id"},
            "adapter_args": {"module": "data_engine.adapters.custom.rhuh_gbm", **base, **(extra or {})}}


def test_end_to_end_subregion(tmp_path):
    nib = pytest.importorskip("nibabel")
    _package(nib, tmp_path)
    st = Counter()
    recs = list(iter_dataset(_entry("subregion"), tmp_path, stats=st))
    assert st["invalid_records"] == 0 and st["studies:t0"] == st["studies:t1"] == st["studies:t2"] == 2
    assert len(recs) == 6 * 4 * 4                 # 6 studies x 4 slices (z 1-4) x 4 sequences
    assert len({r["relpath"] for r in recs}) == len(recs) == len({r["image"] for r in recs})
    assert {r["group"] for r in recs} == {"RHUH-0001", "RHUH-0002"} and all(r["official_split"] == "train" for r in recs)
    assert all(r["split"] in ("train", "holdout") and r["count"] is None and r["size"] == [X, Y] for r in recs)
    assert all(r["relpath"].startswith(f"{ROOT}/{r['group']}/") and "#axial" in r["relpath"] for r in recs)
    t0 = [r for r in recs if r["group"] == "RHUH-0001" and r["timepoint"] == "preoperative" and r["slice_index"] == 2]
    assert len(t0) == 4 and {r["sequence"] for r in t0} == set(m.SEQUENCES)
    r = t0[0]
    assert r["mask_labels"] == sorted(NATIVES_SUB) and r["detection_ok"]
    # LPS storage: display row = y, column = x (anterior up, patient right on the viewer's left)
    assert r["box_labels"] == ["necrosis", "peritumoral signal alteration", "enhancing tumor"]
    assert r["boxes"] == [[5.0, 5.0, 3.0, 2.0], [1.0, 1.0, 12.0, 10.0], [3.0, 3.0, 7.0, 6.0]]
    lm = np.asarray(Image.open(r["mask"]))
    assert lm.shape == (Y, X) and lm[4, 4] == 3                # pinhole filled with enhancing tumor
    z3 = [x for x in recs if x["group"] == "RHUH-0001" and x["timepoint"] == "preoperative" and x["slice_index"] == 3]
    assert np.asarray(Image.open(z3[0]["mask"]))[13, 15:17].tolist() == [0, 0]      # isolated speck erased
    img = np.asarray(Image.open(r["image"]))
    assert img.shape == (Y, X) and img[6, 6] > img[2, 2] and img[15, 19] == 0      # background at the window floor
    # early postoperative: the 4 px enhancement is a speck (< speck_area 4 is false: kept) -> 2 labels
    t1 = [x for x in recs if x["group"] == "RHUH-0001" and x["timepoint"] == "early postoperative"]
    assert t1 and all(x["mask_labels"] == ["enhancing tumor", "peritumoral signal alteration"] for x in t1)
    # follow-up: necrosis dropped; its pixels stay background (frozen), never filled by enhancing tumor
    t2 = [x for x in recs if x["timepoint"] == "follow-up"]
    assert t2 and all("necrosis" not in x["mask_labels"] for x in t2)
    assert st["dropped_value_slices:1:t2"] == 8 and st["dropped_value_px:1:t2"] == 8 * 2
    for x in t2:
        lm2 = np.asarray(Image.open(x["mask"]))
        assert lm2[6, 6:8].tolist() == [0, 0] and lm2[5, 5] == 3
    # the RAS-header study of RHUH-0002 (singular label-map name) renders exactly like the LPS study of RHUH-0001
    a = {(x["slice_index"], x["sequence"]): x for x in t2 if x["group"] == "RHUH-0001"}
    b = {(x["slice_index"], x["sequence"]): x for x in t2 if x["group"] == "RHUH-0002"}
    assert a.keys() == b.keys()
    for k in a:
        assert a[k]["boxes"] == b[k]["boxes"]
        assert np.array_equal(np.asarray(Image.open(a[k]["mask"])), np.asarray(Image.open(b[k]["mask"])))
    # the same run twice gives the same records and files
    again = list(iter_dataset(_entry("subregion"), tmp_path, stats=Counter()))
    assert [(x["relpath"], x["image"], x["boxes"], x["window"]) for x in again] == \
        [(x["relpath"], x["image"], x["boxes"], x["window"]) for x in recs]


def test_end_to_end_timepoint_shares_slices_and_skips_excluded(tmp_path):
    nib = pytest.importorskip("nibabel")
    _package(nib, tmp_path, excluded=("RHUH-0003",))
    st = Counter()
    recs = list(iter_dataset(_entry("timepoint", {"exclude_patients": ["RHUH-0003", "RHUH-0099"]}), tmp_path, stats=st))
    assert st["skip:excluded_patient_studies"] == 3 and st["exclude_patient_not_found:RHUH-0099"] == 1
    assert st["invalid_records"] == 0 and len(recs) == 6 * 4 * 4
    assert all(r["mask"] is None and r["boxes"] == [] and len(r["labels"]) == 1 for r in recs)
    for r in recs:
        tp = r["relpath"].split("/")[4]
        assert r["labels"] == [dict(zip(m.TIMEPOINTS, NATIVES_TP))[tp]] and r["timepoint"] == r["labels"][0]
    assert Counter(r["labels"][0] for r in recs) == {n: 32 for n in NATIVES_TP}
    # the subregion entry renders the same PNGs for the same (study, sequence, slice)
    sub = {x["relpath"]: x["image"] for x in iter_dataset(_entry("subregion", {"exclude_patients": ["RHUH-0003"]}),
                                                          tmp_path, stats=Counter())}
    assert len(sub) == len(recs) and all(sub[r["relpath"]] == r["image"] for r in recs)
    # a larger min_area picks fewer slices: 120 label px per slice, 119 on z 2 (pinhole), 122 on preoperative z 3 (speck)
    few = list(iter_dataset(_entry("timepoint", {"exclude_patients": ["RHUH-0003"], "min_area": 121}), tmp_path,
                            stats=Counter()))
    assert len(few) == 2 * 4 and {(r["timepoint"], r["slice_index"]) for r in few} == {("preoperative", 3)}
    with pytest.raises(AdapterError, match="group must be the patient"):
        list(iter_dataset(_entry("timepoint", {"exclude_patients": ["RHUH-0003"], "group_from": "parent"}), tmp_path,
                          stats=Counter()))


def test_signal_guard_skips_a_sequence_without_brain_under_the_label(tmp_path):
    """RHUH-0001/0: the T2 holds no brain on slice 2 -> only that (slice, sequence) is skipped. RHUH-0002/1: no sequence
    holds brain on slice 3 -> the slice is dropped (and its label map is not used by any record). Both modes."""
    nib = pytest.importorskip("nibabel")
    _package(nib, tmp_path, cuts={("RHUH-0001", "0"): {"t2": [2]},
                                  ("RHUH-0002", "1"): {s: [3] for s in m.SEQUENCES}})
    for mode in ("subregion", "timepoint"):
        st = Counter()
        recs = list(iter_dataset(_entry(mode), tmp_path, stats=st))
        assert st["invalid_records"] == 0 and len(recs) == 6 * 4 * 4 - 1 - 4, mode
        assert st["skip:no_signal_under_mask:t2"] == 2 and st["skip:no_signal_under_mask:flair"] == 1, mode
        assert st["skip:slice_without_sequences"] == 1, mode
        got = {(r["group"], r["timepoint"], r["slice_index"], r["sequence"]) for r in recs}
        assert ("RHUH-0001", "preoperative", 2, "t2") not in got and ("RHUH-0001", "preoperative", 2, "t1ce") in got
        assert not any(k[:3] == ("RHUH-0002", "early postoperative", 3) for k in got)
        assert ("RHUH-0002", "early postoperative", 2, "t2") in got
    lo = list(iter_dataset(_entry("timepoint", {"min_signal_frac": 0.0}), tmp_path, stats=Counter()))
    assert len(lo) == 6 * 4 * 4                    # the guard off (0.0): every pair is kept


def test_signal_frac():
    region = np.zeros((4, 4), bool)
    region[1:3, 1:3] = True                       # 4 label pixels
    brain = np.zeros((4, 4), bool)
    brain[1, 1:3] = True                          # 2 of them inside the brain
    assert m.signal_frac(brain, region) == 0.5
    assert m.signal_frac(brain, np.zeros((4, 4), bool)) == 0.0


def test_unknown_layout_stops(tmp_path):
    nib = pytest.importorskip("nibabel")
    _package(nib, tmp_path)
    (tmp_path / ROOT / "RHUH-0001" / "1" / "RHUH-0001_1_t1ce (1).nii.gz").write_bytes(BAD)
    with pytest.raises(AdapterError, match="unexpected entry"):
        list(iter_dataset(_entry("subregion"), tmp_path, stats=Counter()))
