"""UCSF-PDGM adapter: metadata IDs and rows, package layout discovery, the BraTS 2021 links and patient sides against
the pinned brain-tumour crosswalk (follow-up scans, the pinned follow-up link, conflicting sides, left-over crosswalk
rows, wrong patient numbers and cohorts), the registry args of all four entries against the module's guards, the
label/slice/speck/window helpers, and tiny synthetic end-to-end runs of both modes: a follow-up scan is grouped and
sided with its patient, a patient without a BraTS link takes core's hash, a patient linked only through its follow-up
takes the follow-up's crosswalk side, and the files of a scan whose label value is skipped are never opened."""
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import brain_tumour_lists as bl
from data_engine.adapters.custom import ucsf_pdgm as m
from data_engine.registry.ledger import DATASETS

BAD = b"not a volume - must never be opened"
ENTRIES = ("ucsf_pdgm_tumor_subregion", "ucsf_pdgm_diagnosis", "ucsf_pdgm_who_grade", "ucsf_pdgm_mgmt")
SUB_NATIVES = ("non-enhancing/necrotic tumor", "surrounding FLAIR abnormality", "enhancing tumor")
COLS = ["ID", "Sex", "WHO CNS Grade", "Final pathologic diagnosis (WHO 2021)", "MGMT status", "BraTS21 ID",
        "BraTS21 Segmentation Cohort", "BraTS21 MGMT Cohort"]


# ---- identifiers, metadata and layout --------------------------------------------------------------------------------
def test_scan_ids_and_patients():
    assert m.scan_id("UCSF-PDGM-004") == "UCSF-PDGM-0004" and m.scan_id(" UCSF-PDGM-541 ") == "UCSF-PDGM-0541"
    assert m.scan_id("UCSF-PDGM-0433_FU007d") == "UCSF-PDGM-0433_FU007d"
    for bad in ("UCSF-PDGM-04", "UCSF-PDGM-0433_FU7d", "UPENN-GBM-00001", "UCSF-PDGM-00433", ""):
        with pytest.raises(AdapterError):
            m.scan_id(bad)
    assert m.patient_of("UCSF-PDGM-0433_FU007d") == "UCSF-PDGM-0433" and m.patient_of("UCSF-PDGM-0004") == "UCSF-PDGM-0004"
    with pytest.raises(AdapterError):
        m.patient_of("UCSF-PDGM-004")


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in COLS})


def _row(i, grade="4", dx="Glioblastoma, IDH-wildtype", mgmt="positive", brats="", t1="", t2=""):
    return {"ID": i, "Sex": "M", "WHO CNS Grade": grade, "Final pathologic diagnosis (WHO 2021)": dx,
            "MGMT status": mgmt, "BraTS21 ID": brats, "BraTS21 Segmentation Cohort": t1, "BraTS21 MGMT Cohort": t2}


def test_read_metadata(tmp_path):
    p = tmp_path / "meta.csv"
    _write_csv(p, [_row("UCSF-PDGM-004", brats=" BraTS2021_00001 "), _row("UCSF-PDGM-433"),
                   _row("UCSF-PDGM-0433_FU007d")])
    meta = m.read_metadata(p)
    assert sorted(meta) == ["UCSF-PDGM-0004", "UCSF-PDGM-0433", "UCSF-PDGM-0433_FU007d"]
    assert meta["UCSF-PDGM-0004"]["BraTS21 ID"] == "BraTS2021_00001"           # stripped
    _write_csv(p, [_row("UCSF-PDGM-004"), _row("UCSF-PDGM-0004")])
    with pytest.raises(AdapterError, match="twice"):
        m.read_metadata(p)
    _write_csv(p, [_row("UCSF-PDGM-0433_FU007d")])                           # a follow-up without its patient
    with pytest.raises(AdapterError, match="no row of its patient"):
        m.read_metadata(p)
    p.write_text("ID,Sex\nUCSF-PDGM-004,M\n")
    with pytest.raises(AdapterError, match="lacks the columns"):
        m.read_metadata(p)


def test_discover_layout_markers_and_errors(tmp_path):
    root = tmp_path / "UCSF-PDGM-v5"
    for scan in ("UCSF-PDGM-0004", "UCSF-PDGM-0433_FU007d"):
        d = root / f"{scan}_nifti"
        d.mkdir(parents=True)
        for kind in m.KINDS:
            (d / f"{scan}_{kind}.nii.gz").write_bytes(b"")
        (d / m.MARKER).write_text("{}")                                     # the fetcher's per-folder marker
    got = m.discover(root)
    assert sorted(got) == ["UCSF-PDGM-0004", "UCSF-PDGM-0433_FU007d"]
    assert set(got["UCSF-PDGM-0433_FU007d"]) == set(m.KINDS)
    for stray in ("UCSF-PDGM-0004_nifti/UCSF-PDGM-0004_T1c_bias.nii.gz",         # never-fetched copies
                  "UCSF-PDGM-0004_nifti/UCSF-PDGM-0005_FLAIR.nii.gz",            # folder and file disagree
                  "UCSF-PDGM-0004_nifti/UCSF-PDGM-0004_FLAIR.nii.gz.partial"):   # an unfinished transfer
        (root / stray).write_bytes(b"")
        with pytest.raises(AdapterError, match="unexpected entry"):
            m.discover(root)
        (root / stray).unlink()
    (root / "notes.txt").write_text("x")
    with pytest.raises(AdapterError, match="unexpected entry"):
        m.discover(root)


# ---- BraTS 2021 links and patient sides ------------------------------------------------------------------------------
NS, FRAC = "toyns", 0.5


def _other(side):
    return "holdout" if side == "train" else "train"


def _cw_rec(b, ucsf=None, side=None, collection="UCSF-PDGM", t1="Training", t2="Training", patient=None):
    """A crosswalk record; `side` other than the hash side is carried by an MSD-style source (as the real file does)."""
    patient = patient or b
    rec = {"brats21_id": b, "patient": patient, "collection": collection, "site_id": "18", "tcia_patient_id": None,
           "ucsf_id": ucsf, "upenn_id": None, "msd01_case": None, "msd01_group": None, "task1_cohort": t1,
           "task2_cohort": t2, "side": bl.hash_side(NS, patient, FRAC), "side_source": "hash"}
    if side is not None and side != rec["side"]:
        rec.update(side=side, side_source="msd01", msd01_case=f"BRATS_{b[-3:]}", msd01_group=f"g{b[-3:]}")
    return rec


def _cw(recs) -> bl.Crosswalk:
    return bl.parse(json.dumps({"holdout": {"namespace": NS, "frac": FRAC}, "patients": recs}).encode())


def _meta(rows):
    return {m.scan_id(r["ID"]): {c: r.get(c, "") for c in COLS} for r in rows}


def _toy_entry(group="toy_ucsf"):
    return {"id": "toy", "source": {"download_group": group}, "labels": [], "split": {"use": ["train", "val"]}}


def test_brats_links_and_sides():
    recs = [_cw_rec("BraTS2021_00001", "UCSF-PDGM-0004"),
            _cw_rec("BraTS2021_00002", "UCSF-PDGM-0315", side="holdout", t2=""),     # renamed: now 0433_FU007d
            _cw_rec("BraTS2021_00003", "UCSF-PDGM-0433", side="holdout"),
            _cw_rec("BraTS2021_00004", "UCSF-PDGM-0006", side="holdout"),            # renamed: now 0391_FU016d
            _cw_rec("BraTS2021_00005", None, collection="UCSF-PDGM_Additional")]     # not in UCSF-PDGM: ignored
    cw = _cw(recs)
    rows = [_row("UCSF-PDGM-004", brats="BraTS2021_00001", t1="Training", t2="Training"),
            _row("UCSF-PDGM-005"),
            _row("UCSF-PDGM-433", brats="BraTS2021_00003", t1="Training", t2="Training"),
            _row("UCSF-PDGM-0433_FU007d", brats="BraTS2021_00002", t1="Training"),
            _row("UCSF-PDGM-391"),
            _row("UCSF-PDGM-0391_FU016d")]
    meta = _meta(rows)
    pinned = {"UCSF-PDGM-0391_FU016d": "BraTS2021_00004"}
    links = m.brats_links(meta, cw, pinned)
    assert links == {"UCSF-PDGM-0004": "BraTS2021_00001", "UCSF-PDGM-0433": "BraTS2021_00003",
                     "UCSF-PDGM-0433_FU007d": "BraTS2021_00002", "UCSF-PDGM-0391_FU016d": "BraTS2021_00004"}
    ctx = Context(_toy_entry(), Path("."), Path("."), {})
    sides = m.patient_sides(ctx, meta, links, cw)
    assert sorted(sides) == ["UCSF-PDGM-0004", "UCSF-PDGM-0005", "UCSF-PDGM-0391", "UCSF-PDGM-0433"]
    assert sides["UCSF-PDGM-0004"] == {"side": cw.side("BraTS2021_00001"), "source": "crosswalk",
                                       "brats": ["BraTS2021_00001"], "keys": ["BraTS2021_00001"]}
    assert sides["UCSF-PDGM-0005"] == {"side": ctx.assign("UCSF-PDGM-0005"), "source": "hash", "brats": [], "keys": []}
    # a patient linked only through its follow-up takes the follow-up's side; two IDs of one patient share theirs
    assert sides["UCSF-PDGM-0391"]["side"] == "holdout" and sides["UCSF-PDGM-0391"]["brats"] == ["BraTS2021_00004"]
    assert sides["UCSF-PDGM-0433"]["side"] == "holdout" and sides["UCSF-PDGM-0433"]["keys"] == \
        ["BraTS2021_00002", "BraTS2021_00003"]
    # without the pinned follow-up link the crosswalk row of the old number 6 is left over: stop
    with pytest.raises(AdapterError, match="linked to no scan"):
        m.brats_links(meta, cw, {})
    # the two scans of one patient on different crosswalk sides: stop
    flipped = [dict(r) for r in recs]
    flipped[1] = _cw_rec("BraTS2021_00002", "UCSF-PDGM-0315", side="train", t2="")
    cw2 = _cw(flipped)
    with pytest.raises(AdapterError, match="different crosswalk sides"):
        m.patient_sides(ctx, meta, m.brats_links(meta, cw2, pinned), cw2)
    # unknown, foreign-collection and malformed IDs; one ID for two scans
    for brats, msg in (("BraTS2021_09999", "not a 'UCSF-PDGM' row"), ("BraTS2021_00005", "not a 'UCSF-PDGM' row"),
                       ("BraTS2021_5", "malformed"), ("BraTS2021_00001", "linked to two scans")):
        with pytest.raises(AdapterError, match=msg):
            m.brats_links({**meta, "UCSF-PDGM-0005": _meta([_row("UCSF-PDGM-005", brats=brats)])["UCSF-PDGM-0005"]},
                          cw, pinned)
    # a baseline scan linked to a crosswalk row of another patient number
    extra = _cw(recs + [_cw_rec("BraTS2021_00006", "UCSF-PDGM-0007")])
    with pytest.raises(AdapterError, match="gives BraTS2021_00006 to UCSF-PDGM-0007"):
        m.brats_links({**meta, "UCSF-PDGM-0005": _meta([_row("UCSF-PDGM-005", brats="BraTS2021_00006")])
                       ["UCSF-PDGM-0005"]}, extra, pinned)
    # a follow-up linked to a crosswalk row whose number still is a scan of its own (not a renamed ID)
    own = _cw(recs + [_cw_rec("BraTS2021_00006", "UCSF-PDGM-0005")])
    with pytest.raises(AdapterError, match="is a scan of its own"):
        m.brats_links(meta, own, {"UCSF-PDGM-0391_FU016d": "BraTS2021_00006"})
    wrong_cohort = {**meta, "UCSF-PDGM-0004": _meta([_row("UCSF-PDGM-004", brats="BraTS2021_00001", t1="Validation",
                                                         t2="Training")])["UCSF-PDGM-0004"]}
    with pytest.raises(AdapterError, match="Segmentation Cohort"):
        m.brats_links(wrong_cohort, cw, pinned)
    with pytest.raises(AdapterError, match="already links"):
        m.brats_links(meta, cw, {**pinned, "UCSF-PDGM-0433_FU007d": "BraTS2021_00004"})
    with pytest.raises(AdapterError, match="not a follow-up"):
        m.brats_links(meta, cw, {"UCSF-PDGM-0005": "BraTS2021_00004"})
    with pytest.raises(AdapterError, match="linked to two scans"):
        m.brats_links(meta, cw, {"UCSF-PDGM-0391_FU016d": "BraTS2021_00002"})


# ---- registry entries and the pinned crosswalk -----------------------------------------------------------------------
def _yaml(name):
    return yaml.safe_load((DATASETS / f"{name}.yaml").read_text())


def test_registry_entries_match_the_module():
    entries = {e: _yaml(e) for e in ENTRIES}
    keys = set()
    for eid, e in entries.items():
        a = e["adapter_args"]
        assert e["adapter"] == "custom" and e["source"]["download_group"] == "ucsf_pdgm", eid
        assert a["mode"] == ("subregion" if eid.endswith("subregion") else "clinical"), eid
        assert not {"parts", "module", "group_from", "split_from", "holdout_namespace"} & set(a), eid
        assert a["root"] == m.ROOT and a["metadata"] == m.METADATA and a["expected_scans"] == 501, eid
        assert int(a["workers"]) <= m.MAX_WORKERS and e["split"]["official"] == "none", eid
        p = m.params_for(Context(e, Path("/nonexistent"), Path("/nonexistent"), a))
        assert p["label_values"] == [1, 2, 4] and p["seed_key"] == "ucsf_pdgm" and p["slice_rule"] == "ends", eid
        assert set(a["sequence_contexts"]) == set(p["sequences"]), eid
        keys.add(m.render_key(p))
        natives = {lab["native"] for lab in e["labels"]}
        if p["mode"] == "clinical":
            assert p["sequences"] == ["FLAIR", "T1c"] and natives >= set(p["label_map"].values()), eid
        else:
            assert p["sequences"] == list(m.SEQUENCES) and set(p["names"].values()) == set(SUB_NATIVES)
    assert len(keys) == 1                                       # one rendering: every entry shares the slice PNGs
    for k in ("metadata_sha256", "crosswalk", "crosswalk_sha256", "followup_links", "brats_eval_cohorts",
              "mri_percentiles", "min_area",
              "max_slices", "slice_rule", "min_signal_frac"):
        assert len({json.dumps(e["adapter_args"].get(k), sort_keys=True) for e in entries.values()}) == 1, k
    # the family pins one crosswalk: the file brats2021 pins
    assert entries["ucsf_pdgm_mgmt"]["adapter_args"]["crosswalk_sha256"] == \
        _yaml("brats2021")["adapter_args"]["crosswalk_sha256"]
    assert entries["ucsf_pdgm_mgmt"]["adapter_args"]["skip_values"] == ["indeterminate", "unknown"]
    assert entries["ucsf_pdgm_diagnosis"]["adapter_args"]["label_col"] == "Final pathologic diagnosis (WHO 2021)"
    assert entries["ucsf_pdgm_who_grade"]["adapter_args"]["label_col"] == "WHO CNS Grade"
    assert entries["ucsf_pdgm_mgmt"]["adapter_args"]["label_col"] == "MGMT status"
    sub = entries["ucsf_pdgm_tumor_subregion"]
    with pytest.raises(AdapterError, match="mask_values"):
        m.params_for(Context(sub, Path("."), Path("."), {**sub["adapter_args"], "mask_values": {1: "x", 2: "y", 3: "z"}}))
    with pytest.raises(AdapterError, match="group_from"):
        m.params_for(Context(sub, Path("."), Path("."), {**sub["adapter_args"], "group_from": "image"}))
    mg = entries["ucsf_pdgm_mgmt"]
    with pytest.raises(AdapterError, match="label_col"):
        m.params_for(Context(mg, Path("."), Path("."), {**mg["adapter_args"], "label_col": None}))
    with pytest.raises(AdapterError, match="overlap"):
        m.params_for(Context(mg, Path("."), Path("."), {**mg["adapter_args"], "skip_values": ["positive"]}))


def test_pinned_crosswalk_and_followup_link():
    a = _yaml("ucsf_pdgm_tumor_subregion")["adapter_args"]
    cw = bl.load(a)                                             # sha256 pin, sorted IDs, hash sides re-derived
    ucsf = cw.by_ucsf()
    assert len(ucsf) == 299 and cw.frac == 0.08
    assert all(r["collection"] == "UCSF-PDGM" for r in ucsf.values())
    # the pinned follow-up link: the one crosswalk 'UCSF-PDGM' row that no metadata row names (old number 6)
    assert a["followup_links"] == {"UCSF-PDGM-0391_FU016d": "BraTS2021_00051"}
    rec = cw.record("BraTS2021_00051")
    assert rec["ucsf_id"] == "UCSF-PDGM-0006" and rec["task1_cohort"] == "Training"
    assert cw.side("BraTS2021_00051") == cw.side(ucsf[391]["brats21_id"])          # one side for patient 391


# ---- helpers ---------------------------------------------------------------------------------------------------------
def test_label_volume_checks_values():
    lab, why = m.label_volume(np.array([[0, 1], [2, 4]], np.float32), [1, 2, 4])
    assert why == "ok" and lab.dtype == np.uint8 and lab.tolist() == [[0, 1], [2, 4]]
    assert m.label_volume(np.array([0.0, 3.9999]), [1, 2, 4]) == (None, "non_integral_mask")
    assert m.label_volume(np.array([0, 3], np.int16), [1, 2, 4]) == (None, "unlisted_mask_values")


def test_display_pick_slices_specks_and_window():
    s = np.zeros((4, 3), int)
    s[3, 2], s[0, 0] = 1, 2                                     # RAS: most right+anterior / most left+posterior
    d = m.display(s)
    assert d.shape == (3, 4) and d[0, 0] == 1 and d[2, 3] == 2
    area = np.zeros(12, int)
    area[2:12] = 50
    assert m.pick_slices(area, 30, 3) == [2, 6, 11] and m.pick_slices(area, 30, 4, "centres") == [3, 5, 8, 10]
    assert m.pick_slices(area, 60, 3) == [] and m.pick_slices(area, 30, 1) == [7]
    lm = np.zeros((12, 12), np.int32)
    lm[2:8, 2:8] = 2
    lm[4, 4] = 4                                                # speck inside the FLAIR abnormality -> merged
    lm[10, 10] = 1                                              # isolated speck -> background
    lm[3, 6] = 0                                                # pinhole -> filled
    out, n = m.absorb_specks(lm, [1, 2, 4], 4)
    assert n == 3 and out[4, 4] == 2 and out[10, 10] == 0 and out[3, 6] == 2 and lm[4, 4] == 4
    f = m.mask_fields(out, {1: "a", 2: "b", 4: "c"}, 4)
    assert f["mask_labels"] == ["b"] and f["boxes"] == [[2.0, 2.0, 6.0, 6.0]] and f["detection_ok"]
    assert not m.mask_fields(lm, {1: "a", 2: "b", 4: "c"}, 4)["detection_ok"]
    v = np.zeros((10, 10, 10), np.float32)
    v[2:8, 2:8, 2:8] = np.arange(216, dtype=np.float32).reshape(6, 6, 6) + 100
    lo, hi = m.volume_window(v, random.Random("k"), [0.0, 1.0], [99.0, 99.9])
    assert 100 <= lo < 103 and 312 < hi <= 315 and (lo, hi) == m.volume_window(v, random.Random("k"), [0, 1], [99, 99.9])
    assert m.to_uint8(np.array([[lo, hi, hi + 50.0]]), lo, hi).tolist() == [[0, 255, 255]]
    region = np.zeros((3, 3), bool)
    region[0, :2] = True
    assert m.signal_frac(np.array([[1.0, 0, 0], [0, 0, 0], [0, 0, 0]]), region) == 0.5
    assert m.signal_frac(np.ones((3, 3)), np.zeros((3, 3), bool)) == 0.0


# ---- synthetic end-to-end ----------------------------------------------------------------------------------------------
LPS = np.array([[-1.0, 0, 0, 0], [0, -1.0, 0, 23.0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]])
SCANS = ("UCSF-PDGM-0004", "UCSF-PDGM-0005", "UCSF-PDGM-0391", "UCSF-PDGM-0391_FU016d", "UCSF-PDGM-0433",
         "UCSF-PDGM-0433_FU007d")


def _scan(nib, root: Path, scan: str, t1_cut: bool = False, bad: bool = False) -> None:
    d = root / f"{scan}_nifti"
    d.mkdir(parents=True, exist_ok=True)
    (d / m.MARKER).write_text("{}")
    if bad:                                                     # unreadable: must be skipped unread
        for kind in m.KINDS:
            (d / f"{scan}_{kind}.nii.gz").write_bytes(BAD)
        return
    seg = np.zeros((24, 24, 10), np.float32)                    # float storage with integral values, as on TCIA
    seg[2:12, 3:13, 2:7] = 2                                    # FLAIR abnormality
    seg[4:9, 5:10, 2:7] = 4                                     # enhancing tumour
    seg[5:8, 6:9, 3:6] = 1                                      # non-enhancing/necrotic core inside it
    seg[20, 20, 4] = 4                                          # an isolated speck (erased on slice 4)
    nib.save(nib.Nifti1Image(seg, LPS), str(d / f"{scan}_tumor_segmentation.nii.gz"))
    rng = np.random.default_rng(sum(map(ord, scan)))
    for seq in m.SEQUENCES:
        v = np.zeros((24, 24, 10), np.float32)
        v[1:23, 1:23, :] = rng.uniform(50, 500, (22, 22, 10))
        if t1_cut and seq == "T1":
            v[:, :, 2] = 0                                      # a cut-short field of view on slice 2
        nib.save(nib.Nifti1Image(v, LPS), str(d / f"{scan}_{seq}.nii.gz"))


def _toy(tmp_path: Path, monkeypatch, bad=()):
    nib = pytest.importorskip("nibabel")
    raw = tmp_path / "raw"
    root = raw / m.ROOT
    for scan in SCANS:
        _scan(nib, root, scan, t1_cut=(scan == "UCSF-PDGM-0004"), bad=scan in bad)
    rows = [_row("UCSF-PDGM-004", brats="BraTS2021_00001", t1="Training", t2="Training"),
            _row("UCSF-PDGM-005", grade="2", dx="Astrocytoma, IDH-mutant", mgmt="unknown"),
            _row("UCSF-PDGM-391", mgmt="negative"),
            _row("UCSF-PDGM-0391_FU016d", mgmt="negative"),
            _row("UCSF-PDGM-433", brats="BraTS2021_00003", t1="Validation", t2="Validation"),
            _row("UCSF-PDGM-0433_FU007d", brats="BraTS2021_00002", t1="Training", t2="Training")]
    _write_csv(raw / m.METADATA, rows)
    entry = _toy_entry("toy_ucsf")
    hash391 = Context(entry, raw, raw, {"holdout_frac": FRAC}).assign("UCSF-PDGM-0391")
    recs = [_cw_rec("BraTS2021_00001", "UCSF-PDGM-0004"),
            _cw_rec("BraTS2021_00002", "UCSF-PDGM-0315", side="holdout"),
            _cw_rec("BraTS2021_00003", "UCSF-PDGM-0433", side="holdout", t1="Validation", t2="Validation"),
            _cw_rec("BraTS2021_00004", "UCSF-PDGM-0006", side=_other(hash391))]     # differs from 391's own hash
    lists = tmp_path / "lists"
    lists.mkdir()
    (lists / "toy.json").write_text(json.dumps({"holdout": {"namespace": NS, "frac": FRAC}, "patients": recs}))
    monkeypatch.setattr(bl, "LIST_DIR", lists)
    sides = {"UCSF-PDGM-0004": recs[0]["side"], "UCSF-PDGM-0005": Context(entry, raw, raw, {"holdout_frac": FRAC})
             .assign("UCSF-PDGM-0005"), "UCSF-PDGM-0391": _other(hash391), "UCSF-PDGM-0433": "holdout"}
    return raw, hashlib.sha256((lists / "toy.json").read_bytes()).hexdigest(), sides


def _entry(mode: str, cw_sha: str, meta_sha: str, extra=None):
    args = {"module": "data_engine.adapters.custom.ucsf_pdgm", "mode": mode, "metadata_sha256": meta_sha,
            "expected_scans": len(SCANS), "crosswalk": "toy.json", "crosswalk_sha256": cw_sha, "holdout_frac": FRAC,
            "followup_links": {"UCSF-PDGM-0391_FU016d": "BraTS2021_00004"}, "brats_eval_cohorts": ["Validation"],
            "min_area": 4, "max_slices": 3,
            "box_min_area": 4, "speck_area": 4, "workers": 1}
    if mode == "subregion":
        args["mask_values"] = {1: SUB_NATIVES[0], 2: SUB_NATIVES[1], 4: SUB_NATIVES[2]}
        natives = SUB_NATIVES
    else:
        args.update(label_col="MGMT status", skip_values=["indeterminate", "unknown"])
        natives = ("positive", "negative")
    return {"id": f"toy_ucsf_{mode}", "source": {"download_group": "toy_ucsf"}, "adapter": "custom",
            "labels": [{"native": n, "target": n, "provenance": "x"} for n in natives],
            "split": {"official": "none", "use": ["train", "val"], "group_key": "patient_id"},
            "adapter_args": {**args, **(extra or {})}}


def test_end_to_end_subregion(tmp_path, monkeypatch):
    raw, sha, sides = _toy(tmp_path, monkeypatch)
    meta_sha = m.sha256_file(raw / m.METADATA)
    st = Counter()
    recs = list(iter_dataset(_entry("subregion", sha, meta_sha), raw, stats=st, source="raw"))
    assert st["invalid_records"] == 0 and st["scans"] == 6 and st["skip:no_signal_under_mask:T1"] == 1
    assert st["patients_side_source:crosswalk"] == 3 and st["patients_side_source:hash"] == 1
    assert st["patients_with_several_crosswalk_keys"] == 1                  # 433: BraTS2021_00002 + 00003
    assert st["patients_brats_eval_only:holdout"] == 1                      # 433 (BraTS 2021 validation case)
    # tumour slices 2..6 -> 'ends' picks 2, 4, 6; 6 scans x 3 slices x 4 sequences, minus 0004's cut T1 slice
    assert len(recs) == 6 * 3 * 4 - 1 and len({r["relpath"] for r in recs}) == len(recs)
    for r in recs:
        scan, z = r["scan"], r["slice_index"]
        assert r["group"] == m.patient_of(scan) and r["split"] == sides[r["group"]]
        # patient 0433's baseline scan is a BraTS 2021 validation case: all its scans are evaluation-only
        assert r["official_split"] == ("val" if r["group"] == "UCSF-PDGM-0433" else "train")
        assert r["relpath"] == f"{m.ROOT}/{scan}_nifti/{scan}_{r['sequence']}.nii.gz#axial{z}" and z in (2, 4, 6)
        assert r["size"] == [24, 24] and r["count"] is None and r["window"][0] < r["window"][1]
        boxes = dict(zip(r["box_labels"], r["boxes"]))
        assert boxes["surrounding FLAIR abnormality"] == [2.0, 3.0, 10.0, 10.0]   # radiological display of LPS
        assert boxes["enhancing tumor"] == [4.0, 5.0, 5.0, 5.0] and len(r["boxes"]) == (3 if z == 4 else 2)
        assert ("non-enhancing/necrotic tumor" in r["mask_labels"]) == (z == 4)
        lm = np.asarray(Image.open(r["mask"]))
        assert lm[20, 20] == 0 and lm[3, 2] == 2 and lm[5, 4] == 4                # the speck was erased
        assert np.asarray(Image.open(r["image"])).shape == (24, 24)
    assert {r["group"] for r in recs if r["scan"].endswith("_FU016d")} == {"UCSF-PDGM-0391"}
    again = list(iter_dataset(_entry("subregion", sha, meta_sha), raw, stats=Counter(), source="raw"))
    assert [(r["relpath"], r["image"], r["boxes"], r["split"]) for r in again] == \
        [(r["relpath"], r["image"], r["boxes"], r["split"]) for r in recs]
    with pytest.raises(AdapterError, match="expected_scans"):
        list(iter_dataset(_entry("subregion", sha, meta_sha, {"expected_scans": 7}), raw, stats=Counter(), source="raw"))
    with pytest.raises(AdapterError, match="metadata_sha256"):
        list(iter_dataset(_entry("subregion", sha, "0" * 64), raw, stats=Counter(), source="raw"))
    with pytest.raises(AdapterError, match="holdout_frac"):
        list(iter_dataset(_entry("subregion", sha, meta_sha, {"holdout_frac": 0.08}), raw, stats=Counter(),
                          source="raw"))
    # without evaluation-only cohorts every scan is official 'train' (sides unchanged)
    plain = list(iter_dataset(_entry("subregion", sha, meta_sha, {"brats_eval_cohorts": []}), raw, stats=Counter(),
                              source="raw"))
    assert {r["official_split"] for r in plain} == {"train"} and [r["split"] for r in plain] == [r["split"] for r in recs]
    for bad in (None, "Validation", ["Testing"]):
        with pytest.raises(AdapterError, match="brats_eval_cohorts"):
            list(iter_dataset(_entry("subregion", sha, meta_sha, {"brats_eval_cohorts": bad}), raw, stats=Counter(),
                              source="raw"))


def test_end_to_end_clinical_shares_slices_and_never_opens_skipped_scans(tmp_path, monkeypatch):
    raw, sha, sides = _toy(tmp_path, monkeypatch, bad=("UCSF-PDGM-0005",))     # MGMT 'unknown': skipped unread
    meta_sha = m.sha256_file(raw / m.METADATA)
    st = Counter()
    recs = list(iter_dataset(_entry("clinical", sha, meta_sha), raw, stats=st, source="raw"))
    assert st["skip:label_value:unknown"] == 1 and st["scans"] == 5 and st["invalid_records"] == 0
    assert len(recs) == 5 * 3 * 2                                # FLAIR and T1c only
    assert {r["sequence"] for r in recs} == {"FLAIR", "T1c"} and all(r["mask"] is None for r in recs)
    for r in recs:
        assert r["labels"] == (["negative"] if r["group"] == "UCSF-PDGM-0391" else ["positive"])
        assert r["split"] == sides[r["group"]]
        assert r["official_split"] == ("val" if r["group"] == "UCSF-PDGM-0433" else "train")
    sub = _entry("subregion", sha, meta_sha)
    key = m.render_key(m.params_for(Context(sub, raw, raw, sub["adapter_args"])))
    assert all(f"/slices/{key}/" in r["image"] for r in recs)   # the PNGs are shared with subregion mode
    # a follow-up whose own row disagrees with its patient's, and an unknown value, stop the run
    rows = list(csv.DictReader(open(raw / m.METADATA)))
    rows[3]["MGMT status"] = "positive"
    _write_csv(raw / m.METADATA, rows)
    with pytest.raises(AdapterError, match="differs from its patient"):
        list(iter_dataset(_entry("clinical", sha, m.sha256_file(raw / m.METADATA)), raw, stats=Counter(),
                          source="raw"))
    rows[3]["MGMT status"] = "negative"
    rows[0]["MGMT status"] = "weakly positive"
    _write_csv(raw / m.METADATA, rows)
    with pytest.raises(AdapterError, match="neither a native"):
        list(iter_dataset(_entry("clinical", sha, m.sha256_file(raw / m.METADATA)), raw, stats=Counter(),
                          source="raw"))
