"""UPENN-GBM adapter (upenn_gbm_tumor_subregion, upenn_gbm_idh1, upenn_gbm_mgmt) and its pixel check against BraTS 2021:
the registry args against the module's guards, the pinned crosswalk and pixel-check evidence, the CSV reader, layout
discovery (fetcher markers, superseded 'old' folders), the side rule (xlsx-mapped -> crosswalk side, pixel-linked ->
the linked BraTS case's side, else the 'brats::UPENN-GBM-<patient>' hash), the builder's link rule on tiny volumes, and
a synthetic end-to-end run of both modes (skipped label values and scans that no entry may use are unreadable on disk:
they must never be opened)."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import brain_tumour_lists as bl
from data_engine.adapters.custom import upenn_gbm as m
from data_engine.fetch_lists import upenn_gbm_brats_match as mb
from data_engine.registry.ledger import DATASETS

LPS = np.array([[-1.0, 0, 0, 0], [0, -1.0, 0, 23.0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]])   # the package's axis codes L, P, S
ENTRIES = ("upenn_gbm_tumor_subregion", "upenn_gbm_idh1", "upenn_gbm_mgmt")
NCR, ED, ET = "necrotic tumor core", "peritumoral edematous/infiltrated tissue", "enhancing tumor"


# ---- helpers ---------------------------------------------------------------------------------------------------------
def _yaml(name):
    return yaml.safe_load((DATASETS / f"{name}.yaml").read_text())


def _write_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _label_map() -> np.ndarray:
    seg = np.zeros((24, 24, 10), np.uint8)
    seg[2:12, 3:13, 2:7] = 2                       # ED: display rows 3-12, columns 2-11 (display = LPS slice transposed)
    seg[4:9, 5:10, 2:7] = 4                        # ET
    seg[5:8, 6:9, 3:6] = 1                         # NCR inside the ET
    seg[20, 20, 4] = 4                             # an isolated ET speck (erased on slice 4)
    return seg


def _scan(root: Path, scan: str, seed: int, segm: bool, auto: bool = True, garbage: bool = False) -> None:
    import nibabel as nib
    d = root / "images_structural" / scan
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for q in m.SEQUENCES:
        f = d / f"{scan}_{q}.nii.gz"
        if garbage:
            f.write_bytes(b"not a NIfTI - must never be read")
            continue
        v = np.zeros((24, 24, 10), np.int16)
        v[1:23, 1:23, :] = rng.integers(50, 500, (22, 22, 10))
        nib.save(nib.Nifti1Image(v, LPS), str(f))
    (root / "images_structural" / f"{scan}.aspera_done").write_text("{}")
    for kind, ok, name in (("images_segm", segm, f"{scan}_segm.nii.gz"),
                           ("automated_segm", auto, f"{scan}_automated_approx_segm.nii.gz")):
        if not ok:
            continue
        f = root / kind / name
        f.parent.mkdir(parents=True, exist_ok=True)
        if garbage:
            f.write_bytes(b"not a NIfTI")
        else:
            nib.save(nib.Nifti1Image(_label_map().astype(np.int16), LPS), str(f))


CLIN_HEADER = ["ID", "Gender", "IDH1", "MGMT"]
CLIN_ROWS = [["UPENN-GBM-00001_11", "F", "Wildtype", "Methylated"],       # corrected map, xlsx-mapped
             ["UPENN-GBM-00002_11", "M", "Mutated", "Not Available"],     # automated map, pixel-linked
             ["UPENN-GBM-00003_11", "F", "NOS/NEC", "Indeterminate"],     # no entry may use it: unreadable on disk
             ["UPENN-GBM-00004_11", "M", "Wildtype", "Unmethylated"],     # automated map, hash side
             ["UPENN-GBM-00004_21", "M", "Wildtype", "Unmethylated"]]     # follow-up scan, never fetched


def _toy(tmp_path: Path, monkeypatch, frac: float = 0.5):
    raw = tmp_path / "raw"
    root = raw / "_fetch" / "pkg"
    _scan(root, "UPENN-GBM-00001_11", 1, segm=True)
    _scan(root, "UPENN-GBM-00002_11", 2, segm=False)
    _scan(root, "UPENN-GBM-00003_11", 3, segm=False, garbage=True)
    _scan(root, "UPENN-GBM-00004_11", 4, segm=False)
    for name in ("images_segm", "automated_segm"):
        (root / f"{name}.aspera_done").write_text("{}")
    _write_csv(raw / "_downloads" / "clin.csv", CLIN_HEADER, CLIN_ROWS)
    _write_csv(raw / "_downloads" / "avail.csv", ["ID", "Corrected Tumor Segmentation", "Automatic Tumor Segmentation"],
               [["UPENN-GBM-00001_11", "available", "available"], ["UPENN-GBM-00002_11", "not available", "available"],
                ["UPENN-GBM-00003_11", "not available", "available"],
                ["UPENN-GBM-00004_11", "available", "available"],                 # listed, but no file in the package
                ["UPENN-GBM-00004_21", "not available", "not available"]])
    recs = []
    for b, upenn, coll in (("BraTS2021_00001", "UPENN-GBM-00001", "UPENN-GBM"),
                           ("BraTS2021_00005", None, "UPENN-GBM_Additional"),
                           ("BraTS2021_00007", None, "TCGA-GBM")):
        recs.append({"brats21_id": b, "patient": b, "collection": coll, "upenn_id": upenn, "ucsf_id": None,
                     "msd01_case": None, "msd01_group": None, "task1_cohort": "Training", "task2_cohort": "",
                     "side": bl.hash_side("toyns", b, frac), "side_source": "hash"})
    lists = tmp_path / "lists"
    lists.mkdir()
    (lists / "cw.json").write_text(json.dumps({"holdout": {"namespace": "toyns", "frac": frac}, "patients": recs}))
    cw_sha = hashlib.sha256((lists / "cw.json").read_bytes()).hexdigest()
    rows = [{"scan": "UPENN-GBM-00001_11", "xlsx_brats21_id": "BraTS2021_00001", "status": "xlsx_confirmed"},
            {"scan": "UPENN-GBM-00002_11", "xlsx_brats21_id": None, "status": "pixel_link",
             "linked_brats21_id": "BraTS2021_00005"},
            {"scan": "UPENN-GBM-00003_11", "xlsx_brats21_id": None, "status": "no_match"},
            {"scan": "UPENN-GBM-00004_11", "xlsx_brats21_id": None, "status": "no_match"}]
    (lists / "match.json").write_text(json.dumps({"sources": {"crosswalk_sha256": cw_sha},
                                                  "links": {"UPENN-GBM-00002_11": "BraTS2021_00005"}, "scans": rows}))
    monkeypatch.setattr(bl, "LIST_DIR", lists)
    sides = {"UPENN-GBM-00001": recs[0]["side"], "UPENN-GBM-00002": recs[1]["side"],
             "UPENN-GBM-00004": bl.hash_side("toyns", "UPENN-GBM-00004", frac)}
    return raw, cw_sha, hashlib.sha256((lists / "match.json").read_bytes()).hexdigest(), sides


def _entry(mode: str, raw: Path, cw_sha: str, match_sha: str, extra=None, col: str = "IDH1"):
    if mode == "subregion":
        natives = [NCR, ED, ET]
    else:
        natives = ["Wildtype", "Mutated"] if col == "IDH1" else ["Methylated", "Unmethylated"]
    args = {"module": "data_engine.adapters.custom.upenn_gbm", "mode": mode, "root": "_fetch/pkg",
            "clinical": "_downloads/clin.csv",
            "clinical_sha256": m.sha256_file(raw / "_downloads" / "clin.csv"), "availability": "_downloads/avail.csv",
            "crosswalk": "cw.json", "crosswalk_sha256": cw_sha, "brats_match": "match.json",
            "brats_match_sha256": match_sha, "holdout_namespace": "toyns", "holdout_frac": 0.5, "min_area": 4,
            "box_min_area": 4, "speck_area": 4, "workers": 1}
    if mode == "subregion":
        args.update(mask_values={1: NCR, 2: ED, 4: ET}, max_slices=3, slice_rule="ends", expected_scans=1)
    else:
        skip = ["NOS/NEC"] if col == "IDH1" else ["Indeterminate", "Not Available"]
        args.update(label_col=col, skip_values=skip, sequences=["FLAIR", "T1GD"], max_slices=2, slice_rule="centres",
                    expected_scans=3 if col == "IDH1" else 2)
    return {"id": f"toy_upenn_{mode}_{col}", "source": {"download_group": "toy_upenn"}, "adapter": "custom",
            "labels": [{"native": n, "target": n, "provenance": "x"} for n in natives],
            "split": {"use": ["train", "val"], "group_key": "patient_id"}, "adapter_args": {**args, **(extra or {})}}


def _scan_of(rec: dict) -> str:
    return rec["relpath"].split("/images_structural/")[1].split("/")[0]


# ---- tables and layout ---------------------------------------------------------------------------------------------
def test_read_table(tmp_path):
    p = tmp_path / "c.csv"
    _write_csv(p, CLIN_HEADER, CLIN_ROWS)
    t = m.read_table(p, ["IDH1"])
    assert sorted(t) == sorted(r[0] for r in CLIN_ROWS) and t["UPENN-GBM-00002_11"]["IDH1"] == "Mutated"
    with pytest.raises(AdapterError, match="lacks the columns"):
        m.read_table(p, ["KPS"])
    _write_csv(p, CLIN_HEADER, CLIN_ROWS + [CLIN_ROWS[0]])
    with pytest.raises(AdapterError, match="twice"):
        m.read_table(p, [])
    _write_csv(p, CLIN_HEADER, CLIN_ROWS + [["UPENN-GBM-00001", "F", "Wildtype", ""]])
    with pytest.raises(AdapterError, match="not a scan ID"):
        m.read_table(p, [])


def test_discover_layout(tmp_path):
    root = tmp_path / "pkg"
    for s in ("UPENN-GBM-00001_11", "UPENN-GBM-00260_11"):
        _scan(root, s, 1, segm=s.endswith("00001_11"), garbage=True)             # names only: nothing is opened
    (root / "images_segm.aspera_done").write_text("{}")
    old = root / "images_structural" / "UPENN-GBM-00260_11" / "old"
    old.mkdir()
    for q in m.SEQUENCES:
        (old / f"UPENN-GBM-00260_11_{q}.nii.gz").write_bytes(b"x")
    got = m.discover(root, {"UPENN-GBM-00260_11"})
    assert sorted(got["images"]) == ["UPENN-GBM-00001_11", "UPENN-GBM-00260_11"]
    assert set(got["images"]["UPENN-GBM-00001_11"]) == set(m.SEQUENCES) and list(got["segm"]) == ["UPENN-GBM-00001_11"]
    assert sorted(got["auto"]) == ["UPENN-GBM-00001_11", "UPENN-GBM-00260_11"] and got["old"] == {"UPENN-GBM-00260_11": 4}
    assert "old" not in str(got["images"]["UPENN-GBM-00260_11"]["T1"])           # the current copies, not the old ones
    with pytest.raises(AdapterError, match="unexpected folder"):                 # an 'old' folder nobody listed
        m.discover(root, set())
    with pytest.raises(AdapterError, match="without an 'old' folder"):
        m.discover(root, {"UPENN-GBM-00260_11", "UPENN-GBM-00001_11"})
    stray = root / "images_structural" / "UPENN-GBM-00001_11" / "UPENN-GBM-00001_11_ADC.nii.gz"
    stray.write_bytes(b"x")
    with pytest.raises(AdapterError, match="unexpected file"):
        m.discover(root, {"UPENN-GBM-00260_11"})
    stray.unlink()
    (root / "images_structural" / "UPENN-GBM-00001_11" / "UPENN-GBM-00001_11_T2.nii.gz").unlink()
    with pytest.raises(AdapterError, match="lacks a structural sequence"):
        m.discover(root, {"UPENN-GBM-00260_11"})
    _scan(root, "UPENN-GBM-00001_11", 1, segm=True, garbage=True)
    (root / "images_DSC").mkdir()
    with pytest.raises(AdapterError, match="unexpected entry 'images_DSC'"):
        m.discover(root, {"UPENN-GBM-00260_11"})


# ---- helpers copied from the brain-tumour family ---------------------------------------------------------------------
def test_slice_and_label_helpers():
    area = np.zeros(12, int)
    area[2:12] = 50
    assert m.pick_slices(area, 30, 3) == [2, 6, 11] and m.pick_slices(area, 30, 4, "centres") == [3, 5, 8, 10]
    assert m.pick_slices(area, 60, 3) == [] and m.pick_slices(area, 30, 1) == [7]
    lab, why = m.label_volume(np.array([[0, 1], [2, 4]], np.int16), [1, 2, 4])
    assert why == "ok" and lab.dtype == np.uint8
    assert m.label_volume(np.array([0, 3], np.uint8), [1, 2, 4]) == (None, "unlisted_mask_values")
    s = np.zeros((4, 3), int)
    s[3, 2] = 1                                    # RAS: most right, most anterior -> top left on screen
    assert m.display(s)[0, 0] == 1


# ---- the side rule ---------------------------------------------------------------------------------------------------
def test_side_of(tmp_path, monkeypatch):
    raw, cw_sha, match_sha, sides = _toy(tmp_path, monkeypatch)
    e = _entry("label", raw, cw_sha, match_sha)
    cw, rows = m._crosswalk(Context(e, raw, raw, e["adapter_args"]))
    by_upenn = cw.by_upenn()
    a = m.side_of("UPENN-GBM-00001_11", cw, rows, by_upenn)
    assert a == {"side": sides["UPENN-GBM-00001"], "side_source": "crosswalk-hash", "brats21_id": "BraTS2021_00001",
                 "brats21_task1_cohort": "Training"}
    b = m.side_of("UPENN-GBM-00002_11", cw, rows, by_upenn)                      # pixel link to an unmapped BraTS case
    assert b["brats21_id"] == "BraTS2021_00005" and b["side"] == sides["UPENN-GBM-00002"]
    c = m.side_of("UPENN-GBM-00004_11", cw, rows, by_upenn)                      # no BraTS case: the family hash
    assert c == {"side": bl.hash_side("toyns", "UPENN-GBM-00004", 0.5), "side_source": "hash", "brats21_id": None,
                 "brats21_task1_cohort": None}
    with pytest.raises(AdapterError, match="not in the pinned pixel check"):
        m.side_of("UPENN-GBM-00009_11", cw, rows, by_upenn)
    bad = dict(rows, **{"UPENN-GBM-00001_11": dict(rows["UPENN-GBM-00001_11"], xlsx_brats21_id="BraTS2021_00007")})
    with pytest.raises(AdapterError, match="records xlsx ID"):
        m.side_of("UPENN-GBM-00001_11", cw, bad, by_upenn)
    # the pins: namespace/frac must be the crosswalk's; the pixel check must be built against this crosswalk
    for extra, msg in (({"holdout_namespace": "brats"}, "holdout_namespace"), ({"brats_match_sha256": "0" * 64}, "sha256"),
                       ({"brats_match": None}, "required"), ({"brats_match": "../match.json"}, "required")):
        e2 = _entry("label", raw, cw_sha, match_sha, extra)
        with pytest.raises(AdapterError, match=msg):
            m._crosswalk(Context(e2, raw, raw, e2["adapter_args"]))
    data = json.loads((bl.LIST_DIR / "match.json").read_text())
    data["sources"]["crosswalk_sha256"] = "0" * 64
    (bl.LIST_DIR / "other.json").write_text(json.dumps(data))
    sha = hashlib.sha256((bl.LIST_DIR / "other.json").read_bytes()).hexdigest()
    e3 = _entry("label", raw, cw_sha, sha, {"brats_match": "other.json"})
    with pytest.raises(AdapterError, match="another crosswalk"):
        m._crosswalk(Context(e3, raw, raw, e3["adapter_args"]))
    data = json.loads((bl.LIST_DIR / "match.json").read_text())
    data["links"]["UPENN-GBM-00004_11"] = "BraTS2021_00007"                     # a link without its scan row status
    (bl.LIST_DIR / "other.json").write_text(json.dumps(data))
    sha = hashlib.sha256((bl.LIST_DIR / "other.json").read_bytes()).hexdigest()
    e4 = _entry("label", raw, cw_sha, sha, {"brats_match": "other.json"})
    with pytest.raises(AdapterError, match="disagrees"):
        m._crosswalk(Context(e4, raw, raw, e4["adapter_args"]))


# ---- end to end ------------------------------------------------------------------------------------------------------
def test_end_to_end_subregion(tmp_path, monkeypatch):
    raw, cw_sha, match_sha, sides = _toy(tmp_path, monkeypatch)
    st = Counter()
    recs = list(iter_dataset(_entry("subregion", raw, cw_sha, match_sha), raw, stats=st, source="raw"))
    assert st["invalid_records"] == 0 and st["scans"] == 1 and st["skip:no_corrected_label_map"] == 3
    assert st["skip:follow_up_scan"] == 1 and st["corrected_listed_without_file"] == 1
    assert len(recs) == 3 * 4                                       # tumour slices 2..6 -> 'ends' picks 2, 4, 6; 4 sequences
    for r in recs:
        z = int(r["relpath"].rsplit("#axial", 1)[1])
        assert _scan_of(r) == "UPENN-GBM-00001_11" and r["group"] == "UPENN-GBM-00001" and z in (2, 4, 6)
        assert r["split"] == sides["UPENN-GBM-00001"] and r["official_split"] == "train" and r["count"] is None
        assert r["brats21_id"] == "BraTS2021_00001" and r["slice_source"] == "corrected" and r["size"] == [24, 24]
        assert r["sequence"] in m.SEQUENCES and r["window"][0] < r["window"][1]
        boxes = dict(zip(r["box_labels"], r["boxes"]))
        assert boxes[ED] == [2.0, 3.0, 10.0, 10.0] and boxes[ET] == [4.0, 5.0, 5.0, 5.0]
        assert (NCR in r["mask_labels"]) == (z == 4) and r["detection_ok"]
        lm = np.asarray(Image.open(r["mask"]))
        assert lm[20, 20] == 0 and lm[3, 2] == 2 and lm[5, 4] == 4             # the speck was erased
    assert st["specks_absorbed"] == 1
    again = list(iter_dataset(_entry("subregion", raw, cw_sha, match_sha), raw, stats=Counter(), source="raw"))
    assert [(r["relpath"], r["image"], r["boxes"], r["split"]) for r in again] == \
        [(r["relpath"], r["image"], r["boxes"], r["split"]) for r in recs]
    with pytest.raises(AdapterError, match="expected_scans"):
        list(iter_dataset(_entry("subregion", raw, cw_sha, match_sha, {"expected_scans": 2}), raw, stats=Counter(),
                          source="raw"))
    with pytest.raises(AdapterError, match="clinical_sha256"):
        list(iter_dataset(_entry("subregion", raw, cw_sha, match_sha, {"clinical_sha256": "0" * 64}), raw,
                          stats=Counter(), source="raw"))


@pytest.mark.parametrize("col", ["IDH1", "MGMT"])
def test_end_to_end_label_never_opens_skipped_scans(tmp_path, monkeypatch, col):
    raw, cw_sha, match_sha, sides = _toy(tmp_path, monkeypatch)
    st = Counter()
    recs = list(iter_dataset(_entry("label", raw, cw_sha, match_sha, col=col), raw, stats=st, source="raw"))
    assert st["invalid_records"] == 0 and st["skip:follow_up_scan"] == 1
    want = ({"UPENN-GBM-00001_11": "Wildtype", "UPENN-GBM-00002_11": "Mutated", "UPENN-GBM-00004_11": "Wildtype"}
            if col == "IDH1" else {"UPENN-GBM-00001_11": "Methylated", "UPENN-GBM-00004_11": "Unmethylated"})
    skipped = {"skip:label_value:NOS/NEC": 1} if col == "IDH1" else {"skip:label_value:Indeterminate": 1,
                                                                       "skip:label_value:Not Available": 1}
    assert {k: v for k, v in st.items() if k.startswith("skip:label_value")} == skipped
    assert st["scans"] == len(want) and len(recs) == len(want) * 2 * 2     # 'centres' 2 slices x FLAIR, T1GD
    for r in recs:
        s = _scan_of(r)
        assert r["labels"] == [want[s]] and r["mask"] is None and r["boxes"] == []
        assert r["group"] == s[:-3] and r["split"] == sides[s[:-3]] and r["sequence"] in ("FLAIR", "T1GD")
        assert int(r["relpath"].rsplit("#axial", 1)[1]) in (3, 5)
        assert r["slice_source"] == ("corrected" if s == "UPENN-GBM-00001_11" else "automated")
        assert r["side_source"] == ("hash" if s == "UPENN-GBM-00004_11" else "crosswalk-hash")
    sub = _entry("subregion", raw, cw_sha, match_sha)
    key = m.render_key(m.params_for(Context(sub, raw, raw, sub["adapter_args"])))
    assert all(f"/slices/{key}/" in r["image"] for r in recs)              # the PNGs are shared with subregion mode
    # the BraTS 2021 cohort switch: drop the scans whose BraTS case is in a listed Task 1 cohort, before any read
    st = Counter()
    kept = list(iter_dataset(_entry("label", raw, cw_sha, match_sha, {"exclude_brats21_task1_cohorts": ["Training"]},
                                    col=col), raw, stats=st, source="raw"))
    assert {_scan_of(r) for r in kept} == {"UPENN-GBM-00004_11"}            # the only scan without a BraTS case
    assert st["skip:brats21_task1_cohort:Training"] == len(want) - 1
    with pytest.raises(AdapterError, match="exclude_brats21_task1_cohorts"):
        list(iter_dataset(_entry("label", raw, cw_sha, match_sha, {"exclude_brats21_task1_cohorts": ["Test"]}, col=col),
                          raw, stats=Counter(), source="raw"))


def test_label_mode_guards(tmp_path, monkeypatch):
    raw, cw_sha, match_sha, _ = _toy(tmp_path, monkeypatch)
    rows = [r[:] for r in CLIN_ROWS]
    rows[0][2] = "wildtype"                                        # not a native, not a skip value: stop
    _write_csv(raw / "_downloads" / "clin.csv", CLIN_HEADER, rows)
    e = _entry("label", raw, cw_sha, match_sha)
    with pytest.raises(AdapterError, match="neither a native"):
        list(iter_dataset(e, raw, stats=Counter(), source="raw"))
    _write_csv(raw / "_downloads" / "clin.csv", CLIN_HEADER, CLIN_ROWS + [["UPENN-GBM-00009_11", "F", "Wildtype", ""]])
    e = _entry("label", raw, cw_sha, match_sha)                     # without a label map: counted and skipped
    st = Counter()
    assert len(list(iter_dataset(e, raw, stats=st, source="raw"))) == 12 and st["skip:no_label_map"] == 1
    auto = raw / "_fetch" / "pkg" / "automated_segm" / "UPENN-GBM-00009_11_automated_approx_segm.nii.gz"
    auto.write_bytes(b"x")                                         # with one: an eligible scan whose folder was never fetched
    with pytest.raises(AdapterError, match="structural folder is missing"):
        list(iter_dataset(dict(e, adapter_args={**e["adapter_args"], "expected_scans": 4}), raw, stats=Counter(),
                          source="raw"))
    ctx = Context(e, raw, raw, {**e["adapter_args"], "mask_values": {1: NCR}})
    with pytest.raises(AdapterError, match="carry no mask"):
        m.params_for(ctx)
    with pytest.raises(AdapterError, match="overlap the natives"):
        m.params_for(Context(e, raw, raw, {**e["adapter_args"], "skip_values": ["Mutated"]}))
    with pytest.raises(AdapterError, match="no parts"):
        m.params_for(Context(e, raw, raw, {**e["adapter_args"], "group_from": "parent"}))


# ---- the pixel-check builder -----------------------------------------------------------------------------------------
def test_link_rule():
    r = np.array([[0.95, 0.50, 0.40],              # row 0 <-> col 0: mutual best, margin 0.45
                  [0.45, 0.62, 0.58],              # row 1: best col 1, margin below LINK_MARGIN
                  [0.30, 0.20, 0.10]])
    assert [(i, j) for i, j, *_ in mb.links_between(r)] == [(0, 0)]
    best, top, runner = mb.best_two(r)
    assert best.tolist() == [0, 1, 0] and top.tolist() == [0.95, 0.62, 0.30] and runner.tolist() == [0.5, 0.58, 0.2]
    close = np.array([[0.90, 0.85], [0.20, 0.10]])                  # margin below LINK_MARGIN: no link
    assert mb.links_between(close) == []
    two_rows = np.array([[0.90, 0.10], [0.95, 0.10]])              # col 0 is close to two rows: ambiguous, no link
    assert mb.links_between(two_rows) == []
    assert [(i, j) for i, j, *_ in mb.links_between(np.array([[0.70, 0.10], [0.95, 0.10]]))] == [(1, 0)]


def _vol(rng, shape=(30, 30, 12)):
    v = np.zeros(shape, np.float32)
    v[3:27, 3:27, 1:11] = rng.uniform(100, 900, (24, 24, 10))
    return v


def _msd_cache(cache: Path, cases: dict) -> None:
    """A minimal msd_task01_braintumour compact cache: per case and MSD sequence three cached 8-bit display slices of the
    given RAS volumes, every record in its group's hash split (what msd01_cases checks)."""
    from data_engine.fetch_lists.brain_tumour_crosswalk import FRAC, MSD_ID
    (cache / "images").mkdir(parents=True)
    lines = []
    for case, vols in cases.items():
        group = f"Task01_BrainTumour/imagesTr/{case}.nii.gz"
        for q, v in vols.items():
            for z in (3, 5, 7):
                img = m.to_uint8(m.display(v[:, :, z]), 0.0, 1000.0)
                name = f"images/{case}_{q}_{z}.png"
                Image.fromarray(img).save(cache / name)
                lines.append(json.dumps({"relpath": f"{group}#{q}:axial{z}", "image": name, "group": group,
                                         "split": bl.hash_side(MSD_ID, group, FRAC)}))
    (cache / "records.jsonl").write_text("\n".join(lines) + "\n")


def _ras(v: np.ndarray) -> np.ndarray:
    return v[::-1, ::-1, :]                         # the LPS test affine reoriented to RAS (axes 0 and 1 flipped)


def test_builder_end_to_end(tmp_path, monkeypatch):
    import nibabel as nib
    from data_engine.fetch_lists.brain_tumour_crosswalk import FRAC, MSD_ID
    rng = np.random.default_rng(7)
    upenn_raw, brats_raw, cache = tmp_path / "upenn", tmp_path / "brats", tmp_path / "msd"
    vols = {k: {q: _vol(rng) for q in ("t1", "flair", "t2", "t1ce")} for k in ("A", "B", "C", "D", "E", "F")}
    # BraTS training cases: A (xlsx pair of UPENN 1, also MSD BRATS_300), B (unmapped: UPENN 2 is the same scan),
    # C (another patient)
    for b, k, coll in (("BraTS2021_00001", "A", "UPENN-GBM"), ("BraTS2021_00002", "B", "new-not-previously-in-TCIA"),
                       ("BraTS2021_00003", "C", "TCGA-GBM")):
        d = brats_raw / mb.BRATS_ROOT / coll / b
        d.mkdir(parents=True)
        for q in ("t1", "flair", "t2", "t1ce", "seg"):
            arr = (vols[k]["t1"] > 800).astype(np.uint8) if q == "seg" else vols[k][q]
            nib.save(nib.Nifti1Image(arr, LPS), str(d / f"{b}_{q}.nii.gz"))
    root = upenn_raw / mb.UPENN_ROOT
    for scan, k in (("UPENN-GBM-00001_11", "A"), ("UPENN-GBM-00002_11", "B"), ("UPENN-GBM-00003_11", "D"),
                    ("UPENN-GBM-00004_11", "E")):
        d = root / "images_structural" / scan
        d.mkdir(parents=True)
        for q, uq in (("t1", "T1"), ("flair", "FLAIR"), ("t2", "T2"), ("t1ce", "T1GD")):
            noisy = vols[k][q] * 1.1 + (vols[k][q] != 0) * rng.normal(0, 20, vols[k][q].shape)   # re-processed copy
            nib.save(nib.Nifti1Image(noisy.astype(np.float32), LPS), str(d / f"{scan}_{uq}.nii.gz"))
        (root / "images_structural" / f"{scan}.aspera_done").write_text("{}")
    (root / "automated_segm").mkdir(parents=True)
    (root / "images_segm").mkdir(parents=True)
    nib.save(nib.Nifti1Image((vols["A"]["t1"] > 800).astype(np.int16), LPS),
             str(root / "images_segm" / "UPENN-GBM-00001_11_segm.nii.gz"))
    msd_names = {"FLAIR": "flair", "T1w": "t1", "t1gd": "t1ce", "T2w": "t2"}
    _msd_cache(cache, {"BRATS_300": {q: _ras(vols["A"][s]) for q, s in msd_names.items()},
                       "BRATS_301": {q: _ras(vols["F"][s]) for q, s in msd_names.items()}})
    msd_side = bl.hash_side(MSD_ID, "Task01_BrainTumour/imagesTr/BRATS_300.nii.gz", FRAC)
    match = tmp_path / "msd_match.json"
    match.write_text(json.dumps({"matches": [{"msd01_case": "BRATS_300", "brats21_id": "BraTS2021_00001",
                                              "msd01_split": msd_side}]}))
    monkeypatch.setattr(mb, "MSD_MATCH", match)
    cw = {"holdout": {"namespace": "brats", "frac": 0.08}, "patients": [
        {"brats21_id": "BraTS2021_00001", "upenn_id": "UPENN-GBM-00001", "task1_cohort": "Training", "side": msd_side},
        {"brats21_id": "BraTS2021_00002", "upenn_id": None, "task1_cohort": "Training", "side": "train"},
        {"brats21_id": "BraTS2021_00003", "upenn_id": None, "task1_cohort": "Training", "side": "train"},
        {"brats21_id": "BraTS2021_00009", "upenn_id": "UPENN-GBM-00004", "task1_cohort": "Validation", "side": "train"}]}
    cwp = tmp_path / "cw.json"
    cwp.write_text(json.dumps(cw))
    monkeypatch.setattr(mb, "CROSSWALK", cwp)
    c = mb.compute(upenn_raw, brats_raw, cache, workers=1)
    data = mb.decide(c, upenn_raw)
    rows = {r["scan"]: r for r in data["scans"]}
    assert rows["UPENN-GBM-00001_11"]["status"] == "xlsx_confirmed" and rows["UPENN-GBM-00001_11"]["best_r"] > 0.9
    assert rows["UPENN-GBM-00001_11"]["agreement"]["label"] == "corrected"
    assert rows["UPENN-GBM-00001_11"]["msd01_case"] == "BRATS_300" and rows["UPENN-GBM-00001_11"]["msd_best_r"] > 0.9
    assert rows["UPENN-GBM-00002_11"]["status"] == "pixel_link" and "msd01_case" not in rows["UPENN-GBM-00002_11"]
    assert data["links"] == {"UPENN-GBM-00002_11": "BraTS2021_00002"}
    assert rows["UPENN-GBM-00003_11"]["status"] == "no_match"
    assert rows["UPENN-GBM-00004_11"]["status"] == "xlsx_no_volume"            # validation cohort: no volume on disk
    assert data["sources"]["crosswalk_sha256"] == hashlib.sha256(cwp.read_bytes()).hexdigest()
    assert data["counts"]["by_status"] == {"no_match": 1, "pixel_link": 1, "xlsx_confirmed": 1, "xlsx_no_volume": 1}
    assert data["counts"]["msd01_links"] == 1 and data["sources"]["msd01_cases"] == 2
    # an xlsx pair that pixels do not confirm stops the build
    bad = json.loads(json.dumps(cw))
    bad["patients"][0]["brats21_id"], bad["patients"][2]["brats21_id"] = "BraTS2021_00003", "BraTS2021_00001"
    cwp.write_text(json.dumps(bad))
    with pytest.raises(mb.MatchError, match="xlsx maps it to BraTS2021_00003"):
        mb.decide(c, upenn_raw)
    # a pixel link to a BraTS case the xlsx gives to another UPENN-GBM patient stops it too
    bad = json.loads(json.dumps(cw))
    bad["patients"][1]["upenn_id"] = "UPENN-GBM-00007"
    cwp.write_text(json.dumps(bad))
    with pytest.raises(mb.MatchError, match="which the xlsx maps to UPENN-GBM-00007"):
        mb.decide(c, upenn_raw)
    # an MSD side that differs from the crosswalk side of the scan's BraTS case
    bad = json.loads(json.dumps(cw))
    bad["patients"][0]["side"] = "holdout" if msd_side == "train" else "train"
    cwp.write_text(json.dumps(bad))
    with pytest.raises(mb.MatchError, match="MSD side"):
        mb.decide(c, upenn_raw)
    # an unlinked scan in the review band stops the build
    monkeypatch.setattr(mb, "REVIEW_R", -1.0)
    with pytest.raises(mb.MatchError, match="unlinked, but its best BraTS case"):
        mb.decide(c, upenn_raw)
    monkeypatch.setattr(mb, "REVIEW_R", 0.60)
    # an MSD case linked to a UPENN-GBM scan whose BraTS case is not that MSD case's match
    cwp.write_text(json.dumps(cw))
    match.write_text(json.dumps({"matches": []}))
    with pytest.raises(mb.MatchError, match="links to MSD case BRATS_300 without a BraTS case"):
        mb.decide(c, upenn_raw)


# ---- registry entries and the pinned evidence ------------------------------------------------------------------------
def test_registry_entries_match_the_module():
    seg, idh, mg = (_yaml(e) for e in ENTRIES)
    for e in (seg, idh, mg):
        a = e["adapter_args"]
        assert e["adapter"] == "custom" and e["source"]["download_group"] == "upenn_gbm"
        assert not {"parts", "module", "group_from", "split_from", "split_default"} & set(a)
        assert a["root"] == m.ROOT and a["clinical"] == m.CLINICAL and a["availability"] == m.AVAILABILITY
        assert a["holdout_namespace"] == "brats" and "holdout_frac" not in a and int(a["workers"]) <= m.MAX_WORKERS
        assert a["superseded"] == ["UPENN-GBM-00260_11", "UPENN-GBM-00509_11"]
        assert a["exclude_brats21_task1_cohorts"] == []
        assert a["crosswalk"] == "brain_tumour_crosswalk.json" and a["brats_match"] == "upenn_gbm_brats_match.json"
        p = m.params_for(Context(e, Path("/nonexistent"), Path("/nonexistent"), a))
        assert set(a["sequence_contexts"]) == set(p["sequences"]) and p["seed_key"] == "upenn_gbm"
        assert p["label_values"] == [1, 2, 4] and p["select_values"] == [1, 2, 4] and p["min_area"] == 30
    for k in ("crosswalk_sha256", "brats_match_sha256", "clinical_sha256"):
        assert len({e["adapter_args"][k] for e in (seg, idh, mg)}) == 1, k
    # the crosswalk pin is the one brats2021 uses: one side per patient across the family
    assert seg["adapter_args"]["crosswalk_sha256"] == _yaml("brats2021")["adapter_args"]["crosswalk_sha256"]
    keys = {m.render_key(m.params_for(Context(e, Path("."), Path("."), e["adapter_args"]))) for e in (seg, idh, mg)}
    assert len(keys) == 1                                           # one rendering: the three entries share the PNGs
    ps = m.params_for(Context(seg, Path("."), Path("."), seg["adapter_args"]))
    assert ps["names"] == {1: NCR, 2: ED, 4: ET} and ps["sequences"] == list(m.SEQUENCES)
    assert seg["adapter_args"]["expected_scans"] == 147 and ps["slice_rule"] == "ends" and ps["max_slices"] == 12
    assert ps["box_min_area"] == 16 and ps["speck_area"] == 16
    for e, col, skip, n in ((idh, "IDH1", ["NOS/NEC"], 515), (mg, "MGMT", ["Indeterminate", "Not Available"], 262)):
        p = m.params_for(Context(e, Path("."), Path("."), e["adapter_args"]))
        assert p["label_col"] == col and p["skip_values"] == skip and e["adapter_args"]["expected_scans"] == n
        assert p["sequences"] == ["FLAIR", "T1GD"] and p["slice_rule"] == "centres" and p["max_slices"] == 4
        assert set(p["natives"]) == {lab["native"] for lab in e["labels"]}
