"""BraTS 2021 adapter + brain-tumour crosswalk: the registry args against the module's guards, the pinned crosswalk with
its MSD Task01 match and same-patient evidence, the crosswalk spreadsheet reader, layout discovery, label/slice/speck/
window helpers, the builder's matching and same-patient decisions and record assembly (patient keys, one side per
patient), and a tiny synthetic end-to-end run of both modes (a second scan of one patient is grouped under the patient
key; a case whose crosswalk row has no Task 2 cohort is unreadable on disk in mgmt mode: it must never be opened)."""
import hashlib
import json
import random
import re
import zipfile
from collections import Counter
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import brain_tumour_lists as bl
from data_engine.adapters.custom import brats2021 as m
from data_engine.fetch_lists import brain_tumour_crosswalk as cw
from data_engine.registry.ledger import DATASETS

HEADER = [m.COLS["collection"], m.COLS["site"], m.COLS["patient"], "Study date (m/d/yyyy) per PatientID", m.COLS["id"],
          m.COLS["task1"], m.COLS["task2"], m.COLS["mgmt"]]                 # the column order of the TCIA sheet


# ---- helpers ---------------------------------------------------------------------------------------------------------
def _write_xlsx(path: Path, rows: list[list[str]], sheet: str = "TCIA") -> None:
    """A minimal SpreadsheetML package with inline-string cells (no Office library needed)."""
    def cell(ci, ri, v):
        col = chr(65 + ci)
        return f'<c r="{col}{ri}" t="inlineStr"><is><t>{escape(v)}</t></is></c>' if v != "" else ""
    body = "".join(f'<row r="{ri}">' + "".join(cell(ci, ri, v) for ci, v in enumerate(r)) + "</row>"
                   for ri, r in enumerate(rows, start=1))
    m_ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    r_ns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    p_ns = "http://schemas.openxmlformats.org/package/2006/relationships"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("[Content_Types].xml", '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/'
                   'package/2006/content-types"></Types>')
        z.writestr("xl/workbook.xml", f'<?xml version="1.0"?><workbook xmlns="{m_ns}" xmlns:r="{r_ns}"><sheets>'
                   f'<sheet name="{sheet}" sheetId="1" r:id="rId1"/></sheets></workbook>')
        z.writestr("xl/_rels/workbook.xml.rels", f'<?xml version="1.0"?><Relationships xmlns="{p_ns}"><Relationship '
                   'Id="rId1" Type="worksheet" Target="worksheets/sheet1.xml"/></Relationships>')
        z.writestr("xl/worksheets/sheet1.xml", f'<?xml version="1.0"?><worksheet xmlns="{m_ns}"><sheetData>{body}'
                   '</sheetData></worksheet>')


def _row(coll, pid, bid, t1, t2="", mgmt="", site="1"):
    return [coll, site, pid, "", bid, t1, t2, mgmt]


ROWS = [HEADER,
        _row("UCSF-PDGM", "57", "BraTS2021_00001", "Training", "Training", "1", "18"),
        _row("Collection 5", "new-not-previously-in-TCIA", "BraTS2021_00002", "Training", "", "", "4"),
        _row("TCGA-GBM", "TCGA-02-0085", "BraTS2021_00003", "Validation", "Validation", "0", "5"),
        _row("UPENN-GBM", "UPENN-GBM-00011_11", "00004", "Training", "Validation", "0"),        # ID without prefix
        _row("UPENN-GBM_Additional", "new-not-previously-in-TCIA", "00005", "", "Training", "1"),  # Task 2-only
        [""] * 8]                                                                                 # blank row


# ---- crosswalk spreadsheet and layout --------------------------------------------------------------------------------
def test_normalise_id():
    assert m.normalise_id("00169") == "BraTS2021_00169" and m.normalise_id(" 7 ") == "BraTS2021_00007"
    assert m.normalise_id("BraTS2021_01666") == "BraTS2021_01666"
    for bad in ("BraTS2020_00001", "BraTS2021_1", "x", "123456"):
        with pytest.raises(AdapterError):
            m.normalise_id(bad)


def test_read_mapping(tmp_path):
    p = tmp_path / "map.xlsx"
    _write_xlsx(p, ROWS)
    mp = m.read_mapping(p)
    assert sorted(mp) == [f"BraTS2021_0000{i}" for i in range(1, 6)]
    assert mp["BraTS2021_00004"]["brats21_id"] == "BraTS2021_00004" and mp["BraTS2021_00004"]["folder"] == "UPENN-GBM"
    assert mp["BraTS2021_00002"]["folder"] == m.NEW_FOLDER and mp["BraTS2021_00005"]["folder"] == m.NEW_FOLDER
    assert mp["BraTS2021_00001"][m.COLS["mgmt"]] == "1" and mp["BraTS2021_00005"][m.COLS["task1"]] == ""
    _write_xlsx(p, ROWS + [_row("TCGA-GBM", "TCGA-02-0001", "BraTS2021_00001", "Training")])
    with pytest.raises(AdapterError, match="twice"):
        m.read_mapping(p)
    _write_xlsx(p, ROWS + [_row("TCGA-GBM", "TCGA-02-0001", "", "Training")])
    with pytest.raises(AdapterError, match="without a BraTS2021 ID"):
        m.read_mapping(p)
    _write_xlsx(p, ROWS, sheet="Other")
    with pytest.raises(AdapterError, match="worksheet"):
        m.read_mapping(p)


def test_discover_layout(tmp_path):
    root = tmp_path / "TS"
    for coll, b in (("UCSF-PDGM", "BraTS2021_00001"), (m.NEW_FOLDER, "BraTS2021_00002")):
        for k in ("flair", "t1", "t1ce", "t2", "seg"):
            f = root / coll / b / f"{b}_{k}.nii.gz"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(b"x")
    (root / "UCSF-PDGM.aspera_done").write_text("{}")                 # fetcher markers beside the folders are fine
    got = m.discover(root)
    assert sorted(got) == ["BraTS2021_00001", "BraTS2021_00002"] and got["BraTS2021_00002"]["folder"] == m.NEW_FOLDER
    assert set(got["BraTS2021_00001"]) == {"folder", "flair", "t1", "t1ce", "t2", "seg"}
    stray = root / "UCSF-PDGM" / "BraTS2021_00001" / "BraTS2021_00001_adc.nii.gz"
    stray.write_bytes(b"x")
    with pytest.raises(AdapterError, match="unexpected entry"):
        m.discover(root)
    stray.unlink()
    (root / "TCGA-GBM" / "BraTS2021_00001").mkdir(parents=True)     # one case in two collection folders
    with pytest.raises(AdapterError, match="two collection folders"):
        m.discover(root)


# ---- volume, slice and mask helpers ------------------------------------------------------------------------------------
def test_label_volume_checks_values():
    lab, why = m.label_volume(np.array([[0, 1], [2, 4]], np.uint16), [1, 2, 4])
    assert why == "ok" and lab.dtype == np.uint8 and lab.tolist() == [[0, 1], [2, 4]]
    assert m.label_volume(np.array([0.0, 0.5]), [1, 2, 4]) == (None, "non_integral_mask")
    assert m.label_volume(np.array([0, 3], np.int16), [1, 2, 4]) == (None, "unlisted_mask_values")


def test_display_is_radiological():
    s = np.zeros((4, 3), int)                      # RAS: axis 0 toward the patient's right, axis 1 toward anterior
    s[3, 2] = 1                                    # most right, most anterior
    s[0, 0] = 2                                    # most left, most posterior
    d = m.display(s)
    assert d.shape == (3, 4) and d[0, 0] == 1 and d[2, 3] == 2


def test_pick_slices_rules():
    area = np.zeros(12, int)
    area[2:12] = 50                                # 10 candidates: slices 2..11
    assert m.pick_slices(area, 30, 3) == [2, 6, 11]                     # ends: first and last kept
    assert m.pick_slices(area, 30, 4, "centres") == [3, 5, 8, 10]       # centres of 4 equal parts
    assert m.pick_slices(area, 30, 20) == list(range(2, 12)) and m.pick_slices(area, 60, 3) == []
    assert m.pick_slices(area, 30, 0) == [] and m.pick_slices(area, 30, 1) == [7]


def test_absorb_specks_and_mask_fields():
    lm = np.zeros((12, 12), np.int32)
    lm[2:8, 2:8] = 2                               # ED
    lm[4, 4] = 4                                   # 1-px ET speck inside ED -> ED
    lm[10, 10] = 1                                 # isolated NCR speck -> background
    lm[3, 6] = 0                                   # 1-px pinhole in ED -> ED
    out, n = m.absorb_specks(lm, [1, 2, 4], 4)
    assert n == 3 and out[4, 4] == 2 and out[10, 10] == 0 and out[3, 6] == 2 and lm[4, 4] == 4   # input untouched
    f = m.mask_fields(out, {1: "NCR", 2: "ED", 4: "ET"}, 4)
    assert f["mask_labels"] == ["ED"] and f["boxes"] == [[2.0, 2.0, 6.0, 6.0]] and f["detection_ok"]
    assert f["mask_values"] == {"2": "ED"}
    f2 = m.mask_fields(lm, {1: "NCR", 2: "ED", 4: "ET"}, 4)            # uncleaned: the specks stay unboxed
    assert not f2["detection_ok"] and f2["box_labels"] == ["ED"] and set(f2["labels"]) == {"ED", "ET", "NCR"}


def test_volume_window_ignores_background_and_is_seeded():
    v = np.zeros((10, 10, 10), np.float32)
    v[2:8, 2:8, 2:8] = np.arange(216, dtype=np.float32).reshape(6, 6, 6) + 100
    v[5, 5, 5] = -3.0                              # a negative interpolation voxel is brain, the zeros are not
    lo, hi = m.volume_window(v, random.Random("k"), [0.0, 1.0], [99.0, 99.9])
    assert -3.0 <= lo < 103 and 312 < hi <= 315
    assert (lo, hi) == m.volume_window(v, random.Random("k"), [0.0, 1.0], [99.0, 99.9])
    img = m.to_uint8(np.array([[lo, hi, hi + 50.0]]), lo, hi)
    assert img.tolist() == [[0, 255, 255]] and img.dtype == np.uint8


# ---- registry entries and the pinned crosswalk ---------------------------------------------------------------------
def _yaml(name):
    return yaml.safe_load((DATASETS / f"{name}.yaml").read_text())


def test_registry_entry_args_match_the_module():
    seg, mg = _yaml("brats2021"), _yaml("brats2021_mgmt")
    for e, mode in ((seg, "subregion"), (mg, "mgmt")):
        a = e["adapter_args"]
        assert e["adapter"] == "custom" and e["source"]["download_group"] == "brats2021" and a["mode"] == mode
        assert not {"parts", "module", "group_from"} & set(a)
        p = m.params_for(Context(e, Path("/nonexistent"), Path("/nonexistent"), a))
        assert p["sequences"] == list(m.SEQUENCES) and p["label_values"] == [1, 2, 4] and p["seed_key"] == "brats2021"
        assert int(a["workers"]) <= m.MAX_WORKERS and a["expected_cases"] == 1251
        assert a["root"] == m.ROOT and a["mapping"] == m.MAPPING and a["holdout_namespace"] == "brats"
        assert set(a["sequence_contexts"]) == set(m.SEQUENCE_NAMES.values())
    assert m.params_for(Context(seg, Path("."), Path("."), seg["adapter_args"]))["names"] == {1: "NCR", 2: "ED", 4: "ET"}
    assert {lab["native"] for lab in mg["labels"]} == set(mg["adapter_args"]["label_values"].values())
    # same rendering inputs -> both entries share the slice PNGs; same pinned crosswalk
    keys = [m.render_key(m.params_for(Context(e, Path("."), Path("."), e["adapter_args"]))) for e in (seg, mg)]
    assert keys[0] == keys[1]
    assert seg["adapter_args"]["crosswalk_sha256"] == mg["adapter_args"]["crosswalk_sha256"]
    with pytest.raises(AdapterError, match="parts"):
        m.params_for(Context(seg, Path("."), Path("."), {**seg["adapter_args"], "parts": [{}]}))
    with pytest.raises(AdapterError, match="mask_values"):
        m.params_for(Context(seg, Path("."), Path("."),
                             {**seg["adapter_args"], "mask_values": {1: "NCR", 2: "ED", 3: "ET"}}))
    with pytest.raises(AdapterError, match="label_values"):
        m.params_for(Context(mg, Path("."), Path("."), {**mg["adapter_args"], "label_values": {"1": "methylated"}}))


def test_pinned_crosswalk_and_match_evidence():
    a = _yaml("brats2021")["adapter_args"]
    x = bl.load(a)                                 # sha256 pin, sorted IDs, hash sides re-derived
    data = json.loads((bl.LIST_DIR / a["crosswalk"]).read_text())
    ev_path = bl.LIST_DIR / data["sources"]["msd01_match"]["file"]
    assert hashlib.sha256(ev_path.read_bytes()).hexdigest() == data["sources"]["msd01_match"]["sha256"]
    ev = json.loads(ev_path.read_text())
    assert x.namespace == "brats" and x.frac == 0.08 and len(x.patients) == 1479
    c = Counter(r["task1_cohort"] for r in x.patients.values())
    assert c == {"Training": 1251, "Validation": 219, "": 9}
    assert len(x.by_ucsf()) == 299 and len(x.by_upenn()) == 447
    msd = {r["msd01_case"]: r for r in x.patients.values() if r["msd01_case"]}
    assert len(msd) == len(ev["matches"]) == 262 and ev["counts"]["unmatched"] == 106
    for mt in ev["matches"]:                       # MSD scans keep msd_task01's cached side, matched one-to-one
        r = msd[mt["msd01_case"]]
        assert r["brats21_id"] == mt["brats21_id"] and r["side"] == mt["msd01_split"] and r["side_source"] == "msd01"
        assert r["task1_cohort"] == "Training" and min(mt["r_min"].values()) >= cw.ACCEPT_R
        assert mt["runner_up_r_min"] < cw.NO_MATCH_R
        assert r["side"] == bl.hash_side("msd_task01_braintumour", mt["msd01_group"], 0.08)
    assert all(u["best_flair_r"] < cw.NO_MATCH_R for u in ev["unmatched"])
    assert all(lk["explained"] for lk in ev["same_subject_links"])
    tr = Counter(r["side"] for r in x.patients.values() if r["task1_cohort"] == "Training")
    assert tr == {"train": 1153, "holdout": 98}
    assert x.by_ucsf()[57]["brats21_id"] == "BraTS2021_00000" and x.by_upenn()["00011"]["msd01_case"] == "BRATS_298"
    # same-patient evidence and review verdicts, both pinned by sha256 in the crosswalk's sources
    for k in ("same_patient", "same_patient_review"):
        path = bl.LIST_DIR / data["sources"][k]["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == data["sources"][k]["sha256"], k
    sp = json.loads((bl.LIST_DIR / data["sources"]["same_patient"]["file"]).read_text())
    review = json.loads((bl.LIST_DIR / data["sources"]["same_patient_review"]["file"]).read_text())
    assert [lk["ids"] for lk in sp["links"]] == [["BraTS2021_00626", "BraTS2021_00758"]]       # pixel-identical
    assert sp["sources"]["brats2021_cases"] == 1251 and sp["counts"]["pairs"] == 1251 * 1250 // 2
    lk = sp["links"][0]
    assert lk["rmin"] >= cw.SAME_R and all(lk["rmin"] - u >= cw.SAME_MARGIN for u in lk["runner_up_rmin"])
    assert all(p["rmin"] < cw.SAME_R for p in sp["top_pairs"] if p["ids"] != lk["ids"])
    assert [d["ids"] for d in sp["documented_links"]] == [["BraTS2021_00557", "BraTS2021_00639"],
                                                          ["BraTS2021_00626", "BraTS2021_00758"]]
    assert sp["ucsf_unlinked"]["followups_without_brats21_id"] == ["UCSF-PDGM-0391_FU016d"]
    assert sp["ucsf_unlinked"]["xlsx_rows_naming_no_metadata_scan"] == ["BraTS2021_00051"]
    verdict = {tuple(p["ids"]): p["verdict"] for p in review["pairs"]}
    cands = sp["shift_candidates"]
    assert len(cands) == 100 and all(tuple(cd["ids"]) in verdict for cd in cands)
    for cd in cands:                               # one site; best match by the margin (or the ID-pair rule)
        assert {x.record(b)["site_id"] for b in cd["ids"]} == {cd["site_id"]}
        if cd["kind"] == "undocumented":
            assert any(cd["best"][b] == o and cd["margin"][b] >= cw.SHIFT_MARGIN
                       for b, o in (cd["ids"], cd["ids"][::-1]))
        else:
            assert cd["best"] == {cd["ids"][0]: cd["ids"][1], cd["ids"][1]: cd["ids"][0]}
            assert min(cd["margin"].values()) >= cw.SHIFT_ID_MARGIN
    assert Counter(verdict.values()) == {"same": 53, "probable": 17, "plausible": 30, "ambiguous": 1, "different": 10}
    for (b1, b2), v in verdict.items():            # linked verdicts share a key; the others do not
        assert (x.patient(b1) == x.patient(b2)) == (v in cw.PLAUSIBLE), (b1, b2, v)
    assert verdict[("BraTS2021_00051", "BraTS2021_00716")] == "different"   # no pairing by elimination
    # second pass: every other case / best-match pair that straddled the sides, e.g. the BraTS audit's UCSF candidates
    assert verdict[("BraTS2021_00544", "BraTS2021_01600")] == "probable" and x.side("BraTS2021_00544") == "train"
    assert verdict[("BraTS2021_00147", "BraTS2021_01601")] == "different"          # another contributing site
    assert x.members()["BraTS2021_00018"] == ["BraTS2021_00018", "BraTS2021_01596", "BraTS2021_01646"]
    # one key and one side ('train') per linked patient
    multi = {p: ids for p, ids in x.members().items() if len(ids) > 1}
    assert len(multi) == 98 and sum(len(v) for v in multi.values()) == 200
    for p, ids in multi.items():
        assert {x.side(b) for b in ids} == {"train"} and p == ids[0]
        srcs = {x.record(b)["side_source"] for b in ids}
        assert srcs == ({"msd01"} if any(x.record(b)["msd01_case"] for b in ids) else {"same_patient"})
    assert x.patient("BraTS2021_00758") == "BraTS2021_00626" and x.patient("BraTS2021_01621") == "BraTS2021_00777"
    assert x.patient("BraTS2021_00557") == "BraTS2021_00557" and x.members()["BraTS2021_00557"] == \
        ["BraTS2021_00557", "BraTS2021_00639"]
    moved = data["counts"]["linked_ids_moved_from_holdout"]
    assert len(moved) == 19 and all(x.side(b) == "train" and bl.hash_side("brats", b, 0.08) == "holdout" for b in moved)
    assert all(r["side_source"] == ("msd01" if r["msd01_case"] else "hash") and r["patient"] == b
               for b, r in x.patients.items() if r["patient"] not in multi)
    pts = {(r["patient"], r["side"]) for r in x.patients.values() if r["task1_cohort"] == "Training"}
    assert Counter(s for _, s in pts) == {"train": 1051, "holdout": 98}


def test_crosswalk_loader_guards(tmp_path, monkeypatch):
    monkeypatch.setattr(bl, "LIST_DIR", tmp_path)
    rec = {"brats21_id": "BraTS2021_00001", "patient": "BraTS2021_00001", "ucsf_id": None, "upenn_id": None,
           "msd01_case": None, "msd01_group": None, "side": bl.hash_side("ns", "BraTS2021_00001", 0.5),
           "side_source": "hash"}
    good = {"holdout": {"namespace": "ns", "frac": 0.5}, "patients": [rec]}
    raw = json.dumps(good).encode()
    (tmp_path / "x.json").write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    assert bl.load({"crosswalk": "x.json", "crosswalk_sha256": sha}).side("BraTS2021_00001") == rec["side"]
    with pytest.raises(AdapterError, match="required"):
        bl.load({"crosswalk": "x.json"})
    with pytest.raises(AdapterError, match="sha256"):
        bl.load({"crosswalk": "x.json", "crosswalk_sha256": "0" * 64})
    with pytest.raises(AdapterError, match="file name"):
        bl.load({"crosswalk": "../x.json", "crosswalk_sha256": sha})
    flipped = dict(rec, side="holdout" if rec["side"] == "train" else "train")
    for bad, msg in (([flipped], "group hash"), ([dict(rec, side_source="msd01")], "MSD Task01"),
                     ([rec, rec], "sorted, unique"), ([dict(rec, ucsf_id="UCSF-PDGM-57")], "malformed"),
                     ([dict(rec, msd01_case="BRATS_300")], "together"), ([dict(rec, patient=None)], "patient key"),
                     ([dict(rec, patient="BraTS2021_00000")], "lowest")):
        with pytest.raises(AdapterError, match=msg):
            bl.parse(json.dumps({**good, "patients": bad}).encode())
    ok_msd = dict(flipped, side_source="msd01", msd01_case="BRATS_300", msd01_group="g")     # an MSD side may differ
    assert bl.parse(json.dumps({**good, "patients": [ok_msd]}).encode()).side("BraTS2021_00001") == flipped["side"]
    with pytest.raises(AdapterError, match="not in the brain-tumour crosswalk"):
        bl.parse(raw).side("BraTS2021_09999")
    # two IDs of one patient: one key (the lower ID) and side 'train' (same_patient), or the MSD side carried by
    # either ID, which must then be 'train' as well
    pair = [dict(rec, side="train", side_source="same_patient"),
            dict(rec, brats21_id="BraTS2021_00007", side="train", side_source="same_patient")]
    x = bl.parse(json.dumps({**good, "patients": pair}).encode())
    assert x.patient("BraTS2021_00007") == "BraTS2021_00001" and x.side("BraTS2021_00007") == "train"
    assert x.members() == {"BraTS2021_00001": ["BraTS2021_00001", "BraTS2021_00007"]}
    hashed = [dict(p, side=bl.hash_side("ns", "BraTS2021_00001", 0.5), side_source="hash") for p in pair]
    for bad, msg in (([pair[0], dict(pair[1], side="holdout")], "differ in side"),
                     ([dict(pair[0], patient="BraTS2021_00007"), dict(pair[1], patient="BraTS2021_00007")], "lowest"),
                     ([dict(p, side="holdout") for p in pair], "must train"),
                     (hashed, "same_patient"),                                     # several IDs never take the hash
                     ([dict(rec, side="train", side_source="same_patient")], "same_patient")):   # one ID never same_patient
        with pytest.raises(AdapterError, match=msg):
            bl.parse(json.dumps({**good, "patients": bad}).encode())
    msd_pair = [dict(pair[0], side_source="msd01"),
                dict(pair[1], side_source="msd01", msd01_case="BRATS_300", msd01_group="g")]
    assert bl.parse(json.dumps({**good, "patients": msd_pair}).encode()).side("BraTS2021_00001") == "train"
    with pytest.raises(AdapterError, match="must train"):
        bl.parse(json.dumps({**good, "patients": [dict(p, side="holdout") for p in msd_pair]}).encode())
    with pytest.raises(AdapterError, match="MSD Task01"):          # an MSD scan's patient keeps the MSD source
        bl.parse(json.dumps({**good, "patients": [dict(msd_pair[0], side_source="same_patient"),
                                                  dict(msd_pair[1], side_source="same_patient")]}).encode())


# ---- builder ---------------------------------------------------------------------------------------------------------
def test_builder_patient_ids_and_assemble(tmp_path):
    p = tmp_path / "map.xlsx"
    _write_xlsx(p, ROWS)
    mp = m.read_mapping(p)
    assert cw.patient_ids(mp["BraTS2021_00001"]) == {"tcia_patient_id": "57", "ucsf_id": "UCSF-PDGM-0057",
                                                     "upenn_id": None}
    assert cw.patient_ids(mp["BraTS2021_00004"])["upenn_id"] == "UPENN-GBM-00011"
    assert cw.patient_ids(mp["BraTS2021_00002"])["tcia_patient_id"] is None
    side = cw.hash_side(cw.NAMESPACE, "BraTS2021_00002", cw.FRAC)
    other = "holdout" if side == "train" else "train"
    match = [{"msd01_case": "BRATS_300", "brats21_id": "BraTS2021_00002", "msd01_group": "g300", "msd01_split": other}]
    recs = {r["brats21_id"]: r for r in cw.assemble(mp, match)}
    assert list(recs) == sorted(recs) and len(recs) == 5 and all(r["patient"] == b for b, r in recs.items())
    assert recs["BraTS2021_00002"]["side"] == other and recs["BraTS2021_00002"]["side_source"] == "msd01"
    for b in ("BraTS2021_00001", "BraTS2021_00003", "BraTS2021_00005"):
        assert recs[b]["side"] == cw.hash_side("brats", b, 0.08) and recs[b]["side_source"] == "hash"
    raw = json.dumps({"holdout": {"namespace": "brats", "frac": 0.08}, "patients": list(recs.values())}).encode()
    assert bl.parse(raw).side("BraTS2021_00002") == other                  # the loader accepts what assemble writes
    with pytest.raises(cw.CrosswalkError, match="not a Task 1 Training"):
        cw.assemble(mp, [dict(match[0], brats21_id="BraTS2021_00003")])
    with pytest.raises(cw.CrosswalkError, match="matched twice"):
        cw.assemble(mp, match + [dict(match[0], msd01_case="BRATS_301")])
    # same-patient links: one key (the lowest ID); a linked patient trains (same_patient); an MSD side reaches every ID
    # of the patient, and must then be 'train' too (the build stops otherwise)
    assert other == "holdout"
    with pytest.raises(cw.CrosswalkError, match="must train"):
        cw.assemble(mp, match, [{"ids": ["BraTS2021_00004", "BraTS2021_00002"]}])
    tmatch = [dict(match[0], msd01_split="train")]
    linked = {r["brats21_id"]: r for r in cw.assemble(mp, tmatch, [{"ids": ["BraTS2021_00004", "BraTS2021_00002"]},
                                                                   {"ids": ["BraTS2021_00005", "BraTS2021_00003"]}])}
    assert linked["BraTS2021_00004"]["patient"] == "BraTS2021_00002" and linked["BraTS2021_00004"]["side"] == "train"
    assert linked["BraTS2021_00004"]["side_source"] == "msd01" and linked["BraTS2021_00004"]["msd01_case"] is None
    assert linked["BraTS2021_00005"]["patient"] == "BraTS2021_00003"
    assert linked["BraTS2021_00005"]["side"] == linked["BraTS2021_00003"]["side"] == "train"
    assert linked["BraTS2021_00005"]["side_source"] == linked["BraTS2021_00003"]["side_source"] == "same_patient"
    assert linked["BraTS2021_00001"]["side_source"] == "hash" and linked["BraTS2021_00001"]["patient"] == "BraTS2021_00001"
    x = bl.parse(json.dumps({"holdout": {"namespace": "brats", "frac": 0.08},
                             "patients": list(linked.values())}).encode())
    assert x.members()["BraTS2021_00002"] == ["BraTS2021_00002", "BraTS2021_00004"]
    assert cw.patient_keys(["A3", "A1", "A2", "A4"], [{"ids": ["A3", "A2"]}, {"ids": ["A2", "A1"]}]) == \
        {"A1": "A1", "A2": "A1", "A3": "A1", "A4": "A4"}                    # chains collapse onto the lowest ID
    with pytest.raises(cw.CrosswalkError, match="not in the xlsx"):
        cw.assemble(mp, match, [{"ids": ["BraTS2021_00002", "BraTS2021_00999"]}])
    two_msd = match + [{"msd01_case": "BRATS_301", "brats21_id": "BraTS2021_00004", "msd01_group": "g301",
                        "msd01_split": side}]
    with pytest.raises(cw.CrosswalkError, match="different sides"):
        cw.assemble(mp, two_msd, [{"ids": ["BraTS2021_00002", "BraTS2021_00004"]}])
    mp["BraTS2021_00004"] = {**mp["BraTS2021_00004"], m.COLS["patient"]: "UPENN-GBM-00011"}
    with pytest.raises(cw.CrosswalkError, match="scan ID"):
        cw.assemble(mp, [])


def test_builder_matching_decisions():
    nan = float("nan")
    good = {q: [0.99995] * 6 for q in cw.MSD_SEQ}
    assert cw.worst_r(good) == 0.99995
    assert cw.worst_r({**good, "FLAIR": [0.99995] * 5 + [nan]}) == 0.99995         # a too-small slice is left out
    assert np.isnan(cw.worst_r({**good, "FLAIR": [0.99995] * 2 + [nan] * 4}))       # too few comparable slices
    assert np.isnan(cw.worst_r({**good, "T2w": [0.99995] * 3 + [nan] * 4}))         # fewer than half comparable
    a8 = np.zeros((40, 40), np.uint8)
    a8[5:35, 5:35] = np.arange(900).reshape(30, 30) % 250 + 1
    raw = np.where(a8 > 0, a8.astype(np.float32) * 3.0 + 7.0, 0.0)              # same scan, other intensity scale
    assert cw.pearson(a8, raw) == pytest.approx(1.0) and cw.pearson(a8, raw[::-1, ::-1]) < 0.5
    assert np.isnan(cw.pearson(a8[:10, :10], raw[:10, :10]))                     # < MIN_PIXELS comparable pixels
    assert cw.area_score({3: 100, 5: 50}, np.array([0, 0, 0, 100, 0, 50])) == 0.0
    pair = lambda msd, b, r: {"msd01_case": msd, "brats21_id": b, "r": {q: [r] * 4 for q in cw.MSD_SEQ}}  # noqa: E731
    acc, runner = cw.decide([pair("M1", "B1", 0.99999), pair("M1", "B2", 0.3), pair("M2", "B3", 0.5)])
    assert set(acc) == {"M1"} and acc["M1"]["brats21_id"] == "B1" and runner == {"M1": 0.3, "M2": 0.5}
    with pytest.raises(cw.CrosswalkError, match="matches"):
        cw.decide([pair("M1", "B1", 0.99999), pair("M1", "B2", 0.99999)])
    with pytest.raises(cw.CrosswalkError, match="two MSD cases"):
        cw.decide([pair("M1", "B1", 0.99999), pair("M2", "B1", 0.99999)])


def test_same_patient_rule():
    rng = np.random.default_rng(0)
    vol = np.zeros((240, 240, 155), np.float32)
    vol[30:210, 39:201, 9:141] = rng.uniform(100, 900, (180, 162, 132))  # block-aligned box
    vol[0, 0, 0] = 5.0                                                     # 1 of 27 voxels: not a brain block
    v, brain = cw.block_vector(vol)
    assert v.shape == brain.shape == (80 * 80 * 51,) and np.linalg.norm(v) == pytest.approx(1.0, abs=1e-5)
    assert brain.sum() == 60 * 54 * 44 and not v[~brain].any()
    v2, _ = cw.block_vector(vol * 4.0 + 50.0 * (vol != 0))                # intensity scale and offset do not matter
    assert float(v @ v2) == pytest.approx(1.0, abs=1e-4)
    ids = ["B1", "B2", "B3", "B4"]

    def mats(x):                                                           # the same matrix for every sequence
        m = np.array(x, float)
        return {q: m for q in cw.SAME_SEQ}
    base = [[1, 0.70, 0.30, 0.20], [0.70, 1, 0.31, 0.25], [0.30, 0.31, 1, 0.40], [0.20, 0.25, 0.40, 1]]
    links, rmin = cw.same_patient_links(ids, mats(base))
    assert [lk["ids"] for lk in links] == [["B1", "B2"]] and links[0]["runner_up_rmin"] == [0.3, 0.31]
    assert (np.diag(rmin) == -1).all()
    low = [row[:] for row in base]
    low[0][1] = low[1][0] = 0.6                                            # below SAME_R
    assert cw.same_patient_links(ids, mats(low))[0] == []
    close = [row[:] for row in base]
    close[1][2] = close[2][1] = 0.5                                        # B2's runner-up too close (margin 0.2)
    assert cw.same_patient_links(ids, mats(close))[0] == []
    one_seq = mats(base)
    one_seq["t2"] = np.array(low)                                          # rmin is the minimum over the sequences
    assert cw.same_patient_links(ids, one_seq)[0] == []


def test_tumour_crop_vector_is_shift_tolerant():
    rng = np.random.default_rng(1)
    vol = np.zeros((240, 240, 155), np.float32)
    vol[40:200, 30:210, 10:140] = rng.uniform(100, 900, (160, 180, 130))       # 'brain' texture
    vol[100:130, 90:120, 60:80] = 2000.0                                        # 'tumour'
    centre = (115, 105, 70)
    v = cw.tumour_crop_vector(vol, centre)
    assert v.shape == (40 * 40 * 30,) and np.linalg.norm(v) == pytest.approx(1.0, abs=1e-5)
    moved = np.roll(vol, (6, -4, 22), axis=(0, 1, 2))                          # the head registered elsewhere
    assert float(v @ cw.tumour_crop_vector(moved, (121, 101, 92))) == pytest.approx(1.0, abs=1e-4)
    other = np.zeros_like(vol)
    other[40:200, 30:210, 10:140] = rng.uniform(100, 900, (160, 180, 130))     # another brain and tumour shape
    other[95:135, 100:112, 55:85] = 2000.0
    assert float(v @ cw.tumour_crop_vector(other, (114, 106, 70))) < 0.6
    edge = cw.tumour_crop_vector(vol, (2, 3, 1))                                # a crop reaching beyond the volume
    assert edge.shape == v.shape and np.isfinite(edge).all()


def _rows(spec):
    """xlsx-like rows: {id: (collection, site, TCIA PatientID)}."""
    return {b: {m.COLS["collection"]: c, m.COLS["site"]: s, m.COLS["patient"]: p, m.COLS["task1"]: "Training"}
            for b, (c, s, p) in spec.items()}


def test_shift_candidates_rule():
    new = "new-not-previously-in-TCIA"
    ids = ["B1", "B2", "B3", "B4", "B5", "B6"]
    mapping = _rows({"B1": ("UCSF-PDGM", "18", "17"), "B2": ("UCSF-PDGM_Additional", "18", new),
                     "B3": ("UCSF-PDGM", "18", "362"), "B4": ("UCSF-PDGM", "18", "40"),
                     "B5": ("TCGA-GBM", "10", "TCGA-02-0001"), "B6": ("UCSF-PDGM_Additional", "18", new)})
    base = np.full((6, 6), 0.05)
    np.fill_diagonal(base, 1.0)

    def setr(r, i, j, v):
        r[i, j] = r[j, i] = v
    r = base.copy()
    setr(r, 0, 1, 0.50)                    # B1-B2: Additional twin, mutual best by a wide margin -> undocumented
    setr(r, 2, 3, 0.40)                    # B3-B4: two documented PatientIDs, mutual best by 0.35 -> documented_ids
    setr(r, 4, 5, 0.60)                    # B5-B6: best match across sites (TCGA vs UCSF) -> never a candidate
    mats = {q: r for q in cw.SHIFT_SEQ}
    cands, stats = cw.shift_candidates(ids, mats, mapping)
    assert [(c["ids"], c["kind"]) for c in cands] == [(["B1", "B2"], "undocumented"), (["B3", "B4"], "documented_ids")]
    c0 = cands[0]
    assert c0["best"] == {"B1": "B2", "B2": "B1"} and c0["margin"]["B1"] == pytest.approx(0.45) and c0["site_id"] == "18"
    assert stats["candidates_by_kind"] == {"undocumented": 1, "documented_ids": 1} and stats["pairs"] == 15
    # a documented link is not a review candidate; a small margin is not one either
    assert [c["ids"] for c in cw.shift_candidates(ids, mats, mapping, {("B3", "B4")})[0]] == [["B1", "B2"]]
    low = r.copy()
    setr(low, 0, 1, 0.09)                  # B1-B2 margin 0.04 < SHIFT_MARGIN
    setr(low, 2, 3, 0.12)                  # B3-B4 margins 0.07 < SHIFT_ID_MARGIN
    assert cw.shift_candidates(ids, {q: low for q in cw.SHIFT_SEQ}, mapping)[0] == []
    one_seq = dict(mats)
    one_seq["t2"] = low                    # rmin is the minimum over the sequences
    assert [c["ids"] for c in cw.shift_candidates(ids, one_seq, mapping)[0]] == []
    # one-sided best: B6 -> B2 (Additional / Additional) counts when B6's margin is wide enough
    side = r.copy()
    setr(side, 4, 5, 0.05)
    setr(side, 1, 5, 0.30)                 # B6's best is B2 (margin 0.25); B2's best stays B1
    got = cw.shift_candidates(ids, {q: side for q in cw.SHIFT_SEQ}, mapping)[0]
    assert ["B2", "B6"] in [c["ids"] for c in got]


def test_ucsf_followup_links():
    mapping = _rows({"BraTS2021_00001": ("UCSF-PDGM", "18", "433"), "BraTS2021_00002": ("UCSF-PDGM", "18", "315"),
                     "BraTS2021_00003": ("UCSF-PDGM", "18", "6"), "BraTS2021_00004": ("UCSF-PDGM", "18", "391"),
                     "BraTS2021_00005": ("UCSF-PDGM", "18", "278"),
                     "BraTS2021_00006": ("UCSF-PDGM_Additional", "18", "new-not-previously-in-TCIA")})

    def row(b=""):
        return {"BraTS21 ID": b}
    meta = {"UCSF-PDGM-0433": row("BraTS2021_00001"), "UCSF-PDGM-0433_FU007d": row("BraTS2021_00002"),
            "UCSF-PDGM-0391": row("BraTS2021_00004"), "UCSF-PDGM-0391_FU016d": row(),     # blank: never by elimination
            "UCSF-PDGM-0431": row(), "UCSF-PDGM-0431_FU001d": row("BraTS2021_00005")}     # patient without a case
    links, unlinked = cw.ucsf_followup_links(mapping, meta)
    assert links == [{"ids": ["BraTS2021_00001", "BraTS2021_00002"],
                      "scans": {"BraTS2021_00001": "UCSF-PDGM-0433", "BraTS2021_00002": "UCSF-PDGM-0433_FU007d"},
                      "xlsx_patient_numbers": {"BraTS2021_00001": "433", "BraTS2021_00002": "315"}}]
    assert unlinked == {"followups_without_brats21_id": ["UCSF-PDGM-0391_FU016d"],
                        "followups_whose_patient_has_no_brats21_id": ["UCSF-PDGM-0431_FU001d"],
                        "xlsx_rows_naming_no_metadata_scan": ["BraTS2021_00003"]}
    for bad, msg in (({**meta, "UCSF-PDGM-0500": row("BraTS2021_00006")}, "not a 'UCSF-PDGM' row"),
                     ({**meta, "UCSF-PDGM-0500": row("BraTS2021_00001")}, "twice"),
                     ({**meta, "UCSF-PDGM-0600_FU010d": row()}, "no row of its patient")):
        with pytest.raises(cw.CrosswalkError, match=msg):
            cw.ucsf_followup_links(mapping, bad)


def test_read_ucsf_meta(tmp_path):
    p = tmp_path / "meta.csv"
    p.write_text("ID,BraTS21 ID\nUCSF-PDGM-004,BraTS2021_00001\nUCSF-PDGM-0433_FU007d, BraTS2021_00002 \n")
    meta = cw.read_ucsf_meta(p)
    assert meta == {"UCSF-PDGM-0004": {"ID": "UCSF-PDGM-004", "BraTS21 ID": "BraTS2021_00001"},
                    "UCSF-PDGM-0433_FU007d": {"ID": "UCSF-PDGM-0433_FU007d", "BraTS21 ID": "BraTS2021_00002"}}
    p.write_text("ID,BraTS21 ID\nUPENN-GBM-00001,\n")
    with pytest.raises(cw.CrosswalkError, match="not a UCSF-PDGM scan ID"):
        cw.read_ucsf_meta(p)


def test_linked_pairs_review_rules():
    mapping = _rows({f"BraTS2021_0000{i}": ("UCSF-PDGM_Additional", "18", "new-not-previously-in-TCIA")
                     for i in range(1, 8)})
    same = {"links": [{"ids": ["BraTS2021_00001", "BraTS2021_00002"]}],
            "documented_links": [{"ids": ["BraTS2021_00003", "BraTS2021_00004"]}],
            "shift_candidates": [{"ids": ["BraTS2021_00005", "BraTS2021_00006"]},
                                 {"ids": ["BraTS2021_00006", "BraTS2021_00007"]}]}
    review = {"pairs": [{"ids": ["BraTS2021_00006", "BraTS2021_00005"], "verdict": "plausible", "note": "n"},
                        {"ids": ["BraTS2021_00006", "BraTS2021_00007"], "verdict": "different", "note": "n"},
                        {"ids": ["BraTS2021_00001", "BraTS2021_00007"], "verdict": "same", "note": "extra pair"}]}
    links, verdicts = cw.linked_pairs(same, review, mapping)
    assert [(lk["ids"], lk["kind"]) for lk in links] == [
        (["BraTS2021_00001", "BraTS2021_00002"], "pixel"), (["BraTS2021_00003", "BraTS2021_00004"], "documented"),
        (["BraTS2021_00001", "BraTS2021_00007"], "reviewed"), (["BraTS2021_00005", "BraTS2021_00006"], "reviewed")]
    assert verdicts[("BraTS2021_00006", "BraTS2021_00007")] == "different"
    unreviewed = {**same, "shift_candidates": same["shift_candidates"] + [{"ids": ["BraTS2021_00002", "BraTS2021_00003"]}]}
    with pytest.raises(cw.CrosswalkError, match="no verdict"):
        cw.linked_pairs(unreviewed, review, mapping)
    for bad, msg in (([{"ids": ["BraTS2021_00005", "BraTS2021_00006"], "verdict": "maybe", "note": "n"}], "malformed"),
                     ([{"ids": ["BraTS2021_00005", "BraTS2021_00006"], "verdict": "same"}], "malformed"),
                     ([{"ids": ["BraTS2021_00005", "BraTS2021_00005"], "verdict": "same", "note": "n"}], "malformed"),
                     (review["pairs"] + [{"ids": ["BraTS2021_00005", "BraTS2021_00006"], "verdict": "same",
                                          "note": "n"}], "twice"),
                     (review["pairs"] + [{"ids": ["BraTS2021_00005", "BraTS2021_09999"], "verdict": "same",
                                          "note": "n"}], "not a pair of xlsx IDs")):
        with pytest.raises(cw.CrosswalkError, match=msg):
            cw.linked_pairs(same, {"pairs": bad}, mapping)
    with pytest.raises(cw.CrosswalkError, match="not Task 1 Training"):
        cw.linked_pairs({**same, "links": [{"ids": ["BraTS2021_00001", "BraTS2021_09999"]}]}, review, mapping)
    # an ambiguous pair stays unlinked only when both of its IDs train anyway
    verdicts = {("A", "B"): "ambiguous", ("C", "D"): "different"}
    assert cw.ambiguous_off_train(verdicts, {"A": "train", "B": "train", "C": "holdout", "D": "train"}) == []
    assert cw.ambiguous_off_train(verdicts, {"A": "train", "B": "holdout", "C": "train", "D": "train"}) == [["A", "B"]]
    # linked groups that join two documented TCIA PatientIDs are reported (documented links excepted)
    pts = [{"brats21_id": b, "tcia_patient_id": t} for b, t in (("A", "X1"), ("B", None), ("C", "X2"), ("D", "Y1"),
                                                                 ("E", "Y2"))]
    lks = [{"ids": ["A", "B"], "kind": "reviewed"}, {"ids": ["B", "C"], "kind": "reviewed"},
           {"ids": ["D", "E"], "kind": "documented"}]
    assert cw._joined_documented_patients(pts, lks) == [["A", "B", "C"]]


# ---- synthetic end-to-end ----------------------------------------------------------------------------------------------
LPS = np.array([[-1.0, 0, 0, 0], [0, -1.0, 0, 23.0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]])   # BraTS-like axis codes L, P, S


def _case(root: Path, folder: str, b: str, t1_cut: bool = False) -> None:
    import nibabel as nib
    d = root / folder / b
    d.mkdir(parents=True, exist_ok=True)
    seg = np.zeros((24, 24, 10), np.uint16)
    seg[2:12, 3:13, 2:7] = 2                       # ED: display rows 3-12, columns 2-11 (display = LPS slice transposed)
    seg[4:9, 5:10, 2:7] = 4                        # ET
    seg[5:8, 6:9, 3:6] = 1                         # NCR inside the ET
    seg[20, 20, 4] = 4                             # an isolated ET speck (erased on slice 4)
    nib.save(nib.Nifti1Image(seg, LPS), str(d / f"{b}_seg.nii.gz"))
    rng = np.random.default_rng(int(b[-5:]))
    for k in m.SEQUENCES:
        v = np.zeros((24, 24, 10), np.float32)
        v[1:23, 1:23, :] = rng.uniform(50, 500, (22, 22, 10))
        if t1_cut and k == "t1":
            v[:, :, 2] = 0                         # a cut-short field of view on slice 2
        nib.save(nib.Nifti1Image(v, LPS), str(d / f"{b}_{k}.nii.gz"))


def _toy(tmp_path: Path, monkeypatch, frac: float = 0.5):
    raw = tmp_path / "raw"
    root = raw / "_fetch" / "pkg"
    _case(root, "UCSF-PDGM", "BraTS2021_00001", t1_cut=True)
    _case(root, m.NEW_FOLDER, "BraTS2021_00002")
    _case(root, "UPENN-GBM", "BraTS2021_00004")
    xlsx = raw / "_downloads" / "map.xlsx"
    xlsx.parent.mkdir(parents=True)
    _write_xlsx(xlsx, ROWS)
    mp = m.read_mapping(xlsx)
    # BraTS2021_00004 is a second scan of BraTS2021_00002's patient: one group, side 'train' (same_patient)
    recs = cw.assemble(mp, [], [{"ids": ["BraTS2021_00004", "BraTS2021_00002"]}])
    for r in recs:                                 # a toy namespace / frac so that both sides occur
        if r["side_source"] == "hash":
            r["side"] = bl.hash_side("toyns", r["patient"], frac)
    data = {"holdout": {"namespace": "toyns", "frac": frac}, "patients": recs,
            "sources": {"brats2021_mapping": {"sha256": m.sha256_file(xlsx)}}}
    lists = tmp_path / "lists"
    lists.mkdir()
    (lists / "toy.json").write_text(json.dumps(data))
    monkeypatch.setattr(bl, "LIST_DIR", lists)
    sides = {r["brats21_id"]: r["side"] for r in recs}
    return raw, hashlib.sha256((lists / "toy.json").read_bytes()).hexdigest(), sides


def _case_of(rec: dict) -> str:
    return re.search(r"/(BraTS2021_\d{5})/", rec["relpath"]).group(1)


def _entry(mode: str, sha: str, extra=None):
    natives = ["NCR", "ED", "ET"] if mode == "subregion" else ["methylated", "unmethylated"]
    args = {"module": "data_engine.adapters.custom.brats2021", "mode": mode, "root": "_fetch/pkg",
            "mapping": "_downloads/map.xlsx", "expected_cases": 3, "crosswalk": "toy.json", "crosswalk_sha256": sha,
            "holdout_namespace": "toyns", "holdout_frac": 0.5, "min_area": 4, "box_min_area": 4, "speck_area": 4,
            "workers": 1}
    if mode == "subregion":
        args.update(split_from="col:Segmentation (Task 1) Cohort", split_map={"Training": "train", "Validation": "val"},
                    mask_values={1: "NCR", 2: "ED", 4: "ET"}, max_slices=3, slice_rule="ends")
    else:
        args.update(split_from="col:MGMT (Task 2) Cohort", split_map={"Training": "train", "Validation": "val"},
                    label_values={"1": "methylated", "0": "unmethylated"}, max_slices=2, slice_rule="centres")
    return {"id": f"toy_brats_{mode}", "source": {"download_group": "toy_brats"}, "adapter": "custom",
            "labels": [{"native": n, "target": n, "provenance": "x"} for n in natives],
            "split": {"use": ["train", "val"], "group_key": "case_id"}, "adapter_args": {**args, **(extra or {})}}


def test_end_to_end_subregion(tmp_path, monkeypatch):
    raw, sha, sides = _toy(tmp_path, monkeypatch)
    st = Counter()
    recs = list(iter_dataset(_entry("subregion", sha), raw, stats=st, source="raw"))
    assert st["invalid_records"] == 0 and st["cases"] == 3 and st["skip:no_signal_under_mask:t1"] == 1
    # tumour slices 2..6 -> 'ends' picks 2, 4, 6; 3 cases x 3 slices x 4 sequences, minus case 1's cut T1 slice
    assert len(recs) == 3 * 3 * 4 - 1
    # the group is the crosswalk's patient key: the second scan BraTS2021_00004 is grouped under BraTS2021_00002
    assert {(_case_of(r), r["group"]) for r in recs} == {("BraTS2021_00001", "BraTS2021_00001"),
                                                          ("BraTS2021_00002", "BraTS2021_00002"),
                                                          ("BraTS2021_00004", "BraTS2021_00002")}
    assert sides["BraTS2021_00004"] == sides["BraTS2021_00002"]
    for r in recs:
        b, z = _case_of(r), int(r["relpath"].rsplit("#axial", 1)[1])
        assert r["split"] == sides[b] and r["official_split"] == "train" and r["size"] == [24, 24] and r["count"] is None
        assert r["relpath"].startswith("_fetch/pkg/") and f"/{b}/{b}_" in r["relpath"] and z in (2, 4, 6)
        assert r["sequence"] in m.SEQUENCE_NAMES.values() and r["window"][0] < r["window"][1]
        boxes = dict(zip(r["box_labels"], r["boxes"]))
        assert boxes["ED"] == [2.0, 3.0, 10.0, 10.0]                       # radiological display of the LPS volume
        assert boxes["ET"] == [4.0, 5.0, 5.0, 5.0] and len(r["boxes"]) == (3 if z == 4 else 2)
        assert ("NCR" in r["mask_labels"]) == (z == 4)
        lm = np.asarray(Image.open(r["mask"]))
        assert lm[20, 20] == 0 and lm[3, 2] == 2 and lm[5, 4] == 4         # the speck was erased
        assert np.asarray(Image.open(r["image"])).shape == (24, 24)
    assert sides["BraTS2021_00001"] == "holdout" and sides["BraTS2021_00002"] == "train"   # the linked patient trains
    assert st["specks_absorbed"] == 3 * 1                                  # one speck per case (slice 4)
    again = list(iter_dataset(_entry("subregion", sha), raw, stats=Counter(), source="raw"))
    assert [(r["relpath"], r["image"], r["boxes"], r["split"]) for r in again] == \
        [(r["relpath"], r["image"], r["boxes"], r["split"]) for r in recs]
    with pytest.raises(AdapterError, match="expected_cases"):
        list(iter_dataset(_entry("subregion", sha, {"expected_cases": 4}), raw, stats=Counter(), source="raw"))
    with pytest.raises(AdapterError, match="holdout_namespace"):
        list(iter_dataset(_entry("subregion", sha, {"holdout_namespace": "brats"}), raw, stats=Counter(), source="raw"))


def test_end_to_end_mgmt_never_opens_non_task2_cases(tmp_path, monkeypatch):
    raw, sha, sides = _toy(tmp_path, monkeypatch)
    for f in (raw / "_fetch" / "pkg" / m.NEW_FOLDER / "BraTS2021_00002").iterdir():
        f.write_bytes(b"not a NIfTI - must never be read")             # no Task 2 cohort: skipped unread
    st = Counter()
    recs = list(iter_dataset(_entry("mgmt", sha), raw, stats=st, source="raw"))
    assert st["skip:not_a_task2_case"] == 1 and st["skip:no_volumes:task1_validation"] == 1
    assert st["skip:no_volumes:task1_blank"] == 1 and st["cases"] == 2 and st["invalid_records"] == 0
    # tumour slices 2..6 -> 'centres' picks 3 and 5; case 1 (Training, methylated) and case 4 (Validation, unmethylated)
    assert len(recs) == 2 * 2 * 4
    for r in recs:
        b = _case_of(r)
        assert r["group"] == ("BraTS2021_00002" if b == "BraTS2021_00004" else b)
        assert r["split"] == sides[b] and int(r["relpath"].rsplit("#axial", 1)[1]) in (3, 5)
        assert (r["labels"], r["official_split"]) == ((["methylated"], "train") if b == "BraTS2021_00001"
                                                      else (["unmethylated"], "val"))
        assert r["mask"] is None and r["boxes"] == []
    sub = _entry("subregion", sha)
    sub_keys = m.render_key(m.params_for(Context(sub, raw, raw, sub["adapter_args"])))
    assert all(f"/slices/{sub_keys}/" in r["image"] for r in recs)          # the PNGs are shared with subregion mode
    rows = [r[:] for r in ROWS]
    rows[1][7] = "2"                                                       # an unknown 'MGMT value'
    xlsx = raw / "_downloads" / "map.xlsx"
    _write_xlsx(xlsx, rows)
    with pytest.raises(AdapterError, match="not the file the crosswalk was built from"):
        list(iter_dataset(_entry("mgmt", sha), raw, stats=Counter(), source="raw"))
    data = json.loads((bl.LIST_DIR / "toy.json").read_text())             # re-pin a crosswalk built from the new file
    data["sources"]["brats2021_mapping"]["sha256"] = m.sha256_file(xlsx)
    (bl.LIST_DIR / "toy.json").write_text(json.dumps(data))
    sha2 = hashlib.sha256((bl.LIST_DIR / "toy.json").read_bytes()).hexdigest()
    with pytest.raises(AdapterError, match="'MGMT value' '2'"):
        list(iter_dataset(_entry("mgmt", sha2), raw, stats=Counter(), source="raw"))
