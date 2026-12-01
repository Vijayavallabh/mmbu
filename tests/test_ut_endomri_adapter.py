"""UT-EndoMRI adapter (ut_endomri_pelvic_organs): the archive is read in place under the reviewed extract rules (the RAovSeg
development subjects D2-000..D2-037 are never opened, a rules drift stops the run, an unreviewed list stops it), masks are
used only on the grid of an image of their subject (Dataset 1 rater priority with fallback, off-grid masks skipped), one
image per grid (T2FS first in Dataset 2; T2 for uterus / ovary grids and T1FS for lesion-only grids in Dataset 1), lesions
painted over the ovary, the undocumented 'pat' series never rendered, axial display (anterior up, patient right on the
viewer's left), ovary instances and lesion pieces boxed; the registry entry, ledger row and fetch_config rules; and, when
on disk, the real member list and compact cache."""
import copy
import gzip
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, compact_root, iter_dataset
from data_engine.adapters.custom import ut_endomri as m
from data_engine.download import _excluded
from data_engine.fetchers import load_config
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_entries, load_ledger, terms_hash
from data_engine.registry.validate import validate_entry

EID = "ut_endomri_pelvic_organs"
ENTRY = yaml.safe_load((DATASETS / f"{EID}.yaml").read_text())
A = ENTRY["adapter_args"]
V = {v: int(k) for k, v in A["mask_values"].items()}
RAW_GROUP = Path("/home/prachh/work/mmbu/raw/ut_endomri")
GRID_A = np.diag([0.5, 0.5, 5.0, 1.0])                        # RAS, axial: axis 2 (inferior -> superior) is the thick axis
GRID_B = np.array([[0.5, 0, 0, 3.0], [0, 0.5, 0, -2.0], [0, 0, 4.0, 1.0], [0, 0, 0, 1]])
GRID_C = np.diag([1.0, 1.0, 1.0, 1.0])                        # a series that is not in the release


def _nii(arr, aff) -> bytes:
    return gzip.compress(nib.Nifti1Image(arr, aff).to_bytes())


def _image(shape, marker=True):
    img = np.full(shape, 100, np.int16)
    img[:2, :2, :] = 0                                       # posterior-left corner: the volume minimum (window floor)
    if marker:
        img[-4:, -4:, :] = 900                               # high x (patient right) and high y (anterior)
    return img


def _blob(shape, x, y, z, value=1, dtype=np.float32):
    a = np.zeros(shape, dtype)
    a[x[0]:x[1], y[0]:y[1], z[0]:z[1]] = value
    return a


def _release(raw: Path) -> Path:
    """A small UT-EndoMRI.zip in raw/_downloads with every rule the adapter applies."""
    S, T = (40, 40, 8), (48, 48, 10)
    f = {"UT-EndoMRI/README.md": b"# UT-EndoMRI\n", "UT-EndoMRI/.DS_Store": b"x", "__MACOSX/UT-EndoMRI/._README.md": b"x"}
    d1 = "UT-EndoMRI/D1_MHS"
    img = _image(S)
    img[15:25, 15:25, 2:6] = 300
    f[f"{d1}/D1-001/D1-001_T2.nii.gz"] = _nii(img, GRID_A)
    f[f"{d1}/D1-001/D1-001_T1FS.nii.gz"] = _nii(_image(T), GRID_B)
    f[f"{d1}/D1-001/D1-001_ut_r3.nii.gz"] = _nii(_blob(S, (15, 25), (15, 25), (2, 6)), GRID_A)
    f[f"{d1}/D1-001/D1-001_ut_r1.nii.gz"] = _nii(_blob(S, (18, 22), (18, 22), (2, 6)), GRID_A)    # rater 3 wins
    ov = _blob(S, (2, 9), (17, 24), (3, 5)) + _blob(S, (31, 38), (17, 24), (3, 5))                # two ovaries
    f[f"{d1}/D1-001/D1-001_ov_r2.nii.gz"] = _nii(ov, GRID_A)
    f[f"{d1}/D1-001/D1-001_ov_r3.nii.gz"] = _nii(_blob((30, 30, 30), (5, 9), (5, 9), (5, 9)), GRID_C)   # off-grid
    em = _blob(T, (20, 27), (20, 27), (4, 6), value=2)                                             # value 2 = structure
    f[f"{d1}/D1-001/D1-001_em_r3.nii.gz"] = _nii(em, GRID_B)
    f[f"{d1}/D1-026/D1-026_T2.nii.gz"] = _nii(_image(S), GRID_A)
    f[f"{d1}/D1-026/D1-026_ut_r2.nii.gz"] = _nii(_blob(S, (16, 20), (16, 20), (2, 6)), GRID_A)
    f[f"{d1}/D1-026/D1-026_ut_re3.nii.gz"] = _nii(_blob(S, (12, 28), (12, 28), (2, 6)), GRID_A)   # 'ut_re3' = rater 3
    f[f"{d1}/D1-002/D1-002_T2.nii.gz"] = _nii(_image(S), GRID_A)
    f[f"{d1}/D1-002/D1-002_ut_r3.nii.gz"] = _nii(_blob((30, 30, 30), (5, 20), (5, 20), (5, 20)), GRID_C)
    d2 = "UT-EndoMRI/D2_TCPW"
    f[f"{d2}/D2-040/D2-040_T2FS.nii.gz"] = _nii(_image(S), GRID_A)
    f[f"{d2}/D2-040/D2-040_T2.nii.gz"] = _nii(_image(S, marker=False), GRID_A)                    # same grid: not used
    f[f"{d2}/D2-040/D2-040_T1.nii.gz"] = _nii(_image((20, 20, 8)), GRID_A)
    f[f"{d2}/D2-040/D2-040_ut.nii.gz"] = _nii(_blob(S, (15, 25), (15, 25), (1, 7), dtype=np.uint8), GRID_A)
    ov2 = (_blob(S, (2, 9), (17, 24), (3, 5), dtype=np.uint8) + _blob(S, (31, 38), (17, 24), (3, 5), dtype=np.uint8))
    f[f"{d2}/D2-040/D2-040_ov.nii.gz"] = _nii(ov2, GRID_A)
    f[f"{d2}/D2-040/D2-040_em.nii.gz"] = _nii(_blob(S, (3, 8), (18, 23), (3, 5), dtype=np.uint8), GRID_A)   # in an ovary
    f[f"{d2}/D2-040/D2-040_cy.nii.gz"] = _nii(_blob(S, (20, 26), (2, 8), (4, 6), dtype=np.uint8), GRID_A)
    f[f"{d2}/D2-005/D2-005_T2FS.nii.gz"] = _nii(_image(S), GRID_A)                                 # development subject
    f[f"{d2}/D2-005/D2-005_ut.nii.gz"] = _nii(_blob(S, (15, 25), (15, 25), (2, 6), dtype=np.uint8), GRID_A)
    f[f"{d2}/D2-068/D2-068_pat.nii.gz"] = _nii(_image(S), GRID_A)                                  # undocumented series
    f[f"{d2}/D2-068/D2-068_ut.nii.gz"] = _nii(_blob(S, (15, 25), (15, 25), (2, 6), dtype=np.uint8), GRID_A)
    drop = raw / "_downloads"
    drop.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(drop / "UT-EndoMRI.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in f.items():
            z.writestr(name, data)
    (drop / "SiteScannerInfo.csv").write_bytes(b"ID,Site,MR Scanner\r\nD1-001,Site A,Philips Ingenia 3 T\r\n"
                                               b"D1-026,unknown,unknown\r\n")
    return drop / "UT-EndoMRI.zip"


def entry(**over) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"workers": 1, **over})
    return e


@pytest.fixture
def opened(monkeypatch):
    """Names of every archive member the adapter reads (header or data)."""
    seen = []
    real_nifti, real_header = m.read_nifti, m.read_header

    def nifti(z, name):
        seen.append(name)
        return real_nifti(z, name)

    def header(z, name):
        seen.append(name)
        return real_header(z, name)
    monkeypatch.setattr(m, "read_nifti", nifti)
    monkeypatch.setattr(m, "read_header", header)
    return seen


def _run(tmp_path, **over):
    raw = tmp_path / "raw"
    _release(raw)
    st = Counter()
    recs = list(iter_dataset(entry(**over), raw, tmp_path / "w", st, source="raw"))
    return recs, st


def test_development_subjects_and_os_files_are_never_opened(tmp_path, opened):
    recs, st = _run(tmp_path)
    assert recs and opened
    assert not [n for n in opened if "D2-005" in n] and not [n for n in opened if "__MACOSX" in n or "DS_Store" in n]
    assert st["members_not_read:extract_rules"] == 4                 # D2-005 x2, .DS_Store, __MACOSX
    assert st["members_ignored:not_a_volume"] == 1                    # README.md
    assert {r["group"] for r in recs} == {"D1-001", "D1-026", "D2-040"}
    assert {r["official_split"] for r in recs} == {"train"}


def test_rules_drift_or_an_unreviewed_list_stops_the_run():
    names = ["UT-EndoMRI/D2_TCPW/D2-031/D2-031_T2FS.nii.gz", "UT-EndoMRI/D2_TCPW/D2-038/D2-038_T2FS.nii.gz"]
    drifted = {"manual_reviewed": True, "exclude": ["*D2-00[0-9]*", "__MACOSX"]}
    with pytest.raises(AdapterError, match="development subject"):
        m.readable_members(names, drifted, (0, 37), Counter())
    with pytest.raises(AdapterError, match="not reviewed"):
        m.readable_members(names, {"manual_reviewed": False, "exclude": []}, (0, 37), Counter())
    real = load_config()["ut_endomri"]["extract"]
    assert m.readable_members(names, real, (0, 37), Counter()) == names[1:]


def test_a_mask_grid_without_a_listed_sequence_stops_the_run(monkeypatch):
    monkeypatch.setattr(m, "read_header", lambda z, name: ((4, 4, 2), np.eye(4)))     # every member on one grid
    subj = {"sid": "D1-009", "dataset": "D1", "images": {"T1": "img"}, "masks": {"ut": {3: "mask"}}}
    p = {"grid_atol": 1e-3, "rater_priority": [3, 2, 1], "sequence_priority": A["sequence_priority"]}
    with pytest.raises(AdapterError, match="sequence_priority"):
        m.plan_subject(None, subj, p, Counter())


def test_masks_raters_grids_and_sequences(tmp_path):
    recs, st = _run(tmp_path)
    d1 = [r for r in recs if r["group"] == "D1-001"]
    t2 = [r for r in d1 if r["sequence"] == "T2"]
    t1fs = [r for r in d1 if r["sequence"] == "T1FS"]
    assert t2 and t1fs
    assert {l for r in t2 for l in r["mask_labels"]} == {"uterus", "ovary"}
    assert {l for r in t1fs for l in r["mask_labels"]} == {"endometrioma"}            # lesion-only grid: T1FS
    assert all(r["raters"]["uterus"] == "r3" for r in t2 if "uterus" in r["raters"])
    assert all(r["raters"]["ovary"] == "r2" for r in t2 if "ovary" in r["raters"])     # r3's ovary is off-grid
    assert st["rater_fallback:ov:r3->r2"] == 1
    assert st["skip:mask_off_image_grids:D1:ut"] == 1                                  # D1-002: only an off-grid mask
    r = max(t2, key=lambda r: len(r["mask_labels"]))
    lab = np.asarray(Image.open(r["mask"]))
    assert int((lab == V["uterus"]).sum()) == 100                                      # rater 3's 10 x 10 uterus
    assert r["scanner"] == "Philips Ingenia 3 T" and r["relpath"].startswith("UT-EndoMRI/D1_MHS/D1-001/D1-001_T2.nii.gz#axial")
    re3 = [r for r in recs if r["group"] == "D1-026" and "uterus" in r["mask_labels"]]
    assert re3 and all(r["raters"]["uterus"] == "r3" for r in re3) and all(r["scanner"] is None for r in re3)
    assert int((np.asarray(Image.open(re3[0]["mask"])) == V["uterus"]).sum()) == 256  # 'ut_re3' (16 x 16), not r2
    d2 = [r for r in recs if r["group"] == "D2-040"]
    assert d2 and {r["sequence"] for r in d2} == {"T2FS"} and all(r["raters"] is None for r in d2)
    assert st["members_ignored:undocumented_sequence_pat"] == 1 and st["skip:subject_without_image:D2"] == 1


def test_lesion_over_ovary_boxes_and_display(tmp_path):
    recs, st = _run(tmp_path)
    r = next(r for r in recs if r["group"] == "D2-040" and {"ovary", "endometrioma"} <= set(r["mask_labels"]))
    lab = np.asarray(Image.open(r["mask"]))
    assert int((lab == V["endometrioma"]).sum()) == 25 and int((lab == V["ovary"]).sum()) == 2 * 49 - 25
    assert st["overlap_voxels_repainted"] == st["overlap_voxels:em_over_ov"] == 50      # 5 x 5 on two slices
    assert r["box_labels"].count("ovary") == 2 and r["box_labels"].count("endometrioma") == 1 and r["detection_ok"]
    assert r["box_labels"].count("uterus") == 1 and r["size"] == [40, 40]
    img = np.asarray(Image.open(r["image"]))
    assert img[:3, :3].min() == 255 and img[:3, -3:].max() == 0 and img[-3:, :3].max() == 0   # anterior up, right left
    ovary_boxes = sorted(b for b, l in zip(r["boxes"], r["box_labels"]) if l == "ovary")
    assert ovary_boxes[0][0] < 20 < ovary_boxes[1][0]                                    # one ovary on each side
    assert any(x["msv_ok"] for x in recs) and all(len(x["boxes"]) <= 10 for x in recs)


def test_registry_entry_ledger_and_member_rules():
    e = load_entries()[EID]
    assert validate_entry(e, EID) == []
    assert {lab["native"] for lab in e["labels"]} == set(A["structures"].values()) == set(A["mask_values"].values())
    assert e["adapter"] == "custom" and e["source"]["download_group"] == "ut_endomri" and A["never_use_d2"] == [0, 37]
    assert [t["type"] for t in e["tasks"]] == ["grounded_mask", "grounded_box", "detection"]
    assert e["license"]["tier"] == "B" and e["license"]["commercial_ok"] is False and e["split"]["use"] == ["train"]
    ledger = load_ledger()
    assert ledger[EID]["terms_hash"] == terms_hash(e) and ledger[EID]["status"] == "approved"
    assert_dataset_approved(EID, ledger, load_entries())
    x = load_config()["ut_endomri"]["extract"]
    assert x["manual_reviewed"] is True
    for s in range(38):
        assert _excluded(f"UT-EndoMRI/D2_TCPW/D2-{s:03d}/D2-{s:03d}_T2FS.nii.gz", x["exclude"]), s
    for s in (38, 80):
        assert not _excluded(f"UT-EndoMRI/D2_TCPW/D2-{s:03d}/D2-{s:03d}_ut.nii.gz", x["exclude"]), s


MEMBERS = RAW_GROUP / "_downloads" / "UT-EndoMRI.zip.members.txt"


@pytest.mark.skipif(not MEMBERS.exists(), reason="UT-EndoMRI member list not on disk")
def test_real_member_list_keeps_no_development_subject():
    rows = [line.split("\t") for line in MEMBERS.read_text().splitlines() if not line.startswith("#")]
    keep = [n for k, _, n in rows if k == "keep"]
    skip = [n for k, _, n in rows if k == "skip"]
    assert (len(rows), len(keep), len(skip)) == (714, 537, 177)
    dev = [n for n in skip if m.D2_ID.search(n) and int(m.D2_ID.search(n).group(1)) <= 37]
    assert len(dev) == 170 and not [n for n in keep if m.D2_ID.search(n) and int(m.D2_ID.search(n).group(1)) <= 37]
    assert all(m.MEMBER.match(n) for n in keep if n != "UT-EndoMRI/README.md")
    ids = {m.MEMBER.match(n)["sid"] for n in keep if m.MEMBER.match(n)}
    assert len([i for i in ids if i.startswith("D1")]) == 51 and len([i for i in ids if i.startswith("D2")]) == 43


CACHE = compact_root() / EID / "manifest.json"


@pytest.mark.skipif(not CACHE.exists(), reason="ut_endomri compact cache not built")
def test_real_cache_counts():
    mf = json.loads(CACHE.read_text())
    recs = [json.loads(line) for line in (CACHE.parent / "records.jsonl").open()]
    assert len(recs) == 430 and Counter(r["split"] for r in recs) == {"train": 408, "holdout": 22}
    assert {r["official_split"] for r in recs} == {"train"}
    assert not [r for r in recs if r["group"].startswith("D2-0") and int(r["group"][3:]) <= 37]
    assert len({r["group"] for r in recs}) == 78 and mf["adapter_stats"]["members_not_read:extract_rules"] == 177
