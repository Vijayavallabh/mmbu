"""BTCV-Cervix (btcv_cervix): split guards decided before any read (a Testing case and a test_ids case are never opened),
missing delineations recorded as unknown and never outlined, the prone-header turn followed by the uterus and
anterior-posterior checks (a prone header that is not turned is skipped), the superior slice limit, the layout guards, the
fetch_config member rules, and the registry entry with its ledger approval. The real-data test (while the extracted
training files are on disk) checks the 30 training headers and the prone turn on real label maps."""
import copy
import pickle
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import yaml

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import btcv_cervix as m
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_ledger

ENTRY = yaml.safe_load((DATASETS / "btcv_cervix_organs.yaml").read_text())
ARGS = ENTRY["adapter_args"]
NATIVES = {"bladder", "uterus", "rectum", "small bowel"}
LIMIT_Z = 7                                       # highest bladder / uterus / rectum slice of the synthetic cases


SUPINE = set(ARGS["supine_ids"])


def _case(raw: Path, folder: str, cid: str, organs=(1, 2, 3, 4), flip_ap: bool = False, stored_turned=None) -> None:
    """A 40 x 40 x 12 case with an LPS affine (stored y grows towards the patient's back, as in DICOM-derived NIfTI):
    bladder in front of the uterus, rectum behind it, small bowel above them. Like the real headers, a prone case (an id
    not on supine_ids) is stored turned 180 degrees about the long axis unless stored_turned is False."""
    lab = np.zeros((40, 40, 12), np.uint8)
    img = np.full(lab.shape, -1000, np.int16)
    img[2:38, 2:38] = 40
    front, back = ((4, 12), (28, 36)) if not flip_ap else ((28, 36), (4, 12))
    boxes = {1: (slice(12, 26), slice(*front), slice(1, 7)),          # bladder
             2: (slice(14, 24), slice(14, 24), slice(2, 8)),          # uterus
             3: (slice(16, 22), slice(*back), slice(1, 6)),           # rectum
             4: (slice(6, 34), slice(12, 22), slice(4, 11))}          # small bowel, reaching above the pelvic organs
    for v in (4, 1, 2, 3):
        if v in organs:
            lab[boxes[v]] = v
    if (cid not in SUPINE) if stored_turned is None else stored_turned:
        lab, img = np.ascontiguousarray(lab[::-1, ::-1, :]), np.ascontiguousarray(img[::-1, ::-1, :])
    aff = np.diag([-1.0, -1.0, 2.5, 1.0])
    d = raw / ARGS["root"] / folder
    for sub, arr, name in (("img", img, f"{cid}-Image.nii.gz"), ("label", lab, f"{cid}-Mask.nii.gz")):
        (d / sub).mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(arr, aff), d / sub / name)


def make_raw(tmp: Path) -> Path:
    raw = tmp / "raw"
    _case(raw, "Training", "0507688")                                  # complete, prone (stored turned, as real)
    _case(raw, "Training", "1577656", organs=(1, 2, 3))                # supine on the page; small bowel not delineated
    _case(raw, "Training", "2222222", flip_ap=True)                    # bladder behind the rectum: skipped whole
    _case(raw, "Training", "3333333", organs=(1, 3, 4))                # no uterus: skipped whole
    _case(raw, "Training", "5555555", stored_turned=False)             # prone id whose header is NOT turned: skipped whole
    for folder, cid in (("Testing", "1258230"), ("Training", "4444444")):   # official test / test_ids: never opened
        (raw / ARGS["root"] / folder / "img").mkdir(parents=True, exist_ok=True)
        (raw / ARGS["root"] / folder / "img" / f"{cid}-Image.nii.gz").write_bytes(b"not a volume")
    return raw


def entry(**over):
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"workers": 1, "min_area": 30, "box_min_area": 16, "speck_area": 4,
                              "expected_train_cases": 5, "test_ids": ["4444444"], **over})
    return e


def test_case_split():
    a = {**ARGS, "test_ids": ["1258230"]}
    assert m.case_split("Training", "0507688", a) == "train"
    assert m.case_split("Testing", "0507688", a) == "test"
    assert m.case_split("Training", "1258230", a) == "test"         # a test id wherever it sits
    assert m.case_split("Other", "0507688", a) == "unknown"


def test_records_guards_and_unknown_delineations(tmp_path):
    raw = make_raw(tmp_path)
    st = Counter()
    recs = list(iter_dataset(entry(), raw, tmp_path / "w", st, source="raw"))
    assert st["skipped_split:test"] == 2 and st["cases:train"] == 5 and st["cases_prone"] == 4 and st["cases_supine"] == 1
    assert st["skip:anterior_posterior"] == 2 and st["ap_fail:1/3"] == 2 and st["skip:no_required_label"] == 1
    assert st["undelineated:small bowel"] == 1 and st["slices_above_limit_dropped"] >= 2
    assert recs and {r["group"] for r in recs} == {"0507688", "1577656"}
    windows = [list(w) for w in ARGS["ct_windows"]]
    for r in recs:
        assert r["official_split"] == "train" and r["relpath"].startswith(f"{ARGS['root']}/Training/img/")
        assert "small bowel" not in r["box_labels"] and set(r["box_labels"]) <= set(r["mask_labels"])
        assert set(r["mask_labels"]) <= set(r["delineated"]) and not set(r["mask_labels"]) & set(r["undelineated"])
        assert r["body_part"] == "pelvis" and r["ct_window"] in windows and r["z"] <= LIMIT_Z
        assert r["labels"][0] in r["mask_labels"]
    full = [r for r in recs if r["group"] == "0507688"]
    part = [r for r in recs if r["group"] == "1577656"]
    assert full and part
    assert all(r["undelineated"] == [] and r["patient_position"] == "prone" and r["rotated_180"] for r in full)
    assert any("small bowel" in r["mask_labels"] for r in full)
    assert all(r["undelineated"] == ["small bowel"] and r["patient_position"] == "supine" and not r["rotated_180"]
               for r in part)
    assert all(r["delineated"] == ["bladder", "rectum", "uterus"] for r in part)


def test_layout_guards(tmp_path):
    raw = make_raw(tmp_path)
    with pytest.raises(AdapterError, match="expected 6"):
        list(iter_dataset(entry(expected_train_cases=6), raw, tmp_path / "w", Counter(), source="raw"))
    (raw / ARGS["root"] / "Training" / "label" / "3333333-Mask.nii.gz").unlink()
    with pytest.raises(AdapterError, match="no label map"):
        list(iter_dataset(entry(), raw, tmp_path / "w", Counter(), source="raw"))
    raw2 = make_raw(tmp_path / "b")
    (raw2 / ARGS["root"] / "Training" / "img" / "0507688_image.nii").write_bytes(b"x")
    with pytest.raises(AdapterError, match="image_pattern"):
        list(iter_dataset(entry(), raw2, tmp_path / "w", Counter(), source="raw"))
    with pytest.raises(AdapterError, match="does not exist"):
        list(iter_dataset(entry(), tmp_path / "empty", tmp_path / "w", Counter(), source="raw"))


def test_worker_pickles_and_params_follow_the_registry():
    assert pickle.loads(pickle.dumps(m.slice_btcv_case)) is m.slice_btcv_case
    p = m.params(Context(ENTRY, Path("/x"), Path("/x"), ARGS))
    assert p["values"] == {"1": "bladder", "2": "uterus", "3": "rectum", "4": "small bowel"}
    assert p["box_rules"] == {"small bowel": "mask"} and p["superior_limit_values"] == [1, 2, 3]
    assert p["required_values"] == [2] and p["anterior_posterior"] == [[1, 3]] and p["default_region"] == "pelvis"


# ---- fetch_config member rules (written before any member name was seen; reviewed on the member list 2026-11-28) -----
def test_member_rules_keep_training_and_skip_testing_and_registrations():
    cfg = _extract_cfg("btcv_cervix")
    assert cfg["manual_reviewed"] is True
    excl = cfg["exclude"]
    keep = ["CervixRawData.zip", "RawData/", "RawData/Training/img/0507688-Image.nii.gz",
            "RawData/Training/label/0507688-Mask.nii.gz", "/RawData/Training/img/1577656-Image.nii.gz",
            "CervixRawData/RawData/Training/label/6798630-Mask.nii.gz"]
    skip = ["Cervix.zip", "Cervixx.zip", "CervixRegData.zip", "RawData/Testing/", "RawData/Testing/img/1258230-Image.nii.gz",
            "/RawData/Testing/img/1258230-Image.nii.gz", "CervixRawData/RawData/Testing/img/1258230-Image.nii.gz",
            "RawData/testing/img/1258230-Image.nii.gz", "RegData/img/F1258230/M0507688F1258230-Image.nii.gz",
            "RegData/label/F1258230/M0507688F1258230-Mask.nii.gz", "img/F1258230/M0507688F1258230-Image.nii.gz",
            "__MACOSX/RawData/._x", "RawData/.DS_Store"]
    assert [n for n in keep if _excluded(n, excl)] == []
    assert [n for n in skip if not _excluded(n, excl)] == []


# ---- registry entry and ledger ------------------------------------------------------------------------------------------
def test_registry_entry():
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "btcv_cervix"
    assert {lab["native"] for lab in ENTRY["labels"]} == set(ARGS["mask_values"].values()) == NATIVES
    assert set(ARGS["mask_only_labels"]) <= NATIVES and ARGS["mask_values"][ARGS["required_values"][0]] == "uterus"
    assert ARGS["mask_values"][1] == "bladder" and ARGS["mask_values"][3] == "rectum" and ARGS["anterior_posterior"] == [[1, 3]]
    assert ARGS["split_dirs"] == {"Training": "train", "Testing": "test"} and ARGS["expected_train_cases"] == 30
    assert all(isinstance(i, str) and len(i) == 7 for i in ARGS["supine_ids"] + ARGS["test_ids"])
    assert len(set(ARGS["test_ids"])) == 20 and len(set(ARGS["supine_ids"]) & set(ARGS["test_ids"])) == 4
    assert ARGS["prone_rotate_180"] is True and ARGS["verified_counts"]["records"] == {"train": 400, "holdout": 80}
    targets = {lab["native"]: lab["target"] for lab in ENTRY["labels"]}
    assert targets["small bowel"] == "small bowel" and targets["bladder"] == "urinary bladder"   # source label kept
    bowel = next(lab for lab in ENTRY["labels"] if lab["native"] == "small bowel")
    assert bowel["synonyms"] == ["bowel bag"] and "bowel bag" not in bowel["renderings"]
    assert "envelope" in bowel["field"] and "fat between them" in bowel["field"]          # provenance: a bowel-bag contour
    assert ENTRY["split"]["use"] == ["train"] and "never opened" in ENTRY["split"]["official"]["test"]
    assert ENTRY["mmbu_source_risk"] == "possible_source" and "training_hold" not in ENTRY
    lic = ENTRY["license"]
    assert lic["tier"] == "C" and lic["commercial_ok"] is False
    perm = lic["permission"]                 # the organizers' confirmation as docs/compliance.md section 5 records it
    for fact in ("User-approved exception to the tier-C 'unclear terms' rule (docs/compliance.md section 5",
                 "docs/permission_emails_2026-11-28.md, draft 1, sent by the user on 2026-11-28",
                 "the user reported the same day that all of that day's requests had been approved",
                 "'All the mails requesting permission were approved by them', 2026-11-28",
                 "on 2026-11-29 the user asked that this be recorded", "reply itself is not in the repository"):
        assert fact in perm, fact
    assert "no written permission" not in perm and "18:30" not in perm and "license.permission cites" in lic["needs_human"]
    refs = ENTRY["source"]["download"]
    assert [(r["method"], r["ref"], r["filename"]) for r in refs] == [("synapse", "syn3546986", "CervixRawData.zip")]
    assert refs[0]["bytes"] == 2187801904 and refs[0]["md5"] == "4ef26f4bc567dbb3041e955d18cd36a5"
    assert "NEVER downloaded" in refs[0]["note"] and "Join" in refs[0]["needs_human"]


def test_ledger_row_is_approved_on_the_user_instruction():
    row = load_ledger()["btcv_cervix_organs"]
    assert row["status"] == "approved" and row["approved_by"] == "Vijayavallabh" and row["approved_date"] == "2026-11-28"
    assert row["tier"] == "C" and row["permission"] == ENTRY["license"]["permission"]
    # later decisions (e.g. the user's 2026-12-01 ratification) are appended after this text
    assert row["notes"].startswith("approved in Claude Code session on user instruction (2026-11-28: 'proceed to use BTCV-Cervix'; "
                            "user-approved exception to the tier-C unclear-terms rule, docs/compliance.md section 5) | "
                            "re-stamped in Claude Code session on the user's instruction of 2026-11-29 to record the "
                            "organizers' confirmation (docs/compliance.md section 5; licence unchanged; license.permission "
                            "now cites it: asked via docs/permission_emails_2026-11-28.md draft 1, all of that day's "
                            "requests reported approved by the user on 2026-11-28)")
    assert_dataset_approved("btcv_cervix_organs")


# ---- the real extraction (after the member review) ------------------------------------------------------------------
REAL = raw_dir(ENTRY) / ARGS["root"]


@pytest.mark.skipif(not (REAL / "Training").is_dir(), reason="CervixRawData.zip not reviewed and extracted yet")
def test_real_extraction_layout():
    assert not (REAL / "Testing").exists()                              # official test images are never written
    ctx = Context(ENTRY, raw_dir(ENTRY), raw_dir(ENTRY), ARGS)
    cases = m.list_cases(ctx)                                           # 30 training cases, each with its label map
    assert len(cases) == 30 and all(s == "train" for *_, s in cases)
    assert not {c[0] for c in cases} & set(ARGS["test_ids"])
    for cid, img, lab, _ in cases:                                      # headers: 512 x 512 x 125-242, LPS, equal grids
        vol, seg = nib.load(img), nib.load(lab)
        assert vol.shape == seg.shape and vol.shape[:2] == (512, 512) and 125 <= vol.shape[2] <= 242, cid
        assert nib.aff2axcodes(vol.affine) == ("L", "P", "S") and np.allclose(vol.affine, seg.affine), cid
    vals = set(np.unique(np.asanyarray(nib.load(cases[0][2]).dataobj)).astype(int).tolist())
    assert 2 in vals and vals <= {0, 1, 2, 3, 4}
    # prone headers come out turned 180 degrees: the bladder lies behind the rectum until the adapter turns them back
    for cid in ("0507688", "0759564", "1577656"):
        lab = np.asanyarray(nib.as_closest_canonical(nib.load(REAL / "Training" / "label" / f"{cid}-Mask.nii.gz")).dataobj)
        prone = cid not in ARGS["supine_ids"]
        assert bool(m.ap_failures(lab, [(1, 3)])) is prone, cid
        assert not m.ap_failures(lab[::-1, ::-1, :] if prone else lab, [(1, 3)]), cid
