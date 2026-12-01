"""Registry batch 5b, family pelvic / urology / gynecology (2026-11-30; workflow label build:pelvic_uro): MicroSegNet
(microsegnet_prostate), PFUS1 (pfus1_pelvic_floor), the cystoscopy videos with bladder cancer (cystoscopy_videos_lesions) and
UT-EndoMRI (ut_endomri_pelvic_organs, parked on its custom non-commercial user agreement).

Registry, ledger and fetch_config only; no data file is read. The download refs must carry exactly the file names, bytes and
md5 of the Zenodo record JSON cached on 2026-11-27 (docs/manual_downloads_round3_2026-11-28.md); the ledger rows must match
the YAML terms hash, and while a row is not approved every download and --local ingestion is refused. The exclude globs are
checked with data_engine.download._excluded (the matcher of extraction and of the --local drop check) on member names that
follow the record descriptions. Built 2026-12-01 (build:pelvic_uro): the three approved groups' member lists were reviewed
(manual_reviewed true; the adapters' tests check the real member names). UT-EndoMRI is not built here: its review flag is
left to the branch that builds it (the user approved its row on registry-v1 on 2026-12-01)."""
from functools import lru_cache

import pytest
import yaml

from data_engine.download import _excluded
from data_engine.fetchers import load_config
from data_engine.guard import ComplianceError
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_entries, load_ledger, terms_hash
from data_engine.registry.validate import validate_entry

ENTRIES = {"microsegnet_prostate": "microsegnet", "pfus1_pelvic_floor": "pfus1",
           "cystoscopy_videos_lesions": "cystoscopy_videos", "ut_endomri_pelvic_organs": "ut_endomri"}
ZENODO = {   # record -> {file: (bytes, md5)}, Zenodo record JSON cached 2026-11-27 (scratchpad screener/meta/zen_<record>.json)
    "10475293": {"Micro_Ultrasound_Prostate_Segmentation_Dataset.zip": (3570972743, "263379f4ba5a9e4d8496c763b801f82e")},
    "10800787": {"pfus1.zip": (5807333230, "99163be25298f061d31e91ea345aeaf8")},
    "19002839": {"clinical_info.xlsx": (10808, "4cf6191ba7a5941bea16eb219403248a"),
                 "annotations.xml": (9692174, "4b4ed6d7a9c77115f602450e245efa8b"),
                 "videos.zip": (4258824771, "bfb4ee76275c9ff4117d426fb7d3f4f2")},
    "15750762": {"SiteScannerInfo.csv": (2217, "f1792bede9b583aa6a12c1faeb95bfec"),
                 "UT-EndoMRI.zip": (7975894471, "7ace6e1b08efa10d0a1967073b0ba41c")},
}
RECORD = {"microsegnet_prostate": "10475293", "pfus1_pelvic_floor": "10800787", "cystoscopy_videos_lesions": "19002839",
          "ut_endomri_pelvic_organs": "15750762"}
OS_METADATA = ["__MACOSX/data/._P000", "data/.DS_Store", ".DS_Store", "data/Thumbs.db"]


@lru_cache(maxsize=1)
def _state() -> tuple[dict, dict, dict]:
    return load_ledger(), load_entries(), load_config()


def _entry(ds_id: str) -> dict:
    return yaml.safe_load((DATASETS / f"{ds_id}.yaml").read_text())


def _excl(group: str) -> list[str]:
    return ((_state()[2].get(group) or {}).get("extract") or {})["exclude"]


# ---- registry ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("ds_id", sorted(ENTRIES))
def test_entries_validate_with_their_own_download_group(ds_id):
    e = _entry(ds_id)
    assert validate_entry(e, ds_id) == []
    assert e["id"] == ds_id and e["source"]["download_group"] == ENTRIES[ds_id]
    assert e["source"]["url"] == f"https://zenodo.org/records/{RECORD[ds_id]}"
    assert "test" not in e["split"]["use"] and e["license"]["generator"] is None


@pytest.mark.parametrize("ds_id", sorted(ENTRIES))
def test_download_refs_are_the_cached_zenodo_files(ds_id):
    refs = _entry(ds_id)["source"]["download"]
    files = ZENODO[RECORD[ds_id]]
    assert sorted(r["filename"] for r in refs) == sorted(files)
    for r in refs:
        assert r["method"] == "manual"
        assert r["ref"] == f"https://zenodo.org/records/{RECORD[ds_id]}/files/{r['filename']}?download=1"
        assert (r["bytes"], r["md5"]) == files[r["filename"]]


def test_licences_and_tiers():
    lic = {d: _entry(d)["license"] for d in ENTRIES}
    for d in ("microsegnet_prostate", "pfus1_pelvic_floor"):
        assert lic[d]["terms"].startswith("CC BY 4.0") and lic[d]["tier"] == "A" and lic[d]["commercial_ok"] is True
        assert lic[d]["url"] == "https://creativecommons.org/licenses/by/4.0/"
    c = lic["cystoscopy_videos_lesions"]
    assert c["terms"].startswith("CC BY-SA 4.0") and c["url"] == "https://creativecommons.org/licenses/by-sa/4.0/"
    u = lic["ut_endomri_pelvic_organs"]       # custom user agreement on top of CC BY 4.0: parked, stricter reading recorded
    assert u["tier"] == "B" and u["commercial_ok"] is False and "non-commercial scientific research" in u["terms"]
    assert u["needs_human"].startswith("PARKED") and _entry("ut_endomri_pelvic_organs")["mmbu_source_risk"] == "nc_hidden_only"


def test_small_video_set_has_no_holdout_and_others_use_the_default():
    assert _entry("cystoscopy_videos_lesions")["adapter_args"]["holdout_frac"] == 0
    for d in ("microsegnet_prostate", "pfus1_pelvic_floor"):
        assert _entry(d)["adapter_args"]["holdout_frac"] == 0.08


# ---- ledger -----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("ds_id", sorted(ENTRIES))
def test_ledger_rows_match_the_yaml_and_gate_downloads(ds_id):
    ledger, entries, _ = _state()
    row = ledger[ds_id]
    assert row["terms_hash"] == terms_hash(entries[ds_id])
    assert row["status"] in ("pending", "approved", "rejected")
    if row["status"] == "approved":
        assert row["approved_by"] and row["approved_date"]
        assert_dataset_approved(ds_id, ledger, entries)
    else:                                     # unstamped: placement and --local refuse it
        with pytest.raises(ComplianceError, match="human must approve"):
            assert_dataset_approved(ds_id, ledger, entries)


# ---- fetch_config: list-first, and the guards on realistic member names --------------------------------------------------
@pytest.mark.parametrize("ds_id", sorted(ENTRIES))
def test_groups_are_list_first_and_accept_their_own_drop_files(ds_id):
    group = ENTRIES[ds_id]
    xcfg = _state()[2][group]["extract"]
    # true only after the --local member list was reviewed (2026-12-01 for the three built groups); UT-EndoMRI's flag belongs
    # to the branch that reviews its member list
    if group != "ut_endomri":
        assert xcfg["manual_reviewed"] is True
    else:
        assert isinstance(xcfg["manual_reviewed"], bool)
    for n in OS_METADATA:
        assert _excluded(n, xcfg["exclude"]), (group, n)
    for name in ZENODO[RECORD[ds_id]]:        # a dropped file matching an exclude glob would stop the group unread
        assert not _excluded(name, xcfg["exclude"]), (group, name)


R = "Micro_Ultrasound_Prostate_Segmentation_Dataset"


def test_microsegnet_writes_train_scans_and_expert_masks_only():
    excl = _excl("microsegnet")
    for n in (f"{R}/train/micro_ultrasound_scans/microUS_train_01.nii.gz",
              f"{R}/train/expert_annotations/expert_annotations_train_01.nii.gz", f"{R}/train/micro_ultrasound_scans/"):
        assert not _excluded(n, excl), n
    for n in (f"{R}/test/micro_ultrasound_scans/microUS_test_01.nii.gz", f"{R}/test/expert_annotations/expert_test_01.nii.gz",
              f"{R}/test/clinician_annotations/c_01.nii.gz", f"{R}/test/master_student_annotations/m_01.nii.gz",
              f"{R}/test/medical_student_annotations/s_01.nii.gz", f"{R}/test/", "test/microUS_test_01.nii.gz",
              f"{R}/train/non_expert_annotations/non_expert_annotations_train_01.nii.gz"):
        assert _excluded(n, excl), n


def test_pfus1_and_cystoscopy_guards_keep_the_documented_members():
    for n in ("data/P000/frame_000.png", "data/P109/frame_244.json", "pfus1/data/P013/frame_003.png"):
        assert not _excluded(n, _excl("pfus1")), n
    for n in ("data/P001/test/frame_000.png", "validation/P002/frame_001.png", "data/val/P003/frame_002.json"):
        assert _excluded(n, _excl("pfus1")), n
    for n in ("videos/1.mp4", "videos/case_12/video_02.avi", "videos.zip"):
        assert not _excluded(n, _excl("cystoscopy_videos")), n


def test_ut_endomri_never_writes_the_raovseg_development_subjects():
    excl = _excl("ut_endomri")
    for s in range(38):                       # D2-000 ... D2-037 under either reading of the record / article split
        assert _excluded(f"UT-EndoMRI/D2_TCPW/D2-{s:03d}/D2-{s:03d}_T2FS.nii.gz", excl), s
    for n in ("UT-EndoMRI/D1_MHS/D1-000/D1-000_T1FS.nii.gz", "UT-EndoMRI/D1_MHS/D1-000/D1-000_ut_r1.nii.gz",
              "UT-EndoMRI/D2_TCPW/D2-038/D2-038_T2FS.nii.gz", "UT-EndoMRI/D2_TCPW/D2-081/D2-081_ov.nii.gz"):
        assert not _excluded(n, excl), n
