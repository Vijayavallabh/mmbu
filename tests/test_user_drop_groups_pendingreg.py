"""User-drop registrations of 2026-11-28 (workflow label pendingreg): EndoVis 2018 Robotic Scene Segmentation
(endovis2018_rss), EndoVis 2017 Kidney Boundary Detection (endovis2017_kbd) and 5K+ CT Images on Fractured Limbs
(fractured_limbs_ct_bones), plus the list-first fetch groups of the already approved user-drop entries hanseg_ct,
endovis2017_ris_*, sun_colonoscopy_* and lc25000_*.

Registry, ledger and fetch_config only; no data file is read. The exclude globs are checked with
data_engine.download._excluded (the matcher of extraction and of the --local drop check) on member names that are real
where a public listing exists (the KiBo-Net repository tree at dd85d535, whose labels are the official KBD TEST labels; the
public sample tree of the fractured-limb set at 6f5d5cd6) and otherwise realistic but unverified (the gated EndoVis
releases): those guards are reviewed again on the real --local member list before manual_reviewed is set."""
from functools import lru_cache
from pathlib import Path

import pytest
import yaml

from data_engine.download import _excluded
from data_engine.fetchers import load_config
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_entries, load_ledger, terms_hash
from data_engine.registry.validate import validate_entry

RAW = Path("/home/prachh/work/mmbu/raw")
NEW = {"endovis2018_rss": "endovis2018_rss", "endovis2017_kbd": "endovis2017_kbd",
       "fractured_limbs_ct_bones": "fractured_limbs_ct"}
EXISTING = {"hanseg_ct": "hanseg", "endovis2017_ris_binary": "endovis2017_ris", "endovis2017_ris_parts": "endovis2017_ris",
            "endovis2017_ris_types": "endovis2017_ris", "sun_colonoscopy_polyp": "sun_colonoscopy",
            "sun_colonoscopy_pathology": "sun_colonoscopy", "sun_colonoscopy_shape": "sun_colonoscopy",
            "sun_colonoscopy_location": "sun_colonoscopy", "lc25000_lung": "lc25000", "lc25000_colon": "lc25000"}
GROUPS = sorted(set(NEW.values()) | set(EXISTING.values()))
STAMP_NOTE = ("approved in Claude Code session on user instruction (2026-11-28: 'All the mails requesting permission were "
              "approved by them. So proceed with them'; the data owner's written permission is recorded in "
              "license.permission)")
OS_METADATA = ["__MACOSX/seq_1/._frame000.png", "seq_1/.DS_Store", ".DS_Store"]


@lru_cache(maxsize=1)
def _state() -> tuple[dict, dict, dict]:
    """(ledger, registry entries, fetch_config), parsed once: assert_dataset_approved would reparse every YAML per call."""
    return load_ledger(), load_entries(), load_config()


def _entry(ds_id: str) -> dict:
    return yaml.safe_load((DATASETS / f"{ds_id}.yaml").read_text())


def _extract_cfg(group: str) -> dict:
    """fetch_config <group>.extract, as data_engine.download._extract_cfg reads it."""
    return (_state()[2].get(group) or {}).get("extract") or {}


def _approved(ds_id: str) -> None:
    ledger, entries, _ = _state()
    assert_dataset_approved(ds_id, ledger, entries)


def _excl(group: str) -> list[str]:
    return _extract_cfg(group)["exclude"]


def _keeps(group: str, names) -> None:
    excl = _excl(group)
    for n in names:
        assert not _excluded(n, excl), f"{group}: training member {n!r} would be skipped"


def _skips(group: str, names) -> None:
    excl = _excl(group)
    for n in names:
        assert _excluded(n, excl), f"{group}: {n!r} would be written"


# ---- registry and ledger ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("ds_id", sorted(NEW))
def test_new_entries_validate_and_carry_permission(ds_id):
    e = _entry(ds_id)
    assert validate_entry(e, ds_id) == []
    assert e["source"]["download_group"] == NEW[ds_id]
    lic = e["license"]
    assert lic["tier"] == "C" and lic["permission"] and "2026-11-28" in lic["permission"]
    assert "CC BY-NC-SA 4.0" in lic["permission"] and "no redistribution" in lic["permission"]
    assert "test" not in e["split"]["use"]
    # user drops: every ref is a human method, so the server never fetches these data itself
    assert all(r["method"] in ("grand-challenge", "manual") for r in e["source"]["download"])


@pytest.mark.parametrize("ds_id", sorted(NEW))
def test_new_ledger_rows_are_stamped(ds_id):
    row = _state()[0][ds_id]
    assert (row["status"], row["approved_by"], row["approved_date"]) == ("approved", "Vijayavallabh", "2026-11-28")
    # the coordinator's route-change re-stamp (2026-11-28: organizers' private MEGA links registered as a manual ref)
    # appends its own note to the original stamp, and later decisions (e.g. the user's 2026-12-01 ratification) append theirs
    assert row["notes"] == STAMP_NOTE or row["notes"].startswith(STAMP_NOTE + " | ")
    assert row["terms_hash"] == terms_hash(_entry(ds_id))
    _approved(ds_id)


@pytest.mark.parametrize("ds_id", sorted(EXISTING))
def test_existing_user_drop_entries_stay_approved_and_grouped(ds_id):
    assert _entry(ds_id)["source"]["download_group"] == EXISTING[ds_id]
    _approved(ds_id)                        # the fetch groups live outside the registry: no terms hash changed


def test_kbd_public_labels_are_test_labels_and_never_a_ref():
    e = _entry("endovis2017_kbd")
    assert not any("github" in str(r.get("ref", "")).lower() for r in e["source"]["download"])
    assert "frame100-frame149" in e["split"]["official"]["test"]
    a = e["adapter_args"]                  # built 2026-11-30: label value 255 = the boundary (endovis2017_kbd adapter)
    assert a["boundary_value"] == 255 and a["boundary_label"] == "kidney boundary"
    assert [lab["native"] for lab in e["labels"]] == ["kidney boundary"]


def test_fracture_bones_follow_the_release_folders():
    e = _entry("fractured_limbs_ct_bones")
    natives = [lab["native"] for lab in e["labels"]]
    assert natives == ["Femur", "Tibia", "Febula", "Patella", "Clavicle", "Humerus", "Scapula"]
    assert e["adapter_args"]["bones"] == {"knee": natives[:4], "shoulder": natives[4:]}
    assert set(e["metadata"]["per_class_overrides"]) == set(natives)
    assert e["split"]["official"] == "none" and e["split"]["group_key"] == "patient_id"


# ---- fetch groups: list-first ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("group", GROUPS)
def test_groups_are_list_first_with_split_guards(group):
    cfg = _extract_cfg(group)
    assert isinstance(cfg.get("manual_reviewed"), bool)       # present: the http route defers to --local
    for name in ("test/x.png", "Test_Data/x.png", "TEST/x.png", "val/x.png", "a/val/x.png", "Validation/x.png",
                 "a/VAL/x.png"):
        assert _excluded(name, cfg["exclude"]), (group, name)
    for name in OS_METADATA:
        assert _excluded(name, cfg["exclude"]), (group, name)


# ---- EndoVis 2018 RSS (gated release; names unverified) --------------------------------------------------------------------
RSS_ROOTS = ["", "miccai_challenge_2018_release_1/", "train/", "EndoVis2018/training_data/"]


def test_rss_training_members_pass():
    names = []
    for root in RSS_ROOTS:
        for s in (1, 5, 10, 16):
            d = f"{root}seq_{s}"
            names += [f"{d}/labels.json", f"{d}/camera_calibration.txt"]
            names += [f"{d}/{sub}/frame{n:03d}.png" for sub in ("left_frames", "labels") for n in (0, 9, 99, 100, 140, 148)]
    _keeps("endovis2018_rss", names)


def test_rss_test_material_and_right_frames_are_skipped():
    names = [f"{root}seq_{s}/{sub}/frame{n:03d}.png" for root in RSS_ROOTS for s in (1, 4) for sub in ("left_frames", "labels")
             for n in (149, 150, 199, 200, 249)]                     # only a 250-frame test sequence has these numbers
    names += [f"{root}seq_{s}/left_frames/frame000.png" for root in ("miccai_challenge_2018_test_data/", "test/", "Test/")
              for s in (1, 4)]
    names += [f"{root}seq_3/right_frames/frame{n:03d}.png" for root in RSS_ROOTS for n in (0, 148)]
    names += ["miccai_challenge_2018_test_data.zip", "test_set.zip"]
    _skips("endovis2018_rss", names)


# ---- EndoVis 2017 KBD ------------------------------------------------------------------------------------------------------
def _kibonet_test_labels() -> list[str]:
    """The 3,000 label files of github.com/ghattab/kidney-edge-detection @ dd85d5351b3a53006f825a5000926e8863521c4b (tree
    read 2026-11-28): sequences 1-15 frames 100-149 and sequences 16-20 frames 0-149, under labels/<seq>/ground_truth/
    and processed_labels/<seq>/, i.e. exactly the official test set (15 x 50 + 5 x 150 frames)."""
    out = []
    for n in range(1, 21):
        frames = range(100, 150) if n <= 15 else range(150)
        out += [f"labels/kidney_dataset_{n}/ground_truth/frame{f:03d}.png" for f in frames]
        out += [f"processed_labels/kidney_dataset_{n}/frame{f:03d}.png" for f in frames]
    assert len(out) == 3000
    return out


def test_kbd_every_public_test_label_is_skipped():
    labels = _kibonet_test_labels()
    prefixes = ["", "kidney-edge-detection-master/", "kidney-edge-detection-dd85d5351b3a53006f825a5000926e8863521c4b/"]
    _skips("endovis2017_kbd", [p + n for p in prefixes for n in labels])
    _skips("endovis2017_kbd", ["kidney-edge-detection-master.zip", "kidney-edge-detection-master/README.md",
                               "submissions/Ori3DSk-NoStrict1/frame100.png", "allsubmissions.7z.001",
                               "network_weights/network_weights.7z.001"])


def test_kbd_test_frames_right_frames_and_test_names_are_skipped():
    names = [f"kidney_dataset_{n}/{sub}/frame{f:03d}.png" for n in (1, 7, 15) for sub in ("left_frames", "ground_truth")
             for f in (100, 125, 149)]                               # the 50-frame continuation of a training sequence
    names += [f"kidney_dataset_{n}/left_frames/frame{f:03d}.png" for n in (16, 18, 19, 20) for f in (0, 99, 149)]
    names += ["kidney_dataset_3/right_frames/frame000.png", "test/kidney_dataset_1/left_frames/frame000.png",
              "Test_Data/kidney_dataset_16/left_frames/frame000.png", "kidney_dataset_16.zip", "kidney_dataset_20",
              "dataset_17/left_frames/frame000.png", "EndoVis2017/dataset_19-left/frame000.png"]
    _skips("endovis2017_kbd", names)


def test_kbd_training_members_pass():
    names = []
    for root in ("", "train/", "kidney_boundary_training/", "kidney_dataset_2017_training/", "EndoVis_dataset_2017/"):
        for n in (1, 2, 10, 11, 12, 13, 14, 15):
            d = f"{root}kidney_dataset_{n}"
            names += [f"{d}/camera_calibration.txt"]
            names += [f"{d}/{sub}/frame{f:03d}.png" for sub in ("left_frames", "ground_truth") for f in (0, 16, 20, 50, 99)]
    _keeps("endovis2017_kbd", names)


# ---- 5K+ CT Images on Fractured Limbs (public sample tree @ 6f5d5cd6) ------------------------------------------------------
CT = "fractured-limbs-dataset/"
CT_KEEP = [
    "Annotation/LowerLimb/KneeLeft/Case1/BinaryMask/Febula/63-knee-Febula.bmp",
    "Annotation/LowerLimb/KneeLeft/Case1/BinaryMask/Femur/10-knee-Femur.bmp",
    "Annotation/LowerLimb/KneeLeft/Case1/BinaryMask/Tibia/54-knee-Tibia.bmp",
    "Annotation/LowerLimb/KneeLeft/Case1/BinaryMask/Whole/10-knee-Whole.bmp",
    "Annotation/LowerLimb/KneeLeft/Case2/BinaryMask/Patella/30-knee-Patella.bmp",
    "Annotation/LowerLimb/KneeRight/Case6/BinaryMask/Febula/179-knee-Febula.bmp",
    "Annotation/UpperLimb/ShoulderLeft/Case17/BinaryMask/Clavicle/40-shoulder-Clavicle.bmp",
    "Annotation/UpperLimb/ShoulderLeft/Case17/BinaryMask/Humerus/70-shoulder-Humerus.bmp",
    "Annotation/UpperLimb/ShoulderRight/Case18/BinaryMask/Scapula/50-shoulder-Scapula.bmp",
    "Annotation/UpperLimb/ShoulderRight/Case18/BinaryMask/Clavicle/40-shoulder-Clavicle.png",   # the article's png copies
    "Original-DICOM/LowerLimb/KneeLeft/Case1/1.dcm",
    "Original-DICOM/LowerLimb/KneeRight/Case7/2.dcm",
    "Original-DICOM/UpperLimb/ShoulderLeft/Case17/1.dcm",
    "Original-DICOM/UpperLimb/ShoulderRight/Case19/2.dcm",
]
CT_SKIP = [
    "Annotation/LowerLimb/KneeLeft/Case1/ColorAnnotations/1-knee-whole-color.bmp",
    "Annotation/LowerLimb/KneeLeft/Case1/Superimposed/1-knee-whole-Superimposed.bmp",
    "Annotation/UpperLimb/ShoulderLeft/Case17/colorAnnotations/1-shoulder-whole-color.bmp",
    "Annotation/UpperLimb/ShoulderLeft/Case17/superimposed/10-shoulder-whole-Superimposed.bmp",
    "Annotation/LowerLimb/KneeRight/Case8/SuperImposed/20-knee-whole-Superimposed.png",       # the article's spelling
    "Annotation/LowerLimb/KneeRight/Case8/BinaryMask/Femur/20-knee-Femur.eps",
]


def test_fracture_set_members():
    for root in (CT, "", "OneDrive_1_2026-11-28/" + CT):
        _keeps("fractured_limbs_ct", [root + n for n in CT_KEEP])
        _skips("fractured_limbs_ct", [root + n for n in CT_SKIP])


# ---- HaN-Seg, EndoVis 2017 RIS, SUN, LC25000 --------------------------------------------------------------------------------
def test_hanseg_cases_and_every_registry_organ_pass():
    organs = _entry("hanseg_ct")["adapter_args"]["mask_values"].values()
    names = [f"HaN-Seg/set_1/case_{c:02d}/case_{c:02d}_{kind}" for c in (1, 17, 42)
             for kind in ["IMG_CT.nrrd", "IMG_MR_T1.nrrd"] + [f"OAR_{o}.seg.nrrd" for o in organs]]
    _keeps("hanseg", names + ["HaN-Seg/set_1/OAR_data.csv", "HaN-Seg/set_1/patient_data.csv"])


RIS_FOLDERS = ["Left_Bipolar_Forceps_labels", "Right_Prograsp_Forceps_labels", "Large_Needle_Driver_labels",
               "Vessel_Sealer_labels", "Grasping_Retractor_labels", "Monopolar_Curved_Scissors_labels", "Other_labels"]


def test_ris_training_members_pass():
    names = []
    for root in ("", "train/", "instrument_1_4_training/"):
        for s in (1, 4, 5, 8):
            d = f"{root}instrument_dataset_{s}"
            names += [f"{d}/left_frames/frame{f:03d}.png" for f in (0, 100, 199, 224)]
            names += [f"{d}/ground_truth/{g}/frame{f:03d}.png" for g in RIS_FOLDERS for f in (0, 224)]
    _keeps("endovis2017_ris", names + ["mappings.json", "instrument_dataset_1/parts_mapping.json"])


def test_ris_test_material_and_right_frames_are_skipped():
    names = [f"instrument_dataset_{s}/left_frames/frame{f:03d}.png" for s in (1, 8) for f in (225, 230, 250, 299)]
    names += [f"instrument_dataset_{s}/left_frames/frame{f:03d}.png" for s in (9, 10) for f in (0, 150, 299)]
    names += ["instrument_dataset_2/right_frames/frame000.png", "instrument_1_4_testing.zip",
              "instrument_9_10_testing/instrument_dataset_9/left_frames/frame000.png"]
    _skips("endovis2017_ris", names)


def test_sun_frames_pass_and_sun_seg_test_clips_are_skipped():
    _keeps("sun_colonoscopy", ["sundatabase_positive_part1/case1/image/case1_1-1.jpg", "SUN-Positive/case100/x.txt",
                               "SUN-Negative/negative_video1/frame_00001.jpg", "SUN-SEG/TrainDataset/Frame/case1_1/x.jpg"])
    _skips("sun_colonoscopy", ["SUN-SEG/TestEasyDataset/Seen/Frame/case2_3/x.jpg", "SUN-SEG/TestHardDataset/Unseen/x.jpg"])


def test_lc25000_class_folders_pass():
    sets = {"colon_image_sets": ("colon_aca", "colon_n"), "lung_image_sets": ("lung_aca", "lung_scc", "lung_n")}
    _keeps("lc25000", [f"lung_colon_image_set/{s}/{c}/{c.replace('_', '')}1.jpeg" for s, cs in sets.items() for c in cs])


# ---- drop folders (this server only) -----------------------------------------------------------------------------------------
@pytest.mark.skipif(not RAW.is_dir(), reason="raw staging area of the shared server not present")
@pytest.mark.parametrize("group", GROUPS)
def test_drop_folders_exist(group):
    # a group whose raw was released after its caches were verified (data_engine.compact --release-raw) keeps only its
    # logs and the RAW_RELEASED marker
    assert (RAW / group / "_downloads").is_dir() or (RAW / group / "RAW_RELEASED").is_file()
