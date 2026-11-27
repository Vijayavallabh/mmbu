"""Registry batch 5 audit fixes (2026-11-27): the exclude / never_open guards are checked on realistic member names with
data_engine.download._excluded (the matcher that extraction and the --local drop check use), plus the routes and label
variants the audit changed. Registry and fetch_config only; no data is read."""
import yaml

from data_engine.download import _excluded, _extract_cfg
from data_engine.registry.ledger import DATASETS

OS_METADATA = {"__MACOSX", "*/.DS_Store", ".DS_Store"}


def _entry(ds_id: str) -> dict:
    return yaml.safe_load((DATASETS / f"{ds_id}.yaml").read_text())


# ---- VISEM-Tracking: bare numeric video ids (authors' code, simulamet-host/visem-tracking @ ca06e950) ------------------
VISEM_TRAIN = [11, 12, 13, 14, 15, 19, 21, 22, 23, 24, 29, 30, 35, 36, 38, 47]
VISEM_VAL = [52, 54, 60, 82]
VISEM_ROOTS = ["VISEM_Tracking_Train_v4/Train", "VISEM-Tracking/VISEM_Tracking_Train_v4/Train", "Train", ""]
# frame numbers whose digits contain a validation id but belong to a training video
TRICKY_FRAMES = [52, 54, 60, 82, 152, 520, 540, 600, 820, 1552, 5254, 6082, 8260]


def _video_members(v, root: str, frames=(0, 1499)) -> list[str]:
    d = f"{root}/{v}" if root else f"{v}"
    names = [f"{d}/", f"{d}/{v}.mp4", f"{d}/{v}.txt"]
    for n in frames:
        names += [f"{d}/images/{v}_frame_{n}.jpg", f"{d}/labels/{v}_frame_{n}.txt",
                  f"{d}/labels_ftid/{v}_frame_{n}_with_ftid.txt"]
    return names


def test_visem_train_and_validation_ids_follow_the_authors_split():
    e = _entry("visem_tracking")
    assert e["adapter_args"]["train_videos"] == VISEM_TRAIN
    assert not set(VISEM_TRAIN) & set(VISEM_VAL) and len(VISEM_TRAIN) + len(VISEM_VAL) == 20
    assert all(str(v) in e["split"]["official"]["val"] for v in VISEM_VAL)
    # null until the contact sheet confirmed phase contrast (set 2026-11-27 with the adapter, from the fetched frames)
    assert e["metadata"]["submodality"] == "phase contrast" and "contact sheet" in e["metadata"]["submodality_note"]


def test_visem_validation_members_are_never_written_or_opened():
    excl = _extract_cfg("visem_tracking")["exclude"]
    for v in VISEM_VAL:
        names = [n for root in VISEM_ROOTS for n in _video_members(v, root)]
        names += [f"{v}_0_30.mp4", f"{v}_30_60.mp4", f"VISEM_Tracking_Train_v4/clips/{v}_60_90.mp4",   # 30-second clips
                  f"videos_30s/{v}.mp4", f"{v}.mp4", f"flat/{v}_frame_7.jpg",                       # first-30-s clip, loose frame
                  f"VISEM-Tracking/video_{v}/frame_0.jpg", "VISEM_Tracking_Train_v4/Unlabelled_clips/11_0_30.mp4"]
        for name in names:
            assert _excluded(name, excl), name


def test_visem_training_members_pass_the_guard():
    excl = _extract_cfg("visem_tracking")["exclude"]
    for v in VISEM_TRAIN:
        for root in VISEM_ROOTS:
            for name in _video_members(v, root, frames=list(range(0, 130)) + TRICKY_FRAMES):
                assert not _excluded(name, excl), name
        assert not _excluded(f"VISEM_Tracking_Train_v4/clips/{v}_0_30.mp4", excl)
    for name in ("VISEM_tracking.zip", "VISEM_Tracking_Train_v4/participant_related_data_Train.csv",
                 "VISEM_Tracking_Train_v4/videos_related_data_Train.csv"):
        assert not _excluded(name, excl), name


def test_visem_never_open_repeats_the_exclude():
    excl = _extract_cfg("visem_tracking")["exclude"]
    assert _entry("visem_tracking")["adapter_args"]["never_open"] == [g for g in excl if g not in OS_METADATA]


# ---- SegSperm and FASSD: case-sensitive validation guards -----------------------------------------------------------
def test_segsperm_and_fassd_guard_every_validation_spelling():
    for group, top in (("segsperm", "SegSperm"),
                       ("fassd", "Fetal Abdominal Structures Segmentation Dataset Using Ultrasonic Images")):
        excl = _extract_cfg(group)["exclude"]
        for name in (f"{top}/Val/0001.png", "Val/0001.png", f"{top}/VAL/0001.png", f"{top}/VALIDATION/0001.png",
                     f"{top}/val/0001.png", f"{top}/validation/0001.png", f"{top}/test/0001.png", f"{top}/Test/0001.png"):
            assert _excluded(name, excl), (group, name)
        for name in (f"{top}/train/0001.png", f"{top}/images/P001_01.png", f"{top}/annotations/P001_01.npy"):
            assert not _excluded(name, excl), (group, name)
    seg = _extract_cfg("segsperm")["exclude"]
    assert not _excluded("SegSperm.zip", seg)                       # the dropped archive itself must pass the loose-file check
    for name in ("SegSperm/GT2/0001_head.png", "SegSperm/train/GT3_0001_tail.png"):
        assert not _excluded(name, seg), name                       # names needed to find the validation images
    e = _entry("segsperm_parts")
    assert e["adapter_args"]["never_open"] == [g for g in seg if g not in OS_METADATA]
    assert e["source"]["download"][0]["bytes"] == 28704325
    assert "GT2" in e["split"]["official"]["val"] and "never trained on" in e["split"]["official"]["val"]


# ---- KPIs 2024: held-out case ids in both spellings, no WSI ---------------------------------------------------------
KPIS_HELD_OUT = ["12-173", "12-174", "11-359", "11-361", "18-575", "18-577", "12-299", "12-300", "12-301", "11-362",
                 "11-363", "11-364", "18-578", "18-579", "18-580"]
KPIS_TRAIN = ["12-116", "12-117", "12-169", "12-170", "12-171", "11-356", "11-357", "11-358", "11-367", "11-370",
              "08-368_01", "08-373_02", "08-471_03", "08-472_01", "08-474_02"]


def test_kpis_held_out_cases_are_excluded_in_both_spellings():
    excl = _extract_cfg("kpis2024")["exclude"]
    for case in KPIS_HELD_OUT + ["normal_M1", "normal_M2", "normal_M1574", "normal_M1580", "normal_M1581"]:
        for c in {case, case.replace("-", "_")}:
            for name in (f"56Nx/{c}/img/{c}_patch_0001.jpg", f"DN/{c}/mask/{c}_patch_0001_mask.jpg", f"{c}_patch_0001.jpg"):
                assert _excluded(name, excl), name
    for name in ("Task2_WSI_level/56Nx/12-116_wsi.tiff", "12-116_wsi.tiff", "Task2_WSI_level/DN/11-356_mask.tiff",
                 "Validation_Data_Task1_patch_level.zip", "Test_Data_Task1_patch_level.zip"):
        assert _excluded(name, excl), name


def test_kpis_training_patches_and_archive_pass():
    excl = _extract_cfg("kpis2024")["exclude"]
    assert not _excluded("Training_Data_Task1_patch_level.zip", excl)
    for case in KPIS_TRAIN + ["normal_F1", "normal_F2", "normal_F3", "normal_F4", "normal_F1576"]:
        for c in {case, case.replace("-", "_")}:
            for name in (f"NEP25/{c}/img/{c}_patch_0001.jpg", f"NEP25/{c}/mask/{c}_patch_0001_mask.jpg"):
                assert not _excluded(name, excl), name
    for ds in ("kpis2024_glomeruli", "kpis2024_mouse_model"):
        e = _entry(ds)
        assert "Task2_WSI_level" in e["adapter_args"]["never_open"]
        wsi = [r for r in e["source"]["download"] if r["ref"] == "syn60281598"]
        assert wsi and wsi[0]["alternative"] is True and "NEVER downloaded" in wsi[0]["note"]


# ---- BAGLS: one route, training.zip only ----------------------------------------------------------------------------
def test_bagls_is_a_manual_training_zip_drop_only():
    e = _entry("bagls_glottis")
    refs = e["source"]["download"]
    assert [(r["method"], r["filename"]) for r in refs] == [("manual", "training.zip")]
    assert e["source"]["url"] == "https://zenodo.org/records/3762320"
    excl = _extract_cfg("bagls")["exclude"]
    for name in ("training.zip", "training/0.png", "training/0_seg.png", "training/0.meta"):
        assert not _excluded(name, excl), name
    for name in ("test.zip", "raw.zip", "videos.zip", "test/0.png", "raw/1.mp4", "videos/2.mp4", "test/test/0.png"):
        assert _excluded(name, excl), name


# ---- label variants: no member name of a grouped class is an accepted answer ----------------------------------------
def test_grouped_classes_accept_no_member_names():
    def variants(ds_id, native):
        lab = next(lab for lab in _entry(ds_id)["labels"] if lab["native"] == native)
        return {s.lower() for s in (lab.get("renderings") or []) + (lab.get("synonyms") or [])}
    assert not variants("cystods_subclass", "BenignRare") & {"malakoplakia", "melanosis"}
    assert not variants("cystods_subclass", "PreMalignant") & {"punlmp", "upump",
                                                               "urothelial neoplasm of low malignant potential"}
    assert "reactive urothelial changes" not in variants("cystods_subclass", "BenignNOS")
    assert "bladder cancer" not in variants("cystods_class", "Malignant")
    assert not variants("annocerv_features", "Atypical vessels and punctations") & {"punctation", "atypical vessels"}
    assert "oblique view" not in variants("open_kidney_us_view", "Other")


def test_pre_cutoff_open_repository_sets_are_possible_sources():
    for ds in ("kidney_us_stone", "uti_urine_microscopy"):
        assert _entry(ds)["mmbu_source_risk"] == "possible_source", ds
