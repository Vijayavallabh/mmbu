# Manual downloads, round 3 (registry batch 5b, Zenodo), 2026-11-28

zenodo.org still blocks the server (HTTP 403), so these need a person.
- **Approval:** they are the batch-5b entries the user approved with the batch-5 checklist "defaults" (items 5 and 6).
  Each still gets a registry YAML and a stamped ledger row before anything is extracted. Downloading early is fine: the
  server checks byte counts and md5 at ingestion and never extracts test or validation members.
- **Facts:** file names, sizes and md5 come from Zenodo record JSON cached on 2026-11-27 before the block. Licences come
  from DataCite, read live on 2026-11-28 (sweep workflow wf_6f06bc20-c00).
- **Pre-cutoff:** every record was public before the MMBU cutoff (2026-06-04), so each is a possible MMBU source.

**How to hand files over:** keep the file names and do not unzip.
- scp into `/home/prachh/work/mmbu/raw/<folder>/_downloads/`; the folders exist.
- Or upload to `jvv7/mmbu-user`, but only once it is private.

## Needed first: the archive for the fpdb_test reference set (user approval 2026-11-28)

| Dataset | Record | File, exactly | Bytes | md5 | Folder |
|---|---|---|---|---|---|
| FETAL_PLANES_DB (already registered as `fetal_planes_db_plane` / `fetal_planes_db_brain_plane`; its raw was released after caching) | https://zenodo.org/records/3904280 | `FETAL_PLANES_ZENODO.zip` | about 2.09 GB | 2a5fcc2cefb789bcc0f6c1f73e0ea43f | `fetal_planes_db` |

The server reads only the 5,271 official test images (CSV `Train ` = `0 `) into a reference-only folder, hashes them, and
deletes them and the archive again. This unlocks FOCUS and the fetal head biometry set below.

## Tier 1: download first (about 5.8 GB)

| Dataset (batch-5 rank) | Record | File(s), exactly | Bytes | md5 | Folder |
|---|---|---|---|---|---|
| Moccia NBI laryngeal tissue patches (35) | https://zenodo.org/records/1003200 | `laryngeal dataset.tar` | 8,809,472 | aae9d2ed69a37138268d31763b723d70 | `moccia_nbi` |
| NasalSeg sinonasal CT (48) | https://zenodo.org/records/13893419 | `NasalSeg.zip` | 224,005,800 | ba83df47974d907798542101fa43ac7d | `nasalseg` |
| Fehling glottis and left/right vocal folds, **version 1.1** (27) | https://zenodo.org/records/7395763 (not 3603185, whose images are corrupted) | the record's dataset zip (name not readable from here; v1.0's was `version_1-0.zip`, 804 MB) | about 0.8 GB | check on arrival | `fehling_glottis` |
| African maternal-fetal ultrasound planes (79) | https://zenodo.org/records/7540448 | `Zenodo_dataset.tar.xz` | 42,845,356 | 8777c3430bfb0b9be5fa80927c2a2675 | `african_fetal_planes` |
| FOCUS fetal four-chamber heart (66), built only after the fpdb_test decision below | https://zenodo.org/records/14597550 | `FOCUS-dataset.zip` | 61,152,682 | 6dbe819b119b58765e71b83a2d3c871f | `focus_fetal_heart` |
| Fetal planes and organs (53) | https://zenodo.org/records/14093338 | all 20 zips (8 `*_segmentare.zip`, 9 `*_YOLO*` zips, `transcerebelos.zip`, `transventricular.zip`, `translamic.zip`) | about 1.10 GB | in the record | `fetal_planes_organs` |
| MicroSegNet prostate micro-ultrasound (44) | https://zenodo.org/records/10475293 | `Micro_Ultrasound_Prostate_Segmentation_Dataset.zip` (holds train/ and test/; only train/ is extracted) | 3,570,972,743 | 263379f4ba5a9e4d8496c763b801f82e | `microsegnet` |

## Tier 2: if time allows (about 34 GB)

| Dataset (rank) | Record | File(s), exactly | Bytes | md5 | Folder |
|---|---|---|---|---|---|
| BAGLS-VF vocal-fold masks (61) | https://zenodo.org/records/19593658 | `BAGLS-VF_train.zip` only (never `BAGLS-VF_test.zip`) | 2,702,706,454 | b685a57ec0c00a50f44f9466c93a92bb | `bagls_vf` |
| EVISAN multi-sperm detection (26) | https://zenodo.org/records/4303768 | `EVISAN – a dataset for multi-sperm detection and tracking algorithm development.zip` | 1,049,395,685 | 3be567ec9d67f7a5ee97aee78b414a1e | `evisan` |
| Fetal head biometry (43), built only after the fpdb_test decision | https://zenodo.org/records/8265464 | `Trans-thalamic.zip`, `Trans-cerebellum.zip`, `Trans-ventricular.zip`, `Diverse Fetal Head Images.zip`, `Readme.txt`; skip the four `-orginal-size` zips | 1,415,556,725 in total | 769b750a..., f7332caa..., bfae5f04..., 235b2eea... | `fetal_head_biometry` |
| Cystoscopy videos with bladder cancer (49) | https://zenodo.org/records/19002839 | `videos.zip`, `annotations.xml`, `clinical_info.xlsx` | 4,268,527,753 in total | bfb4ee76..., 4b4ed6d7..., 4cf6191b... | `cystoscopy_videos` |
| UT-EndoMRI endometriosis MRI (50) | https://zenodo.org/records/15750762 | `UT-EndoMRI.zip`, `SiteScannerInfo.csv` | 7,975,896,688 in total | 7ace6e1b..., f1792bed... | `ut_endomri` |
| PFUS1 pelvic floor ultrasound (54) | https://zenodo.org/records/10800787 | `pfus1.zip` | 5,807,333,230 | 99163be25298f061d31e91ea345aeaf8 | `pfus1` |
| PlaTiF tibial plateau fractures (63) | https://zenodo.org/records/18007397 | `Patient Data_Part 1.zip` ... `Part 5.zip` and `Tibial Plateau Fracture Metadata.xlsx`; Parts 1-2 plus the xlsx (2.5 GB) if short of time | 6,045,594,824 in total | in the record | `platif` |
| HCAT cochlear hair cells (84) | https://zenodo.org/records/10476880 | `hcat_data_v0.3.2.zip` | 4,625,698,744 | ee9d7475d4bda5ee9fd38260fc4963df | `hcat` |
| IBSU-1432 and NBI-InfFrames laryngoscopy frames (96) | https://zenodo.org/records/7929648 and https://zenodo.org/records/1162784 | `IBSU-1432.zip`, `FRAMES.zip` | 356,189,816 + 171,473,464 | cc38ee3f..., c624858e... | `nbi_inframes_ibsu` |

## Skip for now (about 100 GB, low value per GB)
ACOUSLIC-AI (38 GB), inner-ear CT (23 GB), HuBMAP+HPA HtHB (12 GB), crossMoDA 2022 Tilburg, PENGWIN 2024, nasopharyngeal
carcinoma MRI, BiCervi, BAGLS-RT, intrapartum ultrasound video, and the bony-labyrinth CT. INTELKAMAT stays an MSV-OOD
evaluation set.

## Open decision
**fpdb_test reference set.** FOCUS (rank 66) and the fetal head biometry set (rank 43) re-annotate FETAL_PLANES_DB images
from both of its partitions under new file names. To use them, FETAL_PLANES_DB's 5,271 official test images would be
hashed as a reference set (as for IDRiD and the Chile ear set) and matching images dropped. That is a
`docs/compliance.md` section 4 addition and needs the user's approval.

## Checks at registration
- Fehling may share recordings with BAGLS (LMU Munich contributes to both): hash-compare against the BAGLS training
  frames first.
- The intrapartum video set must be deduplicated against JNU-IFM and PSFHS (same group).
