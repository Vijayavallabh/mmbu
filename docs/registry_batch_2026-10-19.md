# Registry batch for licence approval (2026-10-19)

Fifty-two new pending ledger rows from the registry-expansion workflows (32 candidates researched from primary sources, each
entry independently re-verified by a second agent). Not included: the two held Duke FGT rows. Rejected by the agents
(tier C, nothing written): LNDb (CC BY-NC-ND), Knee OA severity (Mendeley CC BY over third-party images), and three
other candidates with no-derivatives terms or an unclear chain of title.

All entries are training entries. Every download still goes through the ledger gate, official test material is excluded
before any read, and every image is hash-deduplicated against all reference sets.

## Recommended: approve (tier A, verified)
| Entries | Dataset | Notes |
|---|---|---|
| amd_sd | AMD-SD (wet-AMD OCT lesions) | CC0 |
| bcss | BCSS (breast tissue regions, TCGA) | CC0 / CC BY. **Condition:** the adapter excludes the BCSS test-site patients (OL, LL, E2, EW, GM, S3) from every TCGA-derived entry (see below). The gdrive fetcher must not download the test files. |
| brecahad_nuclei, brecahad_tubule | BreCaHAD | CC BY 4.0 |
| deepdrid_* (6) | DeepDRiD (DR grade + quality) | CC BY-SA 4.0. Official test images and labels ship in the zip; now excluded via fetch_config (`*Online-Challenge*`). |
| ebhiseg | EBHI-Seg (colorectal histology, 6 classes) | CC BY 4.0. 33 near-uniform adenocarcinoma masks are reviewed at adapter time. |
| gchtid | GCHTID (gastric cancer tissue, 8 classes) | CC BY 4.0 |
| hcc_tace_seg | HCC-TACE-Seg (liver CT) | CC BY 4.0; the portal-vein segment is reviewed on the contact sheet |
| huncrc_patch | HunCRC (colorectal screening, 10 classes) | CC BY 4.0 |
| migs_goniotomy_anatomy / _instrument / _phase | MIGS surgical navigation | CC BY 4.0 |
| nucls | NuCLS (13 nucleus classes, TCGA) | CC0. **Condition:** exclude BCSS test-site patients, because NuCLS fields of view are tiles of BCSS ROIs. |
| olives_* (8) | OLIVES (OCT biomarkers / diagnosis) | CC BY 4.0. Overlap note: Kermany OCT owner check. |
| osteosarcoma_tumor_assessment | Osteosarcoma-Tumor-Assessment | CC BY 3.0 |
| pediatric_ct_seg | Pediatric-CT-SEG (29 organs) | CC BY 4.0 per TCIA (metadata conflict noted) |
| prostate_aec_anatomy | Prostate-Anatomical-Edge-Cases | CC BY 4.0 |
| puma_nuclei, puma_tissue, puma_specimen_type | PUMA melanoma | CC0 (Version 5) |
| rhuh_gbm_timepoint, rhuh_gbm_tumor_subregion | RHUH-GBM (MRI) | CC BY 4.0 |
| spine_mets_ct_lesion_type, spine_mets_ct_vertebrae | Spine-Mets-CT-SEG | CC BY 4.0 |

## Recommended: approve (tier B, non-commercial; same basis as the 121 NC entries already approved)
| Entries | Dataset | Notes |
|---|---|---|
| autopet_fdg_diagnosis, autopet_fdg_lesions | FDG-PET-CT-Lesions (autoPET) | NC reading of the defaced version |
| hntsmrg2024_gtv | HNTS-MRG 2024 (head & neck MRI) | CC BY-NC 4.0 |
| monusac2020_breast / _kidney / _lung / _prostate | MoNuSAC 2020 | CC BY-NC-SA 4.0 |
| nsclc_radiomics_histology, nsclc_radiomics_structures | NSCLC-Radiomics | CC BY-NC 3.0 |
| ribfrac_fracture, ribfrac_fracture_type | RibFrac | CC BY-NC 4.0 |
| riva_pap_smear_cells | RIVA Pap smear | NC reading (licence statements conflict) |
| tcga_ut | TCGA-UT (32 cancer types) | CC BY-NC-SA 4.0. **Condition:** exclude the BCSS/NuCLS test-site patients; COAD/READ stay two classes |

## Recommended: hold or reject
| Entries | Reason |
|---|---|
| ctorg | Licence conflict: the LiTS part (131 of the CT volumes) is CC BY-NC-ND 4.0 on the challenge page. Recommend **reject**, or keep it pending until the LiTS terms are clarified. |
| catch_tumor_subtype, catch_tissue | The authors' COCO converter writes a CC BY-NC-ND 2.0 licence block, while TCIA says CC BY 4.0 for the same file. Recommend **approve via the CATCH.sqlite.zip route** (CC BY 4.0, same polygons, no COCO licence block), or hold. |

## Cross-dataset condition (TCGA)
BCSS, NuCLS and TCGA-UT share TCGA patients:
- NuCLS fields of view are tiles of BCSS ROIs.
- TCGA-UT patches cover 110 of the 151 BCSS patients.

Whole-image hashing cannot catch overlapping crops, so the three adapters exclude, at patient level, every TCGA patient in
an official test split of any of them (BCSS test sites; the union of the TCGA-UT internal and external test sets). They use
one holdout namespace, "tcga".
