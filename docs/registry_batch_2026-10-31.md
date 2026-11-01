# Registry batch for licence approval (2026-10-31)

41 new pending ledger rows from registry batch 3 (47 candidates researched from primary sources; 21 rejected by the
agents for unclear licences or chain of title, mostly Kaggle re-packagings; 3 already registered). Every written entry
was independently re-verified against primary sources (verdicts: all "fixed", i.e. minor corrections applied).
All entries train only on official TRAINING splits (organizer clarification 2026-10-19); every download goes through
the ledger gate; every image is hash-deduplicated against all reference sets.

## Recommended: approve
| Entries | Dataset | Tier / licence | Notes |
|---|---|---|---|
| isic2017_task1_3 | ISIC 2017 (dermoscopy) | A, CC0 | |
| cric_cervix_cells | CRIC cervical cells | A, CC BY 4.0 | |
| bmcells49_cell_type | BM-Cells49 (49 bone-marrow cell classes) | A, CC BY 4.0 | |
| camelyon17_tumor | CAMELYON17 (lymph-node metastases) | A, CC0 | ~297 GB of WSIs: staged later / range reads; GigaDB training-only label file |
| bonemarrowwsi_cell_type, bonemarrowwsi_leukemia_type | BoneMarrowWSI pediatric leukemia | A, CC BY 4.0 | IDC bucket (publisher's host) needs a new `idc` fetcher; official split from the preprint's Suppl. Table 3 |
| ct_kidney_islam2022 | CT kidney normal/cyst/tumour/stone | A, CC BY 4.0 (set by the first author) | no patient ids: slice-run groups, no MSV-ID items |
| tiger_tissue, tiger_lymphocytes, tiger_tumor_bulk | TIGER (breast TILs) | B, CC BY-NC 4.0 | |
| isic2020_malignancy, isic2020_diagnosis | ISIC 2020 (SIIM-ISIC) | B, CC BY-NC | |
| uls23_bone_lesion, uls23_pancreas_lesion, uls23_deeplesion3d_lesion | ULS23 universal lesion segmentation | B, CC BY-NC-SA 4.0 | |
| imagetaad | ImageTAAD (aortic dissection CTA) | B, NC | |
| multibypass140_phase / _step / _adverse_event | MultiBypass140 (bypass surgery video) | B, CC BY-NC-SA 4.0 | |
| glenda_endometriosis | GLENDA (laparoscopy) | B, CC BY-NC 4.0 | |
| cbs_colocalization | Colocalization Benchmark Source | B, CC BY-NC-SA | a Micro-Bench source: deduplicated against uBench |
| sics155_phase | SICS-155 (cataract surgery phases) | B, CC BY-NC 4.0 | open Zenodo record (the challenge's Google Form is not used) |
| surgicalactions160 | SurgicalActions160 | B, CC BY-NC-SA 4.0 + research-only clause | same originator/clause as the approved lapgyn4 entries; approval = acceptance of the page's terms checkbox |
| word_organs | WORD (16 abdominal organs, CT) | B (research-only reading of GPL-3.0 + "academic research" statement) | member-wise range fetch so no test bytes are transferred (needs pyzipper) |
| topcow_cta_vessels, topcow_mra_vessels | TopCoW (Circle of Willis) | B (terms of use: open use, commercial use needs permission) | approval = acceptance of the terms; NC use only |

## Recommended: hold
| Entries | Reason |
|---|---|
| ocelot_cell_* / ocelot_tissue_* (12) | Lunit's terms (CC BY-NC 4.0 plus indemnity of Lunit, Korean law / Seoul court, binding the user's employer). Only someone authorized to bind the team's employer may accept them. |

## Recommended: reject
| Entries | Reason |
|---|---|
| bcn20000 | Same 12,413 images and labels as the BCN part of the approved isic2019 entry (duplicate). |
| luna16_lungs | Algorithm-generated lung masks (not human labels; MMBU criterion iii), re-packaged LIDC scans already registered, 66 GB. |
| biomeditech_rpe | Small and benchmark-heavy (120 GMAI-MMBench cases and 345 OmniMedVQA images among 1,862 tiles; field-level dedup would remove about half): same basis as the section 4 GMAI-heavy drops. |

## Download-route changes for already-approved entries (re-approval needed: the refs are part of terms_hash)
| Entries | Current blocker | Proposed route | Licence on route |
|---|---|---|---|
| aml_cytomorphology_lmu | TCIA Aspera package only | TCIA PathDB over HTTPS (TCIA's own portal; converted, probably lossy copies of the same 18,365 images) | CC BY 3.0 (unchanged) |
| osteosarcoma_tumor_assessment | TCIA Aspera | TCIA PathDB over HTTPS (1,144 tiles, 0.29 GB) | CC BY 3.0 (unchanged) |
| catch_tumor_subtype, catch_tissue | 522 GB Aspera package | NCI IDC public bucket (DICOM-WSI; one pyramid level, e.g. level 1 = 29.7 GB for train/val) | CC BY 4.0 (unchanged) |

Note: TCIA Faspex packages (Bone-Marrow MLL, RHUH-GBM, UCSF-PDGM, UPENN-GBM, BraTS 2021) need no re-approval: their
approved refs are fetched as-is with IBM's aspera-cli (data_engine.fetchers.aspera_fetch, verified 2026-10-25).
