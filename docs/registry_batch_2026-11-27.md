# Registry batch 4 (2026-11-27): for approval

*Drafted by Claude (the assistant) on 2026-11-26 from the outputs of the registration, verification, review and probe agents. Nothing in this document is approved until you answer the checklist in section 6 and fill the ledger approval columns.*

## 1. Summary

- **Registered:** 35 new registry YAMLs, in five modality batches. Each one was checked by a second agent that re-read the licence page and the split source.
- **Pending in the ledger:** 34 new rows in `docs/license_ledger.csv`, all `status=pending` with empty approval columns. 20 are tier A and 14 are tier B (NC, `nc_hidden_only`). Only these 34 rows were added; the diff is 34 added lines and 0 changed lines.
- **Rejected at verification:** 1 YAML deleted, `bbbc003_mouse_embryo`. The verifier judged its licence line unclear, so tier C (section 3).
- **Considered and not registered:** 34 candidates (section 3).
- **Checks:**
  - Registry validator on the 34 files: 0 errors. The full registry has 1 error, the long-standing `gmai_vl_5_5m_audit` exclusion, which is there by design.
  - Registry QA: 16 warnings, all expected code-to-name or acronym renames (CADICA 7, Chaoyang 4, MS3SEG 2, CATARACTS 1, CholecT50 1, DRAC 1).
  - Registry and ledger tests: 14 passed. Full test suite: 1278 passed, 15 skipped (torch or raw data absent), in 3 min.
  - `tools/check_forbidden.py`: 0 findings.
- **Nothing was downloaded, registered, requested or accepted.** Every licence fact comes from a licence page, a repository API, a README or a paper.
- **Blocked and approved-but-untrained review:** 66 entries reviewed (section 4).
  - 3 can be unblocked by an internal decision alone: LLD-MMRI x2, and NLM malaria cells.
  - 2 approved entries need only engineering: C-NMC 2019 and EMPIAR-11464.
  - 8 approved entries need engineering or a Zenodo download from another network: ULS23 x3, autoPET x2 and the three IDRiD entries (the IDRiD ones need an IEEE login).
  - Most of the rest need one e-mail or login.
- **Rotation probe:** rotating or flipping CT and MRI test items costs the 0.8B model 17.9 points (CI 13.4 to 22.4). This supports adding rotation and flip augmentation to CT and MRI training renders (section 5).

**Timing.** MMBU_PLAN keeps data ingestion open until Dec 1, followed by the v3 delta-SFT (Dec 1-5). Anything that waits on a login, form or e-mail reply is at risk of missing it. That is why the checklist separates entries that need only ledger approval from entries that need an outward step.

**Zenodo.** Zenodo refuses this node ("unusual traffic", HTTP 403). One manual download session from another network would serve 9 new entries (ARCADE x2, DRAC x3, HC18, FedBCa, CCM-Seg, LYSTO) plus the approved ULS23 x3. A retry later may also work.

## 2. New pending entries

Rows are sorted by priority, then modality. In the Licence column, A or B is the tier. Every entry trains on the official training split only. `build_shards` enforces this: records with `official_split=val` are excluded and test records are never read. Entries without an official split use a group holdout (the group is named in the Split column).

### 2.1 High priority (13)

| Entry | Modality | What it adds | Licence (decisive quote, URL) | Split used | Route | Human steps | Size | Est. train records | MMBU-source evidence |
|---|---|---|---|---|---|---|---|---|---|
| `fumpe` | CT (CT pulmonary angiography) | Pulmonary embolism mask and box (1 class) | A, CC BY 4.0. figshare API licence field "CC BY 4.0" on all 36 articles of collection 4107803 (api.figshare.com/v2/articles/6265721) | No official split; 35 patients, group = patient | figshare, 36 files, no login, md5s in YAML | Approve row | 1.90 GB | ~500-2,000 slices | Possible source of the MMBU v2 Fig. 8 spiral-CT PE mask example (inferred) |
| `arcade_syntax` | X-ray (coronary angiography) | 25 SYNTAX coronary segments, masks and boxes | A, CC0. Descriptor: "All related project data are freely available under a CC0 license." (doi:10.1038/s41597-023-02871-z); Zenodo licence id "cc-zero" | Official 1,000 / 200 / 300; train only | Zenodo arcade.zip (shared). Test folders are inside the zip, so an `extract.exclude */test/*` rule is needed | Approve row; Zenodo download from another network; add fetch_config exclude; decide submodality "fluoroscopy" vs null | 0.45 GB (shared) | ~1,000 frames, ~5,500 segments | Weak (Fig. 2 angiogram thumbnail); fills unsourced Fluoroscopy |
| `deepfluoro_hip_anatomy` | X-ray (fluoroscopy, cadaver) | 6 pelvis and femur structures, masks and boxes | B, CC BY-NC 4.0. README: "The datasets are provided under a CC BY-NC 4.0 license (Attribution and Noncommercial)." (github.com/rg2/DeepFluoroLabeling-IPCAI2020); DataCite cc-by-nc-4.0 | No fixed split; group = specimen (6) | JHU Dataverse, 2x zip only | Approve (NC); open doi.org/10.7281/T1/IFSXNV in a browser to confirm the Terms tab and URL (the host returns 403 to this node) | 0.66 GB | 366 images | Fills unsourced Fluoroscopy (~870 MMBU items) |
| `emidec_structures` | MRI (LGE cardiac) | LV cavity, myocardium, infarct, no-reflow masks | B, CC BY-NC-SA 4.0. "All the datasets are free of charge under CC BY-NC-SA 4.0 license." (emidec.com/dataset) | Official train 100 / test 50; train only (test is a separate download) | emidec.com behind a personal login | A team member makes an EMIDEC account with a real identity, accepts the terms, and downloads the training archive only (never the "test set" button); approve (NC-SA) | small | ~640 slices | "Emidec" in the Fig. 1 word cloud; in GMAI-MMBench Table 4 |
| `hvsmr2_whole_heart` | MRI (3D cardiac, congenital) | LV, RV, LA, RA, aorta, PA, SVC, IVC (8 classes) | A, CC BY 4.0. figshare licence "CC BY 4.0" (api.figshare.com/v2/articles/25226366) | No official split ("at their discretion"); HVSMR2016 test cases skipped; group = patient | figshare cropped.zip, no login | Approve; confirm the HVSMR2016-test skip (default yes) | 0.46 GB | ~800 slices | HVSMR 2016 is in GMAI-MMBench Table 4 |
| `ms3seg_brain_wmh` | MRI (brain FLAIR/T1/T2) | Ventricles, normal WMH, abnormal WMH (MS lesions) | A, CC BY 4.0. "released under a Creative Commons Attribution 4.0 International (CC-BY-4.0) license" (doi:10.1038/s41597-026-07184-5) | No official split; group = patient | figshare RARs, no login (RAR is supported via libarchive) | Approve row | 0.60 GB | ~3,300 slices | None; new MS/WMH classes |
| `umd_uterine_myoma` | MRI (sagittal T2 pelvis) | Uterine wall, cavity, myoma, nabothian cyst | A, CC BY 4.0. figshare licence "CC BY 4.0" (api.figshare.com/v2/articles/23541312) | No official split; 300 patients, group = patient | figshare UMD.zip, no login | Approve row | 4.76 GB | ~2,500 slices | None; new gynaecological MRI label space |
| `drac2022_lesions` | Optical imaging (UW-OCTA) | IRMA, nonperfusion, neovascularisation masks | A, CC BY 4.0. Zenodo record 10280359 licence "cc-by-4.0"; the GC Rules have no data restriction | Official 109 train / 65 test; train only | Zenodo zip with test images inside; exclude rule needed | Approve; Zenodo from another network; confirm the test-folder exclude on the real member list | 0.17 GB | ~250-300 grounded items | Inferred OCTA box source (Fig. 8 row 4); no OCTA entry yet |
| `drac2022_dr_grading` | Optical imaging (UW-OCTA) | Non-DR / NPDR / PDR | A, CC BY 4.0 (same record) | Official 611 / 386; train only | Zenodo, exclude test folder | As drac2022_lesions | 0.98 GB | ~560 images | Same inferred OCTA source |
| `czii_cryoet_particles` | Electron microscopy (cryo-ET) | 6 particle species (ferritin, ribosome, VLP, ...) | A, CC0. "anyone will be able to access it subject to a CC0 license" (cryoetdataportal.czscience.com/data-submission-policy) | Official 7 training tomograms (DS-10440); test tomograms are not in that dataset | Anonymous S3, training runs only | Approve row | 2.05 GB | 1,249 points, ~1-2k crops | Fills the unsourced Cryo-ET submodality |
| `ccm_seg_nerve_plexus` | Light microscopy (in vivo corneal confocal) | Corneal nerve fibre mask | A, CC BY 4.0. Zenodo 18779434 licence "cc-by-4.0" | No official split; group = participant (88) | Zenodo Dataset.zip | Approve; confirm the "Corneal Nerve" drop means the Padova BioImLab set only; Zenodo from another network | 0.07 GB | ~380 images | Fills the unsourced Confocal submodality |
| `edd2020` | Endoscopy (GI white light) | BE, suspicious, HGD, cancer, polyp boxes and masks | B (conditional). DataPort licence link CC BY-NC 4.0 (DataCite says CC BY, so the stricter reading applies). The DataPort page also says "Self-publication or any other sort of publication of results or data is not allowed and strictly forbidden" | Official 386 train / 43 test (test never released); train only | IEEE DataPort competition files (participant approval) | IEEE login and competition-participant approval; read EDD_readme.md before any use (if it limits use to the challenge, the entry becomes tier C) | 0.06 GB | ~350 frames, ~500-800 items | MMBU v2 Fig. 8 "Barrett's Esophagus" box example (medium) |
| `bowen_colposcopy` | Endoscopy (colposcopy) | Normal / abnormal cervix | A, CC BY 4.0. Mendeley API data_licence "CC BY 4.0" (data.mendeley.com/datasets/j5mhfhxrwj) | No official split; group = woman | Mendeley, one zip, no login | Approve; verify 2 vs 3 classes and 345 vs 332 participants on download | 0.12 GB | ~3,100 images | Fills the unsourced Colposcopy submodality (~90 items) |

### 2.2 Medium priority (16)

| Entry | Modality | What it adds | Licence (decisive quote, URL) | Split used | Route | Human steps | Size | Est. train records | MMBU-source evidence |
|---|---|---|---|---|---|---|---|---|---|
| `imagetbad` | CT (aortic CTA) | True lumen, false lumen, false-lumen thrombus | B, CC BY-NC 4.0. Kaggle licenseName "Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)" (kaggle.com/datasets/xiaoweixumedicalai/imagetbad, owner = corresponding author) | No official split (3-fold CV); group = case | Kaggle split ZIP, member-wise range fetch (imagetaad route) | Approve (NC); add fetch_config `imagetbad.kaggle.split_zip` | 13.4 GB | ~1,600 slices | "Imagetbad" token in the Fig. 1 word cloud |
| `arcade_stenosis` | X-ray (coronary angiography) | Stenosis mask and box | A, CC0 (same as arcade_syntax) | Official 1,000 / 200 / 300; train only | Same arcade.zip | Same as arcade_syntax | shared | ~1,000 frames | As arcade_syntax |
| `cadica_stenosis_grade` | X-ray (coronary angiography) | 7 stenosis-degree grades on boxed lesions | A, CC BY 4.0. Mendeley API data_licence "CC BY 4.0" (data.mendeley.com/datasets/p9bpx9ctcv) | No official split; group = patient (42) | Mendeley CADICA.zip, no login | Approve row | 3.08 GB | ~1,500 boxes | None; new ordinal label space |
| `vestibular_schwannoma_seg` | MRI (ceT1 / hrT2 brain) | Vestibular schwannoma, cochlea | A, CC BY 4.0. TCIA Data Access table: "... RTSTRUCT, RTPLAN \| DICOM \| Download (28.19gb) \| ... \| CC BY 4.0" | Authors' split_TCIA.csv 176 / 20 / 46 treated as official: train only; the 46 test patients are never fetched; the adapter must tag the 20 validation patients `official_split=val` | TCIA manifest filtered to MR+RTSTRUCT and non-test patients | Approve; confirm the authors' split counts as official (default yes) | ≤28 GB (less after filtering) | ~2,800 slices | None |
| `fedbca_muscle_invasion` | MRI (bladder T2) | NMIBC vs MIBC, tumour masks | A, CC BY 4.0. "the dataset is released under a CC-BY license" (doi:10.1038/s41597-024-03971-0); Zenodo "cc-by-4.0" | Paper says data were "segregated into training and testing sets", but the files are unseen. If a designation exists in the RAR, it is official (train only). Group = image stem | Zenodo FedBCa.rar | Approve; Zenodo from another network; list the RAR and spreadsheets before opening any image | 1.03 GB | ~1,400 slices | None |
| `drac2022_image_quality` | Optical imaging (UW-OCTA) | Poor / good / excellent quality | A, CC BY 4.0 (same record) | Official 665 / 438; train only | Zenodo, exclude test folder | As drac2022_lesions | 1.08 GB | ~610 images | Same inferred OCTA source |
| `hc18_fetal_head` | Ultrasound (prenatal B-mode) | Fetal head ellipse mask and box | A, CC BY 4.0. Zenodo 1327317 licence "cc-by-4.0" | Official 999 train / 335 test (test in separate files, not refs); group = examination | Zenodo training_set.zip | Approve; Zenodo from another network | 0.13 GB | ~920 images | None (common benchmark, possible_source) |
| `cataracts_tool` | Optical imaging (operating microscope) | 21 surgical tools | B (verifier changed it from A). Challenge Download page: "This dataset must not be used for commercial purposes." (cataracts.grand-challenge.org/Download/); DataPort says CC BY 4.0 | Official 25 train / 25 test; train only. CaDIS test videos excluded, CaDIS val held out | IEEE DataPort; Videos is probably one 117.8 GB zip | IEEE login; approve the CaDIS-overlap rule; check /home space for a transient 118 GB download | ~118 GB transient (shared) | ~5-8k frames | Fig. 1 word cloud (context only) |
| `cataracts_step` | Optical imaging (operating microscope) | 18 surgical steps + idle | B (same clause as cataracts_tool) | CATARACTS2020 25 / 5 / 20; train only. The claim that the 2020 train videos are the 2017 train videos is to be verified on download | Same DataPort items | As cataracts_tool; withdraw if ground_truth.zip lacks 2020 step labels | shared | ~4-7k frames | Fig. 1 word cloud (context only) |
| `chaoyang_colon` | Light microscopy (H&E colon) | Normal / serrated / adenocarcinoma / adenoma | B, research-only. "freely available to academic and non-academic entities for non-commercial purposes"; trained models may be distributed (github.com/bupt-ai-cz/HSA-NRL#license) | Official train 4,021 / test 2,139; train only; group = image | Dataset-page form | A team member submits the form stating the for-profit affiliation and NC research use; approve | ~1-3 GB | 4,021 patches | Fig. 1 word cloud |
| `lysto_lymphocyte_count` | Light microscopy (IHC CD3/CD8) | Lymphocyte count bins | B. Zenodo says CC BY 4.0, but the challenge site says "licensed under a Creative Commons Attribution-NonCommercial 4.0 International License" (lysto.grand-challenge.org), so NC applies | Official train 20,000 (43 slides) / test 12,000; train only | Zenodo training.h5 | Approve; Zenodo from another network; decide whether it joins the GMAI-heavy drop list (it is in GMAI-MMBench Table 4) | 5.37 GB | 20,000 patches | None |
| `segpc2021_plasma_cells` | Light microscopy (bone marrow smear) | Nucleus, cytoplasm instance masks | A, CC BY 4.0. IEEE DataPort licence "Creative Commons Attribution"; DataCite cc-by-4.0 | Official 298 / 200 / 277; train only | IEEE DataPort zip after free login | IEEE login (record any click-through); GMAI-MMBench drop-list decision | 4.49 GB | ~280 images | In GMAI-MMBench Table 4 |
| `bbbc030_cho_dic` | Light microscopy (DIC) | CHO cell outline | A, CC BY 3.0. "The BBBC030v1 image set are licensed under a Creative Commons Attribution 3.0 Unported License" (bbbc.broadinstitute.org/BBBC030) | No split; group = image | Direct HTTP | Approve row | 0.05 GB | ~55 images | Fills the unsourced DIC/contrast submodality |
| `monuseg_nuclei` | Light microscopy (H&E TCGA) | Nucleus mask, detection, count | B, CC BY-NC-SA 4.0. "The challenge data is released under the creative commons license ( CC BY-NC-SA 4.0 )." (monuseg.grand-challenge.org/Data/) | Official 30 train / 14 test; train only; group = TCGA patient | Official Google Drive training zip | Approve; decide whether the 14 test-patient barcodes join tcga_test_patients.json | ~0.05 GB | ~450 tiles | Fig. 1 word cloud |
| `corn_pro_ccm_cells` | Light microscopy (in vivo corneal confocal) | Langerhans cells, stromal cells, nerves | B (verifier changed it from A). CORN page: "These datasets are released for academic research use only." (imed.nimte.ac.cn/CORN.html); Zenodo field CC BY 4.0 | No split; group = image | Zenodo access request | Decide B vs C ("academic research use only" could be read as academic-institution-only); a team member sends the access request stating the affiliation and use | <1 GB | up to ~1,000 images | Candidate for the Confocal gap |
| `saras_mesad_real` | Endoscopy (robotic prostatectomy) | 21 surgeon actions (boxes) | B, CC BY-NC-SA 4.0. "This dataset is licensed by a CC BY-NC-SA 4.0 license." (saras-mesad.grand-challenge.org/dataset/) | Official train 23,366 / val 2,024 / test separate; train only; group = temporal block | Official Google Drive mesad-real.zip, no login | Approve; approve the temporal-block holdout; never register the ESAD 2020 release alongside it | 2.10 GB | ~23k frames | None (45k images in GMAI-VL-5.5M) |

### 2.3 Low priority (5)

| Entry | Modality | What it adds | Licence (decisive quote, URL) | Split used | Route | Human steps | Size | Est. train records | MMBU-source evidence |
|---|---|---|---|---|---|---|---|---|---|
| `imagechd_structures` | CT (paediatric cardiac) | LV, RV, LA, RA, myocardium, aorta, PA | B, CC BY-NC 4.0. Kaggle licenseName "Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)" (owner = corresponding author) | No official split; group = case | Kaggle split ZIP (imagetaad route) | Approve (NC); add fetch_config `imagechd.kaggle.split_zip` | 8.94 GB | ~1,760 slices | None |
| `camelyon16_tumor` | Light microscopy (WSI) | Tumour region masks and boxes | A, CC0. "CAMELYON16 data set is available under CC0." (camelyon-dataset.s3.amazonaws.com/CAMELYON16/license.txt) | Official 270 train / 129 test; train only; holdout shared with pcam | Anonymous S3 range reads | Approve; note it re-cuts slides pcam already trains on, so MSV-ID on it is optimistic | ~30 GB | ~6k patches + ~2k grounded | Fig. 1 word cloud |
| `cholect50_verb` | Endoscopy (laparoscopic cholecystectomy) | 9 action verbs | B, CC BY-NC-SA 4.0. "publicly released under the Creative Commons license CC BY-NC-SA 4.0" (github.com/CAMMA-public/cholect50) | 12 usable videos (10 train + 2 holdout), consistent with the Cholec80 policy | CAMMA request form (the form names CholecT45, which holds all 12 videos) | A team member fills in the form truthfully (NC research, for-profit affiliation, NC model, disclosure); approve the 12-video set | ~45 GB (shared) | ~10-15k frames | Fig. 1 word cloud (context only) |
| `cholect50_target` | Endoscopy (laparoscopic cholecystectomy) | 14 action targets | B (same) | Same 12 videos | Same form | Same as cholect50_verb | shared | ~10-15k frames | Same |
| `wound_collagen_shg_timepoint` | Fluorescence microscopy (SHG multiphoton) | Wound-healing day 0/3/7/10 | A, CC BY 4.0. Zenodo 22161880 licence "cc-by-4.0" | `role: msv_ood` (evaluation only; released after MMBU) | Zenodo zip, SHG members only | Decide: keep msv_ood (default) or switch to train | 1.07 GB | 0 train; 188 OOD images | Released after MMBU, so cannot be a source |

**Download budget:** about 280 GB if everything is fetched, mostly CATARACTS (one ~118 GB zip, transient), CholecT50 (~45 GB), CAMELYON16 (~30 GB) and VS-SEG (≤28 GB). /home has about 1.1 TB free against the 300 GB floor, so fetch in sequence and release raw after caching.

**Engineering follow-ups (not in my edit scope):**
- fetch_config entries: `arcade` test exclude, DRAC test exclude for all three zips, and Kaggle `split_zip` entries for ImageTBAD and ImageCHD.
- Custom adapters for every entry; all adapters are marked PROPOSED.
- In VS-SEG, the 20 validation patients must be tagged `official_split=val`.

## 3. Rejected and deferred candidates

| Candidate | Batch | Reason |
|---|---|---|
| `bbbc003_mouse_embryo` (YAML deleted) | microscopy | Tier C, unclear terms. The only licence sentence on bbbc.broadinstitute.org/BBBC003 grants CC BY-NC-SA 3.0 to "The Synthetic 1 images ... by Pekka Ruusuvuori". That sentence is copied verbatim from BBBC004 and names neither these images nor their owner. It is the closest match to the unidentified MMBU DIC mouse-embryo example, so it is worth one written query to the BBBC maintainers. A copy of the deleted YAML is in the session scratchpad: /home/prachh/work/tmp/claude-1004/-home-prachh-v-mmbu-claude-me/9ed99de2-1643-4b9e-9cce-dde8835a8dc7/scratchpad/batch4/bbbc003_mouse_embryo.yaml (temporary). |
| BrixIA COVID-19 CXR | CT/X-ray | Tier C: "YOU MAY NOT DISTRIBUTE, PUBLISH, OR REPRODUCE A COPY ..." and "must not ... create derivative works" (brixia.github.io) |
| BTXRD bone tumour X-ray | CT/X-ray | Centres 2 and 3 are Radiopaedia (CC BY-NC-SA third-party) and MedPix (unclear). Usable only as a centre-1 subset (2,938 images), which needs your decision |
| CQ500 head CT | CT/X-ray | The official host headctstudy.qure.ai does not resolve; only mirrors remain |
| CT-ICH (PhysioNet) | CT/X-ray | Restricted Health Data License, credentialed, so excluded |
| Prostate158 | MRI | Tier C: "personal, non-commercial research purposes only", no derivatives, no redistribution |
| WORC (lipoma, desmoid, liver MRI) | MRI | Tier C: "the data may not be redistributed". It would add 3 MRI label spaces if you rule NC adaptation without redistribution acceptable |
| ACL-PCL knee MRI (Mendeley) | MRI | Augmented Roboflow export with unknown provenance |
| KneeMRI and ACL Tear Slices | MRI | CC BY-NC-ND (no derivatives) |
| IXI | MRI | Deferred, not rejected: tier A (CC BY-SA 3.0) but its only labels are sequence names. IXI-HH MRA is a TopCoW test set |
| MSLesSeg, Muslim 2022 MS | MRI | Deferred: tier A, but single-class MS lesion, already covered by ms3seg |
| emidec_diagnosis | MRI | Deferred split-off of the same EMIDEC download |
| EchoNet-Pediatric | US/optical | Tier C: "personal, non-commercial research purposes only", no derivatives. A plausible MMBU source, so a written-permission request (reddyc@stanford.edu) is an option |
| DDTI thyroid | US/optical | Official host gone; no licence ever stated |
| G1020 glaucoma | US/optical | Official host 404; no licence; also an MMBU Fig. 1 contamination-prone set |
| RETOUCH | US/optical | "The data may not be used to train or develop other algorithms" |
| OCTAGON | US/optical | No licence; password by e-mail |
| EyePACS / Kaggle DR 2015 | US/optical | Competition-only rules |
| Early-pregnancy transvaginal US, anterior-segment cataract photos | US/optical | Discovery targets not identified |
| TIRF microtubule set | microscopy | Most likely Micro-Bench's own data, distributed only in denylisted uBench |
| CORN-1/2/3, CORN1500, CORN-Complex | microscopy | CORN-1 contains the dropped Padova "Corneal Nerve" images; all access-restricted |
| Wu 2023 cryo-ET mitochondria | microscopy | No public release outside uBench |
| CZII Kaggle copy | microscopy | Duplicate under competition rules; the CC0 portal copy is registered instead |
| Wound collagen Masson's trichrome part | microscopy | Deferred: group names unpublished |
| Mpox MSLD v2.0 | endoscopy/photo | Web-scraped images under "fair use" (third-party copyright) |
| SD-198 | endoscopy/photo | No licence; DermQuest third-party images |
| Freiburg corneal endothelium | endoscopy/photo | No licence file; "You may freely use these data for your research" does not cover a released model |
| CED, CLEAR-EC corneal endothelium | endoscopy/photo | Restricted or custom licence, and released after MMBU |
| Intel & MobileODT cervix | endoscopy/photo | Kaggle competition-only |
| INTELKAMAT colposcopy | endoscopy/photo | Released after MMBU; belongs on the MSV-OOD list |
| MESAD-Phantom | endoscopy/photo | Phantom anatomy |
| CholecT50 instrument / phase / triplets | endoscopy/photo | Duplicate cholec80_tool / cholec80_phase; triplets sparse |
| Confocal laser endomicroscopy | endoscopy/photo | No open labelled dataset found |

## 4. Review of blocked and approved-but-untrained entries

The "Exact human step" column lists only steps a person must take. All e-mails, forms, registrations and logins are human-only under MMBU_PLAN section 7 WS0. Your "disclosure is enough" decision of 2026-11-26 covers the CATCH and ImageTAAD incidents only; it does not change licence tiers.

### 4.1 Unblock or proceed without any outward step

| Entry | Modality | Blocker now | Recommended action | Exact human step |
|---|---|---|---|---|
| `lld_mmri_lesion_type`, `lld_mmri_phase` | MRI (liver) | Tier C because the README Agreement says "You agree not to further copy, publish, or distribute any part of the LLD-MMRI dataset, except for internal use at a single site". The stated licence is CC BY-NC 4.0 and there is no ND clause | Unblock: 15 MRI classes, 498 patients, download from HF with no login. Train 316 / val 78; the 104 test patients are never used | You rule, and record in the ledger and office_hours_log, that the clause covers copies of the data, not NC weights. Then re-tier both rows to B and approve. If needed, one manual browser download of the small official split files |
| `nlm_malaria_thin_cell_images` | Light microscopy | No licence file on cell_images.zip | Unblock as tier A. PeerJ (PMC5907772) shows NLM segmented these cells from its own archived Chittagong images, which the NLM Data License Agreement licenses "for any commercial or non-commercial purpose" | Licence approver records tier A in the ledger with that citation |
| `c_nmc_2019` | Light microscopy | Approved; the image package was skipped because there was no Aspera fetcher then | Fix and train: the Aspera fetcher now exists. Use the 3 training folds only (73 subjects, 10,661 cells), never the preliminary or final test folders | None |
| `uls23_bone_lesion`, `uls23_pancreas_lesion`, `uls23_deeplesion3d_lesion` | CT | Approved; Zenodo refuses this node | Fix and train: retry with backoff, or carry the files in by hand | If the block persists: download the 4 ULS23_Part1 files (~15.9 GB, open, no login) from zenodo.org/records/10035161 on another network into `/home/prachh/work/mmbu/raw/uls23/_downloads/` |
| `autopet_fdg_lesions`, `autopet_fdg_diagnosis` | CT (PET/CT) | Approved; no adapter or series list yet; ~207 GB positives plus negatives | Fix and train (largest engineering cost): DICOM SEG mapping, SUV, drop defaced head slices, patient batches under the raw cap | Optional: choose the number of negative studies (suggested 150-200) |
| `empiar_11464` | Electron microscopy | Approved; needs an MRC slice reader | Fix and train, but expect possibly zero yield after whole-case dedup (confirmed uBench source) | None |
| `kather2016_crc_textures` | Light microscopy | Cached, but whole-slide dedup drops all 9 slides. Compliance section 4 allows "drop the image" for 2D | Your decision: one uniform rule for all independent-2D-tile datasets (image-level drops) or keep excluded. Not a Kather-only exception | Decide the rule; no download needed |
| `bracs_roi_subtype`, `bracs_roi_lesion_type` (licence fix) | Light microscopy | The site now says "This work is licensed under a Creative Commons Attribution-NonCommercial 4.0 International License." (bracs.icar.cnr.it/background); the ledger says CC0 / A. The YAML lists split.use [train, val] | Re-tier to B, set use [train] (3,657 RoIs, 106 patients), then re-approve, because a changed terms_hash clears the approval | Approve the correction; then a team member registers at bracs.icar.cnr.it with a real identity (company affiliation allowed) and downloads only `Region of Interest Set/latest_version/train` plus the summary xlsx |
| `duke_breast_mri_breast_fgt_2d` | MRI (breast) | Fat-label meaning undocumented | Fix and train at low weight after inspecting the 23 MB SEG package | Approve an inspect-only download, then decide keep or drop the fat label |
| `hpa_scc2021` | Fluorescence | Kaggle competition rules | Keep blocked. Instead register a new tier-A entry from HPA's public image server (CC BY 4.0, "research and commercial purposes", proteinatlas.org/about/licence), using HPA's own location labels. This fills confocal fluorescence, the weakest modality (0.05/0.09) | Decide whether to register the HPA public-images entry |
| `bccd` | Light microscopy | MIT label on a repo that re-hosts unlicensed upstream images | Approver option: accept the MIT statement as tier A with a note, or keep blocked | Licence-approver decision only |

### 4.2 Unblock after one outward step

| Entry | Modality | Blocker now | Recommended action | Exact human step |
|---|---|---|---|---|
| `cellcognition_golgi`, `_h2b`, `_pcna`, `_tubulin` | Fluorescence (live HeLa) | No licence anywhere | Unblock after permission: 25 classes in the weakest modality, Micro-Bench source family (uBench dedup mandatory) | One e-mail to Daniel Gerlich (IMBA Vienna) covering training, derived items and NC weights, naming the exp090 PCNA set |
| `kvasir_capsule` | Endoscopy (capsule) | CC BY 4.0 LICENSE.md conflicts with the README: "The use of the dataset for purposes such as competitions and commercial purposes needs prior written permission." | Unblock after permission: 14 capsule classes, boxes for 10 | E-mail paalh@simula.no, steven@simula.no, michael@simula.no asking for permission to train MMBU models and release NC weights |
| `sun_colonoscopy_pathology`, `_shape`, `_polyp`, `_location` | Endoscopy (colonoscopy) | "It is prohibited to ... distribute ... in whole or in part"; access by e-mail | Unblock after permission: pathology (6) and Paris shape (5) are new classes | One request e-mail to hitoh@mori.m.is.nagoya-u.ac.jp, preferably from a university address, agreeing to the terms and asking explicitly about NC weight release |
| `gynsurg_instruments`, `gynsurg_anatomy`, `gynsurg_actions` | Endoscopy (gynaecologic laparoscopy) | Paper says "CC BY-NC-ND"; the page carries a CC BY-NC block copied from another dataset | Unblock if the authors confirm NC (not ND) or allow weights. Instruments (~21 classes) is the most valuable | One e-mail to Klaus Schoeffmann (ks@itec.aau.at), cc Heinrich Husslein: "CC BY-NC or BY-NC-ND, and may we train and release NC weights?" |
| `mnms_structures`, `mnms_pathology` | MRI (cardiac) | DUA clause 1: "Any non-academic research use need to be evaluated case by case by M&Ms organizers". Clauses 2 and 6 allow and encourage public weights | Unblock after organizer approval | A team member fills in the download form at ub.edu/mnms, declares the use and the for-profit affiliation, and asks for clause-1 approval |
| `fastmri_plus_knee` | MRI (knee) | NYU DUA: no transfer of "data files derived from the fastMRI Dataset"; internal research only | Unblock after written confirmation: 22 knee pathology box classes, the only knee-MRI route | An investigator with an institutional affiliation applies at fastmri.med.nyu.edu and asks fastmri@med.nyu.edu in writing whether public weights are allowed |
| `hanseg_ct` | CT (head and neck) | CC BY-NC-ND 4.0; the CT-ORG precedent applies | Unblock after permission: 30 organs at risk, ~20 new | One e-mail to gasper.podobnik@fe.uni-lj.si |
| `rsna2024_lumbar_spinal_canal`, `_neural_foraminal`, `_subarticular` | MRI (lumbar) | MIRA DRUA v2.0 clause 6: "You must not modify ... or create derivative works from a MIRA dataset"; commercial research is now allowed | Unblock after permission | One e-mail to informatics@rsna.org; then MIRA or Kaggle registration |
| `mmotu_otu2d`, `mmotu_ceus` | Ultrasound (ovarian) | No data licence; GitHub issue #8 unanswered for 6 months | Unblock after written terms | One e-mail to lyushuchang@buaa.edu.cn |
| `duke_breast_mri_breast_fgt_vessels_3d` | MRI (breast) | Official 70/15/15 subject lists unpublished | Unblock once the lists arrive | One e-mail to the Duke authors (Christopher O. Lew) for the split lists |
| `idrid_dr_grading`, `idrid_dme_grading`, `idrid_segmentation` | Optical imaging (fundus) | Approved; IEEE DataPort login wall | Unblock: an inferred MMBU source (DR grading with "PDR") | A team member signs in to IEEE DataPort (free account) and downloads "B. Disease Grading.zip" and "A. Segmentation.zip" (~760 MB) into `/home/prachh/work/mmbu/raw/idrid/_downloads/`. Stop if a paid subscription is asked |
| `lizard` | Light microscopy | Only live route is the CoNIC grand-challenge Data page, whose terms are unread | Unblock only if the terms have no challenge-only clause | A team member joins conic-challenge.grand-challenge.org and copies the Data-page licence text to you |
| `polypgen` | Endoscopy | "We do not allow new dataset creation or redistribution"; company usage form required | Low priority (1 class already covered) | Synapse account, company form forms.gle/6vjcZvh8BpJhUJ2i6, e-mail s.s.ali@leeds.ac.uk |
| `lc25000_colon`, `lc25000_lung` | Light microscopy | No licence | Low priority | One e-mail to Andrew A. Borkowski |
| `busi`, `tn3k_nodule`, `tn3k_diagnosis` | Ultrasound | No data licence from the owners | Low priority | One e-mail each to the BUSI and TN3K authors |

### 4.3 Keep blocked or reject

| Entry | Modality | Reason |
|---|---|---|
| `endovis2017_ris_binary`, `_parts`, `_types` | Endoscopy | Signed rules limit use to "the scope of the challenge"; company data owner; parts already covered by SAR-RARP50 |
| `mhist` | Light microscopy | "You must not ... create derivative works from the MHIST"; 2 classes |
| `blood_cell_images_mooney` | Light microscopy | Labels of unknown origin; redundant with PBC |
| `atlas_stroke_lesion` | MRI | Authorized user must be at "a member institution"; 1 class already from ISLES 2022 |
| `mrnet_abnormal`, `_acl_tear`, `_meniscal_tear` | MRI | No derivatives, personal NC only; AIMI sells company licences |
| `skm_tea_tissues`, `_pathology`, `_lesion_tissue` | MRI | LERA terms (no derivatives); 900 GB Redivis route |
| `oaizib_cm_tissues`, `oaizib_cm_kl_grade` | MRI | Third-party re-host of OAI images; NDA derived-data clause |
| `empiar_11759` | Electron microscopy | A dihedral hash hit drops the whole 3D case (compliance section 4). docs/mmbu_source_coverage.csv still says "trained" and is stale |
| `deeplesion_lesion_type` | CT | Labels exist only in the official val and test splits |
| `cholec80_cvs_critical_view` | Endoscopy | 74 positives, essentially from one video |
| `wcebleedgen` | Endoscopy | Reject: contains YouTube and Gastrolab frames the CC BY grant cannot cover. For capsule bleeding labels, register Red Lesion Endoscopy (CC BY-SA, rdm.inesctec.pt/dataset/nis-2018-003) instead |

## 5. Rotation probe and what it implies for training renders

**Setup.**
- Model: Track 3 0.8B KD v6 export.
- Items: 1,169 MSV items from CT and MRI (845 MRI, 324 CT, 26 datasets). Items mentioning laterality were removed first (776 items, about 40%), because flipping them changes the correct answer.
- Transform: each item was shown once as is and once under one of the 7 non-identity rotations or flips, with boxes and overlays transformed exactly.
- Scoring: official parser and settings.
- Script: `eval/rotation_probe.py`. Report: `/home/prachh/work/mmbu/eval/c0_rotation/report.json`.

**Result.**
- **Overall:** accuracy fell from 0.671 to 0.492, a change of -0.179. The paired-bootstrap 95% CI is [-0.224, -0.134] by patient/case cluster.
- **Per item:** 261 items went from right to wrong and 52 from wrong to right. Run-to-run noise is negligible (re-running the originals left accuracy unchanged).
- **CT:** -0.296. **MRI:** -0.134.
- **Detection:** -0.294 (CT detection -0.390). Of the 131 detection items lost, only 9 put the box at the untransformed position, so the losses are genuine failures of localisation or recognition, not position memorisation.
- **Classification:** -0.115 to -0.189.
- **By transform:** 180-degree rotation -0.252, transpose / anti-transpose -0.189, 90/270-degree rotation -0.168, flips -0.140. Every CI excludes 0.
- **Largest drops:** msd_task09_spleen 1.00 to 0.37, flare22 -0.48, amos22_mri -0.47. figshare_brain_tumor_cheng drops -0.09; it is the dataset with transposed lookalikes in MMBU.

**Implication.** This is a worst case: every item was transformed, and only the 0.8B model was probed. But the volumetric-slicing research found rotated CT slices and transposed brain MRI in MMBU, and CT and MRI are our weakest public-dev modalities. If only 10-20% of hidden CT/MRI items are off-orientation, the expected gain is about 2-4 points on those modalities.

**Recommendation (proposal C4):** add rotation and flip augmentation to about 20% of CT and MRI training renders, under these rules:
- Use only records with no laterality in labels, options or metadata.
- Apply the same transform to image, mask, overlay and boxes, reusing the tested box mapping in `eval/rotation_probe.py`.
- Keep 80% of renders canonical.

**Gate for the retrained checkpoint:** original-orientation accuracy on this probe must not drop by more than about 1 point, and the transformed gap must shrink substantially. The dihedral reference hashes, approved 2026-11-26, must be in place before the augmented build.

**Worth doing next:** the same probe on the 2B and 4B checkpoints, and on ultrasound and X-ray.

## 6. Decision checklist (one reply is enough)

Reply with item numbers. "Defaults" means accept every default shown in brackets.

1. **New entries, no outward step needed.** Approve these 20 rows? [default: yes]
   - Tier A: fumpe, arcade_syntax, arcade_stenosis, cadica_stenosis_grade, hvsmr2_whole_heart, ms3seg_brain_wmh, umd_uterine_myoma, vestibular_schwannoma_seg, fedbca_muscle_invasion, drac2022_lesions, drac2022_dr_grading, drac2022_image_quality, hc18_fetal_head, czii_cryoet_particles, ccm_seg_nerve_plexus, bbbc030_cho_dic, bowen_colposcopy.
   - Tier B (NC, nc_hidden_only): imagetbad, imagechd_structures, saras_mesad_real.
   - List any exceptions.
2. **New entries, approve now and download after a human step.** [default: yes to all]
   - Tier B: deepfluoro_hip_anatomy (JHU browser check), emidec_structures (account), cataracts_tool and cataracts_step (IEEE login), chaoyang_colon (form), cholect50_verb and cholect50_target (form), monuseg_nuclei.
   - Tier A: segpc2021_plasma_cells (IEEE login).
   - Tier B, NC reading applied: lysto_lymphocyte_count.
3. **Conditional or low-value entries.**
   - (a) edd2020: approve as B, conditional on EDD_readme.md having no challenge-only clause? [default: yes, conditional]
   - (b) corn_pro_ccm_cells: B or C? [default: B, if the access grant accepts a for-profit-affiliated NC use]
   - (c) camelyon16_tumor: approve despite re-cutting pcam slides? [default: yes, low weight]
   - (d) wound_collagen_shg_timepoint: keep msv_ood? [default: yes]
4. **Entry-level rulings.** [defaults in brackets]
   - (a) Angiography submodality "fluoroscopy" for ARCADE and CADICA [keep fluoroscopy].
   - (b) HVSMR-2.0: skip the HVSMR2016 test cases [skip].
   - (c) VS-SEG: the authors' split counts as official [yes].
   - (d) FedBCa: group by image stem, and treat any train/test designation in the RAR as official [yes].
   - (e) SARAS: temporal-block holdout [yes].
   - (f) CATARACTS: exclude CaDIS test videos, hold out CaDIS val videos, share the holdout with insegcat_2_cadis [yes].
   - (g) CholecT50: 12-video set [yes].
   - (h) The "Corneal Nerve" drop means only the Padova BioImLab set, so CCM-Seg is allowed [yes].
   - (i) LYSTO and SegPC (both in GMAI-MMBench Table 4): keep, dedup as usual [keep].
   - (j) MoNuSeg: add its 14 test-patient barcodes to the TCGA test list [yes].
   - (k) BTXRD centre-1 subset: register? [no].
   - (l) WORC (NC, no redistribution): accept? [no].
5. **Human access steps you or a teammate will take.** Say which ones and who.
   - (a) One Zenodo download session from another network: ARCADE, DRAC x3, HC18, FedBCa, CCM-Seg, LYSTO and ULS23.
   - (b) An IEEE DataPort login: IDRiD x3, SegPC, CATARACTS; for EDD2020, also competition-participant approval.
   - (c) An EMIDEC account.
   - (d) The Chaoyang form and the CholecT50 form.
   - (e) The CORN-Pro access request.
   - (f) The JHU Dataverse browser check.
   - (g) BRACS registration.
6. **Internal rulings on blocked or approved entries.** [defaults in brackets]
   - (a) LLD-MMRI: the no-redistribution clause does not cover NC weights; re-tier to B and approve [yes].
   - (b) NLM malaria cells: tier A [yes].
   - (c) BRACS: correct to tier B and use [train], then re-approve [yes].
   - (d) Register an HPA public-images entry, tier A [yes].
   - (e) Kather 2016: image-level dedup for all independent-2D-tile datasets [your call; no default].
   - (f) BCCD: accept MIT [no].
   - (g) Duke 2D: allow an inspect-only download [yes].
   - (h) Reject WCEBleedGen and register Red Lesion Endoscopy instead [yes].
7. **Permission e-mails.** Shall I draft these for you to send? [default: draft 1-6]
   1. Gerlich (CellCognition)
   2. Simula (Kvasir-Capsule)
   3. Mori Lab (SUN)
   4. Schoeffmann (GynSurg)
   5. M&Ms form text
   6. HaN-Seg
   7. RSNA
   8. MMOTU
   9. Duke split lists
   10. BBBC003

   Replies after about Dec 1 will miss the v3 ingestion window.
8. **Rotation and flip augmentation.** Add it to about 20% of CT and MRI training renders (laterality-free records only), gated on the rotation probe as in section 5? [default: yes]

## 7. Decisions (user, 2026-11-26: "defaults on the batch-4 checklist")

- **Items 1-3, 4, 6 and 8:** every bracketed default is accepted.
  - Ledger: the 34 new rows, LLD-MMRI x2, NLM malaria cells, BRACS x2 and Duke 2D (inspect-only download) are approved
    (`approved_by` Vijayavallabh, 2026-11-26). Each row's note names its checklist item. WCEBleedGen is `rejected`.
  - The ledger now has 316 approved, 1 pending (Duke 3D, waiting for the split lists), 43 blocked and 10 rejected rows.
  - Conditional approvals:
    - edd2020: read EDD_readme.md first; reject if it limits use to the challenge.
    - corn_pro_ccm_cells: download only if the access grant accepts for-profit-affiliated NC research use.
- **YAML changes from item 6:**
  - LLD-MMRI: tier C to B; the ruling is in `license.needs_human`.
  - NLM malaria cells: tier A under the NLM data licence.
  - BRACS: CC BY-NC 4.0 from the website (checked 2026-11-26), tier B, `nc_hidden_only`, `use: [train]`.
- **Item 4h:** recorded in `docs/compliance.md` section 4 ("Corneal Nerve" = the Padova BioImLab set only).
- **Item 5:** the user downloads the login, form and browser files. The list with links and drop folders is
  `docs/manual_downloads_2026-11-26.md`.
- **Zenodo:** Zenodo answers this node again (checked 2026-11-26 17:30), so the Zenodo entries are fetched directly.
- **Item 6e (Kather 2016):** had no default and no answer, so it stays excluded.
- **Item 6d (HPA public images) and item 6h (Red Lesion Endoscopy):** registration is pending. Both rows will be
  approved once a verifier confirms the stated licence (CC BY 4.0, CC BY-SA 4.0).
- **Item 7:** drafts 1-6 are in `docs/permission_emails_2026-11-26.md`, for a team member to send.
- **Item 8:** already in v7 (dihedral augmentation p=0.3 for CT/MRI, laterality-labelled datasets skipped; 19.7% of
  CT/MRI rows transformed).
