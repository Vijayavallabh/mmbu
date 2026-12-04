# New datasets and tools for the next three weeks (research note, 2026-12-04)

This note is the `data_tools` task of the 2026-12-04 research workflow. It was read-only on the repo. I read only papers, dataset records, licence pages, release notes and repo metadata. I downloaded no data or weights, accepted no terms, requested no access, and opened no evaluation data.

**Local cross-check:**
- `docs/license_ledger.csv`: 493 rows.
- `data_engine/registry/datasets/`: 493 YAMLs.
- `data_engine/registry/candidates.csv`: 795 rows.
- `docs/research/moonshot_2026-12-04_notes/coverage_gaps.md`.
- The wave lists in `docs/strategy_update_2026-12-04.md`.

A dataset counts as "new" only when its name, DOI or record id appears in none of the ledger, the registry or candidates.csv.

**Evidence tags:**
- **[P]**: primary page fetched in this session (dataset record, licence text, release notes, paper or PMC full text). Numbers were extracted by the fetch tool.
- **[S]**: search-engine summary or third-party page, not opened.
- **[I]**: my inference.

Sci Data papers were found through PubMed and are cited by DOI.

## Takeaway

- **SPIDER is the one new dataset worth a slot.** It is HistAI's patch-level pathology set, built on HISTAI slides:
  - 408,235 pathologist-verified central patches in 69-70 native classes over four organs.
  - An official slide-level split: 339,330 train and 68,905 test.
  - CC BY-NC 4.0 (tier B), behind a click-through Hugging Face gate that the user must accept.
  - Public since March 2025, before MMBU's source freeze.
  - The organizers' FAQ (2026-12-04) names HISTAI as allowed with disclosure.
  - Not in our ledger, registry or candidates.
  - Cost: about 490 GB of tar parts. Stream them and keep only the central patches.
- **Most genuinely new 2026 data cannot be an MMBU source.**
  - MMBU v1 was submitted on 2026-06-04, so data first public after about May 2026 can only help generalization. Our records show broad additions measuring at or below noise.
  - Our candidates.csv sweep already holds most early-2026 Sci Data releases: BRISC, BUS-CoT, SMC-LUD, CAD-SEL, BreastDCEDL, ThyRLN and the intrapartum video set.
  - The new, open sets left over are small: ERDES (ocular POCUS, CC BY 4.0), a Ziehl-Neelsen TB smear set (CC BY 4.0, official split), AIR-LEISH (Leishmania, CC BY 4.0, official split) and UTSW-Glioma (TCIA, licence unverified).
  - I found no new labelled 2026 EM, musculoskeletal-MRI or open cardiac-MRI set.
- **No framework switch pays inside three weeks.**
  - Our pinned ms-swift 4.5.3 already does on-policy reverse-KL logit distillation with a vLLM-served teacher. Line A5 needs flags, not a new stack.
  - The tool change with clear value is finishing the move of all MSV and proxy scoring to vLLM 0.32.0, the official runner.
  - Fallbacks, each needing a new env: TRL 1.19 (multi-teacher DistillationTrainer), verl 0.8-0.10 (multimodal multi-teacher OPD, a Qwen3.5-2B OPD script) and ModelOpt's Minitron pruning for Qwen3.5-VL (unreleased 0.50.0).
- **Flag for the user: the official judge probably runs on vLLM 0.32.0's System One endpoint [I].**
  - vLLM 0.32.0 serves a `POST /v1/systemone` "structured decisions" endpoint by default, modelled on "Jev's decision API".
  - The FAQ says the judge is moving to a "lightweight decision model", and our denylist already bans the organizers' `ryandcunha/mmbu-jev-*` models.
  - Any use of a System-One judge in our evaluation needs a user ruling first (compliance sections 1 and 7). It never enters RL.

## (a) Datasets

### Ranking rule
- MMBU v1 is "Submitted on 4 Jun 2026"; v2 was revised on 2 Oct 2026. The page states no inclusion cut-off date. [P] [arXiv 2606.06696](https://arxiv.org/abs/2606.06696)
- So data first public after about May 2026 is not an MMBU source and helps only generalization [I]. Our records measured broad additions as noise: "+154 datasets all measured at or below noise" (`docs/strategy_update_2026-12-04.md` section 1).
- The value of any dataset is roughly P(source) x ~23 hidden items per source x 0.65 accuracy gain (team model, `docs/research/moonshot_strategy_2026-12-04.md` Table 2).
- NC sources sit in the private set only (`MMBU_PLAN.md` section 2), so tier-B data can pay off only on the hidden set.
- A Sci Data publication date is not the data's first-public date. Most of these papers were received in 2025.

### A1. New datasets (absent from the ledger, the registry and candidates.csv)

**1. SPIDER (HistAI): pathology patch classification**

| Organ | Central patches | Unique patches incl. context | Slides | Classes | Train / test patches | Download |
|---|---|---|---|---|---|---|
| Skin | 159,854 | 2,696,987 | 3,784 | 24 | 131,164 / 28,690 | 255 GB [P] |
| Colorectal | 77,182 | 1,039,150 | 1,719 | 14 (13 in the class table) | 63,989 / 13,193 | ~95 GB [I] |
| Thorax | 78,307 | 599,459 | 411 | 14 | 63,319 / 14,988 | 56.4 GB [P] |
| Breast | 92,892 | 984,924 | 921 | 18 | 80,858 / 12,034 | 86.1 GB [P] |
| **Total** | **408,235** | 5,320,520 | 6,835 | 69-70 | **339,330 / 68,905** | **~490 GB** [I] |

- **Format.** Each sample is a 224 x 224 central patch at 20X with 24 context patches, which together form a 1,120 x 1,120 region. Splits are slide-level, about 80:20. [P] [arXiv 2503.02876](https://arxiv.org/html/2503.02876v2)
- **Label strings, verbatim:**
  - Thorax: "Alveoli", "Bronchial cartilage", "Bronchial glands", "Chronic inflammation + fibrosis", "Detritus", "Fibrosis", "Hemorrhage", "Lymph node", "Pigment", "Pleura", "Tumor non-small cell", "Tumor small cell", "Tumor soft", "Vessel".
  - Breast: "Ductal carcinoma in situ (high-grade)", "Invasive non-special type carcinoma", "Lobular invasive carcinoma", "Benign phyllodes tumor", "Malignant phyllodes tumor", "Fibroadenoma", and 12 more.
  - Skin: "Basal Cell Carcinoma", "Invasive Melanoma", "Melanoma In Situ", "Kaposi's Sarcoma", "Mercel Cell Carcinoma" (sic), "Seborrheic Keratosis", and 18 more.
  - Colorectal: "Adenocarcinoma High Grade", "Adenoma Low Grade", "Sessile Serrated Lesion", "Hyperplastic Polyp", and 9 more.
  - Sources: [P] [SPIDER-thorax card](https://huggingface.co/datasets/histai/SPIDER-thorax); [P] [SPIDER-breast card](https://huggingface.co/datasets/histai/SPIDER-breast); [P] [arXiv 2503.02876](https://arxiv.org/html/2503.02876v2)
- **Labelling.** Labels come from expert annotation on HistAI's CELLDX platform plus similarity search, "with every patch being further validated by professional pathologists". [P] [arXiv 2503.02876](https://arxiv.org/html/2503.02876v2)
- **Licence.** The repo says "This project is licensed under CC BY-NC 4.0. The dataset and models are available for research use only" (tier B). The cards say "The dataset is licensed under CC BY-NC 4.0 and is for research use only." [P] [GitHub histai/spider](https://github.com/histai/spider)
- **Access.** Gated: "You need to agree to share your Hugging Face information to access this dataset." Files ship as split tars (`cat spider-<organ>.tar.* | tar -xvf -`), with `images/` and `metadata.json`. [P] [SPIDER-skin card](https://huggingface.co/datasets/histai/SPIDER-skin)
- **Why it ranks first [I].**
  - It was public about 15 months before MMBU v1, has clear licensing, pathologist-verified labels and classification, which fit MMBU's inclusion criteria (i)-(iii).
  - It could count as up to four sources.
  - Pathology and light microscopy are a top dev-aggregate cell, with about 10 T points of ceiling (strategy update section 1).
- **Risks [I].**
  - 224 px central patches sit below dev's 25th-percentile size of 299 px. The adapter can also emit the 3 x 3 context (672 px).
  - About 490 GB must stream through. Extract central patches part by part so the ≥300 GB free rule on /home holds; /home has 1.1 TB free today.
  - The user must accept the gate and stamp the ledger rows.

**2. HISTAI whole-slide collection (the FAQ name): not recommended for this sprint**
- **Size.** 112,801 slides from 47,279 cases. Subsets: mixed 52,691 slides, skin-b2 43,757, skin-b1 7,710, colorectal-b1 5,379, breast 1,925, thorax 829, hematologic 214, gastrointestinal 202, colorectal-b2 94. [P] [GitHub HistAI/HISTAI](https://github.com/HistAI/HISTAI)
- **Labels.** Per-slide text fields: `diagnosis`, `conclusion`, `diff_diagnosis`, `micro_protocol`, `icd10` and others. There is no split.
- **Licence.** "CC BY-NC 4.0 and intended for research purposes only."
- **Gate.** "We reserve the right not to approve the request if you don't support our efforts", so access needs manual approval. [P] [HISTAI-metadata card](https://huggingface.co/datasets/histai/HISTAI-metadata)
- **Data quality.** A 2026 commentary reports 44,564 unique cases after removing duplicates, and demographics for only about 55% of cases. [S] [FAU record](https://www.cris.fau.de/publications/362340774/)
- **HISTAI-Instruct.** 24,259 slides and more than 1.1M instruction-response pairs, made by a pipeline over the reports. The generator is unverified. [S] [arXiv 2512.17326](https://arxiv.org/abs/2512.17326)
- **Verdict [I].** Free-text whole-slide labels give no native label strings and need tiling. SPIDER is the usable HISTAI route.

**3. ERDES: ocular point-of-care ultrasound video (ophthalmology, B-mode)**
- **Record.** Zenodo 18644370, "Published February 23, 2026", licence "Creative Commons Attribution 4.0 International" (tier A), open access, 1.9 GB.
- **Files.** `clips.zip`, `erdes_metadata.csv`, `erdes_metadata.json` and `splits.zip` (predefined splits). [P] [Zenodo 18644370](https://zenodo.org/records/18644370)
- **Labels.** Retinal-detachment presence, and macula-detached vs. macula-intact. Exact strings are to be read from `erdes_metadata.csv` at registration.
- **History.** The Sci Data paper came out on 2026-07-14 ([DOI](https://doi.org/10.1038/s41597-026-07453-3)), but the data has been public since the August 2025 arXiv release (2508.04735) and the HF mirror `pcvlab/erdes`, which is marked cc-by-4.0. A second mirror, `pnavard/erdes`, says MIT. Use Zenodo. The set has 5,381 clips per the HF metadata. [S]

**4. Ziehl-Neelsen sputum-smear TB images (infectious disease, detection)**
- **Record.** Mendeley Data 34gymtj5yc v9, published 23 May 2026, "CC BY 4.0" (tier A).
- **Contents.** 1,438 raw images and 11,447 manually annotated bacilli boxes in YOLO format.
- **Split.** Official `images/train|val|test` folders and a `Data_Split` field. Class names are not listed. [P] [Mendeley 34gymtj5yc](https://data.mendeley.com/datasets/34gymtj5yc)
- **Relation to known sets.** It differs from the AI-TB-ZN candidate (Uganda, msv_ood). Version 9 implies earlier public versions; check the dates [I].

**5. AIR-LEISH: Leishmania amastigotes (infectious disease, detection and masks)**
- **Record.** Zenodo 10.5281/zenodo.17384855, "distributed under the CC-BY 4.0 Licence" (tier A), open access.
- **Contents.**
  - 180 PNG images at 1,844 x 2,709 px.
  - 8,140 amastigotes, 1,511 host cells and 1,731 nuclei.
  - Polygons, with YOLO labels AM, HC and NU.
- **Split.** Official 70:20:10 per set: 128 / 34 / 18 images.
- **Sets.** Set 1 is THP-1 macrophages with *L. major*; Set 2 is human monocyte-derived macrophages with *L. infantum*.
- **Stain.** The paper's stain text is inconsistent: "Giemsa" in the title, RAL 555 and May-Grünwald in Methods. Published 2026-02-02. [P] [PMC12966434](https://pmc.ncbi.nlm.nih.gov/articles/PMC12966434/), [DOI](https://doi.org/10.1038/s41597-026-06676-8)

**6. UTSW-Glioma: brain MRI**
- **Record.** TCIA collection, DOI 10.7937/DFAE-1B86, "Version 1" (2026).
- **Cohort and images.** 625 patients treated 2006-2023; T1, T1c, T2 and FLAIR in NIfTI, plus FeTS and ANTs skull-stripped copies.
- **Labels.**
  - Molecular: IDH wildtype or mutant; 1p/19q "co-deleted" or "non-co-deleted"; MGMT methylation (10% cutoff).
  - Clinical: histology (glioblastoma 62%, astrocytoma and others) and WHO grade.
  - Segmentation: 362 manually refined masks of enhancing tumor, necrotic core and edema.
- **Split.** None. Published 2026-04-22. [P] [PMC13287574](https://pmc.ncbi.nlm.nih.gov/articles/PMC13287574/), [DOI](https://doi.org/10.1038/s41597-026-07274-4)
- **Licence: not verified.** The article states only its own licence (CC BY 4.0), and the TCIA collection page refused the connection today (ECONNREFUSED). [P]
- **Dedup.** Needed against BraTS 2021, UCSF-PDGM and UPENN-GBM [I].

**7. IDR idr0167: cell-cycle stage from 3D nuclear stain (fluorescence)**
- "Predicting cell cycle stage from 3D single-cell nuclear-stained images".
- "Release Date: 2026-03-30", "License: CC BY 4.0" (tier A).
- DAPI stain, with Fucci2a as ground truth. Labels are "G1 or S/G2 phases". Image and cell counts are not stated. [P] [IDR idr0167](https://idr.openmicroscopy.org/study/idr0167/)

**8. CellImageNet (jilab): low value**
- CC BY 4.0, v1.0.0, about 10M DAPI nuclei crops from 42 10x Xenium samples, 31 cell types, 605 GB, "an unsplit corpus". [P] [HF card](https://huggingface.co/datasets/jilab/CellImageNet)
- The labels come from Xenium in-situ transcriptomics, not from human visual labels, so MMBU criterion (iii) makes it an unlikely source [I].

**9. Otoscopic image dataset for ear diseases (IEEE DataPort, 10.21227/nm8f-fv31)**
- 600 hospital images in 14 ENT-verified classes, such as Normal, Perforation, Acute Otitis Media and Otitis Media with Effusion. [S] [DataPort](https://ieee-dataport.org/documents/otoscopic-image-dataset-ear-diseases)
- No licence field was seen, so treat it as tier C until the terms are read.

**10. Other 2026 Sci Data sets found through PubMed, not ranked**
- **Published before June 2026.** Licences unverified, low priority:
  - BPD-Neo, neonatal lung MRI ([DOI](https://doi.org/10.1038/s41597-026-07006-8)).
  - Corneal confocal nerve set, 410 images ([DOI](https://doi.org/10.1038/s41597-026-07418-6)).
  - PollenBB16, 16,198 brightfield images ([DOI](https://doi.org/10.1038/s41597-026-07495-7)).
  - Light-sheet CAR-T cytotoxicity ([DOI](https://doi.org/10.1038/s41597-026-06829-9)).
  - HMI-LUSC, hyperspectral histology ([DOI](https://doi.org/10.1038/s41597-026-06766-7)).
- **Published from June 2026 on.** Generalization only:
  - PU2756, 2,756 pulmonary-tumour B-mode images with masks and benign/malignant labels ([DOI](https://doi.org/10.1038/s41597-026-07715-0)).
  - BEAMSTER, 140 patients and 260 brain-metastasis masks ([DOI](https://doi.org/10.1038/s41597-026-07777-0)).
  - Uterine-fibroid focused-ultrasound MRI ([DOI](https://doi.org/10.1038/s41597-026-07637-x)).
  - Holographic red-blood-cell set for hereditary anaemias ([DOI](https://doi.org/10.1038/s41597-026-08070-w)).
  - Cytoskeleton multimodal optical set ([DOI](https://doi.org/10.1038/s41597-026-07883-z)).
  - All from [P] PubMed abstracts.

### A2. Blocked or not useful
- **RSNA-ICA (intracranial aneurysm).** 7,202 series (2,566 CTA, 2,166 MRA, 2,470 MRI) from 4,278 patients. Hosted on RSNA MIRA (4,346 + 695 post-challenge series) and on AWS as "controlled-access". [S] [AWS registry](https://registry.opendata.aws/rsna-intracranial-aneurysm-detection-dataset/), [arXiv 2610.01135](https://arxiv.org/pdf/2610.01135)
  - The same RSNA terms put our `rsna2024_lumbar_*` rows at **tier C, blocked**: the ledger quotes AWS: "You may not share or redistribute a copy of any portion or all of the data in any form". Expect the same here [I].
- **CMR-MULTI (MICCAI 2026 cardiac segmentation).** Manual approval; "research and challenge only", so tier C. [S] [HF](https://huggingface.co/datasets/ipeng-hust/CMR-MULTI)
- **CMRx4DFlow2026.** A reconstruction challenge; reuse only after the December 2026 embargo. [S] [GitHub](https://github.com/CmrxRecon/CMRx4DFlow2026)
- **MOSAICMRI.** Raw musculoskeletal k-space: 2,671 volumes and 80,156 slices, no labels. [S] [arXiv 2604.11762](https://arxiv.org/pdf/2604.11762)
- **FOMO260K.** 260,927 unlabelled brain MRI scans aggregated from 910 sources. [P] [DOI](https://doi.org/10.1038/s41597-026-07688-0)
- **BRISC (already a candidate).** It is "derived from Nickparvar 'Brain Tumor MRI Dataset'", which aggregates figshare Cheng, SARTAJ and Br35H. That is a chain-of-title problem, and Br35H is "Data files © Original Authors" in candidates.csv, so tier C [I]. [P] [PMC12982668](https://pmc.ncbi.nlm.nih.gov/articles/PMC12982668/)
- **PANTHER (pancreatic tumour MRI).** Outside the 2026 window, but absent from all our lists.
  - Zenodo 15192302 (2025-04-15): 92 annotated T1 arterial-phase cases, 367 unannotated cases and 50 MR-Linac T2 cases.
  - The challenge site says CC BY-NC 4.0. [S] [Zenodo](https://zenodo.org/records/15192302), [challenge](https://panther.grand-challenge.org/dataset-imging-labels/)
  - Alternate for the abdomen-MRI cell.

### A3. Already known to us (not new): facts read today for their rows
- **BUS-CoT** (candidate):
  - figshare 10.6084/m9.figshare.30838715: 11,439 images, 11,850 lesions, 4,838 patients, all 99 WHO histopathology categories.
  - BUS-Lesion subset with a 4,338 / 825 train/test split.
  - The reasoning text is template-built: "we did not use language models to generate the reasoning chains".
  - The article states no dataset licence, so read the figshare record. [P] [PMC12988125](https://pmc.ncbi.nlm.nih.gov/articles/PMC12988125/)
  - Of the known candidates, it has the richest native label vocabulary for breast ultrasound and deserves a wave slot [I].
- **SMC-LUD** (candidate):
  - The licence text conflicts: "under a CC-BY license" in Data Records, but "the data is provided for non-commercial research use only" in Data Availability. Treat it as tier B.
  - 5,385 images from 1,021 patients, labelled "HCC" and "Hemangioma".
  - Patient-level clean split of 1,858 / 530 / 268.
  - Two figshare DOIs are given (31112716 and 29755535). [P] [PMC13111724](https://pmc.ncbi.nlm.nih.gov/articles/PMC13111724/)
- **Maternal-fetal intrapartum ultrasound video** (candidate):
  - Zenodo 17655183, CC BY 4.0: 774 videos and 68,106 images.
  - JNU ObEye: 560 videos and 61,924 images. SYSU Voluson P8: 121 and 3,494. SMU Esaote: 93 and 2,688.
  - Pubic-symphysis and fetal-head masks, plus AoP and HSD.
  - It comes from the JNU-IFM and PSFHS group, so dedup against `jnu_ifm_*`. [P] [PMC12966494](https://pmc.ncbi.nlm.nih.gov/articles/PMC12966494/)
- **Already in the ledger or registry:**
  - The LSS sagittal lumbar MRI set (Mendeley rgb77xm3jf v4: 500 patients, 8,500 T2 slices, foraminal-stenosis grades "RFS0-3" and "LFS0-3"). [P] [PMC13222877](https://pmc.ncbi.nlm.nih.gov/articles/PMC13222877/)
  - The Fırat axial lumbar MRI set (`firat_lumbar_mri_*`).
- **In candidates.csv:** CAD-SEL, BreastDCEDL (AMBL, ISPY2), ThyRLN-PUMCH, AI-TB-ZN and MitoEM 2.0.

### A4. Gaps (searched; nothing usable found)
- **EM.** No new labelled 2026 set beyond MitoEM 2.0 (a candidate) and OpenOrganelle and the CryoET portal (wave 1).
- **Musculoskeletal MRI.** Nothing new beyond ScopeMRI (wave 2).
- **Cardiac MRI.** The 2026 sets are restricted or reconstruction-only.
- **Abdomen MRI.** Only PANTHER, from 2025.
- **ENT.** Nothing open and licensed beyond our own entries and Polat (wave 2).
- **Unverified licences.** UTSW-Glioma and the DataPort otoscopy set.

## (b) Tools

Our training pins (`envs/train/pyproject.toml`):
- ms-swift 4.5.3, transformers 5.16.1, TRL 0.29.1, peft 0.20.0, deepspeed 0.18.9 and flash-linear-attention 0.5.2.
- vLLM 0.19.1, which is also the current scoring stack.
- Compat envs exist for vLLM 0.24, 0.30, 0.32 and 0.34.

### T1. vLLM 0.32.0 (released 18 Oct; the official runner) [P] [release notes](https://github.com/vllm-project/vllm/releases/tag/v0.32.0)
- **Requirements.** "`transformers>=5.16.1,<5.20.0`" and Python 3.11 or later.
- **Qwen3.5 changes.**
  - "Qwen3.5 YaRN matching Transformers".
  - A 4x smaller M-RoPE cache for Qwen3-VL, Qwen3.5 and Qwen3.8 (#59853).
  - GDN prefill-checkpoint fixes in Model Runner V2 (#59536).
  - Prefix-cache bounds fixes (#55601, #60533).
- **Evaluation speed.**
  - "encoder inputs sorted by modality (6.5-8.2% more req/s, #60196)".
  - `vllm preload --preload-autotune`.
  - Processors load from the local snapshot (#60825).
  - Fewer sampler warm-up compiles.
- **Behaviour changes.**
  - "`max_tokens` is now an upper bound so long prompts are no longer rejected (#57035)".
  - Chat templates are validated statically and rendered under a timeout.
  - Cascade attention and `mamba_cache_mode="all"` are removed.
- **Our code.** `eval/metadata_eval.py` passes `gdn_prefill_backend="triton"`. Confirm that the argument still exists in 0.32.0 (not checked) [I].
- **Implication [I].** Every remaining choice is made on MSV or the proxy, where the noise floor is 1.5 base points. A gap between the runner and our scoring stack is a bias of unknown sign. Finishing the 0.19.1-vs-0.32.0 parity job and scoring on 0.32.0 removes it, and the speed gains are a bonus.

### T2. The System One endpoint in vLLM 0.32.0: needs a ruling, not adoption
- **Release notes.** "`POST /v1/systemone` endpoint" answers "`choice`, `noul` and `score` questions over a structured state" (#59299) and is served by default (#60677, #60696). [P] [release notes](https://github.com/vllm-project/vllm/releases/tag/v0.32.0)
- **The pull request.**
  - It returns "a probability for every allowed answer", and "Probabilities are currently uncalibrated".
  - It follows "Jev's decision API" (the reference was later removed). It was merged 2026-10-08.
  - [P] [PR #59299](https://github.com/vllm-project/vllm/pull/59299)
- **Background.**
  - Jev, from TypeSafe AI, is called "the first System One decision model".
  - A paper, "To Jev or Not to Jev: When Can System-1 Decision Models Replace LLM Judges?", studies when these models can replace LLM judges.
  - [S] [vLLM docs](https://docs.vllm.ai/en/v0.32.0/serving/online_serving/structured_decisions/), [arXiv 2611.00505](https://arxiv.org/pdf/2611.00505)
- **Implication [I].**
  - Two facts point the same way: the FAQ's "judge moving to a lightweight decision model", and the organizer models `ryandcunha/mmbu-jev-*` that our denylist bans.
  - Together they suggest the official judge is a System-One decision model on this runner, which may explain part of the 3.5-point gap between our strict matcher and our local judge.
  - Using the organizer JEV models for selection is forbidden (compliance section 1). Any other decision-model judge on MSV needs a user ruling (section 7, escalation rule). No judge may ever sit in RL.

### T3. ms-swift (ours: 4.5.3)
- **4.5.3 (08 Sep).** [P] [releases](https://github.com/modelscope/ms-swift/releases)
  - "Preserve Qwen3.5 linear attention FP32 weights" and "Fix Qwen3.5 A_log reinitialization".
  - A fix for Qwen3.5 multimodal packing kwargs.
  - The OPD (GRPO-path) distillation gains "separate vision inputs for teacher and student". Check what this means in the 4.5.3 source before relying on it.
- **4.6.0 (13 Oct).** Local-teacher adapters; vLLM 0.28+ colocate weight sync; transformers 5.17+ kernel proxy; loss and gradient alignment across SP, DPO, DAPO/CISPO/FIPO and GKD/GRPO.
- **4.6.1 (13 Nov).** `transformers < 5.23`; megatron-core 0.18 or later; a multimodal Liger-loss fix in GRPO. [P] [releases](https://github.com/modelscope/ms-swift/releases)
- **GKD settings** (v4.x docs). [S] [GKD docs v4.4](https://swift.readthedocs.io/en/v4.4/Instruction/GKD.html)
  - `beta=1.0` gives reverse KL, and `lmbda=1.0` gives pure on-policy training, with student samples generated by vLLM.
  - A remote teacher is served with `swift deploy` (vLLM, `--max_logprobs`) and reached through `--teacher_model_server` and `--gkd_logits_topk`. Multimodal LLMs are supported.
- **Implication [I].** A5 (unseen-source on-policy reverse-KL distillation, logit-level only) runs on the pinned stack: GKD with `lmbda 1` and `beta 1`, and the 9B served by vLLM with top-k logits. No env change or mid-sprint upgrade is needed.

### T4. TRL 1.14-1.19 (we pin 0.29.1) [P] [releases](https://github.com/huggingface/trl/releases)
- **Distillation.**
  - v1.19.0 (25 Nov): "`DistillationTrainer` takes a dict of teachers, and each example's `teacher_id` column picks the one that scores its completion". This fits a HuluOPD-style recipe with specialist teachers.
  - v1.17.0 (29 Oct): GOLD off-policy cross-tokenizer distillation, and "Gated DeltaNet hybrids (Qwen3.5, Qwen3.6, Qwen3-Next) are supported" for tree packing.
  - The vLLM range is now `vllm>=0.23.0,<0.35.0`, with 0.32.0 support since v1.17.0.
  - v1.16.0: VLM policies are kept from generating the image placeholder token.
- **AsyncDistillationTrainer** (experimental). [S] [TRL docs](https://huggingface.co/docs/trl/async_distillation_trainer)
  - It uses a vLLM-served teacher, which needs `--logprobs-mode processed_logprobs` and `--max-logprobs -1`.
  - The default `beta=0.0` is **forward** KL. Set `beta=1.0` for reverse KL.
- **Verdict [I].** Use only if A5 needs per-example teacher routing. It needs a separate uv env, because ms-swift pins TRL 0.29.1.

### T5. verl [P] [releases](https://github.com/volcengine/verl/releases)
- **0.8.0 (01 Jun).** "Reverse KL loss and forward top-k KL loss, with a fused top-K distillation kernel", "Text and multimodal, single/multiple teachers", and online policy distillation in fully async training.
- **0.9.1 (20 Sep).** A "Qwen3.5-2B on-policy distillation script", Qwen3.5-VL checkpoint support and transformers 5.9.0.
- **0.10.0 (03 Dec).** The default stack moves to vLLM 0.34.0; tail-aware top-k forward KL.
- **Verdict [I].** The most complete OPD stack, and the 2B script is a useful recipe reference. Switching frameworks costs about two days and was not tested on our 0.8B.

### T6. Structured pruning for the Gated DeltaNet hybrid
- **ModelOpt.** [P] [changelog](https://nvidia.github.io/Model-Optimizer/reference/0_changelog.html)
  - 0.50.0 is unreleased (dated "2027-01-xx"): "Minitron pruning supports Qwen3.5-VL's hybrid language model (Megatron-Bridge 0.8+)", and depth pruning drops whole decoder layers.
  - 0.49.0 ("2026-12-xx"): packed distillation of Gated DeltaNet models needs flash-linear-attention 0.5.2 or later, and `skip_frozen_mtp` supports Qwen3.5.
- **No published tool prunes Gated DeltaNet heads.** The nearest work is research only: rank-based state reduction for linear attention and Minitron-SSM's head pruning for Mamba hybrids. [S] [arXiv 2602.04852](https://arxiv.org/html/2602.04852v1), [arXiv 2504.11409](https://arxiv.org/abs/2504.11409)
- **Verdict [I].** A6 already has `train/prune_ffn.py` and runs on idle GPUs only. ModelOpt adds Minitron importance and Megatron-Bridge distillation, on unreleased code and a new stack, so not now.

### T7. Model merging
- **mergekit main.** It handles the `qwen3_5` hybrid through automatic architecture inference with transformers 5.x support, and the vision tower (333 tensors) merges like any other weight. It drops optional tensors that not every input shares, such as the MTP head. [S] Evidence is community model cards, e.g. [ZeroXClem/Qwen3.5-9B-Fable-5-Quad-Stock](https://huggingface.co/ZeroXClem/Qwen3.5-9B-Fable-5-Quad-Stock)
- **Verdict [I].** Adding a `model_stock` or TIES arm next to S3's uniform soup is a cheap CPU-only extra, but the expected gain is small.
  - Choose only on MSV and the proxy (compliance C6).
  - Check that the FP32 `A_log` and norm tensors survive with their dtype and values, because ms-swift needed a fix for exactly this.

## Verdict

### Top 5 datasets by expected value per day of effort [I]
| # | Dataset | Tier and gate | Official split | Effort | Why |
|---|---|---|---|---|---|
| 1 | **SPIDER** (HistAI; 4 organ entries) | B (CC BY-NC 4.0); HF click-through the user accepts | Yes, slide-level (339,330 / 68,905) | 1.5-2 days (~490 GB streamed) | Pre-MMBU public, FAQ-cleared lineage, 408k pathologist-verified patches, 69-70 native classes; up to 4 sources in a top cell |
| 2 | **ERDES** (ocular POCUS) | A (CC BY 4.0, Zenodo) | Yes (`splits.zip`) | 0.5-1 day (5,381 clips to frames, grouped by clip) | Public on HF since Aug 2025; ultrasound and ophthalmology |
| 3 | **ZN sputum-smear TB** (Mendeley 34gymtj5yc v9) | A (CC BY 4.0) | Yes (train/val/test) | 0.5 day | Infectious disease is where fine-tuning hurt most (stock 9B 0.294 vs ours 0.191); bacilli detection |
| 4 | **AIR-LEISH** | A (CC BY 4.0, Zenodo) | Yes (70:20:10) | 0.5 day | Infectious disease; amastigote detection and masks; small and clean |
| 5 | **UTSW-Glioma** (TCIA) | Licence to confirm first | None (split by patient) | 1-1.5 days incl. BraTS-family dedup | Brain MRI glioma markers and tumour subregions; covered label space, so mostly more data |

Alternates: idr0167 (fluorescence cell cycle, CC BY 4.0, counts unknown) and PANTHER (2025, CC BY-NC 4.0, pancreatic MRI). Among known candidates, BUS-CoT deserves a wave slot.

### Top 3 tools by expected value per day [I]
1. **vLLM 0.32.0 as the single scoring stack.** About 0.5 day, already queued. Finish the parity job, then score all MSV and proxy runs on 0.32.0. Check the `max_tokens` upper-bound change and the `gdn_prefill_backend` argument, and use the modality-sorted encoder batching.
2. **ms-swift 4.5.3 GKD in on-policy reverse-KL mode for A5.** No new env; about 0.5 day of configuration if A5 triggers. Use `lmbda 1`, `beta 1`, and the 9B through `swift deploy` with top-k logits. Keep TRL 1.19's multi-teacher DistillationTrainer or verl 0.9.1's Qwen3.5-2B OPD script as fallbacks, each needing a new env.
3. **mergekit `model_stock` or TIES as an extra S3 soup arm.** 0.25-0.5 day on CPU; small expected gain. Choose on MSV and the proxy only, and verify the FP32 tensors and the vision tower after merging.

Not now: ModelOpt 0.50.0 Minitron on Qwen3.5-VL (unreleased, Megatron-Bridge stack, A6 on idle GPUs only), and a verl or TRL framework switch.

### Needs a user decision
1. Accepting the SPIDER gate on the user's HF account; HISTAI itself needs manual approval and is not recommended. Then stamp the ledger rows (agents never stamp).
2. Whether any System-One or decision-model judge may score our MSV or proxy runs. The organizer JEV models stay denylisted, and no judge ever enters RL.
3. The SPIDER storage plan: about 490 GB streamed into /home/prachh/work/mmbu, keeping central patches only.
