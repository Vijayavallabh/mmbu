# Registry batch 5: datasets for the near-zero domains (2026-11-27)

*Drafted by Claude (the assistant) from a search workflow: five domain researchers, a benchmark source-list miner and a screener (workflow wf_2b2449be-ae6; screener JSON in the session scratchpad). Nothing here is approved until you answer the checklist in section 7 and fill the ledger approval columns. Every approved entry still gets a registry YAML, a primary-source licence quote and a ledger row before any download.*

## 1. Why this batch

- The hidden test is open-ended, so a model answers correctly only for label spaces it was trained on. On our own held-out datasets (MSV-OOD) the 0.8B scores 2-4% and the 9B 7-9%; on datasets we train on, 69-73%.
- Public-dev domain aggregates (compliance section 2 (e): data selection) put whole domains near zero: andrology 0% of 93 items (we have no andrology data at all), ENT 0% of 68, urology 0-1% of 150, orthopedics 1-6% of 174, obstetrics and gynecology 0-2% of 63.
- About 150 candidates were found: 101 are ranked here, 53 rejected and 5 already registered.
  - Ranks 1-25: licences re-read at the primary host today.
  - Ranks 26-101: licences from the host or its DataCite record, re-read when the entry is registered.
- The ranking favours, in order:
  - label spaces new to these domains: sperm morphology, otoscopy, laryngoscopy, cystoscopy, kidney ultrasound, urine microscopy and musculoskeletal X-ray;
  - datasets that public benchmarks already use (GMAI-MMBench, OmniMedVQA, SA-Med2D), since MMBU reuses GMAI-MMBench images;
  - downloads that can finish before the data round closes, about 2026-12-01.

## 2. Do today

### 2.1 Forms and accounts
Use your real identity and affiliation, including the company, and state non-commercial research use (training a research vision-language model for the Stanford MMBU challenge; weights released CC BY-NC-SA 4.0; data never redistributed). Stop and tell me if a page asks for payment or adds terms not described here.

| Dataset (rank) | What to do |
|---|---|
| Open Kidney Ultrasound (18) | Form: https://ubc.ca1.qualtrics.com/jfe/form/SV_1TfBnLm1wwZ9srk (reviewed by hand; links come by e-mail). |
| KPIs 2024 glomeruli (59) | Request access through the form on https://sites.google.com/view/kpis2024/ (Synapse data-access team). |
| BTCV-Cervix (60) | Join https://www.synapse.org/#!Synapse:syn3193805/wiki/217753 and send me the data-sponsor conditions shown on joining. |
| SegSperm (70) | Open https://mostwiedzy.pl/en/open-research-data/segsperm-a-dataset-of-sperm-images-for-blurry-and-small-object-segmentation,21706154024044-0 in a browser (it blocks agents) and send me the licence line. |
| OtitisMediaKPJ (31) | On https://www.kaggle.com/datasets/zakaurrehmanmmu/otitismediakpj-otoscopic-dataset-for-otitis-media, check the version history: was version 1 public before 2026-06-04? |
| PANDA (13), only if you approve it (item 3) | Accept the rules at https://www.kaggle.com/competitions/prostate-cancer-grade-assessment/rules with the team Kaggle account and send me the competition-data clause verbatim first. |
| RUS-CHN (8), only if you approve it (item 4) | Create a Baidu AI Studio account and download arthrosis.zip (148 MB) from https://aistudio.baidu.com/datasetdetail/69582/0. |
| RAM-W600 (24), RAM-H1200 (68) | Nothing for you: these are Hugging Face auto-approval gates, which WS0 lets me accept once the ledger rows are approved. |

### 2.2 Zenodo downloads from another network
zenodo.org answers this server with HTTP 403 "unusual traffic from your network" (checked 08:27 and 08:38 today; the block lifted once before, on 2026-11-26). Please download these from another network and hand them over. Use the Hugging Face repo only after it is private; otherwise use scp into the drop folders I will create.
- Priority: EBTC https://zenodo.org/records/7741476 (241 MB); CE-NBI https://zenodo.org/records/6674034 (1.4 GB); OtoMatch https://zenodo.org/records/4558155 (OtoMatch.zip and 'Image Names and Labels.xlsx'); CTPelvic1K https://zenodo.org/records/4588403 (dataset6 and dataset7 data plus the seven mask tars; skip Models); HtK https://zenodo.org/records/7729609 (data.zip, 33.6 GB).
- As time allows: EVISAN 4303768, Fehling 3603185, Moccia 1003200, MicroSegNet 10475293, HtHB 7545745, NasalSeg 13893419, BAGLS-RT 7113473, cystoscopy videos 19002839, UT-EndoMRI 15750762, PlaTiF 18007397 (all https://zenodo.org/records/<id>).
- Not needed from Zenodo: VISEM-Tracking (the authors' ungated HF copy) and BAGLS (its first author's Kaggle copy).

### 2.3 Permission e-mails (tier C)
Replies rarely arrive within days, so the default is to send none now (item 9). The candidates are Intel & MobileODT (41), the Van Akdamar eardrum set (47), KiPA22 (52), EndoVis 2017/2018 (56), Laryngoscope8 (67), SIPaKMeD (71), Herlev and Cervix93 (72, 101), IARC (80), StructSeg (77) and SCIAN-MorphoSpermGS (97). Section 4 says whom to ask.

## 3. Recommended now: ranks 1-25

Licences re-read at the primary host on 2026-11-27 (quotes go into each ledger row at registration).

| # | Dataset | Domain | Labels | Size | Training split | Licence (tier) | Access | Recommendation |
|---|---|---|---|---|---|---|---|---|
| 1 | MHSMA: Modified Human Sperm Morphology Analysis dataset (Javadi & Mir… | Andrology | Ungrounded classification. Four binary attributes, each normal vs abnormal: acrosome, head, vacuole, tail | 1,540 images from 235 patients (.npy arrays, about 14 MB) | Official. README: 'The training, validation, and test sets contain 1000, 240, and 300 images, respectively.' Train on the 1,000 t… | CC BY-NC-SA 4.0 (GitHub README and LICENSE). The authors' Mendeley copy says CC BY-NC 3.0… (B) | Open direct download (GitHub, no login) | approve |
| 2 | HuSHeM: Human Sperm Head Morphology dataset (Shaker et al. 2017) | Andrology | Ungrounded classification: Normal 54, Tapered 53, Pyriform 57, Amorphous 52 | 216 crops from 15 patients (1.6 MB) | None, and no patient IDs: split by image. | CC BY 4.0 (A) | Open direct download (Mendeley Data) | approve |
| 3 | VISEM-Tracking (Thambawita et al. 2023, Simula) | Andrology | Detection and box-grounded classification: sperm, cluster, small or pinhead (boxes carry tracking IDs) | 20 annotated 30-second videos: 29,196 frames, 656,334 boxes. VISEM-Tr… | No test split. The paper's validation videos are IDs 82, 60, 54 and 52. Train on the other 16 annotated videos. | CC BY 4.0 (A) | Open. Zenodo returns 403 to this server today, so use the authors' ungated HF c… | approve |
| 4 | SMIDS: Sperm Morphology Image Data Set (Ilhan et al.) | Andrology | Ungrounded classification: normal 1,021, abnormal 1,005, non-sperm 974 | 3,000 crops (SMIDS.zip, 94 MB) | None, and no subject IDs: split by image. | CC BY 4.0 (A) | Open direct download (Mendeley Data) | approve |
| 5 | VerSe'19 + VerSe'20: Large Scale Vertebrae Segmentation Challenge, wi… | Orthopedics / Rheumatology | Mask-grounded classification and detection of vertebra labels C1-C7, T1-T12, L1-L6 and T13. Genant fracture grade and type for VerSe'19 vertebrae (Lö… | 374 CT scans from 355 patients across both editions. The training fol… | Each edition has '01_training - Train data', '02_validation - (Formerly) PUBLIC test data' and '03_test - (Formerly) HIDDEN test… | CC BY-SA 4.0 for the data (the repository code is MIT) (A) | Open direct download (public S3 or OSF, no login; S3 reachable from this server) | approve |
| 6 | Ear imagery database (Viscaino & Auat Cheein, Universidad de Chile; P… | Otorhinolaryngology (ENT) | Ungrounded classification: earwax plug, myringosclerosis, chronic otitis media, normal (220 each) | 880 images (Datos.rar, 11 MB) | The paper used a random image-level 720/160 split. Check whether the archive marks it. If not, split by near-duplicate clusters,… | CC0 (citation of the PLOS ONE article requested) (A) | Open direct download (figshare) | approve |
| 7 | Digital Knee X-ray Images (Gornale & Patravali, Rani Channamma Univer… | Orthopedics / Rheumatology | Ungrounded classification: Kellgren-Lawrence grade 0-4, graded separately by two experts | 1,650 images (two rar files of about 61 MB each) | None: split by image. Pick one rule for the two expert label sets (agreement only, or Expert I) and document it. | CC BY 4.0 (A) | Open direct download (Mendeley Data) | approve |
| 8 | X-ray hand small-joint classification dataset based on RUS-CHN bone-a… | Orthopedics / Rheumatology | Ungrounded classification over 9 RUS-CHN joint atlases (radius; ulna; 1st metacarpal; 1st proximal and distal phalanx; 3rd/5th metacarpals; 3rd/5th p… | arthrosis.zip, 148,381,355 bytes | None (class folders only): group by numeric file ID where possible. | CC0, as declared by the uploader (an individual account). Image provenance is not stated,… (A (uploader…) | Needs a Baidu AI Studio account to download (registration may require phone ver… | approve if: Two conditions: you accept an uploader-declared CC0 with no stated image provenance (ledger note; mmbu_source_risk possible_source), and a teammate downloads i… |
| 9 | CystoDS: multiclass cystoscopy image dataset (Stanford Urology; OSF x… | Urology / Nephrology | Ungrounded classification into 5 classes (malignant, non-malignant, anatomical, foreign, normal mucosa) and 22 subclasses (e.g. low/high-grade papill… | 8,067 PNG frames (under 1 GB), 768 segmentation JSONs and cystods.csv | None: split by patient (pid), keeping all of a patient's visits together. | CC BY 4.0 (A) | Open direct download (OSF 'Download as zip', no login) | approve |
| 10 | Endoscopic Bladder Tissue Classification Dataset (Lazo et al., IEO Mi… | Urology / Nephrology | Ungrounded classification: high-grade cancer, low-grade cancer, no-tumour lesion (cystitis), non-suspicious tissue. Imaging mode WLI/NBI. | 1,754 images from 23 patients (241 MB zip) | Official: the train/val/test column in the annotation file. Use the train rows only. | CC BY 4.0 (A) | Open Zenodo download, but Zenodo returns 403 to this server today, so it needs… | approve |
| 11 | BAGLS: Benchmark for Automatic Glottis Segmentation (Gómez et al., Sc… | Otorhinolaryngology (ENT) | Mask-grounded classification and segmentation of the glottis. Per-frame metadata gives disorder status, sex, age range and camera. | 59,250 frames from 640 videos at 7 hospitals (training.zip 3.5 GB, te… | Official: training 55,750 frames, test 3,500 (README). Train on training.zip only, and do not use test.zip. | CC BY-NC-SA 4.0 (B) | Zenodo (403 from this server today), or the first author's Kaggle copy (gomezp/… | approve |
| 12 | CE-NBI: Contact Endoscopy - Narrow Band Imaging data set for laryngea… | Otorhinolaryngology (ENT) | Ungrounded classification into 16 histopathology classes (e.g. cyst, polyp, Reinke's edema, papillomatosis, low/high-grade dysplasia, carcinoma in si… | 11,144 images of 210 patients (1.4 GB) | None: split by patient, using the Excel file that maps images to patients. | CC BY 4.0 (A) | Zenodo (403 from this server today): needs a manual download | approve |
| 13 | PANDA: Prostate cANcer graDe Assessment challenge, public development… | Urology / Nephrology (prostat… | ISUP grade 0-5 and Gleason score per slide. Radboud masks: stroma, benign epithelium, Gleason 3/4/5. Karolinska masks: benign, cancer. | 10,616 biopsies from 2,113 patients (about 350-410 GB) | The public development set is the training set. The tuning and validation sets were never released. | CC BY-SA-NC 4.0 (= BY-NC-SA) (B) | Kaggle competition data: needs a Kaggle login and rules acceptance, a human-onl… | approve if: Three conditions. (1) A teammate accepts the Kaggle rules and copies the data clause into the ledger. If it is the hpa_scc2021-type 'competition and academic r… |
| 14 | CTPelvic1K: large-scale pelvic bone CT dataset (Liu et al. 2021) | Orthopedics / Rheumatology | Mask-grounded classification: lumbar spine, sacrum, left hip bone, right hip bone | 1,184 CT volumes from 7 sub-datasets. The Zenodo record holds 17 GB:… | Paper Table 1, stored in splits_final.pkl in the GitHub repo. Use the train folds only. | CC BY 4.0 for the annotations and the newly collected clinical data (datasets 6-7). Sourc… (A) | Zenodo (403 from this server today): needs a manual download | approve if: Use datasets 6-7 (178 clinical CTs, including metal artefacts). Add masks only for MSD Task10 and KiTS19 cases that sit in both the CTPelvic1K train folds and… |
| 15 | JNU-IFM intrapartum transperineal ultrasound (Lu, Bai et al., Data in… | Obstetrics / Gynecology | Frame classification (none / pubic symphysis only / fetal head only / both). Masks of the pubic symphysis and fetal head. | 6,224 frames from 78 videos of 51 patients (us_data.zip, 1.79 GB) | None internally: group by patient or video. FH-PS-AOP (Zenodo 7851339) is a resized subset, so deduplicate it rather than add it.… | CC BY 4.0 (A) | Open direct download (figshare) | approve |
| 16 | SVIA / MIaMIA-SVDS: Sperm Videos and Images Analysis dataset (Chen et… | Andrology | Detection and classification of sperm vs impurity: Subset-A has over 125,000 boxes in 101 videos; Subset-C has about 125,000 crops. Subset-B has sper… | Data Set.rar, 1.42 GB | None: split by video. | Non-commercial. figshare says CC BY 4.0, but the authors' README limits use to non-commer… (B) | Open direct download (figshare) | approve |
| 17 | OtoMatch eardrum images (Camalan et al., Ohio State / Nationwide Chil… | Otorhinolaryngology (ENT) | Ungrounded classification: effusion 170, normal 179, tympanostomy tube 96 | 445 images (OtoMatch.zip 32.5 MB, plus a labels xlsx) | None (10-fold cross-validation suggested): group by patient. File names encode patient and ear, e.g. AM75L and AM75R. | CC BY 4.0 (A) | Zenodo (403 from this server today): needs a manual download | approve |
| 18 | Open Kidney Ultrasound Data Set (Singla et al., UBC) | Urology / Nephrology | Mask-grounded classification of capsule, cortex, medulla and central echogenic complex (per the paper). Also view (transverse/longitudinal/other), na… | 514 unique images (534 with repeats), about 130 MB | None (the paper used a random 80/20 split). There is one image per patient, so a random split is a patient split. Keep the 20 rep… | CC BY-NC-SA (B) | Registration form, reviewed by hand; download links are sent by e-mail | approve if: Condition: the form is submitted today (see forms_to_submit_now). This is the only open kidney-ultrasound segmentation set. |
| 19 | Kidney Ultrasound Images 'Stone' and 'No Stone' (Kaur & Singh, Punjab… | Urology / Nephrology | Ungrounded classification: normal 4,414, stone 5,002 | 9,416 images | None, and no patient IDs: split by perceptual-hash clusters so near-duplicate frames stay together. | CC BY 4.0 (A) | Open direct download (Mendeley Data) | approve |
| 20 | HuBMAP Hacking the Kidney (Kaggle 2020-21): glomerulus data, organize… | Urology / Nephrology | Mask-grounded classification and detection of glomeruli | 30 kidney WSIs with 7,102 glomeruli (data.zip, 33.6 GB) | Kaggle split: 15 public-training WSIs (3,785 glomeruli), 5 public-test and 10 private-test. The deposit includes the test masks,… | CC BY 4.0 (A) | Zenodo (403 from this server today): needs a manual download | approve if: Condition: train only on the 15 public-training WSIs. Training has no glomerulus segmentation source yet. |
| 21 | AnnoCerv: segmented and annotated colposcopy image set (Minciuna et a… | Obstetrics / Gynecology | Mask-grounded classification on acetic-acid images: squamocolumnar junction, aceto-white areas, atypical vessels and punctations, mosaics, Naboth cys… | 527 images from 100 cases (repository about 1.5 GB) | None: split by case. | CC BY 4.0 (A) | Open (GitHub clone) | approve |
| 22 | FASSD: Fetal Abdominal Structures Segmentation Dataset Using Ultrason… | Obstetrics / Gynecology | Mask-grounded classification: abdominal aorta, intrahepatic umbilical vein, stomach, liver | About 1,500 images from 169 subjects (one 1.14 GB zip) | None: group by subject. | CC BY 4.0 (A) | Open direct download (Mendeley Data) | approve |
| 23 | Clinical urine microscopy for urinary tract infections (Liou et al.,… | Urology / Nephrology | Detection and mask-grounded classification: rods, RBC/WBC, yeast, miscellaneous, single epithelial cell, small and large epithelial sheets | 300 images (16-bit TIFF) with 3,562 annotated cells (2.3 GB) | None (one sample per patient): split by image. | CC BY 4.0 (A) | Open direct download (Rodare) | approve |
| 24 | RAM-W600: wrist radiographs for rheumatoid arthritis (NeurIPS 2025 Da… | Orthopedics / Rheumatology | Classification of Sharp/van der Heijde bone-erosion scores on 6 joint surfaces (800 images). Masks of 14 carpal and metacarpal bones (618 images). Jo… | 1,048 radiographs of 388 patients from six centres (about 4.7 GB) | Official patient-level train/val/test folders: train only. The public test ground truth (JointBE_SvdH_GT.json) is never used. | CC BY-NC-SA 4.0. The HF card says this and the paper says CC BY 4.0, so the stricter lice… (B) | HF auto-approval gate, pre-authorized under WS0 once the ledger row exists | approve if: Condition: keep only images from the internal sites. The segmentation subset also contains USC Digital Hand Atlas, BTXRD (Radiopaedia/MedPix) and FracAtlas ima… |
| 25 | RSNA Pediatric Bone Age Challenge 2017 | Orthopedics / Rheumatology | Bone age in months (a continuous label) and sex. Needs a binned or numeric answer convention. | Training 12,611 images (9.6 GB); validation 1,425; test 200 | Official training set of 12,611 images (annotations linked): train on these only. The page links no validation or test annotation… | RSNA terms: academic research, education and other non-commercial use. Redistribution is… (B) | Open direct download (RSNA-linked zips, no login) | approve if: Condition: fix an answer convention for the continuous label (for example age bins in years) before generation. MMBU requires classification, detection or segm… |

## 4. Further candidates: ranks 26-101

Licences from the host or its DataCite record; each is re-read at the primary source when the entry is registered.

| # | Dataset | Domain | Licence (tier) | Access | Recommendation |
|---|---|---|---|---|---|
| 26 | EVISAN: multi-sperm detection and tracking dataset (Zenodo 4303768) | Andrology | CC BY 4.0 (A) | Zenodo (403 from this server today): manual download of 1.05 GB. The… | approve if: Check the XML class names and use only fully annotated frames, since labels are partial. |
| 27 | Glottis and vocal-fold segmentation in laryngeal high-speed video (Fehling et a… | Otorhinolaryngology (ENT) | CC BY 4.0 (A) | Zenodo (403 from this server today): manual download of 767 MB | approve |
| 28 | PGUPharyngitis throat-image dataset (Sci Data 2025; figshare 28163513) | Otorhinolaryngology (ENT) | CC BY 4.0 (A) | Open direct download (figshare, 191 MB) | approve |
| 29 | Dataset for Fetus Framework: first-trimester mid-sagittal ultrasound (Shenzhen… | Obstetrics / Gynecology | CC BY 4.0 (A) | Open direct download (Mendeley Data) | approve |
| 30 | INTELKAMAT cervical colposcopy (Zenodo 22768429), currently on the MSV-OOD list | Obstetrics / Gynecology | CC BY 4.0 (candidates.csv; first version 2026-07-19 per docs/msv_ood_… (A) | Zenodo (403 from this server today): manual download | approve if: Needs your decision to move it from MSV-OOD to training. It was released after the cutoff, so it cannot itself be an MMBU source. But it is the only… |
| 31 | OtitisMediaKPJ otoscopic dataset (KPJ Healthcare, Malaysia), currently on the M… | Otorhinolaryngology (ENT) | The figshare record says CC BY 4.0; the same author's Kaggle copy say… (B (stricter…) | Open direct download (figshare, 62 MB) | approve if: A teammate checks the Kaggle version history; a researcher reported version 1 on 2026-01-09. If it was public before 2026-06-04, it may be an MMBU so… |
| 32 | Scoliosis, spondylolisthesis and normal vertebrae X-ray images (Fraiwan et al.,… | Orthopedics / Rheumatology | CC BY 4.0 (A) | Open direct download (Mendeley Data) | approve |
| 33 | Knee X-ray Osteoporosis Database (Wani & Arora; Mendeley fxjm8fb6mw v2) | Orthopedics / Rheumatology | CC BY 4.0 (A) | Open direct download (Mendeley Data) | approve |
| 34 | HMHSSP: Head Morphology of Human Spermatozoa in Sri Lankan Population (Mendeley… | Andrology | CC BY 4.0 (A) | Open direct download (Mendeley Data, 76 MB) | approve |
| 35 | Laryngeal dataset: NBI laryngeal tissue patches (Moccia et al. 2017; Zenodo 100… | Otorhinolaryngology (ENT) | CC BY-NC 4.0 (B) | Zenodo (403 from this server today): manual download of 8.4 MB | approve |
| 36 | Laryngeal endoscopic images for semantic segmentation (vocalfolds; Laves et al.… | Otorhinolaryngology (ENT) | CC BY 4.0 (A) | Open (GitHub) | approve |
| 37 | QIN-PROSTATE-Repeatability (TCIA) | Urology / Nephrology | CC BY 4.0 (A) | Open (TCIA Data Retriever) | approve |
| 38 | AI/ML-ready knee ultrasound dataset from a population-based cohort (Johnston Co… | Orthopedics / Rheumatology | CC0 1.0 (A) | Open direct download (Harvard Dataverse) | approve |
| 39 | UNIFESP X-ray Body Part Classification (Kitamura; Kaggle dataset) | Orthopedics / Rheumatology | CC BY-NC-SA 4.0 (Kaggle licence field, per candidates.csv; uploaded b… (B) | Kaggle dataset download with the team token | approve if: Confirm the licence and the class list in train.csv at download. DICOM files need windowing. |
| 40 | CTSpine1K: large-scale spine CT dataset | Orthopedics / Rheumatology | CC BY-NC-SA, per the README (B) | HF, Google Drive or XNAT | approve if: Never use the HNSCC-3DCT-RT part: TCIA lists those images under the 'NIH Controlled Data Access Policy' (checked 2026-11-27). Use the MSD Task03 part… |
| 41 | Intel & MobileODT Cervical Cancer Screening (Kaggle competition, 2017) | Obstetrics / Gynecology | Kaggle 2017 competition rules: competition use only, no redistributio… (C) | Needs written permission from MobileODT | ask permissionThe most likely MMBU colposcopy source. Ask MobileODT (Tel Aviv) in writing for training and NC weight release. A reply before Dec 1 is unlikely; INT… |
| 42 | Expert-annotated optical microscopy images of human sperm for detection and DNA… | Andrology | CC BY 4.0 (A) | Open direct download (figshare) | approve |
| 43 | Large-Scale Annotation Dataset for Fetal Head Biometry in Ultrasound Images (Al… | Obstetrics / Gynecology | CC BY 4.0 (A) | Zenodo (403 from this server today): manual download | approve if: It re-annotates FETAL_PLANES_DB brain images from both that set's official train and test partitions, plus HC18 training images. Keep only FPDB image… |
| 44 | Micro-Ultrasound Prostate Segmentation Dataset (MicroSegNet; Zenodo 10475293) | Urology / Nephrology | CC BY 4.0 (A) | Zenodo (403 from this server today): manual download of 3.6 GB | approve |
| 45 | HuBMAP + HPA Hacking the Human Body (Kaggle 2022): FTU data, organizers' Zenodo… | Urology / Nephrology | CC BY 4.0 (A) | Zenodo (403 from this server today): manual download of 12.2 GB | approve if: Use the 351 training images only. Adds glomerulus and acinus masks in an IHC stain style. |
| 46 | Data for glomeruli characterization in histopathological images (Bueno et al.,… | Urology / Nephrology | CC BY 4.0 (A) | Open direct download (Mendeley Data) | approve |
| 47 | Tympanic membrane / eardrum database, Van Akdamar Hospital (Başaran, Cömert et… | Otorhinolaryngology (ENT) | The 956-image Kaggle set has no licence ('Unknown'). A 282-image copy… (C) | Kaggle / figshare | ask permissionThe largest otoscopy label space, and popular on Kaggle. Ask Zafer Cömert (Samsun University) and Erdal Başaran (Ağrı İbrahim Çeçen University) for a… |
| 48 | NasalSeg: nasal cavity and paranasal sinus segmentation from CT (Zenodo 1389341… | Otorhinolaryngology (ENT) | CC BY 4.0 (A) | Zenodo (403 from this server today): manual download of 214 MB | approve |
| 49 | Clinically validated annotated dataset of cystoscopy videos with bladder cancer… | Urology / Nephrology | CC BY-SA 4.0 (A (BY-SA)) | Zenodo (403 from this server today): manual download of 4.3 GB | approve |
| 50 | UTHealth Endometriosis MRI Dataset (UT-EndoMRI; Zenodo 15750762) | Obstetrics / Gynecology | Zenodo field CC BY 4.0, plus the description's 'free use exclusively… (B) | Zenodo (403 from this server today): manual download of 8 GB | approve |
| 51 | BAGLS-RT: re-training extension of BAGLS (Zenodo 7113473) | Otorhinolaryngology (ENT) | CC BY 4.0 (A) | Zenodo (403 from this server today): manual download | approve |
| 52 | KiPA22: Kidney Parsing Challenge 2022 (renal cancer CTA) | Urology / Nephrology | CC BY-NC-ND plus a signed data usage agreement (challenge design docu… (C) | Application form and DUA | ask permissionHigh MMBU likelihood, but the licence forbids derivatives. Ask the organizers (Yuting He / Guanyu Yang, Southeast University) for written permission… |
| 53 | Fetal planes and organs (Belciug 2024; Zenodo 14093338) | Obstetrics / Gynecology | CC BY 4.0 (A) | Zenodo (403 from this server today): manual download of 1.1 GB | approve if: Confirm that the released organ masks are expert-made; the related paper labels organs with deep learning plus clustering. |
| 54 | PFUS1: pelvic floor ultrasound segmentation dataset (Universidad de Sevilla; Ze… | Obstetrics / Gynecology | CC BY 4.0 (A) | Zenodo (403 from this server today): manual download of 5.8 GB | approve |
| 55 | ACOUSLIC-AI blind-sweep fetal abdominal circumference (MICCAI 2024; Zenodo 1269… | Obstetrics / Gynecology | CC BY-NC-SA 4.0 (B) | Zenodo (403 from this server today): manual download of 38 GB | approve if: Sample a few frames per sweep to keep the volume small. |
| 56 | EndoVis 2018 Robotic Scene Segmentation and EndoVis 2017 Kidney Boundary Detect… | Urology / Nephrology | EndoVis challenge rules with no named licence (ledger precedent endov… (C) | grand-challenge registration plus signed rules | ask permissionA large GMAI-MMBench share, probably tagged Surgery or Urology. Ask the organizers (Stefanie Speidel, NCT Dresden; Max Allan, Intuitive Surgical) for… |
| 57 | Clinically labelled live, unstained human sperm dataset (Monash; figshare 25621… | Andrology | CC BY 4.0 (A) | Open direct download (figshare, 2.2 GB) | approve if: Read the class names first. Use only the full-agreement and partial-agreement groups. |
| 58 | FeTA fetal brain tissue segmentation (2021/2022 releases) | Obstetrics / Gynecology | Custom terms. Zenodo 4541606 (fetched 2026-11-27): 'The owner of the… (B or C (you…) | Synapse data-access request (https://www.synapse.org/#!Synapse:syn256… | approve if: Needs your ruling. Either these terms give research permission as PROMISE12's did (tier B), or, like the Freiburg set's research wording, they do not… |
| 59 | KPIs 2024: Kidney Pathology Image segmentation challenge (MICCAI 2024) | Urology / Nephrology | CC BY-NC-SA, per the challenge design document (Zenodo 10990462, as q… (B) | Request form to join the KPIs 2024 Data Access Team (https://sites.go… | approve if: Approval time is unknown, so request today. |
| 60 | BTCV-Cervix: MICCAI 2015 Multi-Atlas Labeling Beyond the Cranial Vault, cervix… | Obstetrics / Gynecology | No licence named. Synapse wiki (fetched 2026-11-27): 'Training data w… (unclear (tr…) | Join the challenge on Synapse | ask permissionJoin and read the data-sponsor conditions shown on joining. If they do not cover training and NC weights, ask the organizers (Bennett Landman, Vander… |
| 61 | BAGLS-VF: glottal area and left/right vocal-fold segmentations (Zenodo 19593658) | Otorhinolaryngology (ENT) | CC BY-NC-SA 4.0 (B) | Zenodo (403 from this server today): manual download | approve |
| 62 | A Multi-Class Bone Fracture X-Ray Image Dataset (Daffodil International Univers… | Orthopedics / Rheumatology | CC BY 4.0 (A) | Open direct download (Mendeley Data) | approve |
| 63 | PlaTiF: tibial plateau fracture dataset (Sci Data 2026; Zenodo 18007397) | Orthopedics / Rheumatology | CC BY 4.0 (A) | Zenodo (403 from this server today): manual download of 6 GB (.mat fi… | approve |
| 64 | MTDDH: pelvic X-ray quality and DDH dataset (Sci Data 2025; ScienceDB 10.57760/… | Orthopedics / Rheumatology | CC BY 4.0 (A) | Open (Science Data Bank) | approve |
| 65 | Quality Assessment of Digital Colposcopies (UCI #384) | Obstetrics / Gynecology | CC BY 4.0 (UCI page, as quoted by the OB/GYN researcher) (A) | Open (UCI) | approve |
| 66 | FOCUS: four-chamber ultrasound images for fetal cardiac biometry (Zenodo 145975… | Obstetrics / Gynecology | CC BY 4.0 (A) | Zenodo (403 from this server today): manual download of 61 MB | approve |
| 67 | Laryngoscope8 (Pattern Recognition Letters 2021) | Otorhinolaryngology (ENT) | No licence (GitHub licence field is null; the only download is a Baid… (C) | Baidu Pan | ask permissionThe canonical laryngology diagnosis label space. Ask Li Yin / Mingtao Pei (Beijing Institute of Technology) for permission and a non-Baidu download l… |
| 68 | RAM-H1200: hand radiographs for rheumatoid arthritis (HF TokyoTechMagicYang/RAM… | Orthopedics / Rheumatology | CC BY-NC-SA 4.0 (B) | HF auto-approval gate (WS0 once the ledger row exists) | approve if: Released a month before the cutoff, so MMBU likelihood is low. Check Metadata.xlsx for third-party image sources. |
| 69 | Oral Images Dataset: benign vs malignant oral lesions (Chandrashekar et al.; Me… | Otorhinolaryngology (ENT) | CC BY 4.0 (A) | Open direct download (Mendeley Data) | approve |
| 70 | SegSperm: sperm images for blurry and small object segmentation (Gdańsk Univers… | Andrology | Probably CC BY-NC 4.0 (OpenAIRE harvest). The primary page is bot-pro… (unclear) | Manual browser download (MOST Wiedzy) | approve if: A person reads the MOST Wiedzy page and confirms the licence. This is the only open head-plus-tail sperm segmentation set. |
| 71 | SIPaKMeD Pap smear cells (Plissiti et al. 2018) | Obstetrics / Gynecology (cy… | 'publicly available and it can be used for experimental purposes' wit… (C) | Open download, but use needs written permission | ask permissionA popular 5-class cytology label space. Ask Marina E. Plissiti (University of Ioannina). |
| 72 | Herlev / DTU Pap smear database (smear2005) | Obstetrics / Gynecology (cy… | Citation request only; no licence (C) | Open download, but use needs written permission | ask permissionAsk G. Dounias (MDE-Lab, University of the Aegean). Bundle Cervix93 in the same request. |
| 73 | crossMoDA 2022: vestibular schwannoma and cochlea MRI (Zenodo 6504722) | Otorhinolaryngology (ENT) | The Zenodo field says CC BY 4.0, but the record text says CC BY-NC-SA… (B) | Zenodo (403 from this server today): manual download of 7.8 GB | approve if: Use only the non-London (Tilburg) part; the London part is TCIA VS-SEG, which is already registered. Low marginal value: VS-SEG is trained and ENT st… |
| 74 | H&E bladder urothelial carcinoma vs inflammation histopathology images (Dryad 0… | Urology / Nephrology | CC0 1.0 (A) | Open (Dryad, 68 GB) | approve if: Fetch a slide-grouped subset only, and drop 'invalid'. |
| 75 | Axial CT Imaging Dataset for AI-Powered Kidney Stone Detection (Mendeley fwhytt… | Urology / Nephrology | CC BY 4.0 (A) | Open direct download (Mendeley Data) | approve |
| 76 | Bone Fracture X-ray Dataset: Simple vs Comminuted Fractures (Daffodil Internati… | Orthopedics / Rheumatology | CC BY 4.0 (DataCite), but about one tenth of the comminuted class com… (unclear) | Open direct download (Mendeley Data) | ask permissionAsk the authors for the list of web-sourced files and drop those files. |
| 77 | StructSeg 2019 (radiotherapy structure segmentation, head-neck and thorax CT) | Otorhinolaryngology (ENT) | No licence found (unclear) | Unclear (challenge registration) | ask permissionAsk the organizers for the data terms. A reply before Dec 1 is unlikely. |
| 78 | Primary nasopharyngeal carcinoma MRI with multi-modality segmentation (Zenodo 1… | Otorhinolaryngology (ENT) | CC BY 4.0 (A) | Zenodo (403 from this server today): manual download of 5.7 GB | approve |
| 79 | Maternal-fetal ultrasound planes from low-resource settings in five African cou… | Obstetrics / Gynecology | CC BY 4.0 (A) | Zenodo (403 from this server today): manual download of 43 MB | approve |
| 80 | IARC Cervical Cancer Image Bank (colposcopy) | Obstetrics / Gynecology | Unverified (request form; the page renders only with JavaScript) (C) | Request form | ask permissionThe richest colposcopy attribute labels. Submit the form and confirm the terms allow model training and NC weight release. |
| 81 | Human blastocyst dataset with clinical annotations (Kromp et al. 2023; figshare… | Obstetrics / Gynecology (IV… | CC BY 4.0 (A) | Open direct download (figshare, 624 MB) | approve |
| 82 | BiCervi: cervical cytology image dataset for Pap smear classification (Zenodo 1… | Obstetrics / Gynecology (cy… | CC BY 4.0 (A) | Zenodo (403 from this server today): manual download of 3.2 GB | approve |
| 83 | Temporal-bone CT sets: human inner ear anatomy volume CT (Zenodo 8277159) and h… | Otorhinolaryngology (ENT) | CC BY 4.0 (both) (A) | Zenodo (403 from this server today): manual download of 21.8 GB and 0… | approve |
| 84 | Large-scale annotated dataset for cochlear hair cell detection (HCAT; Zenodo 10… | Otorhinolaryngology (ENT; p… | CC BY 4.0 (A) | Zenodo (403 from this server today): manual download of 4.6 GB | approve |
| 85 | HSMV: human sperm microscopy videos (formerly HSTLI; HF DFL-KamLab) | Andrology | CC BY 4.0 (HF card, per the andrology researcher) (A) | Open (HF, ungated) | approve if: Fetch only the annotated clips; the repository is about 548 GB. Single class. |
| 86 | Sperm chromatin dispersion bright-field images (Mendeley p3ntt2z294) | Andrology | CC BY 4.0 (A) | Open direct download (Mendeley Data) | approve |
| 87 | PENGWIN 2024 Task 1: pelvic fracture fragment segmentation on CT (Zenodo 109274… | Orthopedics / Rheumatology | The Zenodo field says CC BY 4.0, but the challenge paper says CC BY-N… (B) | Zenodo (403 from this server today): manual download of 7.6 GB | approve |
| 88 | Prostate-MRI-US-Biopsy (TCIA, UCLA) | Urology / Nephrology | CC BY 4.0 (TCIA, per the urology researcher) (A) | Open (TCIA, 80 GB) | approve if: Low priority: 80 GB, and the STL surfaces must be converted to masks. |
| 89 | PediaSHF-DX: paediatric supracondylar humerus fracture X-ray benchmark (figshar… | Orthopedics / Rheumatology | CC BY 4.0 (A) | Open direct download (figshare) | approve |
| 90 | A dataset of DDH X-ray images (Fraiwan et al., Jordan; Mendeley jf3pv98m9g v2) | Orthopedics / Rheumatology | CC BY 4.0 (A) | Open direct download (Mendeley Data) | approve |
| 91 | DIOME: Dresden in vivo OCT dataset of the middle ear (OpARA) | Otorhinolaryngology (ENT) | CC BY 4.0 (A) | Open (OpARA, no registration) | approve |
| 92 | Orbit Image Analysis glomeruli WSIs (Dryad fqz612jpc) | Urology / Nephrology | CC0 1.0 (A) | Open (Dryad, 42.6 GB) | approve if: Only if disk allows. Rodent tissue. |
| 93 | CODE: Comprehensive Oral mucosa Database with Explanations (figshare 30550889) | Otorhinolaryngology (ENT) | CC BY 4.0 (figshare, per the ENT researcher) (A) | Open (figshare, 6.3 GB) | approve |
| 94 | Maternal-fetal ultrasound video dataset for intrapartum biometry (Zenodo 176551… | Obstetrics / Gynecology | CC BY 4.0 (A) | Zenodo (403 from this server today): manual download of 1.08 GB | approve if: Same group and label space as JNU-IFM and PSFHS: deduplicate against both before use. |
| 95 | APCData cervical cytology cells (Mendeley ytd568rh3p) | Obstetrics / Gynecology (cy… | CC BY 4.0 (A) | Open direct download (Mendeley Data) | approve |
| 96 | NBI-InfFrames (Zenodo 1162784) and IBSU-1432 (Zenodo 7929648) laryngoscopy fram… | Otorhinolaryngology (ENT) | CC BY-NC 4.0 and CC BY 4.0. IBSU contains the NBI-InfFrames frames, s… (B) | Zenodo (403 from this server today): manual download | approve |
| 97 | SCIAN-MorphoSpermGS (Chang et al. 2017) | Andrology | No licence; download through a request form (C) | Request form | ask permissionAdds 'small' to the head vocabulary. Ask Violeta Chang / Steffen Härtel (Universidad de Chile). Unlikely before Dec 1. |
| 98 | RenSeg-KidneyCT (Mendeley rxfk6t8f6x v2) | Urology / Nephrology | CC BY 4.0 (A) | Open direct download (Mendeley Data) | approve |
| 99 | DaRUS cystoscopy sets: BlaVeS (bladder vessel segmentation) and CystoFold (Univ… | Urology / Nephrology | CC BY 4.0, per the B2FIND harvest of the DaRUS records (verify on DaR… (A) | Open (DaRUS) | approve if: Low priority: tiny, niche label spaces. |
| 100 | Oral Cancer (Lips and Tongue) images (Kaggle shivam17299) | Otorhinolaryngology (ENT) | 'Data files © Original Authors' (no licence) (C) | Kaggle | ask permissionAsk the Kaggle owner. Low priority. |
| 101 | Cervix93 cytology dataset (Phoulady & Mouton) | Obstetrics / Gynecology (cy… | No licence (C) | Open GitHub, but use needs written permission | ask permissionBundle with the Herlev e-mail. Tiny. |

## 5. Rejected and already registered

**Already registered (5):**
- MMOTU OTU_2d and OTU_CEUS (OB/GYN researcher): already registered as mmotu_otu2d and mmotu_ceus, tier C, blocked; there is no data licence, and GitHub issue #8 asking for one has been unanswered since 2026-05-17. The MMOTU permission e-mail was batch-4 item 8…
- PROSTATEx-Seg-HiRes (urology researcher and source-list miner): its images are the registered PROSTATEx images, and prostatex_prostate_gland and prostatex_seg_zones already cover the whole-gland label.
- crossMoDA 2021 (= TCIA Vestibular-Schwannoma-SEG): registered as vestibular_schwannoma_seg. Only crossMoDA 2022's new Tilburg scans are ranked (rank 73).
- KiTS19 / KiTS21 (GMAI-MMBench rows): covered by kits23_segmentation and kits23_histology; KiTS23 contains the KiTS19/21 cases.
- HaN-Seg (named by the ENT researchers as the GMAI-MMBench head-and-neck alternative): registered as hanseg_ct, tier C, blocked (CC BY-NC-ND). Its permission e-mail is draft 6 in docs/permission_emails_2026-11-26.md; whether it was sent is unknown.

**Rejected (53):**
- Hi-LabSpermMorpho (18-class sperm morphology): Not released. The README says the full dataset 'cannot be made publicly available at this moment'.
- SMD/MSS sperm morphology (Medical School of Sfax): No licence; data only 'available on request'.
- Sperm chromatin dispersion instance-segmentation set (Zenodo 21628868): First public on 2026-07-27, after the 2026-06-04 MMBU cutoff. Keep its MSV-OOD role.
- 3D-SpermVid / 3D-SpermFlagella: No classification, detection or segmentation labels; 272 GB.
- VISEM (2019 multimodal sperm videos): Only participant-level regression values, no image labels. VISEM-Tracking (rank 3) covers its frames.
- McCallum DNA-integrity sperm images (figshare 8124932): Only a continuous DNA-fragmentation index (a regression label).
- SDTB testicular-biopsy sperm detection (IEEE DataPort): Behind a paid IEEE DataPort subscription; single class; low MMBU likelihood.
- TesticulUS-Real testicular ultrasound: Real images released with BMVC 2026 (HF card dated 2026-09-04), after the cutoff, and access needs a Ditto account. MSV-OOD candidate only.
- TAT-Det testicular appendage torsion ultrasound: Published 2026-08-09, after the cutoff; files restricted. Keep its MSV-OOD role.
- Kaggle 'Otoscopic Image Dataset' / 'Oto-Endoscopic Image Dataset' (ucimachinelearning): Re-uploads with no provenance, probably compiled from the Chile and Van Akdamar sets.
- Severe pharyngitis smartphone images (Yoo et al. 2020; Mendeley 8ynyhnj2kz): Images scraped from web Q&A sites and Google Images: third-party copyright (the Fitzpatrick17k and fernando2rad precedents).
- AAPM RT-MAC 2019 (TCIA): Under the NIH Controlled Data Access Policy, a credentialed-type access route.
- PDDCA 1.4.1 (MICCAI 2015 head-and-neck CT): No licence text. Its CTs are RTOG 0522 images, which TCIA now holds under the 'NIH Controlled Data Access Policy' (Head-Neck-Cetuximab page, checked 2026-11-27). Same exclusion as AAPM RT-MAC.
- Otoscopic image dataset for ear diseases (IEEE DataPort, Sankhe et al.): Submitted 2026-10-30, after the cutoff, and behind a subscription paywall. MSV-OOD candidate at most.
- Annotated oral cavity images for oral cancer detection, Sri Lanka (Zenodo 10664056): CC BY-NC-ND with restricted access. Kaggle re-uploads are not a legitimate route.
- GIRAFE glottal imaging (Zenodo 13773163): Restricted files with no licence; redundant with BAGLS and Fehling.
- CT-SCOPE paranasal sinus CT (Zenodo 15085103): Restricted, with no licence. NasalSeg covers sinus CT.
- UW Sinus Surgery cadaver/live dataset: Only a repository deposit agreement, no licence; instrument-only labels.
- SegRap2023 (nasopharyngeal carcinoma organs at risk): Signed end-user agreement with no redistribution (tier C). Not feasible before Dec 1.
- VoFoCD vocal fold classification and detection: No data licence (Google Drive link only). Permission is unrealistic in time.
- ThyRLN-PUMCH (recurrent laryngeal nerve in thyroidectomy): Endocrine surgery rather than ENT; 61 GB for a single nerve label; low value.
- Kidney glomeruli ROIs (Zenodo 4299694): Released only as a multicentre test set; it has no training split.
- Endoscopic kidney-stone image sets (Daul / Lopez-Tiro / Ochoa-Ruiz): Not public.
- VCUG-VUR dataset (Kaggle saidulkabir): Images gathered from public web sources: third-party copyright.
- HuBMAP Hacking the Human Vasculature (Kaggle 2023): The rules could not be read and are probably competition-only. The glomerulus label space is covered by HtK and HtHB.
- DHMC kidney cancer histology (Dartmouth): No licence. Its RCC subtypes are already covered by tcga_ut.
- Prostate158: No licence on the Zenodo records. Its label spaces are covered by ProstateX and PI-CAI.
- UMID urine sediment images: No licence. The Rodare UTI set (rank 23) covers the label space.
- QUBIQ 2020/2021 kidney and prostate: No licence; tiny.
- HyKidX-CT kidney stone CT: Published 2026-07-02, after the cutoff. Keep its MSV-OOD role.
- Knee Osteoarthritis Severity Grading Dataset (Chen; OAI-derived; Mendeley 56rmx5bjcr / Ka…: OAI images re-hosted without OAI permission; the OAI DUA forbids passing data to third parties (ledger precedent oaizib_cm_*, blocked). The legitimate route through the NIMH Data Archive is credentialed-type. Digital Kn…
- MURA (Stanford musculoskeletal radiographs): Stanford AIMI agreement: personal non-commercial use only, no distribution, no derivative works (the MRNet and SKM-TEA precedent). The mirrors are unlicensed.
- Bone Fracture Multi-Region X-ray Data (Kaggle bmadushanirodrigo): Contradictory licence fields and a chain of re-uploads of unknown origin. FracAtlas covers the binary label.
- Bone Break Classification Image Dataset (Kaggle pkdarabi): No image source given; probably web-collected.
- Bone Fracture Detection computer-vision project (Kaggle pkdarabi / Roboflow; Zenodo 18492…: Image source undisclosed; possibly derived from MURA.
- RSNA Cervical Spine Fracture Detection 2022: 'You may not share or redistribute a copy of any portion or all of the data in any form' (the RSNA 2024 lumbar precedent).
- BUU-LSPINE (Burapha lumbar spine X-ray): Custom terms behind a request form; the terms could not be read.
- ANFC-THU nailfold capillaroscopy: Academic use only, with a faculty-signed release agreement.
- AASCE 2019 / SpineWeb Dataset 16: No primary terms reachable; regression-only labels.
- AIDA ANKLEFX ankle fractures: Controlled access requiring an institutional data-sharing agreement.
- BoneFract (Mendeley 4cr7f2359x): Published 2026-09-18, after the cutoff. MSV-OOD candidate.
- HBFMID human bone fractures multi-modal (Mendeley xwfs6xbk47, plus its 2026-09 relabelled…: Image source not stated. The Roboflow-style export suggests reused public images.
- BTXRD bone tumour X-ray, centre-1 subset: You declined it on 2026-11-26 (batch-4 item 4k, default 'no'). Centres 2 and 3 are Radiopaedia and MedPix images.
- 5K+ CT images on fractured limbs: The full set is password-protected and available on request only; no licence.
- IVDM3Seg intervertebral disc MRI: No terms found; 16 scans; SPIDER covers the disc label.
- AV-DDH acetabular index dataset: Continuous angles on augmented images only.
- HUSJA UA femoral fracture (IEEE DataPort): Paid subscription; low MMBU likelihood.
- Shoulder implant manufacturer classification (UCI #517): Part of the images come from third-party websites (the UW shoulder site and manufacturers); images are at most 250 px.
- PCOSGen ultrasound dataset: Images collected from YouTube, ultrasoundcases.info and Kaggle: third-party copyright (the fernando2rad precedent).
- Kaggle 'Ovarian Ultrasound Image Dataset' (ucimachinelearning): An aggregator re-upload with no primary source; class counts suggest augmentation.
- Meir Medical Center ovarian transvaginal ultrasound (Zenodo 20383744): Published 2026-09-25, after the cutoff. Keep its MSV-OOD role.
- FUSEP early-pregnancy ultrasound benchmark: Released 2026-08, after the cutoff, and limited to 'research purposes only'. MSV-OOD candidate at most.
- ISBI 2014/15 overlapping cervical cytology (OCCIS): Mostly synthetic images; no terms found.

## 6. Coverage gaps

No public dataset was found for:
- MMBU's early-pregnancy transvaginal ultrasound source (the Fig. 2 Gynecology thumbnails).
- ENT: nasal endoscopy, adenoid X-ray, FEES.
- Urology / nephrology:
- kidney-stone ureteroscopy and stone type;
- urine cytology (Paris System);
- KUB X-ray, VCUG and hydronephrosis ultrasound (only scraped sets exist);
- renal biopsy IF/EM and transplant pathology.
- Andrology: human testicular histology; testis or scrotal ultrasound released before the cutoff.
- Orthopedics / rheumatology:
- joint ultrasound and synovitis;
- labelled nailfold capillaroscopy;
- hand and hip osteoarthritis outside OAI/MOST;
- ankle fractures;
- hip-fracture subtypes (HUSJA exists but is paywalled). GMAI-MMBench sources in these domains that remain blocked:
- Knee OA (Chen/OAI, 150 cases).
- HaN-Seg (registered, no-derivatives).
- PDDCA and AAPM RT-MAC (NIH controlled access).
- KiPA22 (no-derivatives plus DUA).
- EndoVis 2018 RSS and 2017 KBD (challenge rules).
- Intel-MobileODT (competition-only).
- No terms found: StructSeg 2019, Herlev, Cervix93, OCCIS, BTCV-Cervix.
- IVDM3Seg and 5K+ CT limbs. Pages I could not read from here:
- Kaggle rules (PANDA, HuBMAP HHV).
- Kaggle dataset pages: the OtitisMediaKPJ version history, UNIFESP, and the licence field of the BAGLS mirror. The Kaggle public API returned 404 without credentials, and I did not use the team token.
- grand-challenge pages (KiPA22, EndoVis, StructSeg).
- The bot-protected SegSperm page.
- The AI Studio download flow, which needs a login. Details to check at adapter time:
- SVIA annotation class names; EVISAN XML classes; Monash class names; HMHSSP crop count.
- Whether the Chile ear archive marks the paper's 720/160 split.
- Which file holds the VerSe'19 fracture grades.
- Whether CTPelvic1K's KiTS19 and MSD Task10 masks fall inside those sources' official training splits.
- The source column in RAM-W600's Metadata.xlsx.
- Whether PSFHS overlaps JNU-IFM. Domain tagging:
- Cytology, histology and embryology sets (SIPaKMeD, Herlev, BiCervi, APCData, blastocyst, glomeruli, bladder H&E) will probably count under Pathology or Biology, not OB/GYN or urology.
- MMBU's Fig. 2 'Gynecology/Segmentation' thumbnail is a breast ultrasound, so breast ultrasound may count as Gynecology. That is outside this brief; whoever owns breast data should check it. Other notes:
- Two open-licence candidate-pool rows were not screened by any researcher: UAAL upper-airway landmarks and Spiner spiral-ganglion neurons, both ENT-adjacent.
- Bowen colposcopy: a search snippet says its Data in Brief article is CC BY-NC 4.0, while the ledger records the Mendeley data licence as CC BY 4.0. The data licence governs, but a one-minute re-check is cheap.
- The Zenodo 403 affects about 40 of the 101 ranked rows. The block lifted once before, on 2026-11-26 at 17:30.
- The Mendeley public API returned 502 today, but the Mendeley pages, figshare, OSF, TCIA, Rodare, Dataverse and the VerSe S3 bucket all answer this server.

## 7. Checklist (answer "defaults" or change items)

1. Approve the ranks 1-25 marked "approve" (MHSMA, HuSHeM, VISEM-Tracking, SMIDS, VerSe'19/'20, Chile ear set, Digital Knee X-ray, CystoDS, EBTC, BAGLS, CE-NBI, JNU-IFM, SVIA, OtoMatch, kidney-stone ultrasound, AnnoCerv, FASSD, Rodare urine microscopy)? [default: yes]
2. Approve, under the stated conditions: CTPelvic1K (datasets 6-7 plus masks for registered sources' training cases only), Open Kidney Ultrasound (form today), HtK (the 15 public-training WSIs only), RAM-W600 (internal-site images only), RSNA Bone Age (binned-age answer convention; tier B terms)? [default: yes]
3. PANDA (350-410 GB; Kaggle data clause unread; you rejected the PAR prostate WSIs on 2026-10-18 because slide-level grades are invisible at 512 px)? [default: no]
4. RUS-CHN (CC0 declared by an individual uploader, image provenance not stated)? [default: no]
5. Ranks 26-101 marked "approve": process them as batch 5b in rank order after batch 5a, as far as time allows before the data round closes? [default: yes]
6. Ranks 26-101 marked "approve if": approve where the condition is a check I can do myself (counts, subsets, splits); bring back the rest? [default: yes]
7. INTELKAMAT (30) and OtitisMediaKPJ (31) stay MSV-OOD evaluation sets rather than training data? [default: keep them in MSV-OOD]
8. FeTA's "research and education" terms: tier B or C? [default: C, skip]
9. Tier C permission e-mails (section 2.3)? [default: none now]
10. Make the Hugging Face repo jvv7/mmbu-user private before any more data goes through it? [required: it is public with an apache-2.0 README, and three datasets already there forbid redistribution]
11. Zenodo: a teammate downloads the five priority records of section 2.2 from another network? [default: yes; otherwise I retry from the server]
