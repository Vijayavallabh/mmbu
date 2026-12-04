# Coverage gaps: new public datasets for MMBU's weakest cells (MRI, orthopedics, radiology-labelled, EM, fluorescence, ultrasound, ENT, OB/GYN, infectious disease, nephrology, rheumatology, hematology, cell biology)

Research run 2026-12-03/04. Read-only on the repo. Benchmark evidence comes from the papers only; no benchmark data, dev data or `umap_points.js` was opened. Repo state checked: 493 registry YAMLs (406 datasets in v9.1), 493 ledger rows (456 approved, 22 blocked, 14 rejected, 1 pending), 795 rows in `data_engine/registry/candidates.csv`, and 103 coverage rows (54 trained, 34 missing, 15 blocked). "Absent" below means the name was found in neither the registry YAML headers nor candidates.csv. Some of these names appear only in another entry's notes.

## Q1. Which source datasets did the benchmarks that MMBU draws on use for these modalities and domains?

### Takeaway
GMAI-MMBench is the strongest lineage signal for MRI, ultrasound, ENT and radiology sources, and Micro-Bench is the strongest for EM, fluorescence and cell biology. Both share authors with MMBU, and MMBU states that it overlaps GMAI-MMBench images. GMAI-MMBench lists about 38 MRI source rows, and 18 of them are absent from our registry and candidates. Micro-Bench lists 25 sources, and 7 are not registered. Two of those 7 (Wong 2022 and the Wu 2023 cryo-ET set) are not even candidates. OmniMedVQA adds almost nothing new in the target cells.

### Cited Findings
**MMBU paper (arXiv 2606.06696)**
- Inclusion criteria were: (i) publicly accessible with clear licensing, (ii) high-quality images, (iii) human-generated labels, and the dataset must support classification, detection or segmentation. "To avoid data contamination, we excluded datasets frequently used to train medical VLMs (e.g., literature-derived datasets)." — [MMBU §3.1](https://arxiv.org/abs/2606.06696)
- Selection ran in three rounds: experts picked 122 datasets; a discovery agent searched Zenodo, Kaggle, Papers with Code and Hugging Face and found 1.2K more candidates; experts filtered these to 440, of which 410 were selected. — [MMBU §3.1](https://arxiv.org/abs/2606.06696)
- "The private subset additionally includes sources with licensing restrictions." The public set has 3,162 hard items and the private set 9,303. — [MMBU §3.4](https://arxiv.org/abs/2606.06696)
- Authors include Jin Ye, Zhongying Deng and Junjun He, who are also GMAI-MMBench authors. They also include Lozano, Nirschl, Burgess, Zhang and Yeung-Levy, who are Micro-Bench authors. — [MMBU p.1](https://arxiv.org/abs/2606.06696); [GMAI-MMBench p.1](https://arxiv.org/abs/2408.03361); [Micro-Bench p.1](https://arxiv.org/abs/2407.01791)
- Fig. 13 has one panel per submodality, 35 in all. The EM panels are only Scanning EM and Cryo-ET (no TEM panel); MRI has only "Structural MRI"; ultrasound has 3D, B-mode and Color Doppler. Fig. 9 shows 17 domains: Biology, Oncology, Gastroenterology, Surgery, Ophthalmology, Radiology, Gynecology, Pulmonology, Orthopedics, Urology, Neurology, Hematology, Infectious Disease, Pathology, Dermatology, Otolaryngology and Andrology. — [MMBU Figs. 9 and 13](https://arxiv.org/abs/2606.06696)
- Team record: "all NC sources are hidden-only", and "submodality totals are multiples of 30 ... ≈5 hidden items per class and ≈23 per source dataset". — `/home/prachh/v/mmbu/MMBU_PLAN.md` §2

**GMAI-MMBench Table 4 (284 datasets: 268 public, 16 in-house)** — [arXiv 2408.03361, Supplement B, pp. 30-35](https://arxiv.org/abs/2408.03361)
- MRI rows: AAPM RT-MAC 2019 (T2), ACDC 2017, AMOS 2022, ATLAS 2023 (T1, liver), AtriaSeg 2018 (LGE), Brain-Tumor-Progression, BraTS 2020, BraTS 2021, BraTS-TCGA-GBM, BraTS-TCGA-LGG, CHAOS, CMRxMotion 2022, EMIDEC 2020, HeartSegMRI, HVSMR 2016, ISPY1-Tumor-SEG-Radiomics (DCE), IVDM3Seg (fat/water/in-phase/opposed-phase), IvyGAP-Radiomics, LAScarQS 2022, Longitudinal MS Lesion Segmentation Challenge, M&Ms-2, MM-WHS 2017, MSD-Heart, MSSEG 2008, MSSEG 2016, MyoPS 2020, PI-CAI, PROMISE 2009, PROMISE 2012, PROSTATEx-Seg-HiRes, QIN-PROSTATE-Repeatability, RadImageNet, RHUH-GBM, "RUS-CHN SAML" (T2), SPPIN2023, STACOM SLAWT 2016, UCSF-PDGM and UW-Madison GI Tract.
- Ultrasound rows: BUSI, CETUS 2014 (3D), Curious 2022 (3D), DDTI, Ultrasound Nerve Segmentation and RadImageNet.
- Microscopy rows in hematology, infectious disease and cell biology: Bacteria Detection with Darkfield Microscopy, BioMediTech, Blood Cell Images, BloodCell from Heywhale, Bone-Marrow-Cytomorphology, C-NMC 2019 / Leukemia Classification, Cervix93, HPA Single Cell Classification, Malaria from Heywhale, MHSMA, OCCISC overlapping cervical cytology, SegPC-2021 and Malignant Lymphoma Classification.
- X-ray rows in orthopedics, rheumatology and infectious disease: Knee Osteoarthritis Dataset with Severity Grading, RSNA Pediatric Bone Age, RUS-CHN, TCB Challenge, CRASS12, JSRT, NODE21, Pulmonary Chest X-Ray Abnormalities (x2), CoronaHack, COVID-19 Radiography Database, COVIDx CXR-4, COVIDGR, Covid-19 Image Dataset, COVID19 with Pneumonia and Normal Chest X-ray (PA), and SIIM-FISABIO-RSNA.
- Head and neck, nephrology, OB/GYN and spine (CT or endoscopy): PDDCA, StructSeg 2019, HaN-Seg, PitVis, KiPA 2022, KiTS 2019/2021, Kidney Boundary Detection, BTCV-Cervix, Intel & MobileODT Cervical Cancer Screening, CTSpine1K, CTPelvic1K, VerSe 2019/2020, RibFrac2020 and 5K+ CT Fractured Limbs.
- Departments include Hematology, Infectious Diseases, Nephrology and Hypertension, Obstetrics and Gynecology, Orthopedic Surgery, Otolaryngology and Sports Medicine. — [GMAI-MMBench Table 6](https://arxiv.org/abs/2408.03361)

**OmniMedVQA Tables 8-9 (73 datasets)** — [arXiv 2402.09181, pp. 10-11](https://arxiv.org/abs/2402.09181)
- Rows in the target cells: Br35H (MR), BCNB (MR), Knee Osteoarthritis (X-ray), RUS CHN, Mura, Pulmonary Chest Shenzhen and MC, Chest X-Ray PA, CoronaHack, Covid-19 tianchi, Covid19 heywhale, COVIDGR, COVIDx CXR-4, MINIJSRT, NLM Malaria, Blood Cell, ALL Challenge, HuSHeM, MHSMA, Cervix93, BioMediTech, RadImageNet, and "3D Modality (MR, CT), partially open".

**Micro-Bench Table 3 (25 perception sources)** — [arXiv 2407.01791, Table 3, p. 17; refs pp. 12-13](https://arxiv.org/abs/2407.01791)
- Sources and stated licences: Acevedo 2020 (CC BY 4.0); PCST contour, eccentricity and texture (CC BY 4.0); Colocalization benchmark (CC BY-NC-SA 3.0); "EMPIAR SBF-SEM" (CC0, five URLs, not named in the text); BBBC048 bright-, dark- and epifluorescence (CC BY-NC-SA 3.0); CellCognition Golgi, H2B and Mt ("Attribution"); Pap Smear 2019 (CC BY 4.0); ICPR2020 Pollen ("Non-commercial"); Jung 2022 (CC BY-NC 4.0); Kather 2016 and 2018 (CC BY 4.0); Nirschl 2018 (CC BY 4.0); OpenCell (CC BY 4.0); GlaS ("Non-commercial"); Tang 2019 (CC BY 4.0); Wong 2022 (CC BY 4.0); Wu 2023 (CC BY-SA 4.0); and "Fluorescence Cells & Structures" (new data released only inside uBench).
- Wu 2023 is "CryoET reveals organelle phenotypes in huntington disease patient iPSC-derived and mouse primary neurons" (Nat. Commun. 14:692). Its co-authors include Sanket Gupte and Serena Yeung. It feeds the tasks "Mitochondrial morphology (CET)" and "Mitochondria segmentation in CryoET images" (256 images). — [Micro-Bench ref 65, Fig. 10, Table 12](https://arxiv.org/abs/2407.01791)
- The EM classification task "Organisms and structures in electron microscopy images" has 833 images. — [Micro-Bench Table 12](https://arxiv.org/abs/2407.01791)

### Inferences
- MMBU shares authors with GMAI-MMBench and with Micro-Bench and states the GMAI overlap. The public GMAI and Micro-Bench sources in the weak cells are therefore the best-evidenced unregistered MMBU candidates, better than any discovery-only find.
- MMBU's EM taxonomy has no TEM panel, so TEM-only sets (the TEM virus candidate, AimSeg) are less likely MMBU sources than SBF-SEM, FIB-SEM or cryo-ET sets.
- The team records that NC sources are hidden-only, and the paper says restricted-licence sources are private-only. GMAI MRI sources under NC or registration terms (ATLAS 2023, M&Ms-2, MM-WHS, MyoPS) would therefore score only on the hidden set. The public dev aggregates cannot show whether they help.

### Gaps
- The five EMPIAR SBF-SEM accessions in Micro-Bench are not named in the paper. Our registry holds four EMPIAR accessions (10994, 11464, 11759, 11831). The fifth cannot be identified without opening uBench, which is not allowed.
- The paper does not resolve the GMAI rows "HeartSegMRI", "PROMISE 2009" and "RUS-CHN SAML (T2 MRI)" to a host.
- The MMBU paper names only one source dataset (Bone-Marrow-Cytomorphology). Every other source attribution is inference.

## Q2. Which candidates are already covered, and what is genuinely new?

### Takeaway
Most famous sets are covered, but GMAI's MRI segmentation challenges are a large blind spot. Neither the registry nor candidates.csv holds AAPM RT-MAC, ATLAS 2023 (liver), AtriaSeg, Brain-Tumor-Progression, CMRxMotion, ISPY1-Tumor-SEG-Radiomics, IVDM3Seg, IvyGAP-Radiomics, LAScarQS, the ISBI-2015 longitudinal MS set, M&Ms-2, MM-WHS, MSSEG-2016, MyoPS, QIN-PROSTATE-Repeatability, SPPIN, SLAWT or UW-Madison GI. Also absent are CETUS and Curious (3D US), CRASS12, KiPA, CTSpine1K, PDDCA, StructSeg, SegTHOR, the GMAI darkfield-bacteria set, OCCISC, Intel-MobileODT, Wong 2022, Wu 2023, and several discovery finds: Chula-ParasiteEgg-11, Dataset for Fetus Framework, ScopeMRI, DMID-ESD, the Polat eardrum set, UroCell and the CryoET Data Portal.

### Cited Findings
- Cross-check result. Absent from both registry and candidates: every GMAI MRI source listed in the takeaway, plus CETUS, Curious 2022, CRASS12, KiPA, CTSpine1K, PDDCA, StructSeg, SegTHOR, SEG.A/AVT, the darkfield-bacteria set, OCCISC, Intel-MobileODT, Wong 2022 and Wu 2023. — local check of `/home/prachh/v/mmbu/data_engine/registry/datasets/*.yaml` and `/home/prachh/v/mmbu/data_engine/registry/candidates.csv` (2026-12-04)
- Candidates in candidates.csv that are not registered:
  - GMAI or Micro-Bench sources: DDTI (unclear licence), Kaggle Ultrasound Nerve (competition rules), Knee OA Chen 2018 (CC BY 4.0, "Derived from OAI images"), Br35H ("Data files © Original Authors"), Cervix93 (unclear), IICBU lymphoma (unclear), GlaS (unclear; "SA-Med2D marks it non-distributable"), Pollen13K (unclear), Jung 2022 (unclear), Tang 2019 (CC BY 4.0, Zenodo 1470797, official train/val/hold-out), Nirschl 2018 idr0042 (CC BY 4.0), PitVis (CC BY-NC-SA 4.0), MURA, SIIM-ACR, NODE21 (CC BY-NC-ND 4.0) and the COVID CXR sets.
  - Other unregistered candidates in the target cells: BTXRD (CC BY 4.0), Multi-Disorder Lumbar Spine (CC BY 4.0, 6 classes), ACL-PCL knee MRI (CC BY 4.0, 4 classes), Lumbar VCFs (CC BY 4.0), Soft-Tissue-Sarcoma TCIA (CC BY 3.0), MSTT-199 (CC0), HBFMID (CC BY 4.0, official split), TBX11K (CC BY-NC-SA 4.0, official split), Plasmodium/Trypanosoma/Babesia (CC BY 4.0, 9 classes), Tryp (CC BY 4.0), Chula RBC-12 ("other-open"), OpenOrganelle (CC BY 4.0, 35 classes), CEM-MitoLab (CC0), EMPIAR-10982 (CC0), MitoEM 2.0 (CC BY 4.0, may postdate MMBU) and TEM virus (CC BY 4.0, 22 classes, official split). — `/home/prachh/v/mmbu/data_engine/registry/candidates.csv`
- Already covered (registered): ACDC, AMOS, BraTS 2021 (+MSD Task01), CHAOS, EMIDEC, HVSMR, MSD Heart, PI-CAI, PROMISE12, PROSTATEx, RHUH-GBM, UCSF-PDGM, BUSI, CAMUS, RSNA bone age, RUS-CHN, NIH CXR, ChestX-Det, Bone-Marrow-Cytomorphology, C-NMC, SegPC, HuSHeM, MHSMA, HaN-Seg, KiTS, EndoVis17 KBD, BTCV-Cervix, Herlev, CTPelvic1K, VerSe, RibFrac and 5K+ CT, plus these Micro-Bench sources: PBC/Acevedo, PCST, CBS (all images dropped by hash hits), BBBC048, CellCognition, Hussain LBC, Kather 2016/2018 and OpenCell. — registry YAML headers (cross-check above)
- Blocked or excluded, with no change found: RadImageNet, BraTS-TCGA-LGG (via `lgg_mri_segmentation`, rejected for NIH controlled access), MIAS and TCB (GMAI-heavy drop), BioMediTech (rejected), Blood Cell Images (`blood_cell_images_mooney`, blocked chain of title), HPA SCC 2021 (blocked), VinBigData (credentialed) and the CT-ICH PhysioNet set (`excluded_credentialed`). — `/home/prachh/v/mmbu/docs/license_ledger.csv`; `/home/prachh/v/mmbu/configs/denylist.yaml`; candidates.csv
- Round 5 already handled: BraTS-PEDs (CBTN route), PCST, Bass 2P, MiniVess, mouse-embryo HFU, Freiburg specular, Caco-2, BBBC005, CoNSeP, and e-mails C1-C16. It recorded the transvaginal early-pregnancy source as NO ("No public dataset matches"). — `/home/prachh/v/mmbu/docs/manual_downloads_round5_2026-12-01.md` §B-D
- Possible overlaps:
  - `hntsmrg2024_gtv` notes say AAPM RT-MAC (MD Anderson T2 MRI, 55 patients) "may include some of the same patients", so hash-dedup and a shared holdout_namespace are needed. — `/home/prachh/v/mmbu/data_engine/registry/datasets/hntsmrg2024_gtv.yaml`
  - The MSSEG and ISBI-2015 names appear only in `ms3seg_brain_wmh` notes. — same check

### Inferences
- The candidates.csv backlog already covers most "open, CC BY" discovery-style sets in ortho/spine MRI, infectious disease and hematology. The new information this sweep adds is mainly:
  - the GMAI MRI challenge sources, which are absent from candidates;
  - the two Micro-Bench sources not in candidates (Wong 2022, Wu 2023);
  - a handful of discovery finds in cells the candidates do not reach: first-trimester OB ultrasound, helminth eggs, darkfield spirochaetes, shoulder MRI, cryo-ET organelles and a Turkish otoscopy set.

### Gaps
- The cross-check matches names and URL tokens, so a dataset registered under a very different name could be missed. Every "absent" verdict was spot-checked by name, but not by every alias.

## Q3. Ranked list of new candidates for the weak cells: licence tier, official split, access path, size, classes, relevance and time to obtain

### Takeaway
The best points per day come from four groups:
1. ATLAS 2023 liver MRI: GMAI source, CC BY-NC-SA, registration only.
2. M&Ms-2: GMAI source, from organizers who already gave us clause-1 approval for M&Ms.
3. The cheap open discovery sets: Dataset for Fetus Framework (CC BY 4.0) and Chula-ParasiteEgg-11 (MIT).
4. The cardiac and H&N GMAI MRI sets behind registration or e-mail: MyoPS, CMRxMotion, AAPM RT-MAC, MM-WHS.

Outside the listed cells, the unregistered Micro-Bench sources (Wong 2022, Tang 2019, Nirschl 2018) probably have the highest per-day yield of anything found.

### Cited Findings (per candidate)
**GMAI MRI sources (absent from registry and candidates)**
- **ATLAS 2023 (liver HCC, contrast-enhanced MRI)**
  - Licence CC BY-NC-SA 4.0; datasets "only available to registered users" at atlas-challenge.u-bourgogne.fr. — [ATLAS dataset page](https://atlas-challenge.u-bourgogne.fr/dataset); [Quinton et al., Data 2023](https://doi.org/10.3390/DATA8050079)
  - 90 patients, with liver and liver-tumour masks; 60 training (with `patient_info_train.json`) and 30 test.
- **M&Ms (University of Barcelona) agreement**
  - Text: "research purposes only"; non-academic use is case by case; "YOU MAY NOT DISTRIBUTE, PUBLISH, OR REPRODUCE A COPY"; no derivative works "with the exception of works in agreement with the clause number 2". — [M&Ms data use agreement](https://www.ub.edu/mnms/documents/data_use_agreement.pdf)
  - Our `mnms_pathology` and `mnms_structures` rows are tier C with "Written clause-1 approval for non-academic research use from the M&Ms organizers, received ... on 2026-11-28". — `/home/prachh/v/mmbu/docs/license_ledger.csv`
- **MyoPS 2020**
  - 45 training patients with LGE, bSSFP cine and T2 sequences and ground truth (180 .nii.gz files); 25 test patients whose ground truth is not released.
  - Structures: "left ventricular blood pool, right ventricular blood pool, left ventricular myocardium, edema, and infarction".
  - Download is a Baidu link with extraction code. The data page states no licence. — [MyoPS data page](https://zmiclab.github.io/zxh/0/myops20/data1.html)
  - The homepage requires agreeing to conditions and signing a registration form. — [MyoPS 2020 home](https://zmiclab.github.io/zxh/0/myops20)
- **MM-WHS 2017**
  - "The Recipient(s) commit to not disseminate the Data to any third party"; the signed agreement goes to mmwhs_challenge@163.com, then the data come from a Mega link.
  - 120 multi-modality cardiac images. Maintenance has ended. — [MM-WHS page](https://zmiclab.github.io/zxh/0/mmwhs/)
- **CMRxMotion 2022**
  - 320 CMR cine series from 40 healthy volunteers under breathing protocols.
  - Tasks: image-quality assessment and segmentation. — [CMRxMotion results paper](https://arxiv.org/html/2507.19165v1); [arXiv 2210.06385](https://arxiv.org/abs/2210.06385)
  - Synapse project syn32407769; licence not found. — [Leiden thesis link](https://scholarlypublications.universiteitleiden.nl/access/item%3A3629583/view)
- **AAPM RT-MAC 2019 (TCIA)**
  - 55 T2 MRI cases from MD Anderson, contoured for left/right submandibular gland, left/right parotid, and left/right lymph-node levels II and III.
  - Licence status conflicts. Newer TCIA pages require a signed TCIA Restricted License Agreement (face-reconstruction risk); older pages say CC BY 3.0. — [TCIA wiki](https://wiki.cancerimagingarchive.net/x/xxklAw); [Cardenas et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7322982)
- **Brain-Tumor-Progression (TCIA)**
  - 20 GBM patients with two MRI exams each.
  - Same licence conflict: newer pages say Restricted License Agreement, older ones CC BY 3.0. — [TCIA wiki](https://wiki.cancerimagingarchive.net/display/Public/Brain-Tumor-Progression)
- **QIN-PROSTATE-Repeatability (TCIA)**
  - Manual segmentations of "total prostate gland, peripheral zone ..., suspected tumor and normal regions".
  - Described as "limited access", later "embargo lifted"; no licence name found. — [TCIA wiki](https://wiki.cancerimagingarchive.net/x/jYDTB); [IDC collection page](https://portal.imaging.datacommons.cancer.gov/collections/qin_prostate_repeatability)
- **IVDM3Seg**
  - 16 multimodal 3D MRI scans (in-phase, opposed-phase, fat, water) from 8 subjects at two stages, with manual intervertebral-disc segmentations.
  - Licence not found; project site ivdm3seg.weebly.com. — [IVD-Net paper](https://arxiv.org/pdf/1811.08305)
- **SPPIN 2023 (pediatric neuroblastoma, multi-modal MRI)**
  - Training: 78 MRI sets from 34 patients. Final test: 18 sets from 9 patients.
  - Training data came "after signing a data release form" and stay "available upon request with the corresponding author". — [SPPIN results paper](https://arxiv.org/pdf/2505.00369); [PMC12649702](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12649702/)
- **KiPA22 (CT, nephrology)**
  - 70 training cases, 30 closed-test and 30 open-test; kidney, tumour, artery and vein; access by application form; licence not found. — [kipa22.grand-challenge.org](https://kipa22.grand-challenge.org/); [Zenodo 6361938](https://zenodo.org/records/6361938)

**Micro-Bench sources not registered**
- **Wong 2022 (amyloid-beta, IHC)**
  - 100,495 annotations on 20,099 candidate amyloid-beta neuropathologies from three institutions and five experts.
  - The authors release dataset, code and weights "openly and without restriction" via GitHub keiserlab/consensus-learning-paper and OSF xh2jd. Micro-Bench lists CC BY 4.0. — [bioRxiv preprint](https://www.biorxiv.org/content/10.1101/2021.03.12.435050v2.full.pdf); [PMC9052651](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9052651/); [Micro-Bench Table 3](https://arxiv.org/abs/2407.01791)
- **Wu 2023 (cryo-ET, Huntington disease neurons)**
  - Tomograms are deposited in EMDB: EMD-29083 (WT mouse neuron mitochondria), EMD-29084 (BACHD-dN17), EMD-29207 (BACHD) and EMD-29210 (HD patient iPSC Q109). No EMPIAR deposit or segmentation release was found. — [PMC9908936](https://pmc.ncbi.nlm.nih.gov/articles/PMC9908936); [EMD-29083](https://www.ebi.ac.uk/emdb/EMD-29083)

**Discovery finds (no benchmark link)**
- **Chula-ParasiteEgg-11** (Zenodo record 15866298, 2025-07-11)
  - Licence field "MIT License". Files: `Chula-ParasiteEgg-11.zip` 9.1 GB, `Chula-ParasiteEgg-11_test.zip` 2.4 GB, `test_labels_200.json`.
  - 11 classes, 1,000 images each: Ascaris lumbricoides, Capillaria philippinensis, Enterobius vermicularis, Fasciolopsis buski, Hookworm egg, Hymenolepis diminuta, Hymenolepis nana, Opisthorchis viverrine, Paragonimus spp, Taenia spp. egg, Trichuris trichiura. — [Zenodo 15866298](https://zenodo.org/records/15866298)
  - Box labels; ICIP 2022 challenge with 13,750 images in total. — [ICIP 2022 challenge paper](https://arxiv.org/pdf/2208.06063)
  - IEEE DataPort lists "Creative Commons Attribution". — [IEEE DataPort](https://ieee-dataport.org/node/8959)
  - The registry and candidates hold no helminth or parasite-egg entry (local grep).
- **Dataset for Fetus Framework** (Mendeley n2rbrb9t4f, 2022-09-21, Shenzhen People's Hospital)
  - Licence CC BY 4.0. 1,528 2D sagittal first-trimester images (11-14 weeks) from 1,519 women, plus an external 156-image test set from the Longhua branch.
  - Nine annotated structures: thalami, midbrain, palate, 4th ventricle, cisterna magna, nuchal translucency, nasal tip, nasal skin and nasal bone. Images are used for standard vs non-standard plane classification. — [Mendeley n2rbrb9t4f](https://data.mendeley.com/datasets/n2rbrb9t4f/1)
- **ScopeMRI (shoulder MRI, University of Chicago)**
  - 586 MRIs (335 standard, 251 arthrograms) from 546 patients, with binary labels for Bankart lesion, SLAP tear, posterior labral tear and rotator-cuff tear, taken from arthroscopy.
  - Initial split 410 train / 59 validation / 117 test. Deposited at MIDRC; "exact access instructions are found in the code repository". — [arXiv 2504.20405](https://arxiv.org/abs/2504.20405); [code repository](https://github.com/sahilsethi0105/scope-mri/)
- **DMID-ESD (darkfield, erythrocytes and spirochaetes)**
  - 11,794 annotated images; "freely available for non-commercial use on figshare". — [Stevens research portal](https://researchwith.stevens.edu/en/publications/dmid-esd-a-benchmark-darkfield-microscopy-image-dataset-for-eryth/)
  - The GMAI source "Bacteria detection with darkfield microscopy" is a Kaggle set of "masked images of spirochaetes mixed with red blood cells" made for a Heilbronn University bachelor thesis; its licence was not found. — [CEUR-WS Vol-3611 paper 22](https://ceur-ws.org/Vol-3611/paper22.pdf)
- **Polat "eardrum.zip"** (figshare 13648166, 2021)
  - The license field is null (API). 282 otoscope images from Van Akdamar Hospital, Turkey: normal 154, AOM 69, earwax 21, myringosclerosis 4, tympanostomy tubes 2, CSOM 14, otitis externa 18. — [figshare API record](https://api.figshare.com/v2/articles/13648166)
  - A 2024 study compared three public otoscopy sets (Chile 880, Ohio 454, Türkiye 956) and found near-duplicates in 61% of the Chile set. — [PMC10967373](https://pmc.ncbi.nlm.nih.gov/articles/PMC10967373)
- **IEEE DataPort "Otoscopic image dataset for ear diseases"**
  - CC BY 4.0, but a "Standard Dataset" that needs a paid subscription. 600 images in 14 classes; created 2026-10-30, after MMBU. — [IEEE DataPort](https://ieee-dataport.org/documents/otoscopic-image-dataset-ear-diseases)
- **CryoET Data Portal (CZ Imaging Institute)**
  - Licence CC0, including annotations; served from AWS Open Data. — [AWS registry](https://registry.opendata.aws/cryoet-data-portal/)
  - More than 15,000 tomograms from about 300 datasets, partially annotated. Membrane segmentations exist for all datasets; only about 5% of tomograms carry molecular annotations. — [portal docs](https://chanzuckerberg.github.io/cryoet-data-portal/stable)
- **UroCell (FIB-SEM of urothelial cells)**
  - Five annotated 256³ sub-volumes (organelles including mitochondria, lysosomes/endolysosomes, Golgi and fusiform vesicles). — [torch-em UroCell docs](https://constantinpape.github.io/torch-em/torch_em/data/datasets/electron_microscopy/uro_cell.html); [Mekuč et al. 2020](https://unpaywall.org/10.1016%2Fj.compbiomed.2020.103693)
  - CC BY 4.0 is stated only by a Hugging Face mirror, which is unverified. — [mirror page](https://huggingface-bo5.pages.dev/datasets/Angelou0516/UroCell)
- **CHAMMI** mixes licences: WTC-11 under a research use agreement, HPA under CC BY 3.0 and Cell Painting under CC0. CHAMMI-75 is CC BY 4.0 on AWS. — [CHAMMI paper](https://arxiv.org/pdf/2310.19224); [AWS CHAMMI](https://registry.opendata.aws/chammi/)
- **Searches that found no usable new dataset:**
  - Rheumatoid-arthritis joint ultrasound: no public download found.
  - Shoulder MRI: apart from ScopeMRI, only a CC BY-NC-ND thesis. — [Weber thesis, Zenodo](https://zenodo.org/records/6397738/files/Thesis%20Stefan_Weber_V1.0_lic.pdf)

### Inferences: ranked list (expected hidden items gained per day of effort)
Heuristic, to be adjusted by the report writer:

E[items] = P(source) × 23 × 0.4 + (1 − P) × spillover

- 23 is the team's ≈23 hidden items per source dataset.
- 0.4 is an assumed accuracy uplift once native labels are trained.
- Spillover is 0.5-2 items from shared label vocabulary.
- P(source) priors: Micro-Bench source 0.6; GMAI public source with a clear licence 0.35-0.4; GMAI source with unclear terms 0.25 (MMBU's experts dropped "unclear licensing"); no benchmark link 0.08-0.15.
- Days are wall-clock days to register, stamp, download and build. Zenodo returns HTTP 403 to the server, so Zenodo files need a user download.

**A. New datasets in the weak cells (absent from registry and candidates)**

| Rank | Dataset (cell) | Evidence | Licence → tier | Official train split | Access, size, days | Classes (native vocabulary) | E[items] / days ≈ per day |
|---|---|---|---|---|---|---|---|
| 1 | ATLAS 2023 liver MRI (MRI; radiology/GI/oncology) | GMAI source | CC BY-NC-SA 4.0 → B (joins the ShareAlike group) | Yes: 60 train / 30 test | Site registration; small NIfTI set; ~3-4 d | liver, liver tumour (HCC) masks; metadata incl. contrast phase and sequence | 4.3 / 3.5 ≈ 1.2 |
| 2 | M&Ms-2 (cardiac MRI) | GMAI source | M&Ms RUA → C, but clause-1 approval precedent from the same organizers | Challenge split (unverified) | E-mail the M&Ms organizers to extend the approval; ~4-6 d | RV/LV/myocardium masks; pathology labels (unverified) | 4.2 / 5 ≈ 0.85 |
| 3 | Dataset for Fetus Framework (OB/GYN US, first trimester) | none (discovery) | CC BY 4.0 → A | No; hold out the external 156 Longhua images | Mendeley, open; ~2 d | 9 structures with boxes (incl. nuchal translucency, nasal bone); standard vs non-standard plane | 1.6 / 2 ≈ 0.8 |
| 4 | DMID-ESD (darkfield; ID/hematology) | Same vocabulary as the GMAI darkfield-spirochaete source | NC (figshare) → B (verify) | Unknown | figshare, open; ~3 d | erythrocyte, spirochaete (segmentation) | 2.3 / 3 ≈ 0.75 |
| 5 | CMRxMotion (cardiac MRI) | GMAI source | Unverified (Synapse syn32407769) | Challenge split (unverified) | Synapse; ~4-6 d | image-quality grade; LV/RV/myocardium | 3.5 / 5 ≈ 0.7 |
| 6 | Chula-ParasiteEgg-11 (ID; brightfield) | none (discovery; ICIP 2022 public challenge) | MIT → A | Yes: train zip vs test zip (never extract the test zip) | User downloads the 9.1 GB train zip (Zenodo 403); ~3 d | 11 helminth-egg species (boxes) | 2.0 / 3 ≈ 0.67 |
| 7 | CryoET Data Portal subsets (EM; cryo-ET) | Our CZII entry comes from it; Micro-Bench has a cryo-ET task | CC0 → A | Per deposition; hold out by tomogram | AWS, no login; pick annotated depositions; ~4 d | membrane, mitochondrion and other per-deposition organelle and protein labels | 2.6 / 4 ≈ 0.65 |
| 8 | MyoPS 2020 (cardiac MRI) | GMAI source | Unstated → C until permission | Yes: 45 train / 25 test (GT unreleased) | Registration form or e-mail (Zhuang lab); ~5-7 d | LV and RV blood pool, LV myocardium, edema, infarction | 3.4 / 6 ≈ 0.55 |
| 9 | AAPM RT-MAC (H&N MRI; ENT/radiology) | GMAI source | Conflicting: CC BY 3.0 (old) vs TCIA Restricted License Agreement (new) → tier ruling | Unverified | If IDC or TCIA still serves it openly, ~3 d (and it rises to #1); otherwise signed RLA via help desk, 7-10 d | parotid gland, submandibular gland, lymph-node level II and III (L/R) | 4.2 / 8 ≈ 0.5 |
| 10 | MM-WHS 2017 (cardiac MRI and CT) | GMAI source | No-dissemination agreement → B under the Messidor-2 reading, else C | Challenge split (unverified) | Signed form by e-mail; maintenance ended; ~6-8 d | 7 heart substructures (names unverified) | 3.4 / 7 ≈ 0.5 |
| 11 | SPPIN 2023 (pediatric MRI) | GMAI source | Data release form → C/B (unread) | Yes: 78 train sets / 18 test sets | E-mail the corresponding author; ~7 d | neuroblastoma tumour masks | 2.7 / 7 ≈ 0.4 |
| 12 | Polat eardrum (ENT otoscopy) | none (discovery) | Licence null → C until permission | No | E-mail the author; 57 MB; ~5-7 d | normal, AOM, earwax, myringosclerosis, tympanostomy tubes, CSOM, otitis externa | 2.2 / 6 ≈ 0.37 |
| 13 | ISPY1-Tumor-SEG-Radiomics / QIN-PROSTATE-Repeatability / IVDM3Seg (MRI) | GMAI sources | Unverified (TCIA policy; IVDM3Seg unknown) | No / no / yes (8 subjects) | TCIA, IDC or site; ~4-6 d | breast tumour; prostate gland, peripheral zone, tumour, normal; intervertebral disc (vocabulary mostly already trained) | ~1.4 / 5 ≈ 0.3 each |
| 14 | ScopeMRI (ortho MRI) | none (discovery; 2025) | MIDRC terms unread | Yes: 410 / 59 / 117 | MIDRC login and terms; ~6 d | Bankart lesion, SLAP tear, posterior labral tear, rotator-cuff tear (binary) | 1.5 / 6 ≈ 0.25 |
| 15 | LAScarQS / AtriaSeg / SLAWT, CETUS / Curious (3D US), CRASS12, CTSpine1K, PDDCA, StructSeg, SegTHOR, KiPA | GMAI sources | All unverified (KiPA: application form) | Mostly challenge splits | Registration or application; ~6-10 d | LA cavity, LA scar, LA wall; 3D-echo LV; iUS brain tumour; clavicle; vertebrae; H&N/thoracic OARs; kidney, tumour, artery, vein | ≤0.25 each; run a licence sweep before committing |

**B. Known candidates (in candidates.csv, unregistered) that fit the weak cells.** Licence facts from `/home/prachh/v/mmbu/data_engine/registry/candidates.csv`.

| Rank | Candidate | Cell | Licence → tier | Split | Why |
|---|---|---|---|---|---|
| 1 | OpenOrganelle (COSEM FIB-SEM) | EM (scanning EM family) | CC BY 4.0 → A | none | 35 organelle classes; widest EM vocabulary available openly |
| 2 | BTXRD | Ortho X-ray | CC BY 4.0 (figshare) → A | none listed | Bone-tumour subtypes (osteochondroma, simple bone cyst, giant cell tumour, ...) |
| 3 | Multi-Disorder Lumbar Spine (Mendeley 9j9hmy8kbn) | Spine MRI | CC BY 4.0 → A | none | 6 disorder classes (disc bulge, stenosis, DDD, ...) |
| 4 | ACL-PCL knee MRI | Knee MRI | CC BY 4.0 → A | none | Normal/torn ACL and PCL; open stand-in for blocked MRNet/SKM-TEA |
| 5 | TBX11K | ID (TB CXR) | CC BY-NC-SA 4.0 → B | train/val/test | Healthy / sick-non-TB / active / latent TB |
| 6 | Plasmodium/Trypanosoma/Babesia thin smears (Zenodo 8358829) | ID / hematology | CC BY 4.0 → A | none | 9 parasite and cell classes |
| 7 | HBFMID | Ortho X-ray/MRI | CC BY 4.0 → A | train 449 / val 128 / test 64 | Fracture boxes by anatomical site |
| 8 | Soft-Tissue-Sarcoma (TCIA) and MSTT-199 | MSK MRI | CC BY 3.0 / CC0 → A | none | GTV mass/edema, histology; soft-tissue tumour masks |
| 9 | Lumbar VCFs (Zenodo 13274445) | Spine MRI | CC BY 4.0 → A | none | Benign osteoporotic vs malignant VCF |
| 10 | Chula RBC-12 | Hematology | "other-open" (Zenodo), no GitHub licence → needs a ruling | none | 13 RBC morphology classes |
| — | Knee OA (Chen 2018; GMAI and OmniMedVQA source) | Rheumatology X-ray | CC BY 4.0 but "Derived from OAI images" | — | Likely same blocker as OAIZIB-CM (re-hosted OAI images); needs a ruling, not a download |

**C. Outside the listed cells, but probably the highest P(source): unregistered Micro-Bench sources.**
- Tang 2019 (candidate; CC BY 4.0; official train/val/hold-out) and Wong 2022 (absent; open via OSF/GitHub; Micro-Bench lists CC BY 4.0): amyloid-beta morphology (cored, diffuse, CAA; verify exact strings).
- Nirschl 2018 idr0042 (candidate; CC BY 4.0): heart failure vs non-heart-failure H&E.
- Each scores ≈ 0.6 × 9.2 + 0.4 × 2 ≈ 6 items over ~2-3 days, i.e. 2-3 items per day.
- Jeffrey Nirschl and Serena Yeung are MMBU authors, so use public routes only and contact no one (round-5 rule).

**Compliance guardrails for every item above**
- GMAI sources need the GMAI VAL/TEST hash dedup, with dihedral variants for MRI slices. Micro-Bench sources need the uBench dedup.
- RT-MAC needs dedup and a shared holdout against `hntsmrg2024_gtv`. M&Ms-2 needs dedup against `mnms_*` (shared subjects possible).
- Never extract test archives (Chula test zip, ScopeMRI test, MyoPS test).
- Use only official hosts. The Roboflow and Kaggle re-uploads of Chula are not the official release.
- The MRI share (1,726 of 9,303) used in planning equals a number in the quarantined `umap_points` text. Cite it only from the organizer leaderboard table (compliance §3), and do not use it for weighting otherwise. — `/home/prachh/v/mmbu/docs/compliance.md` §3; `/home/prachh/v/mmbu/MMBU_PLAN.md` §2

### Gaps
- Not verified this session: the licence pages for CMRxMotion, ISPY1, IvyGAP-Radiomics, IVDM3Seg, LAScarQS, AtriaSeg, SLAWT, MSSEG-2016, ISBI-2015, CETUS, Curious 2022, CRASS12, CTSpine1K, PDDCA, StructSeg, SegTHOR and KiPA. Also unverified: M&Ms-2's class list and split, and MM-WHS label names.
- www.cancerimagingarchive.net refused connections from this environment, so the TCIA licence statements above come from wiki and search pages and conflict. Check IDC or TCIA directly before any registration.
- DMID-ESD's exact licence text, file layout and split were not read.
- The MIDRC terms for ScopeMRI were not read.
- The Wu 2023 per-tomogram labels and segmentations were not found. EMDB has tomograms only. EMDB's CC0 status was not confirmed on the entry pages.
- The P(source) and uplift figures are assumptions, not measurements. A one-shot judge-scored check under compliance §2(e) would calibrate them.

## Q4. Which candidates could realistically be registered, approved, downloaded and built within 4-14 days?

### Takeaway
About 4 days (open or click-through):
- Dataset for Fetus Framework, OpenOrganelle, CryoET Data Portal subsets, DMID-ESD (if figshare is open), Wong 2022 (OSF/GitHub) and BTXRD.
- Chula-ParasiteEgg-11 and ATLAS 2023: one user step each (a Zenodo download from another network; a site registration).

About 5-8 days (permission or agreement): M&Ms-2, MyoPS, CMRxMotion (if Synapse terms allow), AAPM RT-MAC (TCIA RLA), MM-WHS, SPPIN, the Polat eardrum set and ScopeMRI (MIDRC).

To hit the Dec 7 pre-freeze refresh, only the about-4-day group is realistic. The 5-8 day group fits the window before the Dec 15 freeze only if replies come fast.

### Cited Findings
- The pre-freeze refresh needs data on the server by about Dec 7; the freeze is about Dec 15. All 12 permission requests sent on 2026-11-28 were granted the same day. — `/home/prachh/v/mmbu/docs/manual_downloads_round5_2026-12-01.md` (Timing)
- zenodo.org answers the server with HTTP 403. figshare, EBI, GitHub and the Synapse API answer normally. — same doc, header
- Process: an agent registers the dataset (YAML plus a pending ledger row), the user stamps the row, the file is placed on the server, and an agent builds it. — same doc, "How to hand files over"
- Agents never stamp ledger approvals. — user memory `mmbu-ledger-human-stamp.md` (index in the session context)

### Inferences
- Rough wall-clock estimates: open registry-style sets take about 2 agent-days plus a stamp. Registration-gated sites take about 3-4 days. Permission e-mails take 4-8 days (fast precedent, but a reply is not guaranteed). Signed TCIA or MIDRC agreements take 7-10 days.
- The cardiac GMAI cluster (M&Ms-2, MyoPS, MM-WHS, CMRxMotion) could share one adapter family with ACDC and M&Ms, which lowers build cost after the first.

### Gaps
- It was not checked whether the server can reach atlas-challenge.u-bourgogne.fr, the IDC buckets or MIDRC.

## Q5. Which of our "missing" or "blocked" known sources have a new, legitimate route?

### Takeaway
Few have one. M&Ms-2 (not on the list) can reuse the M&Ms permission relationship. The GMAI darkfield-spirochaete source (not in the coverage CSV) has a legitimate substitute in DMID-ESD. The transvaginal early-pregnancy source still has no public route; Dataset for Fetus Framework is an adjacent-vocabulary stand-in. CBTN's route stays BraTS-PEDs (round 5). No new route was found for SKM-TEA, MRNet, fastMRI+, RSNA-2024 lumbar, OAIZIB, MMOTU, TN3K, EchoNet-Pediatric or the uBench-only TIRF set.

### Cited Findings
- The transvaginal early-pregnancy row records burned-in headers naming Guangzhou Women and Children's Medical Center (Mindray Resona 7OB, V11-3HU, 2021). Round 5 says "No public dataset matches". — `/home/prachh/v/mmbu/docs/mmbu_source_coverage.csv`; `/home/prachh/v/mmbu/docs/manual_downloads_round5_2026-12-01.md` §D2
- This session found only private early-pregnancy studies, including the GWCMC hospital's 2018 early-pregnancy videos, used under its ethics approval, and a Guangzhou miscarriage-prediction set from a hospital workstation. — [PMC8923872](https://pmc.ncbi.nlm.nih.gov/articles/PMC8923872); [BMC Pregnancy Childbirth 2022](https://bmcpregnancychildbirth.biomedcentral.com/articles/10.1186/s12884-022-04936-0)
- FUSEP, a multi-centre early-pregnancy benchmark, appeared in 2026-08, after MMBU. — [arXiv 2608.04766](https://arxiv.org/pdf/2608.04766)
- CBTN: the public route is the BraTS-PEDs 2023 training zip (CC BY-NC). — `/home/prachh/v/mmbu/docs/manual_downloads_round5_2026-12-01.md` §B1 item 3
- `mnms_*` are tier C with written clause-1 approval received 2026-11-28. — `/home/prachh/v/mmbu/docs/license_ledger.csv`
- Blocked MSK MRI: MRNet and SKM-TEA (Stanford RUA, no derivatives), RSNA 2024 lumbar (no sharing "in any form"), fastMRI+ (internal research only) and OAIZIB-CM (re-hosted OAI). Round 5 drafted only the C1 Stanford e-mail. — `/home/prachh/v/mmbu/docs/manual_downloads_round5_2026-12-01.md` §D3
- The in-vitro microtubule TIRF set is "Public only inside the denylisted Micro-Bench / uBench release". — same doc §D2

### Inferences
- The blocked MSK MRI sources have no new legal route, but the open stand-ins (ACL-PCL knee MRI, Multi-Disorder Lumbar, VCFs, LSMA-PQR, ScopeMRI) give partly overlapping vocabularies: ACL tear, meniscus-like and spine degeneration labels.
- For the darkfield cell, register DMID-ESD after reading its licence rather than the Kaggle thesis set, whose licence is unknown.

### Gaps
- Not re-searched this session: EchoNet-Pediatric alternatives, MMOTU and TN3K licence updates, and the unidentified DIC mouse-embryo source.
