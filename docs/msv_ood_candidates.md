# MSV-OOD part (a): candidate datasets first released after 2026-06-04

**Purpose.** This is a lead list for the permanent MSV-OOD (a) validation slice (see `MMBU_PLAN.md` §8): public biomedical image datasets whose images first became public after 2026-06-04. The MMBU benchmark (arXiv 2606.06696) was assembled before that date, so none of these can be MMBU sources. The list covers discovery and documentation only. Nothing here is in the registry or the licence ledger yet. Every item still needs a ledger row and user approval (`docs/compliance.md` §5), and perceptual-hash decontamination before it is used.

**Date and window.** Compiled 2026-10-18. The window covers records whose earliest public record falls between 2026-06-05 and 2026-10-18.

**Method.** I read metadata APIs and web pages only:
- **Zenodo REST API** (`type=dataset`, `created:[2026-06-05 TO *]`, newest first). Queries covered MRI, CT, histopathology, cytology/haematology, endoscopy/surgery, ophthalmology, dermatology, X-ray/dental/mammography, ultrasound, microscopy, MSK (knee/spine/fracture), oncology and challenges. Raw hit totals: MRI 376, CT 119, histo 872, cyto 237, endo 140, eye 155, derm 224, X-ray 1,073, US 257, microscopy 132, MSK 86, oncology 265. First-version dates came from `conceptrecid` version listings. Zenodo `created` is the publish time, while `publication_date` is set by the uploader. Both are reported where they differ.
- **DataCite REST API** (`resourceTypeGeneral:Dataset`, `created:[2026-06-05 TO *]`). Searched title terms per modality to reach non-Zenodo repositories (Mendeley Data, figshare, ScienceDB, Harvard Dataverse, TCIA, Synapse, OPARA, KTH and others). Mendeley/figshare version-1 DOIs were checked for the earliest date.
- **Crossref.** Scanned all Scientific Data (983) and Data in Brief (715) articles published since 2026-06-01, filtered on imaging titles. Data records were traced through Crossref reference lists and the article HTML/PDFs (the papers, not data).
- **arXiv API.** Scanned dataset/database/cohort/benchmark/challenge titles in eess.IV, cs.CV, q-bio and physics.med-ph since 2026-06, about 1,200 entries.
- **figshare search and article APIs**, including version-1 dates.
- **Other repository APIs.** BioImage Archive (BioStudies API), CNCB OMIX (page text), OPARA (DSpace API), and one GitHub README.
- **Hugging Face datasets API.** Searched 20 modality terms sorted by `createdAt`. Results were almost entirely re-uploads of older sets, text/VQA corpora or derived sets, and none qualified.

Not covered: Kaggle (needs authentication), a systematic pass over grand-challenge.org, and WebSearch, which I did not use. Several Scientific Data datasets on JS-only landing pages (ScienceDB, UCSF Ci2) could be checked only through DataCite metadata.

**Rules applied.**
- **Downloads and outward actions.** No dataset file (images, archives, label files) was downloaded. No forms, accounts, gated-access requests or emails.
- **Benchmarks.** Excluded: MMBU (mmbu/\*, mmbu-challenge/\*, ryandcunha/\*), GMAI-MMBench, uBench/Micro-Bench, MicroVQA, the BIOMEDICA eval sets, nirschl-lab/\*, OmniMedVQA and any VQA/benchmark compilation.
- **Credentialed or institutional access.** Excluded PhysioNet-credentialed data and anything that needs an institution-signed data-use agreement. Registration-only sets are marked "human-only access".
- **Old images.** Excluded re-releases or new labels on images that were public before 2026-06-04. "Images new? = Y" is given only when the record or paper names the acquiring site or cohort. Otherwise the entry says "unclear" and why.
- **Dates.** The date is the earliest public record of the data, not the paper's date.
- **Licence tiers.** The licence is quoted from the record. A = CC0, CC BY, MIT, Apache or CC BY-SA/ODbL-like. B = CC BY-NC or BY-NC-SA. C = ND, no-redistribution, unclear, no licence stated, competition-only, DUA or credentialed.

## 1. Candidate table (30)

Columns: name; primary URL; first public date + evidence; images new?; modality; tasks; label space (verbatim, count); size; licence (verbatim) → tier; official splits; access; notes/risks. "Zenodo licence `x`" means the `metadata.license.id` returned by the Zenodo API. URLs are the publisher/repository landing pages.

| # | Name | Primary URL | First public date + evidence | Images new? | Modality | Tasks | Label space (verbatim, count) | Size | Licence → tier | Official splits | Access | Notes / risks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Medical Lumbar Spine 3D Axial MRI Dataset (Fırat University Hospital) | https://doi.org/10.17632/wjxkrkxhb8.1 | 2026-07-14: DataCite `created` of v1 DOI (Mendeley Data); no earlier version | Y: "500 anonymized axial lumbar spine MRI examinations from 500 patients acquired at Fırat University Hospital (FUH)" | MRI, T2 axial lumbar spine (Philips Ingenia 1.5/3T, GE Signa 1.5T) | box + cls (grade) + mask | Boxes: "Central Canal Stenosis (CCS), Left and Right Lateral Recess Stenosis (LLS and RLS), and Left and Right Foraminal Stenosis (LFS and RFS)" (5); grade "Normal, Stenosis, or Severe Stenosis" (3); masks "Posterior Elements (PE), Central Canal (CC), Area of Anterior–Posterior (AAP), and Intervertebral Disc (IVD)" (4); levels L1-L2 … L5-S1 | 500 exams (3D DICOM + PNG slices); GB not stated | "Creative Commons Attribution 4.0 International" (DataCite rights) → **A** | not stated | open | Same group's sagittal set (LSS MRI AISSLab, Mendeley rgb77xm3jf, SciData Apr 2026) is pre-cutoff, so check patient overlap. Masks are "generated using AI and refined through manual correction". |
| 2 | Multi-view CT dataset for Garden classification of femoral neck fractures | https://zenodo.org/records/22807611 (concept 18947087) | First **open** version 2026-09-20 (Zenodo `created`). Earlier versions from 2026-03-11 (03-17, 06-26, 07-02) were `access_right=restricted` with no public files. SciData paper 2026-10-08. | Y: paper abstract: "constructed from retrospective spiral CT examinations collected under ethics approval No. 2024 (Research)-024" | CT-derived 2D views (axial, coronal, 3D VR/MIP); originals + "internal-fixator-occlusion-removed" | cls | "Garden classification system (Types I-IV)" (4) | 19,940 images / 1,579 patients (13,751 annotated per metadata_all.csv); 4.28 GB | "The dataset is released under the CC-BY 4.0 license." (record) → **A** | yes: patient-level "training (7), validation (1.5), and test (1.5)" | open | Restricted-access record existed since March 2026 (low risk). Images pre-resized to 224×224 with CLAHE. Use original views only, because the occlusion-removed ones are AI-edited. |
| 3 | PAR dataset: prostate biopsy WSIs (Erbil, Iraq) | https://doi.org/10.6019/S-BIAD2323 | 2026-06-22: BioStudies `ReleaseDate=2026-06-22`; SciData 2026-07-16 | Y: "collected in Erbil, Iraq (mid-2013 to mid-2024)" | H&E WSIs, prostate needle biopsy; each slide rescanned on 3 scanners (Grundium, Hamamatsu, Leica) | cls (slide) | Gleason "0 + 0, 3 + 3, 3 + 4, 4 + 3, 4 + 4, 3 + 5, 5 + 3, 4 + 5, 5 + 4, 5 + 5" (10); ISUP 0–5 (6); three independent pathologists | 1,017 WSIs (339 slides × 3 scanners), 185 patients; GB not stated | "License=CC BY 4.0" (BioStudies attributes) → **A** | not stated | open | Slide-level labels only, so patches must be selected. Inter-pathologist disagreement needs a consensus rule. Group the 3 scanner copies by slide. |
| 4 | ExoDisc: open lumbar microdiscectomy (exoscope) | https://zenodo.org/records/21621053 | 2026-09-04 (Zenodo `created`; `publication_date` 2026-07-27) | Y: "acquired during four open lumbar microdiscectomy procedures … 4K ORBEYE (Olympus) exoscope at Fondazione IRCCS Istituto Neurologico Carlo Besta (Milan, Italy)" | Surgical video frames (exoscope), spine surgery | mask (instance) → box/cls derivable | "eight surgical instrument classes and four anatomical structures" (12; names not on record page) | 8,784 images (8,496 annotated); 17.62 GB | Zenodo licence `cc-by-4.0` → **A** | not stated | open | Only 4 procedures, so frames are highly correlated. Class names must be read from the README/paper. |
| 5 | Head NCCT stroke triage (León, Spain) | https://zenodo.org/records/21162781 | 2026-07-06 (Zenodo `created`; `publication_date` 2026-07-03) | Y: "retrospectively collected from 99 patients at the Complejo Asistencial Universitario de León (Spain)" | CT, non-contrast head, axial images | cls | "anterior ischemic stroke, posterior ischemic stroke, hemorrhagic stroke, or no stroke" (4) | 7,965 images / 99 patients; 0.64 GB | Zenodo licence `cc-by-4.0` → **A** | not stated | open | Few patients, so split by patient. Labels are per slice. |
| 6 | [18F]-FDG PET/CT image dataset for lung cancer classification (Shiraz) | https://zenodo.org/records/22065809 | 2026-10-11 (Zenodo `created`; `publication_date` 2026-08-23) | Y: "94 patients who underwent imaging at Kowsar Hospital, Shiraz, Iran, between June 2019 and March 2025" | PET/CT, 2D lung images (TIFF) | cls | "Normal Cases", "Non-Small Cell Lung Cancer (NSCLC)", "Small Cell Lung Cancer (SCLC)" (3; 1,913 / 612 / 536 images) | 3,061 images / 94 patients; 0.70 GB | Zenodo licence `cc-by-sa-4.0` → **A** (share-alike) | none; filenames carry patient ID | open | Not stated whether images are fused PET/CT or separate. Check the fit to the MMBU modality vocabulary. |
| 7 | Multi-centre breast FNAC cytology, C1–C5 (India) | https://zenodo.org/records/20763900 (concept 20734841; WSI sets e.g. https://zenodo.org/record/20701935) | 2026-06-17: first version (Zenodo 20734842); arXiv 2606.30209 (2026-06-29) | Y: "collected prospectively from participating tertiary medical centers in India between May 2023 and March 2026" | Light microscopy cytology (PAP and MGG WSIs, 40×) | cls (patch) | "C1 insufficient, C2 benign, C3 atypical, C4 suspicious for malignancy, or C5 malignant" (5) | 7,393 patches; 321 patients; 470 WSIs; patch record 9.64 GB; full release "approximately 950 GB" | Zenodo licence `cc-by-4.0` → **A** | not stated | open | C1 is a quality category, not a diagnosis. Group by patient using the metadata. |
| 8 | MFXR: X-ray dataset for Monteggia fractures | https://figshare.com/articles/dataset/_b_An_X-ray_Dataset_for_AI-Based_Diagnosis_of_Monteggia_Fractures_b_/30335941 | 2026-07-18: figshare v1 `published_date` (single version); SciData 2026-07-07 | Y: paper: "retrospectively obtained from Shenzhen Children's Hospital" | X-ray (paediatric elbow/forearm) | cls | "2,793 Monteggia fracture images and 1,793 normal or other fracture controls" (2) | 4,586 images / 1,482 patients (abstract); 0.41 GB | figshare "CC BY 4.0" → **A** | not stated | open | Methods mention 1,565 patients before exclusions. Controls mix normal and other fractures. |
| 9 | Multi-label annotated cervical spine MRI dataset (Lahore) | https://doi.org/10.6084/m9.figshare.33314520 (copy: https://zenodo.org/records/23297455) | 2026-08-22: DataCite `created` (figshare); Zenodo copy 2026-10-11 | Y: README: "Locally curated, retrospectively collected clinical MRI studies"; IRB ORIC/LCWU/238 | MRI cervical spine (sagittal + axial), 8-bit 192×192 JPEG | cls (multi-label, patient-level) | "disc bulging, myelopathy, cord edema, disc herniation, stenosis, scoliotic deformity, osteophytosis and spondylodiscitis" (8) + healthy | 1,464 slices / 61 patients; 0.52 GB | "Creative Commons Attribution 4.0 International" → **A** | not stated | open | Patient-level labels are copied to every slice. Classes are tiny (README: myelopathy, cord edema and disc herniation have 4 patients each). Low resolution. |
| 10 | NeuroVision-CT: five-class brain CT (Bangladesh) | https://doi.org/10.17632/mcgz47rsg2.1 | 2026-08-24: DataCite `issued` v1 | Y: "collected from Laksam Fair Health Hospital, Laksam, Cumilla, Bangladesh" | CT brain, 2D images | cls | "Hydrocephalus, Intracerebral Hemorrhage, Ischemic Stroke, Normal, and Traumatic Skull Fracture" (5) | 5,000 original images (1,000 per class); GB not stated | "Creative Commons Attribution 4.0 International" → **A** | yes: 70/15/15 (700/150/150 per class) | open | The training split was augmented to 1,000 per class, so use val/test or de-duplicate. Patient IDs not seen in metadata. |
| 11 | Ghana Brain CT Stroke Development Dataset (V1) | https://doi.org/10.17632/g3zdkfpk3t.1 | 2026-08-03: DataCite `issued` | Y: "obtained from 284 patients of Spectra Health, Kumasi, Ghana" | CT, non-contrast brain | cls | "No Stroke, Ischemic Stroke, and Hemorrhagic Stroke" (3) | 5,744 images / 284 patients; GB not stated | "Creative Commons Attribution 4.0 International" → **A** | not stated | open | Sub-Saharan source gives a real site shift. Per-patient grouping not verified. |
| 12 | STBI: serial brain CT for traumatic brain injury (Shiraz) | https://doi.org/10.57760/sciencedb.38999 | 2026-06-16: DataCite `Issued` (ScienceDB draft "Created" 2026-06-04) | Y: "collected at Rajaee Hospital in Shiraz, Iran, from traumatic brain injury (TBI) patients admitted between 2017 and 2023" | CT, serial non-contrast head | cls (study-level findings) | "Abnormality; Marshall CT score; Soft tissue swelling or hematoma; Pneumocephalus; Hydrocephalus; Mass effect; Herniation; Midline shift; Traumatic subarachnoid hemorrhage; Intraventricular hemorrhage; Epidural hematoma; Subdural hematoma; Subdural hygroma; Contusion; Edema; Skull fracture type and location; Basal cistern status; Postoperative findings; …" (~19 variables) | 3,602 patients / 12,155 CT studies; GB not stated | **No licence in DataCite metadata.** The ScienceDB page is JS-only and could not be read. → **C** (until verified) | not stated | not verified | Would be a top CT candidate if the landing page shows CC BY. |
| 13 | PAC569: CT dataset for Aspergillus vs non-Aspergillus vs non-fungal infection | https://ngdc.cncb.ac.cn/omix/release/OMIX014539 | 2026-09-11: OMIX "Release Date 2026-09-11" (submission 2026-01-21); SciData 2026-09-28 | Y: paper: 569 patients from 4 hospitals in China, Dec 2018–Oct 2025 (submitter: Wuxi People's Hospital) | CT chest volumes (NIfTI) + clinical table | cls | "3-class Diagnosis_Class": pulmonary Aspergillus infection (PAI), pulmonary non-Aspergillus fungal infection (PNAFI), pulmonary non-fungal infection (PNFI) (3) | 569 volumes; GB not stated | OMIX page: "Data Accessibility Open-access"; **no licence statement found** → **C** | not stated | open (per OMIX) | z-spacing resampled to 5 mm. The page also shows a "Request for this Data" button. |
| 14 | MM-CT-ILD: lung-cancer therapy-related ILD CT | https://doi.org/10.57760/sciencedb.40371 | 2026-06-29: DataCite `Issued` | unclear: site not named in metadata | CT chest (longitudinal) | cls | "three-class annotation results (0: normal, 1: CT-ILD, 2: other pneumonias)" (3) | 1,086 CT volumes / 267 patients; GB not stated | "adopts CC-BY 4.0 as the general copyright license", but bundles "Data_Usage_Agreement_DUA.pdf … specifying privacy and data redistribution constraints" → **A/C conflict**, treat as C until the DUA is read | not stated | open | Licence review needed before any use. |
| 15 | LDCT screening cohort: ordinal nodule risk ("novel screening cohort") | https://zenodo.org/records/21894313 | 2026-08-11 (Zenodo `created`) | unclear: title says "novel screening cohort"; site not named | Low-dose CT | cls (participant) | "67 lung cancer patients, 68 controls with benign pulmonary nodules, 71 controls without nodules and 5 surgically excised false positive lesions"; cancer subtype pathology-confirmed (names not listed) | 211 participants; 25.54 GB | Zenodo licence `cc-by-nc-sa-4.0` → **B** | not stated | open | Small cohort. Annotation format not verified. |
| 16 | TMJ-OD3D: CBCT 3D detection of TMJ osseous abnormalities | https://doi.org/10.57760/sciencedb.37727 | 2026-07-08: DataCite `Issued` | unclear: institution not named in metadata | CBCT (maxillofacial / TMJ) | cls + box (3D) | "joint-side-specific labels for TMJ osseous abnormalities" (class names not in metadata) | 1,043 CBCT exams / 2,086 TMJs; GB not stated | "Creative Commons Attribution 4.0 International; open access" → **A** | not stated | open | Label names must be read from the README. |
| 17 | Multi-sequence MRI of paediatric posterior fossa tumours | https://zenodo.org/records/23347235 | 2026-10-13 (Zenodo `created`) | unclear: site not named; presented as a new dataset | MRI brain (T1, T1ce, T2, FLAIR; 1.5/3T), NIfTI, atlas-registered | mask (tumour) + cls via metadata | metadata includes "histological diagnosis, WHO grade, and extracranial metastasis status" (histology names not on record) | 42 patients; 2.6 GB | Zenodo licence `cc-by-nc-4.0` → **B** | not stated | open | Only 42 patients. Volumes are resampled and registered. |
| 18 | UCSD-BMETS-Longitudinal: brain metastases MRI (TCIA) | https://doi.org/10.7937/5ejb-9g94 | 2026-09-04: DataCite `created` | Y: "We present the University of California San Diego Longitudinal Brain Metastases dataset" | MRI brain (T1 post-contrast; DWI/ADC, ASL, SWI when available) | mask + metadata | "neuroradiologist-approved segmentations of metastases" (classes not stated); clinical spreadsheet (fields not verified) | 300 patients, 1,065 MRI timepoints; GB not stated | "Creative Commons Attribution 4.0 International" (DataCite) → **A** | not stated | open (TCIA) | ≥2 native classes not verified. Primary-tumour type may be in the spreadsheet. |
| 19 | NEC-Xpert: neonatal abdominal radiographs | https://zenodo.org/records/20621797 | 2026-06-10 (Zenodo `created`) | Y: "imaged at Great Ormond Street Hospital for Children" | X-ray, neonatal abdomen | cls | "NEC or non-NEC"; for NEC, "medical and surgical management" (2 + 2) | 952 AXRs / 373 infants; 0.18 GB | Zenodo licence `cc-by-4.0` → **A** | not stated | open | Ships LLM-assisted interpretations; never use them as labels. |
| 20 | PRECISE: prostate H&E–IHC serial sections | https://zenodo.org/records/20721779 | 2026-06-18 (Zenodo `created`; `publication_date` 2026-06-16) | unclear: "first publicly available dataset …"; site not named on record | H&E + IHC (CKAPM+racemase) WSIs, prostate CNB | mask (polygon) → cls/box | "malignant glands, benign glands, stromal tissue, intraductal carcinoma (IDC-P), high-grade prostatic intraepithelial neoplasia (HGPIN), atypical intraductal proliferation (AIP), and tissue artifacts" (7) | 37 CNBs / 25 patients; 24,387 annotations; 55.58 GB | Zenodo licence `cc-by-4.0` → **A** | not stated | open | Fine-grained precursor lesions, but few patients. |
| 21 | Annotated WSIs of core needle prostate biopsies | https://zenodo.org/records/21780258 (concept 18930299) | 2026-06-30: first version 18930300 `created` (its `publication_date` field says 2026-03-10); SciData 2026-09-22 | unclear: "drawn from a single institution" (not named on record) | H&E WSIs, prostate CNB | mask → cls | "benign glands, prostate cancer tissue, adipose tissue, nerves, nerve ganglia, blood vessels, muscle, and inflammatory cells" plus "stromal retraction, normal and atypical glandular secretions, … tissue and digitization artifacts"; unannotated = stroma | 37 WSIs / 60 CNBs / 32 patients; 15,480 annotations; 34.5 GB | Zenodo licence `cc-by-4.0` → **A** | not stated | open | The user-set March date suggests a DOI reserved earlier. Confirm there was no earlier public copy. |
| 22 | Multi-centre annotated oral brush cytology (OSCC), India | https://zenodo.org/records/20686174 (concept 20643817; WSI set 1 https://zenodo.org/records/20657725) | 2026-06-11: first version 20643818 `created`; WSI set 1 2026-06-12; SciData 2026-07-30 | Y: "collected from tertiary medical centers in India" | Cytology WSIs (PAP, MGG) + patches | mask (nucleus instance) + cls | "cytological category classification" (category names not on record pages) | patches + annotations 3.95 GB; 11 WSI sets (set 1 = 48.3 GB) | Zenodo licence `cc-by-4.0` → **A** | not stated | open | Label names must be read from the GeoJSON/README. |
| 23 | 7 common canine tumours cytology dataset + background tiles | https://zenodo.org/records/19493409 | 2026-07-01 (Zenodo `created`) | unclear: no acquisition statement on record | Veterinary cytology tiles (light microscopy) | cls | archive names: "Histiocytoma, Lymphoma, Carcinoma, MCT, Melanoma, PCT, STS" (7) + "BG" background | 1.72 GB | Zenodo licence `cc-by-4.0` → **A** | not stated (N-fold MATLAB code included) | open | Veterinary data. Tiles from WSIs without verified slide IDs, so leakage risk. |
| 24 | GIM-ENDO: gastric intestinal metaplasia endoscopy | https://zenodo.org/records/20707267 (concept 20683007) | 2026-06-13: first version 20683008 `created`; arXiv 2606.20919 (2026-06-18) | unclear: "24 patients … acquired using the Olympus EVIS X1 system"; site not named | Endoscopy (WLE, NBI, M-NBI) images + video | cls (feature labels) | "light blue crest (LBC), marginal turbid band (MTB), white opaque substance (WOS), TV Pattern (irregular/fusion), atrophy, and map-like erythema (MLE)" (6); GIM subtypes "complete and incomplete"; OLGA/OLGIM | 24 patients (22 GIM+, 2 normal); 3.23 GB | Zenodo licence `cc-by-4.0` → **A** | not stated | open | Same group (DataBioX) as the older ERCPMP sets, so hash-check overlap. Few patients. |
| 25 | GIED: Gastrointestinal Endoscopy Dataset (Dhaka) | https://doi.org/10.6084/m9.figshare.33139934 | 2026-08-02: DataCite `created` | Y: "acquired during routine clinical procedures at Zainul Haque Sikder Women's Medical College & Hospital, Dhaka" | GI endoscopy | cls | "Cancer 402, GERD 996, GERD Normal 1,132, Polyp 959, Polyp Normal 3,565, Spot 445" (6) | 7,499 images; 1.51 GB | "Creative Commons Attribution 4.0 International" → **A** | none ("no … duplicate removal") | open | Near-duplicate frames. The sister set GastroPath (figshare 33276858, same hospital) probably overlaps, so use only one. |
| 26 | DermoPed: paediatric non-dermoscopic skin images | https://zenodo.org/records/20829589 | 2026-06-25 (Zenodo `created`; `publication_date` 2026-06-24); SciData 2026-09-29 | Y: paper: collected at an IRCCS hospital in Bologna, 2022–2024 | Clinical skin photographs (paediatric), 256×256 crops | cls + mask (binary lesion) | "iatrogenic drug-induced exanthema, maculopapular exanthema, morbilliform exanthema, polymorphous exanthema, viral exanthema, urticaria, pediculosis, scabies, and chickenpox" (9) | >46,000 crops / 229 patients; 19.21 GB | Zenodo licence `cc-by-4.0` → **A** | not stated | open | Many crops per patient, so group by patient. |
| 27 | PCO-nAMD: paired CFP and OCT for neovascular AMD | https://figshare.com/articles/dataset/PCO-nAMD_Paired_CFP_and_OCT_Dataset_for_Neovascular_Age-Related_Macular_Degeneration/32873501 | 2026-07-07: figshare v1 `published_date` (v3 2026-09-10) | Y: paper: Shanghai Tenth People's Hospital, retrospective 2020–2024 | Colour fundus + OCT (paired) | cls | MNV subtype "Type 1/2/3/Mix" (4); response "Good/Partial/Poor/Non-response" (4; 101-patient subset) | 654 paired images / 327 patients; 0.55 GB | figshare "CC BY 4.0" → **A** | not stated | open | Fine-grained ophthalmology (not a weak area). |
| 28 | ASOCT-MSDC: AS-OCT multi-structure and disease classification | https://figshare.com/articles/dataset/ASOCT-MSDC_AS-OCT_Multi-Structure_and_Disease_Classification_Dataset/31550530 | 2026-06-21: figshare v1 `published_date` (v2 2026-08-26) | Y: paper: Shenzhen Eye Hospital, retrospective | Anterior-segment OCT | cls + mask (+ landmark) | "normal, cataract, glaucoma, and coexisting glaucoma-cataract" (4); masks "anterior chamber, iris, lens, and nucleus" (4); scleral spur points | 1,106 images / 627 individuals; 0.34 GB | figshare "CC BY 4.0" → **A** | not stated | open | One image per eye. |
| 29 | PU2756: pulmonary ultrasound tumour segmentation/classification | https://doi.org/10.6084/m9.figshare.32672274 | 2026-06-15: figshare v1 `published_date` (single version); SciData 2026-07-04 | Y: paper: First Affiliated Hospital of Guangzhou Medical University | Ultrasound, B-mode (peripheral pulmonary lesions) | cls + mask | benign vs malignant, "pathologically confirmed through biopsy" (2) + lesion masks | 2,756 images / 2,756 patients; 0.83 GB | figshare "CC BY 4.0" → **A** | yes: stratified five-fold (`five_fold_split.xlsx`) | open | One image per patient. |
| 30 | ABUS dataset for breast cancer patients | https://doi.org/10.57760/sciencedb.j00104.00122 | 2026-09-10: DataCite `created` | unclear: institution not named in metadata | Automated breast ultrasound | cls + mask | Malignant: "ductal carcinoma in situ, invasive carcinoma, lobular carcinoma in situ and papillary carcinoma"; Benign: "adenosis, columnar cell change, cyst, fibroadenoma, fibroadenomatoid chage, fibroadipose tissue, fibrocystic change, fibroepithelial lesion, granulomatous lymphadenitis, hyperplasia, papillary lesion and stromal fibrosis" (2 top-level, 16 subtypes) | GB 1.93; image count not stated | "Creative Commons Attribution Non Commercial Share Alike 4.0 International" → **B** | not stated | open | Fine-grained oncology. Masks are "image boundaries determined by radiologists". |

## 2. Ranked shortlist for MSV-OOD (a)

Criteria: tier A/B, images new = Y, ≥2 native classes, ≥200 images, weak-area modality first.

1. **#1 Lumbar spine 3D axial MRI (Fırat)**: the only qualifying MSK/spine MRI set with real grading. It has stenosis boxes in 5 regions, a 3-level severity grade and 4-class masks across 500 patients (A). It should anchor the required MSK/spine MRI block.
2. **#2 Garden femoral-neck CT**: MSK CT with a 4-way fine-grained fracture grade, 1,579 patients and an official patient-level split (A). The only caveat is the restricted-access record that existed before the window.
3. **#3 PAR prostate WSIs**: fine-grained oncology grading (10 Gleason / 6 ISUP classes) from a new Iraqi population on 3 scanners (A).
4. **#4 ExoDisc**: the only new open surgical dataset that qualified. It has 12 instrument and anatomy mask classes in spine surgery (A). Only 4 procedures, so weight it carefully.
5. **#5 Head NCCT stroke triage (León)**: CT with 4 classes including anterior vs posterior ischaemic territory, from a new site (A).
6. **#6 FDG PET/CT lung cancer**: oncology subtype classification (NSCLC vs SCLC vs normal) from a new Iranian site (A, share-alike).
7. **#7 Breast FNAC C1–C5**: 5-category cytology oncology reporting scale, 7,393 patches from a prospective multi-centre collection (A).
8. **#8 MFXR Monteggia**: paediatric MSK radiographs, 4,586 images, new site (A). Binary only, but it extends MSK fracture coverage.
9. **#9 Cervical spine MRI (Lahore)**: a second spine-MRI source with 8 degenerative/structural labels (A). Labels are patient-level and classes tiny, so use it for vocabulary breadth rather than precision.
10. **#10 NeuroVision-CT**: 5-class brain CT from a new Bangladeshi hospital with an official split (A). Score on the unaugmented val/test images only.
11. **#11 Ghana Brain CT stroke**: 3-class brain CT from sub-Saharan Africa, a strong site shift (A).
12. **#29 PU2756 pulmonary ultrasound**: biopsy-confirmed benign/malignant labels plus masks, 2,756 patients, official 5-fold split (A).

**Reserves in non-weak modalities:** #26 DermoPed (9 classes), #27 PCO-nAMD (MNV subtypes), #28 ASOCT-MSDC, #19 NEC-Xpert, #25 GIED.

**Near-misses, each blocked by one fixable item:**
- #12 STBI and #13 PAC569: no licence statement.
- #14 MM-CT-ILD: bundled DUA.
- #20 PRECISE, #21 prostate CNB, #17 paediatric posterior fossa, #15 LDCT cohort, #16 TMJ-OD3D, #30 ABUS: acquiring site not named on the record (provenance unclear).
- #18 UCSD-BMETS: label space beyond metastasis masks not verified.

**Gaps:**
- No qualifying knee, shoulder or hip MRI. Post-cutoff knee sets were derived from OAI or healthy-only with "All Rights Reserved".
- No open post-cutoff surgical-phase dataset. PituPhase65 needs a DUA and predates the window; Appendix300 and LC-HemSeg predate it.

## 3. Additional verified leads (lower priority; one line each)

- **OrbitCT-1K** (https://zenodo.org/records/17957924, Zenodo `created` 2026-08-10, `cc-by-4.0`): 500 orbital CTs with 10 binary findings and an official 300/100/100 split. Record is `access_right=restricted`, so **human-only access**.
- **SAGE South Asian GI endoscopy** (https://doi.org/10.7303/syn75397327, Synapse, 2026-06-19): 1,300 images, 18 labels. CC BY-SA 4.0 per arXiv 2606.22144. Synapse login required, so **human-only access**.
- **CT follow-up dataset of liver metastases** (https://doi.org/10.7910/DVN/TUW8FZ, available 2026-06-17, "Creative Commons Zero v1.0 Universal"): 54 patients, liver + metastasis masks. Site not named. A restricted Zenodo twin is 23349229.
- **Lung CT image dataset, Tripura** (https://doi.org/10.17632/66gv29b7pp.1, 2026-07-13, CC BY 4.0): 4,000+ CT images, abnormal/normal, from Atal Bihari Vajpayee Regional Cancer Centre.
- **MRI Images Dataset of Spine (Sagittal View)** (https://doi.org/10.17632/wsw32tffvk.1, 2026-07-03, CC BY 4.0): labels "T1 injured, T2 injured and healthy". Source clinic and image count not stated.
- **GastroPath** (https://doi.org/10.6084/m9.figshare.33276858, 2026-08-18, CC BY 4.0): 4,598 images, 5 classes "Polyp Normal, Gerd Normal, Gerd, Polyp, and Cancer". Same hospital as GIED (#25).
- **INTELKAMAT colposcopy** (https://zenodo.org/records/22768429, first version 2026-07-19, `cc-by-4.0`): 934 images from 30 women (Pleven). Patient-level transformation-zone Type 1/2/3 only.
- **BMIOCD oral cancer photographs** (https://doi.org/10.17632/x4rkbb9zbk.1, 2026-09-29, CC BY 4.0): 800 photos (330 cancer / 470 non-cancer) from 4 Bangladeshi institutions.
- **Histology tissue-fold dataset** (https://zenodo.org/records/22107895, first version 2026-07-22, `cc-by-4.0`): 2,127 teaching-slide images, clean vs tissue fold, 5 tissue types, fold masks.
- **AI-TB-ZN** (https://zenodo.org/records/21273571, 2026-07-09, `cc-by-4.0`): 512 Ziehl–Neelsen sputum images (256 AFB-positive / 256 AFB-negative) from SW Uganda.
- **Avian Blood Cell dataset** (https://zenodo.org/records/20703287, 2026-06-17, `cc-by-4.0`): 4,600 smears, 5 cell types, 1,000 labelled (boxes/masks). Veterinary; provenance not stated.
- **Multi-microscope microorganisms** (https://zenodo.org/records/21992855, first version 2026-08-02, `mit-license`): 100,000 crops in 5 classes. Provenance not stated.
- **FDR26 fundus DR** (https://zenodo.org/records/23101200, first record 2026-09-15, `cc-by-4.0`): 3,000 images with ALFEDIAM stages 0–4, Oujda. Also called "FDR25", and its vessel masks come from previously published sets, so confirm the images had no prior public release.
- **Caesarean scar defect TVUS** (https://zenodo.org/records/17789273, 2026-07-10, `cc-by-4.0`): 1,111 images + 16 videos. CSD segmentation; class list not verified, may be single-class.
- **GastricUS-Seg** (https://doi.org/10.6084/m9.figshare.34033485, 2026-09-30, CC BY 4.0): 616 images with a single-class lesion mask (fails the ≥2-class rule) and an official five-fold split.
- **ERCPMP-Gx** (https://doi.org/10.17632/nzyfc544bx.2, v1 2026-09-15, CC BY-NC 4.0): 160 images + clips, classes FAP/PJS/JPS/GNS/Non-PG. Under 200 images, and overlap with the 2023 ERCPMP releases is unclear.
- **Naija-CXR** (https://zenodo.org/records/21781842, 2026-08-03): licence field `cc-by-4.0`, but the text says "released exclusively for non-commercial scientific research", so tier **C** until clarified. Label names and image count not stated.
- **Mitochondrial apoptosis confocal** (https://doi.org/10.6019/S-BIAD2490, released 2026-08-17, CC BY 4.0): fluorescence microscopy; label space not verified.
- **AxonPath EM/brightfield** (https://zenodo.org/records/23084690, 2026-10-01, `cc-by-4.0`): fibre / inner cylinder / axon masks. Rodent, fewer than 50 images.
- **Not verifiable yet:**
  - Panoramic missing-teeth radiographs (https://doi.org/10.57760/sciencedb.014r9, 2026-10-16, CC BY 4.0, **embargoed**): 996 images with Kennedy-class labels.
  - UCSF-ProstateMR (https://doi.org/10.58078/c2mw2x, 2026-07-09): JS-only page, terms not readable.
  - ASSIST spindle-cell WSIs (BioImage Archive S-BIAD3206): "Study not accessible" (not yet public).
  - EchoRisk-MICCAI 2026 echo: the Zenodo record 19727929 is from 2026-04-24; data release and access not verified.
  - Data location or licence not checked: MMIST-LUNG (GitHub), CNsEMD, the BUET colposcopy dataset (GitHub) and PhotoMOCI.

## 4. Rejected (do not re-check)

**Date: earliest public record on or before 2026-06-04**
- BSTT_CT lung-nodule metastases (Zenodo 18862454, 2026-03-05; concept 15088427 older)
- IMAGO glioma (Zenodo 17582072, 2025-11-21; EUCAIM access)
- ERDES ocular-US videos (Zenodo 18644370, 2026-02-23)
- EURO-PROBE prostate MRI (Zenodo 19109457, 2026-03-25)
- PatchChestCT (Zenodo 19707049, 2026-04-23; concept 16812648 older)
- Real-world glioblastoma MRI + MGMT (OpenNeuro ds007045, 2025)
- WAW-GliomAI diffuse gliomas (Zenodo concept 15621811, first version 2025-10-30)
- Brain-metastases MRI/CT/RT (Zenodo concept 15499111, 2025-06-17)
- OpenSwissHCC (Zenodo concept 17517078, 2026-02-03)
- UPMC head and neck H&E (Zenodo concept 19163304, 2026-03-22)
- CCCID cervical cytology (Zenodo concept 18904733, 2026-03-08)
- BEETLE breast H&E (Zenodo concept 16812931, 2025-10-04)
- MedPelvis3D (Zenodo concept 20473746, 2026-06-02; landmarks only)
- 201 healthy elbow CTs (Zenodo 20305534, 2026-05-21)
- EndoWLI-NBI magnifying NBI (figshare 32056260, latest version 2026-04-22)
- EGID gastritis (figshare 30997345 / 30996127, latest version 2026-05-06)
- OCT macular-disease dataset (figshare 30747137, v1 2025-11-30)
- BEAMSTER brain mets (figshare 29365844, 2026-06-01)
- PUWF-AV paediatric UWF artery/vein (figshare 32509329, v1 2026-05-30; 60 images)
- ROP-VL (figshare 30143461, 2025-09-28)
- Holographic RBC hereditary anaemias (figshare 31430929, 2026-02-27)
- MIQR-CC ERCP fluoroscopy (figshare 31079236, issued 2026-01-26)
- Extracranial germ-cell tumour CT (ScienceDB 37604, issued 2026-06-01)
- LC-HemSeg laparoscopic haemorrhage (ScienceDB 28291, 2025-07-31; also half Cholec80)
- ESLS26/ASLS26 lung-tumour CT (ScienceDB 29318, 2026-03-11)
- Supermicrosurgical anastomosis 4K (ScienceDB 31422, 2026-05-22; vessel models)
- Appendix300 (OPARA, issued 2026-04-29) and its FedSurg EndoVis 2024 subset
- PituPhase65 (e-cienciaDatos, available 2025-07-24; also restricted DUA)
- LSS MRI AISSLab sagittal spine (Mendeley rgb77xm3jf, cited by a SciData paper registered 2026-04-09)
- Tlemcen-NeuroOncMRI (Mendeley v1 2026-05-12)
- Multi-class brain-tumour MRI, 4 classes (Mendeley 82mtzd8x72, v1 2025-12-10)
- BDNeuro-MRI (Mendeley zwr4ntf94j, v1 2025-09-11)
- 3D-EUS-PAF (Mendeley v1 2024-03-13)
- NAFLD liver ultrasound (Mendeley 6rg4hk6728, v1 2026-01-02)
- CRC-HGD colorectal grading (Mendeley yfp5sfj47m, v1 2024-12-17)
- BiCervi Pap smear (Zenodo 18427609, 2026-02-02)
- SiNuS HER2 nuclei (Mendeley gtjrgwbntc, v1 2025-12-04)

**Older images: new labels on, or re-packaging of, pre-cutoff public images**
- Melanoma subtype slides (curated from CPTAC-CM)
- LumbarSeg-6K (VerSe, CTSpine1K, LumASe)
- 3D Knee MRI Cartilage Segmentation (OAI)
- FairPE (FUMPE, CAD-PE, READ)
- AMPLIFAI LI-RADS CT ("curated and harmonized from four public datasets")
- Merlin Plus (extends Merlin)
- RCC-AID and RCC-AID DICOM annotations (TCGA collections)
- Awakening ImageCAS and ImageCAS-X (ImageCAS)
- BUS-Large ("21 publicly available datasets")
- "Chest X-Ray Images for 5-Class Lung Disease" (Mendeley 4v8vm4rv3y, "compiled from a public Kaggle repository")
- IPH-LCHID lung histopathology (15,000 images split 5,000 each into benign / adenocarcinoma / squamous, which mirrors the LC25000 lung subset; same uploader as other re-hosts; "institutional terms" licence)
- Processed patch-level CT (LUNA16 + LIDC-IDRI + LNDb)
- LUNA16-DP2D
- MedSegMNIST and MLAGNet (compilations)
- Fundus-AVSeg-7C (extension of Fundus-AVSeg; embargoed)
- Segmentation-Ready-RIGA
- Spinal-Multiple-Myeloma-SEG trabecular extension (TCIA images)
- Canal-stenosis labels for the Irbid lumbar MRI set (2019 images)
- PAXRay++ (pseudo-labels on existing CXR)
- MMOTU and BUSI re-uploads (Zenodo 21128657, 21128640)
- "Retinal Fundus Images Dataset (Mirror)"
- CAVRI-H5 OCT (mixed provenance: 4 of 5 classes "prepared using subsets of other classes", with names identical to Kermany-2018 classes)
- Longitudinal macular-hole OCT (built on Kaggle 2021 images)
- RSNA 2018 pneumonia severity split
- Additional BI-RADS annotations to EMBED
- ERCPMP-v5 (2023 lineage)

**Synthetic**
- BreasTomo-Synth
- SECURED synthetic CXR series
- Synthetic microorganism image sets (Zenodo, June 2026)
- Synthetic glioma / brain-metastasis MRI (OpenNeuro ds008811, ds008807)
- Synthetic multimodal lung CXR/CT (IEEE DataPort)

**Benchmark / VQA**
- HeiCo-FOCUS (VQA built on Heidelberg Colorectal surgery videos)
- SPARC-Rad
- MetaStructAtlas
- Multilingual Hematology VQA
- RFJ-Bench (IEEE DataPort)

**Licence or access**
- Eyelid-disorders dataset (Synapse under DUA)
- PituPhase65 (DUA)
- MIMIC-IV-Echo (PhysioNet credentialed)
- MAMA-MIAAI (PhysioNet; extends earlier public images)
- Healthy young-adult knee MRI, Malta ("All Rights Reserved", healthy only)
- TumorQuantAI colon CD3/CD8/CK20 WSIs (no licence)
- Testicular fluorescence WSIs (CC BY-NC-ND)
- WAW-TACE-2 (restricted)
- Paediatric Mycoplasma pneumonia chest CT (Zenodo 20322917, restricted)
- BoneLoss-PAN769 (restricted; extends the InReDD collection)
- RCT-PEARL (restricted)
- "lumber spine MRI dataset" (Zenodo 20634127, restricted, no description)
- OCT human liver (only one subject public)

**No usable labels, or out of scope**
- Real-World Capsule Gastroscopy 2026 (no labels stated)
- TumorQuantAI lymphoma WSIs ("no diagnostic annotations")
- TumorQuantAI breast IHC patches (stain type only)
- Harvard breast DCE-MRI (no labels)
- Pedi-Cranial-CT-Healthy (normative)
- Leeds cadaveric spine/knee CT-MR (no labels)
- LDG-PSTA_001 (one procedure)
- HumynexSurg-1 (porcine, force/robotics)
- LUTSeg (141 images)
- iMED, DRENDS, Dresden 4D (depth/reconstruction only)
- WOIVES OCTA (single-class soft vessel labels)
- Brain-CT ICH "Raspberry Pi" set (852 images, source not stated)
