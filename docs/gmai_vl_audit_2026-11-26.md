# GMAI-VL-5.5M audit (2026-11-26)

**Status:** audit only. No training use is approved. Training use is the user's decision.
**Scope (user approval 2026-11-26):** the three multimodal annotation files of the open-source part plus one image archive:
- `GMAI-VL-5.5M-OpenSource/annotations/GMAI-MM-Caption-1.7M.jsonl`
- `GMAI-VL-5.5M-OpenSource/annotations/GMAI-MM-Instrunct-0.9M.jsonl`
- `GMAI-VL-5.5M-OpenSource/annotations/GMAI-MM-Percept-1.3M.jsonl`
- `GMAI-VL-5.5M-OpenSource/zips/images_chunk_001.zip`

Nothing else was downloaded (not the text-only subsets, not the NonOpenSource annotations, not the other 13 image archives). The organizers allow GMAI-VL-5.5M but warned about noisy labels and incorrect class names; this audit measures that.

## Summary

- **Composition.** The open-source multimodal part has 2,634,459 rows on 692,142 distinct images: Caption 1,227,757 rows, Instruct 560,224 and Percept 846,478. The rows come from 111 dataset folders, which map to 92 inferred source datasets. By images: CT 30%, MRI 24%, pathology/cytology 12%, endoscopy 8%, fundus 6%. Two sources hold 55% of the images: RadImageNet 32% and TotalSegmentator 22%.
- **Compliance filters remove a third of it.** Six sources on our exclusion list hold 233,029 images (33.7%) and 757,688 rows (28.8%): RadImageNet, Fitzpatrick17k, JSIEC, mini-MIAS, ACRIMA and HRF.
  - The folder name `fizpatrick17k` slips past our name guard (`assert_dataset_not_excluded`).
  - Eight sources that the dataset card itself lists as restricted (kept out of the open-source part) are present anyway: 8,716 images. Images of two of them are confirmed inside `images_chunk_001.zip`: SIIM-ACR pneumothorax masks (2,179 images) and the Shenzhen/ChinaSet chest X-rays (46 images).
  - Six more sources have a blocked or rejected row in our own ledger (21,188 images).
- **Coverage value is small.**
  - 36% of the images come from 21 sources we already train on, using primary-source labels.
  - The 45 unregistered sources hold 132,876 images (19.2%). The largest are SARAS-MESAD (45,405), EyePACS (15,276), LYSTO (12,934), an unidentified "yangxi" fundus set (9,037) and AOD (7,455).
  - Untrained sources that our MMBU source list marks as likely MMBU sources: EyePACS (15,276 images), EDD2020 (957), Mpox MSLD (646) and DRAC 2022 UW-OCTA (549). Bone Marrow Cytomorphology (37,616) is approved and cached but missing from the training inventory.
- **Answer formats.** All Caption and Instruct text was written by GPT-4o from the source labels (paper Sec. 3.1), and 55% of Caption rows and 34% of Instruct rows contain Chinese.
  - Caption rows are long descriptions (median 160 English words).
  - Instruct rows are open-ended multi-turn Q&A (98.5% of pairs, median 51 words).
  - Only Percept carries explicit, extractable classes: a `label` field on every classification row (37.6% of Percept rows) and `<ref>class</ref>` tags with boxes on the rest. Boxes use a 0-1000 frame.
  - Multiple choice with lettered options is rare (1.4% of Percept pairs).
- **Label quality (the organizers' warning is confirmed).**
  - Matched by file name against our own registry labels: GMAI agrees on 89.1% of 31,365 classification images. 2.8% are renamed and 8.2% are wrong.
  - Checked against the class encoded in the source's own path or file name: 91.9% of 38,399 rows agree and 8.1% are wrong.
  - Errors are concentrated, not uniform:
    - ChestX-Det detection copy: 89% of 18,492 boxes carry another class's name (a class-index permutation).
    - Bone-marrow erythroblasts are called "blast" (664 images).
    - Paraguay NPDR grades are called PDR (22% wrong).
    - Every uninfected malaria cell is "infected with malaria".
    - ISIC 2020 benign lesions are "benign melanoma" (100%).
    - DeepDRiD images carry the patient-level maximum grade (30% wrong per image).
  - Several sources are clean (ISIC 2019, PAD-UFES-20, NCT-CRC-HE-100K, Kermany OCT, CVC-ClinicDB, Kvasir-SEG, EAD2020: 99.9-100%).
- **Split hygiene.** Official test and validation images are included:
  - all 89 TotalSegmentator official-test cases (10,554 slices, all in chunk 001);
  - the 20 AMOS MRI validation cases (7,564 slices);
  - 527 ChestX-Det test images;
  - SARAS-MESAD test/val (2,412);
  - C-NMC preliminary-test images (1,261);
  - DeepDRiD UWF test/val (102).
  - Perceptual-hash matches of the 187,502 chunk-001 images against our reference sets (counts only): 2,672 images match at least one set.
    - Benchmark sets: MMBU dev 134, GMAI-MMBench val 273 / test 789, uBench 84, MicroVQA 30, BIOMEDICA eval 0.
    - Official-test sets of training data: NIH ChestX-ray14 test 1,826, ChestX-Det test 31, MSD Task01 test 0.
- **Recommendation: do not use GMAI-VL-5.5M as a corpus.** Use it as a discovery list and, at most, as an image mirror for individually approved sources (section 8). A full download of the open-source images would be 143.5 GB and take about 1 hour.

## 1. Method and provenance

- **Card and licence.** HF dataset `General-Medical-AI/GMAI-VL-5.5M`, revision `d68bd3c1fb46d123b3ff3509301da9ffeb8ea07e` (last modified 2026-04-13). The repo is ungated and tagged licence `other`, with no licence text. The card (README.md at that revision) states:
  - "the Model-Generated Annotations (Q&A JSON pairs) are considered derived works/intellectual property generated by our team and are 100% openly released";
  - restricted raw images are omitted from the public release;
  - users must follow each source dataset's terms;
  - the dataset is a resource for academic and technical research.
- **Generator.** arXiv 2411.14522 v2 Sec. 3.1: "we use large vision-language models (i.e., GPT-4o) to produce detailed descriptions with instructions via an annotation-guided methodology". About 30% of the English image-text data was translated into Chinese; the translator is not named. The paper (Sec. 5) also says training data come "strictly from public training sets" and that benchmark leakage was checked with MD5 (exact duplicates only).
- **Ledger row.**
  - Row: `gmai_vl_5_5m_audit`, approved by the user on 2026-11-26. The `notes` field reads "AUDIT SAMPLE ONLY: 3 annotation jsonl + images_chunk_001.zip; no training".
  - Tier B for the annotations; per-source image terms are not tiered.
  - The generator column names GPT-4o.
  - How it was made: the ledger is generated from registry YAMLs, so the row comes from a new registry entry, `data_engine/registry/datasets/gmai_vl_5_5m_audit.yaml`. Its row was computed with `ledger.regenerate()` and written with `ledger.write_ledger()`. Only the human columns were filled in: `status`, `approved_by`, `approved_date` and `notes`. Every later regeneration keeps them while the terms hash is unchanged.
  - The entry is inert by construction. Its role is `msv_ood`, so `build_shards` refuses it (tested). It has `adapter: none`, an empty `split.use`, and placeholder task/label/metadata blocks (marked as such).
  - Its download refs are the four files, pinned to the revision with LFS sha256 values.
  - One pre-existing drift was left untouched: a full regeneration would also update `aml_cytomorphology_lmu`'s `split_policy` text. Only the new row was inserted.
- **Download.**
  - Command: `uv run python tools/gmai_vl_audit.py download`.
  - Gates, in order: `guard.assert_allowed_hf_repo(..., purpose="audit")`, a scope check that refuses any ref outside the four approved files, a `/home` free-space check (>= 300 GB must stay free; 1.2 TB was free), then `ledger.assert_download_allowed` per URL, then `data_engine.download.download_dataset`.
  - All four sha256 values matched. The zip was extracted (traversal check) and deleted.
  - Location: `/home/prachh/work/mmbu/raw/gmai_vl_audit/` (14 GB: `_downloads/*.jsonl` plus `2d/` and `image-text/`).
- **Analysis.**
  - Tool: `tools/gmai_vl_audit.py`, with subcommands `compose`, `formats`, `coverage`, `splits`, `labels` and `hashes`.
  - JSON outputs: `/home/prachh/work/mmbu/tmp/gmai_vl_audit/`. Tests: `tests/test_gmai_vl_audit.py`.
  - Source inference is a hand-written folder-to-source map (`SOURCE_MAP`) built from folder and file names. It is listed per source in the appendix.
  - Reference hashes were read only through `data_engine.decontam` (`RefIndex.load` and `RefIndex.match`, with the standard thresholds).

## 2. Composition (question 1)

**Image path structure.** Paths take the form `images/<2d|image-text>/<task>/<modality>/<dataset folder>/<source sub-path>/<original file name>`.
- `<task>` is one of `cls`, `det`, `semantic_seg`, `3d_seg_images` or `3d_seg_images_grounding`.
- The source sub-path usually keeps the source's own split and class folders, for example `PARAGUAY_757/images/train/1. No DR signs/115.jpg`.
- The file name is usually the original one, such as `ISIC_0026319.jpg` or `EBO_14859.png`. 3D sources are exported as PNG slices named `<case>_<axial|coronal|sagittal>_slice<k>.png`.
- Every path parsed. Zip members drop the leading `images/`.

**Rows and images per subset**

| Subset | Rows | Distinct images | Rows with Chinese text |
|---|---|---|---|
| Caption | 1,227,757 | 484,183 | 671,274 (54.7%) |
| Instruct | 560,224 | 205,802 | 188,028 (33.6%) |
| Percept | 846,478 | 461,231 | 0 |
| All | 2,634,459 | 692,142 | |

**By task (folder `<task>`; images)**

| Task | Images | Caption rows | Instruct rows | Percept rows |
|---|---|---|---|---|
| 2D classification | 433,454 | 781,074 | 338,986 | 318,042 |
| 3D segmentation slice → box grounding | 147,549 | 295,098 | 0 | 295,098 |
| 2D detection | 53,653 | 111,623 | 65,099 | 138,243 |
| 3D slice → multi-structure grounding | 33,369 | 0 | 96,411 | 33,369 |
| 2D segmentation → region/box QA | 24,117 | 39,962 | 59,728 | 61,726 |

**By modality (normalized from the modality folder; images)**
- CT 207,796
- MRI 164,310
- pathology/cytology 83,573
- endoscopy 53,420
- fundus photography 44,132
- ultrasound 36,657
- X-ray 33,366
- dermoscopy 26,419
- OCT 20,459
- microscopy 16,229
- colposcopy 4,296
- PET 1,462
- infrared reflectance 23

Some modality folders are wrong, as are the modality words in the text:
- Mpox (MSLD) clinical photographs and Fitzpatrick17k clinical photographs are filed under `dermoscopy`. 3,499 of 3,760 Mpox Percept rows say "dermoscopy".
- ROSE and DRAC 2022 OCT-angiography images are filed under `fundus_photography`. All 456 ROSE Percept rows say "fundus".
- 2,029 of 4,000 Kaggle blood-cell Percept rows call the light micrographs "electron microscopy".
- All 993 NLM malaria thin-smear rows call them "histopathology".

**Sources.** 111 folders (116 folder/task/modality keys) map to 92 inferred sources.
- Largest by images:
  - RadImageNet 224,763
  - TotalSegmentator 155,376
  - SARAS-MESAD 45,405
  - Bone Marrow Cytomorphology 37,616
  - AMOS22 MRI 22,618
  - EyePACS 15,276
  - LYSTO 12,934
  - LC25000 10,818
  - Retinal OCT C8 10,292
  - Kermany OCT 9,668
- The full per-source table is in the appendix.

**Chunk 001.** It holds 187,502 PNGs, every one of them annotated. It covers all of `image-text`: TotalSegmentator 155,376, AMOS MRI 22,618 and autoPET 2,924. It also covers part of `2d/semantic_seg`: ChestX-Det 2,364, SIIM-ACR pneumothorax 2,179, DDTI 509, Bacteria 366, RIM-ONE DL 339, ADAM 233, COVID-19-CT-CXR 204, ROSE 179, DRAC 69, IDRiD 54, Shenzhen 46 of 566, CHASE 27 and HRF 15. That is 27% of the annotated images.

## 3. Coverage value (question 2)

Comparison inputs: `data_engine/registry/datasets/*.yaml`, `docs/license_ledger.csv`, `docs/training_data_inventory.csv` (what we train on) and `docs/mmbu_source_coverage.csv` (likely MMBU sources). The output is `coverage.json`.

| Category | Sources | Images | Rows |
|---|---|---|---|
| A. On our exclusion list | 6 | 233,029 (33.7%) | 757,688 |
| B. Listed as restricted by the card but present | 8 | 8,716 (1.3%) | 35,744 |
| C. Our ledger row blocked or rejected | 6 | 21,188 (3.1%) | 73,228 |
| D. Already in our training inventory | 21 | 248,936 (36.0%) | 1,046,020 |
| E. Registered and approved, not in the inventory | 6 | 47,397 (6.8%) | 123,823 |
| F. Not registered | 45 | 132,876 (19.2%) | 597,956 |

Members of each category:
- **A:** RadImageNet, Fitzpatrick17k, JSIEC, mini-MIAS, ACRIMA, HRF.
- **B:** SIIM-ACR pneumothorax masks 2,179; COVIDx CXR-2 2,169 (the card lists CXR-4); EndoVis 2017 RIS 1,778; EndoVis 2017 KBD 880; Kvasir-SEG 846 (which we hold from Simula); Shenzhen 566; EndoVis 2015 160; Montgomery 138.
- **C:** LC25000 (C), Kaggle blood cells (C), BioMediTech (rejected), BCCD (C), m2caiSeg (rejected), NLM malaria thin cells (C).
- **D:** TotalSegmentator, AMOS MRI, Kermany OCT/CXR (including the OCT-C8 and CoronaHack composites), PanNuke, ISIC 2016/2018/2019, NCT-CRC-HE-100K, ChestX-Det, OLIVES, BreakHis, EAD2020, DeepDRiD, PAD-UFES-20, Paraguay, CVC-ClinicDB, BCSS.
- **E:** Bone Marrow Cytomorphology (the MMBU source list says "trained"; the inventory does not list it), C-NMC 2019, autoPET, ISIC 2020, Osteosarcoma, IDRiD.

**Sources we do not train on (E + F).** 180,273 images. The largest are:
- SARAS-MESAD (surgeon action detection, endoscopy) 45,405
- Bone Marrow Cytomorphology 37,616
- EyePACS 15,276
- LYSTO (IHC lymphocyte counting) 12,934
- "yangxi" fundus eye-axis set 9,037 (provenance unknown)
- AOD 7,455
- RUS-CHN hand-joint radiographs 6,567
- Knee OA KL grades 5,359
- Intel-MobileODT colposcopy 4,296
- SIIM-FISABIO-RSNA COVID-19 4,160
- MHSMA sperm morphology 3,581
- C-NMC 3,504
- autoPET 2,924
- ISIC 2020 2,384
- BiDR 2,022
- COVID-19 Radiography DB 1,962
- SARS-CoV-2 CT 1,856

Many of the rest are small COVID CXR/CT collections and small segmentation sets: EDD2020, FUSeg, DDTI, SegPC, GlaS, RIM-ONE DL, ROSE, CHASE, RAVIR and others.

**Untrained sources that the MMBU source list marks as likely MMBU sources**

| Source | MMBU list status | Rows | Images |
|---|---|---|---|
| EyePACS (Kaggle DR 2015) | not_registered | 31,618 | 15,276 |
| EDD2020 | not_registered | 7,316 | 957 |
| Mpox Skin Lesion Dataset (MSLD v2) | not_registered | 7,755 | 646 |
| DRAC 2022 (UW-OCTA) | not_registered | 6,429 | 549 |
| mini-MIAS | blocked (excluded) | 4,299 | 321 |
| Bone Marrow Cytomorphology | trained per the list; missing from the inventory | 87,271 | 37,616 |

EyePACS is a Kaggle competition dataset. It falls in the same class as the competition sources that the card itself withholds (APTOS 2019, SIIM-ACR) and needs its own licence review.

## 4. Answer formats (question 3)

The format of each question-answer pair was classified by rules (`answer_format`). Word statistics cover English answers only.

| Subset | Formats (share of Q&A pairs) | Answer length (words) |
|---|---|---|
| Caption | caption (long description) 99.97% | median 160 (p10 88, p90 246) |
| Instruct | open-ended 98.5%, short answer 1.5% | median 51 (p10 33, p90 73); 8,105 rows short |
| Percept | box output 38.6%, short answer 28.6%, region label 28.0%, multiple choice (lettered) 1.4%, open-ended 1.2%, count 1.2%, yes/no 1.1% | median 3 (p10 1, p90 10) |

- **Region captions.** The Caption subset also contains region captions: the question carries a `<box>` and the answer starts "This region ...".
- **Where class labels are explicit.**
  - Percept classification rows (318,042) carry a `label` field. There are 388 distinct label strings.
  - Percept grounding rows (528,436) carry `<ref>class</ref>` and/or boxes, with 222 distinct `<ref>` classes.
  - Caption and Instruct rows have no label field and no `<ref>` tags; their class is implicit in GPT-4o prose.
- **Answer vs label.** In classification rows the answer equals the `label` field in 53.5% of rows and contains it in 10.4%. In 36.1% it differs: a letter, a paraphrase such as "Mild diabetic retinopathy" for `level 1 diabetic retinopathy` or "Meniscus tear" for `knee-meniscal abnormality`, or a yes/no. The `label` field, not the answer, is therefore the extractable class.
- **Question styles in classification rows.** 75.4% ask for the label with no options. 20.6% list options in the text or name a closed set ("Is it an eosinophil, lymphocyte, monocyte, or neutrophil?"). 4.1% use lettered options.
- **Boxes.** Boxes are `[x1, y1, x2, y2]` in a 0-1000 frame (InternVL convention), either as `[[...]]` lists or as single boxes. All 1,064,187 boxes on 3D slices are valid (inside the frame, x1 < x2, y1 < y2).

## 5. Label quality (question 4)

### 5.1 Against our registry labels on matched images

**How images were matched.** A GMAI image is matched to a record in our compact caches by file stem. Stems that are not distinctive (for example `115` or `48_l1`) must also find every non-generic GMAI folder (class or patient folder) in our relpath. Several records of one image are merged. One verdict is given per image.

**How labels are compared.** The GMAI class string is compared with our native label, target, renderings and synonyms (normalized, singular/plural). Three judgement tables encode the decisions; nothing is left unresolved.
- `EQUIV`: same class in other words, or a coarser class that contains ours.
- `RENAMED`: an overlapping class with a changed meaning.
- `WRONG`: a contradictory class name.

| GMAI folder (our entry) | Images scored | Agree | Renamed | Wrong | Notes |
|---|---|---|---|---|---|
| Bone_Marrow_Cytomorphology (bone_marrow_cytomorphology_mll) | 12,530 | 88.2% | | 11.8% | EBO→"blast" 662, PMO→"myelocyte" 538, MMZ→"myelocyte" 151, PEB→"blast" 77, PEB→"erythroblast" 47 |
| crc100k (nct_crc_he_100k) | 5,295 | 100% | | | |
| isic2019 | 3,757 | 100% | | | |
| isic2018 (isic2018_task3) | 1,832 | 52.8% | 47.2% | | BKL→"seborrheic keratosis" 864 (narrower: BKL also covers solar lentigo and LPLK) |
| OCT2017 (kermany2018_oct) | 1,781 | 100% | | | |
| PAD-UFES-20 | 1,133 | 100% | | | |
| breakhis_* (breakhis) | 1,214 | 100% | | | coarsened to benign/malignant (every subtype maps correctly) |
| isic2020 (isic2020_*) | 987 | 0% | | 100% | "benign melanoma" for benign 829, nevus 152, lentigo/SK/LPLK 6 |
| deepdr_task2 (deepdrid_overall_quality) | 824 | 100% | | | |
| Osteosarcoma | 822 | 100% | | | |
| isbi2016_part3 (isic2016_task1_3) | 705 | 100% | | | |
| deepdr_task1 (deepdrid_dr_grading) | 308 | 70.1% | | 29.9% | all 92 wrong grades equal the patient's maximum grade (DeepDRiD `patient_DR_Level`), not the image's own eye grade |
| PARAGUAY_757 (paraguay_dr_fundus) | 148 | 100% | | | only 148 images matched safely (per-class numbering); see 5.2 |
| deepdr_task3 (deepdrid_uwf_dr_grading) | 29 | 100% | | | |
| **Total** | **31,365** | **89.1%** | **2.8%** | **8.2%** | |

- **Unmatched folders.** Kermany CXR (our Mendeley release names files differently from GMAI's Kaggle copy), Retinal OCT C8, OLIVES, PanNuke and BCSS (GMAI re-cut patches), and the 3D slices (our caches index volumes, not PNG slices) could not be matched by name.
- **Region and box rows.** The GMAI `<ref>` class was compared with the record's class set. Where we hold per-class boxes, it was also compared with the class of our box that has the highest IoU (IoU >= 0.5 required).

| GMAI folder | Class in our record's set | Class of our best-IoU box (IoU >= 0.5) |
|---|---|---|
| ChestX-Det (semantic_seg) | 17,116: 100% agree (after EQUIV renames: "lung consolidation", "rib fracture", "lung nodule", ...) | 16,517: 97.8% agree |
| **ChestX-Det_det (det)** | 18,492: 25.4% agree, 74.6% wrong | 18,492: **11.0% agree, 89.0% wrong** |
| EndoCV2020_EAD_det (ead2020_artefacts) | 25,320: 100% | 25,320: 99.99% |
| cvc_clinicdb | 1,525: 100% | 1,525: 100% |
| kvasir_seg_aliyun (kvasir_seg) | 2,405: 100% | 2,405: 100% |
| isic2018_task2 / isic2016_task2b | 21,289: 100% (attribute names like "pigment network skin lesion") | not scored (our boxes are lesion boxes) |

**ChestX-Det_det has a consistent class permutation.** Its boxes coincide with our boxes on the same images (every GMAI box has IoU >= 0.5 with one of ours), but the names are shifted. The most common pairs (GMAI name → our name of the same box):
- "pulmonary fibrosis" → Effusion 4,401
- "cardiomegaly" → Consolidation 4,352
- "emphysema" → Fibrosis 1,500
- "pulmonary consolidation" → Pleural Thickening 1,400
- "pleural thickening" → Fracture 1,221
- "pulmonary calcification" → Atelectasis 675
- "pleural effusion" → Cardiomegaly 579
- "pulmonary mass" → Emphysema 404
- "atelectasis" → Mass 323
- "bone fracture" → Calcification 259

GMAI's own segmentation copy of the same images agrees with us (97.8%), so the error is in GMAI's detection export, not in our labels.

### 5.2 Against the class encoded in the source's own path or file name (every row, matched or not)

| GMAI folder | Rows | Agree | Wrong | Examples |
|---|---|---|---|---|
| Bone_Marrow_Cytomorphology (file prefix = class code) | 15,280 | 90.0% | 10.0% | `EBO_14859.png` labelled "blast" (664 EBO images); PMO→"myelocyte"; MMZ→"myelocyte" 151 |
| PARAGUAY_757 (class folder) | 4,696 | 77.8% | 22.2% | "4. Severe NPDR/292.jpg" labelled "proliferative diabetic retinopathy" (302); Moderate→PDR 169; Very Severe→"severe" 381 and →PDR 180; Mild→PDR 9 |
| cell_images_malaria (class folder) | 993 | 44.9% | 55.1% | every `Uninfected/...` row (547) labelled "infected with malaria" |
| BiDR_2838 (class folder) | 2,744 | 81.6% (purity) | | `No_DR/...` labelled "diabetic retinopathy" 506 of 2,250 |
| glaucoma_detection (class folder) | 18 | | | `Glaucoma_Negative/...` labelled "glaucoma" 11 of 17 |
| RadImageNet (excluded; region/class folders) | 156,210 | 97.4% (purity) | | `US/gb` (gallbladder) labelled "bladder" 987 times |
| C-NMC preliminary test (`leukemia`) | 2,000 | | | the second class is named "hematologic malignancies"; C-NMC's `hem` class means normal B-lymphoid precursors (inverted meaning) |
| crc100k, OCT2017, Retinal OCT C8, Kaggle blood cells, BreakHis, Kermany CXR, C_NMC_2019 | 17,430 | 100% | | |
| **Total scored with our label forms** | **38,399** | **91.9%** | **8.1%** | |

**The errors carry into the GPT-4o text.** One example: an Instruct row for `cell_images_malaria/images/Uninfected/C158P119ThinF_IMG_20151115_181558_cell_193.png` describes "the presence of Plasmodium parasites within the red blood cells". A rough regex count (English only, indicative) found that the Caption/Instruct text for images whose Percept label contradicts the source folder mentions the wrong class in 34-76% of rows. Some rows are correct even when the Percept label is wrong, for example the Paraguay "Severe NPDR/292.jpg" Instruct text says "severe nonproliferative".

**Laterality on 3D slices** (radiological convention: patient left on the image right; axial and coronal; box centre).
- AMOS MRI: 0% swapped.
- TotalSegmentator: 1.43% swapped (axial) and 1.16% (coronal). The swaps sit in structures that cross or touch the midline: left brachiocephalic vein 43.7%, left iliac vein 11.3%, left common carotid 9.4%, iliac arteries 5-6%. Femur and hip are below 3%.
- There is no systematic left/right label swap.

## 6. Split hygiene and benchmark overlap (question 5)

**Official test and validation material (all annotation rows; `splits.json`)**

| Source | Evidence | Images |
|---|---|---|
| TotalSegmentator | 1,228 GMAI cases (s0000-s1429) = the whole v2.0.1 release, including 89 official test cases (`meta_v3.0.0.csv` split test + the 24 v2.0.1-test ids in `totalsegmentator_ct.yaml`) | 10,554 slices of test cases (all in chunk 001) |
| AMOS22 MRI | 60 cases: 40 official train, 20 official validation (case ids vs our compact cache's `official_split`) | 7,564 slices of validation cases |
| ChestX-Det (detection copy) | path `images/test/` | 527 |
| SARAS-MESAD | `images/test/` 1,559; `images/val/` 853 | 2,412 |
| C-NMC 2019 (`leukemia`) | `validation_data/C-NMC_test_prelim_phase_data` | 1,261 |
| DeepDRiD UWF | `ultra-widefield-test` 52; `-validation` 50 | 102 |
| Others with `val` folders | m2caiSeg 303, FUSeg 178, SegPC 199, PARAGUAY 123, Knee OA 120, isic2018_task2 74, BiDR 42, chest CT 55, MHSMA 126, BCCD test 36 / val 73, COVID-19 image dataset test 32, CHASE 7 | |

The paper's claim that the data use "strictly public training sets" does not hold for these sources.

**Perceptual-hash matches of the 187,502 chunk-001 images against every reference set.** Method: `data_engine.decontam` long DCT hash plus near-exact pHash/dHash, standard thresholds. These are counts only (compliance section 4) and do not feed any weighting or prioritization.

| Reference set (file stem) | Reference images | Chunk-001 images matching |
|---|---|---|
| MMBU dev (`mmbu_dev`) | 3,147 | 134 |
| GMAI-MMBench VAL (`gmai_val`) | 4,549 | 273 |
| GMAI-MMBench TEST (`gmai_test`) | 21,280 | 789 |
| uBench (`ubench`) | 17,315 | 84 |
| BIOMEDICA eval (`biomedica_eval`) | 32,768 | 0 |
| MicroVQA (`microvqa`) | 3,955 | 30 |
| ChestX-Det official test (`chestx_det_test`, TEST_SPLIT_SETS) | 553 | 31 |
| NIH ChestX-ray14 official test (`nih_cxr14_test`, TEST_SPLIT_SETS) | 25,596 | 1,826 |
| MSD Task01 official test (`msd01_test`, TEST_SPLIT_SETS) | 141,690 | 0 |
| Any reference set | | 2,672 of 187,500 hashed (2 files unreadable) |

- The matches were not reviewed by eye.
- The counts are lower bounds under today's amended compliance section 4. They use the reference files as they stood when the run started (2026-11-26 08:09) and the decontam code imported then: standard thresholds for every set, and no rotation/flip (dihedral) reference variants, which the amendment of the same day requires but which are not built yet. The `msd01_test` cutoff of 0.12 can only lower its count, which is already 0. Re-run `uv run python tools/gmai_vl_audit.py hashes` after the reference sets are rebuilt.
- Any use of GMAI images would drop every hit, and the whole case for 3D slices.
- The paper's MD5 check only rules out byte-identical copies, so it cannot exclude these re-encoded or resized near-duplicates.
- Hashing and matching took 15 min 8 s, with 16 worker processes capped at 4 threads each.

## 7. Licence risk per source (question 6)

- **The open-source part is not limited to redistributable sources.**
  - **Card-restricted sources present (category B, 8,716 images).** Images are confirmed in the open zips for SIIM-ACR pneumothorax masks (2,179 of 2,179 in chunk 001) and Shenzhen/ChinaSet (46 in chunk 001; the rest presumably in chunk 002).
    - Kvasir-SEG, EndoVis 2017 RIS, EndoVis 2017 KBD, EndoVis 2015 and Montgomery have open-source annotation rows. Their images were not in chunk 001, so their presence in the other zips is not verified; the annotations claim they are there.
    - The card lists the Kaggle "Pneumothorax Masks X-Ray" and "SIIM-ACR" (Subject to Competition Rules), Kvasir-SEG (Non-commercial, No Redistribution), EndoVis 2017 RIS/KBD, EndoVis15, ChinaSet and MontgomerySet as withheld.
  - **Kaggle competition data in the open part, not listed by the card:** EyePACS (Diabetic Retinopathy Detection 2015) 15,276 images, Intel-MobileODT 4,296 and SIIM-FISABIO-RSNA COVID-19 4,160. These are the same class of terms as the APTOS/SIIM-ACR entries the card withholds.
  - **Excluded by our compliance (category A):**
    - RadImageNet (RadImageNet LLC licence; the user abandoned RadImageNet on 2026-11-26, so it stays excluded).
    - Fitzpatrick17k (URL-only, third-party copyright; GMAI redistributes the images as `fizpatrick17k`).
    - JSIEC, mini-MIAS, ACRIMA and HRF (dropped as GMAI-heavy).
  - **Blocked or rejected in our ledger (category C):**
    - LC25000, Kaggle blood cells, BCCD and NLM malaria thin cells: no licence stated (tier C).
    - EndoVis 2017 RIS: challenge rules (C); counted under B above.
    - BioMediTech and m2caiSeg: rejected.
- **Tier C under compliance section 5.**
  - Categories A-C (20 sources, 262,933 images, 38.0%) cannot be used.
  - Every unregistered source (category F, 45 sources) is tier C, "unclear terms", until it has its own approved ledger row from primary-source terms.
  - The card's statement that images "follow each source's terms" passes that review to us source by source. GMAI's own "openly released" annotations do not cover the images.
- **Annotations.** The text is GPT-4o output (OpenAI). Compliance section 6 allows third-party GPT-text datasets only with the generator named, which is recorded in the ledger row. Our own policy generates training text only with Apache-2.0 Qwen models.

## 8. Recommendation (question 7)

**Do not use GMAI-VL-5.5M as a training corpus.** The reasons, each measured above:
- About 34% of the images come from sources on our exclusion list, and one of them (`fizpatrick17k`) is spelled so that our name guard misses it.
- Card-restricted and competition-only images are present.
- Official test and validation images are included for at least six sources.
- 8% of classification labels are wrong where we can check them, plus systematic failures:
  - a class permutation across a whole ChestX-Det export;
  - contradictory names (ISIC 2020, C-NMC);
  - patient-level grades on DeepDRiD.
- Caption and Instruct text inherits these errors.
- For the 21 sources we already train on, GMAI adds only GPT-4o prose over images we already hold with verified primary labels.

**Partial use, if the user wants it (in order of preference):**
1. **Discovery list only (recommended).**
   - Register these sources from their primary releases through the normal pipeline (ledger row, official training split, our own labels, hash dedup):
     - the untrained likely-MMBU sources: EDD2020, Mpox MSLD v2, DRAC 2022 UW-OCTA, and EyePACS if its terms allow;
     - large untrained sources with clear tasks: SARAS-MESAD, LYSTO, MHSMA, RUS-CHN, Knee OA KL;
     - the entries already registered and approved but absent from the training inventory (Bone Marrow Cytomorphology, C-NMC, ISIC 2020, autoPET, Osteosarcoma): check whether a later shard round covers them; if not, they need no GMAI data at all.
   - Nothing from GMAI enters training.
   - Cost: per-source adapter work; no GMAI download beyond what is here.
2. **GMAI as an image mirror for individually approved sources.**
   - Only where the primary download is impractical, after a primary-source ledger row (tier A/B) exists for that source. Use GMAI's images, but our own labels where we have them.
   - Otherwise use the Percept `label` field or `<ref>` class after these steps:
     - **(a)** remap to the registry vocabulary with explicit tables like `EQUIV`, `RENAMED` and `WRONG` in `tools/gmai_vl_audit.py`;
     - **(b)** require agreement with the class encoded in the source path or file name where one exists;
     - **(c)** drop known-bad folders or classes: ChestX-Det_det, Bone-marrow EBO/PEB/PMO/MMZ rows, PARAGUAY grades, malaria, BiDR, `glaucoma_detection`, ISIC 2020 names, DeepDRiD grades;
     - **(d)** drop official test/val material: path tokens, TotalSegmentator test ids, AMOS validation cases, C-NMC preliminary test;
     - **(e)** hash-dedup every image against all reference sets before first use, dropping the whole case for TotalSegmentator, AMOS and autoPET slices.
   - **Conversion to our task formats:**
     - classification rows become `ungrounded_classification` with the remapped native label;
     - `<ref>` plus box rows become `grounded_box` or `detection` (GMAI boxes are `[x1, y1, x2, y2]` / 1000 × width/height; ours are pixel `[x, y, w, h]`);
     - region rows (box in the question, class in the answer) become box-grounded classification;
     - 3D slices need the case id kept as the group key, and coronal/sagittal slices kept apart from our axial-only views.
   - **Estimated usable images:** at most about 180,000 (categories E + F) before licence review. Realistically far fewer:
     - about 24,000 sit in Kaggle competition sources and about 11,500 in sources of unknown provenance ("yangxi", BiDR, "CT diagnosis of COVID-19");
     - the rest each need a primary-terms review;
     - test/val material and hash hits are dropped on top.
3. **Caption/Instruct text: do not use.** If the user nonetheless wants it, restrict it to images that pass every filter in option 2, keep the GPT-4o disclosure, and expect label errors in the prose.

**Full download cost** (if the user later wants all open-source images):
- Size: 13 more archives, 132.7 GB (143.45 GB for all 14), on top of the 3.43 GB of annotations already here.
- Time: at the observed ~50 MB/s this is about 45 minutes of download plus about 15 minutes of extraction.
- Raw staging: currently 248 GB of the 400 GB budget (including this audit). The full set would reach about 381 GB. Extraction can skip excluded folders (RadImageNet and the others) with `fetch_config` exclude globs to save space.
- Disk: /home has 1.2 TB free.
- Hashing: chunk 001 (187,502 images) took 15 minutes with 16 workers. About 690,000 images would take roughly 1 hour.
- Scope: a full download is outside the current approval and is not needed for option 1.

**Follow-ups for the user (not done; outside this audit's scope or needing approval):**
- Add the GMAI spelling `fizpatrick17k` as an alias in `configs/denylist.yaml` `excluded_datasets`. The name guard does not catch it today; `SOURCE_MAP` and its test do.
- Decide whether Bone Marrow Cytomorphology (approved and cached, marked "trained" in `docs/mmbu_source_coverage.csv`) should appear in `docs/training_data_inventory.csv`.
- A full ledger regeneration would also refresh `aml_cytomorphology_lmu`'s `split_policy` text (pre-existing drift).

## 9. What could not be verified

- Whether the images of most card-restricted sources (Kvasir-SEG, EndoVis 2015/2017, Montgomery, COVIDx) are really in archives 002-014. Only chunk 001 was downloaded; the annotation rows say they are.
- **Source inference.** It comes from folder and file names. Some identities are guesses:
  - "yangxi", "CT_diagnosis_of_COVID-19" and `Eye_OCT_Rabbani_2015` are unidentified;
  - `cranium` is presumably a public brain-CT hemorrhage set;
  - EndoVis 2015 is a probable match;
  - Retinal OCT C8 and CoronaHack are Kaggle composites that overlap Kermany.
- **Primary licence terms of the 45 unregistered sources.** These were not checked; all are treated as tier C until each has its own ledger row.
- **Label agreement on sources we could not match by name.** This covers Kermany CXR (different release naming), PanNuke/BCSS patches, OLIVES and the 3D slices (no slice index in our caches). It also leaves box geometry on 3D slices unchecked against masks; only frame validity and laterality were checked.
- **The C-NMC "hematologic malignancies" naming** was judged from the class vocabulary. Per-image labels of the preliminary test set are not in our registry, since it is test data and is never used.
- **Hash matching** covers chunk 001 only (27% of the annotated images). Per-set counts use the standard thresholds and the pre-amendment reference files (no dihedral variants), so they are lower bounds. No embedding stage was run.
- **The regex estimate of error propagation into GPT-4o text** is indicative only (English rows, keyword patterns).

## Appendix: per-source table

Columns:
- Rows are given as Caption / Instruct / Percept.
- "Images" are distinct images in the open-source annotations.
- "In chunk 001" counts images present in `images_chunk_001.zip`.
- The ledger value is tier/status.
- "In training inventory" means at least one registry id is listed in `docs/training_data_inventory.csv`.

| Inferred source | GMAI folder(s) | Task(s) / modality dir(s) | Rows cap / ins / per | Images | In chunk 001 | Our registry (ledger) | In training inventory | Flags |
|---|---|---|---|---|---|---|---|---|
| RadImageNet | RadImageNet | cls / ct, mr_unknown, ultrasound | 377,147 / 174,930 / 156,210 | 224,763 | 0 | - | no | EXCLUDED (RadImageNet) |
| TotalSegmentator | TotalSegmentator_v2 | 3d_seg_images, 3d_seg_images_grounding / CT | 246,840 / 88,508 / 278,796 | 155,376 | 155,376 | totalsegmentator_ct (A/approved) | yes |  |
| SARAS-MESAD surgeon action detection | SARAS-MESAD | det / endoscopy | 70,264 / 26,287 / 119,154 | 45,405 | 0 | - | no |  |
| Bone Marrow Cytomorphology (MLL) | Bone_Marrow_Cytomorphology | cls / pathology | 53,730 / 18,261 / 15,280 | 37,616 | 0 | bone_marrow_cytomorphology_mll (A/approved) | no | MMBU-likely (trained) |
| AMOS22 (MRI) | AMOS_MR | 3d_seg_images, 3d_seg_images_grounding / MR | 42,410 / 7,903 / 43,823 | 22,618 | 22,618 | amos22_mri (B/approved) | yes |  |
| EyePACS (Kaggle DR 2015) | diabetic, eyepacs | cls / fundus_photography | 22,072 / 5,332 / 4,214 | 15,276 | 0 | - | no | MMBU-likely (not_registered) |
| LYSTO | lysto | cls / histopathology | 32,864 / 12,317 / 19,730 | 12,934 | 0 | - | no |  |
| LC25000 | lc25000 | cls / histopathology | 15,593 / 6,578 / 5,000 | 10,818 | 0 | lc25000_colon (C/blocked), lc25000_lung (C/blocked) | no |  |
| Retinal OCT C8 (Kaggle composite incl. Kermany OCT) | Retina-OCT-C8 | cls / oct | 16,654 / 5,178 / 3,202 | 10,292 | 0 | kermany2018_oct (B/approved) | yes |  |
| Kermany OCT | OCT2017 | cls / oct | 10,859 / 2,876 / 1,781 | 9,668 | 0 | kermany2018_oct (B/approved) | yes |  |
| 'yangxi' eye-axis fundus set (unknown) | yangxi | cls / fundus_photography | 12,023 / 2,928 / 2,000 | 9,037 | 0 | - | no |  |
| Augmented Ocular Diseases (AOD, Kaggle) | AOD_14800 | cls / fundus_photography | 12,355 / 5,316 / 4,070 | 7,455 | 0 | - | no |  |
| PanNuke | pannuke | semantic_seg / histopathology | 13,924 / 9,002 / 18,075 | 7,412 | 0 | pannuke_adrenal_gland (B/approved), pannuke_bile_duct (B/approved), pannuke_bladder (B/approved) +16 | yes | MMBU-likely (trained) |
| ISIC 2019 | isic2019 | cls / dermoscopy | 11,354 / 6,124 / 4,965 | 7,187 | 0 | isic2019 (B/approved) | yes | MMBU-likely (trained) |
| Fitzpatrick17k | fizpatrick17k | cls / dermoscopy | 16,380 / 8,663 / 9,000 | 6,855 | 0 | - | no | EXCLUDED (Fitzpatrick17k) |
| Blood Cell Images (Kaggle, Mooney) | blood_cell_images_dataset | cls / microscopy_images | 8,531 / 2,860 / 4,000 | 6,791 | 0 | blood_cell_images_mooney (C/blocked) | no |  |
| RUS-CHN hand radiograph joints | RUS_CHN | cls / x_ray | 22,817 / 9,929 / 9,000 | 6,567 | 0 | - | no |  |
| NCT-CRC-HE-100K | crc100k | cls / histopathology | 18,851 / 8,670 / 8,000 | 6,329 | 0 | nct_crc_he_100k (A/approved) | yes | MMBU-likely (trained) |
| ChestX-Det | ChestX-Det, ChestX-Det_det | det, semantic_seg / x_ray | 20,056 / 29,393 / 14,148 | 5,400 | 2,364 | chestx_det (A/approved), nih_chestxray14 (A/approved) | yes | MMBU-likely (trained) |
| Knee osteoarthritis KL grades (OAI-derived, Kaggle) | Knee_Osteoarthritis_Dataset | cls / x_ray | 13,879 / 6,255 / 5,000 | 5,359 | 0 | - | no |  |
| OLIVES | OLIVES_fundus_photography | cls / fundus_photography | 9,206 / 2,899 / 2,000 | 4,392 | 0 | olives_nir_diagnosis (A/approved) | yes | MMBU-likely (trained) |
| Intel & MobileODT cervical screening (Kaggle competition) | intel_moblileodt_cervical_cancer_screening | cls / colposcopy | 8,272 / 4,020 / 2,999 | 4,296 | 0 | - | no |  |
| SIIM-FISABIO-RSNA COVID-19 (Kaggle competition) | siim_covid19 | cls / x_ray | 10,745 / 4,793 / 4,000 | 4,160 | 0 | - | no |  |
| BreakHis | breakhis_100x, breakhis_200x +2 | cls / histopathology | 6,536 / 2,650 / 2,000 | 3,887 | 0 | breakhis (B/approved) | yes | MMBU-likely (trained) |
| MHSMA sperm morphology | mhsma_acrosome, mhsma_head +2 | cls / microscopy_images | 13,121 / 5,876 / 0 | 3,581 | 0 | - | no |  |
| C-NMC 2019 | C_NMC_2019, leukemia | cls / microscopy_images, pathology | 5,628 / 2,638 / 3,000 | 3,504 | 0 | c_nmc_2019 (A/approved) | no |  |
| ISIC 2018 Task 3 (HAM10000) | isic2018 | cls / dermoscopy | 6,352 / 3,243 / 2,396 | 3,392 | 0 | isic2018_task3 (B/approved) | yes | MMBU-likely (trained) |
| autoPET FDG-PET/CT | AutoPET | 3d_seg_images / CT, PET | 5,848 / 0 / 5,848 | 2,924 | 2,924 | autopet_fdg_lesions (B/approved), autopet_fdg_diagnosis (B/approved) | no |  |
| ISIC 2020 | isic2020 | cls / dermoscopy | 2,233 / 1,382 / 1,000 | 2,384 | 0 | isic2020_diagnosis (B/approved), isic2020_malignancy (B/approved) | no |  |
| EAD2020 | EndoCV2020_EAD_det | det / endoscopy | 14,724 / 13,304 / 5,208 | 2,304 | 0 | ead2020_artefacts (B/approved) | yes |  |
| SIIM-ACR pneumothorax (Kaggle masks) | Chest_Image_Pneum | semantic_seg / x_ray | 1,276 / 251 / 6,126 | 2,179 | 2,179 | - | no | card-restricted: Pneumothorax Masks X-Ray / SIIM-ACR Pneumothorax Segmentation |
| COVIDx CXR-2 | covidxcxr_2 | cls / x_ray | 3,018 / 947 / 778 | 2,169 | 0 | - | no | card-restricted: COVIDx_CXR-4 (related version) |
| DeepDRiD | deepdr_task1, deepdr_task2, deepdr_task3 | cls / fundus_photography | 5,574 / 2,311 / 1,767 | 2,158 | 0 | deepdrid_dr_grading (A/approved), deepdrid_overall_quality (A/approved), deepdrid_uwf_dr_grading (A/approved) | yes | MMBU-likely (registered_not_cached) |
| ISIC 2018 Task 2 | isic2018_task2 | semantic_seg / dermoscopy | 3,596 / 8,571 / 6,204 | 2,142 | 0 | isic2018_task1_2 (A/approved) | yes |  |
| BiDR fundus (Roboflow export) | BiDR_2838 | cls / fundus_photography | 7,599 / 2,552 / 2,744 | 2,022 | 0 | - | no |  |
| COVID-19 Radiography Database (Kaggle) | covid19_radio_data | cls / x_ray | 4,814 / 1,680 / 1,356 | 1,962 | 0 | - | no |  |
| BioMediTech RPE | BioMediTech | cls / microscopy_images | 5,668 / 2,980 / 4,000 | 1,890 | 0 | biomeditech_rpe (A/rejected) | no |  |
| SARS-CoV-2 CT-scan dataset (Soares) | SARS-COV-2 | cls / ct_2d | 4,429 / 1,266 / 1,323 | 1,856 | 0 | - | no |  |
| EndoVis 2017 robotic instrument segmentation | Robotic_instument_seg | semantic_seg / endoscopy | 3,556 / 1,919 / 4,244 | 1,778 | 0 | endovis2017_ris_binary (C/blocked), endovis2017_ris_parts (C/blocked), endovis2017_ris_types (C/blocked) | no | card-restricted: EndoVis 2017 - RIS |
| PAD-UFES-20 | PAD-UFES-20 | cls / dermoscopy | 4,363 / 2,714 / 2,089 | 1,603 | 0 | pad_ufes_20 (A/approved) | yes |  |
| Chest X-ray COVID-19 & pneumonia (Kaggle) | chest_x_ray_pa | cls / x_ray | 2,584 / 904 / 682 | 1,475 | 0 | - | no |  |
| BBBC041 (P. vivax blood smears) | bbbc041 | det / microscopy_images | 3,412 / 899 / 3,624 | 1,293 | 0 | - | no |  |
| CoronaHack CXR (Kermany CXR + COVID) | coronahack | cls / x_ray | 1,708 / 672 / 429 | 1,224 | 0 | kermany2018_cxr (B/approved) | yes |  |
| Kermany pediatric CXR | chest_x_ray | cls / x_ray | 1,749 / 608 / 430 | 1,192 | 0 | kermany2018_cxr (B/approved) | yes |  |
| ISIC 2016 | isbi2016_part3, isic2016_task2b_streaks | cls, semantic_seg / dermoscopy | 2,689 / 1,831 / 2,186 | 959 | 0 | isic2016_task1_3 (A/approved), isic2016_task2b (A/approved) | yes |  |
| EDD2020 | EndoCV2020-Sub_Challenge2_task2, EndoCV2020_EDD_det, EndoCV2020_EDD_seg | det, semantic_seg / endoscopy | 2,458 / 2,893 / 1,965 | 957 | 0 | - | no | MMBU-likely (not_registered) |
| Osteosarcoma tumor assessment | Osteosarcoma_Tumor_Assessment | cls / pathology | 3,345 / 1,826 / 3,000 | 915 | 0 | osteosarcoma_tumor_assessment (A/approved) | no |  |
| FUSeg 2021 foot ulcers | fusc2021 | semantic_seg / dermoscopy | 1,828 / 4,230 / 2,207 | 914 | 0 | - | no |  |
| EndoVis 2017 kidney boundary detection | kidney_boundary_detection | semantic_seg / endoscopy | 1,306 / 1,257 / 2,092 | 880 | 0 | - | no | card-restricted: EndoVis 2017 - KBD |
| BCCD (Roboflow export) | bloodcell | det / microscopy_images | 4,575 / 5,119 / 2,295 | 874 | 0 | bccd (C/blocked) | no |  |
| Kvasir-SEG | kvasir_seg_aliyun | semantic_seg / endoscopy | 454 / 6 / 2,315 | 846 | 0 | kvasir_seg (B/approved), hyperkvasir (A/approved) | yes | card-restricted: Kvasir-SEG; MMBU-likely (trained) |
| JSIEC | jsiec | cls / fundus_photography | 3,041 / 1,944 / 5,358 | 816 | 0 | - | no | EXCLUDED (JSIEC) |
| Paraguay DR fundus | PARAGUAY_757 | cls / fundus_photography | 4,502 / 2,732 / 4,696 | 726 | 0 | paraguay_dr_fundus (A/approved) | yes | MMBU-likely (registered_not_cached) |
| Chest CT-scan images (Kaggle) | chest_ct_scan | cls / ct_2d | 2,598 / 1,533 / 3,000 | 662 | 0 | - | no |  |
| Mpox Skin Lesion Dataset (MSLD) | monkeypox | cls / dermoscopy | 2,371 / 1,624 / 3,760 | 646 | 0 | - | no | MMBU-likely (not_registered) |
| NLM Shenzhen TB CXR (ChinaSet) | sz_cxr | semantic_seg / x_ray | 1,132 / 1,350 / 1,356 | 566 | 46 | - | no | card-restricted: ChinaSet |
| Brain CT hemorrhage ('cranium') | Cranium, cranium | det, semantic_seg / ct | 1,760 / 3,156 / 615 | 563 | 0 | - | no |  |
| COVID-CT (UCSD-AI4H) | covid_ct_covid_ct | cls / ct_2d | 1,285 / 440 / 391 | 559 | 0 | - | no |  |
| DRAC 2022 (UW-OCTA) | drac2022, drac2022_taska1 | cls, semantic_seg / fundus_photography, oct | 2,097 / 1,526 / 2,806 | 549 | 69 | - | no | MMBU-likely (not_registered) |
| m2caiSeg | m2caiSeg | semantic_seg / endoscopy | 1,092 / 1,462 / 729 | 546 | 0 | m2caiseg (B/rejected) | no |  |
| CVC-ClinicDB | cvc_clinicdb | semantic_seg / endoscopy | 456 / 6 / 1,467 | 544 | 0 | cvc_clinicdb (B/approved) | yes | MMBU-likely (trained) |
| DRIMDB | drimdb | cls / fundus_photography | 2,046 / 977 / 1,050 | 518 | 0 | - | no |  |
| DDTI thyroid ultrasound | DDTI | semantic_seg / ultrasound | 1,018 / 3,043 / 1,525 | 509 | 509 | - | no |  |
| SegPC 2021 | segpc2021 | semantic_seg / histopathology | 992 / 1,796 / 891 | 496 | 0 | - | no |  |
| iChallenge-AMD (ADAM) | adam, ichallenge_adam_task2 | cls, semantic_seg / fundus_photography | 413 / 1,315 / 667 | 405 | 233 | - | no |  |
| CT diagnosis of COVID-19 (unknown) | CT_diagnosis_of_COVID-19 | cls / ct_2d | 946 / 282 / 286 | 395 | 0 | - | no |  |
| COVID-19-CT-CXR (PMC figures) | COVID-19-CT-CXR_det, covid_19_ct_cxr | det, semantic_seg / x_ray | 1,398 / 1,787 / 888 | 369 | 204 | - | no |  |
| Bacteria detection (darkfield, Kaggle) | Bacteria_detection | semantic_seg / microscopy | 732 / 1,751 / 876 | 366 | 366 | - | no |  |
| Malignant lymphoma (IICBU 2008) | malignant_lymphoma_classification | cls / histopathology | 1,264 / 898 / 2,890 | 359 | 0 | - | no |  |
| RIM-ONE DL | rimonedl | semantic_seg / fundus_photography | 170 / 1,947 / 1,017 | 339 | 339 | - | no |  |
| Derm7pt | derm7pt | cls / dermoscopy | 395 / 362 / 25 | 337 | 0 | - | no |  |
| mini-MIAS | MIAS | cls / x_ray | 1,580 / 829 / 1,890 | 321 | 0 | - | no | EXCLUDED (MIAS); MMBU-likely (blocked) |
| PALM 2019 (iChallenge-PM) | palm19 | cls / fundus_photography | 860 / 625 / 833 | 312 | 0 | - | no |  |
| NLM malaria thin-smear cell images | cell_images_malaria | cls / histopathology | 1,023 / 730 / 993 | 269 | 0 | nlm_malaria_thin_cell_images (C/blocked) | no |  |
| COVID-19 Image Dataset (Kaggle) | covid_19_image_dataset | cls / x_ray | 482 / 268 / 103 | 238 | 0 | - | no |  |
| ACRIMA | acrima | cls / fundus_photography | 247 / 212 / 6 | 231 | 0 | - | no | EXCLUDED (ACRIMA) |
| ROSE (OCTA vessels) | rose | semantic_seg / fundus_photography | 102 / 616 / 456 | 179 | 179 | - | no |  |
| HuSHeM sperm heads | hushem | cls / microscopy_images | 1,039 / 390 / 0 | 173 | 0 | - | no |  |
| EndoVis 2015 instrument segmentation | EndoVIs15_IST | semantic_seg / endoscopy | 320 / 933 / 480 | 160 | 0 | - | no | card-restricted: EndoVis15 (probable) |
| NLM Montgomery TB CXR | pulmonary_chest_x_ray_montgomery | cls / x_ray | 294 / 229 / 105 | 138 | 0 | - | no | card-restricted: MontgomerySet |
| BCSS | bcss | semantic_seg / histopathology | 116 / 284 / 360 | 131 | 0 | bcss (A/approved) | yes |  |
| GlaS | glas | semantic_seg / histopathology | 170 / 510 / 255 | 85 | 0 | - | no |  |
| Glaucoma detection (Kaggle) | glaucoma_detection | cls / fundus_photography | 55 / 10 / 18 | 62 | 0 | - | no |  |
| IDRiD | IDRID | semantic_seg / fundus_photography | 108 / 534 / 162 | 54 | 54 | idrid_segmentation (A/approved) | no |  |
| UCSB breast cancer cell segmentation | Breast_Cancer_cell_seg | semantic_seg / histopathology | 100 / 247 / 123 | 50 | 0 | - | no |  |
| COVIDGR | covidgr | cls / x_ray | 53 / 20 / 21 | 47 | 0 | - | no |  |
| HRF | hrf, hrf_quality_cls | cls, semantic_seg / fundus_photography | 90 / 86 / 75 | 43 | 15 | - | no | EXCLUDED (HRF) |
| SLN-Breast (TCIA) | SLN-Breast | cls / histopathology | 1 / 2 / 254 | 29 | 0 | - | no |  |
| CHASE_DB1 | chase | semantic_seg / fundus_photography | 14 / 45 / 49 | 27 | 27 | - | no |  |
| RAVIR | ravir | semantic_seg / infrared_reflectance_imaging | 46 / 109 / 54 | 23 | 0 | - | no |  |
| Rabbani 2015 OCT (Isfahan; unconfirmed) | Eye_OCT_Rabbani_2015 | cls / oct | 70 / 57 / 190 | 19 | 0 | - | no |  |
| BEH glaucoma fundus (Kaggle) | BEH_634 | cls / fundus_photography | 10 / 6 / 3 | 11 | 0 | - | no |  |
