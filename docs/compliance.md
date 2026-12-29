# Compliance firewall (MMBU Challenge)

Any breach of challenge Rules 6 or 13 disqualifies the **whole team in every track**. These rules bind every human and every agent working in this repo. Enforcement lives in:
- `configs/denylist.yaml`
- `data_engine/guard.py`
- `tools/check_forbidden.py`, run as a pre-commit hook and in CI.

## 1. Never train, tune, select or source labels from
- `mmbu/mmbu-public` (dev set). Its uses are restricted (see §2).
- `ryandcunha/*`, `mmbu/mmbu-private`, and the organizer JEV models (`ryandcunha/mmbu-jev-*`).
- GMAI-MMBench VAL/TEST and all mirrors (OpenGVLab, VLMEval, louis-mart, mm-eval).
- Micro-Bench / uBench (`jnirschl/uBench`), MicroVQA (`jmhb/microvqa`), BIOMEDICA eval sets (`Biomedica2025EvalSet`, `BioMedFlickr`), every `nirschl-lab/*` copy, and OmniMedVQA.

The only exception: these benchmark images may be downloaded by `data_engine/decontam/build_reference_hashes.py` to compute perceptual hashes. Raw files are deleted after hashing; only hashes are kept, in `/home/prachh/work/mmbu/reference_hashes/`.

Added 2026-12-26 (user approval): class names may be taken as text from the public descriptions of source datasets, also of datasets whose images we may not use, never from a benchmark named in this section or from a text that describes one.

Added 2026-12-29 (user approval): class names may also be taken as text from public Wikipedia articles about medical and biological classification systems (CC BY-SA 4.0, named with address and revision), under the same exclusions.

Added 2026-12-29 (user approval): this also covers general Wikipedia articles, for example on a disease, a tissue or an implant, if only a list of types, grades or stages is taken from them.

## 2. Dev-set quarantine
- **Location:** `/home/prachh/work/mmbu/dev_quarantine/` (mode 700). Only `eval/harness_replica/sanity/` and the reference-hash builder may read it. `data_engine/guard.py` refuses this path everywhere else.
- **Allowed uses only:**
  - (a) aggregate design statistics with no per-item strings (image-size histogram, JPEG quality, overlay colour/thickness statistics, option-count distribution);
  - (b) parse and format sanity checks of our outputs;
  - (c) perceptual-hash decontamination;
  - (d) one judge-scored run of the frozen final model;
  - (e) judge-scoring our checkpoints and the stock bases with the strict official parser, to choose among checkpoints
    and to decide which datasets to add (organizer Submission Guide, Step 2 item 6: "checkpoint or data selection
    only"; disclosed in the final form; added 2026-11-26 with the user's approval). Only aggregate scores leave the
    quarantine; per-item predictions and judgments stay inside it.
    - Clarification (decision D2 of docs/overhaul_plan_2026-12-19.md, approved by the user on 2026-12-19 at 23:38 CET:
      'approve all your recommendations and start the runs asap'): aggregate per-task dev scores and per-task dev item
      counts may also inform which task types of already-approved datasets we include; the amount comes from our
      existing quota, not from dev shares; the change is checked on our held-out sets and disclosed in Text C.
    - Added 2026-12-21 (user approval): for the new-data wave of docs/overhaul_addendum_newdata_2026-12-21.md, aggregate dev scores and dev item counts and shares per modality and per medical domain, and an estimate derived from them of the share of each modality's dev items that our training sources do not cover, informed in which image types (optical imaging, endoscopy, light and fluorescence microscopy) new public datasets were sought; aggregate dev score changes that followed earlier additions informed the per-entry and per-cell size caps. No per-item dev data, no task-by-modality joint inference and no extrapolation to counts of hidden-set sources was used. Within those image types, the datasets were chosen from their licences, splits and label spaces and our own training mix, and the amounts come from our own per-entry, per-submodality and per-cell caps, not from dev shares. The change is checked on our held-out sets and disclosed in Text C.
    - Added 2026-12-26 (user approval): for the round of docs/addendum_round_until_dec31_2026-12-26.md, aggregate dev scores per modality and per medical domain informed in which fields new public datasets were sought (ophthalmology, surgery and endoscopy, pathology and cytology, radiology, dentistry, ultrasound); no per-item dev data was used.
- **Forbidden:**
  - any tuning on dev (prompts, decoding, processor or training settings) and any training on dev;
  - copying any dev label, option, question text or metadata value into the registry, the generators or prompts.
- **Ordering:** registry v1 (labels and metadata cards) is committed from source documents **before** dev access is requested.
- **Logging:** every dev access is recorded in `/home/prachh/work/mmbu/logs/dev_access.log`.

## 3. Provenance
- Every label, synonym, rendering and metadata value in `data_engine/registry/*.yaml` carries a `provenance:` field (source paper, README or URL).
- The metadata vocabulary comes only from the MMBU paper's text and figures (arXiv 2606.06696, v1 figure numbering: Figs. 3, 8, 9 and 10, §3.3; later arXiv versions renumber them, e.g. v1 Fig. 8 is Fig. 9 and v1 Fig. 10 is Fig. 13), lowercased, plus documented synonyms. Following the organizers' e-mail of 2026-12-04 (metadata is judged leniently; more specific is ok but not broader), each metadata field carries the most specific value that the source's own documentation and this vocabulary support, with provenance (e.g. the §3.3 specimen types 'human tissue', 'human fluid', 'human smear'; 'breast tissue' of Fig. 3d; 'gynecology' of Fig. 8). Body parts the paper does not enumerate come from the source's own documentation. Values are never taken from the dev set or the organizers' website files.
- **Quarantined information:** during planning, a research agent parsed the organizers' website visualization file (`umap_points.js`). It derived public/private counts and raw label strings, e.g. "MRI 263 vs 1,726" and lowercase modality strings such as "magnetic resonance imaging". This information is **excluded from all decisions**: it may not be used for weighting, vocabulary or priorities. Never parse that file again.
- **Private-set modality shares (added 2026-12-04, user approval):** the organizers' FAQ allows weighting the training mix by "the private set's modality shares on the website". The per-modality private item counts or shares as displayed on the challenge website, read from the page by a person and never by parsing umap_points.js, may inform data priorities and mixture weights, alongside our own dev and MSV results. Everything else derived from umap_points.js (label strings, per-item data, any other public/private breakdown) stays quarantined.
- **Allowed public aggregates:** organizer-published leaderboard tables (private task/modality/domain item counts and scores). Until organizers confirm, report MSV results under both these weights and the paper-composition weights.

## 4. Splits and decontamination
- Train only on official train/val splits; never on official test splits. Without official splits, split by group (patient, video, slide, well, case).
- Before first use, hash-dedup (1023-bit long DCT hash plus near-exact pHash/dHash, with de-padded and overlay-suppressed reference variants; a copy-detection embedding stage is added once calibrated on real known duplicates, since DINOv2 proved unable to separate copies from same-scanner scans) the following against the reference sets (dev, GMAI-MMBench VAL+TEST, uBench, BIOMEDICA eval, MicroVQA):
  - training images;
  - MSV items;
  - judge-calibration items;
  - RL prompts.
- **Cross-dataset test overlap (user decision, 2026-10-18):** the official test images of training datasets whose images
  also appear in other training datasets are hashed as reference sets too (hash only, never trained on): ChestX-Det
  test (renamed NIH ChestX-ray14 images) and the NIH ChestX-ray14 official test split
  (`data_engine/decontam/build_reference_hashes.py` TEST_SPLIT_SETS). Added 2026-11-01 (user approval): the Medical
  Segmentation Decathlon Task01 BrainTumour official test images (imagesTs), which are BraTS cases that may also be
  in the BraTS 2021 training set (`msd01_test`). Added 2026-11-26 (user approval): `msd01_test` alone uses a
  set-specific long-hash cutoff (normalized distance ≤ 0.12, calibrated on training data only), because
  skull-stripped, atlas-registered brain MRIs collide under the standard thresholds; every other reference set keeps
  the standard thresholds. Added 2026-11-26 (user approval): every reference image is also hashed in all 8
  rotation/flip variants (dihedral group), with the cutoff recalibrated on training-only pairs, because MMBU shows
  rotated and transposed radiology slices (`docs/research/volumetric_slicing_2026-11-26.md`). Added 2026-11-26 (user
  approval): the ARCADE official test frames (`arcade_test`: the test folders of both objectives in arcade.zip, about
  600 frames, range-fetched from the approved archive, hashed, then deleted). The syntax and stenosis objectives share
  re-exported frames, so a training frame of one objective can be a test frame of the other. Matching training frames
  are dropped, and ARCADE's training hold is lifted only after that dedup. Added 2026-11-27 (user approval): the IDRiD
  official testing-set images of both parts (`idrid_test`: the 27 'A. Segmentation' and 103 'B. Disease Grading'
  Set-B fundus images, images only, never masks or label files, read from the approved local archives into a
  reference-only folder, hashed, then deleted). The two parts are drawn from one image pool, so a training image of one
  part can be a testing image of the other; matching training images are dropped, and IDRiD enters training only
  after that dedup. Added 2026-11-28 (user approval): the Chile ear imagery database's official testing images
  (`chile_ear_test`: the source study's 160 otoscopy testing images, 40 per class, images only, read from the approved
  local archive into a reference-only folder, hashed, then deleted). A 2026 audit (PLOS ONE, PMC13152134) found a
  near-duplicate copy in the training images for 84 of the 160; matching training clusters are dropped, and the set
  enters training only after that dedup. Added 2026-11-28 (user approval): the FETAL_PLANES_DB official test images
  (`fpdb_test`: the 5,271 images whose `Train ` column is `0 ` in FETAL_PLANES_DB_data.csv, images only, read from the
  approved archive FETAL_PLANES_ZENODO.zip into a reference-only folder, hashed, then deleted). The FOCUS four-chamber
  set and the large-scale fetal head biometry set re-annotate FETAL_PLANES_DB images from both partitions under new
  file names, so a test image can reappear in a training set. Matching training images are dropped, and both sets
  enter training only after that dedup. Added 2026-11-28 (user approval): the official validation and test images of
  both RAM releases (`ram_test`: RAM-W600 and RAM-H1200-v1, images only, fetched read-only from the gated Hugging Face
  repositories the user's account was granted, into a reference-only folder, hashed, then deleted). The two releases
  come from one group and share radiographs, but their splits were drawn independently, so a training image of one
  release can be a validation or test image of the other. If the releases store a shared radiograph at different
  framings, the match adds a crop-tolerant check, because whole-image hashes miss crops. Matching training items are
  dropped as whole groups, and the RAM entries enter training only after that dedup. Added 2026-11-29 (user approval):
  CTPelvic1K re-annotates pelvic bones on scans from other public datasets, and its official validation and test cases
  (`splits_final.pkl` fold 0) include scans that other training entries train on: 41 MSD Task10 imagesTr scans
  (`msd_task10_colon`) and 18 KiTS cases (`kits23_segmentation`, `kits23_histology`): 14 in KiTS19's training range and
  4 KiTS19 test-range cases (case_00214, case_00276, case_00294, case_00298) that KiTS21/23 re-released as training
  data. Under the same
  rule, its CERVIX sub-dataset's validation and test cases are excluded from `btcv_cervix_organs` wherever they are
  BTCV-Cervix training subjects. These cases are excluded from those entries by case id (`training_exclude`, ids derived
  from the split file); CTPelvic1K itself trains only on its official training split.
  Added 2026-12-01 (user approval): the CORN-Pro (CORN-4) official test images (`corn_pro_test`: the 224 images of the
  release's two test folders, 112 per subset, images only, never masks, read from the approved archive CORN-Pro.zip into
  a reference-only folder, hashed, then deleted). The release's training folders hold copies of test images (4 byte
  copies, already excluded by the adapter, and 18 re-encoded copies); matching training images are dropped, and CORN-Pro
  enters training only after that dedup.
  Added 2026-12-01 (user approval): the SARS-CoV-2 CT-scan dataset's official test images (`sars_cov2_ct_test`: the 496
  images of the authors' test list imdsTest_SARS.mat, 250 COVID and 246 non-COVID slices, images only, copied from the
  approved Kaggle release into a reference-only folder, hashed, then deleted). The authors split slices, not patients, so
  the training list holds other slices of the test patients (173 of the 1,975 expected training images share a
  near-duplicate cluster with a test image); matching training clusters are dropped, and `sars_cov2_ct` enters training
  only after that dedup.
  Added 2026-12-01 (user approval): a crop-tolerant check of Lizard's kept source regions (the 69 dpath regions, cut
  at 20x from DigestPath training images, a GMAI-MMBench source) against GMAI-MMBench VAL and TEST. The reference-hash
  builder fetches each set as for its hashes and, in the same run, reduces every image to local perceptual hashes (DCT
  sign hashes of keypoint windows with their positions and sizes; data_engine/decontam/crop_match.py, calibrated on
  training images only), matches them hash to hash against the regions' hashes and deletes the raw files. No item
  metadata is read, no benchmark hash or id is kept and no reference set is added. Matching regions are dropped through
  lizard's training_exclude, and lizard enters training only after that.
  Added 2026-12-06 (user approval; user ruling of 2026-12-04 'Exclude 2 slides + hash'): Tang 2019 (`tang2019_amyloid_plaques`, Zenodo 1470797) and the 17 UC Davis slides of Wong 2022 (`wong2022_amyloid_consensus`, OSF xh2jd; its other 26 slides come from Pittsburgh and UT Southwestern) share the research groups, the UC Davis ADRC brain bank and the 4G8 amyloid-beta stain. Wong's slide ids (NA6-NA49) are not Tang's, so cases were matched on the two papers' clinical tables (Tang Supplementary Tables 1-2, Wong Additional file 2). The Tang release's official hold-out test tiles (`tang2019_test`: the 10,873 tiles of its 10 Phase III hold-out WSIs, tiles/hold-out/ of the approved Tiles.zip, images only, never tiles/hold-out.csv) are range-fetched from the approved archive into a reference-only folder, hashed, then deleted, and registered as a reference set when the hashes are installed; matching training images of any entry are dropped. The release's other hold-out set, the 20 CERAD-like hold-out WSIs (Dataset 3), was never tiled and is never fetched. Wong slides NA6 and NA21 match its CERAD-like hold-out cases 20 and 16 on age, sex, post-mortem interval, NIA-Reagan/ADNC level, Braak stage and CERAD score, which no tile hash can catch; they are excluded from wong2022 training by slide id (`training_exclude`, data_engine/fetch_lists/wong2022_tang_holdout_overlap.json), and the wong2022 adapter stops if a training fold names them without that exclusion. Wong phase-one slide NA42 matches Tang training case 42 on the same fields except Thal phase. If Wong's training folds (read after the stamp) name NA42, both entries train on that case; if not, NA42 is in Wong's phase-one hold-out test set and Tang case 42's slide is excluded from tang2019 training under the same rule, once its WSI folder is identified. wong2022 enters training only after the dedup against `tang2019_test`, and tang2019 only after that dedup and the NA42 check (`training_hold` on both).
  Added 2026-12-06 (user approval): a crop-tolerant check of the source images of `dmid_esd_object_class` against GMAI-MMBench VAL and TEST, as for Lizard. The entry's 11,062 single-object crops are cut from DMID-ESD's 366 original darkfield images, which are the images of the GMAI-MMBench source 'Bacteria detection with darkfield microscopy' (a Heilbronn University bachelor-thesis set; the same files, by name and byte size, as the Kaggle upload yangcaosb/darkfield-segnet). On the training side each crop is first traced to its original image (a crop that cannot be traced is dropped), and the originals are reduced to local perceptual hashes (data_engine/decontam/crop_match.py; the cutoff is checked on DMID-ESD training images only, and if it does not hold the entry stays held). The reference-hash builder fetches each set as for its hashes and, in the same run, reduces every image to local perceptual hashes, matches them hash to hash against the originals' hashes and deletes the raw files. No item metadata is read, no benchmark hash or id is kept and no reference set is added. Every crop of a matching original is dropped through dmid_esd_object_class's training_exclude, and the entry enters training only after that. The 366 originals are also hashed whole-image against every reference set, the dev set included, and the crops of a matching original are dropped.
  Added 2026-12-06 (user approval): the Tryp official test frames (`tryp_test`: the 612 JPEG images of Tryp/positive_images/test/images/ in the approved Tryp.zip, figshare 22825787; images only, never the label files or test.json; range-fetched from the approved archive into a reference-only folder, hashed, then deleted). Tryp's official partition is by frame, not by video: 85 of its 88 training videos also give frames to the test partition (every test video is also a training video), so a training frame can be a near-copy of a test frame. Matching training frames are dropped, and `tryp_trypanosome_dic` and `tryp_trypanosome_phase` enter training only after that dedup.
  Added 2026-12-06 (user approval): the Ziehl-Neelsen sputum smear set (`zn_tb_sputum_bacilli`, Mendeley Data 34gymtj5yc version 9) was re-split between versions of its record: versions 1-5 (856/214/268 train/val/test of 1,338 images) and versions 6-7 (1,149/142/147 of 1,438) each carry an official split of their own, assigned differently from version 9's. All 1,149 version-9 training images are byte-identical (size and CRC-32 in the archives' central directories, read by range requests; no image bytes fetched) to images of the version 6-7 archive, and 530 of them were validation or test images of an earlier version (294 of them test images: 113 in versions 6-7 and 216 in versions 1-5, 35 in both). As for the RAM releases, those earlier validation and test images count as evaluation images of the same set: the version-9 training images byte-identical to one are excluded by stem (`training_exclude`; ids, with the version, partition and member name of every earlier copy, in `data_engine/fetch_lists/zn_tb_smear_training_exclude.json`) and never fetched, so 619 training images remain (600 with at least one box). Every image of every earlier raw archive is byte-identical to a version-9 image, and the CIELAB-enhanced archives of versions 1-4 carry the raw archive's image names and splits with byte-identical label files, so the byte match finds every stored copy and no hashed reference set is added; a re-encoded copy inside version 9 would not be found (registry needs_human (3)).
  Added 2026-12-13 (user approval): 1,200 of the 1,338 images of versions 1-5 of the Ziehl-Neelsen sputum smear set (`zn_tb_sputum_bacilli`) are Roboflow export copies of the Roboflow Universe project 'Detection of Tuberculosis from phone Camera Images' (user achuka, CC BY 4.0), whose own train/valid/test split was drawn independently of the record's. As for the RAM releases, the project's valid and test images count as evaluation images of the same set. After the stamp the user exports the project and only its central directory is read (names, sizes and CRC-32). Every kept training image whose project copy is in valid or test is excluded by stem (`training_exclude`), on top of the exclusion of 2026-12-06, and the entry keeps a training_hold until then. Without the export, the 497 Roboflow copies and the 68 images first added in version 6 are excluded.
  Added 2026-12-21 (user approval): DERM12345 (Harvard Dataverse doi:10.7910/DVN/DAXZ7P; ISIC Archive collection 399, which holds all 12,345 of its images) and MILK10k (ISIC Archive collection 425, doi:10.34970/648456) are checked for cross-dataset test overlap at the identifier level instead of with new hash reference sets. On the ISIC Archive API (image-facet counts per collection and for their unions, read 2026-12-21; method validated on the overlaps the registry already records), neither shares an image id with any of collections 60-74, which are all fifteen ISIC 2016-2020 challenge training, validation and test splits (including Challenge 2019: Test, collection 72, which holds the test part of BCN20000, a training entry), with the MILK10k Benchmark (collection 424), or with the other. No reference set is added. Both entries must still pass the standard hash dedup against every installed reference set, and both train only on their official training files; their test files are never fetched. Residual risk, accepted: an image re-uploaded to the ISIC Archive under a new id is not seen by an id-level check.
  Added 2026-12-21 (user approval): the datasets of the new-data wave follow NA-10 of docs/overhaul_addendum_newdata_2026-12-21.md. They train only on official training splits; where an earlier public version of a release had an official split, only ids that are training ids in every version are trained; a release counts as having no official split only if neither it nor an earlier release defines one in its paper, README, datasheet or metadata files, and is then trained with our own holdout (holdout_frac 0.08, grouped by patient, video, infant or slide, else by image cluster) and disclosed as such; no new entry gets holdout_frac 0; rulings (1) and (2) of 2026-12-01 are not extended; official validation and test material is never extracted, opened or trained on.
- **Training splits (organizer clarification, 2026-10-19):** training uses only the official TRAINING split of each source
  dataset, with disclosure (`docs/training_data_inventory.md`). Official validation splits are used only for evaluation;
  official test splits are never used. Source overlap is allowed; example overlap with benchmark items is removed by dedup.
  Added 2026-12-01 (user rulings on the official-split audit): (1) Labelled images that a dataset's published split does
  not cover are kept as data without an official split and disclosed with exact per-entry counts (registry
  split.disclosure, training-data inventory, model card): FracAtlas's 3,305 Non_fractured images (the authors' lists hold
  only fractured images), GastroVision's 70 images of the five classes outside its 22-class split, Kvasir-Capsule's 76
  frames in neither cross-validation fold, and all 430 UT-EndoMRI images (subjects outside the RAovSeg split, whose own
  subjects are never used). (2) Releases whose only official partition is a set of cross-validation folds are trained on
  every fold and disclosed as 'official cross-validation folds, all used for training (no held-out test split)': BUS-BRA
  (3 entries), DeepFluoro, Kvasir-Capsule, Moccia NBI, NBI-InfFrames with IBSU-1432, NasalSeg and Cataract-1K
  segmentation. PI-CAI (3 entries) and C-NMC 2019 are disclosed the same way, except that their separate official test
  sets exist and are never used. ExoDisc (2 entries) is evaluation-only (MSV-OOD) and never trained. (3) The BraTS 2021
  official validation-cohort cases inside UCSF-PDGM (36 patients, 4 entries) and UPENN-GBM (44 patients, 3 entries) are
  excluded from training by case id (training_exclude; ids derived from TCIA's BraTS2021_MappingToTCIA.xlsx), as the
  CTPelvic1K and RAM cases above. They gave 554 rows of the v9 and of the v9pre training data. (4) RIVA
  (riva_pap_smear_cells) is kept, and its disclosure states that the release includes the 131 patches that participants
  report the challenge's Kaggle copy uses for validation, which cannot be separated without that list. Splits that a
  paper used but never published are disclosed as such: ImageTAAD (its training folder holds the paper's 20 validation
  scans), Cataract-1K phase, ImageCHD and ImageTBAD. The user asks the organizers about (1), (2) and (4).
  Added 2026-12-03: the organizers answered the e-mail of 2026-12-03: "In general only train on specifically released
  training sets released (especially if you plan on release or publishing the model). Even if there is no released test
  set with folds you should keep some part of the dataset held out to test on." The user decided on 2026-12-03 to keep
  (1) and (2) as ruled above, disclosed. For (4), the 131 RIVA validation patches are identified from the challenge's
  Kaggle copy and excluded, so RIVA trains on its 828 training patches.
- **On a hit:** drop the image, or the whole case for 3D data.
- **Hit statistics never influence data weighting or prioritization.** They are logged only as counts.
- **Dropped datasets (GMAI-heavy):** MIAS, PH2, TCB, JSIEC, GAMMA, AV-nicking, Corneal Nerve, MED-NODE, HRF, ACRIMA.
  "Corneal Nerve" means the Padova BioImLab corneal-nerve set only (user ruling 2026-11-26, registry batch 4 checklist
  item 4h); other corneal confocal datasets such as CCM-Seg are not covered by this drop.
- Every sample carries `mmbu_source_risk` ∈ {`none`, `possible_source`, `confirmed_source`, `nc_hidden_only`}, so a clean mixture is a filter, not a rebuild.

## 5. Licenses
- **The ledger is a hard gate.** `docs/license_ledger.csv` records primary-source terms, attribution text, pinned revision and generator for every dataset. No adapter may download a dataset without an approved ledger row.
  Added 2026-12-21 (user approval): before a stamp, registrars read only public metadata (record pages, DataCite, the repositories' public APIs and the papers); archive members and a release's README, datasheet and metadata files are read only after the stamp, through the guarded downloader on the entry's allowlisted host (NA-11 of docs/overhaul_addendum_newdata_2026-12-21.md).
  Added 2026-12-26 (user approval): the public page of a dataset, including the README shown on it, may be read without a stamp for the class lists of the round until December 31; no other file.
- **Tiers:**
  - A: CC0 / CC-BY / MIT / Apache, and other attribution-only licences such as ODC-By 1.0 (user decision 2026-12-02,
    hygd_gon: PhysioNet open access, not credentialed). Use.
  - B: CC-BY-NC / NC-SA or a research-only license that permits model training. Use.
  - C: excluded unless written permission exists. Covers no-derivatives, no-redistribution, academic-institution-only, unclear terms, competition-only without research permission, and credentialed (PhysioNet) data.
- Excluded outright: Fitzpatrick17k (URL-only, third-party copyright) and RadImageNet. RadImageNet was abandoned by the user on 2026-11-26 (at that time no data-use agreement was to be signed and it was not pursued further); it stays excluded. The one exception is the RadImageNet-VQA entry below, used under written permission from RadImageNet LLC dated 2026-12-12 that the user holds; RadImageNet itself and every other copy of it stay excluded.
- **RadImageNet-VQA exception (user approval of this text; written permission from RadImageNet LLC dated 2026-12-12, held by the user):** the registry entry `radimagenet_vqa_ct_mri_pathology` ("RadImageNet-VQA (CT/MRI pathology)") trains on RadImageNet-VQA (`raidium/RadImageNet-VQA`, revision 9add2548cca069f088b9d0e44bfac849a53a5c31). It is tier C. The repository stays in `forbidden_mirrors`; its `excluded_dataset_exceptions` record in `configs/denylist.yaml` binds it to this entry alone (its exact id and name together) and to the 59 official training files at that revision, so every other entry, file, revision, URL form and fetch path that reaches the repository stays refused, and no other copy, split or spelling of RadImageNet can be registered under it.
  - Permission, recorded on the user's report (as for kvasir_capsule): written permission from RadImageNet LLC dated 2026-12-12, countersigned, which the user holds. The user chose on 2026-12-15 not to provide its text to the repository, and its form (a data-use agreement or a letter) is not stated here. Its scope, as the user confirmed on 2026-12-15 at 05:52 CET: (1) training on the official train split, including training samples derived from its images; (2) the public CC BY-NC-SA 4.0 weights of both tracks with RadImageNet named as the source, and the technical report; (3) the whole team, a for-profit-affiliated team and cash prizes; (4) overriding the Hugging Face click-through agreement's restrictions for this use, with no recall of the released weights; (5) the validation split for evaluation. Nothing beyond these five points is relied on. The repository card's Apache-2.0 tag does not cover the images.
  - Organizer clearance: the organizers' public FAQ (read 2026-12-04, `docs/office_hours_log.md`) lists RadImageNet as allowed with disclosure. Their Discord ruling as relayed by the user (`docs/office_hours_log.md`) reads 'RadImageNet allowed with disclosure (DUA still needed)': the organizers' clearance does not replace the data owner's terms, and the data owner's side is RadImageNet LLC's written permission above. Together they are what MMBU_PLAN.md section 5 item 6 and Appendix A item 10 ask for.
  - Splits: only the official training split per the RadImageNet-VQA paper (arXiv 2512.17396: 'the full RadImageNet training split'; RadImageNet's own paper splits by patient), i.e. the 59 files `alignment/train-00000-of-00059.parquet` to `alignment/train-00058-of-00059.parquet` (750,009 images), with RadImageNet's native labels (modality, location, pathology). The release's generated captions and questions are not used. The validation split (`alignment/val-*`, 83,668 images) is covered for evaluation by point (5) but is not fetched under this exception; using it needs its own approved text. The benchmark (`benchmark/test-00000-of-00001.parquet`: 1,000 RadImageNet test-split images, 9,000 questions), the `instruct/*` files, `VQA-DeepLearning/radimagenet-vqa-500-test` and `convergedmachine/Refined-RadImagenet` are never fetched, hashed or trained on. The fetch list is exactly the 59 training files at that revision, each pinned by bytes and git blob id (registry `only_files`, `data_engine/fetch_config.yaml` radimagenet_vqa, `tests/test_radimagenet_vqa.py`).
  - Handling: the user accepts the Hugging Face gate on the team account; no agent ever does. Every team member who handles the files accepts the agreement individually, unless the user states that the permission covers the team without it. The files stay in owner-only folders. As tier C, no image is viewed or sent to an external API, and every check is numeric. Training images are hash-deduplicated against every installed reference set before first use (GMAI-MMBench lists 4,608 RadImageNet cases in its Table 4; the gmai_val and gmai_test hashes cover them). The model card reads 'written permission from the data owner (on file)', where 'on file' means held by the user.
- **ShareAlike mixing (user decision 2026-11-27):** CC BY-SA entries and CC BY-NC-SA entries are both trained on.
  - The BY-SA entries are the approved training entries whose data are licensed CC BY-SA 4.0, and the training entries
    whose images are CC BY-SA material although their ledger row applies another licence. On 2026-12-02 they are the
    ten MSD tasks, DeepDRiD, ISLES 2022, OpenCell, Red Lesion Endoscopy, VerSe, the Sechenov cystoscopy videos and
    FLARE22. MSD Task03 (Liver) holds LiTS challenge scans; they are used under MSD's CC BY-SA 4.0 re-release, the
    operative licence by the user's decision of 2026-12-02. The LiTS owners state CC BY-NC-SA (their benchmark paper)
    and CC BY-NC-ND 4.0 (their CodaLab challenge page); the NoDerivatives statement is not treated as binding for the
    MSD copy, the CT-ORG rejection of 2026-10-19 is not revisited, and Task03's ledger row keeps applying
    CC BY-NC-SA 4.0 (tier B). FLARE22's ledger row applies research-only terms, but its CT images are MSD Task07 scans.
    Shiraz PET/CT is licensed CC BY-SA 4.0 as well but is evaluation-only (MSV-OOD) and never trained on. Later CC BY-SA
    approvals join the group through the ledger gate, and the model card names every BY-SA entry that a model was
    trained on (`package/model_card.py`).
  - If trained weights counted as Adapted Material, no single licence could satisfy both ShareAlike clauses. The user
    accepted that risk.
  - The released models are licensed CC BY-NC-SA 4.0, matching the non-commercial majority of the data. The tension is
    disclosed in the data disclosure (`docs/licence_compatibility_2026-11-27.md`).
- **GPL-3.0-or-later data (user decision 2026-12-02):** a dataset released under GPL 3.0+ (papila_diagnosis) is tier A and
  is treated like the CC BY-SA entries above: copyleft, trained on, and named next to them in the data disclosure. If
  trained weights counted as a work based on it, GPL-3.0 would ask for GPL licensing, which the non-commercial data does
  not permit; the user accepted that risk when including PAPILA, extending the ShareAlike decision of 2026-11-27.
- **BTCV-Cervix exception (user ruling 2026-11-28):** the cervix part of the MICCAI 2015 challenge "Multi-Atlas Labeling
  Beyond the Cranial Vault" (Synapse syn3193805, folder syn3378972; planning CTs from Erasmus MC) is trained on although
  no licence is stated.
  - The challenge released its training data to registered participants "under the conditions of the data sponsors", but
    no conditions were ever published. The Rules page covers only challenge entries.
  - Synapse lists no access requirement for the project or the Cervix folder (API, checked 2026-11-28).
  - This is a user-approved exception to the "unclear terms" rule of tier C, for this dataset only. It does not extend to
    the abdomen part.
  - Only the 30 official training subjects (`RawData/Training`) are used. The 20 testing subjects and the
    training-to-testing registration data are never extracted. The use is disclosed.
  - The organizers were asked to confirm this use (`docs/permission_emails_2026-11-28.md`, draft 1, sent 2026-11-28).
    The user reported the same day that all of that day's requests had been approved, and on 2026-11-29 approved
    recording this here. The entry's `license.permission` cites the confirmation.
- **Denylisted mirrors** are listed in `configs/denylist.yaml`.

## 6. Synthetic data and external APIs
- The team generates training text only with Apache-2.0 open models (Qwen3.5 family).
- Third-party datasets that contain GPT-generated text (PubMedVision, PMC-VQA, some FineVision subsets) are allowed but disclosed, with the generator named, in the ledger's `generator` column.
- Claude or GPT may serve as an offline judge or anchor model, never to generate training data.
- Only Tier-A images may be sent to external APIs.
- Added 2026-12-26 (user approval): lists of class names and the captions that go with them are written by the local model Qwen3.5-35B-A3B (Apache-2.0).
- Added 2026-12-27 (user approval): questions and short answers about figures of open-access articles (CC0 or CC BY) are written by the local model Qwen3.5-35B-A3B from the picture and its original caption.

## 7. No metric or evaluator gaming
- **Detection:** boxes ≤ the true instance count, capped at K=10, sorted by area. Never output extra boxes to exploit max-IoU scoring.
- **Labels:** exactly one label for every row: ungrounded, box-grounded and mask-grounded. The organizers confirmed on 2026-12-04 that a mask-grounded item is judged as a single label per item (`docs/office_hours_log.md`), so a mask-grounded row outlines one class and answers that class's registry target label, as a box-grounded row does. The RL reward accepts only that label or a documented synonym (a list or a hedge scores 0), and our scorers never count a list of labels as an exact match (such an answer goes to the judge). MSV mask items whose reference is a label set are kept out of selection (`eval.msv`). Shards rendered before the reply (v9, v9.1) hold label-set mask rows until they are re-rendered, and the reward refuses RL prompt files built from them.
- **RL rewards are deterministic** (native label or documented synonym, IoU, per-field match). No LLM judge sits inside the RL loop.
- **Grader-directed strings** (`[RESULT]`, `TRUE ANSWER`, `label set`, `judge`, `Rationale:` at line start) in any output score zero in RL and fail release gates.

## 8. Packaging honesty
- The chat template stays byte-identical to the base's, except the `enable_thinking` default. No injected system prompt.
- `generation_config.json` contains only eos/pad/bos.
- For Track 2, send the organizers every packaging deviation from the declared base, and ask them to run Acc_base symmetrically.
- Added 2026-12-26 (user approval): a model that lists candidate classes in its think block ships with the base model's unchanged chat template (thinking on).

## 9. Organizer code and credentials
- Never run organizer scripts; reimplement them. The public `MMBU-vlm-eval` eval scripts contain a hardcoded HF token: never copy or use it.
- Always set our own `HF_TOKEN` explicitly. The pre-commit hook scans for secrets.

## 10. Release hygiene and Rule 14
- Test in private repos. Make repos public only when required, with ≥48 h of buffer.
- Designate repo + commit SHA, then push nothing more.
- Added 2026-12-26 (user approval): in the round of docs/addendum_round_until_dec31_2026-12-26.md one better model per track may follow the designated commit as a new commit until 2026-12-30, 22:00 CET; the form then names the new commit.
- Model cards contain only base, parameter counts, license and data disclosure until results are released.
- Never share dev-set analysis or non-public information with other teams.
