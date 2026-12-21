# Addendum: new training data in the final packages (data version v9.6a; candidates N3 and N2)

**Status.** Approved by the user on 2026-12-21 at 14:58 CET ('Start the plan'), following the user's decision that new
training datasets go into the submitted models ('[new data too]', 2026-12-20 21:13 CET).

**Source.** Sections 3 to 6 below are sections 3 to 6 of the final plan, copied byte for byte: plan_final.md (sha256
2fcfc5e4408b5511322cd044725b3ed5fdd04817d392d08044a54977b1fd7b77, 164,576 bytes, last changed 2026-12-21 14:30 CET, before the approval). The rule sections 5 and 6 have
sha256 73e012fc2695cb23045aa892e4cdcbe496a62e44e67b9a101f6ae21f62344294 (41,682 bytes, from "## 5. Pre-registered decision rules" up to, not including, the plan's
"## 7. Decisions for you"; the stage-1 pins hold this value). The plan, its three designs, three verdicts, three red-team
reviews, notes and audit trail are kept at /home/prachh/work/mmbu/scratch/v96_prep/plan_record/ (design/, understand/,
litupdate/, overhaul/research/); the scratchpad paths named below resolve there.

**The user's decisions** (the approval answered the review sheet, which gave the recommendation for each; NU numbers as
in the plan's section 7).
- NU1 yes: NA-1 to NA-15 as written below.
- NU2 yes: compliance texts C-1 and C-3, verbatim in docs/compliance.md §4 and §5 (this commit).
- NU3 yes: NA-10's no-split clause (our own 8% holdout, tier 3).
- NU4 yes: compliance text C-2, verbatim in docs/compliance.md §2 (this commit).
- NU7 no: GPUs 3-6 stay the user's from G5's _d5 export (about Mon 20:00); N3 uses GPUs 0, 1, 2 and 7.
- NU8: heal seed 2 is skipped. NU9: W2 (a WiSE of rc5) is not built.
- NU11: the NA-9 disclosure templates are approved with NU1.
- NU13: web-tool and non-default-user-agent reads of Zenodo record pages are not acceptable; no fact from them is used.
- NU15: the dev guard's margin stays -0.5 base (0 when the probe is blind), with rc5 - 1.52 as the floor.
- NU16: (a) the ISIC 2016 official test images inside isic2019 (353 ids) and isic2018_task1_2 (339 ids) are accepted for
  this window and disclosed in Texts A/B.
- NU17: the two BBBC041 archive fragments (critic_work/bbbc041_cd.bin, bbbc041_tail.bin) were deleted on 2026-12-21 at
  15:02 CET, before this commit.
- Open: NU5 (stamp windows; until the user names them, Mon 20:00-23:00 and Tue 15:00-22:00 are assumed), NU6 (the
  user's two stamp commands), NU10 (the HF storage plan, by Wed 23 08:00) and NU14 (designation, public repos and the
  forms stay the user's).

**Short names and tags.**
- Plans and verdicts (in .../scratchpad/newdata/design/): F = plan_fast.md, B = plan_balanced.md, C = plan_coverage.md;
  JV = judge_value.md, JR = judge_rules.md, JE = judge_execution.md; RT-R = rt_rules.md, RT-E = rt_execution.md, RT-S =
  rt_stats.md. "F l.309" = line 309 of F.
- NOTES = /home/prachh/work/tmp/claude-1004/s/144304640479/scratchpad/newdata/understand/ (rules.md, pipeline.md,
  gaps.md, schedule.md, cand_*.md, critic_run1.md, critic.md). LIT = .../scratchpad/litupdate/.
- PLAN = docs/overhaul_plan_2026-12-19.md; MOE = docs/overhaul_addendum_moe_2026-12-20.md; BASES =
  docs/overhaul_addendum_bases_2026-12-20.md; PINS95 = tools/v95/PINS.txt. Repo paths are relative to
  /home/prachh/v/mmbu (branch registry-v1, HEAD 697a19e, unchanged at 11:34).
- Decisions for the user are named NU1-NU17 ("new-data U"), so that they cannot be confused with MOE's U1-U5 or
  PLAN's D1-D8.
- "X is due" means: X's record (ADOPTED, NOT_ADOPTED or ABANDONED) does not exist yet, and K4's latest time (Wed 23
  18:00; moe-route PINS K4_FLOOR) has not passed.
- [M] measured by me today; [C] computed; [J] judgment; [E] estimate that the planner's dry run replaces.
- "pts" = percentage points on an item-accuracy scale; "T" = Pass-1 T on the proxy; "base" = 0.8 T + 0.2 C on dev.


---------------------------------------------------------------------------------------------------------------------

## 3. Datasets

### 3.1 Eligibility (every entry must pass all of these)

- **E1. Licence.**
  - Tier A or B, read on a primary page.
  - One rule for every figshare item whose API licence field is null (UAAL, Kromp, BM-BronchoLC, ROP): the ledger
    notes quote the DataCite rightsList and the paper's data-availability statement (critic_run1.md:133, C14).
    figshare landing pages answered 403 to the server (RT-R l.43, §4), so no landing-page check is required.
  - No chain-of-title doubt (the HBFMID rule, docs/license_ledger.csv:212).
- **E2. Date.** First public before 2026-06-04 for training. Later sets serve only as probes (docs/msv_ood_candidates.md:1-5).
- **E3. Exclusions.** Not denylisted and not GMAI-heavy. No shared source or label space with the 12 proxy entries of
  unseen_v92 (pipeline.md:343-347), with M1 or with ood_v3.
- **E4. Splits** as NA-10 (section 6.2). Official validation and test material is never extracted, opened or trained
  on. Where it shares an archive with training material, only the training members are range-fetched where the host
  allows it; otherwise the archive is fetched whole, extracted with an include list built from the training split's
  own file, and deleted after extraction. Separate evaluation files are never fetched.
- **E5. Access.** Fetched by the server through the guarded downloader, on the entry's allowlisted host. No zenodo.org
  and no user download. No login, with one named exception: the alternate SEE-AI uses the team Kaggle token through
  data_engine.fetchers (precedent rules.md:147; the token is never printed).
- **E6. No structural change.**
  - The pinned taxonomy fits unchanged (`null` plus a submodality_note is allowed, data_engine/registry/validate.py:110-114).
  - No new reference set (C-1 covers the two ISIC-hosted sets).
  - No render-code change (v9/build_v9.py:77-80).
- **E7. Generic label vocabularies.**
  - Take the coarser native label level where a release offers several (DERM12345 main classes, not the 40
    subclasses: F l.116, l.126-129; JV graft 3).
  - Merge left/right pairs where side depends on image orientation (UAAL, cand_endoscopy.md:183-184).
- **E8. Adapter.** A generic adapter (coco, csv_table, imagefolder, image_mask) or a thin wrapper, at most about 6
  agent-hours (pipeline.md:156-165). A counting-capable adapter carries a unit test that its `count` answers the
  question the renderer will ask (count_answers_question, data_engine/msv/build_counting.py:155-169).
- **E9. Mixture.** mixture_v9.yaml changes only by appending one `<id>: <scale>` line per new entry under
  dataset_scale (v9/EXTENSION_PROCEDURE.txt step 2; "a new line for a new id changes no existing shard's build key").
  Every other byte is unchanged, checked by a diff against the saved pre-round copy (sha256 85a6f0c733e3...: quotas
  300/200/200/200/50, counting_max_frac 0.02, metadata_frac 0.15, max_repeats 3; critic.md:61-63). dataset_scale is
  the only per-entry lever (build_shards.py:174: a multiplier on the per-class quotas).

### 3.2 Tier 1: official training split, tier A (F's core list, F l.113-118)

| # | Dataset (entries) | URL and files | Licence → tier | Access (who) | Split used | Modality / tasks | Rows [E] (cap) | Intake, agent-h |
|---|---|---|---|---|---|---|---|---|
| 1 | **UAAL Upper Airway Anatomical Landmark, clinical subset** (1) | https://doi.org/10.6084/m9.figshare.26342779 (v4): coco_ins_clinical.zip, 3,240,235,117 B, which holds train2017/ and val2017/. Only train2017/ and its annotation file are range-fetched (else whole, include list, deleted). coco_ins_phantom.zip is never fetched. **Earlier version** v1 (2024-07-21; 3,825 images, 10,340 annotations): its training annotation file is a download ref, compared after the stamp (NA-10) | CC BY 4.0 (DataCite rightsList; figshare API field null) → A | figshare direct; intake agent after the stamp | Official video-level split: train2017 only (2,683 images, 7,035 labels in v4). val2017 (1,131) is never extracted. Current training ids that were not v1 training ids go on training_exclude | Endoscopy, white-light nasopharyngolaryngoscopy; box- and mask-grounded classification, detection. 8 COCO categories → 6 classes: left/right nostril → "nostril", left/right vocal fold → "vocal fold" | ≈ 3.5k (3.5k) | 2-3 (generic coco + label map) + the v1 comparison |
| 2 | **DERM12345** (1) | https://doi.org/10.7910/DVN/DAXZ7P (Dataverse v2.1 = v2.0): train part 1 (2,546,603,585 B), part 2 (2,651,572,884 B), metadata_train.tab. The test zip and metadata_test.tab are never fetched. **Earlier version** v1.0 (2024-09-22; every file changed size and checksum in v2.0, RT-R M1): v1.0's metadata_train.tab is a download ref, compared after the stamp | CC BY 4.0 (Dataverse API; paper) → A | Dataverse direct; agent | Official patient-level train (9,860). Test (2,485) never fetched. Current training ids that were not v1.0 training ids go on training_exclude | Optical, dermoscopy; ungrounded classification + Pass-2 metadata. Main-class column (15 classes), not the 40 subclasses; if the registrar finds the main classes to be nevus subtypes, the super-class column is used | ≈ 0.8k (dermoscopy cap: with MILK10k ≤ 1,364; scale about 0.15) | 2-3 (csv_table, tab delimiter; group = Patient ID) + the v1.0 comparison |
| 3 | **GastroHUN** (1) | https://doi.org/10.6084/m9.figshare.27308133 (one version): "Labeled Images.zip" 2,820,524,449 B (all patients' images), metadata.zip, official_splits.zip. Only the Train rows' images are range-fetched (else whole, include list from the Train rows, deleted). The ~100 GB of sequences and videos are never fetched | CC BY 4.0 (DataCite; figshare "CC BY") → A | figshare direct; agent | Official patient-level split (image_classification.csv set_type; patients 270/58/59): Train rows only; Validation and Testing rows are skipped before any image read. Images outside the split file are not used | Endoscopy, gastroscopy; ungrounded classification over 22 photo-documentation stations (consensus label; NA dropped), named from the paper's protocol with provenance | ≈ 1.9k (scale 0.25) | 4-5 |
| 4 | **Human blastocyst dataset, Kromp et al. 2023** (1-3: Gardner expansion, ICM, TE) | https://doi.org/10.6084/m9.figshare.20123153 (v3): Blastocyst_Dataset.zip, 624,187,378 B. **Earlier version** v1 (2022-06-26): Blastocyst_dataset.zip, 624,341,289 B, with the same two-split design; its training CSV is range-read after the stamp and compared | CC BY 4.0 (DataCite rightsList, created 2022-06-26; figshare field null) → A | figshare. After the stamp the guarded downloader reads the archive's central directory and the training CSV, then range-fetches only the images that CSV lists (no pre-stamp read: NA-11); agent | Official silver-standard training set only. The gold-standard test CSV and its images are never extracted, opened or trained on: the range fetch skips them, or, if the host refuses ranges, the include list leaves them out and the archive is deleted (E4). Current training ids that were not v1 training ids go on training_exclude | Light microscopy (embryology); ungrounded classification. Contrast method set from the paper | ≤ 3k over its entries | 3-5 (csv + include list) + the v1 comparison |

**Why each should help** (our own mix and public facts only):
- **UAAL.**
  - The registry has no nasopharyngoscopy or upper-airway landmark entry [F: registry grep].
  - Tier-A endoscopy is thin: 26,731 of 137,651 endoscopy rows (gaps.md:524).
  - It adds generic anatomical names with grounding.
  - The renderer never flips images whose labels carry laterality (data_engine/render.py:10-15). The merge removes a
    side convention that depends on scope orientation (cand_endoscopy.md:183-184).
- **DERM12345.** It fills the thinnest tier-A cell we can fill fast: tier-A dermoscopy is 3,307 of 13,644 rows
  (gaps.md:316). Histopathology-confirmed labels from a new centre, with an official patient split.
- **GastroHUN.**
  - Gastroscopy exists only inside other endoscopy entries (cand_endoscopy.md:276-294).
  - It adds the anatomy of a standard screening protocol, labelled by four experts with a consensus.
- **Blastocyst.** No human-embryo grading entry exists. Gardner grading is the standard clinical vocabulary, labelled by
  embryologists.

### 3.3 Tier 2: official training split (F's stretch list plus MILK10k)

| # | Dataset | URL and files | Licence → tier | Access | Split used | Modality / tasks | Rows [E] | Intake |
|---|---|---|---|---|---|---|---|---|
| 5 | **BBBC041**, P. vivax thin smears (1) | https://bbbc.broadinstitute.org/BBBC041; https://data.broadinstitute.org/bbbc/BBBC041/malaria.zip (one 2018 archive). Its size, range support and split were seen in a pre-stamp read of the archive (disclosed in section 12); they are re-established after the stamp, through the guarded downloader, before any use | CC BY-NC-SA 3.0 (Broad page) → B, an approved licence class (three NC-SA 3.0 rows; critic_run1.md:153) | Broad direct; agent | Include list from malaria/training.json; test.json is never opened (docs/dataset_spec.md:50, :53); test images share the image folder, so only training members are range-fetched or extracted | Light microscopy, Giemsa smears; box-grounded classification, detection, counting under the 2% cap; "difficult" boxes dropped | ≈ 2.8k | 3-4, plus an independent numeric QA (tier B: no image viewing, compliance.md:201) |
| 6 | **Arvaniti prostate TMA Gleason** (1) | https://doi.org/10.7910/DVN/OCYCMP (Harvard Dataverse 1.0, one version; 5 TMAs, 15 files, 2,575,047,192 B). Only the training TMAs' image archives and Gleason_masks_train.tar.gz (15,967,776 B) are fetched, about 1.5 GB [E]. The ZT76 and ZT80 archives and the two test-pathologist mask archives are never fetched | CC0 1.0 (Dataverse API; cand_microscopy.md:447-450) → A | Dataverse direct; agent | Official partition by TMA: training TMAs only. The roles (training ZT111, ZT199, ZT204; validation ZT76; test ZT80) are taken from Arvaniti et al. 2018 [J, not yet checked]. **READY requires** the roles quoted from the paper's text, and, if Gleason_masks_train.tar.gz holds ZT76 masks, their exclusion at extraction (a tar.gz cannot be range-fetched by member) | Pathology H&E; mask-grounded and core classification: benign, Gleason pattern 3/4/5. Mask value 4 (unlabelled) is ignored | ≈ 2.3k | 4-6. READY only if core tiling stays inside the adapter (no render-code change) |
| 7 | **MILK10k** (1) | https://challenge.isic-archive.com/data/ (doi:10.34970/648456); isic-archive.s3.amazonaws.com/challenges/milk10k/: MILK10k_Training_Input.zip (314 MB) and the training GroundTruth, Metadata and Supplement CSVs. Test files are never fetched | CC BY-NC 4.0 (DataCite; ISIC facet "CC-BY-NC" on all 10,480 images) → B | ISIC S3 direct, no account; agent | Official training set; holdout grouped by lesion_id | Optical, dermoscopy + clinical close-up; ungrounded classification, 11 classes, full names from the challenge documents | ≈ 0.5k (dermoscopy cap shared with DERM12345; scale about 0.15) | 2-3, plus numeric QA |

**Why:**
- **BBBC041.** Plasmodium life stages with every cell boxed, from an official training list. The BBBC family appears in
  Micro-Bench's sources; that is family context, not source evidence (critic_run1.md:244-245).
- **Arvaniti.** Gleason patterns are a standard pathology vocabulary, from an official TMA-level partition, under CC0.
- **MILK10k.**
  - It pairs a clinical close-up with each dermoscopic image; clinical close-up skin photography has one entry today
    (PAD-UFES-20, cand_optical.md:179-211).
  - 96% of its images are histopathology-confirmed.
  - It is NC, so it can only help on hidden items (rules.md:186).

### 3.4 Tier 3: releases with no official split (our own 8% holdout; tier A), alternates, licence sweep

Tier 3 joins only with NU3 = yes (NA-10's no-split clause). "No official split" must be a checked fact: the registrar
reads the paper before registration, and the release's README, datasheet and metadata files are download refs read
after the stamp, before READY. Earlier releases of the same data are checked the same way. If any partition exists in
any version, only its training part is trained and NA-10's earlier-version rule applies; if the documents cannot be
read in one attempt, the entry is not READY.

| # | Dataset | URL and files | Licence → tier | Access | Holdout | Modality / tasks | Rows [E] | Intake |
|---|---|---|---|---|---|---|---|---|
| 8 | **BM-BronchoLC** (2: landmarks, lesions) | https://doi.org/10.6084/m9.figshare.24243670 (v3): Lung_cancer.zip 304.8 MB, Non_lung_cancer.zip 260.0 MB. Earlier figshare versions are checked for a split as above | CC BY 4.0 (DataCite rightsList + the paper's data statement) → A | figshare direct; agent | The paper's split was never published; disclosed as such (as compliance.md:134-136). Holdout by patient (paths <patient_id>/<video_id>/<image_id>.png) | Endoscopy, flexible bronchoscopy; mask- and box-grounded classification, detection; 11 landmark and 7 lesion classes | ≤ 3.5k over both | 4-5 (JSON → masks; the authors ship annots_to_mask.py) |
| 9 | **ROP fundus** (1) | https://doi.org/10.6084/m9.figshare.25514449 (v1 2024-04-01, v2 2026-06-01): "ROP dataset.zip" 203 MB, "zip information.xlsx" (read after the stamp) | CC BY 4.0 (DataCite rightsList for v1, v2 and the concept DOI + the paper's data statement; E1) → A | figshare direct; agent | No split stated on the record (cand_optical.md:340); verified as above. By infant if the xlsx gives ids, else by image cluster | Optical, fundus; ungrounded classification: normal, stage 1/2/3 ROP, laser scars | ≈ 0.4k (fundus cap shared with UWF; scale about 0.25) | 2-3 (pipeline.md:158-161) |
| 10 | **Ultra-widefield intraocular tumours** (1) | https://doi.org/10.6084/m9.figshare.27986258: one RAR, 1.97 GB (libarchive, download.py:128-160) | CC BY 4.0 (figshare "CC BY"; DataCite) → A | figshare direct; agent | No split stated on the record (cand_optical.md:274); verified as above. By image cluster | Optical, ultra-widefield fundus; 6 classes (normal, choroidal haemangioma, retinal capillary haemangioma, choroidal osteoma, retinoblastoma, uveal melanoma) | ≈ 0.5k (fundus cap; scale about 0.25) | 2-3 |
| 11 | **Fluorescent Neuronal Cells v2** (1) | https://amsacta.unibo.it/id/eprint/7347/: green.zip, red.zip, yellow.zip (about 2.9 GB) and annotations.zip (3 MB); README.md, datasheet.md, metadata_v2.xlsx and data_stats.zip are download refs read after the stamp. raw_data.zip is skipped. AMS Acta has no registry host precedent: its redirect hosts are taken from the record's file URLs, and an unexpected host means a re-stamp | CC BY 4.0 (AMS Acta page) → A | AMS Acta direct (reachable, cand_microscopy.md:270-287); agent | Split status not stated on the record ([N], cand_microscopy.md:280): verified from the paper and the four documents. FNC v1 (CC BY-SA 4.0, cand_microscopy.md:281) is an earlier release whose images may re-appear in v2: if v1 or v2 defines a partition, only training images are used and v1's test images are excluded. Otherwise by image cluster; only the 750 annotated images | Fluorescence microscopy; mask- and box-grounded classification, detection, counting from exhaustive masks; marker names from the paper | ≈ 1.0k | 3-4 + the split check |

**Why:**
- **BM-BronchoLC.** Bronchoscopy has no entry. Airway landmark names are generic anatomy, and it has real patient ids.
- **ROP.** No retinopathy-of-prematurity entry exists; ROP staging is the standard vocabulary.
- **UWF tumours.** Ultra-widefield fundus has one entry with 297 rows (cand_optical.md:277). Ocular-oncology classes
  are absent, and their names are generic.
- **FNC v2.**
  - Fluorescence is our smallest perception modality (25,850 rows, 2.7%; PLAN l.449).
  - Its annotated images are labelled exhaustively (cand_microscopy.md:270-287), so its counting rows come from
    complete annotation. Like every new counting row, they are checked in round step (2b) (section 8.1).

**Alternates.** They are registered only if tiers 1-2 are audited by Mon 19:00 (or approval + 4 h) and an agent slot is
free, and they join only if READY. In order:
1. **LungHist700.** https://doi.org/10.6084/m9.figshare.25459174, CC BY 4.0 (DataCite), 0.67 GB RAR.
   - 691 images of 45 patients; 7 differentiation classes; 2-3 h.
   - Patient grouping comes from the file names, else image clusters.
2. **SEE-AI.** kaggle.com/datasets/capsuleyolo/kyucapsule, CC BY 4.0 (Kaggle record and the paper's data statement),
   1.24 GB, through the team Kaggle token (E5's named exception).
   - 12 small-bowel lesion classes with YOLO boxes; image-cluster holdout (no video ids); 3-4 h.
   - Ranked only as a second capsule source; its counting rationale is not used.
3. **APCData.** https://doi.org/10.17632/ytd568rh3p.1, CC BY 4.0 (DataCite), 232 MB.
   - 425 Pap fields from a new centre; 6 Bethesda classes with boxes; grouped by field; 2-3 h.
4. **Survivors of the GMAI-lineage licence sweep** (below).

**GMAI-lineage licence sweep** (C l.332-334; critic_run1.md:251-266; JV graft 2):
- **Who and when.** One agent, time-boxed to 2 hours, only if tiers 1-2 are audited by Mon 19:00 (or approval + 4 h).
  Metadata only.
- **Scope.** The untrained GMAI-MMBench Table 4 sources in the optical, endoscopy and microscopy cells, as listed at
  critic.md §5.3. Only the paper's source list and the sources' own licence pages are read (section 2).
- **Survival test.** A source must pass E1-E9 and must not be GMAI-heavy.
  - A clear-licence GMAI source has a prior P(source) of 0.35-0.4, against 0.08-0.15 for a set without lineage
    (gaps.md:328-333).
  - The critic expects most to fail on their terms (critic.md §5.3).
- **Survivors** become alternates. They are stamped only if they are registered, audited and merged when the second
  batch closes.

### 3.5 Interference probe ood_v3 (evaluation only, role msv_ood, never trained)

| # | Set | URL | Licence; first public | Contents | Items [E] |
|---|---|---|---|---|---|
| P1 | **GIED** (GI endoscopy, Dhaka) | https://doi.org/10.6084/m9.figshare.33139934 (1.51 GB) | CC BY 4.0 (DataCite); created 2026-08-02 (msv_ood_candidates.md:56) | 7,499 images, 6 classes; near-duplicate frames | up to 240: up to 40 per class, **one item per near-duplicate cluster** |
| P2 | **ASOCT-MSDC** (anterior-segment OCT) | https://doi.org/10.6084/m9.figshare.31550530 (0.34 GB) | CC BY 4.0 (DataCite); published 2026-06-21 (msv_ood_candidates.md:59) | 1,106 images of 627 people; 4 disease classes plus masks | up to 320: **one item per person** |

- **Why a probe.**
  - Our own sets are blind to SPIDER-type harm on uncovered sources of a changed cell: MSV-ID histopathology rose
    while dev pathology fell (gaps.md:89-95).
  - The proxy has no endoscopy or light-microscopy item and only 72 optical items (gaps.md:176-183), and E3 bars label
    overlap with it, so NB3 sees only global drift.
  - These two sets cannot be MMBU sources (first public after June), so withholding them costs no coverage
    (JR graft 9).
- **Priority.** Registered and stamped with tier 1 (stamp slot 1) and built as soon as v9.6a's training index exists.
  It is dropped only with the wave (RT-S M4).
- **Not covered.** Light microscopy, dermoscopy and fundus have no probe: every post-June light-microscopy set is on
  Zenodo (C l.341). This residual risk is named in section 10 (R9). The MSV-ID slice guard NS (section 5.2) covers
  only label-convention harm on covered sources.
- **Ledger.** Both get ledger rows that say "evaluation only". They can never be trained, now or later.
- **Build.**
  - The MSV builder in "ood" mode, as msv/ood_v2 was built, with the one-item-per-cluster and one-item-per-person rules
    above (so items are close to independent; design effect about 1).
  - Hash-deduplicated against the 19 reference sets and against v9.6a's training index.
  - Its pin (OOD_V3) is filled once, with the set's sha256 or ABSENT, and checked before the first N export is scored
    (section 5.6).
- **Bars** (section 5.2, NI): one bar per set, candidate ≥ comparator − 5.0 pts, each applying only if the comparator
  scores at least 0.05 on that set. With one item per cluster or person [C, calc/rt_fix_calc.py]:
  - false veto at a true difference of 0: 2.3% for N3, 6.2% for N2 (either set);
  - catch of an endoscopy-only harm of −5 pts: 0.50 (N3) and 0.51 (N2); of −8 pts: 0.90 and 0.86.
  - The pooled −3.0 bar of the first version caught these 0.30-0.35 and 0.58-0.60 of the time, with a higher false
    veto (3.1% and 8.9%; 8.4% and 13% at a design effect of 2).
- **When it is blind.** If ood_v3 is ABSENT, or neither set's bar applies (both below the floor), the candidate's dev
  guard NB6 tightens to a zero margin (X8 (a)'s form, MOE l.314), and its record states that the decision was blind in
  endoscopy and anterior-segment OCT. If only one set's bar applies, the record names the blind cell.

### 3.6 Not in this wave (one line each)

| Candidate(s) | Reason (no dev statistic) |
|---|---|
| Kather 2016 | 0 trainable rows under the whole-group dedup. No dedup-rule change in this window: C's R4 is struck (compliance.md:143; critic_run1.md:41-48; JR W-C1) |
| CAS-Colon, MIDOG++, FAR-POLYP-SEG, LIMUC | Fold-only releases or CV pools. Rulings (1) and (2) of 2026-12-01 are not extended (NA-10). The last two are also on Zenodo |
| MLL23, MMAC, ocular toxoplasmosis, CellFMCount, IGNITE, HER2-IHC-40x, ADEL, HER2match, INS malaria, AlphaDent, Cholec80-Boxes | Zenodo answers the server 403, so each needs a user download (critic.md:339). MMAC's facts came from a non-standard Zenodo read. Cholec80-Boxes comes from Cholec80 evaluation videos. Dental sets have no taxonomy domain |
| CytoAL; PolypDB, SCIN, SIPaKMeD, Patherea | Chain of title; tier or licence rulings needed |
| ROBUST-MIS, PitVis-2023, CAD-SEL, gynsurg_actions | Synapse login; 42.8 GB of video; 11.4 GB with an unknown label format; a new adapter mode with 73.6 GB of video and no fold ids |
| SUN ×4, 5K+ CT (tier C, approved) | Not in this wave. They are blocked on the data owners (critic_run1.md:61-71); placing their files would be a user download (memory mmbu-hf-mirror-manual-drops), they are tier C (numeric QA only), and SUN would need its own split decision |
| Eye Disease (Bangladesh), SUSTech-SYSU, OIMHS, Giardia, vocalfolds, Chula RBC-12, CISH, BBBC042, CEM-MitoLab, radiology Kaggle/Mendeley sets | Lower priority: no group key, only two patients, an unverified host, or a cell outside this wave. After the challenge |
| Spine endoscopic atlas; lumbar-spine MRI sets; osteosarcoma, EMPIAR-11759, RxRx1 | Share ExoDisc's (proxy) label space; share the proxy's Firat source; are proxy sources |
| Sets first public after 2026-06-04 | MSV-OOD reserve: probes only |
| General-domain, medical-VQA, replay data | PLAN l.205-207, unchanged |

### 3.7 Sizing and its reasons

- **Per entry.** dataset_scale = the smaller of two values (READY item 9):
  - the v8-rule scale (0.25 for model-generated masks or molecular labels; 0.5 for a label predicted by a shortcut or
    cohort assignment; else 1.0; EXTENSION_PROCEDURE.txt step 2);
  - the size scale: the largest of 1.0, 0.5, 0.25, 0.15 and 0.1 that keeps the entry's planned rows (Pass 1 plus
    metadata, from the planner's dry run) at or under 3,500, and inside the submodality and cell caps below.
  - Why ≤ 3,500: below gaps.md's ~5k (gaps.md:512-513), so no new source dominates its cell; entries of this size are
    learned to 0.8-1.0 (MSV-new, gaps.md:164-169).
- **Per submodality that already has v9.4 rows** (RT-S M5). New rows may add at most 10% of that submodality's v9.4
  rows (as mix_out.json counts them, gaps.md:316):
  - dermoscopy: DERM12345 + MILK10k ≤ 1,364 new rows (of 13,644);
  - fundus, ultra-widefield included: ROP + UWF ≤ 1,802 new rows (of 18,023);
  - the two entries of a pair get the same scale, the largest of the list above at which both fit; if they do not fit
    at 0.1, the lower-priority entry leaves;
  - any other existing submodality that a dry run shows above 10% is handled the same way.
  - Why: labels compete inside submodalities. At the modality level the optical cell grows only a few percent, but
    the first version's blocks would have grown dermoscopy by about 26% and fundus by about 21% (the UWF cell alone by
    about 700%), with no instrument that could see the harm (RT-S M5). Value scales with sources, not rows
    (judge_value.md:43), so small blocks keep most of the value.
- **Per cell (modality).** New rows may add at most 10% to a cell's v9.4 rows:
  - optical ≤ 9,500 (of 95,480);
  - endoscopy ≤ 12,000 (8.7% of 137,651);
  - light microscopy ≤ 12,000 (4.8% of 249,481);
  - fluorescence ≤ 2,600 (of 25,850).
  - Above a cap, the cell's largest entry drops one scale step until the cell fits. If every entry is at 0.1, the
    lowest-priority entry leaves.
  - Why: SPIDER, at about 16% of light microscopy, went with the LM and pathology drop. v9.3s, at 3-8% of most
    modalities, did not (gaps.md:505-511).
- **Wave.** At least the minimum of section 3.8, at most 35,000 planned rows.
- **Expected size** [E].
  - All 11 READY: about 20k rows (2.1% of 950,900): endoscopy about 8.9k (+6.5%), light microscopy about 8.1k
    (+3.2%), optical about 2.3k (+2.4%; dermoscopy about 1.3k, fundus about 0.95k), fluorescence about 1.0k (+3.9%).
  - Realistic, about 7 READY: 12-16k (1.3-1.7%). That is below v9.3s (26k, no measured harm) and far below v9.4 (75k,
    7.9%; gaps.md:431-440).
- **Training time.** About +2% rows, so about 8.4-8.6 h per 0.8B run launch to export (8.20 h on v9.4, 8.57 h on
  v9.5) and about 10.2 h per 9B run (9.92-9.99 h) (schedule.md:48-50).
- **Counting.** Counting rows enter only under v9.4's 2%-per-entry cap. The standard v9 build does not check that a
  count answers its question (tasks/build.py:90-95 names the most frequent label; that path made 203 of v9.4's 1,507
  counting rows wrong, pipeline.md:424-426). So every new counting row is checked in round step (2b) with
  count_answers_question against its compact record (the v9.5 D-a checker, progress.md:3227-3245), and every
  counting-capable adapter carries a unit test (E8). A failure is an NA-13 (a) entry STOP.

### 3.8 Intake order, agents, stamp slots, READY rule, cutoffs, minimum wave

- **Agents** (RT-E MF7).
  - At most five new-data agents at once, the prep agent included (registrars, auditors, builders, verifiers). The
    coordinator and the F1, G5/V and X work are outside this cap and come first.
  - One dataset per agent at a time: a registrar, then a builder and an independent verifier.
  - Every worktree lives under /home/prachh/v/mmbu/.claude/worktrees/ (newdata-v96 and one per dataset), because the
    tier-A image-read hook looks up unmerged ledger rows only there (.claude/hooks/mmbu_image_read_guard.sh l.19, l.70;
    mmbu_ledger_tier.py l.35). Before the first stamp, the prep agent confirms that the hook resolves one pending
    tier-A row.
  - Every agent gets the compliance rules and the URL allowlist, never dev access. Tier-B images are never viewed.
    Long steps are detached (nohup setsid) with resume notes.
  - Registrars take exact file URLs from the figshare and Dataverse APIs (public metadata), because terms_hash covers
    source.download and a later URL change clears the stamp (ledger.py:79-84). Registrars do not edit
    data_engine/fetch_config.yaml: each hands its block to the integration worktree, which adds all blocks in one
    commit per batch close (the hotspot, pipeline.md:173-176).
- **Priority.** Tier 1 and the probes, then tier 2, then tier 3; the alternates and the GMAI sweep only if tiers 1-2
  are audited by Mon 19:00 (or approval + 4 h).
- **Two stamp batches** (RT-E MF1). Let A be the approval time.
  - Close 1 at the later of Mon 19:30 and A + 4.5 h: tier 1, the probes and tier 2 that are registered, audited and
    merged on newdata-v96. Stamp slot 1 about 30 min later, inside a window you give (NU5).
  - Close 2 at the later of Mon 22:00 and A + 7 h: tier 3, any alternates and sweep survivors. Stamp slot 2 about 30
    min later, inside a window you give; otherwise at your next window.
  - Each close runs the audit, the merge, `registry.validate`, `qa`, `ledger` (pending rows) and the stamp dry run.
    init.sh is not part of a close (it takes 49-50 min, logs/init_harness_1217b.log); it runs at the first
    post-stamp integration.
  - A close that falls inside an agent outage moves by the outage's length; if that is past Tue 12:00, the batch
    closes when agents return and its stamp falls in your next window (RT-E S1).
  - Downloads run in the newdata-v96 worktree, whose ledger holds the stamps (the download gate reads the ledger of
    its own checkout, ledger.py:32-33), or in a per-dataset worktree after it has merged the stamp commit. A small
    re-stamp batch may follow in your next window for URL fixes (S9 of RT-E).
- **READY** means the ten checks of RUNBOOK94 Appendix A (pipeline.md:222-240), with two items changed, plus nine wave
  checks.
  - Item 9 reads: "the scale is the smaller of the v8-rule scale and the section 3.7 size scale, and is recorded".
  - Item 10 reads: "merged on newdata-v96, with ./init.sh green there in a full integration pass; or, for an entry
    finished after the last full pass, `registry.validate`, `qa`, `adapters.check` and its own tests green and merged
    by the cutoff".
  - (11) the planner's dry-run rows are within section 3.7's caps;
  - (12) no source is shared with unseen_v92, M1 or ood_v3;
  - (13) no render-code change, new reference set or compliance text beyond C-1, C-2 and C-3;
  - (14) DERM12345 and MILK10k only: C-1 approved;
  - (15) the holdout was grouped in one attempt (NA-10);
  - (16) **earlier versions:** where an earlier public version had an official split, its training id list was read
    in one attempt and every current training id not in it is on training_exclude, with the count recorded (NA-10);
  - (17) **cross-dataset test overlap:** for every entry with an official split (UAAL, GastroHUN, Kromp, BBBC041,
    Arvaniti, DERM12345, MILK10k), the registrar's line answers two questions: is the same data released elsewhere,
    and does any trained entry hold this release's validation or test images? A trained entry that holds them makes
    the entry not READY, since this wave adds no reference set; a re-release elsewhere is recorded and checked the
    same way;
  - (18) **no-split entries:** the paper and the release's README, datasheet and metadata files (and those of
    earlier releases) were read and define no partition (NA-10);
  - (19) **counting:** a counting-capable adapter has its count unit test (E8).
  - Arvaniti also needs the TMA roles quoted from the paper and the ZT76 masks excluded at extraction (section 3.3).
- **Integration passes** (RT-E MF8). They are derived from the cutoff: the last full pass (merge, init.sh, the
  planner's dry run) starts at least 2 h before the READY cutoff, and an earlier one about 6 h before (Tue 09:00 and
  13:00 for a 15:00 cutoff). The round's step-8 init.sh is the full check for late entries; a failure confined to one
  entry is an NA-13 (a) drop.
- **READY cutoff** (NA-14).
  - It is max(Tue 22 15:00, stamp slot 1 + 12 h), at the latest Wed 23 05:00 (B l.188-191; JE graft 1).
  - The round's GO commit lists the READY ids.
  - Nothing joins after it, and there is no second v9.6 round (precedent rules.md:490-491).
- **Minimum wave.** At least 3 READY datasets, or 2 with at least 6,000 planned rows (JE graft 5).
  - Below it, at a cutoff earlier than Wed 05:00, the cutoff moves once to Wed 05:00.
  - Below it then, the wave is cancelled at once: no ext7, no stage-2 pins, no N run, no dev look.
  - It is applied again at the freeze: if NA-13 (a) drops leave the wave below the minimum, the wave is cancelled the
    same way (RT-E S3).
  - What a small wave buys: with three sources the data's own value is about 0.05 T (section 9); N3's dev look then
    mainly guards a soup-size change. That look has no other claimant once X is decided, so it is still taken.

---------------------------------------------------------------------------------------------------------------------

## 4. Which models get the new data

### 4.1 Base mix: v9.4, so v9.6a = v9.4 + new

- **v9.4 is the adopted lineage.** F1 (v9.4) was adopted at 06:22.
- **No dev statistic chose the base.** C1 (v9.5) failed only its own-set purpose bar B7 (+0.58 against +5), before any
  dev look (progress.md:3453-3455).
- **The rules stay simple.**
  - "No v9.5 for Track 2" (PLAN l.267) stays untouched.
  - N3's data-harm bars compare its four-run sub-soup with F1, a soup of four v9.4 runs (same seeds, N and recipe), so
    the soup size cannot mask a data effect (NA-5; RT-S M2). The shipped soup is compared with F1 on the remaining bars.
    Reusing F1's seeds gives no pairing: with SEED = DATA_SEED, adding rows changes the data order completely.
  - No soup mixes data versions (PLAN l.586).
- **No new assembler.** v9.6a is exactly the live sft/v9 an ext7 round produces (pipeline.md:292-300). v9.5 + new would
  need new copies of the v9.5 counting driver, assembler and freeze scripts.

### 4.2 A = N3 (Track 3): up to a seven-run 0.8B soup

- **Recipe.** train/sft.sh exactly as for F1 (PLAN l.241-244):
  - learning rates LLM 2e-5, ViT 2e-6, projector 1e-5;
  - cosine with 3% warmup, weight decay 0;
  - packing 16,384; 1 GPU; ZeRO-2; 2 epochs; SEED = DATA_SEED.
- **Seeds and order.** 42, 2, 3, 4 first (F1's seeds; F1 = rc5's three runs plus seed 4, PLAN l.248), then 5, 6, 7.
  - Runs are named sft_t3_08b_v96a, _d2 ... _d7; the shipped soup is soup_t3_08b_n3 and the sub-soup
    soup_t3_08b_n3s4 (the first four runs in seed order 42, 2, 3, 4 that exported); outputs go to eval_v96/.
- **Soups.** Uniform float64 soups (package/soup.py at its pinned hash): the sub-soup, and the shipped soup of every
  run exported at the decision time, at least four. With exactly four runs they are the same soup.
- **Why up to seven, and what it is worth** (C l.486-500; JV graft 1; RT-S M2).
  - Full-SFT 0.8B soups beat their runs' mean every time: 5 of 5 in PLAN l.194, then C1 (+3.52) and F1 (+2.44) on the
    proxy (progress.md:3453-3458).
  - Adding runs to a soup is a different question, and the one measured step went the other way: rc5's 3-run soup →
    F1's 4 runs (the same three plus seed 4) moved the proxy by −0.21 against a 1/N prediction of +0.24 to +0.29,
    MSV-ID P1 by −0.05 and MSV-new by 0.00 (RT-S §1, about one paired SE). The literature does not measure gains
    beyond four in-basin runs (LIT C1_soups.md §5 item 10; "seed soups always help" is listed as unsupported, l.471).
  - So the soup-size part is valued at ≤ +0.05 base central and labelled non-data value (section 9). Runs 5-7 still
    run because the GPUs would otherwise idle (your standing rule), and the shipped soup must pass NB4 (soup validity
    against its own runs) and the dev guard.
  - B4's N-scaled margin keeps a lucky best run from being outvoted unfairly (section 5.2).
- **GPUs** (NA-12; RT-R M5, RT-E MF4, RT-S S5).
  - While X is due, no N3 run starts on GPU 0 or on GPUs 3-6; X's post-K3 steps hold GPU 0 (x_after_k3.sh, DEADLINE Tue
    22:00). If X's record becomes ADOPTED, N3 is never launched.
  - GPUs 3-6 go back to you after G5's _d5 export tonight (your request, progress.md:3540-3545). With your explicit yes
    (NU7) they are taken again after X's record exists, for runs on GPUs 3, 4, 5, 6, each only if its launch + 8.8 h
    (8.57 h measured launch to export plus a 12-minute smoke run, schedule.md:48-52) is at or before Wed 23 17:30. A run
    still on GPUs 3-6 at 17:30 is stopped and resumed once from its last checkpoint on a free GPU of 0, 1, 2 or 7 (one
    GPU, as before), or dropped.
  - Otherwise: GPU 0 once X's record exists and the comparators' scoring there ends, and GPUs 1, 2 and 7 after N2 (one
    of them first serves N2's scoring).
  - Before any N run: the freeze is verified independently, about 1.7 h (the v9.5 precedent, pipeline.md:117-120).
- **Packaging.** As F1's: ASCII trim on the v9.6a corpus, P recount, identity check, vLLM 0.32.0 dry run, card,
  validate --final, a FREEZE record, private upload (D4(i) extended, NA-8).
  - It runs as a detached chain that the gate's final ADOPTED record triggers, from the newdata-v96 checkout, whose
    ledger and regenerated inventory hold the new rows (the card reads the checkout's inventory and ledger). The
    independent check follows when an agent is available (rc6 precedent, progress.md:3505-3530).
  - P stays 729,738,304 unless the trim keeps extra corpus rows (1,024 parameters each; C l.502-503).
  - The multiplier is about 1.2037.

### 4.3 B = N2 (Track 2): one 9B gate/up run

- **Recipe.** rc5's, unchanged (PLAN l.255-257):
  - TRAINABLE=mlp_gate_up (3.22B trainable), LR 1e-5, 2 epochs, ZeRO-3;
  - GPUs 1, 2 and 7: the GPU count is the global batch (3), so it is part of the recipe;
  - seed 42; run sft_t2_9b_v96a_mlp, about 10.2 h. Served non-thinking, as rc5 ships.
- **No soup.** G1 showed that 9B gate/up runs do not average: −6.1 MSV-ID, with the runs' changes only 0.38 aligned
  (progress.md:3395-3419).
- **No recipe change.**
  - The literature puts rc5's low-LR, small-batch, partial-update recipe at the low-forgetting end already (LIT
    C2_forgetting.md §4 item 5).
  - LoRA, replay and other scopes are unsupported before Dec 28 (C2 §4 item 9). A second change would also confound the
    data effect.
- **No WiSE of N2.** V stays "built only from an adopted soup" (PLAN l.264-266).
- **Why a single new run still has a positive expected value, and why most of it is not the data.** rc5's run is the
  lowest of three on the proxy (10.36 against 10.83 and 13.47; mean 11.56, SD 1.68 pts) and also on MSV-ID P1 and P2
  (RT-S §1). With new data the seed-42 trajectory changes, so N2 is a fresh draw that regresses up by about 1.2 pts in
  expectation, on top of the data effect. That seed effect needs no new data (section 9).
- **Packaging.** As rc5's Track-2 package, by the same detached chain as N3's, from the newdata-v96 checkout.

### 4.4 C = an X_P heal on v9.6a: not built

- **K3 fixes X's ingredients first.** K3 is Tue 22 12:00 (MOE l.320); the earliest v9.6a freeze is Tue evening.
- **A separate candidate X' would need:**
  - new MoE gate code and pins;
  - a fourth Track-3 dev look, over the cap;
  - GPUs 3-6 past Wed 23 18:00, or all four of our GPUs for about 8.25 h to a verified export (schedule.md:118).
- **Its purpose bar X3** (+2.0 T, MOE l.309) sits on proxy cells this wave barely touches (C l.219-221).
- **Heals close only part of a pruning gap** (LIT B2_moe_recovery.md §0). X_P stays on v9.4 (MOE l.226-228, unchanged).

### 4.5 G5, V, heal seed 2, W2, fillers

- **G5 and V.** G5 runs under its pinned rules; V follows if G5 is adopted. N2 waits for both records (section 5.1).
- **Heal seed 2: skip (recommended; the coordinator's current stance).**
  - A second heal would become an X_P ingredient automatically ("X_P is the soup of the heals exported by K4", MOE
    l.281-282). The soup bar X6 (MOE l.312) would then apply and could drop X_P, with no fallback
    (progress.md:3501-3502).
  - The literature advises against it (LIT C2_forgetting.md §4 item 1).
  - It would hurt a pre-registered candidate, so the "use all GPUs" rule does not cover it (memory
    feedback-use-all-gpus).
  - Its last start that still exports by K3 is about Tue 02:00.
- **W2 (a WiSE of rc5's single run toward stock): not in this addendum** (JR W-B1; JE §3.2). It would revive V after
  its pre-registered condition ("if no soup is adopted, V is not built", PLAN l.266) closed it.
  - It lies outside your "[new data too]" decision.
  - The literature advises against WiSE of rc5 (LIT C2_forgetting.md §4 item 4).
  - Its prior is about 0.1 (JV l.115, l.260).
  - If you want it anyway after G5's record (NU9), it needs its own one-paragraph amendment and a Track-2 dev look
    within the cap.
- **Fillers.** The coordinator's v9.4 0.8B filler seeds cannot join N3 (no cross-version soup, PLAN l.586).
  - Any filler on a GPU an N run needs must end before the freeze target. For a Tue 22:00 freeze, a 0.8B filler starts
    by about Tue 13:30, a 9B filler by about Tue 11:30 (JE graft 6).
  - The coordinator's queued fillers fit: _d7 (GPU 7) and _d8 (GPU 2) end on Tue morning, and _d9 on GPU 0 starts by Tue
    02:00 so that it ends before K3 (progress.md:3546-3549). No filler runs on GPU 0 after K3 while X is due (NA-12).

---------------------------------------------------------------------------------------------------------------------

## 5. Pre-registered decision rules (fixed in the addendum before any v9.6a statistic exists)

### 5.1 Order, comparators, dev looks

- **Track 3:** C1 (NOT_ADOPTED) → F1 (ADOPTED) → X (decided at K4 under MOE §4, unchanged) → **N3**.
  - No N3 run is launched on GPU 0 or GPUs 3-6 while X is due, and none at all once X's record is ADOPTED.
  - If X's record becomes ADOPTED at any time, N3 is ABANDONED: any running jobs are stopped and none of its
    statistics is read (B l.260-262; JR graft 1; JE graft 4). Dev therefore never chooses between an MoE and a dense
    model ("dev never selects, it only guards", PLAN l.580).
  - Otherwise N3 is decided once, after X's record exists, against **F1**, and also against **rc5** on NB1, NB2, NB5 and
    NB6, so margins cannot add up over steps (PLAN l.333).
- **Track 2:** G1 (NOT_ADOPTED) → G5 (decided at _d5's export) → V (only if G5 is adopted, PLAN l.262-266) → **N2**
  (C NA-3; JE graft 3).
  - N2 is decided once, after G5's record and V's record (or V's NOT BUILT record) exist.
  - **R2** = V if adopted, else G5 if adopted, else rc5. N2 also faces NB1, NB2, NB5 and NB6 against rc5.
- **Dev looks.** At most three looks actually taken per track; no per-track maximum grows (F l.292-295).
  - Track 3: F1 took one, C1 none, X at most one, N3 at most one. C1's unused look is the one N3 may take.
  - Track 2: G1 took none; G5, V and N2 at most one each.
  - For N3 and N2 this supersedes, without editing them, MOE §4's "At most three Track-3 dev looks (C1, F1, X)" (MOE
    l.328) and BASES E2's "order C1 → F1 → X; at most three dev looks" and its Track-2 order (BASES l.447) (NA-3).
  - Each look comes only after the candidate's own-set bars pass, is logged in logs/dev_access.log, and is read only by
    the gate (PLAN l.358-359). Dev only guards.
- **Not retries.** N3 and N2 are new candidates with new data, pre-registered before any v9.6a statistic exists; they
  are not retries of C1, F1, G1, G5, V or X (PLAN l.348; MOE l.327-329).

### 5.2 N3 bars (all paired; computed by the V96 gate)

"Sub-soup" = soup_t3_08b_n3s4 (four runs, seeds 42/2/3/4); "shipped soup" = soup_t3_08b_n3 (every run exported at the
decision, at least four). The data-harm bars (NB1, NB2, NB3, NS, NI) are computed on the sub-soup against F1 (a soup of
four v9.4 runs), so the soup size cannot mask a data harm; NB1-NB3 are also reported for the shipped soup.

| # | Bar | Requirement |
|---|---|---|
| NB1 | MSV-ID (v1cu; 6,702 Pass-1 / 2,586 Pass-2), sub-soup | Pass 1 and Pass 2 each ≥ F1 − 1.0 and ≥ rc5 − 1.0 |
| NB2 | MSV-new (ext5 + ext6; 1,869 Pass-1), sub-soup | ≥ F1 − 2.0 and ≥ rc5 − 2.0 |
| NB3 | Proxy: the unseen_v92 Pass-1 rows unseen by v9.6a (1,930 unless the v9.6a cross-check removes some; removed rows leave both sides), sub-soup | Point estimate ≥ F1 − 1.3 (C1's form, which includes soup-to-soup noise; PLAN l.341). Reported by modality |
| NS | MSV-ID slices of the targeted modalities (optical 943, endoscopy 833, light microscopy 1,217 items; gaps.md:149-157), Pass 1, sub-soup | Each ≥ F1 − 3.0. It catches label-convention conflicts on covered sources (for example new dermoscopy class strings against the ISIC entries), which NB1 dilutes (−3 on 943 items is −0.4 overall). Soups vary little on our own sets (MSV-ID within 0.08, RT-S §1), so its false veto is negligible for soups |
| NB4 | Soup validity (S3', PLAN l.342), shipped soup | On the NB3 rows: N3 ≥ its runs' mean (point estimate ≥ 0 and paired CI lower bound ≥ −1.0), and N3 ≥ its best run − (1.0 + σ̂·(e_N − e_3)), with e_N − e_3 = 0, 0.18, 0.31, 0.42 and 0.50 for N = 3 to 7 (rounded down, as tools/v95/v95_gate.py:175-178 does; [C] 0.1831, 0.3167, 0.4209, 0.5059) and σ̂ the SD of N3's own runs. On MSV-ID: Pass 1 and Pass 2 each ≥ the runs' mean − 1.0. v95_gate's B4 knows only N = 2-5 (E_DELTA, v95_gate.py:178; refusal at :1391-1392), so tools/v96/n_gate.py implements N = 6 and 7 itself, with a unit test, and never patches v95_gate. Note: σ̂ widens when one run is an outlier (v9.5's per-run proxy SD was 1.77, with seed 4 at 1.14) |
| NB5 | Format, shipped soup | MSV-ID Pass-1 parse ≥ 0.997 and Pass-2 parse = 1.000; zero truncated replies and zero grader-directed strings in the MSV-ID, MSV-new and proxy reports; on ext7 and (if pinned) ood_v3, where no comparator has been scored before, truncated replies and grader-directed strings ≤ the comparator's own count on the same set |
| NP | Purpose: new_v9_ext7 (the READY entries' holdouts, built under the MSV lock as ext6 was), shipped soup | Pass 1: N3 − F1 ≥ +10.0 pts, paired item CI lower bound > 0. F1 never saw these sources (expected +40 to +70, gaps.md:596). Per-entry deltas reported |
| NI | Interference probe ood_v3, one bar per set, sub-soup, only if ood_v3 is pinned as a set before the first N3 export is scored | Per set (GIED; ASOCT-MSDC): N3 − F1 ≥ −5.0 pts (point estimate), applying only if F1's accuracy on that set is ≥ 0.05; otherwise that set is reported only. False veto 2.3% at a true difference of 0, catch 0.50 of an endoscopy-only −5 and 0.90 of a −8 [C, section 3.5] |
| NM1 | Counting guard on M1 (counting_m1_v1), only if M1 passes its validity check against v9.6a's images (build_counting verify --images-jsonl); items whose images are in v9.6a's training leave both sides; shipped soup | N3 ≥ F1 − 5.0 pts, about 2 SE (B l.401). False veto about 2-10% (JV l.99). Otherwise reported only |
| NB6 | One dev look, only after all of the above pass; shipped soup | (a) base ≥ F1 − 0.5 and ≥ rc5 − 1.52; (b) base without counting ≥ F1's − 0.5; (c) malformed Pass-1 replies ≤ F1's + 2√(4.4 × F1's), minimum 5 (PLAN l.344). If the probe is blind (ABSENT, or no set's bar applies), the margins of (a) and (b) against F1 are 0 (X8 (a)'s form, MOE l.314), and the record states the blind cells. The margins are NU15 |
| — | Reported only | NB1-NB3 for the shipped soup; M3 per-slice aggregates (MSV-ID classification slice, histopathology); per-entry ext7; per-set ood_v3; per-modality proxy |

### 5.3 N2 bars

| # | Bar | Requirement |
|---|---|---|
| NB1 | MSV-ID | Pass 1 and Pass 2 each ≥ R2 − 1.0 and ≥ rc5 − 1.0 |
| NB2 | MSV-new | ≥ R2 − 2.0 and ≥ rc5 − 2.0 |
| NB3 | Proxy rows unseen by v9.6a, served non-thinking | **Gating for N2 only** (NA-4): point estimate ≥ R2 − 1.5 T and ≥ rc5 − 1.5 T. It is a drift backstop: the proxy is mostly MRI and CT (gaps.md:179-182), which this wave does not touch. Error rates for a fresh draw with no data effect, from three runs (2 degrees of freedom): false veto 8% (normal) to 15% (predictive t); catch of a v9.4-like −1.55 shift 28-31% [C, calc/rt_fix_calc.py; RT-S S1]. The run SD is re-estimated from five runs once G5's runs are recorded (reported only; the bar does not change) |
| NS | MSV-ID slices of the targeted modalities, as N3's, each ≥ R2 − 3.0 | Applies only if its false-veto rate for a single 9B run, computed from the three v9.4 9B runs' slices before the stage-1 pins, is at most 5%; otherwise reported only |
| NB5 | Format | As N3's (Track-2 parse, zero truncations and grader strings on the established sets, ≤ the comparator's count on ext7 and ood_v3) |
| NP | Purpose on ext7 | N2 − R2 ≥ +10.0 pts, CI lower bound > 0 |
| NI | ood_v3, one bar per set, as for N3 | Per set: N2 − R2 ≥ −5.0 pts; applies only if R2's accuracy on that set is ≥ 0.05 and the set is pinned. This is N2's hard bar on unseen sources of the changed cells. False veto 6.2%; catch 0.51 of an endoscopy-only −5, 0.86 of a −8 [C] |
| NB6 | One dev look, after all of the above | (a) base ≥ R2 − 0.5 and ≥ rc5 − 1.52; (b) base without counting ≥ R2's − 0.5; (c) malformed ≤ 5 (PLAN l.344). If the probe is blind, the margins against R2 are 0, and the record says so. The margins are NU15 |
| — | Reported only | M1 (the 9B already counts well, 0.623; PLAN l.267); slices as for N3 |

The NB3 margin of −1.5 is a judgment call (JV l.256-257). At −0.5 the bar would catch a v9.4-like run 47% of the time
but falsely veto a sound N2 19-24% of the time [C]. v9.4's proxy loss also came with dev +0.93 base (gaps.md:440), so
the proxy is an imperfect predictor. The probe is a separate bar and may be ABSENT, so it is not pooled into NB3.

**Why the dev margin is −0.5, not −1.52** (RT-S M1; your decision NU15). B6's −1.52 (PLAN l.344) was sized for C1
and G1, whose expected gains were +0.5 to +1.6 base. N3's and N2's are +0.05 to +0.3. With paired dev noise of about
0.65 base [RT-S M1]:

| Margin | P(adopt) if the true dev difference is +0.27 / 0 / −0.5 / −1.0 | Expected gain of the policy, base [C]: N3 plan prior; N3 data only; N2 (ρ = 1.0 / 0.7) |
|---|---|---|
| −1.52 | 1.00 / 0.99 / 0.94 / 0.79 | 0.277 / 0.274; 0.115 / 0.110; 0.287 / 0.270 |
| **−0.5** | 0.88 / 0.78 / 0.50 / 0.22 | 0.301 / 0.278; 0.170 / 0.142; 0.375 / 0.317 |
| 0 | 0.66 / 0.50 / 0.22 / 0.06 | 0.285 / 0.250; 0.176 / 0.139; 0.383 / 0.311 |

- Model (RT-S §6): hidden gain H ~ N(μ, τ²) with μ 0.27 (N3, plan prior), 0.10 (N3, data only), 0.24 (N2) and τ 0.5
  (N3) or 0.8 (N2); dev difference = dev gain + N(0, 0.65²); ρ = dev-hidden correlation. "Always adopt" gives μ.
- −0.5 is the best or within 0.01 of the best in every case; −1.52 lets a candidate that truly loses 1.0 base pass
  79% of the time. X8 (a) already uses a zero margin (MOE l.314). rc5 − 1.52 stays as the floor.
- Caveat: dev aggregates helped choose the cells (section 2), so the guard is not fully independent of the data
  choice; the bias is small.

### 5.4 Cutoffs and decision times (time-based only; NA-14)

- **READY cutoff:** max(Tue 22 15:00, stamp slot 1 + 12 h), at the latest Wed 23 05:00 (section 3.8). The minimum wave
  is checked at the cutoff and again at the freeze.
- **Hard freeze** (v9.6a frozen and independently verified):
  - by Wed 23 18:00 for N2 and N3;
  - by Thu 24 06:00 for N2 alone;
  - otherwise both are ABANDONED (B l.608-613; JE graft 1).
- **No N training stage starts after Thu 24 08:00.**
- **N3 runs on GPUs 3-6** start only if launch + 8.8 h ≤ Wed 23 17:30; at 17:30 a run still there is stopped and resumed
  once from its last checkpoint on a free GPU of 0, 1, 2 or 7, or dropped (section 4.2).
- **N2** is decided at its export (after scoring), once G5's and V's records exist, by Fri 25 20:00 at the latest. That
  is after V's own latest decision, Fri 25 18:00 (PINS95:74).
- **N3** is decided at the first of: its seventh export, or Thu 24 12:00.
  - It uses every run exported at that moment, at least four.
  - If fewer than four are exported at Thu 12:00, it is decided at its fourth export, by Fri 25 08:00 at the latest.
  - It is never decided before X's record exists.
- **Uploads.** An adopted N is uploaded privately by its detached packaging chain, by Sat 26 12:00 (target), Sun 27
  12:00 at the latest: a 24-hour buffer before Mon 28 12:00 (PLAN l.284; schedule.md:111). A partial package is never
  uploaded.
- **Failed stages:** one resume, with the same seed and GPU count (PLAN l.355).
- **Unparsable judge output:** still counts as wrong after the 192-token retry (PLAN l.356).

### 5.5 What ships if a candidate fails

| Outcome | Track 3 | Track 2 |
|---|---|---|
| N adopted | N3 (F1 = rc6 stays as the uploaded fallback) | N2 (R2 stays as the fallback) |
| N fails or is ABANDONED | F1 (rc6), or X if X was adopted | R2 = V, else G5, else rc5 |
| Wave cancelled | as above | as above |

Nothing already uploaded is touched, and designation stays yours (D8).

### 5.6 Gate code, pins, no early reads (NA-15)

- **Gate code.** tools/v96/n_gate.py on newdata-v96 imports tools/v95/v95_gate.py's statistics helpers as a library and
  never edits or patches it (F l.346-347). It never calls v95_gate's check_pins or its PINS.txt reader (v95_gate
  refuses a tools/v95/PINS.txt that differs from registry-v1's committed file, PINS95:1-3, and registry-v1's copy will
  still change for V); it reads tools/v96/PINS.txt only. The V95 and MoE check-pins always run from their own checkouts
  (the main checkout on registry-v1; moe-route's worktree), never from newdata-v96. The eval harness is EVAL_TREE
  104662d7, unchanged; eval/ is never edited.
- **Records** go to /home/prachh/work/mmbu/eval_v96/gate/{N3,N2}/{prelook,final}.json. Predictions, including the
  comparators' new ext7 and ood_v3 predictions, go to eval_v96/ (as PLAN §6 M2).
- **Comparators' other numbers** come from their existing records.
- **Stage-1 pins**, committed and independently checked **before the round's GO**, at the latest 3 h before the READY
  cutoff (Tue 12:00 in the target case); a late stage 1 delays GO hour for hour (RT-E MF9). Stage 1 holds only what
  pre-registration needs before data exist:
  - the sha256 of the addendum's rule sections (which fix every bar, margin and e_N value above);
  - the 13 code pins and EVAL_TREE 104662d7, at the V95 values (rules.md §6.0);
  - the sha256 of v1cu, new_v9_ext5, new_v9_ext6, unseen_v92 (PROXY_IDS), counting_m1_v1 and v1cu_msd01;
  - v9/msv_xcheck_new_v9_ext6.json (XCHECK ed05f630..., PINS95:151; moe-route PINS:164);
  - the pre-round mixture_v9.yaml (sha256 85a6f0c733e3...);
  - F1's and rc5's record paths, and G5's, V's and X's record paths, to be read when they exist;
  - seeds, GPU counts, recipes and the cutoffs above.
- **Stage-2 pins**, committed and independently checked **after the freeze and before the first N export is scored**:
  - tools/v96/n_gate.py with its tests (including B4 at N = 6 and 7, and NS's slice code), the eval job and the N2/N3
    training and packaging chains (their sha256 and logs, as V95's chain pins);
  - the v9.6a FREEZE_MANIFEST (sha256 and rows), the READY list and the post-round mixture_v9.yaml;
  - new_v9_ext7 and its cross-check;
  - PROXY96, the proxy rows unseen by v9.6a;
  - M1's validity against v9.6a's images;
  - OOD_V3 = TO_FILL at the stage-2 commit; it is filled once, with ood_v3's sha256 or ABSENT, with its own
    independent check, before the first N export is scored. The eval job does not score an N export while OOD_V3 reads
    TO_FILL (RT-E S11).
- **Refusal.** The gate refuses while any pin reads TO_FILL. ABSENT is a filled value. A filled pin never changes.
- **No early reads** (C l.583; JR graft 5). Exported runs may be predicted and judged as they come. Before the
  decision, only the automatic format and truncation checks run; the gate reads the statistics at the decision.

---------------------------------------------------------------------------------------------------------------------

## 6. Amendments (exact wording, for your explicit approval in one message)

### 6.1 Form, place, and what must not change

- **One new document.** All amendments go into **docs/overhaul_addendum_newdata_2026-12-21.md**.
  - Its status line reads: "Approved by the user on 2026-12-21 at <time> CET ('<your approval words>'), following the
    user's decision that new training datasets go into the submitted models ('[new data too]', 2026-12-21 <time>)" (C
    l.628-629; JR graft 6).
  - It edits no approved text and is no gate-quoted section.
  - It is committed on registry-v1 as a docs-only commit right after your approval (D1 scope, PLAN l.497), together
    with C-1, C-2 and C-3 in docs/compliance.md, and newdata-v96 is branched from that commit (NA-7).
- **Must stay byte-identical,** so that neither gate refuses (rules.md §6.0):
  - the plan's quoted sections §4.1-§4.3, §5, §6, §7.2 and §8 (V95 rules sha 517b7b61...);
  - MOE §1.5, §2, §4 and §6 to the end of the file, and BASES §2.3 and §5 (MoE rules sha cac90a02b396);
  - the 13 code pins: train/rewards.py, train/prepare_rl.py, data_engine/registry/taxonomy.yaml,
    data_engine/guard.py, package/soup.py, package/wise.py, package/safetensors_io.py, package/export.py,
    package/param_count.py, train/prepare_data.py, data_engine/registry/ledger.py, envs/train/env.sh and
    envs/train/uv.lock;
  - the MoE code pins on moe-route, and the eval/ tree 104662d7;
  - every pinned MSV, proxy and M1 file (v1cu, ext5, ext6, unseen_v92, counting_m1_v1, v1cu_msd01);
  - **/home/prachh/work/mmbu/v9/msv_xcheck_new_v9_ext6.json**, the one file inside the live v9 folder that both gates
    pin. The ext7 round writes msv_xcheck_new_v9_ext7.json instead (msv_round_v9.sh l.62; JE §1.2);
  - the V94 and V95 data hashes; the anchors line at progress.md l.2815; the files protected by PLAN l.579.
- **Pin checks before every commit.** Before each registry-v1 commit and push, both gates' check-pins and
  `moonshot_gate_v94.py --check-anchors` run and must pass. They run again before the freeze is declared (the lesson of
  the earlier quoted-section change, rules.md §6.0 precedent f2f776c).

### 6.2 The amendments

**NA-1. New datasets in this window.** Changes PLAN §10 l.590 ("We will not ... add new datasets ... in this window"),
§3.5 l.222 and §1 item 4 l.88-89; none of these is quoted by a gate.
> "Amended 2026-12-21 by the user ('[new data too]'): new image datasets may enter training in this window only as this
> addendum sets out. Each has a ledger row stamped by the user, is fetched by the guarded downloader, and is built by
> the v9 extension procedure into the frozen data version v9.6a. Each is trained only into the candidates N3 (Track 3)
> and N2 (Track 2) pre-registered here. General-domain or medical-VQA data, replay data and non-Qwen synthetic text
> stay excluded (§3.4 l.205-207, §10 l.590). Proxy-reserve and evaluation-only sets stay untrained (§3.5 l.223). No soup
> mixes runs of different data versions (§10 l.586). Uploads, stamps, organizer e-mails, designation and publication
> still need the user (§10 l.591)."

**NA-2. Data identity.** PLAN §7.2 l.410-417 and MOE §2.4 l.226-228 are not edited.
> "v9.5, C1, F1, G1, G5, V and X keep their data as approved. X_P stays on v9.4, and no MoE heal is run on v9.6a in this
> window. v9.6a = every row of sft/v94 (950,900 rows, sha256 1245c328...), byte-identical and in order (G-ROWS), plus
> the rows of the entries READY under §3.8 of this addendum. mixture_v9.yaml changes only by appending one '<id>:
> <scale>' line per new entry under dataset_scale; every other byte is unchanged, checked by a diff against the saved
> pre-round copy (sha256 85a6f0c733e3...). Each new entry's scale is the smaller of its v8-rule scale and its §3.7 size
> scale, and is recorded. Every new counting row answers its question (count_answers_question), checked after the
> build. v9.6a holds none of v9.5's counting-extension rows. It is frozen with its own FREEZE_MANIFEST and verified
> independently before any N run starts, and it is used only by N3 and N2."

**NA-3. Candidates, order, dev looks.** Changes PLAN §5 l.348-352 and §10 l.580 (the selection-bias cap). For N3 and N2
only, it supersedes, without editing them, MOE §4's "At most three Track-3 dev looks (C1, F1, X)" (MOE l.328) and BASES
E2's "order C1 → F1 → X; at most three dev looks" and its Track-2 order (BASES l.447). MOE §4's "X is never decided
before R" (l.291) stands.
> "N3 and N2 are new candidates, pre-registered on 2026-12-21 before any v9.6a statistic exists. They are not retries of
> C1, F1, G1, G5, V or X, whose decisions and rules stand unchanged.
> Track 3: C1 → F1 → X → N3. No N3 run starts on GPU 0 or on GPUs 3-6 while X is due, and none at all once X's record
> is ADOPTED. If X's record becomes ADOPTED at any time, N3 is ABANDONED, any running jobs are stopped, and none of its
> statistics is read. Otherwise N3 is decided once, after X's record exists, against F1, and also against rc5 on NB1,
> NB2, NB5 and NB6.
> Track 2: G1 → G5 → V → N2. N2 is decided once, after G5's record and V's record (or V's NOT BUILT record) exist,
> against R2 = V if adopted, else G5 if adopted, else rc5, and also against rc5 on NB1, NB2, NB5 and NB6.
> At most four candidates per track (Track 3: C1, F1, X, N3; Track 2: G1, G5, V, N2). At most three dev looks actually
> taken per track. Track 3: F1 took one and C1 none, so C1's unused look is the one N3 may take. Track 2: G1 took none.
> Each look comes only after the candidate's own-set bars pass, is logged in logs/dev_access.log, and is read only by
> the gate. Dev never selects; it only guards."

**NA-4. Bars, and the Track-2 proxy.** For N2 only, this replaces P-4 (a) (docs/moonshot_chain_plan_2026-12-07.md:205-212)
and PLAN §5 B3's "Track 2: reported only" (l.341).
> "The bars of §5.2-§5.3 of this addendum, with the dev margins chosen by the user in NU15, are the pre-registration of
> N3 and N2. N3's data-harm bars (NB1, NB2, NB3, NS, NI) are computed on its four-run sub-soup against F1. For N2 only,
> the proxy rows unseen by v9.6a are a hard bar: point estimate ≥ R2 − 1.5 T and ≥ rc5 − 1.5 T. B3 stays report-only for
> every other Track-2 candidate. If the probe ood_v3 is blind for a candidate (ABSENT, or no set's bar applies), that
> candidate's dev margins against its comparator are 0."

**NA-5. N3's soup size.** Extends PLAN §4.1 l.246-247 (which describes C1) and B4 l.342.
> "N3 is the uniform float64 soup (package/soup.py at its pinned hash) of every v9.6a run exported at its decision time,
> from seeds 42, 2, 3, 4, 5, 6 and 7 (SEED = DATA_SEED), launched in that order; at least four. Its sub-soup is the
> uniform soup of the first four of these runs in seed order 42, 2, 3, 4 that exported. The sub-soup takes the
> data-harm bars against F1; the shipped soup takes the soup-validity, format, counting and purpose bars and the dev
> look. B4's best-run margin uses e_N − e_3 = 0, 0.18, 0.31, 0.42 and 0.50 for N = 3 to 7, rounded down as
> tools/v95/v95_gate.py does for N ≤ 5; the V96 gate implements N = 6 and 7 itself, with a test."

**NA-6. Stamps and downloads.** Changes PLAN §8 l.521-523 ("Not needed: ... any ledger stamp or download"), which the
V95 gate quotes; not edited.
> "For N3 and N2, the ledger stamps (by the user) and the guarded downloads (by agents, after the stamp) listed in this
> addendum are needed. §8 stays as approved for every other candidate."

**NA-7. Branch, commit scope and merge.** Extends D1 (PLAN l.497) and E11 (BASES l.456).
> "New-data work happens on branch newdata-v96, in the worktree /home/prachh/v/mmbu/.claude/worktrees/newdata-v96,
> branched from registry-v1 at this addendum's commit, with one worktree per dataset for intake, also under
> /home/prachh/v/mmbu/.claude/worktrees/. It may carry: registry YAMLs, pending ledger rows and the user's stamps,
> adapters, data_engine/fetch_config.yaml (edited only in the newdata-v96 worktree), fetch_lists, their tests, the ext7
> round commit, the model-card test pins for v9.6a, the regenerated training-data inventory, and tools/v96/ (round
> notes, gate, PINS, eval job, chains, the ood_v3 builder). It never carries eval/, a change to any file pinned by
> tools/v95/PINS.txt or by moe-route's tools/moe/PINS.txt, or a change to any section either gate quotes.
> On registry-v1 only these are committed: (1) right after the user's approval, a docs-only commit of this addendum and
> the compliance.md texts C-1, C-2 and C-3, checked with tools/check_forbidden.py, both gates' check-pins and
> moonshot_gate_v94.py --check-anchors; (2) status files (progress.md, never the anchors line; feature_list.json;
> session-handoff.md); (3) before the ext7 round, a separate commit that moves data_engine/msv/build_counting.py's
> V94_DATASETS and V94_DROPS to saved, read-only copies of v9/datasets_v9x.txt and v9/drops_v9x.json and compares their
> sha256 with sft/v94/FREEZE_MANIFEST.json inputs_sha256 under the original live-path keys, with
> tests/test_build_counting.py following (D1 scope: data_engine/msv code with tests); (4) in the same commit, the change
> that points tests/test_model_card.py's REAL_V9 at the frozen /home/prachh/work/mmbu/sft/v94/full.meta.jsonl, extending
> D1's scope to that one test file. Commit (3)-(4) runs the full ./init.sh, is merged into newdata-v96 before GO, and is
> applied to moe-route before GO as well, when no MoE agent is editing that worktree, with the MoE gate's check-pins
> passing there; if the worktree is busy or the commit does not apply cleanly, the MoE handoff records instead that
> these two tests go red after the round, next to the 26 tests of tests/test_moe_tools.py that have failed there since
> K1 for a clock reason, so that X's verification lists all of them as known failures unrelated to X. Before each
> registry-v1 commit and push, both gates' check-pins and moonshot_gate_v94.py --check-anchors run and must pass.
> newdata-v96 merges into registry-v1 only after the last pinned record of this window (X at K4, G5, V, N3 and N2), with
> both gates' check-pins passing on the merged tree. A feature entry 'new-data wave v9.6a (N3/N2)' runs alongside
> feat-029, feat-030 and feat-031, as D1 allowed for feat-030."

**NA-8. Pre-approvals.** Extends D4 (PLAN l.500) and MOE U4 item 5.
> "D4(i) (private upload of a decision's winner as a new commit) and D4(iii) (deleting optimizer folders of exported
> and verified or superseded runs below 500 GB free) extend to N3, N2 and their runs. An adopted N is packaged and
> uploaded privately by a detached chain that the gate's final ADOPTED record triggers, run from the newdata-v96
> checkout; the independent check follows. Designation and publication stay the user's (D8)."

**NA-9. Disclosure.** Extends D5 (PLAN l.501) and the §9 templates (l.529-564).
> "The §9 templates apply to N3 and N2. Texts A and B take the v9.6a example count, the dataset-entry and source counts
> and the overlap sentence from the v9.6a manifest (package/model_card.py:155-181). N3's averaging sentence is F1's with
> N = the soup's run count; N2's recipe sentence is rc5's. The new entries' licences and split statements ('official
> training split'; or 'no official split; holdout by patient', '... by video', '... by infant', '... by slide' or '...
> by image cluster', as the entry's holdout was grouped; and the count of training ids excluded because an earlier
> version used them for validation or test) are regenerated into TRAINING_DATA.md, the model card and
> docs/training_data_inventory.*. If N3 or N2 is adopted, Text C item (1) gets, after 'to find weak areas, which we then
> investigated and tested on our own validation sets', the sentence: 'For the final models we also added <k> public
> datasets of image types in which aggregate dev scores and dev item counts per modality and medical domain, together
> with our own training mix, showed the largest coverage gaps; the dev score changes that followed two earlier
> additions informed how large each new dataset could be. The amounts came from our own caps, not from dev shares, and
> we checked the change on our own validation sets, including held-out items of the new datasets.' Numbers are filled in
> mechanically, checked by an independent verifier, and confirmed by the user at designation."

**NA-10. Splits for new entries.** Applies compliance §4 l.44-45 and l.117-141 to new entries; its compliance.md
pointer is C-3.
> "New entries train only on an official training split where the release has one. Where an earlier public version of
> the release had an official split, the entry trains only on ids that are training ids in the current version and in
> every earlier version. The registrar compares training id lists only, from the earlier versions' training metadata or
> training annotation files; these are download refs in the entry's YAML, so the stamp covers them, and are fetched
> after the stamp through the guarded downloader (range_members where possible). Separate earlier test or validation
> files are never fetched; inside a mixed archive they are handled as the next paragraph says. Every other current
> training id goes on the entry's training_exclude list, with its count recorded.
> If an earlier version's training list cannot be read in one attempt, the entry is not READY.
> Official validation and test material is never extracted, opened or trained on. Where it shares an archive with
> training material, only the training members are range-fetched where the host allows it; otherwise the archive is
> fetched whole, extracted with extract.include built from the training split's own file (or from the training rows of
> a combined split file), and deleted after extraction. Separate evaluation files are never fetched.
> Rulings (1) and (2) of 2026-12-01 are not extended: images outside a published split are not used, and no release
> whose only partition is cross-validation folds joins.
> [No-split clause, decision NU3:] A release counts as having no official split only if neither it nor any earlier
> release of the same data defines a train, validation or test partition in its paper, README, datasheet or metadata
> files. The papers are read before registration; the README, datasheet and metadata files are download refs, read
> after the stamp through the guarded downloader, before READY. If any partition exists, only its training part is
> trained, and the earlier-version rule above applies. A release with no official split of any kind is trained under
> compliance §4 ('Without official splits, split by group'), with our own holdout at the default holdout_frac 0.08,
> grouped by patient, video, infant or slide where the release gives one, else by image cluster, and disclosed as 'no
> official split; holdout by <that unit>'. No new entry gets holdout_frac 0: if its holdout cannot be grouped, or its
> split documents cannot be read, in one attempt, the entry is not READY."

**NA-11. No pre-stamp archive reads.** This replaces F's AM-N11 and clarifies CLAUDE.md's "No dataset is downloaded
without an approved row" and compliance §5 l.149-155; its compliance.md pointer is C-3.
> "Before a stamp, registrars read only public metadata: record pages, DataCite, the repositories' public APIs and the
> papers. Archive members, and README, datasheet and metadata files of a release, are read only after the stamp, by the
> guarded downloader on the entry's allowlisted host. zenodo.org is checked with the standard path only and is never
> sidestepped (progress.md:976-983, :2548-2556); no Zenodo file enters this wave."

**NA-12. GPU and agent priorities.** Extends E7 (BASES l.452). With the user's yes in NU7 it also overrides, for N3
only: PLAN D1's "GPUs 3-6 stay yours" (PLAN l.497, quoted by the V95 gate; not edited), MOE §4's return rule "with U3,
when the last MoE GPU job ends" (MOE l.316-317) and MOE U3's purpose "for X_P" (MOE l.392), and E7's "release them
whenever no MoE GPU job is due within 3 hours" (BASES l.452).
> "X is due while X's record (ADOPTED, NOT_ADOPTED or ABANDONED) does not exist and K4's latest time (Wed 23 18:00) has
> not passed. X's post-K3 steps run on GPU 0 through score_moe.sh (the coordinator's x_after_k3.sh, GPUS=0, DEADLINE Tue
> 22 22:00). While X is due, GPU 0 runs nothing but X's steps, apart from one filler scheduled to end before K3: no N3
> run, comparator scoring or other new-data job uses it. No N3 run starts on GPUs 3-6 while X is due. If X needs more
> GPU time than GPU 0 gives before Wed 23 18:00 (a failed step, a passed DEADLINE), the coordinator asks the user for
> one of GPUs 3-6, and no new-data job stands in its way.
> GPUs 1, 2 and 7 serve, in this order: the pinned V95 jobs (G5, V; GPU 1 for their eval job); N2; the comparators' ext7
> and ood_v3 predictions and the N scoring; then N3's runs. GPU 0 joins them once X's record exists.
> GPUs 3-6 go back to the user after G5's _d5 export (the user's request of 2026-12-21). If the user answered yes to
> NU7, they are taken again after X's record exists and is not ADOPTED, for N3 runs whose launch + 8.8 h is at or before
> Wed 23 17:30; a run still there at 17:30 is stopped and resumed once from its last checkpoint on a free GPU of 0, 1, 2
> or 7, or dropped; the GPUs go back when no MMBU job is due, at Wed 23 18:00 at the latest.
> A filler job on a GPU that an N run needs ends before the freeze target.
> Agents: F1, G5/V and X work comes first. At most five new-data agents work at once. A pause of agent work shorter
> than 4 hours only pauses the wave. A usage-limit stop of 4 hours or more before the first stamp drops tier 3, the
> alternates and the GMAI sweep; one before GO also drops tier 2 entries not yet READY. The probe stays. The wave itself
> ends only by the time cutoffs of NA-14."

**NA-13. Round STOP defaults** (F l.467-484; these only ever remove new data).
> "(a) A STOP that concerns one new entry is resolved by dropping that entry from the extra list and re-running the
> affected step; the user is informed, not asked. Such STOPs are: dedup leaves it below 300 rows or empty; a label or
> count mismatch, including any new counting row that fails count_answers_question in round step (2b) (unless the
> adapter's count emission is fixed and that entry alone is rebuilt within the round); a verifier finding; a re-render
> confined to it; its holdout cannot be grouped; an init.sh failure confined to it. (b) Cross-check hits on existing
> MSV, proxy or M1 items leave those files unchanged; the items leave both sides of the N comparisons. (c) These STOPs
> stop the round and go to the user: any change to a v9.4 row (G-ROWS); any change to an MSV-ID, MSV-new, proxy, M1 or
> msd01 file or to v9/msv_xcheck_new_v9_ext6.json, after first restoring it from its saved, sha256-checked copy; any
> change to a file pinned by either gate or by this addendum's stage-1 pins, except the appended dataset_scale lines of
> NA-2; any change to a quoted section; any need for a new reference set, a render-code change or new compliance text.
> With no answer by the hard freeze cutoff, the wave is abandoned."

**NA-14. Cutoffs.** These are the rules of §3.8 and §5.4, time-based only.
> "READY cutoff = max(Tue 22 15:00, the first stamp batch's stamp time + 12 h), at the latest Wed 23 05:00. Nothing
> joins after it, and there is no second v9.6 round. Minimum wave: at least 3 READY datasets, or 2 with at least 6,000
> planned rows. Below it, at a cutoff earlier than Wed 05:00, the cutoff moves once to Wed 05:00; below it then, the
> wave is cancelled at once. The minimum is applied again at the freeze, with the same consequence. Hard freeze, frozen
> and independently verified: Wed 23 18:00 for N2 and N3; Thu 24 06:00 for N2 alone; otherwise both are ABANDONED. No
> N training stage starts after Thu 24 08:00. N2 is decided at its export once G5's and V's records exist, by Fri 25
> 20:00 at the latest. N3 is decided at the first of its seventh export and Thu 24 12:00, with every run exported then
> (at least four; with fewer, at its fourth export, by Fri 25 08:00 at the latest), never before X's record. An adopted
> N is uploaded privately by Sat 26 12:00 (target), Sun 27 12:00 at the latest. A failed stage is resumed once with the
> same seed and GPU count."

**NA-15. Gate, pins, early reads, probe.**
> "The V96 gate (tools/v96/n_gate.py) imports tools/v95/v95_gate.py's statistics helpers and never edits or patches it;
> it never calls v95_gate's check_pins or PINS.txt reader and reads tools/v96/PINS.txt only. Its pins come in two
> stages. Stage 1 (the addendum's rule sha256, the 13 code pins and EVAL_TREE, the MSV, proxy, M1, msd01 and ext6
> cross-check pins, the pre-round mixture_v9.yaml, the comparators' record paths, seeds, GPU counts, recipes and
> cutoffs) is committed and independently checked before the round's GO. Stage 2 (the gate code and its tests, the
> eval job and chains, the v9.6a manifest, the READY list, the post-round mixture_v9.yaml, ext7 and its cross-check,
> PROXY96, M1's validity on v9.6a, and OOD_V3) is committed and independently checked after the freeze and before the
> first N export is scored. OOD_V3 reads TO_FILL at the stage-2 commit and is filled once, with ood_v3's sha256 or
> ABSENT, with its own check, before the first N export is scored; the eval job does not score an N export while it
> reads TO_FILL. The gate refuses while any pin reads TO_FILL, and a filled pin never changes. No N statistic is read
> before its decision: only the automatic format and truncation checks run earlier. ood_v3's sets (GIED, ASOCT-MSDC)
> have role msv_ood: evaluation only, never trained, now or later."

### 6.3 Compliance texts (your verbatim approval; docs/compliance.md)

**C-1** (§4, after the paragraph "Added 2026-12-13"). This replaces F's AM-N9, which kept the record only in YAML and
ledger notes (JR W-F2, graft 2). It follows B's NA-11 and C's R3.
> "Added 2026-12-21 (user approval): DERM12345 (Harvard Dataverse doi:10.7910/DVN/DAXZ7P; ISIC Archive collection 399,
> which holds all 12,345 of its images) and MILK10k (ISIC Archive collection 425, doi:10.34970/648456) are checked for
> cross-dataset test overlap at the identifier level instead of with new hash reference sets. On the ISIC Archive API
> (image-facet counts per collection and for their unions, read 2026-12-21; method validated on the overlaps the
> registry already records), neither shares an image id with any of collections 60-74, which are all fifteen ISIC
> 2016-2020 challenge training, validation and test splits (including Challenge 2019: Test, collection 72, which holds
> the test part of BCN20000, a training entry), with the MILK10k Benchmark (collection 424), or with the other. No
> reference set is added. Both entries must still pass the standard hash dedup against every installed reference set,
> and both train only on their official training files; their test files are never fetched. Residual risk, accepted: an
> image re-uploaded to the ISIC Archive under a new id is not seen by an id-level check."

Evidence: critic_run1.md:49-55 and :172-186; collection names checked in critic_work/isic_colls.json (60-74 = the
fifteen challenge splits; 72 = "Challenge 2019: Test"; 399 = DERM12345) [M]; bcn20000.yaml:123 ("It is the BCN part of
the ISIC 2019 test set"); two values re-checked live by critic run 2 (critic.md §3.3, l.295). Without C-1, DERM12345
and MILK10k are not registered: a new reference set would force a recheck that can re-render v9.4 rows
(pipeline.md:331-334).

**C-2** (§2, after the D2 clarification; RT-R M4). Needed because D2 covers dev item counts only for task types of
already-approved datasets (compliance.md:27-30; rules.md:300-302), and item Q asks for your verbatim text (rules.md:486-488).
> "Added 2026-12-21 (user approval): for the new-data wave of docs/overhaul_addendum_newdata_2026-12-21.md, aggregate dev
> scores and dev item counts and shares per modality and per medical domain, and an estimate derived from them of the
> share of each modality's dev items that our training sources do not cover, informed in which image types (optical
> imaging, endoscopy, light and fluorescence microscopy) new public datasets were sought; aggregate dev score changes
> that followed earlier additions informed the per-entry and per-cell size caps. No per-item dev data, no
> task-by-modality joint inference and no extrapolation to counts of hidden-set sources was used. Within those image
> types, the datasets were chosen from their licences, splits and label spaces and our own training mix, and the
> amounts come from our own per-entry, per-submodality and per-cell caps, not from dev shares. The change is checked on
> our held-out sets and disclosed in Text C."

**C-3** (RT-R should-fix 6: CLAUDE.md sends every agent to compliance.md first, judge_rules.md:161-168).
- In §4, after C-1:
> "Added 2026-12-21 (user approval): the datasets of the new-data wave follow NA-10 of
> docs/overhaul_addendum_newdata_2026-12-21.md. They train only on official training splits; where an earlier public
> version of a release had an official split, only ids that are training ids in every version are trained; a release
> counts as having no official split only if neither it nor an earlier release defines one in its paper, README,
> datasheet or metadata files, and is then trained with our own holdout (holdout_frac 0.08, grouped by patient, video,
> infant or slide, else by image cluster) and disclosed as such; no new entry gets holdout_frac 0; rulings (1) and (2)
> of 2026-12-01 are not extended; official validation and test material is never extracted, opened or trained on."
- In §5, after "The ledger is a hard gate":
> "Added 2026-12-21 (user approval): before a stamp, registrars read only public metadata (record pages, DataCite, the
> repositories' public APIs and the papers); archive members and a release's README, datasheet and metadata files are
> read only after the stamp, through the guarded downloader on the entry's allowlisted host (NA-11 of
> docs/overhaul_addendum_newdata_2026-12-21.md)."

### 6.4 Not amended

- PLAN l.267 ("No v9.5 for Track 2") and PLAN l.264-266 (V only from an adopted soup).
- MOE's X rules, K1-K5 and the "X never before R" rule.
- compliance §4's dedup rule (no per-tile relaxation; C's R4 is struck).
- The 2026-12-01 split rulings (not extended); the holdout-budget rule (not used for new entries).
- The denylist; taxonomy.yaml, guard.py, ledger.py, prepare_data.py and the other code pins; eval/; the anchors line.
- The compliance §4 cross-dataset rule as it applies to the ISIC 2016 test images already in training (NU16 asks you).

---------------------------------------------------------------------------------------------------------------------

