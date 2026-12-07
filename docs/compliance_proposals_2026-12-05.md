# Compliance texts waiting for the user's approval (2026-12-05)

`docs/compliance.md` changes only with the user's approval of the exact text (CLAUDE.md). Each item below is ready to
apply verbatim; reply with the item numbers you approve (or edits). Nothing here is in force until it is applied.

## 1. Section 7, "Labels" bullet (organizer ruling of 2026-12-04: mask-grounded items are judged as one label)

**APPROVED by the user on 2026-12-06 ("Approve proposals 1 and 2") and applied verbatim.**

The current bullet already says to "switch to a single label if organizers confirm single-concept judging"; the code
switched (rule-mask, merged 2026-12-05). This text records it. It is the rule-mask verifier's corrected wording (the
worker's draft overstated what our scorers do).

Replace

> - **Labels:** exactly one label for ungrounded and box-grounded rows. Mask-grounded rows output the true label set; switch to a single label if organizers confirm single-concept judging.

with

> - **Labels:** exactly one label for every row: ungrounded, box-grounded and mask-grounded. The organizers confirmed on 2026-12-04 that a mask-grounded item is judged as a single label per item (`docs/office_hours_log.md`), so a mask-grounded row outlines one class and answers that class's registry target label, as a box-grounded row does. The RL reward accepts only that label or a documented synonym (a list or a hedge scores 0), and our scorers never count a list of labels as an exact match (such an answer goes to the judge). MSV mask items whose reference is a label set are kept out of selection (`eval.msv`). Shards rendered before the reply (v9, v9.1) hold label-set mask rows until they are re-rendered, and the reward refuses RL prompt files built from them.

## 2. Section 3, metadata vocabulary bullet (organizer e-mail of 2026-12-04: "more specific is ok but not broader")

**APPROVED by the user on 2026-12-06 ("Approve proposals 1 and 2") and applied verbatim.**

The rule-meta worker's draft, without Fig. 2, plus the verifier's point about body parts. Fig. 2 of the paper is an
item-level benchmark example (question, options, per-item metadata); I recommend not adding it as a vocabulary source.
The follow-up job removes the 23 provenance strings that cite it (v1 Fig. 8 alone supports 'gynecology').

Replace

> - The metadata vocabulary comes only from the MMBU paper's text and figures (arXiv 2606.06696: Figs. 3, 8, 9 and 10, §3.3), lowercased, plus documented synonyms.

with

> - The metadata vocabulary comes only from the MMBU paper's text and figures (arXiv 2606.06696, v1 figure numbering: Figs. 3, 8, 9 and 10, §3.3; later arXiv versions renumber them, e.g. v1 Fig. 8 is Fig. 9 and v1 Fig. 10 is Fig. 13), lowercased, plus documented synonyms. Following the organizers' e-mail of 2026-12-04 (metadata is judged leniently; more specific is ok but not broader), each metadata field carries the most specific value that the source's own documentation and this vocabulary support, with provenance (e.g. the §3.3 specimen types 'human tissue', 'human fluid', 'human smear'; 'breast tissue' of Fig. 3d; 'gynecology' of Fig. 8). Body parts the paper does not enumerate come from the source's own documentation. Values are never taken from the dev set or the organizers' website files.

## 3. Section 4, new reference sets and exclusions (from your rulings of 2026-12-04 and 2026-12-06)

**APPROVED by the user on 2026-12-06 ("Approve 3a, 3b with the optional sentence, 3c, 3d") and applied verbatim to the
section 4 'Cross-dataset test overlap' bullet after the Lizard line, dated 2026-12-06; 3b ends with the optional sentence.**

The fix-round verifiers (2026-12-06) checked each text against the code and the primary sources and corrected the
fixers' drafts; the texts below are the corrected versions. Each would be appended to the section 4 "Cross-dataset test
overlap" bullet, after the Lizard line, with `<date>` replaced by the day you approve it. Reply with the letters you
approve (or edits).

**3a. Tang 2019 / Wong 2022 (your ruling "Exclude 2 slides + hash"):**

> Added <date> (user approval; user ruling of 2026-12-04 'Exclude 2 slides + hash'): Tang 2019 (`tang2019_amyloid_plaques`, Zenodo 1470797) and the 17 UC Davis slides of Wong 2022 (`wong2022_amyloid_consensus`, OSF xh2jd; its other 26 slides come from Pittsburgh and UT Southwestern) share the research groups, the UC Davis ADRC brain bank and the 4G8 amyloid-beta stain. Wong's slide ids (NA6-NA49) are not Tang's, so cases were matched on the two papers' clinical tables (Tang Supplementary Tables 1-2, Wong Additional file 2). The Tang release's official hold-out test tiles (`tang2019_test`: the 10,873 tiles of its 10 Phase III hold-out WSIs, tiles/hold-out/ of the approved Tiles.zip, images only, never tiles/hold-out.csv) are range-fetched from the approved archive into a reference-only folder, hashed, then deleted, and registered as a reference set when the hashes are installed; matching training images of any entry are dropped. The release's other hold-out set, the 20 CERAD-like hold-out WSIs (Dataset 3), was never tiled and is never fetched. Wong slides NA6 and NA21 match its CERAD-like hold-out cases 20 and 16 on age, sex, post-mortem interval, NIA-Reagan/ADNC level, Braak stage and CERAD score, which no tile hash can catch; they are excluded from wong2022 training by slide id (`training_exclude`, data_engine/fetch_lists/wong2022_tang_holdout_overlap.json), and the wong2022 adapter stops if a training fold names them without that exclusion. Wong phase-one slide NA42 matches Tang training case 42 on the same fields except Thal phase. If Wong's training folds (read after the stamp) name NA42, both entries train on that case; if not, NA42 is in Wong's phase-one hold-out test set and Tang case 42's slide is excluded from tang2019 training under the same rule, once its WSI folder is identified. wong2022 enters training only after the dedup against `tang2019_test`, and tang2019 only after that dedup and the NA42 check (`training_hold` on both).

**3b. DMID-ESD crop-tolerant check (your ruling "Keep as tier B"):**

> Added <date> (user approval): a crop-tolerant check of the source images of `dmid_esd_object_class` against GMAI-MMBench VAL and TEST, as for Lizard. The entry's 11,062 single-object crops are cut from DMID-ESD's 366 original darkfield images, which are the images of the GMAI-MMBench source 'Bacteria detection with darkfield microscopy' (a Heilbronn University bachelor-thesis set; the same files, by name and byte size, as the Kaggle upload yangcaosb/darkfield-segnet). On the training side each crop is first traced to its original image (a crop that cannot be traced is dropped), and the originals are reduced to local perceptual hashes (data_engine/decontam/crop_match.py; the cutoff is checked on DMID-ESD training images only, and if it does not hold the entry stays held). The reference-hash builder fetches each set as for its hashes and, in the same run, reduces every image to local perceptual hashes, matches them hash to hash against the originals' hashes and deletes the raw files. No item metadata is read, no benchmark hash or id is kept and no reference set is added. Every crop of a matching original is dropped through dmid_esd_object_class's training_exclude, and the entry enters training only after that.

Optional sentence to append to 3b (the verifier's advisory; I recommend it: it costs no new benchmark fetch and also
covers the dev set): "The 366 originals are also hashed whole-image against every reference set, the dev set included,
and the crops of a matching original are dropped."

**3c. Tryp test frames (your ruling "Hash test frames"):**

> Added <date> (user approval): the Tryp official test frames (`tryp_test`: the 612 JPEG images of Tryp/positive_images/test/images/ in the approved Tryp.zip, figshare 22825787; images only, never the label files or test.json; range-fetched from the approved archive into a reference-only folder, hashed, then deleted). Tryp's official partition is by frame, not by video: 85 of its 88 training videos also give frames to the test partition (every test video is also a training video), so a training frame can be a near-copy of a test frame. Matching training frames are dropped, and `tryp_trypanosome_dic` and `tryp_trypanosome_phase` enter training only after that dedup.

**3d. Ziehl-Neelsen TB smear, option (a) (your ruling of 2026-12-06):**

> Added <date> (user approval): the Ziehl-Neelsen sputum smear set (`zn_tb_sputum_bacilli`, Mendeley Data 34gymtj5yc version 9) was re-split between versions of its record: versions 1-5 (856/214/268 train/val/test of 1,338 images) and versions 6-7 (1,149/142/147 of 1,438) each carry an official split of their own, assigned differently from version 9's. All 1,149 version-9 training images are byte-identical (size and CRC-32 in the archives' central directories, read by range requests; no image bytes fetched) to images of the version 6-7 archive, and 530 of them were validation or test images of an earlier version (294 of them test images: 113 in versions 6-7 and 216 in versions 1-5, 35 in both). As for the RAM releases, those earlier validation and test images count as evaluation images of the same set: the version-9 training images byte-identical to one are excluded by stem (`training_exclude`; ids, with the version, partition and member name of every earlier copy, in `data_engine/fetch_lists/zn_tb_smear_training_exclude.json`) and never fetched, so 619 training images remain (600 with at least one box). Every image of every earlier raw archive is byte-identical to a version-9 image, and the CIELAB-enhanced archives of versions 1-4 carry the raw archive's image names and splits with byte-identical label files, so the byte match finds every stored copy and no hashed reference set is added; a re-encoded copy inside version 9 would not be found (registry needs_human (3)).

## 4. Questions the fix round raised (no compliance text; answer when convenient, most at the stamp)

- **Tang/Wong, more candidate matches (w1-micro verifier):** NA42 also resembles Tang's CERAD-like hold-out case 15
  (age, sex, ADNC, Braak, CERAD, CAA agree; post-mortem interval 4 h vs 76.5 h does not), and Wong phase-two evaluation
  slide NA28 resembles Tang training case 26 (all but post-mortem interval, 11 h vs 4.0 h). They are recorded in
  needs_human. Two small public CSVs of the paper's code repository (keiserlab/plaquebox-paper data/CSVs/WSI_CERAD.csv
  and CNN_vs_CREAD.csv, about 6 KB) may map Tang's case numbers to WSI folder names; I recommend reading them before the
  stamp (public metadata, no image data). Approved and read on 2026-12-06: Tang case 42 = WSI NA5002_2AB (now in
  data_engine/fetch_lists/tang2019_case_wsi_map.json); the two weak candidates are recorded, not excluded.
- **HBFMID (stamp decision):** the article cites a Kaggle set (licence Unknown) and a Roboflow Universe project as image
  collections (its reference [35], the GRAZPEDWRI-DX descriptor, is a paper on another dataset not shown to be a
  source), so the chain of title is unclear. Options: keep tier A on the
  record's CC BY 4.0 with a disclosure, reject it, or re-register it as tier C.
- **ZN TB origin (stamp decision):** 1,200 of the 1,338 images of versions 1-5 carry Roboflow export names
  ('tuberculosis-phone-<n>_jpg.rf.<hash>.jpg'); a Roboflow Universe project "Detection of Tuberculosis from phone Camera
  Images" may be the source. The record's CC BY 4.0 may not cover it.
- **SPIDER (stamp):** accepting the four Hugging Face gates is yours; and keep the target 'merkel cell carcinoma'
  (typo fixed, recommended) or the release's 'mercel cell carcinoma'.

## Decided: Ziehl-Neelsen TB smear (zn_tb_sputum_bacilli)

**USER RULING 2026-12-06: option (a)** (drop every version-9 training image that was a validation or test image in any
earlier version; 619 training images remain). The section 4 text that records it (3d) was approved and applied on 2026-12-06.

The wave-2 verifier found that the current release (v9) reshuffled the split. All 1,149 v9 training images are byte
copies of v7 images. 294 of them were official TEST images in an earlier version (113 in v7, 216 in v1-v5), and 530
were validation or test images. Options:

- (a) Recommended, the RAM precedent (section 4, 2026-11-28): drop every v9 training image that was a validation or
  test image in any earlier version. 619 training images remain.
- (b) Drop only the earlier test images. About 855 remain.
- (c) Skip the dataset.

The fix round implements (a) by exact byte match from the archives' central directories, so no image bytes are
fetched. Your stamp line will state it.
