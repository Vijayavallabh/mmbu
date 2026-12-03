# Draft for the user to send: organizer e-mail of 2026-12-03 (not sent by agents)

Send by e-mail, not in a shared channel; then log the date in docs/office_hours_log.md and forward the reply.
Replaces the older drafts (docs/organizer_email_draft.md, docs/organizer_questions_2026-11-01.md "Still worth asking").
Question 1 is the text the coordinator drafted for the user's 2026-12-01 split rulings (compliance.md section 4: "The
user asks the organizers about (1), (2) and (4)"); questions 2 and 3 are the two still open since 2026-11-01.

---

**To:** rdcunha@stanford.edu
**Subject:** MMBU Challenge: three questions before Step 1 (team [TEAM NAME], Tracks 3 and 2)

Hi Ryan,

We are team [TEAM NAME] (Track 3 and Track 2). Three questions whose answers change what we train or submit:

**1. Official splits that cover only part of a dataset.** Follow-up to your Oct 19 answer that we may train on source datasets' official training splits with disclosure. Some public datasets publish an official split that covers only part of their labelled images; the remaining images are in none of the dataset's train, validation or test lists. Examples: FracAtlas (the authors' train/valid/test lists cover only the fractured radiographs, split for their localization and segmentation experiments; the non-fractured radiographs, about 3,360 with an image-level label, are on no list), GastroVision (the 70 images of five classes with 25 or fewer images each are left out of the published 22-class split), Kvasir-Capsule (76 frames of three small classes are in neither official cross-validation fold) and UT-EndoMRI (the published split covers only the 38 subjects of the authors' segmentation pipeline; we use only the other subjects, which are in no list). May we train on such uncovered images as we would on a dataset without an official split, that is, all labelled images, deduplicated against the public dev set and disclosed with exact counts, or should training use only the images in the official training list? Second, where a dataset's only official partition is a set of cross-validation folds with no held-out test set (for example BUS-BRA or Kvasir-Capsule), may all folds be used for training? Third, the RIVA cervical cytology dataset of the ISBI 2026 challenge is published on Zenodo as one set of 959 patches. Participants report that the challenge's Kaggle copy divides the same patches into 828 training and 131 validation patches; the Zenodo release does not mark which are which, so we cannot leave the 131 out without that list. May we train on all 959 patches, with this disclosed? Until we hear from you, we keep these images in training and disclose each case with exact counts; we will remove any of them if you prefer.

**2. Precision.** Stock Qwen3.5 checkpoints keep a few tensors in FP32 (the linear-attention `A_log` tensors and some
norms), and so do our exports. Does that pass "Precision: BF16 or FP16", or must every tensor be cast to BF16/FP16?

**3. Evaluation image.** Which vLLM version (or evaluation image tag) does the official runner use, and does stock
Qwen3.5 (`Qwen3_5ForConditionalGeneration`) run in it with default engine arguments? We would like to name the
version we tested against in MMBU_EVAL.md.

Thank you,
[NAME], for team [TEAM NAME]
