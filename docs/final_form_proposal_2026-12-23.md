# Final submission forms: proposal of 2026-12-23 for both tracks

**Status: PROPOSAL. Nothing here is approved.** `docs/final_form_draft.md` stays in force, unchanged, until the user approves this text. Nothing was submitted, uploaded or made public with it.

What it is: complete answers for the two "MMBU Final Submission" forms (one per track, due 2026-12-31 23:59 PST = 2027-01-01 08:59 CET). The draft still describes the 0.8B model of 2026-12-17 for Track 3 and stops at 2026-12-18. Where its wording is still true, it is kept word for word.

How to use it: each text to paste is in a grey box, one line per paragraph. The form's text boxes have not been tested for a length limit; Text C has about 9,300 characters.

## What is still open, and which blocks change

Written on 2026-12-23 at about 15:10 CET. The packages uploaded privately now are X2 (Track 3) and rc5 (Track 2).

| Open result | Decided | If it is adopted | If not |
|---|---|---|---|
| **X3** (Track 3): X2 with 4 instead of 8 experts per token, trained further on data v9.6a | today about 20:30; dev look at the latest Sat Dec 26 12:00 CET, private upload Sun Dec 27 12:00 CET | questions 4, 5, 8 and 15 take the X3 column; Text C takes the X3 blocks | X2 stays |
| **U** (Track 3): the same without further training. It gets the one dev look only if X3 misses a limit before the look or is late | same limits | the U column and blocks | X2 stays |
| **N2** (Track 2): rc5's recipe on data v9.6a | Fri Dec 25 20:00 CET | questions 4, 5, 8 and 15 take the N2 column; Text C takes the N2 blocks | rc5 stays |

Every other answer is the same whatever the outcome.

## 1. The 17 questions

| # | Question (verbatim; * = required) | Track 3 form | Track 2 form |
|---|---|---|---|
| 1 | Team Name * | Mithrl | Mithrl |
| 2 | Point of Contact (Email) * | **USER**: the POC's e-mail, as on the Step-1 form | same |
| 3 | Track for Submission * | Track 3: Efficient Inference | Track 2: Medically Fine-Tuned Model |
| 4 | HuggingFace Model Repo * | jvv7/mithrl-mmbu-track3 (private until the user makes it public, ungated) | jvv7/mithrl-mmbu-track2 (private until the user makes it public, ungated) |
| 5 | Full 40-character commit SHA * | see 1a | see 1b |
| 6 | Code repo link (optional but will be needed if finalist) | **USER** decision. Proposed, as in the draft: leave it empty now and give the organizers access if we are finalists | same |
| 7 | Model License * | CC BY-NC-SA 4.0 | CC BY-NC-SA 4.0 |
| 8 | Total Parameters * | see 1a | see 1b |
| 9 | Track 2/3 Base Model HuggingFace | Qwen/Qwen3.6-35B-A3B (all three variants) | Qwen/Qwen3.5-9B (both variants) |
| 10 | Eval Runner * | vLLM | vLLM |
| 11 | If transformers, what version | (empty: the runner is vLLM) | (empty) |
| 12 | Does the model need custom code (trust_remote_code) * | No | No |
| 13 | I attest mmbu_eval.yaml and MMBU_EVAL.md are in the repo at this SHA * | I agree, after checking that the HF repo lists both files at that SHA | same |
| 14 | If over 27B, paste the API key here (we will reach out with more details) | (empty: 27B means active parameters, and all variants are under 4B; no key is ever pasted) | (empty: 9.4B) |
| 15 | Training data sources: pretraining, fine-tuning, synthetic, distillation, teacher models * | Text A, section 2 | Text B, section 3 |
| 16 | How was the public MMBU set used? * | Text C, section 4 | the same Text C |
| 17 | I attest I have follow all rules for the MMBU Challenge to the best of my knowledge * | **USER**: the POC's own attestation | same |

### 1a. Track 3: answers that depend on the result

| # | X2 (uploaded) | X3 | U |
|---|---|---|---|
| 5 | 0bba6d000b281db4f499b67ace233ddba6f3abc7 | no commit yet: the full SHA of the private upload | no commit yet: the full SHA of the private upload |
| 8 | 3,393,496,432 (active parameters at inference, the count the organizers use as P: 'Total parameters at inference time are how many are active!', Discord 2026-12-20); stored weights 11,446,560,112 in total: 72 of 256 routed experts per layer, 8 per token, 1 shared expert (MMBU_EVAL.md) | 2,890,179,952 (active parameters at inference, the count the organizers use as P: 'Total parameters at inference time are how many are active!', Discord 2026-12-20); stored weights 11,446,560,112 in total: 72 of 256 routed experts per layer, 4 per token, 1 shared expert (MMBU_EVAL.md) | the same as X3 |
| 8, if the box takes only a number | 3393496432 | 2890179952 | 2890179952 |
| 15 | Text A, X2 | Text A, X3 | Text A, U |

X2 and U were counted for this proposal from their packages. X3 has the same architecture as U and must be counted again on its own package.

### 1b. Track 2: answers that depend on the result

| # | rc5 (uploaded) | N2 |
|---|---|---|
| 5 | 7c56f18f04c947d0d48874e74f9708802791078b | no commit yet: the full SHA of the private upload |
| 8 | 9,409,813,744 (dense, active = total; vision encoder included) | 9,409,813,744 (dense, active = total; vision encoder included); expected, to be counted on N2's package |
| 15 | Text B, rc5 (approved) | Text B, N2 |

Any new commit changes the SHA, also one that only corrects a text. Copy it from the repo after the last commit.

## 2. Text A: question 15, Track 3 (paste one)

### Text A, X2

```text
Pretraining and continued pretraining: none by us; the base model is Qwen/Qwen3.6-35B-A3B (Apache-2.0) as released by Qwen, a mixture-of-experts model with 256 routed experts per layer. Fine-tuning: supervised fine-tuning on 950,900 examples rendered from the labels and documentation of 455 dataset entries, which come from about 255 public biomedical image datasets (larger datasets are split into entries, for example by task, organ, tissue, modality or image channel). We used the official training split wherever a source defines one, with exceptions stated per entry in TRAINING_DATA.md: 4 datasets also contribute labelled images that their published split does not list, and the released training data of 3 entries (from 2 datasets) includes their papers' validation images, which we trained on. Some official training sets also contain images that other datasets use for evaluation, and we trained on some of those: official validation or test images of ISIC 2017 in the ISIC 2018 (Tasks 1 and 2) and ISIC 2019 training sets (we removed most of the ISIC 2016 test images from these two sets, but not all, and some were trained on), possibly up to three ISIC 2017 validation images in the ISIC 2016 training set, and Cholec80 training videos that are validation videos of other datasets derived from Cholec80. TRAINING_DATA.md in the model repo lists every entry with its licence, split, holdout and attribution. Known overlap with MMBU: by our own mapping, 450 of the 455 entries are or may be MMBU source datasets, including every non-commercially licensed entry and the two sources that the MMBU paper and the challenge brief name (Bone-Marrow-Cytomorphology and BBBC048); we can send the per-entry mapping. Every training image was hash-checked against the public MMBU dev set, and a match removed its whole patient, case, slide or video. The submitted model was made in these steps, all on the same 950,900 examples. (1) Supervised fine-tuning of every weight except the routed experts, which stayed the base model's (2 epochs). (2) Pruning: in every layer we kept 72 of the 256 routed experts and removed the other 184; the router still sent each token to 8 experts. The kept experts were chosen from routing statistics of 4,096 of our own training examples, passed through the model of step 1. The selection method was chosen among four by the loss on 512 other training examples. No evaluation data was used for this. (3) Supervised fine-tuning of only the kept experts' gate and up projections, the routers and the shared experts' gate and up projections (2 epochs). (4) The same training as in step 3 for one more epoch at a low constant learning rate. We kept a snapshot of the weights every 1,125 steps, 6 in all. (5) The submitted weights are the uniform average of the model of step 3 and the 6 snapshots of step 4; no snapshot was scored, chosen or left out. Unused vocabulary rows were then removed (248,320 to 127,961 rows). Synthetic: part of the question wording comes from paraphrases of our question templates generated with Qwen/Qwen3.5-35B-A3B-FP8 (Apache-2.0). Answers are the datasets' own labels, except that the 124,039 image-metadata examples take their answers from each dataset's documented properties, using the MMBU paper's metadata terms where it has one; rationales are fixed template sentences. Distillation: none. Teacher models: none.
```

### Text A, X3

X3 is still training. Step 7 (10,256 steps, 5 snapshots) and step 8 are written from the approved recipe and must be checked against the finished run and its package.

```text
Pretraining and continued pretraining: none by us; the base model is Qwen/Qwen3.6-35B-A3B (Apache-2.0) as released by Qwen, a mixture-of-experts model with 256 routed experts per layer. Fine-tuning: supervised fine-tuning on 962,509 examples rendered from the labels and documentation of 464 dataset entries, which come from about 262 public biomedical image datasets (larger datasets are split into entries, for example by task, organ, tissue, modality or image channel). We used the official training split wherever a source defines one, with exceptions stated per entry in TRAINING_DATA.md: 4 datasets also contribute labelled images that their published split does not list, and the released training data of 4 entries (from 3 datasets) includes their papers' validation images, which we trained on. Some official training sets also contain images that other datasets use for evaluation, and we trained on some of those: official validation or test images of ISIC 2017 in the ISIC 2018 (Tasks 1 and 2) and ISIC 2019 training sets (we removed most of the ISIC 2016 test images from these two sets, but not all, and some were trained on), possibly up to three ISIC 2017 validation images in the ISIC 2016 training set, and Cholec80 training videos that are validation videos of other datasets derived from Cholec80. TRAINING_DATA.md in the model repo lists every entry with its licence, split, holdout and attribution. Known overlap with MMBU: by our own mapping, 459 of the 464 entries are or may be MMBU source datasets, including every non-commercially licensed entry and the two sources that the MMBU paper and the challenge brief name (Bone-Marrow-Cytomorphology and BBBC048); we can send the per-entry mapping. Every training image was hash-checked against the public MMBU dev set, and a match removed its whole patient, case, slide or video. 11,609 of these examples come from 7 datasets that we added in December: UAAL (clinical subset), BBBC041, GastroHUN, the human blastocyst dataset of Kromp et al., the prostate tissue microarrays of Arvaniti et al., MILK10k and DERM12345. The submitted model was made in these steps. Steps 1 to 4 used 950,900 of the examples, from 455 of the entries; step 7 used all 962,509. (1) Supervised fine-tuning of every weight except the routed experts, which stayed the base model's (2 epochs). (2) Pruning: in every layer we kept 72 of the 256 routed experts and removed the other 184; the router still sent each token to 8 experts. The kept experts were chosen from routing statistics of 4,096 of our own training examples, passed through the model of step 1. The selection method was chosen among four by the loss on 512 other training examples. No evaluation data was used for this. (3) Supervised fine-tuning of only the kept experts' gate and up projections, the routers and the shared experts' gate and up projections (2 epochs). (4) The same training as in step 3 for one more epoch at a low constant learning rate. We kept a snapshot of the weights every 1,125 steps, 6 in all. (5) The model of step 3 and the 6 snapshots of step 4 were averaged uniformly; no snapshot was scored, chosen or left out. (6) Each token now goes to 4 routed experts instead of the base's 8. To make up for this, the down projections of the kept experts were multiplied by one factor per layer, measured on 14 of our own training examples (after arXiv 2612.13386). Nothing was trained in this step, and it adds no parameters and no custom code. (7) Supervised fine-tuning of the same parameters as in step 3, now with 4 experts per token (10,256 steps, about 2 epochs). We kept 5 snapshots of the weights, from step 5,128 on. (8) The submitted weights are the uniform average of these 5 snapshots, without the model of step 6; no snapshot was scored, chosen or left out. Unused vocabulary rows were then removed (248,320 to 127,961 rows). Synthetic: part of the question wording comes from paraphrases of our question templates generated with Qwen/Qwen3.5-35B-A3B-FP8 (Apache-2.0). Answers are the datasets' own labels, except that the 125,553 image-metadata examples take their answers from each dataset's documented properties, using the MMBU paper's metadata terms where it has one; rationales are fixed template sentences. Distillation: none. Teacher models: none.
```

### Text A, U

```text
Pretraining and continued pretraining: none by us; the base model is Qwen/Qwen3.6-35B-A3B (Apache-2.0) as released by Qwen, a mixture-of-experts model with 256 routed experts per layer. Fine-tuning: supervised fine-tuning on 950,900 examples rendered from the labels and documentation of 455 dataset entries, which come from about 255 public biomedical image datasets (larger datasets are split into entries, for example by task, organ, tissue, modality or image channel). We used the official training split wherever a source defines one, with exceptions stated per entry in TRAINING_DATA.md: 4 datasets also contribute labelled images that their published split does not list, and the released training data of 3 entries (from 2 datasets) includes their papers' validation images, which we trained on. Some official training sets also contain images that other datasets use for evaluation, and we trained on some of those: official validation or test images of ISIC 2017 in the ISIC 2018 (Tasks 1 and 2) and ISIC 2019 training sets (we removed most of the ISIC 2016 test images from these two sets, but not all, and some were trained on), possibly up to three ISIC 2017 validation images in the ISIC 2016 training set, and Cholec80 training videos that are validation videos of other datasets derived from Cholec80. TRAINING_DATA.md in the model repo lists every entry with its licence, split, holdout and attribution. Known overlap with MMBU: by our own mapping, 450 of the 455 entries are or may be MMBU source datasets, including every non-commercially licensed entry and the two sources that the MMBU paper and the challenge brief name (Bone-Marrow-Cytomorphology and BBBC048); we can send the per-entry mapping. Every training image was hash-checked against the public MMBU dev set, and a match removed its whole patient, case, slide or video. The submitted model was made in these steps, all on the same 950,900 examples. (1) Supervised fine-tuning of every weight except the routed experts, which stayed the base model's (2 epochs). (2) Pruning: in every layer we kept 72 of the 256 routed experts and removed the other 184; the router still sent each token to 8 experts. The kept experts were chosen from routing statistics of 4,096 of our own training examples, passed through the model of step 1. The selection method was chosen among four by the loss on 512 other training examples. No evaluation data was used for this. (3) Supervised fine-tuning of only the kept experts' gate and up projections, the routers and the shared experts' gate and up projections (2 epochs). (4) The same training as in step 3 for one more epoch at a low constant learning rate. We kept a snapshot of the weights every 1,125 steps, 6 in all. (5) The model of step 3 and the 6 snapshots of step 4 were averaged uniformly; no snapshot was scored, chosen or left out. (6) Each token now goes to 4 routed experts instead of the base's 8. To make up for this, the down projections of the kept experts were multiplied by one factor per layer, measured on 14 of our own training examples (after arXiv 2612.13386). Nothing was trained in this step, and it adds no parameters and no custom code. The submitted weights are those of step 6; no training followed. Unused vocabulary rows were then removed (248,320 to 127,961 rows). Synthetic: part of the question wording comes from paraphrases of our question templates generated with Qwen/Qwen3.5-35B-A3B-FP8 (Apache-2.0). Answers are the datasets' own labels, except that the 124,039 image-metadata examples take their answers from each dataset's documented properties, using the MMBU paper's metadata terms where it has one; rationales are fixed template sentences. Distillation: none. Teacher models: none.
```

## 3. Text B: question 15, Track 2 (paste one)

### Text B, rc5

The approved text, unchanged. Its facts were checked against the package and still hold.

```text
Pretraining and continued pretraining: none by us; the base model is Qwen/Qwen3.5-9B (Apache-2.0) as released by Qwen. Fine-tuning: supervised fine-tuning of only the language model's MLP gate and up projections (every other weight is the base model's, unchanged) on 950,900 examples rendered from the labels and documentation of 455 dataset entries, which come from about 255 public biomedical image datasets (larger datasets are split into entries, for example by task, organ, tissue, modality or image channel). We used the official training split wherever a source defines one, with exceptions stated per entry in TRAINING_DATA.md: 4 datasets also contribute labelled images that their published split does not list, and the released training data of 3 entries (from 2 datasets) includes their papers' validation images, which we trained on. Some official training sets also contain images that other datasets use for evaluation, and we trained on some of those: official validation or test images of ISIC 2017 in the ISIC 2018 (Tasks 1 and 2) and ISIC 2019 training sets (we removed most of the ISIC 2016 test images from these two sets, but not all, and some were trained on), possibly up to three ISIC 2017 validation images in the ISIC 2016 training set, and Cholec80 training videos that are validation videos of other datasets derived from Cholec80. TRAINING_DATA.md in the model repo lists every entry with its licence, split, holdout and attribution. Known overlap with MMBU: by our own mapping, 450 of the 455 entries are or may be MMBU source datasets, including every non-commercially licensed entry and the two sources that the MMBU paper and the challenge brief name (Bone-Marrow-Cytomorphology and BBBC048); we can send the per-entry mapping. Every training image was hash-checked against the public MMBU dev set, and a match removed its whole patient, case, slide or video. Synthetic: part of the question wording comes from paraphrases of our question templates generated with Qwen/Qwen3.5-35B-A3B-FP8 (Apache-2.0). Answers are the datasets' own labels, except that the 124,039 image-metadata examples take their answers from each dataset's documented properties, using the MMBU paper's metadata terms where it has one; rationales are fixed template sentences. Distillation: none. Teacher models: none.
```

### Text B, N2

N2 is still training. The numbers are those of its data set; check them against its package.

```text
Pretraining and continued pretraining: none by us; the base model is Qwen/Qwen3.5-9B (Apache-2.0) as released by Qwen. Fine-tuning: supervised fine-tuning of only the language model's MLP gate and up projections (every other weight is the base model's, unchanged) on 962,509 examples rendered from the labels and documentation of 464 dataset entries, which come from about 262 public biomedical image datasets (larger datasets are split into entries, for example by task, organ, tissue, modality or image channel). We used the official training split wherever a source defines one, with exceptions stated per entry in TRAINING_DATA.md: 4 datasets also contribute labelled images that their published split does not list, and the released training data of 4 entries (from 3 datasets) includes their papers' validation images, which we trained on. Some official training sets also contain images that other datasets use for evaluation, and we trained on some of those: official validation or test images of ISIC 2017 in the ISIC 2018 (Tasks 1 and 2) and ISIC 2019 training sets (we removed most of the ISIC 2016 test images from these two sets, but not all, and some were trained on), possibly up to three ISIC 2017 validation images in the ISIC 2016 training set, and Cholec80 training videos that are validation videos of other datasets derived from Cholec80. TRAINING_DATA.md in the model repo lists every entry with its licence, split, holdout and attribution. Known overlap with MMBU: by our own mapping, 459 of the 464 entries are or may be MMBU source datasets, including every non-commercially licensed entry and the two sources that the MMBU paper and the challenge brief name (Bone-Marrow-Cytomorphology and BBBC048); we can send the per-entry mapping. Every training image was hash-checked against the public MMBU dev set, and a match removed its whole patient, case, slide or video. 11,609 of these examples come from 7 datasets that we added in December: UAAL (clinical subset), BBBC041, GastroHUN, the human blastocyst dataset of Kromp et al., the prostate tissue microarrays of Arvaniti et al., MILK10k and DERM12345. Synthetic: part of the question wording comes from paraphrases of our question templates generated with Qwen/Qwen3.5-35B-A3B-FP8 (Apache-2.0). Answers are the datasets' own labels, except that the 125,553 image-metadata examples take their answers from each dataset's documented properties, using the MMBU paper's metadata terms where it has one; rationales are fixed template sentences. Distillation: none. Teacher models: none.
```

## 4. Text C: question 16, the same text on both forms

Items (1) to (6) are the approved ones; what changed in them is in section 5. Items (7) and (8) are new. Only four places depend on the open results. They are named C-1 to C-4 and listed below the text. The paragraphs that begin with "Track 3:" and "Track 2:" concern only that track. They stay on both forms, because the approved draft uses one Text C for both tracks.

### Text C, complete, for this outcome: X2 and rc5 are submitted, and neither X3, U nor N2 was scored on the dev set

This outcome has not happened yet. The last two sentences of the Track 3 paragraph and the last sentence of the Track 2 paragraph in (7) are true only if it does.

```text
For checkpoint and data selection, decontamination, format checks, aggregate design statistics and the prompt format published on its card. No dev item was used for training. No prompt, decoding or image-processor setting was tuned on dev scores; dev scores shaped training recipes, some limits of our own rules and the choice of models, in the ways listed in (1), (7) and (8).
(1) We scored our checkpoints on the public dev set: our copy of 2026-10-03 (3,147 items) until 2026-12-05, then the organizers' revision cf3445eb (3,107 items). In all we scored 46 Track 3 models and 10 Track 2 models (single checkpoints and averages; one is a copy of another checkpoint with a reduced vocabulary), 10 of them on both copies, and some of them before any test on our own validation sets. We also scored the stock Qwen/Qwen3.5-9B, on the earlier copy only. Scoring used our replica of the official strict parser and the judge prompt published with the dev set (open_per_dataset_v3), run on a local judge model (Qwen/Qwen3.5-35B-A3B-FP8), with our own prompt for the metadata fields. We used only aggregate scores (overall and per task type, modality, medical domain and metadata field, and the number of malformed replies), alongside our own validation sets. We used them to choose among checkpoints, including checkpoints of different recipes whose winners we then re-trained on the final data: Qwen3.5-0.8B rather than Qwen3.5-2B or a third-party 0.8B derivative for Track 3 (the mixture-of-experts model in (7) replaced it later), averaging several runs, no distillation stage, and for Track 2 training only the MLP gate and up projections. We also used them to decide which datasets to add and in what order, to find weak areas, which we then investigated and tested on our own validation sets, and to estimate which further changes were worth trying. We also prepared 7 public datasets of image types in which aggregate dev scores and dev item counts per modality and medical domain, together with our own training mix, showed the largest coverage gaps; the dev score changes that followed two earlier additions informed how large each new dataset could be. Within those image types we chose the datasets by their licences, splits and label sets and by our own training mix. The amounts came from our own caps, not from dev shares. No submitted model was trained on them. Aggregate dev scores and item counts per task type also led us to train an average of 0.8B runs on more counting questions. It missed our limits on our own validation sets, was never scored on the dev set, and no submitted model was trained on that data. The stock 9B's score served only as a reference. Per-item predictions stayed in a quarantine, apart from the three examples in (5).
(2) Perceptual hashes of the dev images removed near-duplicate images from our training data.
(3) Early on (2026-10-04) we computed aggregate statistics of the dev set with no per-item text: image sizes, shapes and file formats, JPEG quality, the share of images with overlays and their colours and styles, number of answer options, question length, the share of questions that begin with "Context:", and task-type shares. They set defaults of how our own training images and questions are rendered (image size: no training image is stored above 512 px on its longest side; JPEG quality; overlay colours and styles; the mix of question wrappers) and the number of answer options in our internal validation questions. The 512 px cap itself was set a day earlier, from the organizers' public evaluation code, which pads images to 512 px, and the image-size counts printed in its public notebook; the dev statistic removed our remaining 5% share of larger stored images. Later, the image-size statistic also set the image sizes of one internal validation test.
(4) We ran parse and format checks of our outputs.
(5) MMBU_EVAL.md shows three dev items with our model's exact outputs, as the Submission Guide asks.
(6) Our training prompts reuse, verbatim, the prompt format published on the dev set's card: 30% of training examples carry its answer-format instructions (which include the example answers "glioblastoma" and "effusion, cardiomegaly"), and 56% use its system prompt or that prompt's first sentence as their system prompt. No dev item, image or answer was used. Apart from that published format text, no dev label, option, question text or metadata value entered our training data, question templates or training prompts.
(7) Choice of the final candidates, since 2026-12-18. We tested each new candidate on our own validation sets first, against limits that we had written down before we knew its results. Twice we departed from this after seeing such results: we waived one limit for one model (named below) and loosened one limit for another (named in (8)). A candidate that met the limits was scored once on the dev set, and aggregate dev scores then decided whether it replaced the model before it. Track 3: an average of four 0.8B runs replaced the average of three; it only had to be not clearly worse on the dev set. Then a mixture-of-experts model, pruned from Qwen/Qwen3.6-35B-A3B, replaced the 0.8B average, and the same model after one more epoch and averaging replaced that one. These two had to reach at least the Track 3 score of the model before them, with the size term included. The waived limit concerns the first mixture-of-experts model. It met all limits except "no cut-off reply". One of its 14,204 replies on our own validation sets, a metadata reply, ran into the token limit. We waived this limit after seeing that result and before the model's dev score. The third of these candidates, the model after one more epoch and averaging, is the submitted Track 3 model. We also tried versions of it with 4 instead of 8 experts per token. The limits of the rule that gave the number 4 took the aggregate dev score of the submitted model into account. None of these versions met our limits on our own validation sets in time, and none was scored on the dev set.
Track 2: averages of three and of five 9B runs and a fine-tuned Qwen/Qwen3.8-27B missed our limits on our own validation sets. They were never scored on the dev set, and neither was the stock 27B. So the submitted Track 2 model is the 9B model that we chose on 2026-12-16. The same recipe on data with the 7 new datasets did not meet our limits on our own validation sets in time and was not scored on the dev set.
(8) Changes to our own rules. We changed some of the rules behind (7) during the work, each time before the candidate concerned had a dev score. Our plan of 2026-12-19 kept the base models and the training datasets as they were. On 2026-12-20 we allowed a new base for Track 3 and, under conditions that were not met, another base for Track 2; the same day we ruled out a 27B base. That day we also allowed a third Track 3 candidate on the dev set; the plan had allowed at most two. The plan had also said that dev scores never select a model and only guard against a worse one. We did not keep to this: each mixture-of-experts model had to reach at least the Track 3 score of the model before it, a new base for Track 2 had to lead our 9B model on the dev set, and the 9B recipe on the new data had to reach at least that model's score. We allowed new datasets on 2026-12-21 and the 27B base for Track 2 on 2026-12-22. 2026-12-22, Track 3: the waived limit in (7). We also allowed a second mixture-of-experts model, which our rules had excluded, before we had read the first one's results. Its main limits were fixed with that permission; the details were set after the first one's results, its dev score included, and before the second one was trained. 2026-12-22, Track 2: for the 27B we asked for a smaller lead over our 9B model on the dev set than the rules of 2026-12-20 did for a new base, after we had seen the stock models' results on our own validation sets. For the 27B and for the 9B recipe on the new data we allowed up to 5 cut-off replies of about 14,200 instead of none (a cut-off metadata answer counts only towards these 5), after the Track 3 model had missed the limit of none. Neither model had any result then. 2026-12-23, Track 3, for the versions with 4 experts per token: one more model, training on the new datasets, a fourth candidate on the dev set (before: at most three), and up to 2 cut-off replies of 14,204 (for the model before: 1). We also left two of the nine datasets out of our limit for unseen datasets, because our models answer them at chance level. This was the only limit that the 27B had missed, and its whole loss there came from these two datasets, which we knew by then; it had been judged with all nine, and we did not judge it again. When we made these changes we knew the third candidate's results, its dev score included; when we approved them we also knew the results on our own validation sets of the version with 4 experts before its further training. The further training had not started. For the version without further training, planned as a fallback, we had first proposed 6 experts per token and a largest allowed loss of 0.35 points on one of our own validation sets (accuracy and metadata score together). After seeing that the version with 6 experts lost 0.35 points there and the version with 4 experts 0.39, we changed the proposal to 4 experts and the limit to 0.73 points. Each limit is the loss that the smaller size makes up for at the third candidate's dev score. The version with 4 experts had no dev score then.
```

### Replacements for other outcomes

Replace the whole passage each time.

**C-1, in (1): the counts.** The sentence that begins with "In all we scored". "Scored" means scored on the dev set, whether the model was adopted or not.

Neither X3, U nor N2 was scored

```text
In all we scored 46 Track 3 models and 10 Track 2 models (single checkpoints and averages; one is a copy of another checkpoint with a reduced vocabulary), 10 of them on both copies, and some of them before any test on our own validation sets.
```

X3 or U was scored, N2 was not

```text
In all we scored 47 Track 3 models and 10 Track 2 models (single checkpoints and averages; one is a copy of another checkpoint with a reduced vocabulary), 10 of them on both copies, and some of them before any test on our own validation sets.
```

N2 was scored, neither X3 nor U was

```text
In all we scored 46 Track 3 models and 11 Track 2 models (single checkpoints and averages; one is a copy of another checkpoint with a reduced vocabulary), 10 of them on both copies, and some of them before any test on our own validation sets.
```

X3 or U was scored, and N2 was scored

```text
In all we scored 47 Track 3 models and 11 Track 2 models (single checkpoints and averages; one is a copy of another checkpoint with a reduced vocabulary), 10 of them on both copies, and some of them before any test on our own validation sets.
```

**C-2, in (1): the 7 new datasets.** The passage from "We also prepared 7 public datasets" to "No submitted model was trained on them."

Submitted: X3 and N2

```text
For the final models we also added 7 public datasets of image types in which aggregate dev scores and dev item counts per modality and medical domain, together with our own training mix, showed the largest coverage gaps; the dev score changes that followed two earlier additions informed how large each new dataset could be. Within those image types we chose the datasets by their licences, splits and label sets and by our own training mix. The amounts came from our own caps, not from dev shares, and we checked the change on our own validation sets, including held-out items of the new datasets.
```

Submitted: X3 and rc5

```text
For the final Track 3 model we also added 7 public datasets of image types in which aggregate dev scores and dev item counts per modality and medical domain, together with our own training mix, showed the largest coverage gaps; the dev score changes that followed two earlier additions informed how large each new dataset could be. Within those image types we chose the datasets by their licences, splits and label sets and by our own training mix. The amounts came from our own caps, not from dev shares, and we checked the change on our own validation sets, including held-out items of the new datasets.
```

Submitted: X2 or U, and N2

```text
For the final Track 2 model we also added 7 public datasets of image types in which aggregate dev scores and dev item counts per modality and medical domain, together with our own training mix, showed the largest coverage gaps; the dev score changes that followed two earlier additions informed how large each new dataset could be. Within those image types we chose the datasets by their licences, splits and label sets and by our own training mix. The amounts came from our own caps, not from dev shares, and we checked the change on our own validation sets, including held-out items of the new datasets.
```

Submitted: X2 or U, and rc5

```text
We also prepared 7 public datasets of image types in which aggregate dev scores and dev item counts per modality and medical domain, together with our own training mix, showed the largest coverage gaps; the dev score changes that followed two earlier additions informed how large each new dataset could be. Within those image types we chose the datasets by their licences, splits and label sets and by our own training mix. The amounts came from our own caps, not from dev shares. No submitted model was trained on them.
```

**C-3, end of the Track 3 paragraph in (7).** The passage from "The third of these candidates" to the end of the paragraph.

Submitted: X2, neither X3 nor U was scored on the dev set

```text
The third of these candidates, the model after one more epoch and averaging, is the submitted Track 3 model. We also tried versions of it with 4 instead of 8 experts per token. The limits of the rule that gave the number 4 took the aggregate dev score of the submitted model into account. None of these versions met our limits on our own validation sets in time, and none was scored on the dev set.
```

Submitted: X2, X3 was scored on the dev set and did not pass

```text
The third of these candidates, the model after one more epoch and averaging, is the submitted Track 3 model. A fourth candidate, a version of it with 4 instead of 8 experts per token, trained further on data that includes the 7 new datasets, was also scored once on the dev set. It missed our limits there and was not adopted. We chose the number 4 on our own validation sets, by a rule written down before any answer of the third candidate with fewer experts was scored, and no version with fewer than 8 experts per token had been scored on the dev set. When we wrote the rule, we knew the results of the second candidate with fewer experts on our own validation sets. And the limits in that rule took a dev score into account: from the aggregate dev score of the third candidate we worked out how much one expert fewer is worth in the Track 3 score. The same model without the further training was only a fallback. It was tested on our own validation sets and not scored on the dev set.
```

Submitted: X2, U was scored on the dev set and did not pass

```text
The third of these candidates, the model after one more epoch and averaging, is the submitted Track 3 model. A fourth candidate, the same model with 4 instead of 8 experts per token and no further training, was also scored once on the dev set. It missed our limits there and was not adopted. We chose the number 4 on our own validation sets, by a rule written down before any answer of the third candidate with fewer experts was scored, and no version with fewer than 8 experts per token had been scored on the dev set. When we wrote the rule, we knew the results of the second candidate with fewer experts on our own validation sets. And the limits in that rule took a dev score into account: from the aggregate dev score of the third candidate we worked out how much one expert fewer is worth in the Track 3 score. We had first proposed this version with 6 experts. We changed it to 4, loosened one of its limits (see (8)) and approved the limits for it after seeing its results on our own validation sets and before its dev score. A version that was trained further did not qualify in time and was not scored on the dev set.
```

Submitted: X3

```text
The fourth and last candidate is the submitted Track 3 model: the third one with 4 instead of 8 experts per token, trained further on data that includes the 7 new datasets. It met the same condition and replaced the third. We chose the number 4 on our own validation sets, by a rule written down before any answer of the third candidate with fewer experts was scored, and no version with fewer than 8 experts per token had been scored on the dev set. When we wrote the rule, we knew the results of the second candidate with fewer experts on our own validation sets. And the limits in that rule took a dev score into account: from the aggregate dev score of the third candidate we worked out how much one expert fewer is worth in the Track 3 score. The same model without the further training was only a fallback. It was tested on our own validation sets and not scored on the dev set.
```

Submitted: U

```text
The fourth and last candidate is the submitted Track 3 model: the third one with 4 instead of 8 experts per token and no further training. It met the same condition and replaced the third. We chose the number 4 on our own validation sets, by a rule written down before any answer of the third candidate with fewer experts was scored, and no version with fewer than 8 experts per token had been scored on the dev set. When we wrote the rule, we knew the results of the second candidate with fewer experts on our own validation sets. And the limits in that rule took a dev score into account: from the aggregate dev score of the third candidate we worked out how much one expert fewer is worth in the Track 3 score. We had first proposed this version with 6 experts. We changed it to 4, loosened one of its limits (see (8)) and approved the limits for it after seeing its results on our own validation sets and before its dev score. A version that was trained further did not qualify in time and was not scored on the dev set.
```

**C-4, end of the Track 2 paragraph in (7).** The passage from "So the submitted Track 2 model" to the end of the paragraph.

Submitted: rc5, N2 was not scored on the dev set

```text
So the submitted Track 2 model is the 9B model that we chose on 2026-12-16. The same recipe on data with the 7 new datasets did not meet our limits on our own validation sets in time and was not scored on the dev set.
```

Submitted: rc5, N2 was scored on the dev set and did not pass

```text
The same 9B recipe on data with the 7 new datasets met our limits on our own validation sets and was scored once on the dev set. It missed our limits there, so the submitted Track 2 model is the 9B model that we chose on 2026-12-16.
```

Submitted: N2

```text
The same 9B recipe on data with the 7 new datasets met our limits on our own validation sets. It was scored once on the dev set, had to reach at least the score of the 9B model that we had chosen on 2026-12-16, and replaced it. It is the submitted Track 2 model.
```

## 5. What changed against the present draft, and why

W = /home/prachh/work/mmbu.

| # | Change of meaning | Why | Record |
|---|---|---|---|
| 1 | Track 3 is the mixture-of-experts model instead of the 0.8B average: questions 5, 8, 9 and Text A | X replaced the 0.8B average on 2026-12-22, X2 replaced X on 2026-12-23; X2 was uploaded that day | larger addendum, section 5; W/eval_x2/gate/X2/final.json; progress.md, 2026-12-23 11:40 |
| 2 | Question 8, Track 3: the active count first, the stored total after it; 4 per token for X3 and U | wording approved by the user on 2026-12-20 20:15; only the numbers for X3 and U are new | draft, note below its table; MoE addendum, section 5b |
| 3 | Question 5, Track 2: 7c56f18f... instead of 1c2a0213... | corrected model card texts, same weights | W/release/text_pass_20261222/CHANGES.md and its upload log |
| 4 | Text A lists the training steps, the pruning, the averaging and, for X3 and U, the 4 experts per token | the 0.8B sentence on "three such runs" is no longer true | the packages' README.md; x3 addendum, X3-3 |
| 5 | Texts A (X3) and B (N2): 962,509 examples, 464 entries, about 262 datasets, 459 of 464 in the overlap, 125,553 metadata examples, 4 entries from 3 datasets with their papers' validation images, the 7 new datasets by name | data version v9.6a | W/scratch/v96_prep/round/V96A_VERIFIED.json; the packaging code's own count |
| 6 | Text B for rc5: no change | every fact still holds | W/release/rc5_t2_9b_v94_mlp |
| 7 | Text C, opening: dev scores shaped recipes, "some limits of our own rules and the choice of models, in the ways listed in (1), (7) and (8)", instead of "only through the comparisons of finished checkpoints in (1)" | the old sentence is too narrow: dev scores also entered estimates and the limits for 4 experts per token | overhaul plan of 2026-12-19, section 1; W/scratch/xp_t3/x3/design/plan.md, section 2 |
| 8 | Text C (1): how many models were scored | asked for; the draft gave no number | W/logs/dev_access.log |
| 9 | Text C (1): some models were scored on the dev set before any test on our own validation sets | already in the new model card text | worktree x3-pkg, package/model_card.py, 32abdb9d |
| 10 | Text C (1): also the number of malformed replies was used | it is one of the limits at the dev look | overhaul plan, section 5, B6 (c) |
| 11 | Text C (1): "averaging several runs" instead of "three runs"; the mixture-of-experts model replaced the 0.8B later | an average of four was adopted on 2026-12-21 | overhaul plan, section 9; W/eval_v95/gate/F1/final.json |
| 12 | Text C (1): dev scores also helped to estimate which further changes were worth trying | the plans since 2026-12-19 compute expected gains from aggregate dev scores | overhaul plan, sections 1 and 3; x3 addendum, "Why" and X3-5 |
| 13 | Text C (1): how the image types and the 7 new datasets were chosen | wording approved for this case on 2026-12-21; the sentence on licences, splits and label sets is from compliance section 2 | newdata addendum, NA-9; docs/compliance.md, section 2 (e) |
| 14 | Text C (1): the counting experiment that was not adopted | compliance section 2 (e) says that this use is disclosed in Text C | overhaul plan, D2; W/eval_v95/gate/C1/prelook.json |
| 15 | Text C (7), new: which candidates were scored since 2026-12-18 and what decided | the main use of dev scores since the draft | gates F1, X, X2, G1, G5, 27B |
| 16 | Text C (7): the limit waived for X, and a pointer to the limit loosened for U | the first is promised in the exception itself; the second is needed because U was tested against a limit changed after its results | larger addendum, sections 3 to 5; x3 addendum, X3-1 and X3-4, commits 2a52fe1 and e836d6e |
| 17 | Text C (7), X3 and U: a dev score had a part in the limits for 4 experts per token, and we knew X's results with fewer experts when we wrote the rule | true, and already in the model card text of X3 and U | W/scratch/xp_t3/x3/design/plan.md, section 2; progress.md, 2026-12-23 09:04; package/model_card.py in x3-pkg; README.md of U's package, "How this model was chosen" |
| 18 | Text C (7): the 27B that was tried | it missed our limit on unseen datasets; no dev look | W/scratch/larger_models/judge27/gate/prelook.json |
| 19 | Text C (8), new: which of our own rules changed, when, and what we knew then | asked for in the task for this proposal; question 16 asks about the dev set, so the number of candidates scored there and the end of "dev never selects, it only guards" are named too | overhaul plan, section 10, and lines 350 (at most two dev looks for Track 3) and 580 (dev only guards); MoE addendum, U4 with its item (3) (one more Track 3 dev look), and section 4, X8 (a); bases addendum, E2, E5 and E6 (approved 2026-12-20 09:35; E5 not met: progress.md, 2026-12-21 08:30); newdata addendum, NA-1, NA-3 and NB6 (no margin, because there is no ood_v3 set: newdata-v96, tools/v96/AMENDMENTS.md); larger addendum, sections 1, 2, 6; 27B addendum, table, LA-1, LA-2, LA-5 and Approval; judge27/gate/prelook.json; x3 addendum, table, X3-1, X3-4 and Approval, commit e836d6e |

Unchanged and checked: only the stock Qwen3.5-9B was scored on the dev set, on the earlier copy (log of dev accesses; the 27B's planned look, which included the stock models, was never taken). The shares in (6), 30% and 56%, hold for both data versions. Items (2) to (6) are word for word the approved ones.

## 6. Open points for the user

1. **Approve or change this proposal.** Until then the draft stays in force.
2. **4 experts per token and our own rule.** `docs/compliance.md` section 2 forbids tuning on the dev set and allows dev scores for choosing checkpoints and data. For X3 and U, X2's aggregate dev score had a part in the limits for the number of experts per token. The number itself was chosen on our own validation sets. The guide says "checkpoint or data selection only". The text discloses it. Decide whether that is enough before X3 or U is submitted; asking the organizers is the safe way.
3. **The organizers' own words on 4 experts per token.** On file is only your message of 2026-12-23 11:44 ("[they have no issue]"). Their written answer of 2026-12-20 was about the model with 3.4B active parameters. Please get their words on file before X3 or U is submitted. For X2 this is not needed.
4. **The changed base for Track 3.** Their "Yes to all" of 2026-12-20 covers the base model, the size limits and the active count. That the Step-1 answer may change rests on the organizers' sentence as you relayed it on 2026-12-20 10:13, which you decided to count as written.
5. **Attestation (question 17).** Only the POC can give it. Read points 2 and 3 and `docs/compliance_incidents.md` first.
6. **E-mail (question 2):** the POC's address as on the Step-1 form. The Submission Guide asks for the POC's Google account.
7. **Code repo (question 6):** empty now, or a link. The guide says that high-scoring teams will be asked for it.
8. **Publication.** Our own rule (compliance section 10) is public at least 48 hours before the deadline: by 2026-12-29 23:59 PST = 2026-12-30 08:59 CET. The draft's internal target is Dec 29. I found no 48-hour rule in the Submission Guide or the brief; both ask for a public, ungated repo.
9. **Older commits become public too.** Both repos hold earlier models and earlier model cards in their history, some with the split sentence that was corrected on 2026-12-22. Decide whether that is acceptable or whether the final model goes into a repo without that history. A new repo would change questions 4 and 5.
10. **How much of (8) to keep.** The question asks only how the dev set was used. I recommend keeping (8): it is short for what it says, and hides nothing. Leaving it out would not make the rest untrue, except that (7) would then not say that some limits were changed.
11. **A small test run is not in the counts.** On 2026-11-26 a run named smoke_08b was read once by the scoring script, after only 40 image reads. It looks like a technical test on a few items. I could not check which model it used without opening the quarantine. The draft's own record says that the stock 0.8B was never scored on the dev set. To settle it before submission, you or an authorized sanity script should read only the model path in that run's meta.json. If it was the stock 0.8B, add to (1), after "on the earlier copy only": ", and the stock Qwen3.5-0.8B once in a small technical test" (check the number of items first). If it was one of our own checkpoints that is already among the 46, the counts stay. If it was one that is not, raise the number of Track 3 models in the C-1 sentence by one (46 to 47, or 47 to 48) and add inside its brackets: "; one was scored only in a small technical test".
12. **Space for the last uploads.** The private storage (100 GB, 67.5 GB used) has room for X3 (22.9 GB) or N2 (about 19 GB), not for both, unless old files are removed or the plan is upgraded.
13. **After the last upload,** replace the Hugging Face token, as planned.
14. **Only if U is submitted: its model card must say the same as the form.** Text C says that we departed twice from our limits. U's card names only the waived cut-off limit, not the changed limit of U itself. Before its final texts are written, add one sentence to "How this model was chosen" (made by `moe_choice()` in package/model_card.py, worktree x3-pkg), for example: "We had first proposed the version with 6 experts, with a largest allowed loss of 0.35 points on one of our own validation sets (accuracy and metadata score together); after seeing that 6 experts lost 0.35 points there and 4 experts 0.39, and before any dev score of either, we changed the proposal to 4 experts and the limit to 0.73 points."
15. **The date of the change of dev copies.** The approved words in (1), "our copy of 2026-10-03 (3,147 items) until 2026-12-05", are kept. They are not exact in one point: on 2026-12-07 at 01:33 and 01:36 the scoring script read the stored replies of six Track 3 models on the old copy again. All six had been scored on it before, so the counts do not change. If you want it exact, add after "(3,107 items)": "; on 2026-12-07 we read stored replies of six models on the earlier copy once more".

## 7. Before submitting (replaces the file check in the draft)

- Track 3, X2: the repo root holds the 21 files of `FREEZE_FINAL_20261223_x2.json` and `.gitattributes`. X3 or U: 21 files, by their own freeze.
- Track 2, rc5: the 20 files of rc5 with the three corrected texts, listed in the same freeze under `corrected_texts_in_the_repos`, and `.gitattributes`. The package folder named there still has the old texts.
- Check Text C against the log of dev accesses once more after the last dev look, and the counts in question 8 against the final package.

<!--
WHERE THE NUMBERS COME FROM (computed or read on 2026-12-23; W = /home/prachh/work/mmbu)
- 46 Track 3 models, 9 of them on both copies, 1 reduced-vocabulary copy; 10 Track 2 models, 1 on both copies; so 10 on both: distinct run names whose pass1.jsonl dev_score.py read, W/logs/dev_access.log (same rule as look.py for Track 3; "_t2_" for Track 2; stock_qwen3.5_9b and smoke_08b counted apart). The first Track 3 dev reads since Dec 18: soup_t3_08b_f1, sft_t3_q36moe72_v94_heal, sft_t3_q36moe72_v94_heal_x2; no Track 2 run after 2026-12-16. 47 and 11 = one more run each.
- 3,147 and 3,107 items, dates of the two copies: approved draft.
- 3,393,496,432 / 2,890,179,952 active and 11,446,560,112 stored; 9,409,813,744 for rc5: counted from the headers of the safetensors files of the three packages (routed experts 9,059,696,640 stored; active = total - routed x (1 - k/72)). 127,961 rows: the shape of embed_tokens and lm_head; 248,320: README.md.
- 72 of 256 experts, 184 removed, 4,096 and 512 training rows, four criteria: README.md of X2's package, change 2 (256 - 72 = 184).
- 2 epochs (steps 1 and 3), 1 epoch (step 4), 1,125 steps, 6 snapshots, weight 1/7: trainer_state.json and args.json of the three runs under W/ckpt; README.md, changes 3 to 5; larger addendum, section 9.
- 14 rows, one factor per layer: README.md of U's package, change 6. 10,256 steps, 5 snapshots from step 5,128: x3 addendum, X3-3 and the X3-RECIPE line; the run is still training.
- 950,900 / 455 / about 255 / 450 of 455 / 124,039 / 3 entries from 2 datasets: README.md and TRAINING_DATA.md of X2's package (fetus_framework_plane, fetus_framework_structures, imagetaad) and the approved draft.
- 962,509 / 464 / about 262 / 459 of 464 / 125,553 / 11,609 / 7 datasets / 4 entries: the packaging code run for this proposal, output in a temporary folder (W/scratch/xp_t3/x3/packaging/disclose.py facts and, in newdata-v96, tools/v96/pkg/disclosures.py facts; same result), and V96A_VERIFIED.json. The fourth entry is bbbc041_malaria, a third dataset. 3,020 + 2,579 + 1,898 + 1,749 + 1,035 + 897 + 431 = 11,609.
- 30% and 56%: counted over all rows of W/sft/v94/full.jsonl and W/sft/v96a/full.jsonl against eval/harness_replica/prompts.py: 289,788 of 950,900 and 293,346 of 962,509 with the answer-format text (30.48% both); 528,178 and 534,713 with the system prompt or its first sentence (55.55% both).
- 1 cut-off reply of 14,204: larger addendum, section 3. Waived 2026-12-22 12:27:26, dev look 12:50:59 to 12:58:12 (dev_access.log).
- 5 of about 14,200: 27B addendum, LA-2 (15:45:08) and the change of 19:59:07 for metadata answers; N2: newdata-v96, tools/v96/AMENDMENTS.md A6 and A9. 2 of 14,204; at most three looks; two of nine datasets: x3 addendum, table and X3-4.
- Averages of three and five 9B runs not adopted: W/eval_v95/gate/G1 and G5 prelook.json; the 0.8B counting model: C1/prelook.json; 27B: judge27/gate/prelook.json, 2026-12-23 07:51:37, no look taken.
- Second MoE model allowed at 12:21:03, the first one's record written at 12:18:13 and first read after that: larger addendum, section 2. Its limits: section 6, commit 90e5385 at 13:17; training launched 15:34:59.
- Rule for K written 09:15, limits proposed 09:21:58, result for 4 experts with the factor 10:20, approved 11:38:10, training from 12:18:37: x3 addendum and progress.md.
- Bases: E1 to E11 approved 2026-12-20 09:35 (progress.md); E5 allowed Qwen3.6-35B-A3B for Track 2 under four conditions, NO-GO on 2026-12-21 08:30; E6 dropped the 27B; the lead asked of a new Track 2 base was 0.010 (E2), for the 27B 0.005 and 0 (LA-2).
- X with 6, 5, 4, 3 and 2 experts on MSV-ID: progress.md, 2026-12-23 09:04, before the rule for K (09:15).
- U: 6 experts and 0.35 base points (0.8 T + 0.2 C) on MSV-ID in commit 2a52fe1 (09:21:58); 4 experts with the factor lost 0.39 (10:20); 4 experts and 0.73 in commit e836d6e (10:22:16). Both limits are break-even losses at X2's dev base: plan.md, section 2, table.
- 27B: only the proxy bar failed, -4.25 points with all nine datasets (prelook.json, 07:51:37); -4.30 from the two datasets: progress.md, 2026-12-23, and x3 addendum, X3-4 point 3.
- Number of candidates and use of dev scores in (8): overhaul plan, line 350 ("At most two dev looks") and line 580 ("dev never selects, it only guards"); approved 2026-12-19 23:38. One more Track 3 look: MoE addendum, U4 (3), approved with E2 on 2026-12-20 09:35; at least the score of the model before: X8 (a) there, larger addendum, section 6 (X2), x3 addendum, X3-4 point 7. Track 2: lead of 0.010 for a new base (E2), 0.005 and 0 for the 27B (LA-2); N2: NB6, margin 0 against rc5 because OOD_V3 is ABSENT (AMENDMENTS.md; n_gate.py, DEV_NEED_BLIND).
- X2 with 6 experts, own sets: -0.35 on MSV-ID, 1 cut-off reply: W/scratch/xp_t3/topk/result2_0947.txt; progress.md, 2026-12-23 09:48.
- 2026-12-07, old copy: W/logs/dev_access.log, 01:33:53 to 01:36:14: sft_t3_08b_v91, _d2 and _d3, kd_t3_08b_v91, sft_t3_2b_v91_d2 and _d3.
- 21 and 20 files: listing of the two packages.
-->
