# Both final forms, for your approval (2026-12-23)

**Status: waiting for your approval. Nothing was submitted, uploaded or made public.** The approved draft, `docs/final_form_draft.md`, stays in force until you approve this text.

Track 3 submits X3, the mixture-of-experts model with 4 experts per token. Track 2 submits rc5, the 9B model of 2026-12-16. Part 1 holds both forms. Part 2 is for you: what changed, and what only you can do. Part 3 is needed only if X3 is not submitted.

# Part 1. The forms

Submit one form per track: https://docs.google.com/forms/d/1o_2ajuVmissCQX3SSjxq9UDlXHnKNdLcebWk12qPgEo/viewform. Texts A, B and C are in grey boxes, one line per paragraph. The form's text boxes were not tested for a length limit: Text A has 4,454 characters, Text B 2,322, Text C 10,378.

## Track 3 form

| # | Question | Answer |
|---|---|---|
| 1 | Team Name * | Mithrl |
| 2 | Point of Contact (Email) * | **[BLANK, you: your e-mail as on the Step-1 form]** |
| 3 | Track for Submission * | Track 3: Efficient Inference |
| 4 | HuggingFace Model Repo * | jvv7/mithrl-mmbu-track3 |
| 5 | Full 40-character commit SHA * | 8860c47511535b06cfcb1d179bc0616999a67605 (X3, uploaded privately on 2026-12-24 at 20:22 and compared file by file; a later upload changes it) |
| 6 | Code repo link (optional but will be needed if finalist) | (empty; **you decide**) |
| 7 | Model License * | CC BY-NC-SA 4.0 |
| 8 | Total Parameters * | 2,890,179,952 (active parameters at inference, the count the organizers use as P: 'Total parameters at inference time are how many are active!', Discord 2026-12-20); stored weights 11,446,560,112 in total: 72 of 256 routed experts per layer, 4 per token, 1 shared expert (MMBU_EVAL.md)<br>If the box takes only a number: 2890179952 |
| 9 | Track 2/3 Base Model HuggingFace | Qwen/Qwen3.6-35B-A3B |
| 10 | Eval Runner * | vLLM |
| 11 | If transformers, what version | (empty) |
| 12 | Does the model need custom code (trust_remote_code) * | No |
| 13 | I attest mmbu_eval.yaml and MMBU_EVAL.md are in the repo at this SHA * | I agree (first look at the repo at that commit: both files must be listed) |
| 14 | If over 27B, paste the API key here (we will reach out with more details) | (empty; never paste a key) |
| 15 | Training data sources: pretraining, fine-tuning, synthetic, distillation, teacher models * | Text A |
| 16 | How was the public MMBU set used? * | Text C |
| 17 | I attest I have follow all rules for the MMBU Challenge to the best of my knowledge * | **[you: your own attestation]** |

Use only the head of the repo in question 5. The commit numbers changed on 2026-12-24 and 2026-12-25, when superseded weights were deleted with the user's approval: 0bba6d00, 233d31a4 and f42ed0f5 no longer exist, and the emptied commits of the older versions hold no weights.

### Text A: question 15, Track 3

```text
Pretraining and continued pretraining: none by us; the base model is Qwen/Qwen3.6-35B-A3B (Apache-2.0) as released by Qwen, a mixture-of-experts model with 256 routed experts per layer. Fine-tuning: supervised fine-tuning on 962,509 examples rendered from the labels and documentation of 464 dataset entries, which come from about 262 public biomedical image datasets (larger datasets are split into entries, for example by task, organ, tissue, modality or image channel). We used the official training split wherever a source defines one, with exceptions stated per entry in TRAINING_DATA.md: 4 datasets also contribute labelled images that their published split does not list, and the released training data of 4 entries (from 3 datasets) includes their papers' validation images, which we trained on. For one of these entries, BBBC041, images of the paper's time-course holdout may be among the training images too, because the release does not mark them. Some official training sets also contain images that other datasets use for evaluation, and we trained on some of those: official validation or test images of ISIC 2017 in the ISIC 2018 (Tasks 1 and 2) and ISIC 2019 training sets (we removed most of the ISIC 2016 test images from these two sets, but not all, and some were trained on), possibly up to three ISIC 2017 validation images in the ISIC 2016 training set, and Cholec80 training videos that are validation videos of other datasets derived from Cholec80. TRAINING_DATA.md in the model repo lists every entry with its licence, split, holdout and attribution. Known overlap with MMBU: by our own mapping, 459 of the 464 entries are or may be MMBU source datasets, including every non-commercially licensed entry and the two sources that the MMBU paper and the challenge brief name (Bone-Marrow-Cytomorphology and BBBC048); we can send the per-entry mapping. Every training image was hash-checked against the public MMBU dev set, and a match removed its whole patient, case, slide or video. 11,609 of these examples come from 7 datasets that we added in December: UAAL (clinical subset), BBBC041, GastroHUN, the human blastocyst dataset of Kromp et al., the prostate tissue microarrays of Arvaniti et al., MILK10k and DERM12345. The submitted model was made in these steps. Steps 1 to 4 used 950,900 of the examples, from 455 of the entries; step 7 used all 962,509. (1) Supervised fine-tuning of every weight except the routed experts, which stayed the base model's (2 epochs). (2) Pruning: in every layer we kept 72 of the 256 routed experts and removed the other 184; the router still sent each token to 8 experts. The kept experts were chosen from routing statistics of 4,096 of our own training examples, passed through the model of step 1. The selection method was chosen among four by the loss on 512 other training examples. No evaluation data was used for this. (3) Supervised fine-tuning of only the kept experts' gate and up projections, the routers and the shared experts' gate and up projections (2 epochs). (4) The same training as in step 3 for one more epoch at a low constant learning rate. We kept a snapshot of the weights every 1,125 steps, 6 in all. (5) The model of step 3 and the 6 snapshots of step 4 were averaged uniformly; no snapshot was scored, chosen or left out. (6) Each token now goes to 4 routed experts instead of the base's 8. To make up for this, the down projections of the kept experts were multiplied by one factor per layer, measured on 14 of our own training examples (after arXiv 2612.13386). Nothing was trained in this step, and it adds no parameters and no custom code. (7) Supervised fine-tuning of the same parameters as in step 3, now with 4 experts per token (10,256 steps, about 2 epochs). We kept 5 snapshots of the weights, from step 5,128 on. (8) The submitted weights are the uniform average of these 5 snapshots, without the model of step 6; no snapshot was scored, chosen or left out. Unused vocabulary rows were then removed (248,320 to 127,961 rows). Synthetic: part of the question wording comes from paraphrases of our question templates generated with Qwen/Qwen3.5-35B-A3B-FP8 (Apache-2.0). Answers are the datasets' own labels, except that the 125,553 image-metadata examples take their answers from each dataset's documented properties, using the MMBU paper's metadata terms where it has one; rationales are fixed template sentences. Distillation: none. Teacher models: none.
```

## Track 2 form

| # | Question | Answer |
|---|---|---|
| 1 | Team Name * | Mithrl |
| 2 | Point of Contact (Email) * | **[BLANK, you: your e-mail as on the Step-1 form]** |
| 3 | Track for Submission * | Track 2: Medically Fine-Tuned Model |
| 4 | HuggingFace Model Repo * | jvv7/mithrl-mmbu-track2 |
| 5 | Full 40-character commit SHA * | 7c56f18f04c947d0d48874e74f9708802791078b |
| 6 | Code repo link (optional but will be needed if finalist) | (empty; **you decide**) |
| 7 | Model License * | CC BY-NC-SA 4.0 |
| 8 | Total Parameters * | 9,409,813,744 (dense, active = total; vision encoder included)<br>If the box takes only a number: 9409813744 |
| 9 | Track 2/3 Base Model HuggingFace | Qwen/Qwen3.5-9B |
| 10 | Eval Runner * | vLLM |
| 11 | If transformers, what version | (empty) |
| 12 | Does the model need custom code (trust_remote_code) * | No |
| 13 | I attest mmbu_eval.yaml and MMBU_EVAL.md are in the repo at this SHA * | I agree (first look at the repo at that commit: both files must be listed) |
| 14 | If over 27B, paste the API key here (we will reach out with more details) | (empty; never paste a key) |
| 15 | Training data sources: pretraining, fine-tuning, synthetic, distillation, teacher models * | Text B |
| 16 | How was the public MMBU set used? * | Text C |
| 17 | I attest I have follow all rules for the MMBU Challenge to the best of my knowledge * | **[you: your own attestation]** |

### Text B: question 15, Track 2

```text
Pretraining and continued pretraining: none by us; the base model is Qwen/Qwen3.5-9B (Apache-2.0) as released by Qwen. Fine-tuning: supervised fine-tuning of only the language model's MLP gate and up projections (every other weight is the base model's, unchanged) on 950,900 examples rendered from the labels and documentation of 455 dataset entries, which come from about 255 public biomedical image datasets (larger datasets are split into entries, for example by task, organ, tissue, modality or image channel). We used the official training split wherever a source defines one, with exceptions stated per entry in TRAINING_DATA.md: 4 datasets also contribute labelled images that their published split does not list, and the released training data of 3 entries (from 2 datasets) includes their papers' validation images, which we trained on. Some official training sets also contain images that other datasets use for evaluation, and we trained on some of those: official validation or test images of ISIC 2017 in the ISIC 2018 (Tasks 1 and 2) and ISIC 2019 training sets (we removed most of the ISIC 2016 test images from these two sets, but not all, and some were trained on), possibly up to three ISIC 2017 validation images in the ISIC 2016 training set, and Cholec80 training videos that are validation videos of other datasets derived from Cholec80. TRAINING_DATA.md in the model repo lists every entry with its licence, split, holdout and attribution. Known overlap with MMBU: by our own mapping, 450 of the 455 entries are or may be MMBU source datasets, including every non-commercially licensed entry and the two sources that the MMBU paper and the challenge brief name (Bone-Marrow-Cytomorphology and BBBC048); we can send the per-entry mapping. Every training image was hash-checked against the public MMBU dev set, and a match removed its whole patient, case, slide or video. Synthetic: part of the question wording comes from paraphrases of our question templates generated with Qwen/Qwen3.5-35B-A3B-FP8 (Apache-2.0). Answers are the datasets' own labels, except that the 124,039 image-metadata examples take their answers from each dataset's documented properties, using the MMBU paper's metadata terms where it has one; rationales are fixed template sentences. Distillation: none. Teacher models: none.
```

## Text C: question 16, the same on both forms

```text
For checkpoint and data selection, decontamination, format checks, aggregate design statistics and the prompt format published on its card. No dev item was used for training. No prompt, decoding or image-processor setting was tuned on dev scores; dev scores shaped training recipes, some limits of our own rules and the choice of models, in the ways listed in (1), (7) and (8).
(1) We scored our checkpoints on the public dev set: our copy of 2026-10-03 (3,147 items) until 2026-12-05, then the organizers' revision cf3445eb (3,107 items). In all we scored 47 Track 3 models and 11 Track 2 models (single checkpoints and averages; one is a copy of another checkpoint with a reduced vocabulary), 10 of them on both copies, and some of them before any test on our own validation sets. A technical test of the scoring script on 40 dev images on 2026-11-26 is not in these counts. We also scored the stock Qwen/Qwen3.5-9B, on the earlier copy only. Scoring used our replica of the official strict parser and the judge prompt published with the dev set (open_per_dataset_v3), run on a local judge model (Qwen/Qwen3.5-35B-A3B-FP8), with our own prompt for the metadata fields. We used only aggregate scores (overall and per task type, modality, medical domain and metadata field, and the number of malformed replies), alongside our own validation sets. We used them to choose among checkpoints, including checkpoints of different recipes whose winners we then re-trained on the final data: Qwen3.5-0.8B rather than Qwen3.5-2B or a third-party 0.8B derivative for Track 3 (the mixture-of-experts model in (7) replaced it later), averaging several runs, no distillation stage, and for Track 2 training only the MLP gate and up projections. We also used them to decide which datasets to add and in what order, to find weak areas, which we then investigated and tested on our own validation sets, and to estimate which further changes were worth trying. For the final Track 3 model we also added 7 public datasets of image types in which aggregate dev scores and dev item counts per modality and medical domain, together with our own training mix, showed the largest coverage gaps; the dev score changes that followed two earlier additions informed how large each new dataset could be. Within those image types we chose the datasets by their licences, splits and label sets and by our own training mix. The amounts came from our own caps, not from dev shares, and we checked the change on our own validation sets, including held-out items of the new datasets. Aggregate dev scores and item counts per task type also led us to train an average of 0.8B runs on more counting questions. It missed our limits on our own validation sets, was never scored on the dev set, and no submitted model was trained on that data. The stock 9B's score served only as a reference. Per-item predictions stayed in a quarantine, apart from the three examples in (5).
(2) Perceptual hashes of the dev images removed near-duplicate images from our training data.
(3) Early on (2026-10-04) we computed aggregate statistics of the dev set with no per-item text: image sizes, shapes and file formats, JPEG quality, the share of images with overlays and their colours and styles, number of answer options, question length, the share of questions that begin with "Context:", and task-type shares. They set defaults of how our own training images and questions are rendered (image size: no training image is stored above 512 px on its longest side; JPEG quality; overlay colours and styles; the mix of question wrappers) and the number of answer options in our internal validation questions. The 512 px cap itself was set a day earlier, from the organizers' public evaluation code, which pads images to 512 px, and the image-size counts printed in its public notebook; the dev statistic removed our remaining 5% share of larger stored images. Later, the image-size statistic also set the image sizes of one internal validation test.
(4) We ran parse and format checks of our outputs.
(5) MMBU_EVAL.md shows three dev items with our model's exact outputs, as the Submission Guide asks.
(6) Our training prompts reuse, verbatim, the prompt format published on the dev set's card: 30% of training examples carry its answer-format instructions (which include the example answers "glioblastoma" and "effusion, cardiomegaly"), and 56% use its system prompt or that prompt's first sentence as their system prompt. No dev item, image or answer was used. Apart from that published format text, no dev label, option, question text or metadata value entered our training data, question templates or training prompts.
(7) Choice of the final candidates, since 2026-12-18. We tested each new candidate on our own validation sets first, against limits that we had written down before we knew its results. Twice we departed from this after seeing such results: we waived one limit for one model (named below) and loosened one limit for another (named in (8)). A candidate that met the limits was scored once on the dev set, and aggregate dev scores then decided whether it replaced the model before it. Track 3: an average of four 0.8B runs replaced the average of three; it only had to be not clearly worse on the dev set. Then a mixture-of-experts model, pruned from Qwen/Qwen3.6-35B-A3B, replaced the 0.8B average, and the same model after one more epoch and averaging replaced that one. These two had to reach at least the Track 3 score of the model before them, with the size term included. The waived limit concerns the first mixture-of-experts model. It met all limits except "no cut-off reply". One of its 14,204 replies on our own validation sets, a metadata reply, ran into the token limit. We waived this limit after seeing that result and before the model's dev score. The fourth and last candidate is the submitted Track 3 model: the third one with 4 instead of 8 experts per token, trained further on data that includes the 7 new datasets. It met the same condition and replaced the third. We chose the number 4 on our own validation sets, by a rule written down before any answer of the third candidate with fewer experts was scored, and no version with fewer than 8 experts per token had been scored on the dev set. When we wrote the rule, we knew the results of the second candidate with fewer experts on our own validation sets. And the limits in that rule took a dev score into account: from the aggregate dev score of the third candidate we worked out how much one expert fewer is worth in the Track 3 score. The same model without the further training was only a fallback. It was tested on our own validation sets and not scored on the dev set.
Track 2: averages of three and of five 9B runs and a fine-tuned Qwen/Qwen3.8-27B missed our limits on our own validation sets. They were never scored on the dev set, and neither was the stock 27B. The same 9B recipe on data with the 7 new datasets met our limits on our own validation sets and was scored once on the dev set. It missed our limits there, so the submitted Track 2 model is the 9B model that we chose on 2026-12-16.
(8) Changes to our own rules. We changed some of the rules behind (7) during the work, each time before the candidate concerned had a dev score. Our plan of 2026-12-19 kept the base models and the training datasets as they were. On 2026-12-20 we allowed a new base for Track 3 and, under conditions that were not met, another base for Track 2; the same day we ruled out a 27B base. That day we also allowed a third Track 3 candidate on the dev set; the plan had allowed at most two. The plan had also said that dev scores never select a model and only guard against a worse one. We did not keep to this: each mixture-of-experts model had to reach at least the Track 3 score of the model before it, a new base for Track 2 had to lead our 9B model on the dev set, and the 9B recipe on the new data had to reach at least that model's score. We allowed new datasets on 2026-12-21 and the 27B base for Track 2 on 2026-12-22. 2026-12-22, Track 3: the waived limit in (7). We also allowed a second mixture-of-experts model, which our rules had excluded, before we had read the first one's results. Its main limits were fixed with that permission; the details were set after the first one's results, its dev score included, and before the second one was trained. 2026-12-22, Track 2: for the 27B we asked for a smaller lead over our 9B model on the dev set than the rules of 2026-12-20 did for a new base, after we had seen the stock models' results on our own validation sets. For the 27B and for the 9B recipe on the new data we allowed up to 5 cut-off replies of about 14,200 instead of none (a cut-off metadata answer counts only towards these 5), after the Track 3 model had missed the limit of none. Neither model had any result then. 2026-12-23, Track 3, for the versions with 4 experts per token: one more model, training on the new datasets, a fourth candidate on the dev set (before: at most three), and up to 2 cut-off replies of 14,204 (for the model before: 1). We also left two of the nine datasets out of our limit for unseen datasets, because our models answer them at chance level. This was the only limit that the 27B had missed, and its whole loss there came from these two datasets, which we knew by then; it had been judged with all nine, and we did not judge it again. With all nine unseen datasets, the submitted Track 3 model is 2.2 points below the model before it and would have missed the earlier limit of 1.0 point. When we made these changes we knew the third candidate's results, its dev score included; when we approved them we also knew the results on our own validation sets of the version with 4 experts before its further training. The further training had not started. For the version without further training, planned as a fallback, we had first proposed 6 experts per token and a largest allowed loss of 0.35 points on one of our own validation sets (accuracy and metadata score together). After seeing that the version with 6 experts lost 0.35 points there and the version with 4 experts 0.39, we changed the proposal to 4 experts and the limit to 0.73 points. Each limit is the loss that the smaller size makes up for at the third candidate's dev score. The version with 4 experts had no dev score then.
```

# Part 2. For you

## What changed against the approved draft, and why

1. **Track 3 is a different model.** The draft describes the average of three 0.8B runs; X3 is the last of four models that replaced it in turn. Questions 5, 8 and 9 and Text A are new.
2. **Text C admits a use of the dev set that may go too far.** The dev score of X2, the model before X3, helped to set the limits behind the choice of 4 experts per token. The guide allows the dev set for "checkpoint or data selection only", and our own rule forbids tuning on it. The number itself was chosen on our own validation sets. Text C says all this; you must decide whether that is enough.
3. **Text C (7) and (8) are new:** the candidates since December 18 and the rules we changed. The least comfortable sentence: with all nine unseen datasets, X3 is 2.2 points below X2 and would have missed the earlier limit of 1.0 point. You approved the new limit before X3 was trained.
4. **Smaller changes:** Text C (1) gives counts and names a technical test. Text A says, as the model card does, that images of BBBC041's time-course holdout may be in our training data. Track 2 is the same model with a corrected card and so a new commit.

## What only you can do

| By (CET) | What |
|---|---|
| Thu Dec 24, before the upload | **WORD's licence.** Its page says GPL-3.0 and also limits it to research. Our cards do not name it in the paragraph on copyleft; I suggest adding it to both. Decided now, only Track 2 needs an extra commit; later, both do. |
| done, Thu Dec 24 20:22 | X3 is uploaded privately, with your approval; its commit is in question 5. |
| Sat Dec 26 | Get **the organizers' own written words on 4 experts per token**. On file is only your summary. If they say no, we submit X2, with Part 3. |
| Sat Dec 26 | **Decide whether it is enough to disclose point 2 above.** The safe way is to ask the organizers in the same message. If it is not enough, we submit X2, with Part 3. |
| Sat Dec 26 | Decide whether **older commits** may become public. Removing them changes the commits in question 5. |
| Sun Dec 27 | **Allow one read of the model name of the technical test** (smoke_08b, meta.json, in the quarantine). If it was the stock Qwen3.5-0.8B or a model outside the 47, Text C (1) must say so. |
| Sun Dec 27 | **Approve these texts,** give the contact e-mail, and decide on the code repo. I suggest leaving it empty and giving access if we are finalists. |
| Mon Dec 28 12:00 | Confirm the two final commits. Nothing is uploaded after that. |
| Tue Dec 29 | **Make both repos public,** without access requests. |
| Wed Dec 30 | **Submit both forms** from your Google account, with your attestation; read `docs/compliance_incidents.md` first. The official deadline is Fri Jan 1 08:59. |
| After the last upload, latest Thu Dec 31 | **Replace the Hugging Face token.** |

Two smaller points:
- I recommend adding in Text C (1), after "(3,107 items)": "; on 2026-12-07 we read stored replies of six models on the earlier copy once more". Without it, "until 2026-12-05" is not exact. The counts stay the same.
- If another Track 2 attempt is scored on the dev set, Text C changes even if that model is not used.

# Part 3. Only if X3 is not submitted

X2 is then the Track 3 model. X3 passed its test on the dev set, so none of the X2 versions of this passage in `docs/final_form_proposal_2026-12-23.md` is true. Use the text below.

- **Question 5, Track 3:** (X2's weights were deleted from the repo on 2026-12-25 with the user's approval; a local copy exists in release/xp2_t3_q36moe72_x2_ascii and would have to be uploaded again). This holds only while that commit stays in the repo and X2's card is not changed.
- **Question 8, Track 3:** the X2 column of table 1a in `docs/final_form_proposal_2026-12-23.md`. If the box takes only a number: 3393496432.
- **Question 15, Track 3:** "Text A, X2" in the same file.
- **Question 16, both forms:** Text C with these three replacements. The rest stays.

**1. In (1),** from "For the final Track 3 model we also added 7 public datasets" to "including held-out items of the new datasets."

```text
We also prepared 7 public datasets of image types in which aggregate dev scores and dev item counts per modality and medical domain, together with our own training mix, showed the largest coverage gaps; the dev score changes that followed two earlier additions informed how large each new dataset could be. Within those image types we chose the datasets by their licences, splits and label sets and by our own training mix. The amounts came from our own caps, not from dev shares. No submitted model was trained on them.
```

**2. In (7),** from "The fourth and last candidate is the submitted Track 3 model" to the end of that paragraph.

```text
The third of these candidates, the model after one more epoch and averaging, is the submitted Track 3 model. A fourth candidate, a version of it with 4 instead of 8 experts per token, trained further on data that includes the 7 new datasets, met our limits on our own validation sets and was scored once on the dev set. It met our limits there too. We do not submit it, because the organizers did not accept 4 experts per token. We chose the number 4 on our own validation sets, by a rule written down before any answer of the third candidate with fewer experts was scored, and no version with fewer than 8 experts per token had been scored on the dev set. When we wrote the rule, we knew the results of the second candidate with fewer experts on our own validation sets. And the limits in that rule took a dev score into account: from the aggregate dev score of the third candidate we worked out how much one expert fewer is worth in the Track 3 score. The same model without the further training was only a fallback. It was tested on our own validation sets and not scored on the dev set.
```

If the reason is another one, change the words after "because". For the point on the dev set: "because a dev score had a part in the limits for the number of experts, as described below."

**3. In (8),** the sentence that begins with "With all nine unseen datasets".

```text
With all nine unseen datasets, the fourth candidate is 2.2 points below the submitted Track 3 model and would have missed the earlier limit of 1.0 point.
```

<!--
CHECKED ON 2026-12-23 (W = /home/prachh/work/mmbu)
- Texts A, B and C are assembled by a script from docs/final_form_proposal_2026-12-23.md (Text A X3; Text B rc5; Text C with C-1 "X3 or U was scored, and N2 was scored", C-2 "X3 and rc5", C-3 "X3", C-4 "rc5, N2 was scored and did not pass"). Three sentences were added: the time-course holdout in Text A, the technical test in Text C (1), the nine unseen datasets in Text C (8).
- 2,890,179,952 active, 11,446,560,112 stored, 72 of 256 experts, 4 per token: README.md and MMBU_EVAL.md of W/release/x3_t3_q36moe72_k4_v96a_ascii; param_count_text.json in its _work folder; W/release/FREEZE_FINAL_20261223_x3.json.
- Text A: 962,509 examples, 464 entries, about 262 datasets, 459 of 464, 125,553 metadata examples, 11,609 new examples from 7 datasets, 4 datasets with images outside their published split: README.md, TRAINING_DATA.md, form_numbers.md, facts.json. 950,900 in the trainings before: TRAINING_DATA.md. 455 entries: 464 less the 9 new ones. 4 entries from 3 datasets with validation images: rows fetus_framework_plane, fetus_framework_structures, imagetaad, bbbc041_malaria of TRAINING_DATA.md. Steps, epochs, snapshots, 4,096 and 512 rows, 14 rows, vocabulary rows: README.md, changes 1 to 9. Text A gives no numeric learning rate; the rates are in README.md.
- Text B: README.md and TRAINING_DATA.md of W/release/text_pass_20261222/rc5_t2_9b_v94_mlp_t2.
- 47 Track 3 and 11 Track 2 models, 9 and 1 of them on both copies: counted again from W/logs/dev_access.log at about 21:37, after N2's look (21:09:48 to 21:19:02). Technical test: 40 different images at 08:03:02, run smoke_08b read at 08:03:59 on 2026-11-26.
- 2.2 points: full_proxy -2.23 (95% -3.52 to -0.98, n 1930), W/eval_x3/gate/X3/prelook.txt; earlier limit X - 1.0: docs/overhaul_addendum_larger_2026-12-22.md, section 6.
- Part 3: block 1 is C-2 "X2 or U, and rc5" of the proposal, word for word; block 2 is new, its second half is the X3 block of C-3; all three passages occur once in Text C. X2's commit and counts: table 1a of the proposal, W/release/FREEZE_FINAL_20261223_x2.json.
- Form address: docs/final_form_draft.md. Dec 7: W/logs/dev_access.log, 01:33:53 to 01:36:14.
- X3 passed 19:53:44 (W/eval_x3/gate/X3/final.txt); N2 met every limit before the look and failed at the look (W/eval_v96/gate/N2/prelook.json, final.json).
-->
