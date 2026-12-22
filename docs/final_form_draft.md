# MMBU final submission form: draft answers (one form per track; due 2026-12-31 23:59 PST)

**Status: DRAFT for the user.** The point of contact (POC) submits.

**Not the final submission yet.** The user wrote on 2026-12-18: 'this is not our final submission'.
- The packages below are the current candidates. Better models may replace them before Dec 31, and then rows 4, 5 and 8
  and Texts A and B follow the new models.
- The team has one member, the user, who is the POC.

Both v9.4 gates have decided, and both replace their safe candidates:
- Track 2, decided 2026-12-16 20:38: sft_t2_9b_v94_mlp.
- Track 3, decided 2026-12-17 16:55: soup_t3_08b_v94.

The final packages are release/rc5_t3_08b_v94_ascii and release/rc5_t2_9b_v94_mlp, frozen in
release/FREEZE_FINAL_20261218.json; the safe v9.3s packages stay as fallbacks. Answers marked **USER** need the user's
input.
- The rc5 packages are the rc4 packages of 2026-12-17 with re-generated model cards (README.md and TRAINING_DATA.md),
  so the cards match Texts A and B below (user decision 2026-12-18 15:57).
- The weights and every other file are byte-identical to rc4's.
- rc4 and FREEZE_FINAL_20261217.json stay unchanged as the previous freeze.

The form is "MMBU Final Submission", https://docs.google.com/forms/d/1o_2ajuVmissCQX3SSjxq9UDlXHnKNdLcebWk12qPgEo/viewform.
It was read on 2026-12-16 at about 01:45 CET:
- It has 17 questions and no sections.
- It did not require Google sign-in when read; signing in only saved progress. The Submission Guide still says to submit
  "signed in with the POC's Google account", so the POC signs in with that account for both forms.
- It collects no e-mail automatically; question 2 asks for the POC's e-mail.
- Its description says: "please **submit one form per track** ... only one model can be submitted to a track".

Before submitting each form:
- Two tracks: the Submission Guide (Step 1) says "Multiple tracks require approval", and brief rule 2 allows several
  tracks "if registration is approved". The user wrote on 2026-12-18: 'the approval is just the Google form filling'.
  Our Step-1 Google form of 2026-12-10 declared both tracks (docs/step1_form_draft.md), and the final form is
  submitted once per track. No separate e-mail is needed (docs/organizer_email_2026-12-18.md, not sent).
- The POC submits one response per track, signed in with the POC's Google account (Submission Guide).
- The model must be on a public, ungated Hugging Face repo, pinned to the 40-character commit SHA given in question 5.
- It must be public at least 48 h before the deadline. Internal target: Dec 29.
- At that SHA the repo root must hold exactly the files of the frozen package, byte-identical to their sha256 values in
  release/FREEZE_FINAL_20261218.json. Nothing else may be there except the .gitattributes file that Hugging Face
  creates. Track 3 has 16 files; Track 2 has 20, including the four weight shards and model.safetensors.index.json.
  - These cover what the Submission Guide requires: `mmbu_eval.yaml` and `MMBU_EVAL.md` at the root; .safetensors
    weights only, with no .bin, .pt, .pth, .ckpt or .pkl file; and the config, tokenizer, processor and chat-template
    files that offline evaluation needs.
  - They also cover our own `README.md` (model card), `LICENSE`, `LICENSE.base-model` and `TRAINING_DATA.md`.
  - Both packages pass validate --final with 0 errors.

| # | Question (verbatim; * = required) | Track 3 form | Track 2 form |
|---|---|---|---|
| 1 | Team Name * | Mithrl | Mithrl |
| 2 | Point of Contact (Email) * | **USER**: the POC's e-mail, as on the Step-1 form | same |
| 3 | Track for Submission * | Track 3: Efficient Inference | Track 2: Medically Fine-Tuned Model |
| 4 | HuggingFace Model Repo * | jvv7/mithrl-mmbu-track3 (created 2026-12-18, private until the user makes it public, ungated) | jvv7/mithrl-mmbu-track2 (created 2026-12-18, private until the user makes it public, ungated) |
| 5 | Full 40-character commit SHA * | The commit of the model finally chosen. Current candidate (rc5, uploaded privately and verified 2026-12-18, not designated): 0c2ba535383cb2c4454a285393f0819a7c762128 | Current candidate (rc5, uploaded privately and verified 2026-12-18, not designated): 1c2a021365f70c36261ef349b574bfc9bf6c4ac2 |
| 6 | Code repo link (optional but will be needed if finalist) | **USER** decision. Proposed: leave it empty now (the GitHub repo is private) and give the organizers access if we are finalists | same |
| 7 | Model License * | CC BY-NC-SA 4.0 | CC BY-NC-SA 4.0 |
| 8 | Total Parameters * | 729,738,304 (soup_t3_08b_v94, release/rc5_t3_08b_v94_ascii, recounted 2026-12-17 and again on rc5 2026-12-18: the v9.4 trim keeps the same 127,961 tokens; dense, active = total; vision encoder included, tied embedding counted once) | 9,409,813,744 (sft_t2_9b_v94_mlp, release/rc5_t2_9b_v94_mlp, recounted 2026-12-16 and again on rc5 2026-12-18; dense, active = total; vision encoder included) |
| 9 | Track 2/3 Base Model HuggingFace | Qwen/Qwen3.5-0.8B | Qwen/Qwen3.5-9B |
| 10 | Eval Runner * | vLLM (`runner: vllm` in mmbu_eval.yaml) | vLLM |
| 11 | If transformers, what version | (empty: the runner is vLLM) | (empty) |
| 12 | Does the model need custom code (trust_remote_code) * | No | No |
| 13 | I attest mmbu_eval.yaml and MMBU_EVAL.md are in the repo at this SHA * | I agree, after checking that the HF repo lists both files at that SHA | same |
| 14 | If over 27B, paste the API key here (we will reach out with more details) | (empty: both models are under 27B; no key is ever pasted) | (empty) |
| 15 | Training data sources: pretraining, fine-tuning, synthetic, distillation, teacher models * | text A below | text B below |
| 16 | How was the public MMBU set used? * | text C below | text C below |
| 17 | I attest I have follow all rules for the MMBU Challenge to the best of my knowledge * | **USER**: the POC's own attestation | same |

> **If the Track-3 MoE X_P is adopted and designated (approved wording, user 2026-12-20 20:15 CET):** Q8 for Track 3 reads "3,393,496,432 (active parameters at inference, the count the organizers use as P: 'Total parameters at inference time are how many are active!', Discord 2026-12-20); stored weights 11,446,560,112 in total: 72 of 256 routed experts per layer, 8 per token, 1 shared expert (MMBU_EVAL.md)"; if the box takes only a number, 3393496432, with the stored total and the expert configuration in MMBU_EVAL.md, the model card and Q15. The counts are recounted on the final artifact. The rc5 / C1 / F1 dense entries keep the dense wording above.


## Text A: question 15, Track 3

> Pretraining and continued pretraining: none by us; the base model is Qwen/Qwen3.5-0.8B (Apache-2.0) as released by
> Qwen. Fine-tuning: supervised fine-tuning on 950,900 examples rendered from the labels and documentation of 455
> dataset entries, which come from about 255 public biomedical image datasets (larger datasets are split into entries,
> for example by task, organ, tissue, modality or image channel). We used the official training split wherever a source
> defines one, with exceptions stated per entry in TRAINING_DATA.md: 4 datasets also contribute labelled images that
> their published split does not list, and the released training data of 3 entries (from 2 datasets) includes their
> papers' validation images, which we trained on. Some official training sets also contain images that other datasets use for evaluation, and we trained on some of
> those: official validation or test images of ISIC 2017 in the ISIC 2018 (Tasks 1 and 2) and ISIC 2019 training sets
> (we removed most of the ISIC 2016 test images from these two sets, but not all, and some were trained on), possibly
> up to three ISIC 2017 validation images in the ISIC 2016 training set, and Cholec80 training videos that are
> validation videos of other datasets derived from Cholec80. TRAINING_DATA.md in the model repo lists every entry with its
> licence, split, holdout and attribution. Known overlap with MMBU: by our own mapping, 450 of the 455 entries are or
> may be MMBU source datasets, including every non-commercially licensed entry and the two sources that the MMBU paper
> and the challenge brief name (Bone-Marrow-Cytomorphology and BBBC048); we can send the per-entry mapping. Every
> training image was hash-checked against the public MMBU dev set, and a match removed its whole patient, case, slide
> or video. The submitted weights
> are a uniform average of three such fine-tuning runs that differ only in seed and data order; unused vocabulary rows
> were then removed. Synthetic: part of the question wording comes from paraphrases of our question templates
> generated with Qwen/Qwen3.5-35B-A3B-FP8 (Apache-2.0). Answers are the datasets' own labels, except that the 124,039
> image-metadata examples take their answers from each dataset's documented properties, using the MMBU paper's
> metadata terms where it has one; rationales are fixed template sentences. Distillation: none. Teacher models: none.

**Track 3 decided 2026-12-17 16:55:** the v9.4 soup (soup_t3_08b_v94) replaces the safe soup; Text A above carries its
numbers. The gate picked the soup, so the averaging sentence stays.

## Text B: question 15, Track 2

> Pretraining and continued pretraining: none by us; the base model is Qwen/Qwen3.5-9B (Apache-2.0) as released by
> Qwen. Fine-tuning: supervised fine-tuning of only the language model's MLP gate and up projections (every other
> weight is the base model's, unchanged) on 950,900 examples rendered from the labels and documentation of 455 dataset
> entries, which come from about 255 public biomedical image datasets (larger datasets are split into entries, for
> example by task, organ, tissue, modality or image channel). We used the official training split wherever a source
> defines one, with exceptions stated per entry in TRAINING_DATA.md: 4 datasets also contribute labelled images that
> their published split does not list, and the released training data of 3 entries (from 2 datasets) includes their
> papers' validation images, which we trained on. Some official training sets also contain images that other datasets use for evaluation, and we trained on some of
> those: official validation or test images of ISIC 2017 in the ISIC 2018 (Tasks 1 and 2) and ISIC 2019 training sets
> (we removed most of the ISIC 2016 test images from these two sets, but not all, and some were trained on), possibly
> up to three ISIC 2017 validation images in the ISIC 2016 training set, and Cholec80 training videos that are
> validation videos of other datasets derived from Cholec80. TRAINING_DATA.md in the model repo lists every entry with its
> licence, split, holdout and attribution. Known overlap with MMBU: by our own mapping, 450 of the 455 entries are or
> may be MMBU source datasets, including every non-commercially licensed entry and the two sources that the MMBU paper
> and the challenge brief name (Bone-Marrow-Cytomorphology and BBBC048); we can send the per-entry mapping. Every
> training image was hash-checked against the public MMBU dev set, and a match removed its whole patient, case, slide
> or video. Synthetic: part of the
> question wording comes from paraphrases of our question templates generated with Qwen/Qwen3.5-35B-A3B-FP8
> (Apache-2.0). Answers are the datasets' own labels, except that the 124,039 image-metadata examples take their
> answers from each dataset's documented properties, using the MMBU paper's metadata terms where it has one;
> rationales are fixed template sentences. Distillation: none. Teacher models: none.

**Track 2 decided 2026-12-16 20:38:** the v9.4 9B (sft_t2_9b_v94_mlp) replaces the safe 9B; Text B above carries its
numbers. Package release/rc4_t2_9b_v94_mlp: built and independently verified 2026-12-16; dev examples added and
validate --final 0 errors on 2026-12-17. Since 2026-12-18 the final package is release/rc5_t2_9b_v94_mlp: rc4 with the
re-generated card; validate --final 0 errors.

## Text C: question 16, both tracks

Items (1) to (5) mirror docs/compliance.md section 2, allowed uses (a) to (e) (user approval of 2026-11-26). Item (6)
is the prompt text published on the dev set's card. We read it as benchmark documentation before any dev file was
opened (eval/harness_replica/prompts.py, first commit 053477a). It is not dev-set data.

> For checkpoint and data selection, decontamination, format checks, aggregate design statistics and the prompt format
> published on its card. No dev item was used for training. No prompt, decoding or image-processor setting was tuned on
> dev scores; dev scores shaped training recipes only through the comparisons of finished checkpoints in (1).
> (1) We scored our checkpoints on the public dev set: our copy of 2026-10-03 (3,147 items) until 2026-12-05, then the
> organizers' revision cf3445eb (3,107 items). We also scored the stock Qwen/Qwen3.5-9B, on the earlier copy only.
> Scoring used our replica of the official strict parser and the judge prompt published with the dev set
> (open_per_dataset_v3), run on a local judge model (Qwen/Qwen3.5-35B-A3B-FP8), with our own prompt for the metadata
> fields. We used only aggregate scores (overall and per task type, modality, medical domain and metadata field),
> alongside our own validation sets. We used them to choose among checkpoints, including checkpoints of different
> recipes whose winners we then re-trained on the final data: Qwen3.5-0.8B rather than Qwen3.5-2B or a third-party
> 0.8B derivative for Track 3, averaging three runs, no distillation stage, and for Track 2 training only the MLP gate
> and up projections. We also used them to decide which datasets to add and in what order, and to find weak areas,
> which we then investigated and tested on our own validation sets. The stock 9B's score served only as a reference.
> Per-item predictions stayed in a quarantine, apart from the three examples in (5).
> (2) Perceptual hashes of the dev images removed near-duplicate images from our training data.
> (3) Early on (2026-10-04) we computed aggregate statistics of the dev set with no per-item text: image sizes, shapes
> and file formats, JPEG quality, the share of images with overlays and their colours and styles, number of answer
> options, question length, the share of questions that begin with "Context:", and task-type shares. They set defaults
> of how our own training images and questions are rendered (image size: no training image is stored above 512 px on
> its longest side; JPEG quality; overlay colours and styles; the mix of question wrappers) and the number of answer
> options in our internal validation questions. The 512 px cap itself was set a day earlier, from the organizers'
> public evaluation code, which pads images to 512 px, and the image-size counts printed in its public notebook; the
> dev statistic removed our remaining 5% share of larger stored images. Later, the image-size statistic also set the
> image sizes of one internal validation test.
> (4) We ran parse and format checks of our outputs.
> (5) MMBU_EVAL.md shows three dev items with our model's exact outputs, as the Submission Guide asks.
> (6) Our training prompts reuse, verbatim, the prompt format published on the dev set's card: 30% of training examples
> carry its answer-format instructions (which include the example answers "glioblastoma" and
> "effusion, cardiomegaly"), and 56% use its system prompt or that prompt's first sentence as their system prompt. No
> dev item, image or answer was used.
> Apart from that published format text, no dev label, option, question text or metadata value entered our training
> data, question templates or training prompts.

## Open points for the user

- **Text C item (3): DECIDED by the user on 2026-12-16 at 10:14 CET: 'keep the Text C wording and disclose it in
  full'.**
  - Text C is submitted as written above, for both tracks.
  - The Submission Guide asks how the dev set was used "(checkpoint or data selection only)", and the organizers' FAQ
    allows "checkpoint or dataset choice".
  - Our use of the dev set's aggregate statistics to set rendering defaults goes beyond both phrases, though no
    per-item content was used. It is compliance section 2 (a), allowed since 2026-10-03 and applied 2026-10-04
    (feature_list.json feat-011), and it is disclosed in full rather than folded into those phrases.
  - (Corrected 2026-12-16: the first draft named the statistics but not their use.)
- **Text C item (1): CORRECTED on 2026-12-18 at 08:33 CET.** The user forwarded a side agent's note saying the sentence
  must be corrected before submission. The earlier wording read: "We scored our checkpoints and the stock base models
  on the public dev set (revision cf3445eb) with the official strict parser and judge." The files show otherwise:
  - Only the stock Qwen3.5-9B was scored on dev, and only on our copy of 2026-10-03 (3,147 items, scored 2026-11-26;
    logs/dev_scores/stock_qwen3.5_9b.json). The stock 0.8B was never scored on dev.
  - Checkpoint and data decisions before 2026-12-05 used that October copy, not cf3445eb.
  - The judge was ours, not the organizers'. Our local Qwen3.5-35B-A3B-FP8 ran the dev set's published answer-judge
    prompt (open_per_dataset_v3, verbatim, eval/harness_replica/scoring.py) and our own metadata-field prompt
    (eval/harness_replica/official_score.py).
  - Found by the read-only fact check of 2026-12-18 (workflow wf_5538947b-b13), and independently by a side agent.
- **Form-wide check: fixes APPLIED on 2026-12-18. The user approved at 15:33 CET ('go ahead and apply the confirmed
  fixes').**
  - A read-only check of every claim in the draft (workflow wf_f69d8094-4f1: three checkers, each followed by a
    skeptic) upheld 1 must-fix and 11 should-fix problems. All 12 are applied. The 16 optional ones are not, except the
    small precision edits shown in the proposal: 'continued pretraining', the removed vocabulary rows, 'apart from the
    three examples in (5)' and 'training prompts'.
  - Texts A and B:
    - a known-overlap-with-MMBU statement (brief rule 6; the must-fix);
    - the split exceptions;
    - metadata answers come from each dataset's documentation, not its labels;
    - 455 entries from about 255 datasets.
  - Text C:
    - item (6): the card's prompt format in our training prompts;
    - dev comparisons of finished checkpoints shaped the recipes we kept;
    - aggregates per task, modality, domain and field, used also to order the data waves and find weak areas;
    - item (3) names the 512 px image-size default and the 'Context:' statistic.
  - Preamble: the two-track approval, the POC's Google sign-in and the exact file set at the SHA.
- **'Organizer TSV' traced (2026-12-18; a side agent's question, forwarded by the user).** MMBU_PLAN.md line 40
  says 'Organizer images are mostly ≤512 px (measured on one organizer TSV)'.
  - That figure is the organizers' own count, printed in the stored outputs of their public notebook
    (github.com/dcunhrya/MMBU-vlm-eval, notebooks/run_all-gemma.ipynb): 1,768 images, 28 of them wider or taller
    than 512 px.
  - A planning research agent read those outputs on 2026-10-02 (21:46 UTC; session 9ed99de2, workflow
    wf_94e02ca1-c97). We never downloaded or measured that TSV.
  - With the code's pad_to_512, it set the 512 px storage cap of the first commit (053477a, 2026-10-03). The dev
    statistic of 2026-10-04 only removed the 5% share of larger stored images.
  - Text C item (3) now says so.
- The two-track entry (feat-004): resolved by the user on 2026-12-18 ('the approval is just the Google form filling').
  The Step-1 form declared both tracks; submit the final form once per track.
- Questions 4 and 5:
  - The repos are created on the user's account jvv7 (2026-12-18, private): jvv7/mithrl-mmbu-track3 and
    jvv7/mithrl-mmbu-track2.
  - Open: the upload, only with the user's approval; making the repos public, the user's action, at least 48 h before
    the deadline; and the commit SHA of the model finally chosen.
- Whether to name the code repo (question 6).
- The POC's e-mail and attestation (questions 2 and 17).
- Review of texts A to C.
