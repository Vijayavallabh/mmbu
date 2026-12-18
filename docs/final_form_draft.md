# MMBU final submission form: draft answers (one form per track; due 2026-12-31 23:59 PST)

**Status: DRAFT for the user.** The point of contact (POC) submits.

Both v9.4 gates have decided, and both replace their safe candidates:
- Track 2, decided 2026-12-16 20:38: sft_t2_9b_v94_mlp.
- Track 3, decided 2026-12-17 16:55: soup_t3_08b_v94.

The final packages are release/rc4_t3_08b_v94_ascii and release/rc4_t2_9b_v94_mlp, frozen in
release/FREEZE_FINAL_20261217.json; the safe v9.3s packages stay as fallbacks. Answers marked **USER** need the user's
input.

The form is "MMBU Final Submission", https://docs.google.com/forms/d/1o_2ajuVmissCQX3SSjxq9UDlXHnKNdLcebWk12qPgEo/viewform.
It was read on 2026-12-16 at about 01:45 CET:
- It has 17 questions and no sections.
- It does not require Google sign-in; signing in only saves progress.
- It collects no e-mail automatically; question 2 asks for the POC's e-mail.
- Its description says: "please **submit one form per track** ... only one model can be submitted to a track".

Before submitting each form:
- The model must be on a public, ungated Hugging Face repo, pinned to the 40-character commit SHA given in question 5.
- It must be public at least 48 h before the deadline. Internal target: Dec 29.
- At that SHA the repo must hold the weights (safetensors, BF16), `mmbu_eval.yaml`, `MMBU_EVAL.md`, `README.md` (model
  card), `LICENSE`, `LICENSE.base-model` and `TRAINING_DATA.md`. Both final packages contain all of these
  (release/FREEZE_FINAL_20261217.json; validate --final 0 errors).

| # | Question (verbatim; * = required) | Track 3 form | Track 2 form |
|---|---|---|---|
| 1 | Team Name * | Mithrl | Mithrl |
| 2 | Point of Contact (Email) * | **USER**: the POC's e-mail, as on the Step-1 form | same |
| 3 | Track for Submission * | Track 3: Efficient Inference | Track 2: Medically Fine-Tuned Model |
| 4 | HuggingFace Model Repo * | **USER**: repo name pending (public, ungated) | **USER**: repo name pending (public, ungated) |
| 5 | Full 40-character commit SHA * | The HF commit of the upload, filled in after the upload is verified | same |
| 6 | Code repo link (optional but will be needed if finalist) | **USER** decision. Proposed: leave it empty now (the GitHub repo is private) and give the organizers access if we are finalists | same |
| 7 | Model License * | CC BY-NC-SA 4.0 | CC BY-NC-SA 4.0 |
| 8 | Total Parameters * | 729,738,304 (soup_t3_08b_v94, release/rc4_t3_08b_v94_ascii, recounted 2026-12-17: the v9.4 trim keeps the same 127,961 tokens; dense, active = total; vision encoder included, tied embedding counted once) | 9,409,813,744 (sft_t2_9b_v94_mlp, release/rc4_t2_9b_v94_mlp, recounted 2026-12-16; dense, active = total; vision encoder included) |
| 9 | Track 2/3 Base Model HuggingFace | Qwen/Qwen3.5-0.8B | Qwen/Qwen3.5-9B |
| 10 | Eval Runner * | vLLM (`runner: vllm` in mmbu_eval.yaml) | vLLM |
| 11 | If transformers, what version | (empty: the runner is vLLM) | (empty) |
| 12 | Does the model need custom code (trust_remote_code) * | No | No |
| 13 | I attest mmbu_eval.yaml and MMBU_EVAL.md are in the repo at this SHA * | I agree, after checking that the HF repo lists both files at that SHA | same |
| 14 | If over 27B, paste the API key here (we will reach out with more details) | (empty: both models are under 27B; no key is ever pasted) | (empty) |
| 15 | Training data sources: pretraining, fine-tuning, synthetic, distillation, teacher models * | text A below | text B below |
| 16 | How was the public MMBU set used? * | text C below | text C below |
| 17 | I attest I have follow all rules for the MMBU Challenge to the best of my knowledge * | **USER**: the POC's own attestation | same |

## Text A: question 15, Track 3

> Pretraining: none by us; the base model is Qwen/Qwen3.5-0.8B (Apache-2.0) as released by Qwen. Fine-tuning:
> supervised fine-tuning on 950,900 examples rendered from the labels of 455 public biomedical image datasets, using
> the official training split wherever a source defines one; the per-dataset list with licence, split, holdout and
> attribution is TRAINING_DATA.md in the model repo. The submitted weights are a uniform average of three such
> fine-tuning runs that differ only in seed and data order. Synthetic: part of the question wording comes from
> paraphrases of our question templates generated with Qwen/Qwen3.5-35B-A3B-FP8 (Apache-2.0); every answer comes from
> the datasets' own labels. Distillation: none. Teacher models: none.

**Track 3 decided 2026-12-17 16:55:** the v9.4 soup (soup_t3_08b_v94) replaces the safe soup; Text A above carries its
numbers. The gate picked the soup, so the averaging sentence stays.

## Text B: question 15, Track 2

> Pretraining: none by us; the base model is Qwen/Qwen3.5-9B (Apache-2.0) as released by Qwen. Fine-tuning:
> supervised fine-tuning of only the language model's MLP gate and up projections (every other weight is the base
> model's, unchanged) on 950,900 examples rendered from the labels of 455 public biomedical image datasets, using the
> official training split wherever a source defines one; the per-dataset list with licence, split, holdout and
> attribution is TRAINING_DATA.md in the model repo. Synthetic: part of the question wording comes from paraphrases of
> our question templates generated with Qwen/Qwen3.5-35B-A3B-FP8 (Apache-2.0); every answer comes from the datasets'
> own labels. Distillation: none. Teacher models: none.

**Track 2 decided 2026-12-16 20:38:** the v9.4 9B (sft_t2_9b_v94_mlp) replaces the safe 9B; Text B above carries its
numbers. Package release/rc4_t2_9b_v94_mlp: built and independently verified 2026-12-16; dev examples added and
validate --final 0 errors on 2026-12-17.

## Text C: question 16, both tracks

This mirrors docs/compliance.md section 2: allowed uses (a) to (e), user approval of 2026-11-26.

> For checkpoint and data selection, decontamination, format checks and aggregate design statistics. It was never
> used for training, and no prompt, decoding, image-processor or training setting was tuned on dev scores.
> (1) We scored our checkpoints on the public dev set: our copy of 2026-10-03 (3,147 items) until 2026-12-05, then the
> organizers' revision cf3445eb (3,107 items). We also scored the stock Qwen/Qwen3.5-9B, on the earlier copy only.
> Scoring used our replica of the official strict parser and the judge prompt published with the dev set
> (open_per_dataset_v3), run on a local judge model (Qwen/Qwen3.5-35B-A3B-FP8), with our own prompt for the metadata
> fields. We used only the aggregate scores, to choose among checkpoints and to decide which datasets to add. Per-item
> predictions stayed in a quarantine.
> (2) Perceptual hashes of the dev images removed near-duplicate images from our training data.
> (3) Early on (2026-10-04) we computed aggregate statistics of the dev set with no per-item text: image sizes, JPEG
> quality, overlay colours and styles, number of answer options, question length and task-type shares. They set
> defaults of how our own training images and questions are rendered (JPEG quality, overlay colours and styles, the mix
> of question wrappers) and the number of answer options in our internal validation questions. Later, the image-size
> statistic also set the image sizes of one internal validation test.
> (4) We ran parse and format checks of our outputs.
> (5) MMBU_EVAL.md shows three dev items with our model's exact outputs, as the Submission Guide asks.
> No dev label, option, question text or metadata value entered our training data, templates or prompts.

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
- The HF account and the two repo names (questions 4 and 5).
- Whether to name the code repo (question 6).
- The POC's e-mail and attestation (questions 2 and 17).
- Review of texts A to C.
