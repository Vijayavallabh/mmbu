# Addendum: the largest permitted models, for both tracks (2026-12-22)

**Why.** The user, 2026-12-22 about 11:15 CET: "I always want you to prefer finetuning larger models for both tracks
permissible". This document collects what that changes. Everything else in the earlier plans and addenda stands, and no
pinned or quoted section is edited. Evidence: /home/prachh/work/mmbu/scratch/larger_models/ (rules.md, economics.md,
track3.md, model27.md).

## 1. Track 2: a dense 27B, Qwen/Qwen3.8-27B (replaces decision E6, "drop")
- **Approved so far: the training only.** The user, 2026-12-22 about 11:31 CET: "yes, start the 27B run on GPUs 3-6 once the
  test passes". Terms: the short training test passes; the user's model server on GPUs 3-6 is then stopped; the run uses
  sft/v94; the GPUs go back by Thu Dec 24 12:00 CET at the latest and the server is restarted; the 27B is submitted only if
  it wins.
- The coordinator asks the user again before the start if the stock 27B scores more than 6 points above the stock 9B on our
  own sets.
- **Not approved yet:** the rules for choosing between the 27B and rc5, any dev look, any adoption, any upload. They are
  sent to the user before any result of the 27B exists.

## 2. Track 3: one improved MoE model, X2 (changes "no retries with another keep count, seed, criterion or dataset")
- The user, 2026-12-22 12:21:03 CET: "yes to both, keep UAAL and allow one improved MoE model". The second part answers "one improved
  version of the MoE model under those limits".
- **The limits**, committed at 2026-12-22 11:54:01 CET (79dcb6d, progress.md), before X's record existed:
  > "If X is not passed, a second MoE candidate X2 may be trained once, only if exactly one bar failed and the miss is: a
  > proxy lead of at least +1.0 T; or a dev base at most 1.0 point short; or MSV-ID or MSV-new at most 1.0 point past its
  > margin. X2 meets X's bars unchanged, against N3 if N3 was adopted, else F1. If X passed, X2 may be trained once and
  > replaces X only if it scores at least X's S in one dev look and stays within X's own-set margins. X2 is exported by Sat
  > Dec 26 00:00 and uploaded by Sun Dec 27 12:00, or dropped."
- If X fails at its own dev look, N3 gives up its dev look to X2: there is no fourth Track-3 look.
- After a clear miss there is no X2.
- N3 may be decided with four runs, so that the 27B, N2 and X2 come first.
- **Timing, stated openly.** The limits were committed at 11:54:01. X's unattended gate wrote its record at 12:18:13. The
  user's answer came at 12:21:03, 2 min 50 s later. Neither the user nor the coordinator had read the record by then: the
  coordinator's first read of it followed the answer.

## 3. X's result (2026-12-22 12:18:13 CET, pinned gate, before any dev look): NOT_PASSED
- Passed against rc6 (F1): X1 MSV-ID Pass 1 +3.28 (CI +2.33..+4.25) and Pass 2 +0.47; X2 MSV-new +2.09; X3 proxy +3.63 T
  (CI +2.07..+5.18; bar +2.0); X4 counting slice +7.78; X7 dry runs (0.025 s per question, 78.0 GiB peak).
- **Failed X5 only: one truncated reply** (the bar is zero). Of 14,204 replies on our own sets, one reached 4,096 tokens: the
  Pass-2 metadata reply for rxrx1_cell_type-c2066571b0882e60, which repeats a list of stains.
- By the limits of section 2 this miss does **not** allow an X2: a format miss is not one of the three kinds named there.
- Its packaging chain stood down (SKIPPED). No dev look was taken, and nothing was uploaded.
