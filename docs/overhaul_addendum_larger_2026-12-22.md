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

## 4. Exception: X takes its planned dev look (committed before the look)
- **The user, 2026-12-22 12:27:26 CET:** "yes, make the exception and let it take the dev look". The question had been: "Shall I make this one
  exception and let the MoE model take its planned look at the public dev set?", with X's results of section 3, the strict
  alternative (keep the rule) and the drawback stated: a rule fixed in advance is bent after seeing X's own-set results. No
  dev number of X exists at this commit.
- **What is relaxed:** X5's "zero truncated replies", for the one recorded reply of section 3 and nothing else.
- **What stays:** X8 exactly as docs/overhaul_addendum_moe_2026-12-20.md section 4 states it, against R = F1 (rc6): (a) S_X >=
  S_R; (b) S without counting items >= R's - 0.0157; (c) malformed Pass-1 replies <= R's + 2 sqrt(4.4 x R's), at least 5. One
  look, on snapshot cf3445eb, with the same dev job and P = active parameters. It is the look already planned for X, so
  Track 3 stays within its three looks.
- **Records:** the pinned gate's record of NOT_PASSED stays untouched and the gate is not re-run. The exception writes its
  own records in eval_moe/gate/X_exception/.
- **If X8 passes:** X becomes the Track-3 candidate and rc6 the fallback, N3 is dropped unread, and X is packaged and
  uploaded privately (MOE D4(i)). Designation stays the user's.
- **If X8 fails:** rc6 stays and N3 goes ahead. X5's miss counts as waived for section 2's limits, so an X2 is allowed only
  if X's dev base is the single miss and is at most 1.0 point short.
- **Disclosure:** Text C's item on model choice says that one internal format rule was waived, after its result was seen, for
  one truncated reply of 14,204.

## 5. Outcome of the exception (2026-12-22 12:58:34 CET): X PASSED
- The one dev look ran on GPU 0 from 12:49 and was decided by the gate's own X8 code. Record:
  eval_moe/gate/X_exception/X/final.json (sha256 cd9df5719649); authorization prelook.json (sha256 7c30c53132b6). The pinned gate's record
  stays NOT_PASSED (X5).
- X8: (a) S_X 0.4698 >= S_R 0.4620; (b) without counting items +0.0044 (bar -0.0157); (c) 1 malformed Pass-1 reply (bound 24;
  rc6 has 11). Dev base: X 0.4551, rc6 0.3838.
- **Consequences, as fixed in section 4:** X (Qwen3.6-35B-A3B pruned to 72 experts per layer, heal 42; 3,393,496,432 active,
  11,446,560,112 total) is the Track-3 candidate and rc6 the fallback. N3 is dropped unread: no N3 run is launched. X is
  packaged and uploaded privately (MOE D4(i)). Section 2 allows one X2, which replaces X only if it scores at least X's S in
  one dev look and stays within X's own-set margins.
- Text C must disclose the waived format rule.

## 6. X2, the improved MoE model: rules fixed before any of its results
- The user, 2026-12-22 13:10:23 CET: "start the improved MoE model on the free GPUs/clear out the server gpus if required".
- **What it is.** X healed again with a teacher: run 1 (sft_t3_q36moe_v94_nr, our own fine-tuned Qwen3.6-35B-A3B before
  pruning) gives soft targets on the same sft/v94 rows. No new data and no outside text enter. The teacher is named in the
  training-data disclosure.
- **Teacher check, once.** Run 1 is scored on Pass 1 of the proxy (1,930 unseen_v92 rows) and of MSV-ID with X's protocol,
  filters and judge, over two GPUs. If it leads X by at least 1.0 T point on either set, X2 is distilled. If it does not, there
  is no loss to recover: nothing is distilled, and the user decides what follows. (The other option, continuing X on v9.6a, is
  excluded by NA-1 and NA-2.) This replaces the line of E2 that run 1's proxy T is "never" read "for a Track-3 choice": X is
  decided, so the number can no longer touch it.
- **Recipe.** Start point, epochs, learning rate, loss weights and seed are added below and committed before the training
  starts. X2 is trained once; one resume after a crash is allowed.
- **Bars.** Section 2 says that X2 replaces X "only if it scores at least X's S in one dev look and stays within X's own-set
  margins". Read with X as the reference, before any dev look:
  - MSV-ID Pass 1 and Pass 2 each at least X - 1.0 (paired); MSV-new Pass 1 at least X - 2.0.
  - Proxy at least X - 1.0. X3's lead of 2.0 points made up for a smaller size factor; X2 has X's.
  - Counting slice M1 at least X - 3.0.
  - Format: X5's parse rates and no grader-directed string. Truncated replies: at most X's own number (1 of 14,204).
  - X7's dry runs as for X, and the limits of 4B active and 12B total on the packed model.
  - Then one dev look: S at least X's S; S without counting items at least X's - 0.0157; malformed Pass-1 replies at most
    X's + 2 sqrt(4.4 x X's), minimum 5.
- **If X2 misses anything, X stays the candidate.** X's packaging and private upload go ahead now and do not wait for X2.
- **Cutoffs** (section 2): exported by Sat Dec 26 00:00, uploaded by Sun Dec 27 12:00, or dropped.
- **GPUs.** X2 trains on GPUs 1, 2 and 7. N2 follows on the same GPUs; its latest start (Thu Dec 24 08:00) is unchanged. The
  27B has GPUs 3-6 and GPU 0. The user's server is stopped only when a checked run is ready to use its GPUs.

## 7. The 27B run: start (adds to section 1)
- The user, 2026-12-22 13:38:28 CET: "I sent the message to Ryan, don't wait for his answer". The question to the organizers
  is whether they evaluate both our 26.12B model and the 27.36B stock base from Hugging Face, without an API, and whether naming
  the new base in the final form is enough. If the answer is no, the run is stopped and the user's server restarted.
- The user, 2026-12-22 13:45:49 CET: "start the 27B even if the gap is over 6 points". This replaces section 1's second
  point: the stock 27B's strength no longer holds up the start. It is measured and reported all the same.
- **GPUs 3-6 plus our own GPU 0.** On four GPUs the recipe leaves only about 1.3 GiB per GPU, on five about 11 GiB (smoke test,
  scratch/larger_models/smoke.md). Global batch 5 packs and 8,100 steps for 2 epochs (rc5: 3 packs, 13,500 steps), at rc5's
  learning rate 1e-5. Everything else is rc5's recipe on sft/v94.
- Still approved: the training only. The rules for choosing between the 27B and rc5 go to the user before any result of the
  27B exists; no dev look, adoption or upload without that approval.

## 8. X2's teacher check (2026-12-22 14:00 CET): no distillation
- Run 1 against X on Pass 1, X's protocol, filters and judge (scratch/xp_t3/x2/teacher_check/teacher_check.json, sha256 4108b3243288):
  proxy -3.78 T points (6.58 against 10.36; 95% -5.18 to -2.44), MSV-ID -0.10 (73.41 against 73.52; 95% -0.82 to +0.60).
- By section 6's rule there is no loss to recover: **nothing is distilled, and the user decides what X2 becomes.** The options are
  compared in scratch/xp_t3/x2/options/. No X2 training starts before the user's answer and a committed recipe.
- What it says about X: the second training stage (experts' gate/up, router, shared expert's gate/up) did more than repair the
  pruning. It improved unseen datasets over the unpruned run 1.
- **Correction (2026-12-22 14:20 CET).** The last point above is not supported. Two of the proxy's nine datasets
  (firat_lumbar_mri_stenosis_grade, garden_femoral_neck_ct) give 69 of X's 73 extra right answers over run 1, and on both, neither
  model matches the labels better than chance (kappa about 0); only the default answer differs. On the other seven datasets X
  leads by +0.32 points (95% -0.73 to +1.38). Stage 2 repaired the pruning; nothing shows that it improved unseen datasets. The
  decision stands: run 1 does not lead X, so nothing is distilled. The proxy is a weak measure for small differences between
  any two models (scratch/xp_t3/x2/options/evidence.md).

## 9. Recipe for X2 (proposed 14:20; approved by the user 2026-12-22 14:25:56 CET; nothing was trained before)
- Compared: a fresh start from the pruned original model, one more epoch, one more epoch with averaging, a second heal, and no
  X2 (three analyses and an independent judge, scratch/xp_t3/x2/options/judge.md).
- **Recommended:** X trained for one more epoch on sft/v94 at a constant low rate (4.33e-6, 3% warm-up, seed 43, GPUs 1, 2, 7,
  6,750 steps, X's trainable parameters, no teacher). Six snapshots, every 1,125 steps. X2 is the plain average of X and the six
  snapshots (weight 1/7 each). No snapshot is scored or picked.
- Judged odds: 0.42 that it replaces X, about +0.3% of S on average over all outcomes. "No X2" is almost as good, so X2 may not
  delay N2 by more than about an hour: launch by Tue 17:00, else after N2's training and by Wed 20:00, else dropped.
- Section 6's bars, the one dev look and the cutoffs stay. "Trained once" then covers one run and its average with X.
- **Approved.** The user, 2026-12-22 14:25:56 CET: "yes, train the improved MoE model this afternoon", in answer to "Want me to train the
  improved MoE model this way on GPUs 1, 2 and 7 this afternoon?" (one more pass at a low learning rate, averaged with six
  snapshots and the current model).
- **The complete recipe, fixed now:**
  - Start point: X's export (ckpt/sft_t3_q36moe72_v94_heal/export), new optimizer state. Trained parameters: TRAINABLE=moe_heal,
    as in X's heal. Everything else is frozen.
  - Data: sft/v94/full.jsonl unchanged (950,900 rows, sha256 1245c328..., 20,251 packs). Loss: cross-entropy only, no teacher.
    --router_aux_loss_coef 0.001 stays, as for X, where it had no effect.
  - One epoch, 6,750 steps, 3 packs of 16,384 tokens per step, no accumulation. Learning rate 4.33e-6 for every trained tensor,
    constant after a 3% linear warm-up (constant_with_warmup).
  - AdamW, betas 0.9 / 0.95, weight decay 0, gradient clip 1.0, ZeRO-3. SEED = DATA_SEED = 43.
  - Six snapshots, at steps 1,125, 2,250, 3,375, 4,500, 5,625 and 6,750. X2 is the uniform average (1/7 each, float64 mean,
    written as BF16) of X's export and the six snapshot exports, then verified like X's export.
  - No snapshot is scored or picked, the weights are not tuned, and the last snapshot is no fallback.
  - One training, one resume after a crash. If the 6,750 steps are not completed or the average fails its verification, X2 is
    dropped. A 40-step test with two saves must pass first; its weights are not used.
- **Pack count, corrected before the launch.** With data seed 43 the same rows pack into 20,250 blocks, not 20,251. The rows, the data hash
  and the 6,750 steps are unchanged.
- **Checked** (2026-12-22 15:29 CET, independent, PASS): chain x2-avg f379ae38 with a 40-step test on GPUs 1, 2 and 7 that was killed and resumed, and
  gate x2-gate a5cabac9 (209 tests). The machine-readable recipe, which the gate compares with the run:

X2-RECIPE: {"run": "sft_t3_q36moe72_v94_heal_x2", "start_model": "/home/prachh/work/mmbu/ckpt/sft_t3_q36moe72_v94_heal/export", "teacher": null, "steps": 6750, "epochs": 1, "learning_rate": 4.33e-06, "lr_scheduler": "constant_with_warmup", "warmup_ratio": 0.03, "seed": 43, "data_seed": 43, "gpus": 3, "snapshots": [1125, 2250, 3375, 4500, 5625, 6750], "average": "uniform, of X and the six snapshots: weight 1/7 each"}
