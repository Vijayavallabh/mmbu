# Track 3: a MoE model with fewer experts per token (X3): APPROVED (proposed 2026-12-23 09:21:58, approved 11:38:10 CET)

**Status: APPROVED by the user on 2026-12-23 11:38:10 CET (see Approval). Nothing was trained and no dev look was taken before; only technical tests of at most 40 steps.**
Source: W/scratch/xp_t3/x3/design/plan.md (three analyses and a judge, 2026-12-23 09:25 CET). W = /home/prachh/work/mmbu. K = experts used per token.

**Why.** S = (0.8 T + 0.2 C) x (4.66e9 / P)^0.1 with P = active parameters. X2, the best Track 3 model (S 0.4716 on dev), uses 8 of its 72 experts per
layer for each token. One expert fewer saves 125,829,120 active parameters. Measured on MSV-ID without training (X, every verdict present): with 6 experts
the base changes by +0.05 points, with 5 by -0.30, with 4 by -0.93, with 3 by -2.82, while the size factor rises by 0.77, 1.19, 1.62 and 2.07%.

**What changes in our own rules** (earlier files are not edited; gates quote them):

| Rule | Where | Change for X3 only |
|---|---|---|
| NA-2: v9.6a is used only by N3 and N2, no MoE training on it | newdata addendum, NA-2 | X3 trains on v9.6a |
| One improved MoE model (X2), no further one | larger addendum, section 2 | one more: X3 |
| At most three Track 3 dev looks (F1, X and X2 took them) | bases E2, newdata NA-3 | one more look, the fourth and last |
| Proxy bar over all nine datasets | larger addendum, section 6 | two chance-level datasets are left out |
| Cut-off replies: at most X's number (1) | larger addendum, section 6 | at most 2 of 14,204 |

## X3-1. Candidates and the look
- **X3**: X2 trained once more with K below 8 on v9.6a. K is fixed by rule X3-2 before the training.
- **U**, the fallback: X3's start model as it is (X2 with the chosen K and form), nothing trained. *Changed 2026-12-23 10:30, before the user's answer:* U was
  X2 with K = 6. Its own-set results and those of the new U were known by then (X3-2, result); no dev number of either exists.
- **One dev look in all.** X3 takes it. U takes it only if X3 misses a bar before the look or is not finished in time. If X3 fails at the look, X2 stays
  and U gets no look. No retry with another K, seed or snapshot.

## X3-2. The rule for K (written 2026-12-23 09:15, before any answer of X2 with fewer experts was scored)
- At each K the better form on the MSV-ID base counts: plain, or with one factor per layer on the experts' output (arXiv 2612.13386), multiplied into the
  existing down_proj weights. No new parameter, no custom code.
- K = 6 is allowed if its base is at most 0.8 points below X2 on MSV-ID. From 6 to 5 and from 5 to 4 only while the step loses at most 0.4 base points on
  MSV-ID and at most 1.0 T point on MSV-new and on the proxy of bar 3. K = 3 and lower are out. If K = 6 does not qualify, X3 is not trained.
- Code: W/scratch/xp_t3/x3/design/judge_src/decide_k.py. Own sets only.
- **Result (2026-12-23 10:20): K = 4 with the factor** (W/scratch/xp_t3/x3/K_CHOSEN, rule_output.txt). Untrained, against X2 with 8, on our own sets:

| K, form | Base, MSV-ID | S on that set | MSV-new T | Proxy of bar 3 | Counting |
|---|---|---|---|---|---|
| 6, plain | -0.35 | +0.32% | -0.64 | +0.16 | -1.44 |
| 5, plain | -0.41 | +0.67% | -0.48 | +0.00 | not measured |
| 5, factor | -0.15 | +1.00% | -0.54 | -0.16 | -0.29 |
| 4, plain | -1.11 | +0.19% | -0.37 | -0.08 | not measured |
| **4, factor** | **-0.39** | **+1.12%** | +0.05 | +0.32 | -1.44 |

  Points; the 95% half-widths are about 0.5 to 0.7 (MSV-ID), 0.9 (MSV-new), 0.8 (proxy) and 3 (counting). K = 4 with the factor: every reply parsed, none cut off.
  Active parameters 2,890,179,952 in the package, size factor 1.0489 against 1.0322.

## X3-3. Recipe
- Start: X2's untrimmed export with the chosen K (and the factor, if the rule picks it). Data: sft/v96a/full.jsonl, 962,509 rows, sha256 7f1cf26e417b...
- Trained: TRAINABLE=moe_heal (experts' gate/up, routers, shared experts' gate/up; 6,129,582,080 parameters), cross-entropy only, no teacher.
- 10,256 steps (about 2 epochs), one pack of 16,384 tokens per GPU, GPUs 0, 1, 2 and 7. Rate 1e-5 after a warm-up of 308 steps, falling to 5e-6 at step
  5,128, then constant. AdamW 0.9 / 0.95, weight decay 0, clip 1.0, ZeRO-3, BF16, seeds 44.
- X3 is the plain average of the snapshots at steps 5,128, 6,410, 7,692, 8,974 and 10,256. X2 is not in it. No snapshot is scored or picked.
- Latest start Wed 23 Dec 20:00, else Thu 24 Dec 20:00, else dropped. One automatic resume, one more by hand after a reboot. Not all steps by
  Fri 25 Dec 12:00: X3 is dropped. No average of fewer snapshots.

## X3-4. Bars (reference X2, the same items, each model's own active count; point estimates decide, 95% ranges are reported)
1. MSV-ID Pass 1 and Pass 2 each at least X2 - 1.0 point.
2. MSV-new Pass 1 at least X2 - 2.0.
3. Proxy Pass 1 without firat_lumbar_mri_stenosis_grade and garden_femoral_neck_ct (1,232 of 1,930 items) at least X2 - 1.0. The full proxy is
   reported. Reason, older than X3: both were named as chance level on 2026-12-22 (larger addendum, section 8). X2 is right on 17% and 26% there, always
   naming the most common label would give 33% and 46%. They gave -4.30 of the 27B's -4.25 points today, which is known; X3 has no result yet.
4. Counting slice M1 at least X2 - 3.0.
5. Pass 1 parsed at least 0.997, Pass 2 all that were not cut off, no grader-directed text, at most 2 cut-off replies of 14,204.
6. Dry runs with vLLM 0.32.0 on one H100 at 0.92 and 0.90, at most 10 s per question; at most 4B active and 12B total, recounted on the package.
7. Then the dev look: S at least X2's S (exact comparison); S without counting items at least X2's - 0.0157; at most 5 malformed Pass 1 replies.
- The held-out items of the seven new datasets are reported, not a bar. U meets the same bars and is dropped if it loses more on MSV-ID than its break-even on dev
  (0.73 base points at K = 4; it was 0.35 for K = 6).
- Cutoffs: export Sat 26 Dec 00:00, dev look Sat 26 Dec 12:00, private upload Sun 27 Dec 12:00 with the user's approval. Otherwise X2 stays.

## X3-5. Expected (simulation on judged inputs, made before the result of X3-2)
X3 replaces X2 with a probability of about 0.62 to 0.67; S then about 0.478; average gain over all outcomes about +0.004. The measured start point at K = 4 is
better than the simulation assumed (-0.39 instead of about -0.9 base points). U, if it is needed: S about 0.475 to 0.477.

## Approval
- **Approved.** The user, 2026-12-23 11:38:10 CET: "yes to both, upload the improved MoE model and train tonight". The question was: "Two things are still waiting
  for your OK: shall I upload the improved MoE model to our private Track 3 repo now, and train the version with 4 experts tonight under the five rule changes from my
  earlier message?" The five changes are those of the table above, listed in that earlier message (09:24:02); the message with the question (10:22:34) named the setting
  (4 experts with the factor) and the changed fallback (exactly this untrained model instead of the one with 6 experts).
- The rules in force are the text at e836d6e, unchanged since: X3-1 to X3-5.
- X3-GATE: {"approved": ["X3-1", "X3-2", "X3-3", "X3-4", "X3-5"], "at": "2026-12-23T11:38:10+01:00", "words": "yes to both, upload the improved MoE model and train tonight"}

- **GPUs changed before the launch, by the user's offer** (2026-12-23 11:44:09 CET): "utilize gpus 3-6 if you want right now". The training runs on GPUs 3, 4, 5 and 6 instead of
  0, 1, 2 and 7 (X3-3), so it does not wait for N2. Everything else in X3-3 stays: four GPUs, the same packs, steps, rates and seeds. The recipe line below names the new GPUs; its
  first version is in commit 7076587.
- **The count of active parameters** for fewer experts per token: the user relayed at 11:44:31 CET that the organizers "have no issue" (docs/office_hours_log.md).

X3-RECIPE: {"run": "sft_t3_q36moe72_v96a_k4_x3", "start_model": "/home/prachh/work/mmbu/ckpt/x3_start_k4", "k": 4, "form": "factor", "teacher": null, "data": "/home/prachh/work/mmbu/sft/v96a/full.jsonl", "data_sha256": "7f1cf26e417b09760a20fa0b322ace4f789d43a2da992f796d6ac3edb3fa4473", "steps": 10256, "gpus": "3,4,5,6", "learning_rate": 1e-05, "lr_scheduler": "warmup_stable_decay", "lr_scheduler_kwargs": {"num_stable_steps": 0, "num_decay_steps": 4820, "min_lr_ratio": 0.5}, "warmup_ratio": 0.03, "seed": 44, "data_seed": 44, "save_steps": 1282, "snapshots": [5128, 6410, 7692, 8974, 10256], "average": "uniform, of the five snapshots: weight 1/5 each; the start model is not in it"}
