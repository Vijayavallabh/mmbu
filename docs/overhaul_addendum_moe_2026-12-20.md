# Addendum: Track 3 through a Mixture-of-Experts base (≤ 4B active)

Final for the user, 2026-12-20 about 05:00 CET, not yet approved. It merges four read-only studies in
/home/prachh/work/tmp/claude-1004/s/144304640479/scratchpad/overhaul/rebase/moe/ (a_rules.md, b_pruning.md,
c_training.md, d_projection_schedule.md) and applies two verification rounds; every change and its reason is in
moe_fix_log.md next to this file. Arithmetic: s_work/s_calc.py (counts, multipliers), f_work/f_joint.py (adoption
odds), f_work/f_disk.py, f_reserve.py and f_gate.py (disk), each with an _out.txt.

Tags: [S] source (file:line), [M] measured tonight, [C] computed, [J] judgment. Dev numbers are cf3445eb aggregates
(replica parser, local judge); none is hidden-set performance. "B l.N" is rebase/brief.txt (pdftotext -layout of the
repo PDF), "F l.N" the live FAQ (moe/a_work/web_faq/faq.txt), "G l.N" the Submission Guide, "OHL l.N"
docs/office_hours_log.md, "plan" docs/overhaul_plan_2026-12-19.md.

## 1. Bottom line

**1.1 What the rules allow.** Counts exclude the MTP head and include the ASCII vocabulary trim [C].

| Variant | Total / active | Brief, literally | Your reading (relay) | FAQ, literally |
|---|---|---|---|---|
| X_U: unpruned | 34,614,191,472 / 3,408,569,712 | **not allowed**: "For MoE models, submissions are limited to ≤ 12B total parameters and ≤ 4B active parameters" (B l.222-223); base sentence: see below | allowed, ×1.0318 | over "4.66B total parameters" (F l.16); ×0.818 if P = total |
| X_P: 72 of 256 experts per layer | 11,446,560,112 / 3,393,496,432 | meets the 12B cap, **but not the base sentence read literally**: its base has 35.1B total (B l.224-227) | allowed, ×1.0322 | over 4.66B if that limit covers MoEs; ×0.914 if P = total |

- **For your reading** [S]: Track 3 is "a small biomedical M-LLM with ≤ 4B active parameters" (B l.215-216), and P is
  "the submitted model's active parameter count" (B l.379-380).
- **Against it** [S]:
  - the 12B MoE cap (B l.222-223);
  - "The largest base model allowed is a 4B model", capped at 4.66B total (B l.224-227). Both variants fail it
    literally, or leave it ambiguous if "4B" means active, because pruning does not change the declared base;
  - the FAQ: "The count is total parameters at inference time" (F l.17); the final form's only parameter field is Q8
    "Total Parameters" (OHL l.25);
  - the organizers' written e-mail of 2026-12-04: "the step 1 form should be the final base model decided and you can
    update it as needed until the deadline of the form (Dec 10)" (OHL l.21, "Yes (e-mail)"). Our Step-1 base is
    Qwen/Qwen3.5-0.8B. The Guide's "You may change the base declared at registration" (G l.16) and the FAQ's "Can I
    change the base model I declared at registration? Yes." (F l.14) concern the registration base that Step 1
    replaced, not changes after Dec 10 [J];
  - a relayed Discord ruling: "the brief controls the parameter limit" (OHL l.17; relayed, not verified).
- **Your two statements are not in writing** [S][J]:
  - Dec 19, 23:47: "understand that I can basically change all the options that I have submitted in the earlier
    forms" (OHL l.26: "No (user statement; the organizer's words to be filed if available)").
  - Dec 20, 00:20: "Organizers have no issues with the changes ..." (OHL l.27). It answered a question that quoted the
    12B MoE cap and the FAQ's total-parameter wording and asked whether only active parameters count. So it supports
    your reading, for the base swap and for P = active, but the organizers' words are not on file, and what they were
    told (for example the 35.1B total) is unknown.
- **The records go further than the written evidence** [S]: OHL l.27's plan-impact column ("unpruned allowed per this
  relay"), the plan premise (plan l.16-18) and progress.md (entry 00:05-00:25) treat the relay as allowing the unpruned
  model, and the log's header gives its rulings precedence over MMBU_PLAN.md (OHL l.3). This addendum is stricter (U2). If you
  approve U2, those three records get a dated amendment, so no later agent packages or designates on the relay alone.
- **Disqualification applies to teams:** "disqualify teams that ... exceed challenge restrictions" (B l.495-498).
  Whether it would also take the Track-2 entry is unknown. Rule 12: "Official clarifications and material rule changes
  will be communicated to all registered teams" (B l.479-482), so a private waiver could later be disputed; the e-mail
  asks about this (Q4).

**1.2 Status at 04:45 CET**
- **Download finished:** Qwen/Qwen3.6-35B-A3B @345d467b, "DOWNLOAD-OK" at 00:23:59 after 69 s [M
  logs/download_qwen36_35b_a3b.log].
- **GPUs 3-6 lent by you at 00:31:** "yes, stop the vLLM server on GPUs 3-6 and restart it once our job finished".
  qwen3-235b is stopped; our reservation (pid 2050067, ~1.5 GiB per GPU) keeps your harvest loop from restarting it;
  the restart steps are in /home/prachh/work/mmbu/scratch/coordinator/moe/user_vllm/README.txt [S progress.md
  l.3187-3197].
- **Run 1 (X_U, seed 42) on GPUs 3-6:** step 4,328 of 10,124 at 04:33; 2.85-2.89 s/step between saves, ~3.05 s/step
  with saves; 39.8 GiB per GPU by torch, about 42.3 GiB by nvidia-smi plus our 1.5 GiB reservation [M
  logs/sft_sft_t3_q36moe_v94_nr.log, nvidia-smi]. It should end about 09:30 [C]. It has no export or scoring step [S
  chain_moe1.sh].
- **Disk:** run 1's checkpoint-4000 is 169.4 GB (70.2 GB weights + 99.2 GB optimizer and frozen shards); /home has
  957.5 GB free (04:43), down from 1,255 GiB at 23:43 [M].
- **GPUs 0, 1, 2 and 7** run the approved plan, untouched: _d4 (GPU 0) ends about 08:00; _d2 about 09:45, then _d3 to
  about 20:00 and G1 about 20:30 [M logs; C].

**1.3 Recommendation** [J]
- **Let run 1 finish (about 09:30).** It is X_U. It can be submitted only with the organizers' written answers to Q1
  (the base swap and the base), Q2 (the 12B cap does not apply) and Q3 (P = active).
- **Send the §5 e-mail today** (U1).
- **Designate an MoE entry only with those words in writing**, filed verbatim (U2). With the relay alone, the Track-3
  entry stays R (C1, F1 or rc5).
- **GPUs 3-6 go back to you when run 1 ends**, as lent, unless you choose U3. Keep them only if your server can stay
  down until Tue 22 about 20:00 (Wed 23 18:00 at the latest). That buys X_P, the pruned fallback for the case where the
  cap applies. X_P meets the 12B cap but not the literal base-size sentence, so it also needs Q1 and Q3 in writing.
- **Under U4, score X_U either way** once the export fix exists: about 10 GPU-h, on GPU 0 (free from Mon 21 about 04:05)
  if GPUs 3-6 are back with you. Keep eval/ and the rc5 packaging code untouched (§2.5).

**1.4 Expected outcome** [C on J priors]. Dev scale; P = active unless stated; rc5 S 0.4623; R = C1 with p 0.55, else
F1 or rc5 (task D). S and the first two probabilities come from task D and the verifier's sensitivity run
(v2_verify/xu_sens.py); the last column from f_work/f_joint.py.

| Candidate | S p10 / p50 / p90 | P(S > rc5) | P(S ≥ R), i.e. passes X8(a) | P(passes X3 and X8(a)) |
|---|---|---|---|---|
| X_P, one heal | 0.415 / 0.455 / 0.488 | 0.39 | 0.28 | 0.24 |
| X_P, soup of two heals | 0.426 / 0.465 / 0.498 | 0.55 | 0.43 | 0.39 |
| X_U if its recipe costs 0-6% (task D's prior) | 0.448 / 0.493 / 0.526 | 0.84 | 0.77 | 0.71 |
| X_U if freezing the experts costs 3-12% | 0.424 / 0.469 / 0.505 | 0.59 | 0.49 | 0.43 |
| X_U if it costs 6-18% | 0.400 / 0.446 / 0.485 | 0.30 | 0.22 | 0.18 |
| Either, if P = total | p90 ≤ 0.439 | ≤ 0.01 | 0 | 0 |

- **X_U is a range, not a forecast** [J]. Task D's prior anchors on the 9B MLP-only run (dev base 0.4696 [M]) and
  allows a recipe cost of 0-6%. Run 1 is the opposite recipe: all routed experts (92% of the parameters) frozen, on
  v9.4, never tested. On the 9B, which part was trained mattered: MLP-only beat full SFT (0.4552 vs 0.4329 [M]). So
  P(S > rc5) for X_U lies somewhere between about 0.3 and 0.85: unknown until it is scored.
- **X_P rows** [J]: D modelled 76 experts kept from the stock base. Keeping 72 and pruning after run 1 change these by
  an unknown, probably small amount.
- **Joint column**: only X3 and X8(a) are modelled. X3 is the proxy lead ≥ +2.0 T, mapped from the dev base by the
  9B-vs-0.8B pair (+3.4 T for 0.0855 base [M]), with an SD of 1.3 T per run and 1.0 for a soup [J]. X1, X2 and X4-X7 are
  not modelled; each can only lower the figure (for a sound C1 the plan put B1-B6 at 0.75-0.8 [S plan l.314]). With
  R = C1 the column reads 0.20 / 0.34 / 0.68 / 0.39 / 0.15. Completion (about 0.75 for X_P [J, D]) and the written
  answers come on top.
- **Break-even dev base against rc5** [C]: 0.448 for either variant if P = active, which the 9B MLP-only's 0.4696 [M]
  clears. If P = total: 0.506 for X_P and 0.565 for X_U. An MoE adopted under the active basis but scored on its total
  keeps ×0.885 (X_P) or ×0.793 (X_U) of its S and cannot beat rc5. The break-even P(active basis) is 0.82 for a pruned
  MoE and 0.90 for X_U [C, D §2.6].
- **Gain if adopted:** +0.010 to +0.020 S, i.e. +2-4% of Track-3 S [J, D].

**1.5 Cost** [C unless tagged]
- **GPUs:** training uses only the lent GPUs 3-6. Run 1 takes about 35 GPU-h. With U3: X_P build 3-4 GPU-h, each heal
  20-38 (about 5-9.5 h on 4 GPUs), each extra X_U seed 35-41. Scoring, the dev look and packaging of X take 10-20
  GPU-h, on GPUs 3-6 while held, else on a plan GPU: GPU 0 from Mon 21 about 04:05, or one of 1, 2, 7 after G5 (about
  Tue 06:40). The plan's GPU-hours do not bind: about 780 available, about 175 used [S plan §4.3].
- **Code:** 3-5 agent-days, or 1.5-2.5 calendar days with parallel agents [J, c_training §7]. The plan's builds come
  first.
- **Your server:** down until GPUs 3-6 are released. By default that is about 09:30 today (9 h in all). With U3 the
  target is Tue 22 about 20:00, at the latest Wed 23 18:00 (2.8-3.7 days in all).
- **Disk** (GB = 1e9; floor 300 GB; f_work/f_disk.py):

| Item | GB |
|---|---|
| /home free, Sun 04:43 [M] | 957.5, i.e. 658 above the floor |
| Run 1's checkpoint, on disk now [M] | 169.4; 339 while saving |
| Heal checkpoint [C; the same formula predicts run 1's at 169.38 against 169.41 measured] | 109; 218 while saving |
| Extra X_U seed checkpoint | 169.4; 339 while saving |
| Exports: X_U / X_P | 70.2 / 23.9 |
| Soup plus trimmed copy: X_U / X_P | 139 / 47 |
| Plan writes still to come, incl. G5 and V [C] | about 470 gross; about 210-280 after the D4(iii)-eligible deletions |

| Lowest free space, simulated Sun → Tue | MoE checkpoints kept (as first drafted), without / with D4(iii) | With D-1, without / with D4(iii) |
|---|---|---|
| X_P branch (two heals) | 80 / 317: breach / 17 above the floor | 468 / 503 |
| X_U-seed branch (two extra seeds) | −202 / 35: breach either way | 306 / 519 |

- The first draft's "D4(iii) keeps the 300 GB floor" was wrong. D4(iii) deletes only optimizer folders of
  exported-and-verified runs, and only below 500 GB free (plan l.498). No MoE run can be exported before the BF16-GDN
  export fix exists (c_training §0.4).
- **Disk rules (part of U4):**
  - **D-1:** delete an MoE run's whole checkpoint as soon as its export is verified. Keep at most one MoE checkpoint on
    disk, so a new MoE training stage starts only after the previous one's export is verified and its checkpoint
    deleted. The export fix is therefore a precondition of any second MoE stage.
  - **D-2:** before each MoE launch, delete the optimizer folders of exported-and-verified plan runs (D4(iii) extended
    to "whenever an MoE launch needs the room"). Then launch only if free space − the stage's save peak (218 GB for a
    heal, 339 GB for an X_U seed) − the plan reserve ≥ 300 GB. The plan reserve is pinned to the plan's gross writes
    still to come (f_reserve.py): Sun before 14:00, 450 GB; Sun 14:00-24:00, 380; Mon 00:00-12:00, 280; Mon
    12:00-24:00, 185; Tue 00:00-08:00, 95; later, 40. If the check fails the stage waits, and the K cutoffs still apply.
  - Under D-1 and D-2 both heals pass their checks (145 and 85 GB above the rule's 300); a first extra X_U seed passes
    barely (+10) and a second does not (−22) [C, f_gate.py, realistic timing].

**1.6 Residual risks** [S/M/J]
- **Organizer kernels.** Our H100 tests use vLLM's Triton MoE kernel: on Hopper, vLLM 0.32.0 moves FlashInfer to the
  back [M vllm/model_executor/layers/fused_moe/oracle/unquantized.py:76-80]. The organizers' hardware "will probably be
  B200s" (F l.41), where vLLM tries FlashInfer TRTLLM BF16 first (Blackwell only, at most 2,048 experts [M
  fused_moe/experts/trtllm_bf16_moe.py:63-67, 100]). The unusual 72-expert X_P is untested on that path; we have no
  Blackwell GPU.
- **Memory.** X_U's 64.5 GiB of weights at TP 1 need a GPU with at least 80 GB (c_training §6). mmbu_eval.yaml cannot
  set gpu_memory_utilization (G l.43-60); vLLM 0.32.0's own default is 0.92 [M vllm/config/cache.py:102].
- **No rerun.** "Participant-side failures, including incompatible code, model-loading errors, out-of-memory errors
  ... do not automatically qualify for reruns" (B l.462-466).
- **Handling:** X7 tests at 0.92 and 0.90. MMBU_EVAL.md "Known issues" records the MoE kernel path we tested, the peak
  GPU memory, and that 0.92 is vLLM's own default; its memory line states the ≥ 80 GB need.

## 2. Recipe

**2.1 Base: Qwen/Qwen3.6-35B-A3B @345d467b, not Qwen3.5-35B-A3B** [J]
- **Shared with 3.5** [S c_training §1.7, D §1]: `Qwen3_5MoeForConditionalGeneration` with 40 layers (30 GDN, 10
  attention), hidden 2048, 256 routed experts (intermediate 512), 8 per token, 1 shared expert and an untied vocabulary of
  248,320; the same tokenizer and processor; Apache-2.0.
- **Why 3.6:** better vision scores on its card (RefCOCO 92.0 vs 89.2, ODInW13 50.8 vs 42.6, RealWorldQA 85.3 vs 84.1,
  MMMU 81.7 vs 81.4) [S]; medical scores unknown. It is also already downloaded and already in run 1.
- **Two costs, fixable in code** [M c_training §1.7]: BF16 GDN tensors (A_log, norm) break fp32_from_zero and export's
  FP32 check; and its own chat template must ship with only `enable_thinking` changed (compliance §8).
- **No custom code:** vLLM 0.32.0 registers the class natively and reads one expert count from the config (its only
  count check is tp_size > num_experts), so `trust_remote_code` stays false [S a_rules §3, b_pruning §3; M v1 check].
  Kernel risk on Blackwell: §1.6.

**2.2 X_U = run 1, exactly as launched** (pinned as is; never edit the running script) [S chain_moe1.sh; M ps]
- **Command:** train/sft.sh with TRAINABLE=all, `--freeze_parameters_regex '\.mlp\.experts\.'` and
  `--router_aux_loss_coef 0.001`.
- **Trainable (2.895B of 35.107B):** attention, GDN, norms, router, shared expert, embed_tokens and lm_head; the ViT at
  LR 2e-6 and the aligner at 1e-5.
- **Settings:** LLM LR 2e-5, cosine with 3% warmup, weight decay 0; packing 16,384, padding-free; flash-attn; liger;
  ZeRO-3 with gradient checkpointing; 2 epochs (10,124 steps); SEED = DATA_SEED 42; GPUs 3-6, so a global batch of 4.
- **Data:** v9.4 (950,900 rows, sha256 1245c328…). A save every 1,000 steps, keep 1. Extra seeds 2 and 3 only under §4.
- **Package:** trim the untied embed_tokens and lm_head to the 127,961 ASCII rows, for 34,614,191,472 total at ×1.0318
  [C]. Local scoring needs a whole H100 at gpu_memory_utilization 0.92 (vLLM 0.32.0's default; our harness defaults to
  0.85) for 64.5 GiB of weights [C c_training §6].

**2.3 X_P = run 1 pruned to 72 experts per layer, then healed** (method of b_pruning §3-§5; only with U3 and U4)
1. **Calibrate** on run 1's final weights (from the X_U export, because D-1 deletes the checkpoint once the export is
   verified).
   - REAP saliency: S_j = mean of g_j(x)·‖f_j(x)‖₂ over the tokens routed to j (arXiv 2510.13999, Eq. 9) [S].
   - 4,096 v9.4 training rows, stratified by mixture entry (fixed seed), rendered with the training template and gold
     answers. Images go through the package processor; at most 8K tokens per row.
   - Every path goes through data_engine/guard.py. Never dev, MSV, proxy or M1 rows.
   - The same pass also scores frequency, EAN and a modality-guarded REAP.
   - Needs 65.4 GiB of BF16 weights on one or two otherwise idle GPUs [S b_pruning §0.8]; never next to a training run.
2. **Select** the keep-set with the lowest answer-token NLL on 512 other training rows; ties go to REAP.
   - Test by router-logit masking, which equals slicing (max difference 4.8e-7) [M b_pruning §3].
   - Report the KL to run 1 and the half-split Jaccard. If the mean Jaccard is below 0.8, double the rows.
3. **Slice.**
   - Per layer, index_select on dim 0 of `experts.gate_up_proj` [256,1024,2048], `experts.down_proj` [256,2048,512] and
     `gate.weight` [256,2048].
   - num_experts 72; top-8 unchanged; no router rescaling. Drop `mtp.*`; everything else stays byte-identical.
   - **Why 72, not 76** [C][J]: 72 gives 11,939,550,576 untrimmed and 11,446,560,112 trimmed, so it stays under 12e9 even
     if the trim is not counted or not finished. 76 is 12,443,194,736 untrimmed, with 0.4% headroom when trimmed. The
     cost: 71.9% instead of 70.3% of experts removed, probably small but unmeasured.
   - **Uniform only:** transformers rejects per-layer counts, and vLLM uses one count [M b_pruning §4].
4. **Heal for 2 epochs on v9.4.**
   - **Trainable:** the kept experts' gate_up_proj, the shared expert's gate/up and the router: 6,129,582,080 of
     11,939,550,576 [C].
   - **Flags:** `--freeze_parameters_ratio 1`; freeze_vit and freeze_aligner true; trainable regex
     `^model\.language_model\.layers\.[0-9]+\.mlp\.(experts\.gate_up_proj|gate\.weight|shared_expert\.(gate_proj|up_proj)\.weight)$`;
     `--router_aux_loss_coef 0.001`, because ms-swift's default is 0 [S c_training §1.2].
   - **Settings:** LR 1e-5 (rc5 Track 2's MLP recipe) [S plan §4.2]; cosine with 3% warmup, weight decay 0; packing
     16,384; ZeRO-3; GPUs 3-6; seeds 42, then 2 and 3. This overrides two plan §3.4 verdicts for Track 3 (U4 item 2).
   - **Why a full heal, not task B's short one** [J]: run 1 never trained the routed experts, so the kept ones are stock.
     They must learn the domain after 72% of their peers are removed. MLP training is also what won on the 9B [M].
   - **Cost** [C]: about 39.5 GiB per GPU by torch with run 1's measured overhead of 14 GiB (41.5-45.5 GiB at task C's
     16-20 GiB); 4.8-9.0 h of steps (task C's 1.6-2.2 s/step scaled by run 1's measured 2.89 s/step against task C's
     2.0-2.7) plus about 20 min of saves; checkpoint about 109 GB, about 218 GB while saving.
5. **Package:** ASCII trim gives 11,446,560,112 total and 3,393,496,432 active, ×1.0322, about 21 GiB of weights [C].

**2.4 Data: v9.4 for every MoE run** [S]
- v9.5 was not frozen when run 1 started; its freeze is about 19:38 today (plan §4.3).
- The heal keeps run 1's lineage, and the plan forbids soups across data versions (plan §10).

**2.5 Code and packaging changes** [S c_training §7, b_pruning §0.10; J]
- **Where:** a separate git worktree or branch off registry-v1, never eval/ (plan D1 l.495 "never eval/"; plan l.577).
  It is merged into registry-v1 only after the G1 and C1/F1 packaging, or with proof that the rc5 packages re-validate
  identically (validate --final and file hashes against FREEZE_FINAL_20261218.json). MoE chains snapshot that branch;
  the plan's chains keep snapshotting registry-v1. The touched files (export.py, fp32_from_zero.py, param_count.py,
  validate_submission.py, trim_vocab.py, submission.py, model_card.py, trainable_args.sh, sft.sh) are the ones the G1
  and C1/F1 packaging uses.
- **Scoring wrapper, new and outside eval/:** it calls eval.harness_replica.run_vllm and sanity/dev_score.py with
  `--gpu-mem 0.92`, which both accept [S run_vllm.py:31; dev_score.py:649-659], and reads no dev file itself.
  eval/eval_checkpoint.sh hardcodes the `--track 3` export and the Qwen3.5-2B sibling [S :14-22], so it is not used.
- **Export first** (fp32_from_zero.py, export.py): handle BF16 GDN tensors; ship Qwen3.6's own template with only
  `enable_thinking` changed, tested to render our rows byte-identically to the ms-swift qwen3_5 template used in
  training; take sibling files from the 3.6 base. Without this fix no MoE run can be exported, scored or deleted (D-1).
- **Counts and validation** (param_count.py, validate_submission.py): active = total − routed × (1 − 8/E); MoE limits
  total ≤ 12e9 and active ≤ 4e9; multiplier from active. X_U passes only behind a flag that cites the organizers'
  written answers.
- **New code:** a prune tool with a real-layer slice-equivalence test; trainable modes and sft.sh arguments; untied and
  MoE trim_vocab tests; MoE text in submission.py and model_card.py; the D-1 and D-2 checks in the MoE chains.
- **Before any MoE candidate is scored:** MoE gate code and the §4 pins, checked independently.
- **HF storage:** X_U is 69 GB. The account's plan is unknown. HF lists 100 GB of private storage for free accounts and
  1 TB for PRO [S HF docs "Storage limits", copy in scratchpad/vfeas/storage_limits.md]; rc5's two private packages
  hold about 20 GB [C]. Whether X_U fits privately is unknown.

## 3. Schedule (CET; future times are [C/J] and move with the runs and the code)

| When | GPUs 3-6 (lent) | GPUs 0, 1, 2, 7 (plan, unchanged) [S plan §4.3] | Agents and user |
|---|---|---|---|
| Sun 20, 00:54 → about 09:30 | run 1 (X_U, seed 42) | GPU 0: _d4 to about 08:00. GPUs 1, 2, 7: _d2 to about 09:45, then _d3 | user: U1-U5, U3 before about 09:30. Agents: the plan's builds first, then the MoE export fix |
| about 09:30 | run 1's last save. **Without U3 = yes:** release (kill pid 2050067; check that qwen3-235b is ready within about 40 min) | — | — |
| With U3: about 09:30 → MS1 (target Sun evening; K1 Mon 06:00) | X_U export (CPU) as soon as the fix exists → verify → delete run 1's checkpoint (D-1) → calibration and selection (≤ 2 h) → slicing (CPU) → MS1. Gap-filler: see below | GPU 0: plan scoring 11:38-18:38; v9.5 freeze about 19:38; G1 about 20:30-23:40; C1 runs from about 19:38 | MoE code in its own worktree (§2.5) |
| With U3: by K2 (Mon 21 12:00), 5-9.5 h | heal seed 42, after its D-2 check | C1 runs end 04:05-08:05; C1 decision 08:10-12:40; G5 from about 08:10 | — |
| With U3: after heal 42's export | slot 2: heal seed 2, or X_U seed 2 if Q1-Q3 are answered in writing; only if it can export by K3 (Tue 22 12:00) and passes D-2 | G5 to about Tue 06:40 | soups on CPU |
| Tue 22 → K4 | X1-X7 scoring (up to 4 jobs in parallel); the X8 dev look after R's decision; release GPUs 3-6 when the last MoE GPU job ends | V after the last soup decision | — |
| Default (GPUs 3-6 released), with U4 | — | X_U scoring on GPU 0 from Mon 21 about 04:05 (an otherwise empty H100 at 0.92), once the export fix exists; X8 after R's decision | — |
| K4 → K5 | — | X packaging on GPU 0 or one of 1, 2, 7 after G5: trim identity proof, vLLM dry runs at 0.92 and 0.90 | private upload of X (K5), as candidate or standby (§4) |

- **Nothing on GPUs 0, 1, 2 or 7 is displaced.** G5 keeps its time. X's scoring and packaging use free time on those
  GPUs (10-20 GPU-h), as §1.5 says.
- **Order on GPUs 3-6 after run 1 (U3 only):** the X_U export, run 1's checkpoint deleted (D-1), calibration and
  selection, slicing, MS1, then the heal. X_U seed 2 may fill the gap only if the calibration, slicing or MS1 code is
  not ready when the GPUs are free, D-1 and D-2 hold, and the heal can still start by K2. **No co-location:** nothing
  runs on GPUs 3-6 next to a training run (training leaves about 35 GiB per GPU [M nvidia-smi]; calibration needs
  65 GiB).
- **On Sun 20, MoE code competes for agent time** with the plan's pins, M1 and the v9.5 build; the plan goes first,
  because a C1 slip would also delay X (§4, K4).
- **Your server and harvest loop** pause 9 h by default, or 2.8-3.7 days with U3.

## 4. Pre-registered decision rules (for approval before any MoE result exists)

**Pins** (committed with the gate code and an independent transcription check before the first MoE scoring job):
- **Base, recipes and data:** as in §2. **Disk:** D-1, D-2 and the plan-reserve table of §1.5.
- **Candidates:** X_U is the uniform float64 soup of the X_U runs exported by K4 (or run 1 alone). X_P is the soup of
  the heals exported by K4, all sharing one keep-set.
- **Variant choice:** by the written rule status at K4 and by what exists, never by scores.
  - X = X_U if the organizers have written yes to Q1 and that the 12B cap does not apply (Q2).
  - Otherwise X = X_P, if X_P was built (U3) and passed MS1.
  - Otherwise (the default, with GPUs 3-6 released after run 1) X = X_U, decided by the same bars but only as a
    standby: it can replace R only if Q1-Q3 arrive in writing by the upload cutoff (U2).
  - If they write that the base is not allowed: no MoE, and GPUs 3-6 are released at once.
  - Slots 2-3 follow the status when each starts, and run only if they can export by K3 and pass D-2. Exception: X_U
    seed 2 may fill the gap of §3.
- **Comparator R:** the Track-3 package adopted under plan §5: C1, else F1, else rc5. **X is never decided before R.**
  R's numbers come from existing records; X's predictions go to a new output root (plan M2).
- **P basis:** S_X = base_X × m_X, with P recounted on the final artifact.
  - Active by default, per the relay: ×1.0318 for X_U, ×1.0322 for X_P. The total-basis S is always reported.
  - If a written answer says P = total, X_P uses ×0.914 and X_U is out [C]. Designation needs Q3 in writing (U2).

**MS1 (X_P build, by K1).** No evaluation-set statistic is read, and any failure drops X_P. Checks: a census (routed
tensors [72, …], router [72, 2048], no `mtp.*`, 11,939,550,576 total and 3,886,486,896 active untrimmed); real-layer
slice equivalence at BF16 tolerance; transformers 5.16.1 loads with no missing or unexpected keys; vLLM 0.32.0 loads at
TP 1 with trust_remote_code false, and the MoE kernel it picks is logged; greedy replies on 20 training rows parse; a
20-step ms-swift smoke has finite loss.

**Bars on X.** X1-X7 are on our own sets, all before the dev look [S d_projection_schedule §5].

| # | Requirement |
|---|---|
| X1 | MSV-ID Pass 1 and Pass 2 each ≥ R − 1.0 (paired) and ≥ rc5 − 1.0 |
| X2 | MSV-new Pass 1 ≥ R − 2.0 and ≥ rc5 − 2.0 |
| X3 | **Purpose bar:** on the proxy (1,930 unseen_v92 Pass-1 rows unseen by v9.4), X − R ≥ +2.0 T with the paired item CI lower bound > 0 |
| X4 | Counting slice M1, if valid. If R is F1 or rc5: X ≥ R − 3.0 points. If R = C1 (per U4 item 8; recommended): X ≥ rc5 − 3.0, with X − C1 reported, because X trains on v9.4's capped counting rows and C1 passed B7 on v9.5's. Alternative: report-only |
| X5 | MSV-ID Pass-1 parse ≥ 0.997 and Pass-2 parse = 1.000; zero truncated replies; zero grader-directed strings |
| X6 | Soup only: proxy X ≥ its runs' mean (paired CI lower bound ≥ −1.0); MSV-ID Pass 1 and Pass 2 ≥ runs' mean − 1.0 |
| X7 | vLLM 0.32.0 dry run at TP 1 on one H100 passes at gpu_memory_utilization 0.92 (vLLM's default) and at 0.90; seconds per question (limit 10 s average), peak memory and the MoE kernel are recorded |
| X8 | One dev look after X1-X7: (a) S_X ≥ S_R; (b) S without counting items ≥ R's − 0.0157; (c) malformed Pass-1 replies ≤ R's + 2√(4.4 × R's), minimum 5 |

**Cutoffs** (time-based only, fixed now). GPUs 3-6 go back when run 1 ends unless U3 = yes; with U3, when the last MoE
GPU job ends, at the latest Wed 23 18:00.
- **K1, Mon 21 06:00:** X_P built and MS1 passed; otherwise X_P is dropped.
- **K2, Mon 21 12:00:** heal seed 42 running; otherwise X_P is dropped.
- **K3, Tue 22 12:00:** the last MoE training run is exported.
- **K4:** X decided with the runs exported by then, and only after R is decided. Target Tue 22 about 20:00. At the
  latest, the later of Wed 23 18:00 and R's decision + 6 h. R's own latest is Thu 24 18:00 [S plan l.291-295], so K4
  is Fri 25 00:00 at the latest.
- **K5 = K4 + 24 h:** private upload of X (Sat 26 00:00 at the latest).

**Order and standing rules**
- **Order:** C1, then F1, then rc5, as plan §5 (Mon Dec 21; Thu Dec 24 18:00 at the latest). Then X once, against the
  adopted R. At most three Track-3 dev looks (C1, F1, X); no retries with another keep count, seed, criterion or
  dataset.
- **If X passes at K4:**
  - With U2's written answers already filed, X becomes the Track-3 candidate and R the fallback.
  - Without them, R stays the candidate. X is packaged and uploaded privately as a standby (K5), and replaces R only if
    the answers arrive by the upload cutoff (Mon Dec 28 12:00).
  - A written "no" drops X. Designation (D8) stays yours.
- **Standing:** one resume per failed stage; judge output still unparsable after the 192-token retry counts as wrong;
  X's dev numbers are read only by the gate and logged in logs/dev_access.log; before K4, no MoE candidate statistic is
  read except the automatic format and truncation checks.
- **Judge family** [J]: our local judge, Qwen3.5-35B-A3B-FP8, is in X's base family. So X8 only guards; X3 carries the
  purpose.
- **Residual risks** (kernels on B200, the ≥ 80 GB memory need, no rerun after a load failure): §1.6.

## 5. E-mail (draft for the POC to send; agents do not send it, plan §10)

**Before sending:** check your inbox and Discord. If the organizers already answered in writing, log their words
verbatim in docs/office_hours_log.md instead. Send today or Mon Dec 21, because replies are less likely during Dec
24-28. The draft contains no results [J].

> **To:** rdcunha@stanford.edu
> **Subject:** MMBU Track 3: changing our base to a Mixture-of-Experts model, and the parameter limits (team Mithrl)
>
> Hi Ryan,
>
> Our Step-1 form (Dec 10) declared Qwen/Qwen3.5-0.8B as our Track 3 base. We would like to replace it with
> Qwen/Qwen3.6-35B-A3B, a Mixture-of-Experts model with 35.1B total and 3.9B active parameters (without its
> multi-token-prediction head; about 34.6B and 3.4B after we remove unused vocabulary rows). vLLM 0.32.0 loads it
> natively, so no custom code is needed.
> [Keep only if accurate: We understood that you have no issue with this change; we would like it in writing.]
>
> Could you please confirm in writing, ideally by December 22:
> 1. Base. (a) May we replace the Track 3 base declared in our Step-1 form with this model? Your e-mail of December 4
>    said "the step 1 form should be the final base model decided and you can update it as needed until the deadline of
>    the form (Dec 10)". (b) Is this model allowed as a Track 3 base, given "The largest base model allowed is a 4B
>    model"? It has under 4B active but more than 4.66B total parameters.
> 2. Size cap. Does the brief's MoE limit, "≤ 12B total parameters and ≤ 4B active parameters", apply to our submitted
>    model? If it does, we would keep 72 of the 256 experts in each layer: 11.4B total and 3.4B active parameters.
> 3. Score. In the efficiency term (Pmax/P)^0.1, is P the active parameter count, as the brief says, or the total, as
>    the FAQ's "The count is total parameters at inference time" suggests? The final form has a single "Total
>    Parameters" field: which number will you use for P?
> 4. Will your answer apply to all teams, or be shared with them (rule 12)?
>
> Unless you prefer otherwise, we will write the total, the active count and the expert configuration in the "Total
> Parameters" field and in MMBU_EVAL.md.
>
> Thank you,
> [NAME] (point of contact), team Mithrl

**After sending:** log the date in docs/office_hours_log.md and forward the reply; file it verbatim before any MoE
designation. Q3 is a required answer for any MoE (U2). An answer changes the variant only at the next slot or at K4.

## 5b. Amendment to U5, approved after the pre-registration (not part of the quoted rules of sections 2, 4 and 6)

This approved change concerns only the final form's disclosure (Q8), not the gate's decision rules. It sits here, outside the sections the MoE gate quotes and pins, so that the pinned rule text stays exactly as approved on 2026-12-20 at 09:35 CET; it was moved here verbatim on 2026-12-21 from the end of section 6.

**Amendment to U5, APPROVED by the user on 2026-12-20 at 20:15 CET ("yes, put the active count first"):** the organizers wrote on 2026-12-20 that P is the active count and "Total parameters at inference time are how many are active!" (docs/office_hours_log.md). The final form's single "Total Parameters" box would then be read as P, and the approved Q8 text puts the 11.4B total first: read as P it would cut X_P's multiplier from 1.0322 to 0.914. Proposed Q8 for X_P: "3,393,496,432 (active parameters at inference, the count the organizers use as P: 'Total parameters at inference time are how many are active!', Discord 2026-12-20); stored weights 11,446,560,112 in total: 72 of 256 routed experts per layer, 8 per token, 1 shared expert (MMBU_EVAL.md)"; if the box accepts only a number, 3393496432, with the stored total and the expert configuration in MMBU_EVAL.md, the model card and Q15. Optional: confirm with the organizers on Discord. Matters only if X_P is adopted at K4 and designated (D8).

## 6. Decisions for you

| # | Decision | Recommendation | By | If no answer |
|---|---|---|---|---|
| U1 | Send §5 today or Mon Dec 21, or file the organizers' written words if you already have them | **Yes** | Mon 21, 12:00 | no MoE can be designated (U2) |
| U2 | Rule risk at D8: X_U only with Q1, Q2 and Q3 answered in writing; X_P only with Q1 and Q3 (Q3 = active, or a written statement of how the "Total Parameters" field feeds P that gives the active count); the replies filed verbatim in office_hours_log first; with the relay alone, keep R. If yes, OHL l.27's plan-impact column, plan l.16-18 and progress.md get a dated amendment saying so | **Yes**: +2-4% of Track-3 S at stake, against a disqualification clause that names teams; and under P = total an adopted MoE cannot beat rc5 [C/J] | D8 | as recommended |
| U3 | Keep GPUs 3-6 after run 1 for X_P (and X_U seeds if Q1-Q3 arrive in writing), until the last MoE GPU job ends: target Tue 22 about 20:00, at the latest Wed 23 18:00; qwen3-235b stays down (2.8-3.7 days in all). They are released anyway if U4 is not approved by K1 | **Yes, if your server can wait.** It buys X_P: once built, it passes X3 and X8(a) with p 0.24 (one heal) to 0.39 (two heals), about 0.1-0.25 overall before the written answers, for +2-4% S if adopted [C/J]. X_U is scored either way | before run 1 ends (about 09:30 today) | released when run 1 ends and its last checkpoint is saved: kill pid 2050067 (user_vllm/README.txt) and check that qwen3-235b is ready within about 40 min; no X_P |
| U4 | Approve §4 as the pre-registration, plus: (1) the Track-3 base swap and expert pruning (plan §10, "We will not"); (2) the heal recipe, routed-expert gate/up-only SFT at LR 1e-5 with the ViT frozen (plan §3.4 l.191 and l.194: Track 3 "drop"); (3) one more Track-3 dev look (X); (4) the organizer e-mail (plan §8 l.522: "not needed"); (5) D4(i) private upload for X; (6) D4(iii) extended by D-1 and D-2 (§1.5); (7) MoE code in a separate worktree or branch, merged into registry-v1 only after the G1 and C1/F1 packaging or with proof that the rc5 packages re-validate identically; eval/ untouched; (8) X4 against rc5 when R = C1, with X − C1 reported (or report-only) | **Yes** | before the first MoE scoring or pruning job (K1, Mon 21 06:00, at the latest) | run 1 finishes; no MoE scoring, pruning or upload |
| U5 | Disclosure for X. Q8 for X_P: "11,446,560,112 total; 3,393,496,432 active; 72 routed experts per layer (256 in the base), 8 per token, 1 shared expert"; for X_U: "34,614,191,472 total; 3,408,569,712 active; 256 routed experts per layer, 8 per token, 1 shared expert". Q9 the base; Q12 No; Q14 empty (27B means active); Q15 adds "expert-pruning calibration on our training rows" for X_P. The card and MMBU_EVAL.md describe the pruning, the memory need and the known issues of §1.6; update the Step-1 form if still editable | **Yes** | K4 | X waits for your review |
| U6 | Download | nothing to decide: finished 00:23:59; no other base needed [M] | — | — |
| U7 | Track 2: stay with G1, G5 and V; no Track-2 MoE now (S2 ratio vs G1: median 1.00; P(beats G1) 0.49; memory and GPU conflicts) [C/J D §3]. Your "[same for Track 3 27b]" is logged as Track 2's 27B-active line; say if you meant otherwise | **Yes** | — | — |
