# Addendum to the overhaul plan: base models with the form lock lifted (2026-12-20, revised)

**Status: DRAFT for your approval.** First written about 01:00 CET; revised about 05:00 CET after three adversarial
reviews (facts and rules, arithmetic, feasibility). Every finding and what was done with it is in rebase/fix_log.md.
Written by read-only agents. Nothing in it runs before you approve it. The approved plan
(docs/overhaul_plan_2026-12-19.md) and chain_v95a continue unchanged. The Track-3 MoE route that you approved at 00:20
has its own section (moe/moe_section_draft.md, "the MoE section" below). Its run 1 has been training on GPUs 3-6 since
00:54. This addendum ranks that route against the other bases. It adopts the MoE section's expert count, gate, cutoffs
and e-mail, and it merges the MoE section's decisions U1-U7 into one table (§5).

**Why it exists.** At 23:47 you said that every Step-1 answer can change (office_hours_log l.26), so the base lock
behind plan §1-§3 is gone. The brief's and the guide's own limits still bind.

**Inputs.**
- Four research notes: R1 Track-3 bases, R2 Track-2 bases, R3 our evidence and projections, R4 feasibility and rules.
- The MoE study.
- Three reviews.
- The live state at 04:36 CET.

Paths are at the end.

**Words used.**
- T = Pass-1 answer accuracy; C = Pass-2 metadata credit; base = 0.8T + 0.2C. "Points" are percentage points.
- Track 3: S = base × m, where m = (4.66e9 / P)^0.1 is the size multiplier and P the parameter count. rc5 has m 1.2037.
- Break-even ratio (BE) = 1.2037 / m: how many times rc5's base a candidate needs to tie rc5's S.
- Track 2: S2 = base × (T − T_base), where T_base is the organizers' score of the stock base model.
- MoE (mixture of experts): each token passes through only a few of many "expert" sub-networks. Active parameters are
  those used per token; total parameters are all that are stored.
  - X_U is the unpruned MoE (run 1).
  - X_P is the MoE pruned to 72 of its 256 routed experts per layer and then healed (MoE section §2.3).
- R: the comparator, i.e. the model adopted at the preceding decision of the same track.
- Soup: a uniform average of the weights of runs that differ only in seed and data order.
- Dev: public dev revision cf3445eb, aggregates only. MSV-ID and MSV-new: our held-out items of trained sources.
  Proxy: our unseen-source set (unseen_v92; 1,930 Pass-1 rows unseen by v9.4). S-proxy: (0.8T + 0.2C) × m on one of
  our own sets.
- Tags: [S] sourced, [M] measured by us, [C] computed, [J] judgment.

---------------------------------------------------------------------------------------------------------------------

## 1. Bottom line

**Track 3: keep Qwen3.5-0.8B as the dense base.** The only switch worth making is the MoE route you already approved.
It should ship only under E1's rule, which requires the organizers' answers in writing.
- **Dense bases: ours is at or near the optimum.**
  - Every dense model of 1.9B or more needs at least 1.10× rc5's dev base to tie [C].
  - Our own Qwen3.5-2B reached 0.93-0.99 of the matched 0.8B's S [M/C].
  - A 0.45B model would gain +0.8 to +3.4% S if it sits on our measured size curve, and +5.0% only at an equal base
    [C]. The one sub-0.8B model we trained collapsed [M], and we have never fine-tuned another family [S R3 §5].
  - For the 1-2B challengers the expected change is −2 to −4% S [C/J]. No dense bake-off is recommended (§2.4).
- **MoE: Qwen3.6-35B-A3B, 3.41B active after the vocabulary trim [C].**
  - If P counts active parameters, one run projects to 0.95-1.06× rc5's S [C R3 §7.8]. 1.11× is the top of the range
    for a soup of at least three unpruned runs. If P counts total parameters, no projected case beats rc5 [C].
  - The gate's dev bar (S_X ≥ S_R, MoE section X8) needs a dev base of at least 0.448 against rc5 and about 0.460
    against C1's midpoint. Our best model so far, the 9B MLP-only, has 0.4696 [M/C].
  - Run 1 (unpruned, routed experts frozen, v9.4 data) was at step 4,379 of 10,124 at 04:36. Training ends about
    09:15-10:00 [M/C]. It cannot be scored until a Qwen3.6 serving or export path exists [S chain_moe1.sh l.9;
    package/export.py l.31-32, 59-65, 130-131].
- **The deciding gap is a rule, not compute.**
  - The brief scores Track 3 on active parameters, but it caps MoE entries at 12B total and the base at "a 4B model"
    (4.66B total) [S]. Your relay of 00:20 is not in writing [S].
  - Counting only the P basis, shipping on the relay alone pays if you are at least 0.90 sure that the organizers count
    active parameters (0.82 for X_P), at a dev win of 1 S-point [C].
  - The organizers might instead rule that X_U broke the 12B cap and remove its entry. Shipping on the relay then pays
    only above 0.98 for Track 3 alone [C]. The brief's clause names teams, so both tracks may be at stake [S/J].
- **Odds and effect.**
  - About 20-35% that run 1 passes the gate once it is scored [C/J]. About 15-25% that it is scored and passes by K4
    (Wed Dec 23 18:00) [J]. Both are then multiplied by the chance of a written yes.
  - If it ships, Track-3 S gains about +1.5 to +3% over R on average on the dev scale, at most +6% when R is rc5 (R3's
    single-run range; the MoE study's simulation says +2-4%) [C/J].
  - C1 on the same dev scale gains +1.3 to +4.2% S over rc5 [C, plan §1].
- **Cost.**
  - **GPUs:** GPUs 3-6 go back to you after run 1 unless you say otherwise (E7). Further route training would then take
    GPUs 1, 2 and 7 and displace G5.
  - **Code:** packaging needs Qwen3.6-specific code, 3-5 agent-days (1.5-2.5 calendar days with parallel agents)
    [J, MoE study]. That work competes with the plan's Sunday builds; the plan goes first (E7).
  - **Buffer:** the decision uses 2-3 of the 6 buffer days (Dec 22-27) [J].
  - **Disk:** only one MoE training job at a time fits above the 300 GB floor (E10).

**Track 2: keep Qwen3.5-9B with G1 and G5. A switch to Qwen3.6-35B-A3B is unlikely to help.**
- **The only fine-tuning recipe that fits our memory is the one that forgets more.**
  - Training the experts' MLPs, the analogue of our Track-2 recipe, needs 86.6 GiB per GPU on 4 GPUs before
    activations [C R2]. A fine-tune would therefore freeze the routed experts and train attention, embeddings and the
    ViT at full-SFT rates.
  - On the 9B, that kind of recipe lost 2.23 dev and 3.27 proxy base points to MLP-only training [M, plan §3.4].
  - With a gain of +1.0 to +1.5 T over rc5 [J], the fine-tune's S2 projects to 0.074-0.110, against G1's 0.094-0.125
    [C/J].
- **Probe as information: 2-4 GPU-h in a free GPU slot** (§3.3).
  - Score the stock model on our own sets in both thinking modes, next to the plan's M8.
  - It also tests the MoE inference path that the Track-3 route needs.
- **A fine-tune (X) runs only if four conditions hold (E5), so G5 is the likely default** [J]. X would take G5's slot
  on GPUs 1, 2 and 7: about 11-13 h, or about 33-40 GPU-h [C].
- **Dense 27B models: unruled.**
  - Qwen3.8-27B and Qwen3.6-27B have 27,356,728,560 parameters at inference, above 27.0e9 on a literal reading [C].
  - Whether the organizers meant 27B-class dense models to need an API is unruled (R4 §4.3). A vocabulary-trimmed copy
    has 26,124,252,400 [C].
  - Even if allowed, one run would take all four of our GPUs for 21-32 h with no soup (E6). Recommendation: drop.
- **Odds and effect.**
  - About 5-10% that a switch happens and helps [J].
  - X's gate is a condition on dev scores, not a promise of a hidden-set gain: a passing X can still score below R on
    the hidden set (§3.4).

---------------------------------------------------------------------------------------------------------------------

## 2. Track 3

### 2.1 Candidates, ranked

| # | Candidate | P as shipped | m | BE | vLLM 0.32.0 / ms-swift 4.5.3 | Licence | Verdict |
|---|---|---|---|---|---|---|---|
| 1 | Qwen/Qwen3.5-0.8B (rc5; F1's fourth run is training now, C1's v9.5 runs start about 19:40) | 729,738,304 [S] | 1.2037 [C] | 1.000 | yes / yes [S] | Apache-2.0 [S] | **Keep.** Dev base 0.3841, S 0.4623 [M/C] |
| 2 | Qwen/Qwen3.6-35B-A3B (MoE, X_U), vocabulary-trimmed | active 3,408,569,712; total 34,614,191,472 [C from M headers] | 1.0318 if P = active; 0.8183 if total [C] | 1.167; 1.471 [C] | yes / yes, qwen3_5_moe [S] | Apache-2.0 [S] | **Approved route; ships only under E1** (§2.3). Needs a dev base ≥ 0.448 to tie rc5's S, about 0.460 to tie C1's midpoint (the gate's comparison) [C]. Projected 0.95-1.06× rc5's S for one run, at most 1.11× for a soup of ≥ 3 unpruned runs, at P = active [C R3] |
| 3 | Same, routed experts pruned uniformly to 72 per layer (X_P) | active 3,393,496,432; total 11,446,560,112; under 12B even untrimmed (11,939,550,576) [C] | 1.0322; 0.9141 [C] | 1.166; 1.317 [C] | yes if uniform [S] | Apache-2.0 | **Fallback**, the variant that meets the 12B cap. Removes 72% of the experts. Chance of beating rc5 0.39 (one heal) to 0.55 (two-heal soup) at P = active, about 0 at P = total [C, MoE study; modelled with 76 experts kept] |
| 4 | LiquidAI/LFM2.5-VL-450M | 448,718,848 [S] | 1.2637 [C] | 0.953 [C] | yes / no: needs an ms-swift plugin, 0.5-2 days [S/J] | LFM Open License 1.0: R1 reads it as compatible with our release, R4 sees a possible conflict [J] | Optional pilot, **not recommended**. Odds 20-30%, upside +1-4% S [J]. Weaker zero-shot knowledge: MMMU 32.7 vs 47.4 [S] |
| 5 | openbmb/MiniCPM-V-4.6 (the Qwen3.5-0.8B LLM plus a SigLIP2-400M vision tower) | about 1.157-1.177B after trim [C] | 1.1475-1.1495 [C] | 1.047-1.049 [C] | yes / yes [S] | Apache-2.0 [S] | **Not recommended.** Matching our whole 2B gain would only tie (0.98-1.00) [C]. Odds about 15% [J]. About 12-30 GPU-h per run [C, rough: R1, R4] |
| 6 | OpenGVLab/InternVL3_5-1B-HF | 1,011,796,992 [C] | 1.165 [C] | 1.033 [C] | yes / yes [S] | Apache-2.0 [S] | **Drop.** Weaker zero-shot; images become 448×448 tiles, losing the original-pixel scale that boxes need [S/J]; possibly trained on denylisted sets (unverified) [J]. Odds ≤ 10% [J] |
| 7 | Qwen/Qwen3.5-2B | 1,966,746,432 [C] | 1.090 [C] | 1.104 [C] | yes / yes | Apache-2.0 | **Drop.** Measured 0.93-0.99 [M/C] |
| 8 | Qwen3.5-4B; Qwen3-VL-4B | 4,231,146,496; 4,376,439,808 [C] | 1.010; 1.006 [C] | 1.192; 1.196 [C] | yes / yes | Apache-2.0 | **Drop.** Projected 0.88-0.98 [C] |
| 9 | LiquidAI/LFM3-VL-2B | 1,918,102,016 [C] | 1.093 [C] | 1.101 [C] | **no** / no [S] | LFM 1.0 | **Drop**: needs custom code and transformers ≥ 5.21 [S]. The guide allows a declared transformers runner and declared custom code under organizer review [S guide l.79, l.105-107], so it is not rule-blocked, but it is costly and risky over the holidays [J] |

None of the other ~90 repos R1 read (from a scan of 23,407 [S]) does better. That includes Qwen3.5-0.8B derivatives:
- Sico-GUI-0.8B. A similar derivative, VisionPsy2-850M, tied us at −0.1 to −2.6% [M].
- Qwen3.5-0.8B-Base. On our 2B pilot, instruct initialisation measured ahead of base initialisation [M, feature_list
  feat-018].

### 2.2 Recommendation

1. Keep the dense line exactly as approved: C1, then F1, then rc5 (plan §5).
2. Spend Track-3 rebase effort only on the MoE route. Ship it only under E1's rule and through the gate in §2.3.
3. Run no dense-family bake-off (E3).
   - Its best case (LFM2.5-VL-450M) is a 20-30% chance of +1-4% S [J].
   - A 10%-data pilot compared with one control on the proxy is good only to about ±12-23% (95%) [C].
   - Each family costs 1.5-3.5 days of engineering [J R4].

### 2.3 The MoE route: what must hold before it ships

**What the rules say** [S; brief.txt line numbers, quoted in moe/a_rules.md §1]:
- **For counting active parameters:**
  - Track 3 invites "a small biomedical M-LLM with ≤ 4B active parameters" (l.215-216).
  - Teams "must disclose the number of active parameters" (l.218-220).
  - "P is the submitted model's active parameter count, Pmax is the maximum active parameter count permitted in this
    track (4.66B)" (l.379-381).
  - The MoE study reads active as the only self-consistent reading for MoEs [J, a_rules §4].
- **Against an unpruned entry:**
  - "For MoE models, submissions are limited to ≤ 12B total parameters and ≤ 4B active parameters" (l.222-223). X_U has
    34.6B total.
  - "The largest base model allowed is a 4B model, and parameter count is set to the largest total parameters in 4B
    models (4.66B ...)" (l.224-227). The base has 35.1B total, and pruning does not change the declared base.
- **The FAQ** (live Dec 20): "4.66B total parameters ... also Pmax"; "The count is total parameters at inference
  time". The final form asks only for "Total Parameters" (Q8).
- **Your relay** (office_hours_log l.27):
  - The assistant quoted the 12B MoE cap and the FAQ's P = total paraphrase. Right after that you wrote "Organizers have
    no issues with the changes and you have my full approval for above".
  - It is logged as "unpruned allowed per this relay".
  - It is not in writing. It does not say which rule was waived, or whether the organizers were told the 35.1B total
    [S/J].
- **Disqualification:** brief l.495-498 lets the organizers "disqualify teams that ... exceed challenge restrictions"
  [S]. It names teams, not entries; whether a Track-3 breach would also cost the Track-2 entry is unknown [J].

**What a written answer is worth** [C, fixF/calc_out.txt; MoE study d_mc2_out.txt]:
- **P basis alone.** Shipping on the relay pays if P(active reading) is at least 0.90 at a dev win of 1 S-point, and
  0.95 at a 0.5-point win. The X_P figures are 0.82 and 0.91.
- **Cap breach.** If a "no" removes the Track-3 entry, the break-even is 0.98, for Track 3 alone.
- **Shipping rule (E1, the same as MoE section U2):**
  - X_U ships only with a written yes to Q1 (the base is allowed) and to Q2 (the 12B cap does not apply).
  - X_P ships only with a written yes to Q1.
  - With the relay alone, R ships.
  - **This tightens your 00:20 approval** ("unpruned allowed per this relay"), at the shipping step only. Run 1 and the
    route continue. D8 stays yours.

**Gate (E2): the MoE section's §4, adopted as the single gate for any new Track-3 base.**
- **Structure:** pins; MS1 (the X_P build); bars X1-X7 on our own sets; then one dev look, X8. Cutoffs K1-K5. The order
  is C1 → F1 → X, so Track 3 has at most three dev looks.
- **The bars:**
  - The one superiority bar is X3, on the proxy: X − R ≥ +2.0 T, with the paired CI lower bound above 0.
  - The dev bar X8(a) is S_X ≥ S_R, with P = active recounted on the artifact. S at P = total is reported alongside.
- **The earlier draft's gate is dropped.** It required proxy S-proxy ≥ R − 1.0 point plus dev S_X ≥ S_R + 1.0 point.
  For the MoE, its proxy bar was itself a superiority bar of about +2 T, because m is 1.0318 against 1.2037. It
  therefore stacked two superiority bars [C].
- **Pass rates under our recorded noise** [C, varith/power.py, rerun 04:40]. Only the proxy and dev bars are modelled;
  X3's CI condition and X8(b) are left out.

  | True state of the MoE | Adopted gate (X3 + X8) | Dropped draft gate |
  |---|---|---|
  | As good as our 9B MLP-only; R = rc5 | 0.77-0.91 | 0.73-0.83 |
  | The same; R = C1's midpoint | 0.64-0.76 | 0.40-0.45 |
  | Ties R on dev, proxy like the 9B's | 0.39-0.46 | 0.13-0.15 |
  | Like our full-SFT 9B (a true loss) | ≤ 0.01 | ≤ 0.01 |

- **The trade, made explicit** [J]:
  - The adopted gate passes a dev tie about 40% of the time. That costs little expected dev S, but it swaps a measured
    soup for a new base.
  - The dropped gate rejects a MoE as good as our best model more than half the time against C1.
  - Neither gate passes a loss.
  - The rule risk is handled separately, by E1.
- **Dense candidates.** A dense candidate (only if E3 is overruled) needs its own X3 in S-proxy terms, fixed before
  the bake-off runs [J].

**Status and resources** [S/C]:
- **Run 1, sft_t3_q36moe_v94_nr.**
  - Recipe: v9.4 data, 2 epochs, ZeRO-3, routed experts frozen (2.895B of 35.107B trainable), router aux-loss 0.001, a
    save every 1,000 steps [S chain_moe1.sh].
  - At 04:36 it was at step 4,379 of 10,124: 2.9 s per step now, 3.04 on average. Training ends about 09:15-10:00 [M/C].
  - It has no export or scoring step, and its fp32_from_zero epilogue is expected to fail [S chain_moe1.sh l.9, l.49].
- **Before run 1 can be scored:**
  - Its rules must be committed (E2) [S progress.md:3207].
  - A minimal serving path, enough to score it on our own sets: the checkpoint's 16-bit weights, served with Qwen3.6's
    own template at enable_thinking false. run_vllm.py's existing arguments cover this (--gpu-mem 0.92, --max-tokens
    4096, --max-model-len 32768), so no eval/ edit is needed [J; to be checked on the checkpoint].
  - A full path, for packaging, needs changes to package/export.py and package/fp32_from_zero.py. export.py applies a
    4.0e9 Track-3 limit to the total, uses the Qwen3.5-2B template and has an FP32 check [S export.py l.31-32, 59-65,
    130-131; moe/c_training.md §0, §7]. The commit scope is E11.
- **Disk** [M df; C vfeas/disk_calc.py; MoE study]. Units are GiB, as df -BG and chain_v95a's free-space guard use
  them; the MoE study's GB (1e9 bytes) are converted.
  - /home had 892 GiB free at 04:54 (957 GB), against 1,056 GiB (1,134 GB) at 01:03.
    - Run 1's 158 GiB checkpoint is already counted, and each of its saves briefly doubles it.
  - The plan's writes still to come need about 267 GiB at peak, or about 52 GiB net once its optimizer folders are
    deleted (D4(iii)).
  - That leaves about 325-540 GiB above the 300 floor for rebase work. R4's 440-640 GB was computed at 00:05 and is
    stale.
  - Each further MoE training job needs disk:
    - an unpruned MoE run: 158 GiB steady, 316 GiB while saving, plus a 65 GiB export;
    - a heal: 113 GiB steady, 226 GiB while saving, plus 22 GiB.
  - So one MoE training job fits at a time, and two do not (E10).
- **Upload.**
  - X_U's package is about 69 GB [C].
  - Free Hugging Face accounts get 100 GB of private storage, PRO accounts 1 TB [S hub-docs storage-limits.md l.18-19].
  - rc5's two packages already take 20.3 GB [M FREEZE_FINAL_20261218.json], and C1 and G1 add about 20 GB. X_U would
    bring jvv7 to about 110 GB [C].
  - Check the account's plan now (E8).

### 2.4 Dense bake-off, only if you overrule §2.2 (E3)

- **Arms:** a Qwen3.5-0.8B control, LFM2.5-VL-450M and MiniCPM-V-4.6.
- **Data and recipe:**
  - one fixed 10% subset of v9.4: 95,090 rows, stratified by entry × task, seed 42 [C];
  - 2 epochs, each family's version of train/sft.sh: LLM LR 2e-5, vision 2e-6, projector 1e-5, cosine, 3% warmup,
    packing 16k, one GPU per arm.
- **Measures** (new output roots, no dev): MSV-ID Pass 1 and 2; MSV-new Pass 1; the proxy (1,930 Pass-1 and 224
  Pass-2 rows); parse and truncation rates; detection separately; S-proxy with P as it would ship.
- **Go rule, fixed now:**
  - Proxy S-proxy ≥ the control's.
  - MSV-ID Pass 1 and 2 each ≥ the control − 1.0. MSV-new ≥ the control − 2.0.
  - Pass-1 parse ≥ 0.997, Pass-2 parse 1.000, zero truncations.
  - If both challengers pass, the higher proxy S-proxy goes.
- **Precision** [C]:
  - Per-run proxy SD is 0.9-1.8 T, on an S-proxy base of about 0.17. One arm against one control is therefore good only
    to about ±12-23% of S-proxy (95%).
  - A zero-margin go rule fires about half the time at a true tie.
  - A 10% run measures early learning and favours fast learners [J].
- **A go triggers:** three full runs and a soup; the §2.3 gate with its own X3; and new export, trim, validator and
  model-card tooling.
- **Slot:**
  - The bake-off would take GPUs 1, 2 and 7 on Mon Dec 21, about 08:30-18:00, instead of X. G5 starts after it. The
    Track-3 MoE route keeps first claim (E7).
  - Full runs Dec 21 19:00 to Dec 22 ~20:00; decision Wed Dec 23; packaging Dec 23-24 [C/J R4].
- **Cost:** 8-14 GPU-h for the bake-off and 33-100 GPU-h for a full rebase [C R4], plus 1.5-3.5 agent-days per family
  [J R4].

---------------------------------------------------------------------------------------------------------------------

## 3. Track 2

### 3.1 Candidates, ranked

| # | Candidate | Total / at inference / active | Thinks by default | T_base estimate on dev cf | vLLM 0.32.0 / ms-swift | Download | Verdict |
|---|---|---|---|---|---|---|---|
| 1 | Qwen/Qwen3.5-9B (rc5; G1, G5) | 9,653,104,368 / 9,409,813,744 / dense [S] | yes [S] | 0.1335 measured on the October copy, with 1,264 of 3,147 replies truncated (1,214 inside an unclosed think) [M]; 0.15-0.20 on cf thinking, up to 0.24 non-thinking [C/J] | yes / yes [S] | cached | **Keep** |
| 2 | Qwen/Qwen3.6-35B-A3B | 35,951,822,704 / 35,107,181,936 / 3,901,560,176 [M] | yes [S] | unknown; 0.18-0.25 thinking, 0.20-0.32 non-thinking [J] | yes; 65.4 GiB of weights fit one 80 GB GPU at memory utilization ≥ 0.92 [C] / yes [S] | cached, 71.9 GB [M] | **Probe as information** (§3.3). Our recipe's analogue (experts' gate/up) needs 86.6 GiB per GPU on 4 GPUs before activations, 103-107 GiB with them [C R2; MoE study]. A fine-tune would use the Track-3 route's frozen-expert recipe: ~40 GiB per GPU measured on 4 GPUs, about 48-50 GiB on 3 [S/C] |
| 3 | Qwen3.8-27B; Qwen3.6-27B (dense) | 27,781,427,952 / 27,356,728,560 / dense [C] | yes; 3.8 adds a "Reasoning effort is set to xhigh" system message [S] | unknown; 0.18-0.25 [J] | yes / yes (3.8: template qwen3_8) [S] | 55.6 GB each [S] | **Drop** (E6). 27.36B is above 27.0e9 on a literal reading [C]; whether 27B-class dense models need an API is unruled (R4 §4.3); a trimmed copy is 26.12B [C]. One MLP-only run takes 21-32 h on all four of our GPUs, with no soup [C/J] |
| 4 | google/gemma-4-26B-A4B-it | 25,805,936,206 total / 3.8B active [S] | no [S] | 0.20-0.32 [J] | yes / yes [S] | 51.6 GB [S] | **Drop.** It answers without thinking and is strong zero-shot, so T_base is higher. Same MoE memory problem: 62.8 GiB per GPU before activations [C/J] |
| 5 | Qwen/Qwen3.5-4B | 4,659,865,088, dense [S] | yes [S] | 0.135-0.18 [J] | yes / yes | cached | **Drop.** S2 0.081-0.108 [C/J] |
| 6 | Qwen3.5-0.8B / 2B | dense | no [S] | 0.015-0.04 / 0.05-0.20 [J] | yes / yes | cached | **Drop.** A deliberately weak base would look like metric gaming [J: brief rule 13, "metric exploitation"; progress.md:2216], and it would need a checkpoint distinct from Track 3's [S] |

**S2 on one dev revision** [C/J R3 §8.5; fixF/calc_out.txt]:
- **rc5:** 0.091-0.115 at a 9B T_base of 0.15-0.20; 0.072 at 0.24, the non-thinking reading.
- **G1:** 0.094-0.125.
- **27-35B class, thinking by default:**
  - 0.083-0.135 if it gains like our MLP-only 9B (+2.6 to +5.1 T over rc5);
  - 0.074-0.110 for the frozen-expert recipe (+1.0 to +1.5 T), at a T_base of 0.18-0.25.
- **Other classes:** strong non-thinking bases 0.038-0.121; 4B 0.081-0.108.
- rc5's quoted 0.122 mixes the cf3445eb T with the October T_base [C].

### 3.2 Recommendation

1. Keep G1 (decided at _d3's export, about Dec 20 20:15) and, by default, G5 (plan §4.2).
2. Run the Qwen3.6-35B-A3B probe (E4) as information, read with the screen of §3.3.
3. Fine-tune it for Track 2 (X) only if all four conditions of E5 hold. X then takes G5's slot. Expect G5.
4. Leave the 27B models alone (E6).

The MoE study also advises against a Track-2 switch in this window (moe/d_projection_schedule.md §3), for three
reasons: memory, GPU conflicts and the rules flag. Its 0.49 chance of beating G1 assumed that the experts are trained,
and that does not fit our memory. The frozen-expert recipe lowers that chance [J].

### 3.3 Probe of the stock base (information only; no dev)

- **Model:** Qwen/Qwen3.6-35B-A3B at revision 345d467b (cached), with its stock weights, processor and template.
- **Arms:**
  - (d) default settings: thinking on, as its template does by default. The organizers measure T_base this way: "Track
    2 base is measured with default settings" (e-mail of Dec 4, office_hours_log l.21) [S].
  - (n) non-thinking: enable_thinking false, as our yaml would serve it.
  - Both arms: max_new_tokens 4,096, greedy, n = 1.
  - Both run through run_vllm.py's existing arguments (--enable-thinking, --max-tokens 4096, --max-model-len 32768,
    --gpu-mem 0.92). No eval/ edit.
- **Comparator:** plan M8 (the stock 9B in the same two arms), in the same harness, on the same items.
- **Sets:**
  - the full proxy: 2,053 Pass-1 and 224 Pass-2 items;
  - a fixed 1,500-item MSV-ID Pass-1 subsample (seed 42, stratified by modality × task).
  - The subsample is added to M8 for the 9B as well, about 1 GPU-h more [J].
- **Outputs** (new output root): T, parse rate, truncations and opened thinks per modality; C from the local judge.
- **Where:** at TP 1 only. The harness has no TP option, and eval/ is not edited [S run_vllm.py l.24-42; plan D1].
  - GPU 0 on Sun Dec 20, about 08:30-11:30 (after _d4's export), if E4 is answered by 08:00. A 15-minute load test
    comes first. Any remainder goes in the 18:38-19:40 gap.
  - Otherwise Mon Dec 21: GPU 0 from about 04:05, or GPU 2 from about 04:45. Hard stop at 08:00 (GPU 0) or 08:15
    (GPU 2), before the C1 packaging and G5.
  - It costs 2-4 GPU-h [C/J R4].
- **Screen for a fine-tune (fixed now):**
  - ΔTb(a) is the stock Qwen3.6 score minus the stock 9B score, in T points, pooled over both sets, for each arm a.
  - **Test.** Go only if, in every required arm, ΔTb(a) is at most a break-even. The break-even is the ΔTb at which a
    fine-tune 1.5 T above rc5 would tie R. 1.5 T is the top of the frozen-expert prior [J].
  - **Formula.** S2(T_rc5 + 0.015, Tb9 + ΔTb) ≥ S2(T_R, Tb9). Tb9 is the 9B's cf-consistent T_base, paired by arm:
    (d) 0.15 and 0.20; (n) 0.18 and 0.24 [J R3 §8.1, §4d]. C is held at rc5's.
  - **Thresholds** [C, fixF/calc_out.txt]:

    | R | arm (d) | arm (n) |
    |---|---|---|
    | rc5 | +1.98 | +1.88 |
    | G1 at rc5 + 0.5 T | +1.33 | +1.26 |
    | G1 at rc5 + 1.0 T | +0.67 | +0.64 |
    | G1 at rc5 + 1.5 T | 0.00 | 0.00 |

    R is the model adopted at the G1 decision (Sun about 20:30-23:40), with its measured dev T.
  - **Why the old threshold is replaced.** The earlier draft allowed +2.9 points. That figure used the October T_base,
    compared X with rc5, and took R2's +2.0 T, which R2 extrapolated for a dense 27B trained like our 9B.
  - **Required arms: your decision under CLAUDE.md's escalation rule (E4).**
    - Recommended, as our own conservative policy: both arms. Then no base is chosen partly because truncation lowers
      its default-settings score [J: brief rule 13, "metric exploitation"; progress.md:2216].
    - Alternative: arm (d) only, which follows the organizers' written ruling.
    - The symmetric measurement that compliance §8 asks for is not pending. We requested it on Dec 4 ("we ask that both
      be measured the same way"), and the organizers answered "default settings" [S organizer_email_2026-12-04.md:23-25;
      office_hours_log l.21].
  - **Expected result: no-go.** The stronger base will likely score well above the 9B zero-shot, at least when it does
    not think [J].

### 3.4 If go: recipe and gate

- **Recipe:**
  - run 1's recipe [S chain_moe1.sh]: train/sft.sh with the routed experts frozen. Attention, GDN, norms, router,
    shared expert, embeddings and lm_head train at LLM 2e-5, the ViT at 2e-6, the aligner at 1e-5. Router aux-loss
    0.001; ZeRO-3;
  - v9.4 data as in G1, 2 epochs;
  - its own seed, so the checkpoint is distinct and shares no ingredient with Track 3's model;
  - one run, no soup;
  - packaged untrimmed (S2 has no size term), with enable_thinking false;
  - GPUs 1, 2 and 7, so a global batch of 3 (the GPU count is part of the recipe).
- **Recipe risk** [M/J]:
  - This is not our Track-2 recipe. It trains every non-routed weight at full-SFT rates.
  - That is closer to the 9B full SFT, which fell below the stock 9B on unseen sources (0.182 vs 0.226 on unseen_v91)
    and lost 2.23 dev and 3.27 proxy base points to MLP-only training [M, plan §2, §3.4].
  - R3 expects a 27B-class base's margin on unseen-like items to be near 0 or negative unless the recipe limits
    forgetting [J R3 §8.6].
  - Hence the proxy guard below and the lower S2 projection in §3.1.
- **Time:**
  - 13,500 steps at 2.9-3.3 s each take about 11-12.5 h, plus saves and the export [C]; about 48-50 GiB per GPU [C].
  - It launches only under E10's guards: no other MoE training running, and at least 710 GiB free.
  - The earliest start is Mon about 08:30; the decision about Tue Dec 22.
- **Gate against R** (G1 if adopted, else rc5); margins are [J]:
  - **Plan bars:** B1, B2 and B5 against R and against rc5, as plan §5.
  - **New for X: proxy T ≥ R's − 1.0 point.** The proxy is report-only for G1 and G5; this guard binds X because of
    the recipe risk.
  - **E9 is required.** The stock 9B and the stock Qwen3.6-35B-A3B are scored on dev cf3445eb (aggregates; compliance
    §2(e)) in the arm(s) E4 requires. These scorings belong to X's one dev look and are logged in logs/dev_access.log.
  - **One dev look,** with B6(c).
  - **S2 rule.** Adopt X only if S2_X − S2_R ≥ 0.010 in every required arm.
    - S2 = (0.8T + 0.2C)(T − T_base).
    - T and C come from X's dev look and from R's existing aggregates; both T_base values come from E9.
  - **What the rule does** [C, fixF/calc_out.txt]. Simulated for one X run against G1's midpoint, with seed and item
    noise and no transfer error:

    | True S2_X − S2_R | Margin 0.010 (adopted) | Margin 0.005 |
    |---|---|---|
    | 0 (a tie) | about 0.10 | about 0.26 |
    | +0.0105 | about 0.52 | about 0.75 |
    | −0.0074 | about 0.01 | about 0.06 |

    The margin is about 2 points of T_base.
  - **Hidden-set caveat.** A passing X can still score below R on the hidden set. A transfer error of 1-2 points in
    T_base is an S2 standard deviation of 0.005-0.010 [C].
- **Dev looks:** Track 2 keeps at most three: G1, then G5 or X, then V. V is not built if X is adopted.

---------------------------------------------------------------------------------------------------------------------

## 4. Schedule, Dec 20-23 (CET)

Live at 04:36 [M: training logs, df]:
- **GPU 0:** sft_t3_08b_v94_d4 at step 23,513 of 40,500 (1.47 it/s now). Training ends about 07:50-08:05 and the
  export about 08:15-08:30 [C].
- **GPUs 1, 2 and 7:** sft_t2_9b_v94_mlp_d2 at 6,500 of 13,500 (2.48 s/it now, 2.63 on average). Its export is due
  about 10:00. _d3 then starts about 10:10 and exports about 20:15 [C].
- **GPUs 3-6:** MoE run 1 at 4,379 of 10,124. Training ends about 09:15-10:00 [C].
- **/home:** 892 GiB (957 GB) free at 04:54 [M].

| Time | GPU 0 | GPUs 1, 2, 7 | GPUs 3-6 |
|---|---|---|---|
| Sun Dec 20, now-08:30 | _d4 (approved), export ~08:15-08:30 | _d2 (approved) | MoE run 1 |
| 08:30-11:38 | probe: load test, then arms (d) and (n), if E4 is yes by 08:00 | _d2 export ~10:00; _d3 from ~10:10 | Run 1 ends ~09:15-10:00. Default: back to you about 10:00 (E7). With U3: the route's calibration, selection and MS1 |
| 11:38-18:38 | plan scoring: F1, M8 (with the MSV subsample if E4), M1 baselines | _d3 | Default: yours. With U3: heal seed 42 from ~13:30 |
| 18:38-19:40 | free: probe remainder, or run 1's E5 proxy scoring if E2 is committed and the serving path works | _d3 | With U3: heal |
| 19:40-24:00 | v9.5 run 1 (to Mon ~04:05) | ~20:15 _d3 export. GPU 1: G1 decision and Track-2 packaging (~20:30-23:40), then v9.5 run 4 (to Mon ~08:05, export ~08:30). GPUs 2 and 7: v9.5 runs 2-3 (~20:20 to ~04:45) | With U3: heal (ends 19:00-23:45) |
| Mon Dec 21, 04:05-08:30 | free until a hard stop at 08:00: the probe at TP 1 if not yet done, else run 1's E5 proxy scoring | GPUs 2 and 7 free ~04:45-08:15 (hard stop): the other of those two jobs, at TP 1 | With U3: slot 2 (to 05:30-10:15) |
| 08:30-13:00 | C1 decision, packaging and private upload (approved) | ~08:30, E7's order: the route if it claims these GPUs (without U3, X_P's heal), else X if E5 holds, else G5 _d4 | With U3: slot 2, then slot 3 |
| 13:00-24:00 | MoE scoring support, if a serving path exists | X, or G5 _d4 (to ~18:30) then _d5 | With U3: slot 3 (to ~20:30) |
| Tue Dec 22 | V (D6) after G5's decision, if triggered; MoE scoring support | G5 _d5 and its decision (~05:00-07:00), or X's scoring, E9 and gate | With U3: scoring, X1-X8, the X8 dev look; decision target ~20:00 |
| Wed Dec 23 | MoE dry run and packaging, if adopted and E1 allows | Track-2 packaging, if X is adopted | Released by 18:00 at the latest (K4) |

- **Superseded schedule.** The MoE study's task-D schedule put MoE pilots on GPUs 0, 2 and 7 from Dec 21 04:30. Run 1
  on GPUs 3-6 supersedes it.
- **X_P without U3.** X_P can then only be built in Monday's free single-GPU slots and healed on GPUs 1, 2 and 7. K1 (X_P
  built and MS1 passed by Mon 06:00) will then probably be missed, and under the MoE section's own cutoffs that drops
  X_P [J].
- **Agent time (E7).** On Sun Dec 20 the plan's builds come first: pins and gate code by 11:38, M1 by 17:38, the v9.5
  freeze by 19:38 (plan §4.3).
  - MoE, probe and X work pauses whenever a plan cutoff is at risk.
  - Agent outages of 20-56 h are on record, and one more before Dec 28 is likely [S research/feasibility.md l.249-255].
    In an outage the MoE and X branches are dropped first; detached jobs finish, and only the plan's decisions are
    resumed.

What happens to the approved plan:
- **Kept:** all of §4-§6. That covers chain_v95a, the v9.5 build and runs, M1, the pins and gates, the C1 → F1 → rc5
  order and cutoffs, G1, V (D6), packaging, the D4 pre-approvals and the Dec 28 12:00 upload.
- **Delayed:** nothing on the plan's critical path, provided the agent rule above holds. The MoE decision uses 2-3 of
  the 6 buffer days (Dec 22-27), so less buffer is left for outages [J].
- **Dropped or made conditional:**
  - G5 runs unless the Track-3 route (E7) or X (E5) claims GPUs 1, 2 and 7 at Mon about 08:30.
  - Plan §3's "blocked: base lock" verdicts give way to §2-§3 here.
  - Plan §10's "we will not swap a base" becomes "a swap ships only through the E2 gate, and in Track 3 only under
    E1's rule".
  - Plan §8's "not needed: a packaging e-mail" no longer holds for a new base.
  - Plan D1's commit scope is extended only as E11 says.

---------------------------------------------------------------------------------------------------------------------

## 5. Decisions for you (times CET; this table merges the MoE section's U1-U7)

| # | Decision | Recommendation | By | If no answer |
|---|---|---|---|---|
| E1 (U1, U2) | Send the MoE section's §5 e-mail. It asks Q1, whether Qwen3.6-35B-A3B is allowed as a Track-3 base; Q2, whether the ≤ 12B-total cap applies; and Q3, whether P is the active count. If you already have the organizers' words in writing, file them in office_hours_log instead. Optional Q4, only if you want the 27B route (E6): does a dense model with 27.36B parameters at inference (26.12B trimmed) need an API? Do not ask the Track-2 Acc_base question again: the organizers answered it on Dec 4 ("default settings"). Shipping rule: X_U only with Q1 and Q2 in writing; X_P only with Q1 in writing; with the relay alone, R ships. This tightens your 00:20 approval at the shipping step only | **Yes.** You send it (an outward action) | Send today if you can, at the latest Mon Dec 21 12:00 (03:00 PST). The answer is needed by K4 (Wed Dec 23 18:00) | No e-mail: X_U cannot ship, and X_P only with Q1 in writing. Track 3 ships the C1/F1/rc5 winner. D8 stays yours |
| E2 (U4, extended) | One pre-registration, committed with its gate code before any new-base statistic is read. Track 3: the MoE section's §4 (pins, MS1, X1-X8, K1-K5; order C1 → F1 → X; at most three dev looks). Track 2: §3.3-§3.4 here (the probe screen; X's bars with E9 and an S2 margin of 0.010; order G1 → G5 or X → V; at most three looks). One exception to the route's no-read rule: run 1's proxy T is read once, for E5, and never for a Track-3 choice. Also the plan amendments listed in U4: the base swap and expert pruning, one more Track-3 dev look, the organizer e-mail, and D4(i) private upload for X | **Yes** | Sun Dec 20 13:00: before the heal if U3 is yes, and in any case before run 1 is scored | No MoE scoring; no new-base candidate can be adopted |
| E3 | Dense Track-3 bake-off (§2.4), with its downloads (0.9 GB and 2.6 GB [S]) and the LFM licence question | **No.** A 10%-data pilot is good only to ±12-23% (95%) on the proxy | Mon Dec 21 07:00 | Not run |
| E4 | Track-2 probe of the stock Qwen3.6-35B-A3B (§3.3; cached, 71.9 GB [M]), with the MSV subsample added to M8. Also a CLAUDE.md escalation decision: which T_base readings the screen requires. Recommended: both, our own conservative policy against choosing a base because truncation lowers its score. Alternative: default settings only, as the organizers ruled in writing on Dec 4 | **Yes** to the probe (information, and the first TP-1 load test of the MoE); **both readings** | Sun Dec 20 08:00 for the GPU-0 slot; else 22:00 for the Monday 04:05-08:15 slots | No probe; Track 2 stays on the 9B |
| E5 | Fine-tune Qwen3.6-35B-A3B for Track 2 (X, §3.4) on GPUs 1, 2 and 7 instead of G5. All four conditions must hold at Mon Dec 21 about 08:30: (a) the probe passed its screen in every arm that E4 requires; (b) run 1's Pass-1 T on the 1,930 proxy rows is ≥ 0.093, i.e. 0.9 × the 9B MLP-only's 0.1036 [M], with zero truncated replies. Every 0.8B run and rc5's soup score below this (0.032-0.069) [M]. A script reads it once (E2's exception), with run 1 served as in §2.3; (c) no other MoE training job is running or queued, and /home has ≥ 710 GiB free (E10); (d) the Track-3 route does not claim GPUs 1, 2 and 7 (E7) | **Yes, conditional**, checked mechanically. Expect G5: (a) needs a T_base close to the 9B's; (b) needs a serving path and a scoring slot by Monday morning; (c) fails whenever the route trains | Sun Dec 20 22:00 | G5 runs as approved |
| E6 | Track-2 dense 27B (Qwen3.8-27B or Qwen3.6-27B): no 55.6 GB download and no run. A question for you: your "[same for Track 3 27b]" is logged as Track 2's 27B-active line; did the organizers' "no issues" of 00:20 also cover dense 27B-class models? If you have their words, file them. Even if allowed, one MLP-only run takes all four of our GPUs for 21-32 h with no soup, replacing G5 and X, and its S2 projects about even with G1 at best [C/J]. Hosting an API ourselves is not recommended for a team of one | **Drop** | No deadline: an organizer answer during the US weekend is unlikely, and E1's Q4 is optional | Dropped |
| E7 (incl. U3) | GPU and agent priorities. GPUs 0, 1, 2 and 7: approved steps with cutoffs first; then the Track-3 MoE route if it asks (GPUs 1, 2 and 7 from Mon about 08:30; GPU 0 in its free slots); then the bake-off (only if E3 is overruled); then X; then G5. Only one MoE training job at a time (E10). GPUs 3-6 go back to you by default when run 1's training and final save end (about 10:00 today): we kill our reservation, and your harvest loop restarts qwen3-235b (scratch/coordinator/moe/user_vllm/README.txt). Keeping them for the route needs your yes (MoE section U3): until about Tue Dec 22 20:00, at the latest Wed Dec 23 18:00 (K4). We would then release them whenever no MoE GPU job is due within 3 hours. Cost to you: your server and harvest loop stay down until then, about 2.5-3.5 days instead of about 10 h. Agents: the plan's builds come first on Sun Dec 20; MoE, probe and X work pauses whenever a plan cutoff is at risk; in an outage the MoE and X branches are dropped first | **Yes** to the priorities. U3 is your call. Yes keeps X_P, the variant that meets the 12B cap, on GPUs 3-6 at no cost to the plan. No gives you your server back today, but X_P then probably misses K1 and drops, leaving only X_U, which needs Q1 and Q2 in writing | Sun Dec 20 09:00, before run 1 ends | GPUs 3-6 go back after run 1; the order above applies |
| E8 (U5, extended) | Disclosure and form templates for a new base, filled in mechanically on adoption. Q8: total and active counts and expert details. Q9: the new base. Q12: No. Q14: empty. Q15 and Texts A/B: base, maker, licence (Apache-2.0) and recipe, plus, for X_P, the pruning calibration on our training rows. Text C item (1): the base choice and its dev look. Model card and MMBU_EVAL.md: the MoE architecture, expert counts, memory (about 69 GB in BF16 for X_U, about 24 GB for X_P; one H200 at TP 1 [J]) and seconds per question from a dry run. Your actions: update the Step-1 answers (base, parameters, architecture) if they can still be edited. Check jvv7's Hugging Face plan and storage page now. A Free account has 100 GB of private storage and cannot hold X_U's 69 GB on top of the ~40 GB of rc5, C1 and G1 [S/C]. If it is Free, choose between PRO, squashing history and a staging repo | **Yes** | Templates by Tue Dec 22 12:00; the storage check before K5 (Thu Dec 24 18:00) | An adopted package waits for your review; an upload over the quota fails |
| E9 | Required before X can be adopted: score the stock 9B and the stock Qwen3.6-35B-A3B on dev cf3445eb (aggregates; compliance §2(e)) in the arm(s) E4 requires, as part of X's one dev look and logged in logs/dev_access.log. Text C's "We also scored the stock Qwen/Qwen3.5-9B, on the earlier copy only" then changes | **Yes, only if X runs** | At X's gate (about Tue Dec 22) | X cannot be adopted |
| E10 | Disk. (i) One MoE training job at a time on /home. (ii) Launch guards like chain_v95a's wait_launch, in df -BG units (GiB): a route stage needs ≥ 640 free (the 300 floor plus a 316 save peak, with a margin); X needs ≥ 710 (the same plus its 65 GiB export, with a margin). (iii) Pre-approval to delete run 1's optimizer folder (about 92 GiB), and each later MoE run's, as soon as its export is verified, even above 500 free. (iv) Pre-approval to delete the 16-bit model copy inside an exported, verified MoE checkpoint (about 65 GiB each). (iii) and (iv) extend D4(iii), which deletes only optimizer folders, and only below 500 free | **Yes** | Sun Dec 20 13:00 | (i) and (ii) apply anyway, because they protect the CLAUDE.md 300 GB floor. Deletions follow D4(iii) as approved, so X will probably not find room |
| E11 | Code scope for a new base: allow the commits it needs on a separate branch or worktree. Files: package/export.py, package/fp32_from_zero.py, package/param_count.py, package/validate_submission.py (it sets active = total and applies the Track-3 limit and the 27B warning to the total), package/submission.py, package/model_card.py, train/trainable_args.sh, train/sft.sh where needed, train/trim_vocab.py, a new expert-prune tool, and their tests. Also a feature entry for the route, run alongside feat-029 and feat-030, as D1 allowed for feat-030. Pin the C1, F1 and G1 packaging to a commit made before these changes; chain_v95a already runs from a snapshot of 6924996. eval/ stays unedited, and MoE scoring uses run_vllm.py's existing arguments | **Yes** | Sun Dec 20 13:00 | No MoE packaging code; the route stays information only |

- **U6 (download).** Nothing to decide: the download finished at 00:23:59.
- **U7 (Track 2: stay with G1, G5 and V).** It agrees with §3.2 on the default. This addendum adds only the information
  probe (E4) and a conditional X (E5), which is expected to default to G5.
- **Downloads.** None is recommended: the 27B (55.6 GB) depends on E6, and LFM2.5-VL-450M and MiniCPM-V-4.6 on E3.

---------------------------------------------------------------------------------------------------------------------

## 6. Still blocked or pointless, even with the forms open

| Item | Rule or measurement |
|---|---|
| Dense Track-3 bases of 1.6-4.66B (Qwen3.5-2B/4B, Qwen3-VL-2B/4B, InternVL3.5-2B, LFM2.5-VL-1.6B/3B, granite-vision, Ministral-3-3B) | They need 1.08-1.20× rc5's base [C]. Our 2B measured 0.93-0.99 [M/C]. The FAQ expects "a well-trained 1-2B model to beat a 4B one" [S] |
| Going below 0.73B | On our size curve, +1 to +7.5% S for the 0.26-0.45B class. Only at an equal base, +5 to +11% [C]. The one measured case collapsed [M]. No Qwen VLM below 0.8B exists; Qwen3-0.6B and the other sub-0.8B Qwen repos are text, embedding, ASR or TTS models [S] |
| Dense Track-3 bases over 4.66B (Gemma-4-E2B 5.12B, InternVL3_5-4B 4.73B, OctoMed-4B, Molmo2-4B) | Over the cap. The FAQ calls Gemma-4-E2B invalid [S] |
| Compressing a larger dense model to ≤ 4.66B | The 4B-base sentence still bars it unless the answer to E1's Q1 extends to it. About −8% S even if allowed [S plan §3.1] |
| Sparse upcycling of Qwen3.5-0.8B into an MoE | Inside the brief's caps now that the forms are open, but it is a new architecture recipe with no evidence and no time before Dec 28 [J] |
| Liquid d1-* | Not autoregressive: they answer "in one forward pass ... without generating tokens". Custom code. Plausibly the judge's family [S/J] |
| LFM3-VL-2B, Qwen4-35B-A3B, ZAYA1-VL-8B | Not runnable in vLLM 0.32.0. They would need a declared transformers runner at a newer version, custom code under organizer review, or a transformers fork. The first two are allowed, but costly and risky over the holidays [S guide l.79, l.105-107; J] |
| Moondream 3, MedGemma, Qwen2.5-VL-3B, FastVLM | Licences: BSL binds derivatives; HAI-DEF is gated with flow-down terms; research-only [S] |
| Track 2: Qwen3.5-122B/397B, Qwen3.8-Flash-Next, Qwen3-VL-235B, InternVL3.5-241B | 245-807 GB: TP > 1 at evaluation (unruled), and not trainable on 4 × 80 GB. The 241B is over 27B active [S/C] |
| Track 2: dense models well over 27B even after a trim (Gemma-4-31B, Qwen3-VL-32B, InternVL3.5-38B, Muse-Glimmer-30B, EXAONE-4.5-33B) | An API would be needed [C] |
| Track 2: strong non-thinking bases (InternVL3.5, Qwen3-VL-Instruct, Gemma 4, MiniCPM-V-4.7) | Higher T_base; S2 mid ×0.76 of rc5's [C/J] |
| Track 2: a weaker base picked for its low T_base | Would look like metric gaming [J: brief rule 13, "metric exploitation"; progress.md:2216]. It is a CLAUDE.md escalation, not a compliance §7 item |
| Track 1 | Needs the same organization to pre-, mid- and post-train the model [S] |
| Quantization, QAT, KV compression, speculative decoding, token pruning | Unchanged: BF16/FP16 only, no auxiliary models, no yaml keys; inference time is not scored [S plan §3.3] |
| Custom code (trust_remote_code true) | Can now be declared, but it needs organizer review over the holidays, and "violations are disqualifying" [S]. No recommended candidate needs it [S] |

---------------------------------------------------------------------------------------------------------------------

## Sources

- **Research notes,** in /home/prachh/work/tmp/claude-1004/s/144304640479/scratchpad/overhaul/rebase/:
  - r1_t3_candidates.md (R1), r2_t2_candidates.md (R2), r3_evidence_projections.md (R3, with r3_calc.py and
    r3_calc_out.txt), r4_feasibility_rules.md (R4);
  - the MoE study:
    - moe/moe_section_draft.md, "the MoE section": recipe §2, schedule §3, gate §4, e-mail §5, decisions U1-U7;
    - moe/a_rules.md: the rules, and the P conflict in §4;
    - moe/c_training.md and moe/c_tools/c_calc_out.txt: memory, disk, time, packaging, the 72/76-expert counts;
    - moe/d_projection_schedule.md, moe/d_work/d_mc_out.txt and moe/d_work/d_mc2_out.txt: projections and simulations.
- **Reviews and this revision's arithmetic,** in /home/prachh/work/tmp/claude-1004/s/144304640479/scratchpad/:
  - varith/check.py, varith/power.py, varith/t2.py and varith/power_t2.py (rerun 04:40; same outputs);
  - vfeas/disk_calc.py, vfeas/disk_calc_out.txt and vfeas/storage_limits.md;
  - fixF/calc.py and fixF/calc_out.txt: break-evens at the 72-expert counts, gate shares on R3's range, the Track-2
    screen thresholds, the E9 gate rates, bake-off precision and size-curve ratios.
- **Repo:**
  - docs/overhaul_plan_2026-12-19.md §1-§5, §8, §10; progress.md:3175-3207 (commits 33bd40a, c7671c0, e20ac00);
  - docs/office_hours_log.md l.21, l.22, l.26, l.27; docs/organizer_email_2026-12-04.md:23-25;
  - docs/compliance.md §2(e), §7, §8; "MMBU Challenge — Submission Guide.md" l.79, l.105-107;
  - package/export.py l.31-32, 59-65, 130-131; package/validate_submission.py l.451-469;
    eval/harness_replica/run_vllm.py l.24-42; eval/eval_checkpoint.sh l.13, l.20;
  - MMBU_challenge_update.pdf via pdftotext (rebase/brief.txt), with the line numbers given above.
- **Measurements, all aggregates:**
  - /home/prachh/work/mmbu/logs/dev_scores/soup_t3_08b_v94@cf3445ebef35.json (T 0.2839, base 0.3841);
  - /home/prachh/work/mmbu/logs/dev_scores/sft_t2_9b_v94_mlp@cf3445ebef35.json (T 0.3939, base 0.4696);
  - /home/prachh/work/mmbu/logs/dev_scores/stock_qwen3.5_9b.json (T 0.1335, 3,147 items);
  - proxy and MSV-ID per run: /home/prachh/work/mmbu/scratch/coordinator/moonshot_v94/gate_v94_t3/decision.txt and
    gate_v94_t2/decision.txt.
  - /home/prachh/work/mmbu/release/FREEZE_FINAL_20261218.json (package sizes).
- **Live state, 2026-12-20 04:36 CET:**
  - progress lines of /home/prachh/work/mmbu/logs/sft_sft_t3_q36moe_v94_nr.log, sft_sft_t3_08b_v94_d4.log,
    sft_sft_t2_9b_v94_mlp_d2.log and chain_v95a.log;
  - df -BG and df -B1 /home (04:34 and 04:54);
  - /home/prachh/work/mmbu/scratch/coordinator/moe/chain_moe1/chain_moe1.sh and user_vllm/README.txt.
