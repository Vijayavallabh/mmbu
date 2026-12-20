# Overhaul analysis and plan for Track 3 and Track 2 (2026-12-19)

**Status: drafted by the assistant; APPROVED by the user on 2026-12-19 at 23:38 CET: "approve all your
recommendations and start the runs asap"** (D1-D7 as recommended in §8; D8 stays the user's). The first runs started at
23:43 CET (chain_v95a: sft_t3_08b_v94_d4 on GPU 0; sft_t2_9b_v94_mlp_d2, then _d3, on GPUs 1, 2 and 7). It answers the
user's request of 2026-12-19 for a complete, objective overhaul of model selection, compression and inference,
fine-tuning and the dataset recipe for both tracks.

**Correction of a premise (user, 2026-12-19 23:47 CET): "understand that I can basically change all the options that I
have submitted in the earlier forms".** The Step-1 base lock that §1-§3 rely on therefore does not hold. The Submission
Guide agrees ("You may change the base declared at registration; Track 2 bases must be instruct models"). The rules of
the brief and the guide stay (Track 3 base ≤ 4B and P cap 4.66B; Track 2 base instruct, an API above 27B active; BF16/FP16;
no auxiliary models; custom code within the guide's limits). Base swaps are re-evaluated in an addendum; the approved runs
continue meanwhile.

**Second premise update (user, 2026-12-20 00:05-00:20 CET):** Track 3 is judged by ACTIVE parameters (about 4B) and
Track 2 by 27B active; "Organizers have no issues with the changes and you have my full approval for above". A Track-3
MoE route (Qwen3.6-35B-A3B, 3.41B active after the vocabulary trim) is being added (office_hours_log 2026-12-20 row).
**Amendment (user approval of the addenda, 2026-12-20 09:35 CET):** the relay alone does not allow designating an MoE;
the organizers' written answers are required (docs/overhaul_addendum_moe_2026-12-20.md section 5; office_hours_log).

How it was made:
- Eight independent read-only researchers covered: the rules; our own lever history; the data mix; compute and
  calendar; and the literature on compression, inference optimization, fine-tuning and base models.
- Three planners each wrote a full plan from a different angle, three judges scored them, and one agent merged them.
- Three rounds of adversarial verification followed:
  - The merged plan had 6 must-fix and 19 should-fix problems. Two of its checks could not be built, and its stacked
    bars would veto a sound model 30-40% of the time. Its decision machinery was replaced.
  - This plan's first draft had 3 must-fix and 21 should-fix problems; the second had 0 must-fix, 8 should-fix and 15
    minor. All are fixed here.
- Working files (research notes, plans, verifier findings) are in
  /home/prachh/work/tmp/claude-1004/s/144304640479/scratchpad/overhaul/, which is scratch space and not durable.

Words used here:
- "Dev" is the public dev revision cf3445eb (3,107 items), scored with our replica parser and local judge.
- "MSV-ID" is our in-distribution holdouts. "MSV-new" is the holdouts of the v9.3s and v9.4 datasets.
- "Proxy" is our unseen-source set, unseen_v92.
- Points are percentage points.
- [E] marks an estimate. **No internal number here is hidden-set performance.**

---------------------------------------------------------------------------------------------------------------------

## 1. Bottom line

1. **Our absolute level cannot be called "severely underperforming", and it cannot be confirmed as good either.**
   - Dev T is 0.284 (Track 3) and 0.394 (Track 2) on revision cf3445eb. That revision scores our models 8-10 points
     higher than the October copy, so on the paper-era scale we sit near 0.20 and 0.30.
   - On the MMBU paper's hard public split: Opus-5.5 0.370, Sonnet-5.5 0.318, GPT-6-Sol 0.288, and the only
     open-weight model, Qwen3.8-27B, 0.197.
     - Track 3 is level with that open-weight model at 1/37 of its size and below the frontier models.
     - Track 2 sits between GPT-6-Sol and Sonnet-5.5.
   - Those references are zero-shot. Other teams fine-tune on MMBU's sources as we do, and there is no leaderboard,
     so our standing against them is unknown.
   - Four specific defects are real:
     - **The 0.8B's counting is unstable and was invisible to every gate.** Counting is 0.16% of our rows against 6.7%
       of dev items, and the 0.8B soup fell from 0.416 (v9.3s) to 0.266 (v9.4). The cause is unknown: v9.3s and v9.4
       had the same counting rows. The 9B counts well on those same rows (0.62), and the 2B on the similar v9.1 rows
       (0.58 for single runs, 0.59 for its soup).
     - **v9.4 coincided with a pathology drop in all four models:** pathology domain 0.389 → 0.294 (0.8B soup) and
       0.501 → 0.391 (9B). It is unablated. MSV-ID holds a few hundred older histopathology items, but no gate reports
       a pathology slice.
     - **Transfer to sources we never trained on is weak:** proxy T 0.069 / 0.104, against 0.70 / 0.72 on held-out data
       of trained sources.
     - **No gate holds a counting item.**
2. **Most of the requested candidates cannot raise our score.** §3 gives the rule or measurement for each:
   - base swaps are blocked: both bases are locked by the Step-1 form;
   - compressing a larger model into Track 3 is blocked: "the largest base model allowed is a 4B model";
   - MoE expert pruning (REAP, MAEP, STUN, CRISP) does not apply: our bases are dense;
   - quantization and QAT are blocked: BF16/FP16 only;
   - token pruning and KV-cache compression are blocked: custom code has been off since Step 1;
   - speculative decoding is blocked: no auxiliary models;
   - and inference time is not scored at all.
3. **What can still move the score before the Dec 28 upload cutoff** is targeted data and weight averaging:
   - **Track 3:** v9.5 is v9.4 with its 1,507 counting rows replaced by about 13,000, made by lifting a 2% counting
     cap that has no documented basis. Four data-order runs are averaged (a "soup"). A fourth v9.4 run gives a
     fallback soup.
   - **Track 2:** the first 9B soup, of three (optionally five) MLP-only v9.4 runs.
   - Soups are the only recipe lever that beat noise every time we measured it (5 of 5).
4. **Expected effect and chances** [E] (§4.4 has the basis):

   | Candidate | Dev effect if it ships | Chance it ships | Hidden-set effect if it ships |
   |---|---|---|---|
   | Track 3, C1 (v9.5 soup) | +0.5 to +1.6 base: the counting part is +0.8 to +1.7, net of about −0.4 ± 0.5 elsewhere and the fourth run | about 0.5-0.6 | about +0.4 base (+1.1% S; +0.3 to +0.6) at a 3% hidden counting share and 0.75 transfer; range about 0 to +1.7 |
   | Track 3, F1 (fallback soup) | +0.1 to +0.3 base | about 0.75 if C1 fails (judgment) | about +0.2 base |
   | Track 3, a change of either kind | — | about 0.85 | — |
   | Track 2, G1 (first 9B soup) | +0.5 to +1.5 T | about 0.6-0.7 (judgment) | +0.4 to +1.2 T (+2 to +7% S2) |

   These gains are modest. The one large lever, coverage of the MMBU sources we lack, cannot be built, stamped and
   checked before Dec 28.
5. **Decide in one message** (§8):
   - **D1:** approve the plan, its bar changes and the GPU window.
   - **D2:** lift the counting cap and rule that this counts as data selection.
   - **D3:** add a counting section to the held-out question bank.
   - **D4:** standing pre-approvals.
   - **D5:** approve the conditional disclosure templates.
   - **D6, D7 (optional):** the Track-2 WiSE test and two more 9B runs.

   With no answer, nothing runs and rc5 stays.

---------------------------------------------------------------------------------------------------------------------

## 2. Premise check

| Claim behind the request | Verdict | Evidence |
|---|---|---|
| Our absolute scores are severely low | **Untestable** | Dev T 0.284 / 0.394 raw (logs/dev_scores/soup_t3_08b_v94@cf3445ebef35.json, sft_t2_9b_v94_mlp@…), about 0.20 / 0.30 on the paper-era copy (cf3445eb scores our models 8-10 points higher). MMBU v2 Table 4, hard public split (zero-shot): Opus-5.5 0.370, Sonnet-5.5 0.318, GPT-6-Sol 0.288, Qwen3.8-27B 0.197. Track 3 is level with the only open-weight reference and below the frontier models; Track 2 sits between GPT-6-Sol and Sonnet-5.5. Our competitors fine-tune on MMBU's sources too, and their scores are unknown |
| Track 3 stopped improving | **True on the headline; mostly counting** | Soup base 0.3864 (v9.1, aligned metadata judge) → 0.3841 (v9.4). Without counting, the 0.8B's single-run T rose from 0.257 (v9.1) to 0.271 (v9.4), flat at v9.3s; soups 0.280 → 0.285 |
| v9.4 brought regressions | **True, unablated; the gates did not report them** | 0.8B counting runs 0.024 / 0.256 / 0.290 (v9.3s soup 0.416). Pathology domain −9.5 (0.8B soup), about −13 (0.8B runs), −11 (9B). Light microscopy −3.4 (soup), −3.1 (9B). MSV-ID has no counting item and no SPIDER item; overall MSV-ID did not move (+0.01) |
| Generalization to unseen sources is weak | **True: the real weakness** | Proxy T 0.069 / 0.104. On unseen_v91 the stock 9B (0.226) beat our full-SFT v9.1 9B (0.182; eval/proxy_unseen_v91/report_t2.json). On unseen_v92, MLP-only beat full SFT by +3.27 base points (docs/strategy_update_2026-12-04.md:99-104) |
| Model selection is wrong | **Not supported, and locked** | Bases are final since Dec 10 (docs/office_hours_log.md:21). The 2B lost on S (S ratio 0.93-0.96; progress.md:2250). The 9B's default thinking keeps T_base low: 1,214 of 3,147 stock replies were cut off |
| The compression and inference pipeline needs an overhaul | **Not a score lever** | P counts parameters, not bits; BF16/FP16 only; no auxiliary models; inference time not scored. We run at 0.28 s (Track 3) and 0.83 s (Track 2) per question against a 10 s average |
| The dataset strategy is flawed | **True, in specific ways** (§7.1) | Counting starved by a 2% cap that has no documented basis. Per-class quotas make entry weight follow class count. One 39.7k-row block (SPIDER) coincided with the pathology drop. 0% general or medical-VQA rows, against the plan's own 25% target |

---------------------------------------------------------------------------------------------------------------------

## 3. Trade-off analysis

Verdicts:
- **use**: in the recipe.
- **test**: a pre-registered candidate.
- **drop**: allowed, but our evidence, the arithmetic or the calendar says no.
- **blocked**: an organizer rule ([org]) or our own rule ([own]) forbids it.

Arithmetic:
- Track 3: S = base × 1.2037, so +1 base point = +2.6% S.
- Track 2: S2 = base × (T − T_base), so +1 T point ≈ +5.5% S2.

### 3.1 Track 3: base models and compression

| Candidate | Verdict | Decisive rule or evidence | Effect on S | Cost |
|---|---|---|---|---|
| Keep Qwen/Qwen3.5-0.8B, dense, P 729,738,304 after the ASCII vocabulary trim | **use** | Declared at Step 1. FAQ: organizers "expect a well-trained 1-2B model to beat a 4B one" | baseline | — |
| Qwen3-VL-4B | **blocked** [org] | Base lock: "the step 1 form should be the final base model decided and you can update it as needed until the deadline of the form (Dec 10)" (docs/office_hours_log.md:21). Even if allowed: multiplier ≈ 1.00 vs our 1.204, so it needs a 20% higher base; our measured size elasticity is 0.03-0.08 | [E] −4 to −12% | — |
| InternVL3.5-8B | **blocked** twice | Over the 4.66B cap; "The largest base model allowed is a 4B model" (brief, Track 3 rule 2); base lock | not submittable | — |
| Qwen3.5-2B / 4B | **blocked** [org] | Base lock. Measured: 2B S ratio 0.93-0.96 on the same data | 2B −4 to −7% (measured); 4B [E] −4 to −12% | — |
| Sparse MoE VLM (≤ 12B total, ≤ 4B active) | **blocked** [org] | Base lock; the 4B-base sentence; P basis for an MoE is ambiguous (brief: active; FAQ paraphrase: total) | multiplier 0.91-1.03 | — |
| A larger model compressed into ≤ 4B: Minitron-style pruning of an 8-9B, an expert-pruned 30B-A3B, KD that inherits its weights | **blocked** [org] | The 4B-base sentence bars a larger base however it is compressed. Even if allowed: 50% expert pruning keeps 86.7-91.2% (MAEP, arXiv 2611.05927) | [E] about −8% | — |
| REAP (2510.13999), MAEP (2611.05927), STUN (2409.06211), CRISP (2610.37442) | **drop** (not applicable) | All four exist. They act on MoE experts and our base is dense. Expert pruning cuts total, not active, parameters; STUN's second stage only zeroes stored weights; CRISP is a runtime scheduler | 0 | — |
| Logit KD into the 0.8B | **drop** | Allowed (no teacher restriction). Measured: +0.0002 dev base (v9.1), proxy −0.57 n.s. | ≈ 0 | about 11 GPU-h per student |
| On-policy KD on unseen-source prompts (arm A5) | **drop** | Its pre-check passed (an AdaOPD gap of 0.389 nats), but you dropped it on Dec 10: no approved unseen-source prompt pool exists. There is still none, and no time to build one | unknown | a pool, a teacher, more than 1 day |
| Uniform FFN-width pruning of the 0.8B, 3584 → 2560 (arm A6) | **drop** | It loads natively in vLLM 0.32.0, but a lossless cut gains only +1.1% S. Break-even is a 0.42 base-point loss, below our 1.52-point dev floor. No ≤ 2B VLM study reaches the 98.9% retention it needs, and our own 64k vocabulary trim (−8.8% P) cost 4.63 base points. GDN-head or layer cuts were never registered; depth pruning was dropped on Dec 4 | [E] −1 to +0.5% | about 1 GPU-day plus a gate |
| Sparse upcycling into a Qwen3.5 MoE | **blocked** [org] | The class is native in vLLM, but Step 1 declared a dense model (total = active), and the MoE P basis needs a ruling that cannot come in time | — | — |
| Non-uniform or ViT-head pruning, a narrower projector, a second encoder | **blocked** [org] | Needs custom code; trust_remote_code must match Step 1's "No" | — | — |
| Unstructured or N:M sparsity | **drop** | Zeros are stored parameters and still count in P | ≤ 0 | — |
| Vocabulary trims to 64k / 32k rows | **drop** | Measured −4.63 / −8.16 base points, against break-evens of 0.35 / 0.55 at today's base (0.28 / 0.44 at the Dec 7 test's base) | −11 / −20% | — |

### 3.2 Track 2: base models and compression

| Candidate | Verdict | Decisive rule or evidence | Effect on S2 | Cost |
|---|---|---|---|---|
| Keep Qwen/Qwen3.5-9B instruct, dense, P 9,409,813,744 | **use** | Declared at Step 1. Its default thinking truncates the stock model, which keeps T_base low | baseline | — |
| Qwen3-VL-235B-A22B | **blocked** [org] | Base lock. Also about 470 GB in BF16, so 4+ GPUs at evaluation (unruled) and untrainable on our 4 free H100s; a stronger default model raises T_base | [E] negative | — |
| Qwen3-VL-30B-A3B, InternVL3.5-30B-A3B | **blocked** [org] | Base lock. Even if allowed: no default thinking and stronger zero-shot, so T_base would rise to about 0.15-0.25, and they would need +1 to +8 final-T points just to tie | [E] likely negative | — |
| Qwen3-VL-32B or InternVL3.5-38B compressed below 27B active (structured pruning, STUN, MAEP, REAP, CRISP; with or without QAT or LoRA recovery) | **blocked** [org] | Base lock. S2 has no size term, so compression only removes accuracy; STUN, MAEP and REAP apply to MoEs only | [E] negative | — |
| Pruning, STUN/MAEP/REAP or QAT of our 9B | **drop** | dense model, no size term, quantized checkpoints refused | ≤ 0 | a chain plus a gate |
| KD from a larger Apache-2.0 Qwen3.5 teacher | **drop** (this window) | Allowed, but no fine-tuned teacher exists. Literature: KD costs 2.7-4.5 points out of distribution; ours measured ≈ 0 | [E] ±1 T | a teacher fine-tune (more than 1 day) plus a KD chain |
| A weaker base to lower T_base | **blocked** | base lock; it would also look like metric gaming | — | — |

### 3.3 Inference optimization (both tracks)

The rules that decide this section:
- only the listed `mmbu_eval.yaml` keys are accepted, and none sets quantization, KV dtype, speculative decoding or
  LoRA (Submission Guide);
- teams cannot set decoding;
- BF16/FP16 weights only ("Quantized checkpoints (AWQ, GPTQ, etc.) are not accepted");
- no auxiliary models (brief rule 3);
- custom code must match Step 1, which declared none;
- inference time is not scored (FAQ).

There is also little to compress. Items carry one image, mostly ≤ 512 px (64-256 visual tokens), and Qwen3.5 keeps
a KV cache in only a quarter of its layers.

| Candidate | Verdict | Why | Effect on S | Cost |
|---|---|---|---|---|
| QUOTA (W4A4 + 4-bit KV; arXiv 2604.17320) | **blocked** | quantized checkpoints refused; no KV-dtype key; custom kernels; P counts parameters, not bits | 0 at best (−4 to −7% reported) | — |
| FP8 / INT8 PTQ | **blocked** | BF16/FP16 only | 0 | — |
| QAT, LoRA recovery | **drop** (not applicable) | evaluation runs in BF16, so there is nothing to recover | 0 | a recovery run |
| FastV (2403.06764), VisPCO (2604.15188), EntropyPrune (2602.17196; nothing named "EntropyPruner" was found), HTC-VLM (2512.08240) | **blocked** | They need a custom forward pass, and trust_remote_code is off. VisPCO adds a learned module and HTC-VLM an external tokenizer. Token pruning is documented to break localization, and 35% of dev items are grounded or detection | ≤ 0 | — |
| AVTP (2608.26806) | **drop** | multi-image only; MMBU sends one image per item | 0 | — |
| VL-Cache (2410.23317) | **blocked** | engine-level, no key; short prompts | 0 | — |
| VeriCache (2605.17613), QuantSpec (2502.10424), SpecVLM (2509.11815 / 2508.16201), MTP self-speculation | **blocked** or **drop** | a draft model is an auxiliary model; no key; decoding is the organizers'; each is lossless by design, so S cannot change | 0 | — |
| Larger processor min_pixels | **drop** | measured (S6): native −4.8 / −10.0 MSV points, detection collapses | negative | a chain trained at the new setting, plus evaluation |
| Thinking on by default | **drop** | measured 0.000 on the 2B; the stock 9B left 1,214 thinks unclosed | ≤ 0 | evaluation only |
| Original-image-size line in the prompt | **blocked** | needs a custom processor; measured +0.58 detection points, n.s. | — | — |

Keep rc5's packaging settings: stock processor, enable_thinking false, max_model_len 32768, BF16, TP 1.

### 3.4 Fine-tuning techniques (both tracks)

| Candidate | Track 3 | Track 2 | Decisive evidence | Effect | Cost |
|---|---|---|---|---|---|
| Full SFT (LLM 2e-5, ViT 2e-6, projector 1e-5, 2 epochs) | **use** | replaced | the recipe behind every Track-3 result | baseline | 8.4 GPU-h per 0.8B run |
| MLP gate+up-only SFT, LR 1e-5 | **drop** (weak prior at 0.8B) | **use** | 9B vs full SFT: dev +2.23 base, proxy +3.27 base, MSV-ID −1.58. Literature: gate+up tuning forgets far less than full tuning (held-out −2.1 vs −27.4; arXiv 2510.08564). At 0.8B the stock model parses 14.5% of replies and scores T 0.011 on unseen sources, so there is little knowledge to protect | T2 kept | 30 GPU-h per 9B run |
| Same-recipe soups (data-order runs averaged) | **use** | **use** (the first 9B soup) | 5 of 5 soups beat their runs' mean: dev +1.1 to +2.1 base, proxy +0.7 to +2.6 T, MSV-ID −0.1 to −0.5. The organizers allow one merged model and ask that it be compared with the best single checkpoint | T3 +0.1 to +0.3 base per added run; T2 [E] +0.5 to +1.5 T | the runs only |
| Cross-version soups (v9.2-v9.5) | **drop** | **drop** | They would dilute v9.4's measured coverage gains (MRI +14 to +17), and no gate could see it: MSV-new holds no RadImageNet-VQA item. They also need an amendment to soup rule C5 | [E] −0.5 to +1.2 | evaluation only |
| Lower-LR or frozen-ViT runs; cross-recipe soups | **drop** | **drop** | other-regime evidence only; at 0.8B, averaging stock-valued tensors in acts like WiSE, which cost 6.7 ID points | [E] 0 or negative | 8.4 GPU-h each |
| Staged encoder → projector → LLM unfreezing | **drop** | **drop** | helps only when a new connector is trained (MedM-VL 2504.04323); single-stage is better for aligned VLMs (Prismatic 2402.07865); our ViT already trains at 0.1× the LR | [E] 0 ± 1 | a full chain |
| LoRA | **drop** | **drop** | learns less at our data scale (950k rows × 2 epochs; arXiv 2405.09673) | [E] −1 to +1 | a full chain |
| ConceptVLM (npj Digital Medicine 2026) | **drop** | **drop** | exists: LoRA with a concept-dictionary loss mask for long answers; our targets are short labels | ≈ 0 | a full chain |
| Multi-domain LoRA experts merged (TIES, DARE) | **drop**: at 1-2B the best merge sits 7-15 points below the experts (MergeMedBench 2607.15661) | **drop**: per-domain 9B experts cost about 30 GPU-h each, no domain split is defined, and at 7B and above merging is competitive in the literature but untested against joint SFT | T3 negative; T2 unknown | T2: 4+ experts × 30 GPU-h |
| WiSE-FT toward the stock weights | **drop** | **optional test** (D6) | At 0.8B and 2B: large ID losses. 9B full SFT at α 0.75: unseen_v91 +1.69 base, ID −0.45, failing its +2.0 bar. Untested on MLP-only | T2 [E] −0.5 to +1.0 T | evaluation only |
| GRPO visual RFT: MedVLM-R1 (2502.19634), Visual-RFT (2503.01785), VRFT-Aug (2602.10619), Med-R1 (2503.13939) | **drop** | **drop** | The large reported gains come from multiple-choice, few-shot or classes the base already knows. After heavy SFT they are about 0 (Lingshu 61.8 → 61.5), and MedVLM-R1's authors note "performance drops substantially on open-ended questions". VRFT-Aug's prompt augmentation changes the test prompt, which is not allowed. Ours: +0.25 to +0.9 MSV points, with 55% of rollouts already 8/8 | ≈ 0 | 30-60 GPU-h |
| Counting-only GRPO | **drop** | **drop** | its +17.9 came from an untuned base; the data fix is cheaper and measurable | [E] 0 to +0.5 base | 20-30 GPU-h |
| RL with an LLM-judge reward | **blocked** [own] | **blocked** | compliance §7; evaluator exploitation | — | — |
| Text distillation from our fine-tuned 9B | **blocked** [own] | n/a | open rule C2 | — | — |
| Replay of stock Qwen3.5 answers on approved images | **drop** (this window) | **drop** (this window) | Needs the C4 confirmation of the stock Qwen3.5 card licences before any replay text is generated (docs/strategy_update_2026-12-04.md:212), then a generation run and its own bar. Never run; unmeasured | unmeasured | a C4 check, a generation run, a chain |
| General or medical-VQA data | **drop** (this window) | **drop** (this window) | Third-party sets with GPT-written text are allowed with disclosure (compliance §6), but none has a ledger row: each needs your stamp, a build and its own bar. Unmeasured | unmeasured | stamps, a build, a chain |

### 3.5 Data strategies (both tracks)

| Candidate | Verdict | Decisive evidence | Effect | Cost |
|---|---|---|---|---|
| **Lift the 2% counting cap**, use the mixture's existing quota (50 per count bucket, ≤ 3 uses per record), count each image once | **use** (D2) | The cap comes from MMBU_PLAN.md §7 WS3 (l.264, "counting: ≤2%, folded into ungrounded") and binds per dataset (data_engine/build_shards.py:190-194). The brief confirms that counting is folded into ungrounded classification and that counting tasks are few; the 2% figure has no documented source. Dev holds 6.7% counting items, where the 0.8B is unstable (runs 0.024-0.290). hyperkvasir and kvasir_seg hold the same 1,000 polyp images with different counts, so only kvasir_seg's are used. It is a hypothesis that more rows stabilize the 0.8B; M1 tests it in-distribution | [E] T3 dev +0.8 to +1.7 base; T2 0 to +0.3 T | CPU hours; one T3 chain |
| Fill endoscopy counting first | **drop** | rests on a 0.98 correlation across runs that infers dev's task-by-modality makeup; that reads as test-set discovery (brief rule 13) | — | — |
| SPIDER ×4 (39,675 rows) at half weight | **drop** (this window) | Dev-only and unablated: pathology −9.5 to −13 and light microscopy −3.4 after SPIDER entered. The non-dev case is weak: the v9.4 scale ruling halved RadImageNet-VQA, not SPIDER, and P-11 deliberately kept SPIDER at 1.0. SPIDER is non-commercial, so its own private items may lose. No unseen-source pathology check can be built (the reserve sets give fewer than 30 usable items), and MSV-new is 42% SPIDER holdouts, so it would fall by design | [E] −0.3 to +0.3 base on the hidden set | — |
| Per-entry cap 9,000 / per-source cap 18,000 | **drop** (after the challenge) | unmeasured; changes 16% of rows; would confound the counting fix | [E] −0.4 to +1 | a chain |
| Full-context filter (drop the 5% no-context rows) | **drop** (after the challenge) | unmeasured; the hidden set is full-context, but the hedge rows were never ablated | [E] ±0.3 T | a chain |
| Modality re-weighting | **drop** | toward the hidden-share counts (now quarantined): measured −1.33 ID against a +1.5 bar, CT −5.38 (exp_mix). Toward dev shares: untested, and copying dev shares into weights would be dev tuning | negative | — |
| More JSON replies; no thinking branch | **drop** | parse is already 0.99-1.00 | ≤ 0.3 T | — |
| Single-value medical-domain targets | **drop** | the official metadata judge is unknown; choosing a convention by judge acceptance is evaluator-oriented; no documented basis for "first-listed" | unknowable | — |
| Mixed-resolution storage for all modalities | **drop** (after the challenge) | radiology-only test: +1.0 at 299 px (n.s.), +3.0 at 224 px, −0.8 native; a re-render takes 10-33 h | [E] +0.3 to +1.0 T | 10-33 h render plus a chain |
| New datasets (the SUN, GynSurg and fractured-limbs tier-C sets, whose permissions are held) | **drop** (this window) | Stamps are yours, the tier-C downloads have been pending since Nov 28, holidays intervene, and each set needs its own bars. Mpox MSLD v2.0 is not a candidate: it was rejected on 2026-11-27 and 2026-12-01 (web-scraped photographs, no valid licence chain) | small | days |
| Proxy-reserve sets as training data | **drop** | our only unseen-source reserve | — | — |
| GMAI-VL-5.5M; anything from MMBU_PLAN §2's hidden-set numbers | **blocked** [own] | denylist; quarantine | — | — |
| Keep the non-commercial entries (about 51% of rows) | **use** | dev cannot measure them, and the private set holds every non-commercial source | — | — |

---------------------------------------------------------------------------------------------------------------------

## 4. Recommended recipe per track

Unchanged in both tracks: the declared base, the architecture, the processor, the chat template and rc5's
`mmbu_eval.yaml` (runner vllm, BF16, max_model_len 32768, enable_thinking false, max_new_tokens 4096, TP 1,
trust_remote_code false). Only the weights change, through the training data and averaging below.

### 4.1 Track 3 (primary)

- **Architecture:** Qwen3_5ForConditionalGeneration, dense.
  - 24 decoder layers (18 Gated DeltaNet, 6 attention); hidden 1024; FFN 3584; 12-block ViT.
  - Tied embeddings, trimmed to the ASCII vocabulary (127,961 rows).
  - P = 729,738,304, recounted on the final artifact; multiplier 1.2037.
- **Training:** full SFT with train/sft.sh exactly as for v9.4:
  - learning rates LLM 2e-5, ViT 2e-6, projector 1e-5;
  - cosine with 3% warmup, weight decay 0;
  - packing 16,384 with padding-free batches; 1 GPU per run; ZeRO-2; 2 epochs.
- **Candidates:**
  - **C1 (main):** a uniform float64 soup of every v9.5 run exported by its decision time: target four runs with
    SEED = DATA_SEED 42, 2, 3 and 4, at least three.
  - **F1 (fallback):** a soup of rc5's three v9.4 runs plus sft_t3_08b_v94_d4 (seed 4).
- **Packaging:** ASCII trim on the candidate's training corpus, P recount, identity check against the untrimmed soup,
  offline vLLM 0.32.0 dry run, validate --final, freeze, then a private upload as a new commit.

### 4.2 Track 2

- **Architecture:** Qwen/Qwen3.5-9B instruct, dense, P 9,409,813,744 (no trim).
- **Training:** only the language model's MLP gate_proj and up_proj (TRAINABLE=mlp_gate_up; 3.22B trainable), on v9.4
  data, LR 1e-5, 2 epochs, ZeRO-3, on GPUs 1, 2 and 7. The GPU count is part of the recipe, because the global batch
  equals it.
- **Candidates:**
  - **G1 (main):** a uniform soup of rc5's run plus _d2 and _d3 (seeds 2 and 3). Every tensor other than gate and up
    is the stock weight in all three runs, so the soup changes only gate and up.
  - **G5 (optional, D7):** G1 plus _d4 and _d5.
  - **V (optional, D6):** WiSE toward stock Qwen3.5-9B at α = 0.85. It is built only if the information run M8,
    served non-thinking as V would ship, shows the stock 9B ahead of rc5 on the proxy by ≥ 1.0 T.
    - V starts from the Track-2 model adopted at the last soup decision: G5 if D7 runs and G5 is decided, else G1.
    - It is decided right after that decision, on GPU 0 after the Track-3 decision, by Fri Dec 25 18:00 at the latest.
    - If no soup is adopted, V is not built.
- **No v9.5 for Track 2:** the 9B already counts well (0.623), and mixing v9.4 and v9.5 runs would need the C5
  amendment.

### 4.3 Order and compute (A = the time of your approval; example A = Sat Dec 19 18:00)

| Step | GPUs | Hours | When |
|---|---|---|---|
| T3 fallback run sft_t3_08b_v94_d4 | 0 | 8.4 | A+0.5 → A+9 |
| T2 runs sft_t2_9b_v94_mlp_d2, then _d3 | 1, 2, 7 | 2 × 9.9 | A+0.5 → A+21 |
| Builds (CPU and agents): pre-registration pins and gate code with an independent transcription check (by A+12); M1 counting slice (by A+18); v9.5 counting extension, assembly and freeze (by A+20) | — | 8-20 | A → A+20 |
| Scoring on GPU 0 after the pins: F1, M8 (stock 9B on the proxy, non-thinking and default thinking), then M1 baselines once M1 is frozen | 0 | about 4 | A+12 → A+19 |
| **Track-2 decision on G1** (§5), packaging and private upload | 1 | about 3 | A+21 → A+24 |
| T3 v9.5 runs: GPU 0 from the v9.5 freeze; GPUs 2 and 7 after the T2 runs; GPU 1 after the Track-2 packaging | 0, 2, 7, 1 | 4 × 8.4 | A+20 → A+32.5 |
| **Track-3 decision** (C1, else F1, else rc5), packaging, private upload | any free | about 4 | A+32.5 → A+37 (Mon about 07:00) |
| Optional G5: T2 runs _d4, _d5, then decision | 1, 2, 7 | 2 × 9.9 + 3 | A+32.5 → A+55 (Tue about 01:00) |
| Optional V: WiSE build, scoring, decision | 0 | 1-2 | right after the last soup decision |
| Buffer: outages, resumes, re-checks, disclosure texts | — | — | Tue Dec 22 → Sun Dec 27 |
| Latest private upload of the final packages | — | — | Mon Dec 28 12:00 |

- Total GPU use: about 115 GPU-h, or 175 with G5. GPUs 0, 1, 2 and 7 offer 720-790 GPU-h through Dec 27, depending
  on A.
- Long jobs run detached (nohup setsid) with automatic export and scoring. An agent outage then does not stop them,
  and each decision is one command you could also run by hand.
- No candidate statistic is computed before the gate code and the pins are committed and independently checked.

**Decision times and cutoffs** (fixed now, time-based only):
- **G1:** decided at _d3's export, or at Wed Dec 23 18:00 with every run exported by then (at least 2).
- **C1:** decided at the 4th v9.5 export, or at Thu Dec 24 18:00 with every run exported by then (at least 3). No
  ingredient statistic is read before then.
- **If v9.5 is not frozen by Tue Dec 22 12:00, or fewer than 3 C1 runs exist at Thu Dec 24 18:00,** C1 is abandoned
  and F1 is decided at that time.
- **G5:** decided when _d5 is exported, if that is before Fri Dec 25 12:00.
- **V:** decided right after the last soup decision (G5's, else G1's), by Fri Dec 25 18:00 at the latest.

### 4.4 Basis of the estimates in §1 [E]

- **C1 dev effect.**
  - Counting part: if the 0.8B soup's counting recovers from 0.266 toward the v9.3s soup's 0.416 or the 2B soup's
    0.59, on 207 of 3,107 items, the gain is +0.8 to +1.7 base points.
  - Net: rc5's metadata C sits 2.1 points above its runs' mean, a soup-only effect on submodality, so a new soup
    expects about −0.4 ± 0.5 base elsewhere; the fourth run adds +0.1 to +0.3. That gives about +0.5 to +1.6.
- **C1 hidden effect.** It scales with the hidden counting share (the brief says "few"; dev has 6.7%, the October copy
  1%) and with transfer from our data to theirs (0.5-1.0).
  - At a 3% share and 0.75 transfer: +0.3 to +0.6 base, centre +0.4 (+1.1% S).
  - Over the full ranges: about 0 to +1.7.
- **Soups' hidden effect.** Assumed 0.8× the dev effect, because soup gains appeared on dev and on the unseen proxy
  alike. This applies to F1 and G1.
- **Chances of shipping.** Inputs from the verifiers' simulations on our recorded noise: per-run proxy SD 0.9-1.8 T
  (pooled 1.26), soup-to-soup proxy differences of RMS 0.67, overdispersed dev format counts.
  - A sound C1 passes B1-B6 about 75-80% of the time or more under the final margins.
  - It passes B7 (counting gain ≥ 5) with power 0.75-0.9 at M1 gains of +10 to +15 points, and above 0.9 at the +15
    to +32 that the dev basis implies.
  - The extension may also simply not help. Hence about 0.5-0.6 for C1.
  - F1's 0.75 and G1's 0.6-0.7 are judgment estimates. F1 is nearly rc5 plus one run. No 9B soup has been measured,
    which lowers G1's.

---------------------------------------------------------------------------------------------------------------------

## 5. Decision rules (pre-registration; fixed before any candidate result exists)

These extend the v9.4 bars you already approved. Every change is listed under D1 in §8.

**Comparator R:**
- rc5 for C1, F1 and G1.
- G5: G1 if G1 was adopted, otherwise rc5.
- V: the Track-2 soup adopted at the last soup decision (§4.2).
- G5 and V must also pass B1, B2, B5 and B6 against rc5, so margins cannot add up over steps.
- R's numbers come from existing records: rc5's dev aggregates, MSV-ID and proxy reports. The new MSV-new and M1
  predictions go to a separate output root (§6 M2).

| # | Bar | Requirement | Change from v9.4 |
|---|---|---|---|
| B1 | MSV-ID | Pass 1 and Pass 2 each ≥ R − 1.0 point (paired) | same |
| B2 | MSV-new (ext5 + ext6, 1,869 Pass-1 items) | Pass 1 ≥ R − 2.0 | **new guard**: it covers the v9.3s and v9.4 datasets, which MSV-ID lacks |
| B3 | Proxy (unseen_v92 rows unseen by X's data; 1,930 Pass-1 rows for this lineage) | F1: paired CI lower bound ≥ −1.0. **C1: point estimate ≥ −1.3**, a margin that includes the recorded soup-to-soup training noise. Track 2: reported only | **changed for C1**: the v9.4 form would fail a sound C1 30-45% of the time, because C1's benefit is not on the proxy |
| B4 | Soup validity, S3' (Track 3 only) | On those proxy rows: X ≥ its runs' mean (paired CI lower bound ≥ −1.0), and X ≥ its best run − (1.0 + σ̂·(e_N − e_3)), i.e. − 1.0 for three runs and − (1.0 + 0.18σ̂) for four, where σ̂ is the SD of the soup's own runs. On MSV-ID: Pass 1 and Pass 2 each ≥ its runs' mean − 1.0. Track 2: reported only | **changed**: N-scaled best-run margin. S3''s separate dev look against the runs' mean, and its best-single-run fallback, are replaced by one dev look against R and the fixed order below |
| B5 | Format and grader strings, on our own sets | MSV-ID Pass-1 parse ≥ 0.997 and Pass-2 parse = 1.000; zero truncated replies; grader_directed_outputs = 0 in the candidate's MSV-ID, MSV-new and proxy reports (eval.harness_replica.score). Dev replies are not read for this | **new**: zero truncations and the grader-string count. The parse bar is the same |
| B6 | One dev look, taken only after B1-B5 (and B7 for C1) pass | (a) base ≥ R − 1.52. (b) Base without counting ≥ R's − 1.52: 0.8 × T over the 2,900 non-counting items (from pass1.by_task) + 0.2 × C over all items. (c) Malformed Pass-1 replies ≤ R's + 2√(4.4 × R's), with a minimum allowance of 5, i.e. ≤ 55 for Track 3 and ≤ 5 for Track 2 | **new**: (b) and (c), and the look now comes after the bars pass (v9.4 took it once the MSV-ID and proxy blocks were complete). (c) allows for the measured overdispersion of format counts. (b) catches non-counting losses above 1.52 base points only; the MSV-ID classification slice (M3) is reported as a finer check |
| B7 | Purpose bar, C1 only | On the counting slice M1: C1 − rc5 ≥ +5 points, with a paired item CI lower bound > 0. It applies only if M1 passed its validity check (§6); otherwise it is reported only | **new** |
| B8 | V only | Proxy (non-thinking) Δ against its parent ≥ +1.0 T, with paired item CI lower bound > 0; MSV-ID Pass 1 and Pass 2 ≥ parent − 0.5 | **new**, only with D6 |

**Order** (each candidate is decided once; no retries with other data, seeds or rules):
- **Track 3:** C1 against rc5 at C1's decision time. If C1 passes, it ships. Otherwise F1 against rc5; if F1 passes,
  it ships; otherwise rc5 stays. At most two dev looks.
- **Track 2:** G1 against rc5, then G5 (with D7), then V (with D6, if built), each against the comparators above. At
  most three dev looks.

**Standing rules:**
- A failed training stage is resumed once from its last checkpoint, with the same seeds and GPU count.
- A judge output still unparsable after the 192-token retry counts as not correct (the ruling of 2026-12-17; made
  standing by D4).
- A candidate's dev numbers are read only by the gate until its decision. Every dev look is logged in
  logs/dev_access.log.

---------------------------------------------------------------------------------------------------------------------

## 6. Measurement fixes

| # | Fix | How | Done before |
|---|---|---|---|
| M1 | **Counting slice**, about 500-700 items | **Needs D3:** a counting-only section in the held-out question bank (v1). Its skeletons are written from the brief and the paper, never from dev or the training templates.<br>**Builder:** a new data_engine/msv/build_counting.py, drawing on holdout records of the counting-capable entries with holdout_frac > 0 (not lizard, endovis2017_ris_binary or zn_tb_sputum_bacilli).<br>**Sampling:** at most 15 items per entry and 2 per group, round-robin over count buckets; each polyp image used once.<br>**Checks:** hash-checked against all reference sets and the training index; scored by the existing exact-integer scorer.<br>**Acceptance:** a dry run of the MSV filter must leave every existing MSV-ID, MSV-new and proxy file byte-identical; otherwise the offending groups leave M1.<br>**Validity:** rc5 must beat a constant-answer baseline (each entry's modal count) with an item-level paired CI excluding 0. This uses no dev data. If it fails, M1 is reported only | the v9.5 runs start |
| M2 | MSV-new as a gate, with protected v9.4 records | ext5 + ext6 exist. Every new prediction for rc5 (both tracks) and for the v9.4 runs (MSV-new, M1, any rescore) goes to a separate output root. No eval job runs on the /home/prachh/work/mmbu/eval trees of soup_t3_08b_v94, sft_t3_08b_v94* or sft_t2_9b_v94_mlp (the last stays read-only), and nothing overwrites the v9.4 files in eval/proxy_unseen_v92. R's dev numbers are read only from the existing aggregates; rc5 is never re-scored on dev | first decision |
| M3 | Per-slice aggregates for every candidate | MSV-ID and proxy by modality and task; the MSV-ID histopathology items; the MSV-new SPIDER items; the MSV-ID classification slice as the number-habit leak check (reported) | each decision |
| M8 | Stock 9B on the proxy (information only; no dev look, so Text C item 1 stays true) | Two runs on GPU 0: non-thinking, which triggers D6; and default thinking, as T_base context | D6's trigger |

Not built: an unseen-source pathology slice. The reserve datasets give 0 (osteosarcoma, EMPIAR) or at most 30
(Kather) usable items after group caps and reference dedup.

---------------------------------------------------------------------------------------------------------------------

## 7. Dataset redesign

### 7.1 Diagnosis of v9.4 (950,900 rows, 455 entries, about 255 sources), by impact

1. **Counting is starved and no gate sees it.**
   - 1,507 rows (0.16%): light microscopy 1,158, endoscopy 167, MRI 87, ultrasound 36, fluorescence 31, CT 28.
   - The binding limit is our own WS3 cap, counting_max_frac 0.02 per dataset.
   - Dev has 207 counting items (6.7%). The 0.8B is unstable there. The 9B is not (0.56-0.66), on the same rows, and
     neither is the 2B (0.58 for runs, 0.59 for the soup), on the similar v9.1 rows.
   - The v9.4 drop happened with unchanged counting rows, so its cause is unknown.
2. **One large single-source block coincided with a pathology drop (unablated).**
   - SPIDER ×4 (39,675 rows) entered in v9.4, together with RadImageNet-VQA (25.4k rows) and about 10k others.
   - Pathology fell 9.5-13 points in all four models and light microscopy 3-5.
   - Meanwhile MRI rose 14-17 points.
3. **Weight follows class count.**
   - Per-class quotas bind for about 59% of classes, so an entry's rows grow with its number of classes.
   - TotalSegmentator CT + MRI alone hold 6.4% of rows, and the top 10 entries 21.2%.
   - The "about 30 hidden items per answer class" idea behind this design has no traceable public source.
4. **No general-retention or medical-VQA rows.** The share is 0%, against the 25% the plan set in WS3 (MMBU_PLAN.md
   l.274). This matters for transfer to unseen sources.
5. **The mix does not mirror dev:** CT is 15.4% of rows against 3.1% of dev, and optical 10.0% against 22.4%. Dev holds
   only commercial sources, though, and copying its shares would be dev tuning.
6. **Metadata conventions.** Medical domain is the weakest field (0.578). It is a comma list of 2-4 domains in 58% of
   the rows that ask for it, and 'radiology' sits on 42% of all rows.
7. **Format hedges.**
   - 12% of Pass-1 rows are not full-context, 55% use non-JSON replies, and 20% carry a one-line think block.
   - None of these is ablated; parse is already 0.99-1.00.
8. **The coverage ceiling.**
   - About two thirds of dev behaves like uncovered sources.
   - Of the 103 MMBU sources we can name, 54 are trained, 34 missing and 15 blocked by policy.
   - The missing ones are mostly unidentified or registration-gated, and four submodality gaps have since been filled
     by other entries.

### 7.2 The v9.5 mix (for this window)

v9.5 is built as follows:
- every v9.4 row, unchanged and in order;
- minus the 1,507 v9.4 counting rows;
- plus a counting-only extension from the approved, already-trained counting-capable entries.

No entry, ledger row, download or image is new, and no existing row is re-rendered.

**Extension config:**
- `per_class` counting 50, every other task 0;
- `counting_max_frac 1.0`; `metadata_frac 0.0`; `max_repeats 3`;
- the standard templates, render settings (dihedral 0.3, pad 0.1, pre-resize 0.1), context mix and containers;
- 55 entries: the 56 trained counting-capable entries without hyperkvasir, whose 1,000 polyp images are counted
  through kvasir_seg;
- its own out-root, so no v9.4 shard changes.

**Size:** the planning value is 13,000 rows, with an acceptance band of 8,000-25,000. The planner's dry run gives the
exact number; outside the band, the build stops and asks you.

| Task | v9.4 rows (%) | v9.5 rows (%) [planning value] |
|---|---|---|
| Ungrounded classification | 362,478 (38.1) | 362,478 (37.7) |
| Box-grounded classification | 188,106 (19.8) | 188,106 (19.5) |
| Mask-grounded classification | 150,674 (15.8) | 150,674 (15.7) |
| Detection | 124,096 (13.1) | 124,096 (12.9) |
| **Counting** | **1,507 (0.16)** | **13,000 (1.35)** |
| Metadata (Pass 2) | 124,039 (13.0) | 124,039 (12.9) |
| **Total** | **950,900** | **962,393** |

| Modality | v9.4 % | v9.5 rows (%) [planning value] |
|---|---|---|
| Light microscopy | 26.2 | 259,323 (26.9) |
| CT | 15.4 | 146,577 (15.2) |
| MRI | 14.6 | 139,764 (14.5) |
| Endoscopy | 14.5 | 138,084 (14.3) |
| X-ray | 10.7 | 101,738 (10.6) |
| Optical imaging | 10.0 | 95,480 (9.9) |
| Ultrasound | 5.0 | 47,375 (4.9) |
| Fluorescence microscopy | 2.7 | 26,069 (2.7) |
| Electron microscopy | 0.8 | 7,983 (0.8) |

Other properties:
- Licences: commercial about 49%, non-commercial about 51%, kept on purpose. Context full 88%; containers tags 35,
  JSON 45, plain 20; all unchanged.
- Build: the v9.4 procedure.
  - FREEZE_MANIFEST and a G-ROWS check: every kept row is byte-identical to v9.4, the dropped rows are exactly the
    1,507 counting rows, and counting rows per entry equal the plan.
  - An independent verifier, then a 15-minute smoke train.

### 7.3 The fuller redesign (after this challenge: unmeasured, and each change would confound the counting fix)

| Knob | Proposed value | Rationale |
|---|---|---|
| Per-entry / per-source caps | 9,000 / 18,000 rows (RadImageNet-VQA exempt) | weight by source, not by class count; top-10 share 21% → 13% |
| Context | full 96%, modality-only 4%, none 0% | the hidden set is full-context only |
| Counting | 2% of rows | the cap lifted in v9.5, kept as a share |
| General and medical-VQA data | 5-10% of rows, from approved sets with human-written answers or disclosed third-party text | transfer and retention; WS3's 25% target was never met |
| Mixed-resolution storage | 20% of rows of every modality at a longest side drawn from U(224, 448) px | dev's 25th percentile is 299 px; the radiology test gave +3.0 at 224 px and +8.1 detection points |
| Containers | JSON 75 (final_answer+rationale 35, rationale+answer 20, answer+reasoning 20), tags 15, plain 10; thinking branch 10% | the official Pass 1 is JSON |
| Medical domain | one documented value per image, only if a non-dev probe built from the paper's taxonomy favours it | weakest field |
| Coverage | **Permitted tier C, files pending since Nov 28:** SUN colonoscopy, GynSurg actions, fractured-limbs CT. **Then** the missing named sources as they become identifiable and licensable. Mpox is excluded: rejected on 2026-11-27 and 2026-12-01, no valid licence chain | coverage is the largest ceiling |

Resulting composition, as simulated from the v9.4 rows in the data note (excluding the general/VQA rows and new
sources, which are not yet sized):
- about 800,000 rows;
- tasks: ungrounded 38.5%, box 18.6%, mask 14.9%, detection 12.2%, counting 2.0%, metadata 13.8%;
- modalities: light microscopy 25.7%, endoscopy 15.9%, MRI 13.9%, CT 13.1%, optical 11.1%, X-ray 11.0%, ultrasound
  5.5%, fluorescence 3.0%, EM 0.9%;
- top-10 entries 12.6% of rows; non-commercial 52.6%.

### 7.4 Which choices rely on dev aggregates

| Choice | Dev aggregate used | Non-dev support | Rule and disclosure |
|---|---|---|---|
| Fix counting now | per-task accuracy, run-to-run instability, the per-task item count (207 of 3,107 are counting) | the brief says counting exists; the 2% figure has no documented source; M1 checks the change on our own data | needs D2's ruling that this is data selection; one Text C sentence (§9) |
| The counting amount | none: the existing quota sets it | rule-based | — |

No dev item, label, question text or metadata value enters any file. No dev share becomes a weight, no per-cell
breakdown is requested from the quarantine, and M1's validity check uses no dev data.

---------------------------------------------------------------------------------------------------------------------

## 8. Decisions for you (answer in one message; times CET)

| # | Decision | Recommendation | By | If no answer |
|---|---|---|---|---|
| D1 | Approve this plan and §5 as the pre-registration, including its changes to the v9.4 rules (listed below). Reserve GPUs 0, 1, 2 and 7 through Sun Dec 27 24:00 (GPUs 3-6 stay yours). Allow the commits it needs on registry-v1: pins, data_engine/msv code with tests, docs; never eval/. Let feat-030 "v9.5 and soups" run alongside feat-029, an exception to one-feature-at-a-time | **Yes** | Sun Dec 20 12:00 | Nothing runs; rc5 stays |
| D2 | Lift the 2% counting cap in v9.5 (about 13,000 rows; band 8,000-25,000; each polyp image counted once), and rule that this is "data selection" under compliance §2(e). That needs a one-line clarification: "aggregate per-task dev scores and per-task dev item counts may also inform which task types of already-approved datasets we include; the amount comes from our existing quota, not from dev shares; the change is checked on our held-out sets and disclosed in Text C." The alternative is to ask the organizers first, which costs time | **Yes** (the organizers' own phrase is "checkpoint or data selection") | Sun Dec 20 12:00 | Track 3 decides only F1 |
| D3 | Held-out question bank v1: add a counting-only section. Your v0 lock requires rebuilding the MSV items after any bank edit; here a byte-identity test of every existing MSV-ID, MSV-new and proxy file replaces that requirement. The skeletons never enter training and never run on dev | **Yes** (M1 needs it) | Sun Dec 20 12:00 | No M1; B7 not used |
| D4 | Standing pre-approvals: (i) upload a decision's winner privately as a new commit (designation and making it public stay yours); (ii) the 2026-12-17 judge ruling becomes standing; (iii) delete optimizer folders of exported-and-verified or superseded runs if /home falls below 500 GB free | **Yes to all three** | Sun Dec 20 12:00 | Each step waits for you |
| D5 | Approve the disclosure templates of §9 now. The numbers are filled in mechanically from each adopted package's manifest and checked by an independent verifier; you confirm at designation | **Yes** | before the first decision | An adopted model waits for your review |
| D6 | Optional: the Track-2 WiSE candidate V (α 0.85). It is built only if M8, served non-thinking, shows the stock 9B ahead of rc5 on the proxy by ≥ 1.0 T, and adopted only under B8 | **Yes, conditional**: it targets Track 2's weakest axis and costs about 1 GPU-h | Sun Dec 20 12:00 | Off |
| D7 | Optional: G5 (two more 9B runs) if GPUs 1, 2 and 7 are free after the Track-3 runs | **Yes** | Sun Dec 20 12:00 | Off |
| D8 | Final designation per track, making the repos public, and the forms | your call | upload by Mon Dec 28 12:00; public by Tue Dec 29; forms by Dec 31 23:59 PST | rc5 |

**Changes to approved rules that D1 approves:**
1. B2 (MSV-new guard) is new.
2. B3 for C1 becomes a point-estimate guard at −1.3; F1 keeps the v9.4 form.
3. S3' (B4):
   - reads the unseen proxy rows with an N-scaled best-run margin;
   - its separate dev look and its best-single-run fallback are replaced by one dev look against R and the fixed
     order;
   - it is reported only for Track 2, consistent with your Dec 14 choice (P-4) that the proxy is information only
     there.
4. B5 adds zero truncations and the grader-string count on our own sets.
5. B6 (b) and (c) are new, and the one dev look now comes only after the bars pass. This is stricter than v9.4,
   which took it once the MSV-ID and proxy blocks were complete.
6. B7 and B8 are new.
7. G5 and V are also checked against rc5.

**Not needed:**
- an amendment of soup rule C5 (only same-lineage soups);
- any ledger stamp or download;
- a packaging e-mail to the organizers (no change to base, architecture, parameter count, processor or custom code).
  Whether to ask them about D2 is part of D2.

---------------------------------------------------------------------------------------------------------------------

## 9. Disclosure templates (only for an adopted package; filled in mechanically from its manifest)

- **Q5 (SHA):** the new private commit.
- **Q8 (P):** recounted on the final artifact. Track 3 expects 729,738,304; Track 2 is unchanged.
- **Text A (Track 3):**
  - **C1:** "<v9.5 rows> examples ... including about <extension rows, rounded to the nearest thousand> counting
    questions rendered from the labels of datasets already in training". The averaging sentence becomes "a uniform
    average of <N> such fine-tuning runs that differ only in seed and data order".
  - **F1:** the same averaging sentence with N = 4; the example count stays 950,900.
- **Text B (Track 2):**
  - **G1/G5:** add "The submitted weights are a uniform average of <N> such fine-tuning runs that differ only in seed
    and data order; every weight outside the MLP gate and up projections is the base model's."
  - **V:** add "then interpolated toward Qwen/Qwen3.5-9B's weights, keeping 0.85 of the fine-tuned change."
- **Text C (both forms; it stays identical on both, as you decided on 2026-12-16):**
  - In item (1), "averaging three runs" becomes "averaging several runs".
  - **If C1 is adopted**, after "to find weak areas, which we then investigated and tested on our own validation
    sets", add: "For our Track 3 model, aggregate dev scores per task type showed weak and unstable counting answers,
    on a task type that makes up 6.7% of dev items (207 of 3,107). We then lifted a cap that had limited counting
    questions to 2% of each dataset entry's examples. We had set that limit ourselves; the challenge brief says only
    that counting tasks are few. We checked the change on our own validation sets[, including held-out counting
    questions]."
    - The bracket is included only if B7 applied and passed.
    - "dev scores shaped training recipes only through the comparisons of finished checkpoints in (1)" becomes "...
      only through the comparisons of finished checkpoints and the counting change named in (1)".
- **Unchanged and still true:** "We also scored the stock Qwen/Qwen3.5-9B, on the earlier copy only." M8 is not a dev
  look.
- **Model cards and MMBU_EVAL.md:** regenerated by package/model_card.py from the new manifest:
  - the parameter lines;
  - the averaging sentence;
  - three newly generated dev examples (an allowed use);
  - the runtime lines from the new dry run.
- **Records:**
  - a new FREEZE record per adopted package (rc5's FREEZE_FINAL_20261218.json stays);
  - feature_list.json, progress.md (never the anchors line at l.2815) and session-handoff.md;
  - the D2 line in docs/compliance.md §2 (your text);
  - the D3 header change in question_bank.yaml.

---------------------------------------------------------------------------------------------------------------------

## 10. Risks, and what we will not do

| Risk | Mitigation |
|---|---|
| Agent usage-limit outages (20-56 h on record) or holiday latency | detached jobs with automatic export and scoring; each decision is one command; buffer Tue Dec 22 → Sun Dec 27; rc5 always shippable |
| The counting extension does not help: the v9.4 drop's cause is unknown | B7 tests it in-distribution; F1 is the fallback |
| The counting gain does not transfer: the hidden set's counting share is "few" | discounted in §4.4 (×0.5-1.0 transfer, 1-6.7% share) |
| More counting rows teach a number-answer habit that leaks into classification | B1, B2 and B6(b) catch losses above their margins; the MSV-ID classification slice is reported |
| The first 9B soup behaves unlike the 0.8B soups | B1, B2, B5 and B6 against rc5; rc5 stays if it fails |
| GPU contention: your jobs took GPUs 0, 1, 2 and 7 on Dec 14-15 | D1 reserves them; stages wait up to 24 h for empty GPUs; we never touch processes we did not start |
| Disk (about 300-500 GB added, mostly 9B checkpoints of about 89 GB each; 1,255 GiB free; 300 GB floor) | D4(iii) |
| A careless clone breaks the v9.4 re-check machinery | Never run gate_v94_job.sh t2/t3 (P-15). Never edit or move the files the handoff protects: moonshot_gate_v94.py, option_s_gate.py, chain_v94.sh, chain_v94_eval.sh, resume_stage_v94.sh and their logs, per_dataset_bars_v94.json, round/ready_ids.txt, the msv_xcheck cross-check, the v94base aggregates, the strict_1205 baseline reports, the gate outputs, the ruling files and the sft/v93s and v94 manifests. Never edit the anchors line at progress.md l.2815, the repo's eval/ code, or the v9.4 eval trees (§6 M2). F1 and every v9.5 decision use new V95 gate code, and `moonshot_gate_v94.py --check-anchors` runs before every push |
| Selection bias | at most two candidates for Track 3 and three for Track 2, each decided once in a fixed order; dev never selects, it only guards |

We will not:
- swap a base, compress a larger model, quantize, prune tokens, compress the KV cache or decode speculatively (§3);
- prune the 0.8B (A6) or trim the vocabulary further;
- run KD, GRPO, LoRA, adapter merging, staged unfreezing or ConceptVLM (§3.4);
- soup across data versions or recipes;
- change SPIDER's weight, processor settings, the chat template or prompts;
- copy dev shares into weights, tune on dev, query per-cell dev breakdowns, or use anything from MMBU_PLAN §2's
  hidden-set numbers or umap_points.js;
- add new datasets, general or replay data, or non-Qwen synthetic text in this window;
- upload, e-mail the organizers, stamp, designate or publish without you.
