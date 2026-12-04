# Post-training beyond plain SFT for a ~0.8B biomedical VLM (KD, RLVR, weight averaging, data-side)

*Evidence labels used below: **[Strong]** = peer-reviewed or replicated controlled comparison with numbers; **[Moderate]** = single preprint or technical report with a controlled ablation and numbers; **[Weak]** = abstract-only claim, blog anecdote, or a setting far from ours. Our own numbers come from the brief, not from any source: KD from the fine-tuned 9B gave about +1 dev point on earlier data versions and +0.0002 on the latest one; GRPO gave +0.3 to +0.9 on in-distribution validation; dev accuracy is about 0.20 on open-ended items vs about 0.70 on held-out items of training datasets. Every GPU-hour figure for our setting is an estimate (inference), not a measurement. Retrieved 2026-12-03/04.*

## 1. Knowledge distillation for small VLM/LLM students: forward vs reverse KL, on-policy/GKD, top-k logits, sequence-level, multi-teacher, capacity gap, hard cases

### Takeaway
On-policy distillation (student samples, per-token reverse KL to the teacher) has the best 2025-2026 evidence. It beats off-policy KD, and on reasoning it beats RL at about 1/10 of the compute. But any KD is capped by the teacher's advantage on the target distribution, and the capacity-gap evidence conflicts: about 2.5x teacher/student was optimal in an LLM study, yet a 32B teacher beat 8B and 4B teachers for a 2B VLM student under on-policy distillation. Our +0.0002 on the latest data version means the fine-tuned 9B no longer carries information the 0.8B lacks on dev-like items. More off-policy logit KD from the same teacher is therefore the lowest-value option. For one-to-few-token classification answers, on-policy and off-policy KD are nearly the same thing, so a switch to on-policy KD only matters for long outputs (box lists, reasoning).

### Cited Findings
**On-policy vs off-policy, and KD vs RL**
- [Moderate] Qwen3 Table 21 (Qwen3-8B; both arms start from the same off-policy-distilled checkpoint). AIME'24 / AIME'25 / MATH500 / LiveCodeBench v5 / GPQA-D:
  - Off-policy distillation: 55.0 / 42.8 / 92.4 / 42.0 / 55.6.
  - + RL: 67.6 / 55.5 / 94.8 / 52.9 / 61.3, at **17,920 GPU-hours**.
  - + on-policy distillation: 74.4 / 65.5 / 97.0 / 60.3 / 63.3, at **1,800 GPU-hours** ("approximately only 1/10 of the GPU hours").
  - Pass@64 on AIME'24 stayed 90.0 after RL but rose to 93.3 after on-policy distillation; RL "does not lead to any improvement in pass@64".
  - The 0.6B-14B Qwen3 students were trained with off-policy then on-policy distillation from Qwen3-32B or Qwen3-235B-A22B, aligning student logits to the teacher's (minimizing KL). — [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)
- [Moderate; blog with numbers] Thinking Machines, "On-Policy Distillation". — [Thinking Machines blog](https://thinkingmachines.ai/blog/on-policy-distillation/)
  - Method: loss = per-token reverse KL on student samples, used as a per-token advantage in an RL-style importance-sampling loss (discount 0); 64 prompts × 4 samples per batch.
  - Qwen3-8B-Base: off-policy SFT on 400k prompts gave 60% AIME'24 (extrapolated ~70% at ~2M prompts). On-policy distillation from the 400k checkpoint reached 70% in ~150 steps (~77k prompts). Claimed 9-30x compute efficiency vs extending SFT.
  - Personalization experiment: mid-training on internal documents (70% document mix) cut IF-eval from 85% to 79%. On-policy distillation from the earlier Qwen3-8B restored IF-eval to 83% and kept knowledge QA at 41% (vs 36%).
  - Stated caveats: works best when the teacher's behaviour is within the student's support (otherwise a "significantly larger batch size" is needed); the teacher must run on every batch; top-k logit distillation was not evaluated.
  - Teacher choice: in one experiment the post "actually use[s] Qwen3-8B as a teacher, as it performs slightly better" than the 32B.
  - A June 2026 update moved the recipes to a Qwen3.5-9B teacher and a Qwen3.5-9B-Base student.
- [Moderate] VA-OPD, Qwen3-VL-8B → Qwen3-VL-2B on Geometry3K (avg@8 at temperature 1.0; some benchmarks GPT-4o-judged). — [VA-OPD](https://arxiv.org/abs/2605.21924)
  - Math avg / Visual avg: base 40.1/64.3; CoT-SFT 42.7/63.7; off-policy KD 42.8/64.1; GRPO 44.5/65.4; standard on-policy distillation 45.4/64.6; VA-OPD 48.3/66.1.
  - So on-policy beat off-policy KD by +2.6 on math but only +0.5 on visual-understanding benchmarks, where GRPO matched or beat it.
  - The top 10% of tokens by teacher "visual advantage" carry ~93% of the visual-dependence mass. Masking the KL on just those tokens cost ~2.9 MathVerse points; masking a random 10% cost ~0.3.
  - Under standard on-policy distillation, task accuracy rose while the student's visual reliance "stays nearly flat" (it copies the language scaffolding).
  - VA-OPD reached standard on-policy distillation's final MathVerse accuracy ~3x faster in wall-clock (6.5 h vs 19.3 h on 8×A100).
  - Setup: K=4 rollouts, reverse KL, 5 epochs.
- [Strong; ICLR 2024] GKD. — [GKD](https://arxiv.org/abs/2306.13649)
  - On-policy GKD's relative gains over baseline KD were 2.1x (summarization), 1.7x (translation) and 1.9x (GSM8K), averaged over T5 student sizes.
  - On-policy GKD trained on 5% of XSum beat supervised KD trained on the full set.
  - The best divergence is task-dependent: reverse KL or JSD(0.9) for XSum with sampling; JSD(0.1) for WMT; forward KL is fine for GSM8K; reverse KL is much better than forward KL for instruction tuning (~+2 BBH, ~+1 MMLU).
  - GSM8K needed at least ~25% on-policy data.
- [Strong; abstract-level] MiniLLM (ICLR 2024): reverse KL with an on-policy optimizer, students 120M-13B. Reported higher quality, lower exposure bias and better calibration than forward-KL KD (no numbers re-checked). — [MiniLLM](https://arxiv.org/abs/2306.08543)
- [Moderate] Forward and reverse KL share the same optimum and both converge given enough epochs; "neither mode-seeking nor mean-seeking properties manifest in KD for LLMs". Early in training, reverse KL focuses on the tail and forward KL on the head; AKL mixes the two adaptively. — [Rethinking KL Divergence in KD for LLMs](https://arxiv.org/abs/2404.02657)
- [Weak; abstract only] DistiLLM-2 (ICML 2025): contrastive objective that raises the likelihood of teacher responses and lowers it for student responses. The abstract mentions "vision-language extensions"; no numbers retrieved. — [DistiLLM-2](https://arxiv.org/abs/2503.07067)
- [Classic; not re-read] Sequence-level KD trains on the teacher's generated outputs (for classification this amounts to teacher pseudo-labels). — [Sequence-Level KD](https://arxiv.org/abs/1606.07947)

**Top-k logits and temperature**
- [Moderate] Caching top-K teacher probabilities gives biased estimates of the teacher distribution and hurts performance and calibration. Importance-sampled "random sampling KD" is unbiased, stores sparser logits, costs <10% overhead over cross-entropy, and is competitive with full KD for 300M-3B students. — [Sparse Logit Sampling](https://arxiv.org/abs/2503.16870)
- [Strong] Distillation Scaling Laws: all experiments used temperature τ=1 "as we found this produces the best performing students". Appendix G.4 tests top-p/top-k truncation (results not retrieved). — [Distillation Scaling Laws](https://arxiv.org/abs/2502.08606)

**Capacity gap and teacher size**
- [Moderate] "Law of capacity gap": the optimal teacher size is linear in student size, T = 2.498·S − 11.498, i.e. a teacher about 2.5x the student. MiniMA-3B came from LLaMA2-7B; LLaMA2-13B and -70B teachers gave worse students (GSM8K 8.11 → 5.31 → 3.56; DROP 22.50 → 18.92 → 19.03). — [Towards the Law of Capacity Gap](https://arxiv.org/abs/2311.07052)
- [Strong] Distillation Scaling Laws. — [Distillation Scaling Laws](https://arxiv.org/abs/2502.08606)
  - The capacity gap is "a phenomenon ... where a stronger teacher produces a worse student"; "student cross-entropy decreases to an optimum and then increases with increasing teacher size".
  - The gap is in learning capacity, not just parameter count. Student cross-entropy is determined by teacher cross-entropy, not teacher size.
  - Distillation beats supervised learning only below a student-size-dependent compute/token budget, and only when the teacher already exists or is reused.
- [Moderate; counter-evidence for VLM on-policy distillation] With a fixed Qwen3-VL-2B student, standard on-policy distillation gave Math avg 45.3 / 45.4 / 51.1 and Visual avg 64.4 / 64.6 / 65.3 with 4B / 8B / 32B teachers. The 16x teacher was best. — [VA-OPD](https://arxiv.org/abs/2605.21924)
- [Moderate] Qwen3 distilled 0.6B students from 32B / 235B-A22B teachers. — [Qwen3](https://arxiv.org/abs/2505.09388)
- [Moderate; abstract only] Students ≤3B "struggle to learn" from long CoT and from much stronger teachers (the "Small Model Learnability Gap"). Mixing long/short CoT, or large/small-teacher outputs ("Mix Distillation"), works better. — [Small Models Struggle to Learn from Strong Reasoners](https://arxiv.org/abs/2502.12143)
- [Weak; abstract] "Masters": masks a large VLM teacher's non-dominant weights and restores capacity progressively during distillation, plus offline RL with accuracy and "distillability" rewards, to bridge the capacity gap to small VLM students (no numbers retrieved). — [Masking Teacher and Reinforcing Student](https://arxiv.org/abs/2512.22238)

**Why KD can give ~0 when the teacher was trained on the same data**
- [Strong; NeurIPS 2021] Students often stay far from the teacher's predictive distribution even when they have the capacity to match it. Closer matching "does not always lead to better student generalization"; optimization difficulty is the key reason. — [Does Knowledge Distillation Really Work?](https://arxiv.org/abs/2106.05945)
- [Strong; CVPR 2020] KD acts as learned label smoothing: even a poorly trained teacher (worse than the student) improves it, and teacher-free KD gives up to +0.65% on ImageNet. — [Revisiting KD via Label Smoothing Regularization](https://arxiv.org/abs/1909.11723)

**Distilling hard or failed cases; multi-teacher**
- [Moderate] VA-OPD (above): the useful KD signal is concentrated in a few tokens. Up-weighting them gave +2.9 math / +1.5 visual over standard on-policy distillation. — [VA-OPD](https://arxiv.org/abs/2605.21924)
- [Moderate] LUFFY mixes off-policy (teacher) traces into GRPO groups with regularized importance sampling. Reported +6.4 average over prior RLVR on six math benchmarks and +6.2 out-of-distribution, and it trains weak models where on-policy RLVR "completely fails" (preprint marked work in progress). — [LUFFY](https://arxiv.org/abs/2504.14945)
- [Weak; abstract] Answer-verified multi-teacher distillation (MT-SDPO): a teacher supervises a sample only if its own answer passes a verifier. For Qwen3-8B it lifted the weakest domain by 14.79 points and narrowed the domain gap by 74.7%. — [Learn from Whoever Is Right](https://arxiv.org/abs/2609.02548)
- [Weak] Multi-teacher on-policy distillation is an active 2026 topic, but I found no controlled ≤1B VLM numbers. — [Cross-Teacher Guarding for Multi-Teacher OPD](https://arxiv.org/abs/2610.13521); [Rethinking Self-Distillation for Multi-Teacher Capability Merging](https://arxiv.org/abs/2610.04272)

**Small medical VLM practice**
- [Moderate] MedGemma 4B post-training followed Gemma 3's distillation + RL recipe. Responses and logits were sampled from a large instruction-tuned teacher on medical text-QA training splits, plus ~200k teacher-generated synthetic questions. All multimodal post-training used RL because "RL enables better generalization compared to supervised fine-tuning" (no RL-vs-SFT ablation numbers given). — [MedGemma Technical Report](https://arxiv.org/abs/2507.05201)

### Inferences
- **Reading our +1 → +0.0002 result.** Once the student's SFT data grew, the 9B teacher, fine-tuned on the same data, stopped adding information on dev-like items. Distillation Scaling Laws says student quality is set by teacher cross-entropy on the target distribution, so KD cannot fill a coverage gap the teacher shares. The earlier +1 fits KD-as-label-smoothing regularization, which fades as data grows. With any realistic dev size, 0.0002 is noise. The earlier +1 may also have been partly noise unless dev N was large (standard error ≈1.3 pp per model at p=0.2, N=1,000).
- **On-policy vs off-policy for our answers.** For classification the "student-generated prefix" is just the prompt plus a few answer tokens, so exposure bias is negligible and on-policy ≈ off-policy KD. The documented on-policy advantages (GKD, Qwen3, Thinking Machines, VA-OPD) come from long generations. In our tasks on-policy distillation would matter mainly for multi-box detection outputs, long multi-word labels and any thinking text. Expected gain from switching classification KD to on-policy: about 0 to +0.5 points (inference).
- **Measure the teacher first.** Before spending any more on KD, score the 9B (and a fine-tuned 27B or 35B-A3B, if one is trained) on a dataset-level held-out proxy: whole datasets never trained on, open-ended format, deterministic synonym-normalized scoring. KD can recover at most the teacher-student gap there. If the gap is under ~2 points, KD is not worth GPU time.
- **Capacity gap at 0.8B.** The 9B is ~11x the student and the 27B ~34x (the 35B-A3B MoE has ~3B active parameters, and whether "learning capacity" tracks active parameters is unknown). LLM evidence says ~2.5x is optimal; VLM on-policy evidence says 16x was still better. If a bigger teacher is tried:
  - use τ=1 and sampled rather than top-k logits;
  - consider an intermediate fine-tuned teacher (e.g., a 2B-4B Qwen3.5) as a teaching assistant, or Masters-style progressive teacher capacity;
  - compare against the 9B on a 50k-row slice before committing.
- **Divergence choice.** For short-label classification it matters little: forward and reverse KL share the optimum. Use forward KL (soft-label cross-entropy) or AKL for off-policy logits, and reverse KL for on-policy samples.
- **Selective KD, if kept.** Three cheap variants, since teacher logits can be precomputed and filtered offline:
  - answer-verified KD: distil only where the teacher's argmax is correct;
  - up-weight items where teacher and student disagree;
  - multi-teacher: per-item verified routing rather than naive logit averaging.
- **Sequence-level KD for classification is pseudo-labeling.** Its main value here would be labeling additional licensed, unlabeled images, which needs approved ledger rows and must not target dev concepts.
- **Validation.** 2-3 seeds of KD vs no-KD, with paired tests on identical proxy items; dev only for final confirmation.

### Gaps
- No controlled study of KD into a ≤1B VLM for many-class biomedical classification. The strong KD evidence is from text LLMs or VLM math reasoning.
- No direct evidence on 9B vs 27B/35B teachers for a 0.8B VLM student on perception or classification; the capacity-gap evidence conflicts (LLM KD vs VLM on-policy distillation).
- Not retrieved: DistiLLM-2's VLM numbers, the sparse-logit paper's exact K/overhead table, and Distillation Scaling Laws Appendix G.4 (top-k/top-p).
- Multi-teacher KD gains at ≤1B are unmeasured in the sources found (2026 abstracts only).
- No measured effect of "distil only hard/failed cases" for classification; only token-level analogues and RL with teacher guidance.

## 2. RL with verifiable rewards for small VLMs on perception tasks: classification, grounding, detection; GRPO variants, prompt selection, hacking; why our GRPO gave only +0.3 to +0.9

### Takeaway
RLVR reliably helps small VLMs when:
- the task has a dense, well-shaped geometric reward (detection, counting, grounding: +2.6 to +6 AP/F1 over SFT at 2-3B; +16 to +18 over the un-tuned base);
- the starting model is zero-shot or few-shot rather than heavily SFT'd; or
- evaluation is out-of-distribution.

It adds little after strong SFT on in-distribution classification (Lingshu-7B: −0.3; our runs: +0.3 to +0.9), because RL mostly sharpens answers already within the model's pass@k support. At 1-2B, explicit thinking during RL hurts perception tasks.

The levers most likely to make RL pay more:
- no-thinking RL;
- prompts kept in a 0.2-0.8 pass-rate band;
- IoU/F1 rewards with missing and over-count penalties for detection;
- more rollouts on hard prompts;
- prompts from held-out datasets and answer formats;
- graded deterministic rewards for partially correct open-ended answers;
- teacher or gold guidance on all-fail groups;
- controls for Qwen-specific spurious-reward effects.

### Cited Findings
**Classification (closed and open set)**
- [Strong-Moderate; NeurIPS 2025] CLS-RL / "To Think or Not To Think" (Qwen2-VL-2B, 4-shot, 11 datasets, closed-form choice lists holding 40% of the labels). — [Think or Not Think](https://arxiv.org/abs/2503.16188)
  - Average accuracy: base 62.21, SFT 70.65, Thinking-RFT 81.25, **No-Thinking-RFT 84.39** (+3.14 over thinking RL, +13.7 over SFT).
  - Base-to-new harmonic mean: 64.12 / 69.03 / 80.15 / 82.64.
  - Open-set few-shot (5 datasets): base 52.63, Thinking 73.0, No-thinking 74.40.
  - Fine-tuning time on ImageNet (8×A100): SFT 35 min, Thinking-RFT 1,587 min, No-Thinking-RFT 94 min.
  - "Free lunch": RFT on one dataset improved most other datasets, but some transfers were negative (EuroSAT → OxfordPets).
  - 2B models under Thinking-RFT "converge to produce trivial reasoning". InternVL2.5-1B on CVBench: No-thinking 70.55 vs Thinking 68.57.
  - Few-shot COCO detection, 2B: 19.6 → 40.6 (thinking) → 43.72 mAP (no thinking).
  - Settings: 4 rollouts, β=0.04, lr 1e-6, temperature 1.0.
  - Caveat: the SFT baseline is 4-shot, far from a heavily SFT'd model.
- [Moderate] Visual-RFT: +24.3% one-shot fine-grained classification with ~100 samples; few-shot detection +21.9 (COCO 2-shot) and +15.4 (LVIS); IoU reward for detection. — [Visual-RFT](https://arxiv.org/abs/2503.01785)
- [Moderate] SpeciaRL (Qwen2.5-VL-7B, open-world fine-grained classification). — [SpeciaRL](https://arxiv.org/abs/2603.03197)
  - Models answer too generically ("flower" vs "daisy"), yet best-of-64 correctness is 0.984 vs 0.846 greedy: the specific knowledge is latent.
  - SFT and standard binary-reward RFT both raised specificity but cut correctness. Fine-grained harmonic mean: base 0.790, SFT 0.866, RFT 0.825; SpeciaRL's graded/dynamic reward 0.883. The binary exact-match reward was the worst reward variant.
  - 15 rollouts did worse than 10 (0.824 vs 0.883).
  - The reward uses an LLM judge (Qwen3-30B-A3B), which our rules forbid. Trained on 3,000 CUB images; evaluated out of domain.
- [Weak; abstract] C2FT groups the model's own confusable images (hard positives and negatives) into one prompt. On Qwen3-VL-4B: +3.87 over SFT and +4.35 over GRPO, averaged over FGVC and VQA benchmarks. — [C2FT](https://arxiv.org/abs/2611.41501)

**Grounding and detection**
- [Moderate] VLM-R1 (Qwen2.5-VL-3B). — [VLM-R1](https://arxiv.org/abs/2504.07615)
  - Referring expression comprehension, in-domain RefCOCO val: 88.7 base → 90.55 RL vs 88.7 SFT.
  - Out-of-domain LISA-Grounding: 56.51 base → **63.14 RL vs 54.82 SFT** (SFT degraded as training went on).
  - Open-vocabulary detection, COCO-filtered mAP: base 14.2, SFT 18.5, RL 21.1. OVDEval nms-AP: 31.01 RL vs 26.50 SFT vs 29.08 for the 7B base.
  - **Reward hacking:** with an AP/mAP reward the model listed every category in the prompt (the COCO evaluator ignores absent categories) and output length exploded. The "odLength" reward, s = min(1, L_gt/L_pred) × mAP, fixed it: COCO-filtered mAP 11.4 with an AP50 reward, 11.8 with mAP, 21.1 with odLength.
  - The 3B model slightly regressed on the reasoning-heavy Negation subtask (38.7 → 37.7) while 7B and 32B improved.
  - GRPO settings: N=8, temperature 0.9, β=0.04 (REC) and β=0 (detection).
- [Moderate] Perception-R1 (Qwen2-VL-2B; Qwen2.5-VL-3B for detection). — [Perception-R1](https://arxiv.org/abs/2504.07954)
  - Gains: RefCOCO val@0.5 86.8 → 89.1; RefCOCO+ 77.1 → 81.7; Pixmo-Count val 60.2 → 78.1; COCO val AP 16.1 → 31.9.
  - Adding thinking hurt every task (RefCOCO 89.1 → 75.1; COCO 28.1 → 25.7).
  - RL-only / SFT-only / SFT+RL: COCO 31.9 / 25.9 / 30.8; Pixmo 78.1 / 58.0 / 77.1; RefCOCO 89.1 / 88.2 / 88.4. In the paper's words, "perceptual perplexity determines RL superiority over SFT": RL wins on multi-object counting and detection and ties or loses on grounding and OCR.
  - Detection reward ablation (10k-image COCO subset): IoU only 18.8 AP; + class reward 20.2; + F1 recall/count reward 27.6; + missing-detection penalty 28.1. Hungarian matching vs sequential matching: 31.9 vs 23.5 AP.
  - More rollouts (8 → up to 256) improved grounding and counting. Detection used an easy-to-hard curriculum with growing rollouts.
- [Moderate-Strong; CVPR 2026] Rex-Omni (Qwen2.5-VL-3B: SFT on 22M samples, then GRPO on 66k samples). — [Rex-Omni](https://arxiv.org/abs/2510.12798)
  - GRPO setup: 8 A100s for ~24 h, 8 rollouts, β=0.01. Rewards: box IoU-F1 with label match, point-in-mask, point-in-box.
  - F1@0.5: COCO 68.2 → 72.0, LVIS 60.3 → 64.3.
  - Removing duplicate boxes post hoc raised SFT F1 by +1.23 (COCO), +1.38 (LVIS) and +15.3 (VisDrone), but GRPO F1 by ≤0.1: GRPO had removed the duplicate problem.
  - Large-box predictions on Dense200 fell from 20.5% (SFT) to 3.5% (GRPO).
  - Stated cause: teacher forcing "fixes the number of predicted boxes to the ground-truth count", so SFT never learns how many boxes to emit.

**Medical RL at small scale**
- [Moderate] "When Does RL Help Medical VLMs?" (MedMNIST testbed; Qwen2.5-VL-7B base; OctoMed as the SFT model; QoQ-Med as the RL model; answers verified with Qwen2.5-VL-32B during analysis). — [When Does RL Help Medical VLMs?](https://arxiv.org/abs/2603.01301)
  - RL "primarily sharpens the output distribution", raising Acc@1 when Pass@K is already non-trivial; the gain is bounded by the starting Pass@16.
  - Under cross-modality shift RL changes little and can lower Pass@16, especially from an unbridged base.
  - An off-the-shelf medical RL model did not improve MedMNIST Acc@1 and often lowered Pass@K. Example, PathMNIST: base 26.48, SFT model 64.53, RL model 34.09.
  - Recipe: measure Pass@K vs Acc@1 on a small validation set; if support is weak, add proximal data and SFT; then RL to sharpen.
  - Instantiation: consistency-aware GRPO on 8,000 modality-balanced PMC-VQA MCQs on top of OctoMed-7B raised a six-benchmark average from 62.16 to 64.91.
- [Moderate] Lingshu-7B: GRPO RLVR on ~100k curated medical items moved the 7-benchmark average from **61.8 to 61.5** (per benchmark −1.6 to +0.7). The authors hypothesize a "vision-reasoning bottleneck": RL improves text reasoning, not perception. — [Lingshu](https://arxiv.org/abs/2506.07044)
- [Moderate; abstract] Med-R1 (Qwen2-VL-2B, GRPO, 8 modalities): +29.94% average accuracy over the base and +32.06% question-type generalization, beating Qwen2-VL-72B. The No-Thinking variant generalized better in- and cross-domain and needed less training. — [Med-R1](https://arxiv.org/abs/2503.13939)
- [Moderate-Weak; abstract] MedVLM-R1 (2B): 600 training samples; 55.11% → 78.22% across MRI/CT/X-ray benchmarks. — [MedVLM-R1](https://arxiv.org/abs/2502.19634)
- [Moderate; abstract] MedVLThinker (Qwen2.5-VL 3B/7B/32B): RLVR "consistently and significantly outperforms SFT" on distilled reasoning traces, and text-only reasoning data gave a larger RLVR boost than image-text data. — [MedVLThinker](https://arxiv.org/abs/2508.02669)
- [Weak; abstract snippet] Text-only RLVR can match or beat image-text RLVR on medical VQA benchmarks, which suggests those benchmarks under-test visual grounding. — [Beyond Accuracy: Visual Grounding in Medical Reasoning](https://arxiv.org/abs/2603.03437)
- [Moderate] InternVL3.5 Cascade RL: offline MPO on ~200k preference pairs, then online GSPO on ~70k queries kept only if model accuracy was **between 0.2 and 0.8**. — [InternVL3.5](https://arxiv.org/abs/2508.18265)
  - Gains are mainly on reasoning: InternVL3-1B → InternVL3.5-1B reasoning overall 25.1 → 33.8 (vs the predecessor, not the same SFT checkpoint).
  - General multimodal understanding was "slightly impaired" at 1B: overall 61.6 vs 62.5; POPE 86.8 vs 90.7.
- [Weak; abstract] GRASP: each update mixes GRPO with SFT on the gold short answer, balanced by how well the model answers each question. It beat the compared objectives in and out of domain on open-ended medical VQA (Qwen3-VL-8B, InternVL3-8B, Gemma3-4B, LoRA). — [GRASP](https://arxiv.org/abs/2610.34561)
- [Weak; abstract] MediX-R1 rewards open-ended medical answers with an LLM YES/NO judge, medical-embedding similarity, and format/modality rewards. The LLM-judge part is not allowed under our rules. — [MediX-R1](https://arxiv.org/abs/2602.23363)

**SFT vs RL generalization and forgetting**
- [Strong; ICML 2025] Outcome-reward RL generalizes to unseen rule and visual variants while SFT memorizes. SFT is still needed first to stabilize output format, and RL improved the model's underlying visual recognition. — [SFT Memorizes, RL Generalizes](https://arxiv.org/abs/2501.17161)
- [Moderate] Forgetting is predicted by KL(fine-tuned ‖ base) measured on the new task. At matched new-task performance, RL keeps prior abilities much better because on-policy updates favour KL-minimal solutions. — [RL's Razor](https://arxiv.org/abs/2509.04259)
- [Moderate] RL updates only 5-30% of parameters, and the subnetworks overlap across seeds, data and algorithms (attributed to training on near-policy data). — [RL Finetunes Small Subnetworks](https://arxiv.org/abs/2505.11711)
- [Strong] RLVR raises pass@1, but base models reach higher pass@k at large k: RL narrows rather than expands support. — [Does RL Really Incentivize Reasoning Beyond the Base Model?](https://arxiv.org/abs/2504.13837)

**GRPO variants, prompt selection, rollouts**
- [Moderate-Strong] DAPO introduced four techniques: clip-higher; dynamic sampling (drop prompts whose groups are all-correct or all-wrong); token-level policy-gradient loss; overlong reward shaping. It reached 50 on AIME'24 with Qwen2.5-32B base, beating DeepSeek-R1-Zero-Qwen-32B (47) with 50% of the training steps. — [DAPO](https://arxiv.org/abs/2503.14476)
- [Moderate-Strong] Dr. GRPO: GRPO's length and std normalization bias inflates response length, especially for wrong answers. Removing it improves token efficiency; a minimalist recipe reached 43.3% AIME'24 with a 7B base. — [Understanding R1-Zero-Like Training](https://arxiv.org/abs/2503.20783)
- [Moderate-Strong] GSPO: sequence-level importance ratio and clipping. More efficient than GRPO and stabilizes MoE RL; contributed to Qwen3. — [GSPO](https://arxiv.org/abs/2507.18071)
- [Moderate] Online difficulty filtering: expected policy improvement is lower-bounded by the variance of per-prompt success probability, so intermediate-difficulty prompts are best. Up to +12% in under half the GRPO steps on math. — [Online Difficulty Filtering](https://arxiv.org/abs/2504.03380)
- [Moderate; author-reported, ICML 2026] BroRL: raising rollouts per prompt from 16 to 512 keeps improving results after step scaling (ProRL) saturates, and nearly doubles generation throughput (fewer filtered samples). — [BroRL](https://arxiv.org/abs/2510.01180)

**Reward hacking and spurious gains**
- [Strong-Moderate] Random rewards raised Qwen2.5-Math-7B on MATH-500 by 21.4 points (vs 29.1 with ground-truth rewards), but such spurious gains often fail on Llama3/OLMo2. Attributed to GRPO's clipping bias amplifying behaviours learned in pretraining; the authors urge validating RL on several model families. — [Spurious Rewards](https://arxiv.org/abs/2506.10947)
- VLM-R1's category enumeration and Rex-Omni's duplicate boxes (above) are the detection-specific hacking and collapse cases.

### Inferences
- **Why our GRPO gave only +0.3 to +0.9.** RL ran on in-distribution items after heavy SFT. Lingshu (−0.3), MedBridgeRL (gain bounded by Pass@K) and Perception-R1 (grounding: SFT ≈ RL) all predict small gains in that regime. The large RL wins in the literature are relative to untuned or few-shot baselines (CLS-RL, Visual-RFT, MedVLM-R1, Med-R1), on multi-object outputs, or out-of-distribution.
- **Changes most likely to raise RL payoff, in priority order:**
  1. **Detection/grounding RL with matched IoU + count terms.** Hungarian-matched IoU, an F1/count reward, a missing-detection penalty, and an over-count factor min(1, n_gt/n_pred) — the last aligns with the "never more boxes than true instances" rule. Evidence: Perception-R1's count terms took AP from 20.2 to 27.6-28.1; VLM-R1 odLength; Rex-Omni +3.8-4.0 F1 over a 22M-sample SFT model with duplicates eliminated.
  2. **No-thinking RL** (direct answer; exact-match or IoU reward; no format reward) for classification and perception at 0.8B. Evidence: CLS-RL (+3.1 over thinking RL at ~1/17 the training time), Perception-R1, Med-R1. Keep thinking off at inference as well: it also protects the 10 s per question budget.
  3. **Prompt pool by pass rate.** Estimate each prompt's pass rate under the current policy (8-16 samples) and keep 0.2-0.8 (InternVL3.5), or use DAPO dynamic sampling. Favour datasets and answer formats under-represented in the last SFT run (out-of-distribution-like): VLM-R1's out-of-domain +8.3 over SFT; CLS-RL's cross-dataset "free lunch".
  4. **Graded deterministic rewards for open-ended labels.** Full credit for an exact or curated-synonym match after string normalization; partial credit for a correct but generic ancestor in a fixed ontology; zero for wrong. SpeciaRL found binary exact match the worst reward and a driver of wrong answers. Rewards must stay deterministic (no LLM judge). An embedding-similarity reward is model-based, so clear it with the user/organizers first.
  5. **More rollouts on the hard tail** (pass rate 0.2-0.5), e.g., 8 → 16-32 (Perception-R1, BroRL). SpeciaRL saw 15 < 10, so tune N rather than assume more is better.
  6. **Guidance on all-fail groups.** When all G rollouts fail, inject the gold answer or a verified teacher answer as an off-policy sample (LUFFY, GRASP); teacher text must come from an Apache-2.0 Qwen model. Alternatively route these prompts back to SFT data ("bridge first", MedBridgeRL).
  7. **Algorithm.** Dr. GRPO's unnormalized loss + DAPO clip-higher + dynamic sampling. GSPO mainly matters for MoE and long sequences; for 1-20-token answers, token- and sequence-level ratios barely differ (inference).
- **Diagnostic before spending more RL compute.** Compute Pass@8 minus greedy Acc@1 on the held-out proxy. If that gap is under ~3 points, RL cannot add much (MedBridgeRL); spend on data and coverage instead. A large gap on held-out datasets makes RL on those prompts promising.
- **Guardrails.**
  - Run a random-reward control and a format-only control (spurious-reward risk is highest for Qwen-family models).
  - Monitor KL to the SFT model, response length, boxes per image, general held-out tasks (cf. InternVL3.5's POPE drop at 1B) and Pass@K (to catch support collapse).
  - Average RL checkpoints, or interpolate RL with SFT weights (WARP/WiSE-FT style), to trade reward against drift.
- **Validation.** Select RL checkpoints on the dataset-level held-out proxy, never on dev, and use paired bootstrap on identical items.

### Gaps
- No published RLVR results for ≤1B VLMs on many-class biomedical classification after large-scale SFT. The nearest evidence is 2B few-shot (CLS-RL) and 7B after SFT (Lingshu, MedBridgeRL).
- No numbers found for RL with deterministic hierarchical or synonym rewards on open-ended biomedical labels (SpeciaRL used an LLM judge).
- The effect of rollout count on classification RL is inconsistent across sources (Perception-R1/BroRL vs SpeciaRL).
- Not retrieved in this session: DINO-R1, GMAI-VL-R1, Rex-Thinker. MedGRPO and MedGround-R1 (medical grounding GRPO with spatial-semantic rewards) were found but not read. — [MedGround-R1](https://arxiv.org/abs/2507.02994)

## 3. Weight averaging and merging: soups, EMA, checkpoint averaging, TIES/DARE/Model Stock/Breadcrumbs, WiSE-FT

### Takeaway
Averaging fine-tunes that share an initialization is the cheapest reliable gain and is standard practice:
- soups across hyperparameters (Model Soups), across data orders (OLMo 2), and across data versions (Llama 3);
- WiSE-FT interpolation with the pre-fine-tuning weights, which buys large out-of-distribution robustness;
- interpolation of early and late SFT checkpoints, which restores pass@k diversity before RL.

Interference-aware merges (TIES, DARE, Breadcrumbs) were built for combining distinct task vectors and rarely beat plain averaging or task arithmetic on real LLM fine-tunes. Merging also gets harder as models get smaller. My estimate: +0.3 to +1.5 points in-distribution, possibly more on out-of-distribution / open-ended items, for a few GPU-hours of evaluation.

### Cited Findings
- [Strong; ICML 2022] Model Soups. — [Model Soups](https://arxiv.org/abs/2203.05482)
  - Averaging weights of models fine-tuned with different hyperparameters from the same pretrained model often improves accuracy and robustness; fine-tuned models "often appear to lie in a single low error basin".
  - A ViT-G soup reached 90.94% ImageNet top-1 (state of the art at the time) at no inference cost, and also improved out-of-distribution and zero-shot transfer.
  - A uniform average of all ingredients can underperform, which is why the paper proposes greedy (validation-ordered) soups.
- [Strong; CVPR 2022] WiSE-FT, interpolating zero-shot and fine-tuned weights: +4 to 6 pp under distribution shift over prior work, while also +1.6 pp on ImageNet, "at no additional computational cost". — [WiSE-FT](https://arxiv.org/abs/2109.01903)
- [Moderate; ECCV 2024, abstract] Model Stock: two fine-tuned models plus the pretrained anchor, interpolated layer-wise toward the centre of the fine-tuned weight space; claims to beat Model Soup with only two fine-tunes (CLIP). — [Model Stock](https://arxiv.org/abs/2403.19522)
- [Moderate; abstract] WiSE-FT between an early and the latest SFT checkpoint: pass@1 rises during SFT but pass@k "deteriorates rapidly" (diversity collapse). Interpolation "almost completely recovers Pass@k" while improving pass@1, and is a better RL starting point (better results with less data). — [Weight Ensembling Improves Reasoning](https://arxiv.org/abs/2504.10478)
- [Strong practice] Llama 3 (Sec. 4.1.5): "we average models obtained from experiments using various versions of data or hyperparameters at each RM, SFT, or DPO stage". — [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783)
- [Strong practice] OLMo 2 7B: three annealing runs from the same checkpoint with different data orders, averaged ("model souping"). The 13B/32B models souped three 100B-token runs and one 300B-token run. — [OLMo 2](https://arxiv.org/abs/2501.00656)
- [Moderate; abstract] "Recycle" merging at ~100B parameters: a learned linear combination of checkpoints from different runs (stages, objectives, hyperparameters, data mixes) beat every individual checkpoint and the merge baselines. Good merges put non-zero weight on almost all checkpoints: "even seemingly bad initial checkpoints can contribute". — [If You Can't Use Them, Recycle Them](https://arxiv.org/abs/2412.04144)
- [Moderate; abstract] In-the-wild LLM merging (4 base LLMs × 12 heterogeneous fine-tunes, 6 methods, 16 benchmarks): Task Arithmetic is "the only approach that reliably yields performance gains"; interference-aware and subspace methods "typically do not result in notable improvements over the base model". — [In-the-Wild Model Merging](https://arxiv.org/abs/2511.21437)
- [Moderate-Strong] Merging at scale (1B-64B; averaging, task arithmetic, DARE, TIES; up to 8 experts): merging works better from strong bases; "larger models facilitate easier merging" and tolerate more experts; methods behave alike at scale; merged large models can generalize better than multitask training. — [What Matters for Model Merging at Scale?](https://arxiv.org/abs/2410.03617)
- [Moderate] WARP: an EMA of the policy as the KL anchor, SLERP of independently RL-tuned policies, then linear interpolation back toward initialization. Iterating improves reward at fixed KL (Gemma). — [WARP](https://arxiv.org/abs/2406.16768)
- [Moderate; abstract] Merging constant-learning-rate checkpoints during pretraining gives significant gains and predicts annealing behaviour (dense and MoE models up to >100B). — [Model Merging in LLM Pre-training](https://arxiv.org/abs/2505.12082)
- [Moderate; TMLR] An EMA of weights improves generalization, label-noise robustness, calibration and transfer, and needs less learning-rate decay. — [EMA of Weights: Dynamics and Benefits](https://arxiv.org/abs/2411.18704)
- [Moderate] RL deltas are sparse (5-30% of parameters) and consistent across seeds, so averaging RL variants that share an SFT parent should interfere little. — [RL Finetunes Small Subnetworks](https://arxiv.org/abs/2505.11711)
- [Moderate] For LMMs, tuning only self-attention projections or MLP gate/up matched or beat WiSE-FT, LoRA, MoE and LwF on the learning-vs-forgetting trade-off. — [How to Teach LMMs New Skills](https://arxiv.org/abs/2510.08564)
- [Weak; abstract snippet] Merging task-specialized MLLM experts "incurs a merging tax of increased hallucination". — [MergeHEIR](https://arxiv.org/abs/2609.32422)
- [Weak; abstract] OptMerge benchmark for MLLM merging (VQA, geometry, chart, OCR, grounding; 10 algorithms): the proposed method reports a 2.48% average gain (baseline not stated in the abstract). — [OptMerge](https://arxiv.org/abs/2505.19892)
- [Strong; mechanism only] TIES (trim, elect sign, merge), DARE (drop and rescale delta parameters) and Model Breadcrumbs (mask tiny and outlier deltas) target interference between multi-task vectors. — [TIES-Merging](https://arxiv.org/abs/2306.01708); [DARE](https://arxiv.org/abs/2311.03099); [Model Breadcrumbs](https://arxiv.org/abs/2312.06795)
- [Strong; classic, not re-read] Models fine-tuned from the same pretrained weights stay in one basin with no barrier between them; independently trained networks do not (they need permutation alignment). — [What Is Being Transferred in Transfer Learning?](https://arxiv.org/abs/2008.11687); [Linear Mode Connectivity and the Lottery Ticket Hypothesis](https://arxiv.org/abs/1912.05671)

### Inferences
- **Ingredients.** We probably already have suitable ones: SFT runs on successive data versions, KD runs, GRPO runs and intermediate checkpoints, all from the same Qwen3.5-0.8B init — exactly the Llama 3 / OLMo 2 / Recycle setting. Cheapest first test: a uniform average of the final SFT, SFT+KD and SFT+GRPO checkpoints of the latest data version. Then add the previous data version's best model.
- **WiSE-FT toward the original weights.** Interpolating toward the original Qwen3.5-0.8B instruct weights (α on the fine-tuned side ∈ {0.6, 0.7, 0.8, 0.9}) is the cheapest test of whether part of the open-ended dev deficit is forgotten base knowledge. Full-LLM tuning forgot −23.3 held-out points in the LMM study, and WiSE-FT gave +4-6 pp out-of-distribution for CLIP. Risk: the base model's answer format differs, so check format compliance.
- **Number of ingredients.** Evidence spans 2 (Model Stock, with the anchor), 3-4 (OLMo 2) and up to 8 (merging at scale). At 0.8B expect diminishing returns beyond ~3-5 ingredients and more interference than at large scale.
- **When averaging fails (or needs care):**
  - Different base checkpoints: never average.
  - Very different learning rates or long separate continuations: check the midpoint's accuracy on the proxy before trusting the merge.
  - Uniform soups that include weak ingredients: use greedy selection on a proxy split, or Recycle-style learned weights.
  - Detection: re-check box-count compliance after merging; averaging an RL model that fixed duplicates with an SFT model could partly bring them back (inference).
- **Method choice.** For fine-tunes of the same task, prefer plain averaging or task arithmetic over TIES/DARE; the latter target combining distinct skills and failed to help in the in-the-wild study.
- **EMA.** Keep an EMA during every run (decay ~0.999-0.9999, scaled to step count). It is a free ingredient.
- **Validation.** Choose ingredients and α on proxy split A and confirm on split B. Don't run greedy soup selection on the same items used for the final comparison. At most one or two dev confirmations.

### Gaps
- No quantitative soup or merge results for ≤1B VLMs fine-tuned on large classification mixtures; the strongest numbers are for CLIP/ViT and large LLMs.
- No direct evidence on averaging SFT, KD-trained and RL-trained variants of a small VLM; only mechanism-level support (sparse RL deltas, WARP).
- Not retrieved: Model Stock's per-setting numbers, Model Soups' per-ingredient-count curves, and how learning-rate schedules affect whether checkpoints can be averaged.

## 4. Data-side post-training for generative classifiers: class balancing, long tail, curriculum, confusable-class hard negatives, synonym smoothing, replay

### Takeaway
For generative VLM classifiers the strongest documented driver of accuracy is how often a class was seen in training, so coverage and per-class balance dominate. Within a fixed data pool, the best-supported levers are:
- dataset- and class-level rebalancing with repetition caps (UniMax-style);
- confusable-class hard negatives (2026 preprints: about +3.9 over SFT);
- synonym-aware targets;
- replay of general data and selective-parameter tuning to limit forgetting.

Curricula show little benefit except under tight budgets or noisy labels. These levers cost one SFT re-run and address the 0.20-vs-0.70 dev gap more directly than RL or KD.

### Cited Findings
- [Strong; NeurIPS 2024] VLMs such as LLaVA significantly underperform CLIP on ImageNet-style classification. Per-class accuracy has a "strong correlation" with how often the class was seen in VLM training. Adding classification-focused data closes the gap and transfers to general ability (+11.8% on ImageWikiQA). — [Why Are Visually-Grounded Language Models Bad at Image Classification?](https://arxiv.org/abs/2405.18415)
- [Moderate] SpeciaRL: overly generic answers come from pretraining frequency bias (generic concepts are far more frequent), while the specific knowledge is often present (best-of-64 correctness 0.984). — [SpeciaRL](https://arxiv.org/abs/2603.03197)
- [Moderate] CLS-RL open-set setting: synonyms, plural forms and partially missing names are scored wrong, making open-set classification "much harder or even unrealistic" for some datasets. — [Think or Not Think](https://arxiv.org/abs/2503.16188)
- [Weak-Moderate; abstract] Long-tail SFT: concepts with weak pretrained support "require additional instructions to overcome their higher prior barriers". Adaptive budget allocation toward under-covered concepts (PASS) beat uniform allocation and seven selection methods. — [Overcoming Prior Barriers: SFT under Long-Tail Distribution](https://arxiv.org/abs/2610.12345)
- [Strong; ICLR 2023] UniMax: a uniform budget across sources with a cap on epochs per source beat temperature sampling at every scale tested (multilingual pretraining; analogous to mixing 406 datasets). — [UniMax](https://arxiv.org/abs/2304.09151)
- [Strong; classic, not re-read] Long-tail learning: instance-balanced representation learning plus class-balanced classifier re-training (Decoupling); loss or post-hoc logit adjustment with label frequencies (Logit Adjustment). — [Decoupling Representation and Classifier](https://arxiv.org/abs/1910.09217); [Long-Tail Learning via Logit Adjustment](https://arxiv.org/abs/2007.07314)
- [Strong; ICLR 2021] Curricula give "only marginal benefits" in standard training. They help with limited training budgets or noisy labels; anti-curricula don't. — [When Do Curricula Work?](https://arxiv.org/abs/2012.03107)
- [Moderate] Perception-R1 used an easy-to-hard curriculum with growing rollouts for RL detection. — [Perception-R1](https://arxiv.org/abs/2504.07954)
- [Moderate; ICLR 2025, abstract] Finedefics: poor fine-grained recognition comes from object-name misalignment. Contrastive training on object-attribute and attribute-category pairs, with similar-but-wrong categories as hard negatives, beat MLLMs of comparable size. — [Finedefics](https://arxiv.org/abs/2501.15140)
- [Weak; abstract] C2FT mines confusable groups from the model's own uncertainty: +3.87 over SFT and +4.35 over GRPO (Qwen3-VL-4B). — [C2FT](https://arxiv.org/abs/2611.41501)
- [Weak; ICLR 2026, abstract] Fine-R1: CoT SFT plus triplet-augmented policy optimization, 4 shots per sub-category; beat general MLLMs, reasoning MLLMs and CLIP (no numbers retrieved). — [Fine-R1](https://arxiv.org/abs/2602.07605)
- [Moderate; EMNLP 2020] Semantic label smoothing: smoothing over semantically similar, well-formed target sequences beat token-level smoothing on seq2seq tasks. — [Semantic Label Smoothing](https://arxiv.org/abs/2010.07447)
- [Moderate] Lingshu ablations (7B). — [Lingshu](https://arxiv.org/abs/2506.07044)
  - Removing general multimodal data hurt MMMU-Med (54.0 → 51.4) and PMC-VQA (56.3 → 54.5).
  - Removing medical text hurt most.
  - Removing synthetic multimodal data dropped OmniMedVQA from 82.9 to 71.6.
  - Accuracy rose from ~52% to 62% with data scale, then plateaued.
- [Moderate] Teaching LMMs new skills (LLaVA-OneVision, LLaVA-NeXT, Qwen2.5-VL). Learning gain / held-out change: full-LLM tuning +31.8 / −23.3; self-attention projections only +24.9 / −0.6; MLP gate&up only +30.5 / −2.1. Forgetting tracks the shift in output-token distribution and partly recovers after tuning on another skill. — [How to Teach Large Multimodal Models New Skills](https://arxiv.org/abs/2510.08564)
- [Moderate] MedGemma kept general data in its pretraining mixes (medical images at 10% weight) and reports "only minor decreases" vs Gemma 3 4B (MMLU-Pro 39.1 vs 43.6; MMMU 47.3 vs 48.8). — [MedGemma](https://arxiv.org/abs/2507.05201)

### Inferences
- **What the 0.20 vs 0.70 gap means.** Item-level holdout overstates generalization; dev errors are dominated by unseen concepts and answer forms. Per Zhang et al., the main lever is exposure: more licensed sources covering more concepts, and more training mass on rare classes, within repetition caps.
- **Concrete SFT data changes** (one SFT re-run; can be combined):
  1. **Sampling.** UniMax-style caps (e.g., ≤4-8 epochs per small dataset) with square-root or uniform-class weighting inside each dataset.
  2. **Aliases.** Train on a canonical label plus curated aliases (varied surface forms; semantic label smoothing over aliases). Greedy decoding emits one string, so keep the canonical form dominant. This teaches correct naming rather than gaming the scorer, but confirm it with the user if there is any doubt.
  3. **Confusable-class hard negatives.** Build multiple-choice and "which of these" prompts from a confusion matrix computed on the held-out proxy, or C2FT-like multi-image contrastive prompts.
  4. **Replay and selective tuning.** Keep ~5-15% general/instruction data (Lingshu, MedGemma). Consider freezing the MLP down-projections, or tuning attention + MLP gate/up only, to cut forgetting.
  5. **Curricula.** Skip explicit curricula unless training is budget-limited.
- **Concept-coverage audit.** Compute per-concept training frequency and correlate it with proxy accuracy (Zhang et al.) to find tail concepts to up-weight. Do not use dev items to choose concepts: that is test-set-discovery risk, so escalate if in doubt.
- **Validation.** Dataset-level holdout (whole datasets withheld), open-ended format, deterministic synonym-normalized scoring that mirrors the organizers' public description; report accuracy per training-frequency bucket.

### Gaps
- No controlled study of class-balanced sampling or logit adjustment for generative (autoregressive) VLM classifiers at ~1B; the evidence comes from discriminative long-tail learning and multilingual mixing.
- No measured effect of alias/synonym target expansion on open-ended VLM accuracy; only seq2seq label smoothing.
- Replay ratios for small medical VLMs are not ablated (Lingshu removes whole data categories, not ratios).

## 5. Realistic stacked gain and ranking by expected gain per GPU-hour (0.8B student, ~10 days, 4 H100)

### Takeaway
After strong SFT, published post-training stacks add at most a few points on perception and classification benchmarks:
- MedBridgeRL: +2.75;
- Lingshu: −0.3;
- InternVL3.5 small models: flat to slightly down on general perception.

Large gains appear only for reasoning or multi-object outputs. A realistic stack for our 0.8B is about +1.5 to +4 dev points (inference). That stack is soup/WiSE-FT, no-thinking classification RL with better prompt selection, detection RL with count-aware IoU rewards, and SFT data rebalancing; only the data/coverage side could plausibly do more. Compute is not the binding constraint: a 0.8B SFT epoch is on the order of 5-20 H100-hours at ~1B tokens (estimate). The binding constraint is a validation set we can trust.

### Cited Findings
- [Moderate] OctoMed-7B (large-scale SFT) + GRPO on 8k balanced MCQs: +2.75 average over six medical VQA benchmarks. — [When Does RL Help Medical VLMs?](https://arxiv.org/abs/2603.01301)
- [Moderate] Lingshu-7B: RLVR after multi-stage SFT took the average from 61.8 to 61.5. — [Lingshu](https://arxiv.org/abs/2506.07044)
- [Moderate] InternVL3.5: Cascade RL gains concentrate on reasoning; at 1B, general multimodal 61.6 vs 62.5 for the predecessor and POPE 86.8 vs 90.7. — [InternVL3.5](https://arxiv.org/abs/2508.18265)
- [Moderate] Perception-R1: SFT+RL did not stack over RL alone (COCO 30.8 vs 31.9 AP; Pixmo 77.1 vs 78.1). — [Perception-R1](https://arxiv.org/abs/2504.07954)
- [Moderate] Qwen3: after off-policy distillation, on-policy distillation added +19.4 AIME'24 vs +12.6 for RL, at 1,800 vs 17,920 GPU-hours. — [Qwen3](https://arxiv.org/abs/2505.09388)
- [Moderate] VA-OPD (2B student): on visual benchmarks on-policy distillation and GRPO are similar (64.6 vs 65.4); on math, on-policy distillation is better (45.4 vs 44.5). — [VA-OPD](https://arxiv.org/abs/2605.21924)
- [Moderate-Strong] Rex-Omni's GRPO stage for a 3B detector: 66k samples, 8 A100s × ~24 h. — [Rex-Omni](https://arxiv.org/abs/2510.12798)
- [Strong-Moderate] CLS-RL cost (8×A100, few-shot ImageNet): No-Thinking-RFT 94 min vs Thinking-RFT 1,587 min vs SFT 35 min. — [Think or Not Think](https://arxiv.org/abs/2503.16188)
- [Strong practice] Llama 3 and OLMo 2 finish their stages with weight averaging. — [Llama 3](https://arxiv.org/abs/2407.21783); [OLMo 2](https://arxiv.org/abs/2501.00656)

### Inferences
**Ranking for our setting** (0.8B; 4 H100 × ~10 days ≈ 960 GPU-hours on shared GPUs). Gains are estimated dev points (inference). GPU-hours are rough, assuming ~1B training tokens per SFT epoch and short no-thinking answers.

| Rank | Method | Est. GPU-h | Expected dev gain (inference) | Evidence strength | Main failure mode | Validation |
|---|---|---|---|---|---|---|
| 1 | Soup of existing same-init checkpoints (SFT / KD / GRPO, data versions) + EMA; WiSE-FT toward the original weights | 5-20 (evaluation only) | +0.3 to +1.5; more on out-of-distribution / open-ended items if forgetting is part of the deficit | Strong for vision soups, WiSE-FT, Llama 3, OLMo 2; weak for ≤1B VLMs | small-model interference; base-format drift; duplicate boxes return | select on proxy split A, confirm on split B |
| 2 | Detection/grounding GRPO, no thinking: Hungarian IoU + F1 count + missing-detection penalty + over-count factor | 40-120 | +2.6 to +6 AP/F1 over SFT on detection/grounding items in the 2-3B papers; overall dev effect depends on the share of such items | Moderate-strong (VLM-R1, Perception-R1, Rex-Omni) | reward hacking via category listing or long outputs; recall loss from over-cautious counts | per-task AP/F1 and box-count compliance on held-out datasets |
| 3 | SFT data rebalancing: UniMax caps, tail up-weighting, alias targets, confusable hard negatives, 5-15% replay, selective-parameter tuning | 20-80 (one or two SFT runs) | +0.5 to +3 (coverage-type gains; largest uncertainty) | Strong for the class-frequency effect; moderate/weak for hard negatives and aliases | head-class regression; overfitting small datasets | per-frequency-bucket accuracy on dataset-level holdout |
| 4 | Classification GRPO redone: no thinking, 0.2-0.8 pass band, held-out-format prompts, graded deterministic synonym/hierarchy reward, gold/teacher answer on all-fail groups, Dr. GRPO + clip-higher | 50-150 | +0.5 to +1.5 (vs measured +0.3 to +0.9) | Moderate (CLS-RL, InternVL3.5, DAPO, SpeciaRL, LUFFY); Lingshu shows small gains after SFT | spurious Qwen gains; support collapse; forgetting | random-reward control; Pass@K and KL monitoring; held-out datasets |
| 5 | On-policy distillation from a teacher proven better on the proxy (9B, or a fine-tuned 27B/35B), answer-verified and selective | 40-150 (plus teacher fine-tuning if 27B) | 0 to +1, mostly on long outputs | Moderate (Qwen3, Thinking Machines, VA-OPD); our logit KD measured ≈0 | teacher shares the coverage gap; capacity gap | measure the teacher-student gap on the proxy first; proceed only if ≥2 points |
| 6 | More off-policy logit KD from the same 9B | 50-150 | ≈0 (measured +0.0002) | our own data | — | drop |
| 7 | Explicit curriculum ordering | ~one SFT run | ≈0 | Strong negative (curricula are marginal) | — | skip |

- **Stacking is sub-additive.** RL, KD and soups all act partly by sharpening or regularizing the same SFT model (Perception-R1: SFT+RL < RL alone; Lingshu). A realistic total from ranks 1-4 is about +1.5 to +4 dev points, with most uncertainty in rank 3. Post-training will not close a ~50-point coverage gap; only data coverage can move dev substantially.
- **Suggested 10-day sequence (inference):**
  - Days 0-1: build the dataset-level held-out proxy (splits A and B); run the Pass@K-vs-Acc@1 diagnostic and the teacher-vs-student gap measurement; run the soup/WiSE-FT sweep (cheap, immediate result).
  - Days 1-4: SFT re-run with rebalancing, aliases, hard negatives and replay, with EMA on.
  - Days 3-7: detection/grounding GRPO and no-thinking classification GRPO from the new SFT model, in parallel on separate GPUs.
  - Days 7-9: soup the final SFT, the RL variants, and the on-policy-distilled model if the teacher gap justified it; check box-count compliance.
  - Days 9-10: one confirmation run on the quarantined dev harness, then freeze.
- **Overfitting and no-gaming protocol.** All selection on internal proxy splits; paired bootstrap or McNemar on identical items; a pre-registered decision rule; few dev looks; random-reward and format-only controls for RL; never tune prompts, synonym tables or soup weights on dev items.
- **Noise reference.** At p≈0.2 and N=1,000 items, one model's accuracy has a standard error of ≈1.26 pp (≈1.8 pp for an unpaired difference). Paired comparisons are tighter, but differences under ~1 pp on a few thousand items need paired tests and multiple seeds.

### Gaps
- No published end-to-end ablation of SFT → KD → RL → merge for a ≤1B VLM on classification and detection; the stacking estimate is inferred from 2-7B and text-LLM results.
- The GPU-hour estimates assume ~1B tokens per SFT epoch and short outputs; real throughput (image preprocessing, shared GPUs) was not measured.
- The share of detection/grounding items in the dev and private sets drives the value of rank 2. It should come only from public challenge documentation, never from inspecting dev items.
