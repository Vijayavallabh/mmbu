# Attack the Uncovered Three-Quarters of MMBU

**Polishing what already works will not win Track 3: our own records show that only 22–25% of dev items behave like items from sources we trained on. Those items score about 0.70, the rest score about 0.02–0.10, and every lever tested since v7 (KD, GRPO, WiSE-FT, mixture rebalancing, 154 extra datasets) measured at or below noise.** Each lever either sharpened the covered minority, traded it away for tiny out-of-distribution gains, or added datasets that rarely matched dev sources. A point of accuracy on uncovered items is worth about 0.74 S points, more than three times a covered point. So the moonshots worth running are those that raise generalization to unseen sources and repair mask-grounded classification, which is our worst task (0.129) but the frontier's best under the hidden set's full-context protocol. Within 72 hours, the plan builds an out-of-distribution proxy from the up to ~50 approved datasets that no v9.1 model has seen, so decisions stop depending on a dev noise floor of 1.5 base points. It banks deterministic gains that need no retraining (inference resolution matched to the 512-px training images, a soup of v9.1 replicates, a smaller vocabulary). It runs gated arms for forgetting-resistant fine-tuning, overlay-robust grounded training and an out-of-distribution re-test of the 2B, and adds targeted distillation only if the proxy shows a teacher gap. It also runs a coverage sprint ranked by dev aggregates and benchmark lineage, not by the plan's hidden-set modality counts, whose source must be verified first. Our central estimate is **+3 to +4 S points (about +10%)** on today's S3 of 0.3602, and roughly +9 (+25%) if both large arms and a favourable metadata-judge ruling land; a compliant v9.1 release candidate packaged by Dec 15 caps the downside. The user owns the gating decisions: whether v9.1 stands despite missing the pre-registered T3-data bars (we recommend yes, because the miss is inside noise and the comparison runs are compliance-excluded), a two-stage freeze, new GPU lines, organizer e-mails, dataset stamps and any switch to the 2B.

## Three-quarters of dev items behave like unseen sources

### Accuracy is worth ten times shrinkage

The Track 3 formula rewards accuracy far more than size. With base = 0.8·T + 0.2·C and S3 = base·(4.66e9/P)^0.1, our compliant reference kd_t3_08b_v91 has **base 0.2992 (T 0.1932, C 0.7232)**. At rc1's trimmed P of 729,738,304 (M = 1.20371), that gives **S3 = 0.3602** ([kd_t3_08b_v91.json](/home/prachh/work/mmbu/logs/dev_scores/kd_t3_08b_v91.json); [rc1_validation.json](/home/prachh/work/mmbu/release/rc1_validation.json)). One T point is worth 0.96 S points (+2.7%), while halving P is worth only +7.2%, so a 1% base gain equals a ~9.5% parameter cut (computed).

C makes up 48% of base and is flat across model sizes (elasticity 0.006, against 0.124 for T). That flatness is the only reason smaller models win on dev at all, and they win weakly: S scales as P^(−0.03±0.01), about +2.1% per halving ([dev_scores](/home/prachh/work/mmbu/logs/dev_scores/)).

The rc1 package itself is non-compliant. The v9pre lineage trained on 554 rows of excluded BraTS 2021 validation-cohort cases, so every release on both tracks must be rebuilt from v9.1 ([progress.md L1958-1963](/home/prachh/v/mmbu/progress.md)).

### A mixture fit explains every null result

Since the v7 Pass-2 schema fix, the 0.8B's dev base has stayed between 0.28 and 0.30, apart from v8, where C broke. Five data versions added 154 datasets and 254k rows but moved its dev T only from 0.1811 to 0.1932 ([progress.md L341, L2004](/home/prachh/v/mmbu/progress.md); [dev_scores](/home/prachh/work/mmbu/logs/dev_scores/)).

Writing T = f·ID + (1−f)·OOD explains why. In-distribution MSV accuracy is 0.68–0.72, unseen-dataset accuracy is 0.02–0.10, and the implied covered share f has stayed at **0.22–0.25 from v7 to v9.1** ([MSV reports](/home/prachh/work/mmbu/eval/sft_t2_9b_v9/strict/report.txt)).

The 9B's lead splits the same way. At v9, about 1.0 point of its 6.85-point T lead came from covered items and 4.8 from uncovered ones. That is why logit KD from the 9B added **+0.0002 base on v9.1**, while still adding about one in-distribution MSV point ([kd_t3_08b_v91.json](/home/prachh/work/mmbu/logs/dev_scores/kd_t3_08b_v91.json); [sft_t3_08b_v91.json](/home/prachh/work/mmbu/logs/dev_scores/sft_t3_08b_v91.json)).

The large historical jumps were format fixes, not capability gains: +13.3 base points from the v6→v7 Pass-2 schema fix, and +3.5 to +4.0 from the v8→v9pre metadata-generator fix ([progress.md L579-583, L1705-1708](/home/prachh/v/mmbu/progress.md)).

The organizing fact of this plan follows. With f ≈ 0.235, each point of accuracy on uncovered items is worth **0.77 T points, 0.61 base points and 0.74 S points** (computed), more than three times a covered point.

### The noise floor is 1.5 base points

The measuring stick constrains us as much as the model does. Three replicate pairs put the per-run SD of dev base at 0.55 points. One A-versus-B comparison therefore has an SD of 0.78 and needs **1.52 base points (2.14 T points) for 95% confidence** ([progress.md L1864-1866, L1898-1899](/home/prachh/v/mmbu/progress.md)). As a result, the pre-registered 1.0-point bars pass a change that does nothing 7–10% of the time, and picking the better of two near-identical runs inflates dev by about 0.3 points that do not transfer. Almost every lever on the table is worth less than this floor. So the plan moves decisions onto deterministic paired tests and a larger out-of-distribution proxy. Dev is used only as the rules allow: to choose among finished checkpoints and to decide which datasets to add, from aggregates.

### Six hidden constraints limit what is winnable

**1. The evaluation signal.** Dev may only choose checkpoints and datasets. Our only unseen-source validation, MSV-OOD v1, has 328 items from 8 datasets, too few to resolve the one-to-two-point effects at stake.

**2. Hidden coverage is unknown.** Dev excludes NC sources by design. The paper says the private split adds licence-restricted sources and differs in source composition, and all nine models it reports score lower on private than on public items ([MMBU](https://arxiv.org/abs/2606.06696)). So the covered share of the hidden set could sit above or below dev's 0.22–0.25. That single number drives both the value of coverage and the 0.8B-versus-2B choice.

**3. The official judges are unknown.** Our local judge puts C at 0.7232 and our strict matcher at 0.5469, a band of 3.5 base points. The official metadata judge is an unspecified LLM "decision model". Independent work finds that a second LLM judge agrees with the first on only 89.5% of items ([dev_score.py](/home/prachh/v/mmbu/eval/harness_replica/sanity/dev_score.py); [MMBU_PLAN.md §12.2 items 27-28](/home/prachh/v/mmbu/MMBU_PLAN.md); [Ye et al. 2026](https://arxiv.org/abs/2607.10240)).

**4. Training and inference see images at different resolutions.** Every training and MSV image is stored at 512 px, while the dev image-size statistic has a median of 512 px and a 25th percentile of 299 px. Every checkpoint loses 8.0–8.7 MSV points at 299 px and 14.7–15.4 at 224 px, and CT loses 12–18 ([progress.md L963-966, L1038-1041](/home/prachh/v/mmbu/progress.md)). The processor makes one LLM token per 32×32 px and its shipped floor is 65,536 px. So a 299-px hidden image arrives as roughly 90 visual tokens, against the 256 a 512-px training image gave (inference from [the processor config](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/preprocessor_config.json)).

**5. Fine-tuning erases some base knowledge.** The stock 9B truncated 1,264 of 3,147 dev answers in thinking mode, yet it still beats our fine-tuned 9B on fluorescence (0.187 vs 0.094) and infectious disease (0.294 vs 0.191). In November, the stock 2B instruct model scored 7.6% on unseen datasets, against 2.7–4.9% for our fine-tunes ([stock_qwen3.5_9b.json](/home/prachh/work/mmbu/logs/dev_scores/stock_qwen3.5_9b.json); [progress.md L401-405](/home/prachh/v/mmbu/progress.md)).

**6. People and approvals bind before GPUs do.** About 804 GPU-hours remain before a Dec 12 noon final-chain start, and 1,668 before Dec 21 noon. But the v9.1 data round took about 18 hours, ledger approvals are human-only, and Zenodo refuses the server. The records name data building, user approvals and assistant usage limits as the binding constraint ([chain_v91.log](/home/prachh/work/mmbu/logs/chain_v91.log); [round-5 download notes](/home/prachh/v/mmbu/docs/manual_downloads_round5_2026-12-01.md)).

### Dev aggregates, not hidden counts, re-rank the leverage map

The plan's hidden-set modality counts (for example, MRI 1,726 of 9,303) equal a number in the quarantined `umap_points` text. The compliance file allows citing them only from the organizers' leaderboard table ([compliance.md §3](/home/prachh/v/mmbu/docs/compliance.md); [MMBU_PLAN.md §2](/home/prachh/v/mmbu/MMBU_PLAN.md)). Until their source is verified, this report ranks and weights nothing by them. Table 1 re-weights our own per-cell results by dev shares instead.

| Cell (dev n) | Dev share | 0.8B | 9B | 9B lead, dev-weighted T pts | MSV in-distribution level (kd97) | Coverage ceiling, dev-weighted T pts |
|---|---|---|---|---|---|---|
| Ungrounded classification (1,761) | 56.0% | 0.210 | 0.275 | +3.65 | 0.721 | +28.6 |
| Mask-grounded (774) | 24.6% | 0.129 | 0.163 | +0.84 | 0.678 | +13.5 |
| Box-grounded (344) | 10.9% | 0.180 | 0.291 | +1.21 | 0.727 | +6.0 |
| Detection (237) | 7.5% | 0.327 | 0.367 | +0.30 | 0.614 | +2.2 |
| Optical (705) | 22.4% | 0.222 | 0.251 | +0.65 | 0.697 | +10.6 |
| Light microscopy (630) | 20.0% | 0.255 | 0.349 | +1.88 | 0.778 | +10.5 |
| Endoscopy (577) | 18.3% | 0.188 | 0.213 | +0.46 | 0.729 | +9.9 |
| X-ray (504) | 16.0% | 0.248 | 0.331 | +1.33 | 0.590 | +5.5 |
| MRI (261) | 8.3% | 0.065 | 0.061 | −0.03 | 0.635 | +4.7 |
| Fluorescence (171) | 5.4% | 0.024 | 0.094 | +0.38 | 0.661 | +3.5 |
| Ultrasound (104) | 3.3% | 0.120 | 0.154 | +0.11 | 0.677 | +1.8 |
| CT (91) | 2.9% | 0.121 | 0.231 | +0.32 | 0.769 | +1.9 |
| Other: EM, clinical photo, pathology (104) | 3.3% | 0.125 | 0.404 | +0.92 | — | — |

*Table 1. Computed from the v9.1 dev aggregates (0.8B = mean of SFT and KD) and the kd97 per-cell MSV report ([kd_t3_08b_v91.json](/home/prachh/work/mmbu/logs/dev_scores/kd_t3_08b_v91.json); [sft_t2_9b_v91.json](/home/prachh/work/mmbu/logs/dev_scores/sft_t2_9b_v91.json); [kd97 devsize report](/home/prachh/work/mmbu/eval/kd97_t3_08b_v7/devsize/report.json)). Task rows and modality rows each sum to about 6.0 points of 9B lead; the measured gap is 6.04. The ceiling assumes every item reaches in-distribution accuracy, which licence-restricted sources rule out. The 31 counting items are omitted.*

The re-weighting changes the map in three ways. First, the 9B's 6.04-point dev T lead comes mainly from ungrounded classification (3.65 points) and, by modality, from light microscopy (1.88) and X-ray (1.33), while on MRI the 9B is no better than the 0.8B, so extra capacity buys nothing there. Second, **MRI falls from the top coverage cell under hidden weights to fifth under dev weights** (4.7 points of ceiling), behind optical, light microscopy and endoscopy at about 10 each, so the plan's MRI-first dataset push rested on the count now under review. Third, mask-grounded classification carries a 13.5-point coverage ceiling but only a 0.84-point capacity gap, which means it is failing on format or coverage rather than on model size.

Two further pockets of gain come straight from dev aggregates. Eight near-zero domains (infectious disease, nephrology, orthopedics, ENT, rheumatology, biology, radiology, OB/GYN) hold **878 items, 27.9% of dev, at 3.5% accuracy**, worth about 6.1 T points if raised to the 25.5% of the other domains. And the medical-domain field of C earns only 0.445 judge credit in both the 0.8B and the 9B, a convention problem worth +1.41 base points at 0.80 credit ([kd_t3_08b_v91.json](/home/prachh/work/mmbu/logs/dev_scores/kd_t3_08b_v91.json)).

## The field's best recipes stop where our gap begins

### No one has solved open-ended biomedical perception

The benchmark's own paper shows that this problem is open for everyone. Across 21 models, the best open-weight open-ended ungrounded F1 is **0.111** (Qwen3-VL-32B). Open detection is near zero for every open-weight model. The mean closed-minus-open gap is 0.24 F1 for both ungrounded and mask-grounded classification ([MMBU](https://arxiv.org/abs/2606.06696)).

Under the full-context protocol that the hidden set uses, Opus-5.5 reaches only 0.336 on the private hard split, and Qwen3.8-27B reaches 0.174. The protocol alone moves the same model's score by up to about 4×: Opus-5's open mask-grounded score goes from 0.086 to 0.345.

Two details matter for us. The judge sees only the response and the reference and applies strict biomedical equivalence, including laterality, severity and specificity, so **the exact dataset-native label string is the only answer that leaves it nothing to interpret**. And mask-grounded items are inverted for us: under full context they are the frontier's easiest open task and our hardest.

| Model | Mask-grounded | Ungrounded |
|---|---|---|
| Opus-5.5 | **0.517** | 0.322 |
| Qwen3.8-27B | 0.334 | 0.169 |
| Our 0.8B | 0.129 | 0.210 |
| Our 9B | 0.163 | 0.275 |

Fine-tuning lifted our 9B's ungrounded score 13 points above the stock model's, but its mask-grounded score by under 2 ([kd_t3_08b_v91.json](/home/prachh/work/mmbu/logs/dev_scores/kd_t3_08b_v91.json); [stock_qwen3.5_9b.json](/home/prachh/work/mmbu/logs/dev_scores/stock_qwen3.5_9b.json)).

### The best biomedical recipes match what we already do

The strongest 2025–2026 recipes converge on what our 406-dataset registry already does, and none of them shows a way past unseen sources.

| Recipe | What it did | What happened |
|---|---|---|
| OctoMed-7B | Format-matched classification data and class balancing | One of only two medical models that consistently beat their bases on MMBU, yet its open-ended answers barely use the image (0.048 with it, 0.045 without) ([OctoMed](https://arxiv.org/abs/2511.23269); [MMBU](https://arxiv.org/abs/2606.06696)) |
| MedGemma | Medical data at 2–10% of its mixes; all multimodal post-training done as RL | Flat on MMBU ([MedGemma](https://arxiv.org/abs/2507.05201)) |
| Lingshu | Multi-stage SFT, then RLVR | Improves legacy benchmarks but degrades on MMBU; its RLVR "does not yield significant improvements" ([Lingshu](https://arxiv.org/abs/2506.07044)) |
| Hulu-Med | 3:1 medical-to-general data | Best mix in its ablations, but its captions were rewritten with Gemini, which our synthetic-text rule excludes ([Hulu-Med](https://arxiv.org/abs/2510.08668)) |
| Sage-Med | Three SFT stages, then RL | Finds that scale "primarily improves text capabilities rather than multimodal perception"; RL added about one point ([Sage-Med](https://arxiv.org/abs/2611.34575)) |

Two results favour our base model. Qwen3.5-4B nearly matches Qwen3.5-9B zero-shot on specialized medical perception (PathVQA 0.543 vs 0.573), and in HuluOPD on-policy distillation lifted a Qwen3.5-0.8B student from **69% to 90% of its specialist teachers' scores** ([Sage-Med](https://arxiv.org/abs/2611.34575); [HuluOPD](https://arxiv.org/abs/2611.32021)).

### Adjacent fields supply the mechanisms

**Label frequency.** Generative VLMs classify badly because label strings are rare in their training data, not because the information is missing. Per-class accuracy runs from 82.7% for classes seen more than 10,000 times to 3.0% for classes seen fewer than 10. Caption-style exposure teaches a label nearly as well as a classification template does ([Zhang et al.](https://arxiv.org/abs/2405.18415)).

**RL versus SFT.** Reinforcement learning generalizes where SFT memorizes. On out-of-domain grounding, VLM-R1 scored 63.14 after RL against 54.82 after SFT, and the SFT score degraded as training went on. RL's on-policy updates also forget less at matched new-task performance ([VLM-R1](https://arxiv.org/abs/2504.07615); [RL's Razor](https://arxiv.org/abs/2509.04259)). After heavy in-distribution SFT, however, RL mostly sharpens what the model already samples: medical-VLM gains are bounded by the starting Pass@K ([When Does RL Help Medical VLMs?](https://arxiv.org/abs/2603.01301)). That matches our own GRPO record at 2B: +0.2 to +0.9 MSV points, non-significant in three of four runs, with 55% of rollout groups already scoring 8/8 ([progress.md L191-276](/home/prachh/v/mmbu/progress.md)).

**Overlays.** Small models perceive filled masks poorly: 52–56% zero-shot at 1–3B, against about 85% for boxes. Describing the overlay in the instruction adds up to 29 points for large models. Training on randomized overlay styles generalizes to styles never seen in training ([VP-Bench](https://arxiv.org/abs/2511.11438); [ViP-LLaVA](https://arxiv.org/abs/2312.00784)).

**Coordinates.** Asking Qwen3.5 for xywh boxes instead of its native xyxy drops F1@0.5 from 77.7 to 17.4. Detection RL without an over-count penalty learns to spam boxes ([FindIt](https://arxiv.org/abs/2606.04282); [VLM-R1](https://arxiv.org/abs/2504.07615)).

**Competitions.** ImageCLEFmed GI-VQA was won by fine-tuned models ranging from under 1B to a few billion parameters. Remote-sensing studies find that domain specialists beat general models only where the evaluation format matches their tuning ([MEDVQA-GI 2025](https://ceur-ws.org/Vol-4038/paper_171.pdf); [remote-sensing survey](https://arxiv.org/abs/2607.20284)). The ensembles behind most Kaggle and LifeCLEF wins are excluded by our one-model rule.

### The underexplored moves attack forgetting and evaluation

The moves most teams skip attack forgetting and evaluation rather than adding data. Restricting which parameters SFT updates sharply changes the trade-off between learning and forgetting ([How to Teach LMMs New Skills](https://arxiv.org/abs/2510.08564)):

| Parameters tuned | Gain on new skill | Change on held-out tasks |
|---|---|---|
| Full LLM | +31.8 | −23.3 |
| MLP gate and up projections only | +30.5 | −2.1 |
| Self-attention projections only | +24.9 | −0.6 |

Four other moves have evidence behind them. On-policy distillation from a model's own earlier checkpoint restored lost instruction following (IF-eval from 79% back to 83%) while keeping new knowledge ([Thinking Machines](https://thinkingmachines.ai/blog/on-policy-distillation/)). Averaging fine-tunes from the same initialization is standard practice in Llama 3 and OLMo 2, and WiSE-FT bought 4–6 points under distribution shift for CLIP ([Llama 3](https://arxiv.org/abs/2407.21783); [OLMo 2](https://arxiv.org/abs/2501.00656); [WiSE-FT](https://arxiv.org/abs/2109.01903)). Raising small images past a minimum-pixel threshold helped Qwen2-VL on perception benchmarks, although extreme thresholds hurt ([Qwen2-VL](https://arxiv.org/abs/2409.12191)). And honest evaluation is itself a lever: when prompts are tuned for one model only and statistics are skipped, medical VLMs' apparent win rate over their bases jumps from 6.3% to 62.5% ([Jeong et al.](https://arxiv.org/abs/2411.08870)), the self-deception that a dataset-level holdout with paired tests guards against.

## Five moonshots aimed at unseen sources and marked regions

A moonshot here means a change that could move S by two points or more (about +6%). It does so by acting on the uncovered majority of items or on grounded items. Each one is sized from our own anchors and comes with a test that decides it without the dev set.

**Our edge is measurement.** Suppose a team can see unseen-source accuracy move by one point, on data it has already approved. That team can make bets that teams steering by a noisy public split cannot. The proxy that provides this measurement is the first action in Section 5.

### 1. Stop fine-tuning from erasing what the base model knew

Forgetting is the cheapest unexploited explanation for our near-zero cells. The stock 9B beats our fine-tuned 9B on fluorescence and infectious disease even while truncating 40% of its answers, the stock 2B instruct model out-scored our fine-tunes on unseen datasets in November, and the stock 0.8B scored 4.9% on unseen datasets against 2.4% and 4.6% for the two v9 SFT seeds ([progress.md L401-405](/home/prachh/v/mmbu/progress.md); [MSV reports](/home/prachh/work/mmbu/eval/sft_t2_9b_v9/strict/report.txt)). WiSE-FT showed that the trade exists but is expensive: at α 0.5, the 0.8B gained 2.1 out-of-distribution points (0.055 vs 0.034) and lost 6.7 in-distribution points (0.629 vs 0.696). On dev weights that nets to about zero (computed from [progress.md L421-426](/home/prachh/v/mmbu/progress.md)).

**The moonshot replaces weight interpolation with forgetting-resistant training**, in two arms. Arm A updates only the MLP gate and up projections. Arm B keeps full SFT but mixes in 10% replay rows in which the stock Apache-2.0 Qwen3.5 model answers open questions about approved training images, so its own naming behaviour stays in the data. The anchors are the parameter-selective result above (held-out forgetting cut from 23.3 points to 2.1 while keeping 96% of the learning) and on-policy self-distillation restoring lost skills ([How to Teach LMMs New Skills](https://arxiv.org/abs/2510.08564); [Thinking Machines](https://thinkingmachines.ai/blog/on-policy-distillation/)).

**Prize.** Suppose the arms lift unseen-source accuracy by 1–3 points at a cost of at most one in-distribution point. Then **dev T rises 0.5–2.3 points and S rises 0.5–2.2 points** (computed with f = 0.235).

**The payoff grows with base knowledge.** So the same arm belongs on the 2B, whose stock model scored 7.6% on unseen datasets. It also belongs on the Track 2 9B, where each 0.01 of T adds 10.6% to S2.

**The test comes before any training.** Score the stock and fine-tuned 0.8B, 2B and 9B on the new proxy with non-thinking packaging. Launch the arms only if, in at least three modalities, the stock model is ahead of its fine-tune or within half a point of it.

**Compliance.** Replay text must come from a stock Apache-2.0 Qwen model (confirm the Qwen3.5 card licence), and the images must come from approved official training splits. Choosing which parameters to train is a training choice and leaves the architecture stock.

### 2. Make the marked region legible to a 0.8B model

Mask-grounded items are a quarter of dev and our weakest task, and the inversion against the frontier points to the input rather than to capacity. The 9B leads the 0.8B there by only 0.84 dev-weighted T points, and on our own MSV renderings the 0.8B scores **0.678 on mask-grounded rows**, close to its 0.721 on ungrounded ones ([kd97 devsize report](/home/prachh/work/mmbu/eval/kd97_t3_08b_v7/devsize/report.json)). A model that reads our overlays but not the benchmark's would behave exactly like this. The paper does not specify overlay colour, alpha or outline style, and the notes do not record ours ([MMBU](https://arxiv.org/abs/2606.06696)).

**The decisive test needs no training.** Re-render the MSV mask and box rows in four styles we did not train on: other colours, outline versus translucent fill, thinner lines and thicker lines. If accuracy falls by five points or more under any style, the moonshot is to rebuild every grounded training row with randomized overlay styles, describe the overlay in varied paraphrases in the question, and add 10–30k rows that ask which structure is marked or list several marked regions, the amount SoM-LLaVA found sufficient ([SoM-LLaVA](https://arxiv.org/abs/2404.16375); [VP-Bench](https://arxiv.org/abs/2511.11438); [MedVP](https://arxiv.org/abs/2501.02385)).

**Prize.** Lifting mask-grounded accuracy from 0.129 to the 0.8B's own ungrounded level (0.21) adds about **2.0 dev T points and 1.9 S points**. On the frontier, mask-grounded accuracy is about 1.6× ungrounded; matching that pattern would be worth about 5 S points, an upper bound rather than a forecast (computed).

**Compliance.** Randomization is style-agnostic by design. Choosing a style to match dev items or the quarantine would be tuning on the evaluation set.

### 3. Re-open the size decision with unseen-source evidence

**The original size decision compared unlike runs.** Track 3 stayed on the 0.8B because 0.3010 × 1.185 beat 0.3138 × 1.077. But that compared a v9pre "high draw" against the only 2B run, which used v9 data. On the same v9 data, both trimmed, the 0.8B leads by just **1.1% (0.3458 vs 0.3421)**, inside one run-SD of S (about 1.8%) ([progress.md L1844-1847, L1861-1866](/home/prachh/v/mmbu/progress.md)).

**The answer depends on hidden coverage.** The two-component model puts the 2B's score ratio over the 0.8B at:

| Covered share of the hidden set (f) | 2B / 0.8B |
|---|---|
| Dev-like coverage | 1.030 |
| 0.10 | 1.074 |
| 0.05 | 1.100 |

Its input is the 2B's 8.5% on unseen datasets against the 0.8B's 3.5%. That rests on one run each and 328 items, and the model over-predicts the 2B's dev T by 1.6 points ([eval reports](/home/prachh/work/mmbu/eval/sft_t2_9b_v9/strict/report.txt)).

**Prize.** About +2.7 to +3.6 S points if hidden coverage is low; a loss of about 0.4 if it is dev-like.

**Cost.** A v9.1 2B costs about 11 GPU-hours per run. Two replicates plus the proxy can therefore settle what one run on 328 items could not.

**Interaction with moonshot 1.** Forgetting control should help the 2B more than the 0.8B, because the 2B's stock model knows more (MMLU-Pro 55.3 vs 29.7, non-thinking) ([Qwen3.5-0.8B card](https://huggingface.co/Qwen/Qwen3.5-0.8B)).

**Owner.** This is the user's strategy decision under the plan's gates. The switch rule must be fixed before the runs finish (Section 5).

### 4. Distil the 9B's unseen-source advantage, not its labels

**Why logit KD failed.** It ran on training prompts. There the 9B and the 0.8B are already almost equal (in-distribution size elasticity about 0.025), while the 9B's lead lives on uncovered items.

**The fix is to redirect distillation to prompts neither model has labels for.** Use approved training-split images from datasets absent from both models' SFT, asked in MMBU's full-context style, and train with on-policy reverse KL. That is the HuluOPD recipe aimed at the right items. AdaOPD offers a 15-minute check that predicts whether the teacher's style will make the student collapse into repetition ([HuluOPD](https://arxiv.org/abs/2611.32021); [AdaOPD](https://arxiv.org/abs/2612.02892)).

**Prize.** The 9B led by 4.8 T points on uncovered items at v9. Transferring a quarter to a half of that is worth **+1.2 to +2.4 T and +1.2 to +2.3 S points** (computed).

**Risks.** The evidence here is the weakest of the five. The lead may be knowledge a 0.8B cannot hold (the 0.8B scores 11.9 on GPQA against the 2B's 51.6), distillation slowed factual recall in a 1B student (TriviaQA 56.7 with plain next-token training vs 53.9 with forward KL) ([Switch Distillation](https://arxiv.org/abs/2609.01532)), and no source shows distillation transferring generalization rather than skills. The gate is therefore a 9B lead of at least two points on the proxy.

**Compliance.** Logit-level on-policy distillation keeps teacher text out of the training data. Sequence-level KD on answers generated by our fine-tuned 9B would need a ruling on whether a fine-tune counts as an Apache-2.0 Qwen model.

### 5. Ask the organizers before touching the metadata convention

**What C could be worth.** C is the one lever where a single answer could be worth three S points ([kd_t3_08b_v91.json](/home/prachh/work/mmbu/logs/dev_scores/kd_t3_08b_v91.json)):

| Change | Base points | S points |
|---|---|---|
| C from 0.72 to 0.80 | +1.54 | +1.85 |
| C from 0.72 to 0.85 | +2.54 | +3.05 |
| Medical-domain field alone (0.445 in both models) to 0.80 | — | +1.70 |

**Why we cannot simply tune it.** The matcher and our judge disagree in opposite directions on medical domain (0.622 vs 0.445) and on specimen (0.061 vs 0.875). The official credit is therefore uncertain by 0.1–0.2 per field. And any convention tuned against dev metadata would be test-set discovery.

**The bold, compliant move is to ask.** One office-hours question should cover how the metadata judge scores, whether the domain field is assigned by dataset-level specialty or by image content, and whether the specimen field is assigned by organism or by preparation (the paper shows a "Human" record next to a "human tissue, human fluid, human smear" template). Align training targets to the paper's published taxonomy only after the answer and a compliance sign-off ([MMBU](https://arxiv.org/abs/2606.06696)). In related work, taxonomy-aware fine-tuning cut cross-branch errors to 1.6% where plain fine-tuning left 35.6%, though at a lower F1 ([Schaper et al.](https://arxiv.org/abs/2601.14827)).

**Track 2 question.** The same e-mail should carry the Track 2 question the plan already holds: is Acc_base measured with our non-thinking processor and template? If so, T_base plausibly rises from 0.1335 to about 0.18–0.19 and S2 falls by 30–47%. Asking for the symmetric measurement is the honest position, and S2 planning should assume it ([MMBU_PLAN.md §12.2 item 11](/home/prachh/v/mmbu/MMBU_PLAN.md); [T_base score files](/home/prachh/work/mmbu/eval/tbase_9b_instruct/v1cu/score.json)).

## Only bets measured off the dev set can clear a 1.5-point floor

Ranking these bets means weighing each prize against three costs that the notes measure: a single dev comparison cannot see effects below 1.5 base points, four shared H100s give 800–1,670 GPU-hours, and every new dataset, GPU line or e-mail waits on a person. Table 2 scores each bet on those terms. Prizes are in S points (0.01) on today's 0.3602, computed from our own anchors. The verdicts are judgments from the cited evidence.

| Bet | Prize if it works (S pts) | Our anchor | Decided on | GPU-h | Approvals | Verdict |
|---|---|---|---|---|---|---|
| Unseen-source proxy (MSV-OOD v2) | Enabler: makes ~1-point unseen-source effects visible | MSV-OOD v1 has only 328 items | Binomial SE ≤ 0.5 pt at ~3,000 items | ~5 | None (approved rows only) | Do first |
| Inference resolution matched to training | +0.5 to +1.0 | −8 to −15 MSV pts at 299/224 px | MSV at reduced sizes, paired; detection checked separately | ~2 | None | Bank if it passes |
| Soup of v9.1-lineage checkpoints | +0.3 to +1.4, plus insurance against a low draw | Per-run SD 0.55 base | MSV + proxy, paired | ~5 | None | Bank if it passes |
| Vocabulary margin of 64k or 32k rows | +0.34 to +0.53 | 'none' margin re-tokenized 11% of held-out strings | Same weights, paired (SE ≈ 0.2) | ~5 | None | Bank if it passes |
| Overlay-robust grounded training (moonshot 2) | +1.9 (≈5 upper bound) | Mask 0.129 vs ungrounded 0.21; MSV mask rows 0.678 | Style stress test, then unseen-style holdout | ~31 + rebuild | GPU line | Run if stress test trips |
| Forgetting-resistant fine-tuning (moonshot 1) | +0.5 to +2.2 (more at 2B and 9B) | Stock beats fine-tune in several cells; WiSE-FT nets ≈0 | Proxy ΔOOD against MSV ΔID | ~31 per size | GPU line; licence check | Run if diagnostic trips |
| 2B re-test (moonshot 3) | +2.7 to +3.6 if hidden coverage is low; −0.4 if dev-like | Same-data tie; OOD 8.5% vs 3.5% | Proxy OOD lead, two replicates | ~23 | GPU line; user's switch | Run; user decides |
| Unseen-source distillation (moonshot 4) | +1.2 to +2.3 | KD +0.0002 on dev; 9B leads by 4.8 on uncovered items | Teacher gap ≥ 2 pts, then arm | 40–80 | GPU line; ruling if sequence-level | Gated, second wave |
| Coverage sprint, 10–20 datasets | +0.5 to +1.5 in total (≈0.02–0.10 each) | +154 datasets moved dev T +1.2 | Dev aggregates for CC BY sources; NC gains invisible | Folds into final chain | Stamps, downloads, e-mails | Run in two batches |
| Metadata convention (moonshot 5) | +1.85 to +3.05 if the official judge behaves like ours | Medical domain 0.445 at both sizes | Organizer answer; MSV metadata | ~8 | E-mail; compliance ruling | Ask now; act on the answer |
| FFN prune + KD heal | +0.4 to +0.5 net (+1 to +1.5%) | 4B FFN prune lossless after KD | Paired MSV + proxy | 20–40 | GPU line | Only on idle GPUs |
| Detection RL with count-aware IoU | ≤ +0.45 | Detection is 7.5% of dev | Box F1 on held-out datasets | 40–120 | GPU line | Drop unless GPUs idle |
| More logit KD, curricula, thinking, ViT/depth pruning, rebalancing to hidden shares, judge-reward RL | ≈0, negative or non-compliant | KD +0.0002; exp_mix −1.33; thinking ±0.001 | — | — | — | Drop |

*Table 2. Anchors come from the internal-lever records ([progress.md](/home/prachh/v/mmbu/progress.md); [dev_scores](/home/prachh/work/mmbu/logs/dev_scores/); [held-out margin report](/home/prachh/work/mmbu/release/trim_work/heldout_margin.json)). Literature priors come from the sources in Sections 2 and 3, including [Huang et al.](https://arxiv.org/abs/2604.24380) for pruning retention and [Perception-R1](https://arxiv.org/abs/2504.07954) for detection RL. The per-dataset coverage value multiplies three numbers: about 23 hidden items per source (9,303 private items over 410 sources, from the paper), the 0.65 accuracy gain from moving an item from uncovered to covered, and the coverage review's source-probability priors.*

### How the central estimate is built

The central +3 to +4 S points is the sum of mid-range values for the tiers most likely to pass: about 1.5 points from the deterministic tier, about 1.5 from one of the two large arms, and about 0.8 from the sprint's expected yield. The +9 case needs both arms, the full sprint and a favourable metadata ruling at once. The tiers are sub-additive, because soups, resolution and the arms partly act on the same items.

### Three rules for getting past the noise floor

Same-weights changes (resolution, vocabulary, soups) are decided by paired tests on MSV plus the proxy, where about 10,800 items at a 3% flip rate give an SE of about **0.17 points** (computed, following the internal-lever estimate). Every training arm gets two true data-order replicates, because our SFT replicates all shared data_seed 42 and saw identical batches, so they understate real seed variance ([progress.md L1898-1899](/home/prachh/v/mmbu/progress.md)). And dev is consulted once per decision, only to choose among finished checkpoints, under a do-no-harm rule: a candidate is rejected only if it trails by more than 1.52 base points.

### GPUs do not bind; human steps do

The first wave needs roughly 150 GPU-hours. It covers proxy scoring and diagnostics, the three bankable tests, two-replicate arms for moonshots 1 and 2 and for the 2B, and one Track 2 9B variant. Add unseen-source distillation and two final chains of 45–53 GPU-hours each, and the total is about 300. That compares with 804 GPU-hours available before a Dec 12 noon start ([chain_v91.log](/home/prachh/work/mmbu/logs/chain_v91.log)), which leaves room for a third replicate wherever an arm lands near its bar.

The human steps are tighter. Every dataset needs a user-stamped ledger row, Zenodo files need a user download from another network, and although all twelve round-5 permission e-mails were granted the same day, replies are not guaranteed ([round-5 download notes](/home/prachh/v/mmbu/docs/manual_downloads_round5_2026-12-01.md)); GPUs 3–6 belong to the user's jobs ([session-handoff.md L37-38](/home/prachh/v/mmbu/session-handoff.md)). So the plan batches approvals into two decision sets, on Dec 4 and about Dec 10, and keeps the whole first wave runnable on data that is already approved.

### Risks inside the bets

**Format fragility.** At 0.8B, Pass-2 failures ranged from 0% to 15% across near-identical v8 runs, and every 5% of failed items costs about 0.7 base points. So every arm's pass bar includes parse rates.

The compliance traps are specific ([compliance.md](/home/prachh/v/mmbu/docs/compliance.md)). Soup ingredients must all come from the v9.1 lineage, because the v9pre lineage is excluded. The paired vocabulary test that the internal-lever records propose "on dev plus MSV" would need per-item dev comparisons, so it moves to MSV and the proxy, as do all processor and vocabulary choices. RL rewards stay deterministic. And Micro-Bench sources, whose authors overlap with MMBU's, are fetched only by public routes, with no author contacted.

### Track 2 rewards the same moves four times harder

**The arithmetic.** S2 = 0.3468 × (0.2536 − 0.1335) = 0.0417. Each 0.01 of T adds 10.6% to S2, while each 0.01 of C adds only 0.6% ([sft_t2_9b_v91.json](/home/prachh/work/mmbu/logs/dev_scores/sft_t2_9b_v91.json)).

**The biggest risk is one we should not try to move.** If T_base is measured with symmetric non-thinking packaging, S2 falls by 30–47%. Pushing T_base down through asymmetric packaging would be metric gaming, so the plan's request for symmetric measurement stands.

**The Track 2 sequence.** The evidence for forgetting is strongest at 9B, so the Track 2 bet starts with an evaluation-only WiSE-FT sweep between our v9.1 9B and stock Qwen3.5-9B under a non-thinking template, with truncation and parse rates checked. The sweep has never been run at 9B; at 2B and 0.8B it traded in-distribution accuracy for unseen-source accuracy ([progress.md L421-426](/home/prachh/v/mmbu/progress.md)). A 9B SFT that tunes only the MLP gate and up projections (~33 GPU-hours) follows if the sweep or the 0.8B arm shows unseen-source gains, and overlay, resolution and soup gains carry over to the 9B directly.

## A two-stage freeze with pre-registered bars

### Recommended schedule

The latest final-chain start is Dec 12 noon for a Dec 15 freeze, or Dec 21 noon for a Dec 24 freeze. Each leaves about two days to package and validate. The plan reserves Dec 15–29 for the private-to-public upload, with a buffer of at least 48 hours ([chain_v91.log](/home/prachh/work/mmbu/logs/chain_v91.log); [MMBU_PLAN.md §12.6](/home/prachh/v/mmbu/MMBU_PLAN.md)).

We recommend a two-stage freeze: a **safe candidate** (v9.1 plus whichever bankable gains pass, compliant from day one) packaged by Dec 15, and a **moonshot candidate** from a Dec 21 final chain that replaces it only if every component passed its own bar. Moving the effective freeze is a schedule change and **the user's decision**. It roughly doubles the experiment window (from 804 to 1,668 GPU-hours) and makes room for the 5–8-day permission datasets.

### Decisions the user owns

**1. The v9.1 bar miss.** The records already escalate this one ([session-handoff.md L31-32, L51](/home/prachh/v/mmbu/session-handoff.md)):

| v9.1 model | Dev base | Pre-registered bar |
|---|---|---|
| SFT | 0.2990 | above 0.3057 |
| KD | 0.2992 | above 0.3066 |

We recommend accepting v9.1 as the data baseline for both tracks. The bars were set against v9pre runs that are now compliance-excluded and cannot ship, the misses (−0.67 and −0.74) sit inside the 1.52-point noise floor, and v9.1 is +0.33 above the v9pre SFT mean and +1.17 above the v9 SFT mean. One condition from the original rule should stay: its MSV half (SFT ≥ 0.6709, KD ≥ 0.6819). v9.1 has not been scored on MSV yet, and that takes 13 minutes.

The user's other decisions are the two-stage freeze; the first-wave GPU lines (proxy scoring, the three arms, the 2B and the 9B sweep, plus whether GPUs 3–6 can be lent); the organizer e-mail on the metadata judge, the metadata convention and a symmetric T_base; the wave-1 dataset stamps and downloads; and, later, the 2B switch under the rule fixed in row 9 of Table 3.

### Action plan

| # | Action | Window | User approval | Pre-registered pass bar | If it fails |
|---|---|---|---|---|---|
| 1 | Decide the v9.1 bar miss; score v9.1 on MSV | Dec 4 | **User's decision** | Accept if v9.1 MSV ≥ 0.6709 (SFT) / ≥ 0.6819 (KD) | Wait for the launched replicates; the records show no compliant earlier data version |
| 2 | Build MSV-OOD v2 from approved datasets absent from v9.1 (missed for timing, not compliance), official training splits only | Dec 4–6 | None: agent work on approved rows | ≥ 30 datasets, ≥ 2,500 items, ≥ 5 modalities, all four task types; zero image-hash hits against v9.1 training; binomial SE ≤ 0.5 pt; run-to-run SD measured on two v9.1 seeds | Add datasets; until then decide on MSV only and defer arms that need the proxy |
| 3 | Diagnostics on existing checkpoints: stock vs fine-tuned 0.8B, 2B and 9B; proxy gaps for 9B vs 0.8B and 2B vs 0.8B; overlay style stress test; Pass@8 − Acc@1 | Dec 5–6 | GPU line (evaluation only) | Triggers fixed now: moonshot 1 if stock ≥ fine-tune − 0.5 pt in ≥ 3 modalities; moonshot 2 if any unseen style costs ≥ 5 pts on MSV grounded rows; 2B replicates if the 2B leads by ≥ 3 pts; moonshot 4 if the 9B leads by ≥ 2 pts; classification GRPO only if Pass@8 − Acc@1 ≥ 3 pts | Arms that are not triggered are dropped, and their GPUs go to replicates |
| 4 | Resolution alignment: raise processor min_pixels toward the training-image area (value chosen on MSV) | Dec 5–7 | None | MSV at 299 px gains ≥ 3 pts (paired CI excluding 0); native 512-px MSV unchanged within paired noise; proxy non-negative; detection hits on sub-512 images within −1 pt | Keep the shipped processor |
| 5 | Soup of SFT seeds with distinct data orders plus KD, v9.1 lineage only | Dec 6–8 | None | Soup ≥ ingredient mean on MSV-ID (paired CI lower bound ≥ 0) and ≥ best ingredient − 0.3 on the proxy; Pass-1 parse ≥ 0.997, Pass-2 1.000; boxes per image not higher | Ship the best single checkpoint, chosen on dev aggregates |
| 6 | Vocabulary margin: BPE-rank 64k and 32k with merge closure, against the ASCII margin | Dec 6–9 | None | Smallest margin whose paired loss on MSV + proxy has a 95% upper bound below break-even (0.28 base for 64k, 0.44 for 32k), with no rarest-decile label regression beyond noise | Keep 127,961 rows |
| 7 | Moonshot 2: randomized overlays, overlay-described prompts, 10–30k marked-region rows; 2 replicates | Dec 6–11 | GPU line | +5 pts on an unseen-style grounded holdout (arm means, CI excluding 0); other MSV-ID cells ≥ −0.5; Pass-2 parse 1.000 | Drop |
| 8 | Moonshot 1: an arm tuning only the MLP gate and up projections, and a 10%-replay arm; 2 replicates each, at 0.8B (and at 2B if row 9 runs) | Dec 6–11 | GPU line; licence confirmation | 0.235·ΔID + 0.765·ΔOOD ≥ +1.0 pt on arm means; ΔOOD CI excluding 0; Pass-2 parse 1.000 | Drop |
| 9 | Moonshot 3: 2B on v9.1, 2 replicates | Dec 6–10 | GPU line; **switch is the user's decision** | Switch only if the trimmed 2B soup's dev-aggregate S ≥ 0.985 × the 0.8B soup's **and** the 2B leads on the proxy by ≥ 3 pts with CI excluding 0 | Stay on the 0.8B |
| 10 | Coverage wave 1 (open sets): Wong 2022, Tang 2019 and Nirschl 2018; Plasmodium/Trypanosoma/Babesia, Chula-ParasiteEgg-11 (training zip only) and TBX11K; BTXRD and HBFMID; Dataset for Fetus Framework; OpenOrganelle and CryoET Data Portal subsets | Dec 4–9 | **New datasets:** ledger stamps; user download for Chula | Per dataset: user-stamped row; official training split (or the registry's existing rule where none exists); GMAI, uBench and decontamination hashes clean; native labels checked against dataset docs; MSV-ID not lower by > 0.5 after adding | Drop that dataset |
| 11 | Organizer e-mail: metadata judge, domain and specimen convention, symmetric T_base | Send Dec 5 | **Outward e-mail** | Written answer plus compliance sign-off before any convention change; afterwards, MSV metadata credit and dev C (checkpoint choice only) not lower | Keep the current convention |
| 12 | Track 2: WiSE-FT sweep (evaluation only), then a 9B SFT that tunes only the MLP gate and up projections | Dec 6–12 | GPU line | ΔOOD ≥ +2 pts with ΔID ≥ −1; Pass-1 parse ≥ 0.997; zero truncation | Ship the v9.1 9B |
| 13 | Moonshot 4: unseen-source distillation, if row 3 triggers it and the AdaOPD check passes | Dec 9–15 | GPU line; ruling if sequence-level | ΔOOD ≥ +1.5 pts with ΔID ≥ −0.5 | Drop |
| 14 | Coverage wave 2 (permission or registration): ATLAS 2023, M&Ms-2, MyoPS, CMRxMotion, Polat eardrum, KiPA22 | Dec 5–18 | **Outward e-mails**, registrations, **new datasets** | Same per-dataset bar as row 10 | Drop that dataset |
| 15 | Safe final chain: v9.1 plus passed bankable gains and wave-1 data | Start by Dec 12 12:00; freeze Dec 15 | None beyond the existing plan | P recount; offline vLLM dry run; Pass-1 parse ≥ 0.997, Pass-2 1.000; one dev look not below v9.1 KD by > 1.52 base | Ship the rebuilt v9.1 KD package |
| 16 | Moonshot final chain: passed arms, wave-2 data, best size | Start Dec 21 12:00; freeze Dec 24 | **Schedule change** | Every component passed its own bar; one dev look not below the safe candidate by > 1.52 base; same packaging checks | Keep the safe candidate |

*Table 3. ΔID and ΔOOD are changes, in points, in MSV in-distribution accuracy and in unseen-source accuracy on the proxy. The weights 0.235 and 0.765 are the dev-implied covered and uncovered shares.*

**Why wave 1 is ordered this way.** The order follows dev aggregates and benchmark lineage. Micro-Bench sources come first, because the coverage review gives them the highest source probability (0.6) and they fall on light microscopy and pathology, the largest dev cell with the largest capacity gap. The near-zero dev domains come next: infectious disease (0.007 for the 0.8B), orthopedics (0.029), biology (0.040) and OB/GYN ([candidates.csv](/home/prachh/v/mmbu/data_engine/registry/candidates.csv); [Zenodo 15866298](https://zenodo.org/records/15866298); [Mendeley n2rbrb9t4f](https://data.mendeley.com/datasets/n2rbrb9t4f/1); [Wong 2022](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9052651/)).

**Why the GMAI MRI and cardiac cluster moves to wave 2.** These sources sit behind registrations and e-mails, and they cover a cell that ranks fifth on dev weights ([ATLAS](https://atlas-challenge.u-bourgogne.fr/dataset); [M&Ms DUA](https://www.ub.edu/mnms/documents/data_use_agreement.pdf); [MyoPS](https://zmiclab.github.io/zxh/0/myops20)). M&Ms-2 can reuse the relationship behind the clause-1 permission the M&Ms organizers granted on Nov 28 ([license_ledger.csv](/home/prachh/v/mmbu/docs/license_ledger.csv)).

### Open compliance items

| # | Open item | Interim rule |
|---|---|---|
| C1 | **Verify the source of the plan's hidden-set modality counts.** "MRI 1,726 of 9,303" in [MMBU_PLAN.md §2](/home/prachh/v/mmbu/MMBU_PLAN.md) equals a number in the quarantined `umap_points` text ([compliance.md §3](/home/prachh/v/mmbu/docs/compliance.md)). Check the adjacent §2 marginals in the same pass: task shares, domain counts and the "about 5 items per class" figure. | Rank and weight nothing by them |
| C2 | Does text generated by our fine-tuned 9B count as Apache-2.0 Qwen synthetic text? | Logit-level distillation only |
| C3 | Is aligning metadata outputs to the paper's published taxonomy "matching a documented output format"? | Confirm at office hours; never use dev metadata |
| C4 | Are the stock Qwen3.5 model cards Apache-2.0? | Confirm before generating replay text |
| C5 | Lineage of soup ingredients and teachers | v9.1 lineage only |
| C6 | Processor, vocabulary, overlay and soup choices | Chosen on MSV and the proxy; one dev look per decision, for checkpoint choice only |
| C7 | Any dev run beyond choosing checkpoints and datasets (for example, scoring the stock 0.8B on dev) | Needs the user's explicit OK; this plan routes such diagnostics to the proxy |
| C8 | RL rewards | Deterministic only; no LLM or embedding judge in the loop |

### Dropped work

The plan drops seven lines of work. More logit KD from the same 9B measured +0.0002, and the literature finds explicit curricula marginal. Thinking or recite-then-answer hurts perception at this size and moved our robustness matrix by only ±0.001 ([Perception-R1](https://arxiv.org/abs/2504.07954); [progress.md L316-318](/home/prachh/v/mmbu/progress.md)). ViT and depth pruning are worth only +0.1–0.3% per unit cut, and a 12-block ViT of this shape collapses after losing four blocks ([Viespoli & Nanni](https://arxiv.org/abs/2610.15005)). Aggressive pruning to 0.45B or below would need at least 95% retention at 38% or more removal. Rebalancing to hidden shares measured −1.33 and rests on the counts under review. And LLM-judge rewards are not compliant.

## Conclusion

**One mixture fit explains every failed lever.** The model is already good wherever it has seen the source and poor everywhere else, and three-quarters of dev is "everywhere else". That shifts the moonshot from adding more of what works to changing behaviour on unseen sources and marked regions, and it shifts the scarce resource from GPUs to measurement. The most valuable thing we can build this week is not a model but a 3,000-item unseen-source proxy, assembled from data we have already approved.

**Setting aside the unverified hidden counts changes the targets.** MRI drops from first to fifth, and light microscopy, optical imaging, endoscopy and mask-grounded classification become the cells to attack. The size question becomes an explicit bet on hidden coverage that the forgetting arm feeds into: if fine-tuning can be made to stop erasing base knowledge, the larger model gains most, so the choice between the 0.8B and the 2B should wait until moonshot 1 reads out. Two nearly free checks, the overlay style stress test and the resolution alignment, could each show that a large share of our losses comes from how images reach the model rather than from what the model knows.

