# Internal levers for MMBU Track 3 and Track 2: what each is worth, from the project's own records (as of 2026-12-04 03:00)

Conventions used throughout. "Points" means 0.01 on the 0-1 scale. base = 0.8·T + 0.2·C. S3 = base·M(P), where M(P) = (4.66e9/P)^0.1. S2 = base·(T − T_base). "Dev" means the public-dev aggregate scores (n = 3,147 items). They come from the local judge (Qwen3.5-35B-A3B-FP8) and are used under compliance §2(e). MSV is our own validation set: v1cu_f (7,468 in-distribution items) and MSV-OOD v1 (328 items from 8 unseen datasets). The Track-3 reference point is kd_t3_08b_v91: base 0.2992, T 0.1932, C 0.7232. At rc1's trimmed P of 729,738,304 (M 1.20371), that gives S3 = 0.3602. Numbers marked "computed" are my own arithmetic on the cited aggregate files. No per-item dev data, quarantine file or image was read.

## 1. Exact parameter breakdown of rc1_t3_08b, and what config-expressible cuts are worth

### Takeaway
rc1_t3_08b has P = 729,738,304 (M = 1.20371). The parameters split as follows: tied embedding 18.0% (127,961 × 1,024), FFN 36.2%, Gated DeltaNet 26.0%, full attention 6.0%, vision tower 13.8%. Every single config-expressible cut buys between +0.2% and +2.7% of S, and only if base holds. The break-even base losses are 0.06–0.80 points, all below the 1.5-point noise floor of a single dev comparison. The largest cut that needs no retraining is still the vocabulary: 127,961 → 5,409 rows gives +1.90% S if outputs hold.

### Cited Findings
- Provenance. rc1_t3_08b is built from kd_t3_08b_v9pre with an ASCII-margin vocabulary trim to 127,961 rows. That gives P = 729,738,304 (×1.20371). Greedy one-at-a-time output was bit-identical to the untrimmed export on all 1,600 requests — [progress.md L1904-1907](/home/prachh/v/mmbu/progress.md). The validator counts 729,738,304 total and active, split as embedding 131,032,064, language 498,113,344, vision 100,592,896. Embeddings are tied, there is no MTP, and there are 36 FP32 tensors — [rc1_validation.json `params`](/home/prachh/work/mmbu/release/rc1_validation.json).
- Caveat: rc1 itself is now non-compliant. The v9pre checkpoints and the rc1/rc1b packages trained on 554 rows of BraTS 2021 validation-cohort cases that have since been excluded, so both tracks need the v9.1 retrain — [progress.md L1958-1963](/home/prachh/v/mmbu/progress.md). The untrimmed export has P = 852,985,920 (embedding 254,279,680 = 248,320 rows) — [kd_t3_08b_v9pre export_report.json](/home/prachh/work/mmbu/ckpt/kd_t3_08b_v9pre/export/export_report.json); [sft_t3_08b_v91 export_report.json](/home/prachh/work/mmbu/ckpt/sft_t3_08b_v91/export/export_report.json) (identical census).
- Config facts — [rc1 config.json](/home/prachh/work/mmbu/release/rc1_t3_08b/config.json):
  - Decoder: hidden 1,024; 24 layers with layer_types 3× linear_attention then 1× full_attention, repeated 6 times (full_attention_interval 4); FFN intermediate 3,584 (SiLU-gated).
  - Full attention: 8 query heads, 2 KV heads, head_dim 256, attn_output_gate true.
  - GDN: 16 key heads and 16 value heads, head dims 128, conv kernel 4.
  - Other: mtp_num_hidden_layers 1, but no MTP weights are present.
  - Vision: depth 12, hidden 768, MLP 3,072, 12 heads, patch 16, spatial merge 2, out_hidden 1,024, deepstack_visual_indexes [] (none).
- Tensor shapes from the safetensors JSON header only (473 tensors; BF16 729,735,712 + F32 2,592) — [rc1 model.safetensors header](/home/prachh/work/mmbu/release/rc1_t3_08b/model.safetensors). Percentages computed:

| Component | Shape / composition | Params | % of P |
|---|---|---|---|
| Token embedding (tied LM head, counted once) | [127,961, 1,024] | 131,032,064 | 17.96% |
| FFN, 24 layers | gate/up [3,584, 1,024] + down [1,024, 3,584] = 11,010,048 per layer | 264,241,152 | 36.21% |
| Gated DeltaNet, 18 layers | in_proj_qkv [6,144, 1,024] 6,291,456; in_proj_z [2,048, 1,024] 2,097,152; in_proj_a, in_proj_b [16, 1,024] 16,384 each; conv1d [6,144, 1, 4] 24,576; dt_bias 16; A_log 16 (F32); norm 128 (F32); out_proj [1,024, 2,048] 2,097,152. Total 10,543,264 per layer | 189,778,752 | 26.01% |
| Full attention, 6 layers | q_proj [4,096, 1,024] 4,194,304 (output gate doubles q); k_proj and v_proj [512, 1,024] 524,288 each; o_proj [1,024, 2,048] 2,097,152; q_norm and k_norm 256 each. Total 7,340,544 per layer | 44,043,264 | 6.04% |
| RMSNorms | 2 × 1,024 per layer + final 1,024 | 50,176 | 0.007% |
| Per-layer totals | GDN layer 21,555,360; full-attention layer 18,352,640 | — | — |
| ViT blocks, 12 | qkv [2,304, 768] + bias; proj [768, 768] + bias; fc1 [3,072, 768] + bias; fc2 [768, 3,072] + bias; 2 LayerNorms with bias. Total 7,087,872 per block | 85,054,464 | 11.66% |
| Vision merger | LN 1,536; fc1 [3,072, 3,072] + bias; fc2 [1,024, 3,072] + bias | 12,588,544 | 1.73% |
| Patch embedding + position embedding | [768, 3, 2, 16, 16] + bias = 1,180,416; [2,304, 768] = 1,769,472 | 2,949,888 | 0.40% |
| **Total** | | **729,738,304** | 100% |

- Config-expressible cuts, measured from P = 729,738,304 at base 0.2992 (computed). The break-even column is the relative base loss at which S is unchanged, 1 − (P′/P)^0.1. "T pts" assumes C is held.

| Cut (stock Qwen3.5 config, trust_remote_code false) | ΔP | P′ | M′ | S gain if base holds | Break-even: rel. / base pts / T pts |
|---|---|---|---|---|---|
| Drop 2 GDN layers | 43.11M | 686.63M | 1.2111 | +0.61% | 0.61% / 0.18 / 0.23 |
| Drop 4 GDN layers | 86.22M | 643.52M | 1.2189 | +1.27% | 1.25% / 0.37 / 0.47 |
| Drop one whole 3:1 block (3 GDN + 1 full) | 83.02M | 646.72M | 1.2183 | +1.22% | 1.20% / 0.36 / 0.45 |
| Drop 6 GDN layers | 129.33M | 600.41M | 1.2274 | +1.97% | 1.93% / 0.58 / 0.72 |
| Drop 8 GDN layers | 172.44M | 557.30M | 1.2366 | +2.73% | 2.66% / 0.80 / 0.99 |
| Drop two whole blocks (6 GDN + 2 full) | 166.04M | 563.70M | 1.2352 | +2.62% | 2.55% / 0.76 / 0.95 |
| FFN 87.5% (intermediate 3,136) | 33.03M | 696.71M | 1.2093 | +0.46% | 0.46% / 0.14 / 0.17 |
| FFN 75% (2,688) | 66.06M | 663.68M | 1.2152 | +0.95% | 0.94% / 0.28 / 0.35 |
| FFN 50% (1,792) | 132.12M | 597.62M | 1.2280 | +2.02% | 1.98% / 0.59 / 0.74 |
| Drop 2 / 4 / 6 of 12 ViT blocks | 14.18 / 28.35 / 42.53M | 715.6 / 701.4 / 687.2M | 1.2061 / 1.2085 / 1.2110 | +0.20 / +0.40 / +0.60% | 0.20% / 0.06 / 0.07; 0.40% / 0.12 / 0.15; 0.60% / 0.18 / 0.22 |
| ViT MLP 3,072 → 1,536 | 28.33M | 701.41M | 1.2085 | +0.40% | 0.40% / 0.12 / 0.15 |
| GDN heads 16 → 12 (all 18 layers) | 47.44M | 682.29M | 1.2118 | +0.67% | 0.67% / 0.20 / 0.25 |
| GDN heads 16 → 8 | 94.89M | 634.85M | 1.2206 | +1.40% | 1.38% / 0.41 / 0.52 |
| Vocabulary 127,961 → 64k / 32k / 16k / 8k rows | 65.5 / 98.3 / 114.7 / 122.8M | 664.2 / 631.5 / 615.1 / 606.9M | 1.2151 / 1.2213 / 1.2245 / 1.2261 | +0.94 / +1.46 / +1.72 / +1.86% | 0.94–1.83% / 0.28–0.55 / 0.35–0.68 |
| Vocabulary → 5,409 rows ('none' margin) | 125.49M | 604.25M | 1.2266 | +1.90% | 1.87% / 0.56 / 0.70 |
| FFN 75% + drop 4 GDN | 152.28M | 577.46M | 1.2322 | +2.37% | 2.31% / 0.69 / 0.87 |
| FFN 75% + 'none' vocabulary | 191.55M | 538.18M | 1.2409 | +3.09% | 3.00% / 0.90 / 1.12 |
| FFN 50% + drop 8 layers (2 blocks) + 'none' vocabulary | 379.61M | 350.13M | 1.2954 | +7.62% | 7.08% / 2.12 / 2.65 |
| Halving P (any route) | — | — | ×1.0718 | +7.18% | 6.70% / 2.00 / 2.51 |

- Reference points (computed from export reports). The last column is the base each model needs to tie S3 = 0.3602.

| Model | P | M | Base needed |
|---|---|---|---|
| Untrimmed 0.8B | 852.99M | 1.1851 | 0.3039 |
| 2B untrimmed | 2,213,241,664 | 1.0773 | 0.3343 |
| 2B trimmed to 127,961 rows | 1,966.75M | 1.0901 | 0.3304 |
| Pruned 4B (6,912) | 3,973,034,496 | 1.0161 | 0.3545 |
| Pruned 4B, trimmed | 3,664.92M | 1.0243 | 0.3516 |
| 9B | 9,409,813,744 | 0.9321 | 0.3864 |

  Sources: [sft_t3_2b_v9](/home/prachh/work/mmbu/ckpt/sft_t3_2b_v9/export/export_report.json), [kd96_t3_4b_6912_v6](/home/prachh/work/mmbu/ckpt/kd96_t3_4b_6912_v6/export/export_report.json), [sft_t2_9b_v9](/home/prachh/work/mmbu/ckpt/sft_t2_9b_v9/export/export_report.json).
- Vocabulary record. The training plus MSV corpus uses only 4,820–4,832 distinct tokens. The ASCII margin keeps 127,961 rows (122,929 of them as margin) — [trim_report.json](/home/prachh/work/mmbu/release/trim/kd_t3_08b_v9pre_ascii/trim_report.json). The three margins compared:

| Margin | Rows kept | Held-out strings that tokenize differently (of 2,721) |
|---|---|---|
| 'none' | 5,409 | 299 (11.0%; 56 distinct missing tokens, e.g. " sten" ×143, " Garden" ×37, " fluor" ×32) |
| 'ascii' | 127,960 | 0 |
| 'full' | 138,960 | 0 |

  Source: [heldout_margin.json](/home/prachh/work/mmbu/release/trim_work/heldout_margin.json). The no-margin variant (×1.227) was rejected on 2026-11-26 because of that 11% — [progress.md L490-494](/home/prachh/v/mmbu/progress.md). An organizer ruling says physically removing unused vocabulary rows reduces P — [MMBU_PLAN.md §12.2 item 14](/home/prachh/v/mmbu/MMBU_PLAN.md).
- The only pruning precedent is the 4B. FFN-only prune 9,216 → 6,912 (P 4,539,265,536 → 3,973,034,496, −12.5%) using activation importance. On a 200-item MSV smoke test it scored 0.805 → 0.765 before KD; a weight-magnitude prune collapsed to 0.290 — [progress.md L224-226](/home/prachh/v/mmbu/progress.md). After KD, MSV v1-cu_f / Hard_f was 0.725 / 0.714 against 0.726 / 0.714 unpruned ("pruning + KD keeps the teacher's accuracy") — [progress.md L261-262](/home/prachh/v/mmbu/progress.md). With the 9B v5 teacher it reached 0.735 / 0.724 — [progress.md L309-311](/home/prachh/v/mmbu/progress.md).

### Inferences
- Every single cut's break-even (0.06–0.80 base points) is below the noise of one dev comparison (SD 0.78 base points; 95% threshold 1.52; section 4). A prune-then-heal arm therefore cannot be shown net-positive with one or two training runs. Resolving a 0.3-point loss at 2 SE needs roughly 25+ runs per arm. Cuts must be justified by deterministic, paired tests on the same weights, or by prior evidence.
- The vocabulary is the one lever that is cheaply testable. Same weights, greedy, paired on dev plus MSV (~10.6k items): if ~3% of items flip, the SE of the paired difference is ≈0.17 points (computed). That is enough to check the 0.56-point break-even of the 'none' margin, and the untested 16k–64k margins. All other cuts need a heal stage and inherit training noise.
- Priority by S gain per unit of risk (inference): vocabulary (no retraining; +1.5–1.9%) > FFN 75% + KD heal (4B precedent; +0.95%) > dropping GDN layers (no precedent; +1.3% for 4 layers). Cutting the ViT gains ≤0.6% while risking the vision-heavy cells. The 9B's large advantages are in light microscopy and pathology, where it has a 456M ViT against the 0.8B's 100.6M.
- Even the aggressive combination (P 350M, +7.6% S) has a break-even of only 2.1 base points (2.65 T points). That is about what the native cross-size trend predicts for halving P (about −5% base; section 2). Prune damage is usually worse than the native-size trend, so this is a gamble, not a lever with known sign.

### Gaps
- No record measures how sensitive the 0.8B is to pruning (layers, FFN, heads or ViT). The only data point is the 4B FFN prune.
- Intermediate vocabulary margins (16k–64k, BPE-rank prefixes) and the accuracy (not just tokenization) effect of the 'none' margin were never measured.
- rc1 must be rebuilt from a v9.1 checkpoint. The exact row count can shift by a few rows if the v9.1 corpus adds tokens; it was 4,820 corpus tokens plus 6 merge-closure rows for v9pre.

## 2. Base-vs-P scaling fit, the P-optimal size, and where the trend breaks

### Takeaway
A pooled within-data-version fit over the SFT runs (v7, v9pre, v9, v9.1) gives these elasticities:

| Quantity | Elasticity vs P | Residual SE | Realistic SE (with run noise) |
|---|---|---|---|
| ln(base) | 0.070 | 0.004 | ≈0.01 |
| ln(T) | 0.124 | 0.007 | — |
| ln(C) | 0.006 | — | — |

So S ∝ P^(−0.030 ± 0.01): on dev, smaller wins, but weakly (+2.1% S per halving of P). The reason is that C is size-flat and makes up 48% of the 0.8B's base, which dilutes T's elasticity (about 0.12) below 0.1. The local 0.8B → 2B slope (0.093 ± 0.03) cannot be told apart from 0.1. Read literally, the trend has no interior optimum. It most likely breaks in two places: ID-accuracy retention after pruning (unmeasured at 0.8B) and Pass-2 format/C stability.

### Cited Findings
- Fit inputs (dev, n = 3,147). Each cell gives base (T) — [dev_scores/*.json](/home/prachh/work/mmbu/logs/dev_scores/), `base_score_0.8T_0.2C` and `pass1.accuracy_strict`:

| Data version | 0.8B SFT (P 0.853B) | 2B SFT (2.213B) | 9B SFT (9.410B) |
|---|---|---|---|
| v7 | 0.2822 (0.1811) | — | 0.3366 (0.2434) |
| v8 | 0.2608 (0.1773); C broken, Pass-2 parse 0.847 | — | 0.3371 (0.2405) |
| v9pre | 0.3010 (0.1986); seed 2: 0.2904 (0.1840) | — | 0.3486 (0.2542) |
| v9 | 0.2862 (0.1773); seed 2: 0.2884 (0.1827) | 0.3138 (0.2097) | 0.3437 (0.2485) |
| v9.1 | 0.2990 (0.1932) | — | 0.3468 (0.2536) |

  KD 0.8B for comparison: v7 0.2866, v8 0.2691, v9pre 0.3006 and 0.2926, v9 0.2847, v9.1 0.2992. v6, where C = 0 for every model because of the flat Pass-2 schema, gives T only: KD 0.8B 0.1862, KD 2B 0.2065, pruned-KD 4B (3.973B) 0.2218, SFT 9B 0.2355.
- Fitted elasticities, computed with within-version demeaned OLS:

| Fit | Elasticity | Residual SE | n points (dof) |
|---|---|---|---|
| ln base, SFT runs v7/v9pre/v9/v9.1 | 0.0701 | 0.0043 | 11 (5) |
| ln T, SFT runs v7–v9.1 | 0.1239 | 0.0065 | 13 (7) |
| ln T, adding the v6 KD students | 0.1200 | 0.0059 | 17 (10) |
| ln C (local judge) | 0.0062 | 0.0028 | 11 (6) |

- Pairwise 0.8B → 9B elasticities (0.8B = mean of seeds), computed:

| Data version | Base elasticity | T elasticity |
|---|---|---|
| v7 | 0.0734 | 0.1232 |
| v8 | — | 0.1270 |
| v9pre | 0.0686 | 0.1184 |
| v9 | 0.0747 | 0.1343 |
| v9.1 | 0.0618 | 0.1133 |

- Local slopes:

| Range (data version) | Base elasticity | T elasticity |
|---|---|---|
| v9, 0.8B → 2B | 0.0925 | 0.1602 |
| v9, 2B → 9B | 0.0629 | 0.1173 |
| v6 KD students, 0.8B → 2B | — | 0.1085 |
| v6, 2B → pruned 4B | — | 0.1222 |
| v6, pruned 4B → 9B | — | 0.0695 |

  Run-noise SE of one pair's elasticity is 0.010 for 0.8B → 9B and 0.026 for 0.8B → 2B (base); 0.021 and 0.053 (T). This uses a per-run SD of 0.55 base and 0.77 T points (section 4). Binomial SE of T at n = 3,147 is 0.70 points at T = 0.19. All computed.
- MSV contrast (v9 data; [eval/*/strict/report.txt](/home/prachh/work/mmbu/eval/sft_t2_9b_v9/strict/report.txt)):

| Model | In-distribution (v1cu_f) | Unseen datasets (MSV-OOD) |
|---|---|---|
| 0.8B SFT (two seeds) | 0.6764, 0.6865 | 0.0457, 0.0244 |
| 2B | 0.7125 | 0.0854 |
| 9B | 0.7243 | 0.0976 |

  In-distribution elasticity is 0.025 overall (0.047 for 0.8B → 2B). Unseen-dataset elasticity is 0.43 overall (0.93 for 0.8B → 2B; n = 328, noisy). Computed. On v6 KD students the in-distribution values were 0.696 / 0.723 / 0.729 / 0.733 (0.8B / 2B / pruned 4B / 9B) — [progress.md L398-400](/home/prachh/v/mmbu/progress.md).
- Two-component reading of dev T, computed: T = f·ID + (1−f)·OOD.
  - Implied covered share f: 0.8B 0.217–0.252 (v7 0.223, v8 0.217, v9pre 0.252, v9 0.224); 9B 0.241–0.263 (v7 0.246, v8 0.246, v9pre 0.263, v9 0.241); 2B 0.198.
  - Of the 9B's 6.85-point dev T lead over the 0.8B (v9), about 1.0 point comes from covered items and about 4.8 from uncovered ones.
- The T3-size rule (pre-registered 2026-12-01 05:05) compared 2B dev base × 1.077 against the best 0.8B × 1.185. The 2B (v9 data) scored 0.3138: 0.3138 × 1.077 = 0.338 < 0.3010 × 1.185 = 0.357, so Track 3 stays on the 0.8B — [progress.md L1844-1847, L1861-1863](/home/prachh/v/mmbu/progress.md). The 0.3010 is the v9pre SFT seed-1 run, later called "a high draw" — [progress.md L1864-1866](/home/prachh/v/mmbu/progress.md).
- Older checks. On v6 (C = 0), "Track 3 S at alpha 0.1 is within noise across 0.8B/2B/4B on dev (0.177/0.178/0.180, SE ~0.007)" — [progress.md L506-507](/home/prachh/v/mmbu/progress.md). With MSV C ≈ 0.98, the MSV arithmetic favored the 0.8B for α > 0.037 — [progress.md L352-354](/home/prachh/v/mmbu/progress.md).
- Recipes differ by size. The 9B is Qwen/Qwen3.5-9B: 2 epochs, lr 1e-5, ZeRO-3, 3 GPUs. The 0.8B is Qwen/Qwen3.5-0.8B: 2 epochs, lr 2e-5, ZeRO-2, 1 GPU. KD is 1 epoch, lr 1e-5, forward KL, T 1, SFT_ALPHA 1.0 — [chain_v91.sh L6-12](/home/prachh/work/mmbu/scratch/agents/v91-train/chain/chain_v91.sh). The 2B used 2 epochs, 2e-5, 3 GPUs — [progress.md L1845-1846](/home/prachh/v/mmbu/progress.md).

### Inferences
- **"Smaller is better at α = 0.1" holds on dev, but at noise level, and only because of C.** e_base = (0.8T/base)·e_T + (0.2C/base)·e_C = 0.517 × 0.124 + 0.483 × 0.006 ≈ 0.067, consistent with the fit. If Pass-2 credit were not size-flat, the 0.8B would lose its edge.
- **The T3-size check compared different data versions.** Same data (v9 vs v9), both trimmed: 0.8B 0.2873 × 1.2037 = 0.3458 against 2B 0.3138 × 1.0901 = 0.3421. The 0.8B leads by 1.1%, not the 5.6% the rule's numbers suggest. That is inside one run-SD of S (about 0.66 S points, 1.8%), and the 2B was trained once.
- **Coverage gains should favor the small model.** Covered (in-distribution) accuracy is almost size-independent (elasticity about 0.025). Most of the size advantage lives on uncovered items. With a common-f mixture model, more coverage pushes the T elasticity down.
- **Lower hidden coverage than dev's would favor the 2B.** The same mixture model (2B and 0.8B both trimmed) gives S_2B/S_0.8B = 1.100 at f = 0.05, 1.074 at f = 0.10 and 1.030 at f = 0.224, with the crossover at f ≈ 0.36. The model over-predicts the 2B's dev T by 1.6 points (0.226 vs 0.2097), so it only indicates direction. The 2B's MSV-OOD advantage (8.5% vs 3.5%) rests on 328 items from 8 datasets and single runs.
- **P-optimal size if the trend held below 0.73B: there is none (as small as possible).** S grows about 2.1% per halving of P, with base falling about 5% per halving.
- **Where the trend most likely breaks:**
  1. Below 0.8B every reduction is a prune of pretrained weights, not a natively trained size. Retention of in-distribution accuracy after heal is the key unknown (the 4B prune kept it at −12.5% P).
  2. C carries 48% of base and is format-fragile at 0.8B. Pass-2 failures varied from 0% to 15% across near-identical v8 runs (section 4). A further-shrunk model risks C collapse, which costs about 0.7 base points per 5% of failed items.
  3. The vision tower (100.6M) does not shrink with decoder cuts.
  4. A cut loses S once T falls faster than an elasticity of 0.19 (where e_base reaches 0.1 with C held). The local 0.8B → 2B T slope is already 0.16.

### Gaps
- No 2B replicate, no 2B on v9.1, no 4B on any C-valid data version, and no stock-0.8B dev run (only stock 9B).
- Recipe differences (learning rate, GPU count and effective batch) confound the cross-size slope. It is the slope "as practiced", not a clean scaling law.
- MSV v1cu_f / MSV-OOD for the v9.1 runs are not yet in the records.

## 3. Gap sizing by task, modality and domain on the hidden-set marginals, and the C (metadata) lever

### Takeaway
On the hidden-set marginals, matching the 9B in every cell is worth only +5.2 T points by modality, or +6.25 T points by task (≈+4–5 base, ≈+5–6 S). Reaching MSV level, the coverage ceiling, is worth ≈+50 T points.

- Largest coverage-ceiling cells: MRI (+10.6 T; the 9B is no better than the 0.8B there), light microscopy (+10.0), endoscopy (+9.6), optical (+8.4) and ungrounded classification (+35.0 by task).
- The C lever is size-flat and policy-bound:
  - C 0.72 → 0.80 is worth +1.54 base / +1.85 S; → 0.85 is +2.54 base / +3.05 S.
  - Medical domain (judge credit 0.445) is the biggest single field: → 0.80 is +1.41 base / +1.70 S.
  - The gap between the strict matcher and the local judge alone spans 3.5 base points.

### Cited Findings
- Hidden-set marginals — [MMBU_PLAN.md §2 L21-25](/home/prachh/v/mmbu/MMBU_PLAN.md):
  - Tasks: ungrounded classification 68.4%, mask-grounded 15.2%, box-grounded 8.7%, detection 7.7% (no counting).
  - Modalities: light microscopy 1,776, MRI 1,726 (frontier best 0.136), endoscopy 1,656, optical 1,645, X-ray 1,226, CT 562, fluorescence 382, US 202. These sum to 9,175 of 9,303; I assigned the remaining 128 to "other".
  - Domains: oncology 2,006 (frontier 0.153), surgery 1,343.
  - Sampling: about 5 items per class and about 23 per source dataset.
- Dev-vs-hidden mix, computed from `pass1.by_task` / `by_modality` in [kd_t3_08b_v91.json](/home/prachh/work/mmbu/logs/dev_scores/kd_t3_08b_v91.json):

| Cell | Dev share | Hidden share |
|---|---|---|
| Ungrounded classification | 56.0% | 68.4% |
| Mask-grounded | 24.6% | 15.2% |
| Box-grounded | 10.9% | 8.7% |
| Detection | 7.5% | 7.7% |
| MRI | 8.3% | 18.6% |
| CT | 2.9% | 6.0% |
| Optical | 22.4% | 17.7% |

- Reweighted T estimates, computed from the same files plus [sft_t2_9b_v91.json](/home/prachh/work/mmbu/logs/dev_scores/sft_t2_9b_v91.json) and [stock_qwen3.5_9b.json](/home/prachh/work/mmbu/logs/dev_scores/stock_qwen3.5_9b.json):

| Model | Raw dev T | Modality-reweighted | Task-reweighted |
|---|---|---|---|
| 0.8B v9.1 | 0.1932 | 0.1787 (−1.45) | 0.2037 (+1.05) |
| 9B v9.1 | 0.2536 | 0.2307 | 0.2663 |
| Stock 9B | 0.1335 | 0.1230 | — |

- MSV-level (in-distribution) per cell for the 0.8B comes from kd97_t3_08b_v7, the latest 0.8B with a per-cell MSV breakdown — [kd97 devsize/report.json `orig`](/home/prachh/work/mmbu/eval/kd97_t3_08b_v7/devsize/report.json):
  - Modality: light microscopy 0.778, MRI 0.635, endoscopy 0.729, optical 0.697, X-ray 0.590, CT 0.769, fluorescence 0.661, US 0.677.
  - Task: classification 0.7211, from detection 0.7273, from segmentation 0.6777, detection 0.6138.
- **Modality cells** (0.8B = mean of v9.1 SFT and KD). (a) is the gain if the 0.8B matched the 9B; (b) is the gain if it reached MSV level; both in hidden-set points, T / base / S. Computed:

| Modality (hidden share) | Dev n | 0.8B | 9B | Stock 9B | (a) T / base / S | (b) T / base / S |
|---|---|---|---|---|---|---|
| Light microscopy (19.1%) | 630 | 0.255 | 0.349 | 0.181 | +1.80 / +1.44 / +1.74 (SE 0.49) | +9.98 / +7.98 / +9.61 |
| MRI (18.6%) | 261 | 0.065 | 0.061 | 0.031 | −0.07 / −0.06 / −0.07 (SE 0.40) | **+10.58 / +8.46 / +10.19** |
| Endoscopy (17.8%) | 577 | 0.188 | 0.213 | 0.133 | +0.45 / +0.36 / +0.43 | +9.62 / +7.70 / +9.27 |
| Optical (17.7%) | 705 | 0.222 | 0.251 | 0.165 | +0.51 / +0.41 / +0.50 | +8.40 / +6.72 / +8.09 |
| X-ray (13.2%) | 504 | 0.248 | 0.331 | 0.085 | +1.10 / +0.88 / +1.06 | +4.51 / +3.60 / +4.34 |
| CT, incl. 8 CT/X-ray (6.0%) | 91 | 0.121 | 0.231 | 0.121 | +0.66 / +0.53 / +0.64 | +3.91 / +3.13 / +3.77 |
| Fluorescence (4.1%) | 171 | 0.024 | 0.094 | **0.187** | +0.29 / +0.23 / +0.28 | +2.62 / +2.09 / +2.52 |
| Ultrasound (2.2%) | 104 | 0.120 | 0.154 | 0.144 | +0.07 / +0.06 / +0.07 | +1.21 / +0.97 / +1.16 |
| Other: EM, clinical photo, digital pathology (1.4%) | 104 | 0.125 | 0.404 | 0.038 | +0.38 / +0.31 / +0.37 | n/a |
| **Sum** | | | | | **+5.2 T / +4.2 base / +5.0 S** | **+50.8 T / +40.7 base / +48.9 S** |

- **Task cells**, computed:

| Task (hidden share) | Dev n | 0.8B | 9B | Stock 9B | (a) T / base / S | (b) T / base / S |
|---|---|---|---|---|---|---|
| Ungrounded classification (68.4%) | 1,761 | 0.2095 | 0.2748 | 0.144 | **+4.46 / +3.57 / +4.30** (SE 0.98) | **+34.99 / +27.99 / +33.69** |
| Mask-grounded (15.2%) | 774 | 0.129 | 0.163 | 0.145 | +0.52 / +0.42 / +0.50 | +8.35 / +6.68 / +8.04 |
| Box-grounded (8.7%) | 344 | 0.180 | 0.291 | 0.157 | +0.96 / +0.77 / +0.93 | +4.76 / +3.81 / +4.58 |
| Detection (7.7%) | 237 | 0.327 | 0.367 | **0.000** | +0.31 / +0.25 / +0.30 | +2.21 / +1.77 / +2.13 |
| Counting (0%) | 31 | 0.000 | 0.032 | 0.032 | 0 | 0 |

- **Domain cells**, v9.1 (0.8B mean / 9B / stock 9B), ranked by the dev-share-weighted 9B gap in T points. Hidden shares are known only for oncology (21.6%) and surgery (14.4%). Computed from `pass1.by_domain` with near-duplicate labels merged.

| Domain (dev n) | 0.8B | 9B | Stock 9B | 9B gap, dev-weighted T | Hidden-weighted T / base / S |
|---|---|---|---|---|---|
| Pathology (391) | 0.302 | 0.445 | 0.205 | +1.78 | — |
| Pulmonology (445) | 0.284 | 0.366 | 0.092 | +1.16 | — |
| Biology (226) | 0.040 | 0.146 | 0.155 | +0.76 | — |
| Surgery (507) | 0.100 | 0.134 | 0.108 | +0.56 | +0.50 / +0.40 / +0.48 |
| Ophthalmology (532) | 0.174 | 0.205 | 0.158 | +0.52 | — |
| Oncology (211) | 0.114 | 0.190 | 0.104 | +0.51 | **+1.64 / +1.31 / +1.57** |
| Infectious disease (68) | 0.007 | 0.191 | 0.294 | +0.40 | — |
| Orthopedics (174) | 0.029 | 0.092 | 0.035 | +0.35 | — |
| Hematology (130) | 0.131 | 0.215 | 0.115 | +0.35 | — |
| Radiology (238) | 0.050 | 0.088 | 0.063 | +0.29 | — |

- Near-zero dev domains for the 0.8B (<7%): infectious disease, nephrology, orthopedics, ENT, rheumatology, biology, radiology, and obstetrics/gynecology. Together they are 878 items (27.9% of dev) at 3.5% mean accuracy, against 25.5% on the rest. Lifting them to 25.5% would add about +6.1 T points on dev weights (computed).
- **C lever.** C is computed per item as the mean field credit; missing judge verdicts count 0 — [dev_score.py L340-394](/home/prachh/v/mmbu/eval/harness_replica/sanity/dev_score.py). Per-field credit for kd v91 comes from `pass2.judge.per_field_strict` and `pass2.per_field_credit` in [kd_t3_08b_v91.json](/home/prachh/work/mmbu/logs/dev_scores/kd_t3_08b_v91.json). The 9B judge values come from [sft_t2_9b_v91.json](/home/prachh/work/mmbu/logs/dev_scores/sft_t2_9b_v91.json).
  - Field weights are approximate (each field's effective share of C, independence approximation, computed). The approximation reproduces C = 0.7227 vs the reported 0.7232, and matcher C 0.5474 vs 0.5469.
  - Per field (gain columns are base / S points):

| Field (n requested) | Judge | Matcher | 9B judge | Weight in C | → 0.80 | → 0.90 |
|---|---|---|---|---|---|---|
| Medical domain (3,147) | **0.445** | 0.622 | 0.438 | 0.199 | **+1.41 / +1.70** | +1.81 / +2.17 |
| Body part (2,838) | 0.602 | 0.588 | 0.599 | 0.175 | +0.69 / +0.83 | +1.04 / +1.25 |
| Stain (572) | 0.441 | 0.206 | 0.428 | 0.031 | +0.22 / +0.27 | +0.28 / +0.34 |
| Submodality (3,147) | 0.780 | 0.779 | 0.776 | 0.199 | +0.08 / +0.10 | +0.48 / +0.57 |
| Specimen (3,147) | 0.875 | **0.061** | 0.871 | 0.199 | 0 | +0.10 / +0.12 |
| Modality (3,147) | 0.941 | 0.745 | 0.942 | 0.199 | 0 | 0 |

  - Whole-C targets: C → 0.80 gives +1.54 base / +1.85 S (equivalent to +1.92 T points); → 0.85 gives +2.54 / +3.05 (+3.17 T); → 0.90 gives +3.54 / +4.26.
  - Judge-policy band: with strict-matcher C (0.5469), base = 0.2639 and S = 0.3177; with local-judge C (0.7232), base = 0.2992 and S = 0.3602.
  - kd v91 has 72 missing verdicts out of about 16,000 field instances. Older runs had up to 568–569 (kd98, sft_t2_9b_v9pre), which understates C by up to ≈0.026 there (computed).
- C history: v6 C = 0 (flat Pass-2 JSON). v7 0.686–0.709. v8 0.8B 0.58–0.59 (Pass-2 parse 0.82–0.85). From v9pre on, 0.71–0.73 with parse 1.000 — [progress.md L579-583, L1023-1033, L1705-1708](/home/prachh/v/mmbu/progress.md). The official metadata judge's policy is unknown (LLM "decision model") — [MMBU_PLAN.md §12.2 items 27-28](/home/prachh/v/mmbu/MMBU_PLAN.md).
- Image size. The dev image-size statistic has median 512 px and 25th percentile 299 px; all training and MSV images are 512 px. Every checkpoint loses 8.0–8.7 MSV points at 299 px and 14.7–15.4 at 224 px; CT loses 12–18 — [progress.md L963-966, L1038-1041](/home/prachh/v/mmbu/progress.md). The shipped processor is the Qwen3.5 instruct sibling's, byte-identical (min 65,536 px) — [progress.md L379](/home/prachh/v/mmbu/progress.md).

### Inferences
- **Coverage exchange rate (0.8B, two-component model).** Moving 1% of hidden items (93 items, about 4 source datasets at about 23 items each) from uncovered to covered with exact labels adds about +0.65 T / +0.52 base / +0.62 S points. One label-exact hidden source dataset is worth about +0.15 S points, so a 1-point S gain needs about 6–7 such datasets.
- **MRI is the single biggest cell and a pure coverage/label problem.** The 9B (0.061) is no better than the 0.8B (0.065) on dev MRI, so capacity does not help there; MRI's in-distribution level is 0.635. Even reaching the frontier's hidden-MRI 0.136 would add only about +1.3 T points.
- **The capacity gap is concentrated.** Classification carries 4.46 of the 6.25 task-weighted T points; light microscopy, X-ray and pathology carry most of the modality and domain gap.
- **Fine-tuning appears to have erased base knowledge in some cells.** The stock 9B beats both fine-tuned models on fluorescence (0.187), infectious disease (0.294), rheumatology and nephrology. Since the stock 0.8B was never scored on dev, this cannot be sized for the 0.8B.
- **C is a convention/policy lever, not a capacity lever** (the 0.8B and the 9B are identical per field). Medical domain at 0.445 is the largest single fixable-looking field. The matcher (0.62) and the judge (0.445) disagree on it, and on specimen (0.06 vs 0.875), so the true official credit is uncertain by ±0.1–0.2 per field.

### Gaps
- Joint task × modality hidden marginals are unknown. The modality and task reweightings point in opposite directions (−1.45 vs +1.05 T).
- Hidden domain shares are known only for oncology and surgery. There are no MSV per-domain aggregates, so (b) cannot be computed by domain.
- No per-cell MSV breakdown exists for v9.1 or the 9B, so (b) uses kd97 (v7).
- Untested lever: raising the processor's min_pixels so that small (≤299 px) images are upscaled at inference. No record of this was found. It must be tuned on MSV only, never on dev.

## 4. What has been tried, what it measured (with dates), and the noise floor for a single comparison

### Takeaway
Since the Pass-2 schema fix (v7), the 0.8B's dev base has been stuck at 0.28–0.30. Five data versions (+154 datasets, +254k rows from v7 to v9.1) moved 0.8B dev T within ±1 point. KD, GRPO, WiSE-FT, mixture rebalancing and multi-scale storage each measured at or below noise on the decisive metric. The noise floor of a single dev comparison is 0.78 base points (SD), so 1.5 base points (2.1 T points) is needed for 95% confidence. The pre-registered 1.0-point bars therefore carry a 7–10% false-pass rate.

### Cited Findings
- **GRPO (2B only; never 0.8B or dev).**
  - 2026-10-18 pilot: MSV v1-cu +0.006, Hard +0.009, significant. GRPO v2 (600 steps, full pool incl. metadata): +0.002 / +0.004, n.s. — [progress.md L191, L202-203](/home/prachh/v/mmbu/progress.md).
  - 2026-10-24, on 2B v4: 0.717 / 0.703 / 0.633 vs 0.713 / 0.700 / 0.630 — [L259-260](/home/prachh/v/mmbu/progress.md).
  - On 2B v5: +0.0025 / +0.0018 / +0.004, n.s.; 55% of rollouts were 8/8 — [L276](/home/prachh/v/mmbu/progress.md).
- **WiSE-FT (2026-11-01).**
  - 2B, MSV-OOD / v1-cu_f: stock 0.076 / 0.122; α 0.3: 0.101 / 0.519; α 0.5: 0.052 / 0.661; α 0.7: 0.061 / 0.703; KD: 0.049 / 0.723.
  - 0.8B α 0.5: OOD 0.055 (KD 0.034), ID 0.629 (KD 0.696).
  - Not adopted — [progress.md L421-426](/home/prachh/v/mmbu/progress.md).
- **KD lineage.**

| Date | Variant | Measured | Source |
|---|---|---|---|
| 2026-10-31 | v5 teacher on v6 data | −23 to −27 MSV points on datasets new in v6; the teacher must be trained on the same data | [L345-347](/home/prachh/v/mmbu/progress.md) |
| 2026-11-01 | kd96 (9B v6 teacher) | 0.8B MSV 0.696 vs SFT 0.690 | [L398-400](/home/prachh/v/mmbu/progress.md) |
| 2026-11-27 | kd97 (v7) | Dev 0.2866 vs SFT 0.2822, "+0.44, inside noise"; MSV 0.6896 vs 0.6851 | [L726-728](/home/prachh/v/mmbu/progress.md) |
| 2026-11-28 | kd98 (v8) | Dev 0.2691 (T 0.1916; Pass-2 parse 0.823); MSV 69.24 vs 68.45 | [L1304-1307](/home/prachh/v/mmbu/progress.md) |
| 2026-11-28 | Format polish on kd98 | MSV meta failures 0% (was 11.45%); v1cu_f 68.57; dev 0.2939 (T 0.1900) | [L1471-1476](/home/prachh/v/mmbu/progress.md); [polish dev JSON](/home/prachh/work/mmbu/logs/dev_scores/polish_t3_08b_kd98.json) |
| 2026-11-30 to 12-01 | kd v9pre / v9 / pre_v9t | Dev 0.3006 / 0.2847 / 0.2960 | [L1823-1826](/home/prachh/v/mmbu/progress.md) |
| 2026-12-01 | KD replicate X5 | 0.2926 (MSV 0.6966) | [session-handoff.md L51](/home/prachh/v/mmbu/session-handoff.md) |
| 2026-12-04 | kd_t3_08b_v91 | Dev 0.2992 vs SFT 0.2990 (**+0.0002**; T identical 0.1932) | [kd_t3_08b_v91.json](/home/prachh/work/mmbu/logs/dev_scores/kd_t3_08b_v91.json); [sft_t3_08b_v91.json](/home/prachh/work/mmbu/logs/dev_scores/sft_t3_08b_v91.json) |

  - KD minus SFT on dev base, computed: v7 +0.44, v9pre (two-run means) +0.09, v9 −0.26, v9.1 +0.02. The mean is about +0.1 base points.
  - KD minus SFT on MSV v1cu_f, computed: v7 +0.45; v8 +0.79; v9pre means +1.10 (0.6919 vs 0.6810); v9 +1.26 (kd 0.6940 vs the two-seed SFT mean 0.6815). Values from [eval/*/strict/report.txt](/home/prachh/work/mmbu/eval/kd_t3_08b_v9/strict/report.txt).
  - KD from stock 2B weights failed: "never learned to stop after detection answers". Students must start from SFT weights — [L312-314](/home/prachh/v/mmbu/progress.md).
- **Pruning + KD of the 4B (2026-10-19 to 11-01).** See section 1. MSV with the 9B v6 teacher: 0.729 / 0.715 / 0.650, against 0.8B KD 0.696 and 2B KD 0.723 — [L398-400](/home/prachh/v/mmbu/progress.md). On dev (v6, C = 0): T 0.2218 — [kd96_t3_4b_6912_v6.json](/home/prachh/work/mmbu/logs/dev_scores/kd96_t3_4b_6912_v6.json).
- **Size line and detection geometry.**
  - 2026-11-01: unpadded inputs cost 3.0–3.3 detection points (significant); a zero-shot size line recovers nothing — [L387-392](/home/prachh/v/mmbu/progress.md).
  - 2026-11-26 (v7): size line +0.58 [−0.47, +1.67] on 1,551 detection items. The gate was not met, so trust_remote_code is No — [L586-590](/home/prachh/v/mmbu/progress.md); [step1_form_draft.md](/home/prachh/v/mmbu/docs/step1_form_draft.md).
- **Robustness matrix (2026-10-25; 2B v5 SFT and GRPO, MSV Hard_f).** Parse ≥ 0.9997 and zero truncation in every variant. No system prompt +0.001; thinking on 0.000; 1,024-token cap −0.001; rationale-first JSON −0.001; answer-first JSON −0.006 (SFT) and −0.008 to −0.010 (GRPO, significant) — [L316-318](/home/prachh/v/mmbu/progress.md).
- **Other data-side arms.**
  - Rotation dose (2026-11-27). E(0.3) = 0.5942 / 0.6324 / 0.6373 / 0.6282 for dose 0 / 0.15 / 0.3 / 0.5. Augmentation costs no canonical accuracy; kept 0.3 — [L913-926](/home/prachh/v/mmbu/progress.md).
  - exp_ms (multi-scale storage): +1.0 [−0.1, +2.1] at 299 px against a required +3.0; +3.0 at 224 px; X-ray +4.4 / +6.2. Not adopted.
  - exp_mix (rebalancing to hidden shares): share-weighted MSV −1.33, CT −5.38. Not adopted — [L1291-1301](/home/prachh/v/mmbu/progress.md).
  - MSV-OOD (2026-11-01): fine-tuned models score 2.7–4.9% on unseen datasets, against 7.6% for stock 2B instruct and 4.9% for stock 0.8B — [L401-405](/home/prachh/v/mmbu/progress.md).
- **Data versions** — [L341](/home/prachh/v/mmbu/progress.md), [L530](/home/prachh/v/mmbu/progress.md), [L929](/home/prachh/v/mmbu/progress.md), [chain logs](/home/prachh/work/mmbu/logs/chain_v9.log), [L2004](/home/prachh/v/mmbu/progress.md). Dev values from the JSONs.

| Version | Datasets | Rows | 0.8B SFT dev T | 9B dev T |
|---|---|---|---|---|
| v6 | 206 | — | 0.1862 (KD; C = 0) | 0.2355 |
| v7 | 252 | 581,891 | 0.1811 | 0.2434 |
| v8 | 298 | 662,732 | 0.1773 | 0.2405 |
| v9pre | — | 690,055 | 0.1913 (mean) | 0.2542 |
| v9 | — | 761,471 | 0.1800 (mean) | 0.2485 |
| v9.1 | 406 | 836,312 | 0.1932 | 0.2536 |

  A side-agent note on 2026-11-27 already flagged dev T as flat — [L747-766](/home/prachh/v/mmbu/progress.md).
- **Seed replicates.**
  - sft v9 0.2862 / 0.2884; sft v9pre 0.3010 / 0.2904, spread 1.06 points "GPU nondeterminism alone" because data_seed is 42 in every SFT run; kd v9pre 0.3006 / 0.2926 — [L1864-1866, L1898-1899](/home/prachh/v/mmbu/progress.md).
  - MSV run-to-run noise: SD about 0.5 points per run and about 0.7 per difference; rotation-probe SD 0.7 per run and 1.0 per difference — [L1117-1119](/home/prachh/v/mmbu/progress.md).
- **Rule T3-data bars** for a v9.1 0.8B: SFT dev > 0.3057 with MSV ≥ 0.6709; KD dev > 0.3066 with MSV ≥ 0.6819 — [session-handoff.md L51](/home/prachh/v/mmbu/session-handoff.md). v9.1 results: SFT 0.2990 and KD 0.2992, so **both miss the dev bars** (by −0.67 and −0.74). The v9pre models are excluded on compliance grounds, so this goes to the user — [session-handoff.md L31-32](/home/prachh/v/mmbu/session-handoff.md); [progress.md L1962](/home/prachh/v/mmbu/progress.md).

### Inferences
- **Noise floor**, computed from the three replicate pairs:

| Metric | Per-run SD | SD of one A − B difference | 95% two-sided threshold |
|---|---|---|---|
| Base | 0.55 | 0.78 | 1.52 |
| T | 0.77 | 1.09 | 2.14 |

  The SFT pairs saw identical batches, so true seed variance is probably larger. A single dev comparison needs more than about 1.5 base points to be trusted.
- A 1.0-point bar against a two-run mean passes a null change with probability ≈7% (SD of single minus mean = 0.67). Against one run it is ≈10%.
- Picking the best of two near-identical runs on dev inflates dev by about 0.3 points. That gain does not transfer: v9pre 0.3010 was "a high draw".
- v9.1 relative to the earlier versions: +0.33 over the v9pre SFT mean (n.s.) and +1.17 over the v9 SFT mean (borderline, one run). KD from the 9B is worth about 0 on dev base: about +1 point on in-distribution MSV and nothing on the dev distribution.
- Where the big base jumps came from: formatting and metadata, not coverage or training tricks. The v6 → v7 Pass-2 schema fix was worth +13.3 base points (0.149 → 0.2822). The v8 → v9pre metadata generator fix was worth +3.5 to +4.0 points (0.2608 → 0.2957 two-seed mean, or 0.3010 for seed 1; Pass-2 parse 0.847 → 1.000).

### Gaps
- No MSV scores for v9.1 yet. No GRPO at 0.8B and no dev-scored GRPO. No true-seed (data-order) replicate for SFT. No replicate of the 2B. No ablation of the v7 changes (the −2.4 canonical CT/MRI cost at 0.8B came from "other v7 changes" — [L913-926](/home/prachh/v/mmbu/progress.md)).

## 5. Compute and calendar budget

### Takeaway
On the four shared GPUs (0, 1, 2, 7), a full-data 0.8B SFT costs about 7.5 GPU-h plus a 13-minute evaluation, KD about 9.4 GPU-h, and a 9B SFT about 33 GPU-h. After reserving the final chain and packaging, there are about 800 GPU-h for experiments to a Dec 15 freeze and about 1,670 GPU-h to Dec 24. That is about 100 vs about 215 single-GPU 0.8B SFT runs, or about 50 vs about 105 two-replicate arms. Data building, user approvals and assistant usage limits, not GPUs, have been the binding constraint.

### Cited Findings
- Stage wall-clock from the chain driver logs, computed:

| Stage | v7 (581,891 rows) | v8 (662,732) | v9pre (690,055) | v9 (761,471) | v9.1 (836,312) |
|---|---|---|---|---|---|
| 0.8B SFT, 2 epochs, 1 GPU | 5.22 h | 5.85 h | 6.35 h (seed 2: 6.14) | 6.86 h (seed 2: 6.66) | 7.44 h |
| 9B SFT, 3 GPUs | 7.66 h | 9.02 h | 9.31 h | 9.95 h | 10.97 h (32.9 GPU-h) |
| KD 0.8B ← 9B, 1 epoch, 1 GPU | 6.67 h | 7.42 h | 7.74 h (X5: 7.66) | 8.41 h (pre_v9t: 8.42) | 9.44 h |
| Official eval (dev + MSV), 0.8B | 13.4 min | 12.8 min | 13.2 min | 13.4 min | dev only, ~6 min |
| Official eval, 9B | 17.8 min | 17.6 min | 17.3 min | 17.4 min | — |

  Sources: [chain_v7.log](/home/prachh/work/mmbu/logs/chain_v7.log), [chain_v8.log](/home/prachh/work/mmbu/logs/chain_v8.log), [chain_v9pre.log](/home/prachh/work/mmbu/logs/chain_v9pre.log), [chain_v9.log](/home/prachh/work/mmbu/logs/chain_v9.log), [chain_extra.log](/home/prachh/work/mmbu/logs/chain_extra.log), [chain_v91.log](/home/prachh/work/mmbu/logs/chain_v91.log).
  - 2B SFT on v9 (3 GPUs): 3.79 h; eval 13.5 min — [chain_extra.log X4](/home/prachh/work/mmbu/logs/chain_extra.log).
  - Dev inference alone takes about 100 s for the 0.8B (load 49 s, Pass 1 22.5 s, Pass 2 28 s) and about 200 s for the 9B — `timing_s` in the [v9.1 dev JSONs](/home/prachh/work/mmbu/logs/dev_scores/kd_t3_08b_v91.json).
- Scaling with data: 0.8B SFT ≈ 8.9 h per million rows (2 epochs); KD ≈ 11.3 h per million rows; 9B SFT ≈ 13.1 h wall (39 GPU-h) per million rows (computed from v9.1).
- The v9.1 chain finished at 02:23 on Dec 4 — [chain_v91.log](/home/prachh/work/mmbu/logs/chain_v91.log). Packaging the rc1 build plus offline vLLM dry runs took about 1 h per track. The 9B needs 77–78 GiB peak at vLLM 0.30 defaults — [progress.md L1904-1914](/home/prachh/v/mmbu/progress.md). The plan keeps Dec 15–29 for the private-to-public HF upload with a ≥48 h buffer (user action) — [MMBU_PLAN.md §12.6](/home/prachh/v/mmbu/MMBU_PLAN.md).
- Past idle GPU time while waiting on data: "GPUs 1, 2, 7 idle until the final data" — [progress.md L2090-2091](/home/prachh/v/mmbu/progress.md). "GPUs 0, 1, 2, 7 free" — [L1867-1868](/home/prachh/v/mmbu/progress.md). The v9.1 data round took from Dec 2 about 07:20 to Dec 3 01:27 — [L1986-1989, L2004](/home/prachh/v/mmbu/progress.md).

### Inferences
- **Reserved final chain.** It needs about 45–53 GPU-h: 9B SFT about 34 GPU-h, 0.8B SFT about 8, optional KD about 10, evaluations about 1. Add about 8 GPU-h for one confirmatory 0.8B replicate and 3–4 GPU-h for packaging dry runs.
  - Critical path is about 22 h with KD, or about 12 h without it (9B and 0.8B SFT run in parallel).
  - Since KD adds +0.0002, dropping it shortens the 0.8B path by about 9.4 h and decouples it from the 9B.
- **Latest start for the final chain:** about Dec 12 12:00 for a Dec 15 freeze, or Dec 21 12:00 for Dec 24. Each leaves about 2 days for packaging, validation and fixes.
- **Experiment window from Dec 4 03:00:**
  - To Dec 12 12:00: 201 h × 4 GPUs ≈ 804 GPU-h. That is about 103 0.8B SFT runs (7.75 GPU-h each), about 46 SFT+KD runs (17.5 GPU-h), or about 51 two-replicate (about 34 three-replicate) SFT arms.
  - To Dec 21 12:00: 417 h × 4 ≈ 1,668 GPU-h. That is about 215 SFT runs, about 95 SFT+KD runs, or about 107 two-replicate arms.
  - Each 9B Track-2 experiment costs about 34 GPU-h, the same as about 4.4 0.8B runs.
- **Throughput rule of thumb:** about 12 single-GPU 0.8B SFT runs per day on 4 GPUs. Shorter arms (subset or 1-epoch continuation from the v9.1 SFT) would multiply this, but no such format has been timed in the records.

### Gaps
- No record of two 0.8B runs sharing one H100, of 1-epoch or subset arm timing, or of continued-SFT arms.
- GPUs 3–6 belong to the user's jobs; whether they could be lent for Dec 3–8 is an open user action — [session-handoff.md L37-38](/home/prachh/v/mmbu/session-handoff.md).

## 6. Track 2: sensitivity of S2 = base·(T − T_base), and what T_base depends on

### Takeaway
With the v9.1 9B (base 0.3468, T 0.2536) and the stock 9B's dev T_base of 0.1335, S2 = 0.0417. Each +0.01 of T adds 10.6% to S2, and each +0.01 of T_base removes 8.3%. T_base is mostly a thinking-mode and truncation artefact: the stock 9B truncated 1,264 of 3,147 Pass-1 answers at 4,096 tokens. Measured with symmetric non-thinking packaging, T_base would plausibly rise by about 1.4×, cutting S2 by about 30–47%.

### Cited Findings
- v9.1 9B: base 0.3468, T 0.2536, C 0.7196, Pass-1 parse 0.9997, no truncation — [sft_t2_9b_v91.json](/home/prachh/work/mmbu/logs/dev_scores/sft_t2_9b_v91.json).
- Stock Qwen3.5-9B (shipped thinking default) — [stock_qwen3.5_9b.json](/home/prachh/work/mmbu/logs/dev_scores/stock_qwen3.5_9b.json):
  - T 0.1335, Pass-1 parse 0.598, 1,264 truncated; think blocks: 1,933 closed, 1,214 unclosed.
  - Detection 0/237; C 0.362; Pass-1 time 1,174 s against 63 s for our 9B.
- The 9B history on dev (base / T) — [dev_scores](/home/prachh/work/mmbu/logs/dev_scores/):

| Version | Base | T |
|---|---|---|
| v7 | 0.3366 | 0.2434 |
| v8 | 0.3371 | 0.2405 |
| v9pre | 0.3486 | 0.2542 |
| v9 | 0.3437 | 0.2485 |
| v9.1 | 0.3468 | 0.2536 |

- T_base on MSV v1-cu (old protocol) for the 9B instruct — [tbase_9b_instruct/v1cu/score.json](/home/prachh/work/mmbu/eval/tbase_9b_instruct/v1cu/score.json); [tbase_9b_instruct_stock/v1cu/score.json](/home/prachh/work/mmbu/eval/tbase_9b_instruct_stock/v1cu/score.json):
  - Our packaging: 851/7,539 = 0.113, truncation 0.7%.
  - Stock default: 609/7,539 = 0.081, truncation 64.3%.
  - Ratio about 1.40 (computed). On 2026-10-31 this was described as "thinking default, ~64% truncated at 2,048" — [progress.md L348-350](/home/prachh/v/mmbu/progress.md).
- Rules: "Teams may use their own processor for base evaluation" (organizer ruling). The plan is to ask organizers to run Acc_base with our processor/template symmetrically — [MMBU_PLAN.md §12.2 item 11](/home/prachh/v/mmbu/MMBU_PLAN.md). max_new_tokens 4,096 includes thinking; think blocks are stripped; the last JSON object is scored, with no raw fallback — [MMBU_PLAN.md §12.2 items 20, 33-34](/home/prachh/v/mmbu/MMBU_PLAN.md).
- Sensitivities, computed at the v9.1 point:
  - ∂S2/∂T = 0.8(T − T_base) + base = 0.443: +0.01 T gives +0.0044 (+10.6%).
  - ∂S2/∂T_base = −base = −0.347: +0.01 gives −8.3%.
  - ∂S2/∂C = 0.2(T − T_base) = 0.024: +0.01 C gives +0.6%.
  - Alternative T_base values: 0.15 gives S2 0.0359 (−14%); 0.17 gives 0.0290 (−30%); 0.19 gives 0.0221 (−47%).
  - S2 by data version (T_base fixed at 0.1335): v7 0.0370, v8 0.0361, v9pre 0.0421, v9 0.0395, v9.1 0.0417.

### Inferences
- **T_base depends on four things:**
  1. Whether the organizers run the stock instruct model with its shipped thinking default, or with our or a non-thinking template.
  2. The 4,096-token cap. About 40% of stock dev answers were truncated inside thinking and scored 0.
  3. The strict parser: an unclosed think block means no JSON, which scores 0.
  4. The judge.

  Items 1–3 together roughly set whether dev T_base is about 0.13 or about 0.18–0.19 (the latter scales dev 0.1335 by the MSV ratio of 1.40; an inference).
- Track 2 is about 4× more sensitive to T, in relative terms, than Track 3. +0.01 T is +10.6% of S2 but +2.7% of the 0.8B's base.
- Version-to-version noise in S2 (0.036–0.042) is about ±8%.
- Hidden-modality reweighting lowers both T (0.2307) and T_base (0.1230), so S2 on hidden marginals ≈ 0.0354 (computed, with base reweighted to 0.3285).

### Gaps
- The organizers' choice of template and processor for T_base is not on record (it is an open organizer question).
- No dev-scored stock 9B exists with thinking off or with our template. The 1.40 ratio comes from MSV and the old protocol.

## 7. Consolidated lever table (Track 3 unless marked), and the beliefs the records contradict

### Takeaway
Ranked by points available on the hidden set:

1. **Coverage with exact label strings.** Ceiling about +49 S; exchange rate about +0.62 S per +1% of items covered. The realized yield has been close to zero.
2. **The C/metadata convention.** About +1.9 to +3.0 S for C 0.80–0.85; size-flat and policy-uncertain.
3. **Vocabulary trim.** About +0.7 S; deterministic and testable.
4. **Capacity cuts or size changes.** About ±1–3 S; unresolvable on dev.

KD, GRPO and WiSE-FT are at or near zero. Three beliefs are contradicted or weakened by the records: "coverage dominates" (as realized), "KD from the 9B helps", and the size of "smaller is better".

### Cited Findings
The levers below are all drawn from sections 1–6 and their sources. "Now" is the current level; "Noise / uncertainty" lists the noise floor and the main open risk.

| # | Lever | Points available on hidden set (T / base / S) | Now | Evidence | Noise / uncertainty |
|---|---|---|---|---|---|
| 1 | Coverage (label-exact) | Ceiling: MSV level everywhere ≈ +50 T / +41 base / +49 S. Exchange rate: +0.65 T / +0.52 base / +0.62 S per +1% of items (about 4 datasets) | Implied covered share f ≈ 0.22–0.25, flat from v7 to v9.1 | §2, §3; devsize kd97; MSV reports | Hidden sources are NC "private-OOD" and differ from dev. Realized yield: v6 → v9.1 (+200 datasets) moved 0.8B dev T +0.7 and 9B +1.8 |
| 1a | MRI cell | (b) +10.6 T / +8.5 base / +10.2 S; (a) ≈0 | 0.065 on dev (9B 0.061) | §3 | Frontier hidden MRI is 0.136 (+1.3 T if matched) |
| 1b | Light microscopy / endoscopy / optical | (b) +10.0 / +9.6 / +8.4 T | 0.255 / 0.188 / 0.222 | §3 | Same as row 1 |
| 1c | Near-zero domains (27.9% of dev) | About +6.1 T if raised to the 0.8B's other-domain mean (dev weights) | 3.5% | §3 | Hidden shares unknown |
| 2 | Capacity (0.8B → 9B level, all cells) | +5.2 to +6.25 T / +4.2 to +5.0 base / +5.0 to +6.0 S, before the size penalty | — | §3 | The 9B is ineligible. The 2B on v9 is +3.0 T, giving S −1.1% vs the 0.8B (one run) |
| 3 | Size choice 0.8B vs 2B | Dev, same data, both trimmed: 0.8B +1.1% S (n.s.). Mixture model: 2B +3% at dev-like coverage, +7–10% at f = 0.05–0.10 | Picked 0.8B | §2 | One 2B run; crossover at f ≈ 0.36 in the mixture model, which over-predicts the 2B's dev T by 1.6 points |
| 4 | C 0.72 → 0.80 / 0.85 | +1.54 / +2.54 base; +1.85 / +3.05 S | 0.7232 (judge); 0.5469 (matcher) | §3 | Official metadata-judge policy unknown; matcher-to-judge band 3.5 base points |
| 4a | Medical-domain field → 0.80 | +1.41 base / +1.70 S | 0.445 | §3 | Matcher 0.622 vs judge 0.445 |
| 4b | Body-part field → 0.80 | +0.69 base / +0.83 S | 0.602 | §3 | Same as 4a |
| 5 | Vocabulary 127,961 → 5,409 rows | +1.90% S ≈ +0.68 S if base holds (break-even −0.56 base) | ASCII margin | §1 | 11% of held-out strings re-tokenized; accuracy effect unmeasured; paired test SE ≈ 0.17 |
| 6 | FFN 75% / drop 4 GDN / combined aggressive cut | +0.95% / +1.27% / +7.6% S if base holds (break-even 0.28 / 0.37 / 2.1 base) | None | §1 | Break-evens are below the 1.5-point floor; only the 4B precedent exists |
| 7 | KD from the 9B | +0.02 base on v9.1; mean ≈ +0.1 on dev; ≈ +1 MSV-ID | Used | §4 | Costs about 9.4 GPU-h and ties the 0.8B to the 9B |
| 8 | GRPO | +0.2–0.6 MSV points (2B); n.s. in 3 of 4 runs | Not used | §4 | Never run on 0.8B or dev |
| 9 | WiSE-FT | Negative: ID −2 to −6, OOD within noise | Not used | §4 | — |
| 10 | Mixture reweighting to hidden shares | Negative: weighted MSV −1.33, CT −5.4 | Not used | §4 | — |
| 11 | Small-image robustness | MSV −8 to −9 points at 299 px; exp_ms gave +1.0 at 299 (n.s.), +3.0 at 224 | 512-px training | §3, §4 | Hidden size distribution unknown; inference upscaling untested |
| 12 | Format robustness | Exhausted. Parse 0.997–0.998 (Pass 1) and 1.000 (Pass 2) on v9.1; thinking, cap and system-prompt variants ±0.001 | Robust | §4 | Pass-2 instability recurred at 0.8B in v8 (0–15% failures) |
| 13 | Track 2: T and T_base | +0.01 T gives +10.6% S2; T_base symmetric → −30 to −47% | S2 = 0.0417 | §6 | Organizer measurement choice |

### Inferences
- **"Coverage dominates" is right about where the headroom is and wrong about what we have achieved.**
  - Covered items score about 0.68–0.72, uncovered about 0.02–0.10. The coverage ceiling (+50 T) dwarfs every other lever.
  - But 154 datasets added from v7 to v9.1 moved the 0.8B's dev T by +1.2 points (0.1811 → 0.1932, at the edge of noise). The implied covered share stayed at 0.22–0.25. Most additions were not dev sources, or their label strings did not pass the judge's gates.
  - Unless additions target the hidden set's actual sources and native label strings, more volume is not a lever. Guidance can only come from dev aggregates, the paper's source list (103 identified: 54 trained, 34 missing, 15 blocked — [mmbu_source_coverage.csv](/home/prachh/v/mmbu/docs/mmbu_source_coverage.csv)) and the hidden marginals.
- **"Smaller is better at α 0.1" is supported on dev in direction only (e_base 0.070 ± 0.01).**
  - It rests on C being size-flat, not on small-model skill.
  - The decisive T3-size comparison mixed data versions and one 2B run; on the same data the margin is +1.1%, inside noise.
  - If hidden coverage is lower than dev's, the 2B's 2.4× unseen-dataset accuracy could reverse the choice.
- **"KD from our 9B helps the 0.8B" is not supported on the target distribution.** On v9.1 it added +0.0002 base and identical T. It helps only in-distribution (+1 MSV point).
- **The large historical gains were format and metadata fixes**, worth +13 and +4 base points. The remaining format lever is about 0. The remaining metadata lever (+1.5–2.5 base) depends on the unknown official judge policy.
- **The 1.0-point pre-registered bars are below the 1.5-point floor** of a single comparison. Any lever worth less than about 1.5 base points (every P-cut, KD, GRPO, most C fields) cannot be confirmed with one or two runs. Such decisions need priors, deterministic paired tests, or 3+ replicates per arm (about 23 GPU-h per SFT-only 0.8B arm, about 52 GPU-h with KD).

### Gaps
- MSV for v9.1 is missing. The official judges' policies (Pass 1 and Pass 2) are missing. The hidden joint task × modality distribution is missing.
- No record measures the hidden-vs-dev coverage overlap (dev excludes NC sources by design). This single unknown drives both the coverage lever and the size decision.
