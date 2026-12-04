# Shrinking a ~0.73B stock-Qwen3.5 VLM for MMBU Track 3: structured pruning, distillation, vocabulary trimming, small-end scaling

Evidence tags: [PR] peer-reviewed, [PP] preprint or technical report, [MC] model card or vendor documentation, [BL] vendor blog. All arithmetic and all parameter accounting under "Inferences" is mine. Search queries contained no team numbers. No model weights, datasets or benchmark data were downloaded or opened; only papers, model cards and one config.json text file were read.

## Q1. Structured pruning + distillation: how much is retained per % of parameters removed, after how much recovery?

### Takeaway
With recovery, removing ≤15% of language-model parameters keeps about 98-99% of performance, removing ~30% keeps about 94-97%, and removing 44-50% keeps about 84-93%. The 44-50% figures need tens to hundreds of billions of distillation tokens; with light recovery the result is about 84-90%. Width pruning (FFN, hidden) beats depth pruning in almost every controlled comparison. One-shot structured pruning at ~50% without recovery collapses the model. Direct sub-2B evidence is thin; most numbers come from 3-8B models.

### Cited Findings
**VLM-specific (generative LVLMs)**
- In a study of LLaVA-v1.5-7B, Mini-InternVL-Chat-4B and Bunny-v1-3B, only the language backbone was pruned and the vision encoder stayed frozen. Recovery used LoRA SFT plus hidden-state L2 distillation. Share of performance retained, by fraction of LLM parameters removed: 15%: 98.1 / 99.1 / 99.0%; 30%: 96.4 / 96.0 / 94.4% (layerwise); 45%: 84.0 / 86.2 / 90.5% (widthwise); 60%: 78.1 / 79.4 / 83.9%. The authors call ≤30% the "safe zone" and 45% the "tipping point". [PP] — [Huang et al. 2026, arXiv 2604.24380](https://arxiv.org/abs/2604.24380)
- Same study, before recovery: at 15% compression, multimodal performance fell 9.13% while text-only performance fell only 1.07%. Mild pruning mainly breaks vision-language alignment, so fine-tuning only the projector recovers >95% at 15%. At 60%, projector-only SFT recovers 60-80%. [PP] — [arXiv 2604.24380](https://arxiv.org/abs/2604.24380)
- Same study, recovery budget: below 50% compression, 5% of the original instruction data matched full-data recovery; above 50%, full data was needed. Calibration for importance scores plateaued after 10-15 samples. [PP] — [arXiv 2604.24380](https://arxiv.org/abs/2604.24380)
- Same study, method comparisons: widthwise pruning is better with no recovery and at ≥45%. After SFT, layerwise is better at ≤30%. Layerwise pruning disproportionately hurts reasoning benchmarks. Logit KD (KL or reverse KL) alone matches SFT at low ratios but is "significantly worse" at high ratios. SFT + hidden-state L2 was best overall. [PP] — [arXiv 2604.24380](https://arxiv.org/abs/2604.24380)
- Qwen3-VL family (embedding model): removing 4 of 28 decoder layers from Qwen3-VL-Embedding-2B (2.13B → 1.93B, −9.5%) took MMEB-V2 from 68.9 to 56.8 with pruning alone and to 63.2 after layered distillation on ~455k instances (91.7% retained). The vision encoder was frozen and not pruned. [PP] — [Eddy-VL, arXiv 2607.16316](https://arxiv.org/abs/2607.16316)
- Moondream 0.5B's launch post says only that it "builds on" Moondream 2B. It does not say whether pruning or distillation was used and gives no retention numbers. [BL] — [moondream.ai blog](https://moondream.ai/blog/introducing-moondream-0-5b)

**LLM evidence (larger scale, best-controlled)**
- Llama-3.1-8B → 4.5B (−44%), with 94B distillation tokens plus ~100B tokens of teacher correction, on 32 DGX H100 nodes:
  - Width variant: MMLU 60.5 vs 65.3 (92.6% retained), Winogrande 95.1%, HellaSwag 93.0%, ARC-C 96.0%, GSM8K 84.8%.
  - Depth variant: MMLU 58.7 (89.9%), GSM8K 16.8 vs 48.6 (34.6%).
  - Mistral-NeMo 12.2B → 8.4B (−31%, 380B tokens) reached MMLU 69.5 vs 69.0.
  - Width-pruned models had lower loss throughout training. Depth-pruned models ran 2.7× faster, width-pruned 1.8×.
  - [PP] — [Sreenivas et al., Minitron approach, arXiv 2408.11796](https://arxiv.org/abs/2408.11796)
- Llama-3.1-8B at 50% pruning, from the "Small LLMs: Pruning vs. Training from Scratch" study (benchmark average of the unpruned model: 74.0):
  - One-shot without retraining: Minitron-depth 35.4 and Minitron-width 37.9, near chance.
  - Minitron-depth retrained from Meta's checkpoint: 61.9 at 10B tokens, 64.1 at 30B, 63.4 at 50B, 68.0 at 250B, 69.2 at 500B (≈84-94% retained).
  - At equal training tokens, pruned initialization beats training from scratch, but the advantage shrinks as the pruning ratio grows and vanishes near 81%.
  - At equal *total* token budget, scratch training matches structured pruning. Only Sheared-LLaMA kept an advantage at every budget.
  - [PP] — [arXiv 2606.14150](https://arxiv.org/abs/2606.14150)
- Sub-2B data point (hybrid SSM): Mamba2-1.3B pruned to 780M (−40%) via SSM and embedding pruning, then trained on 10.5B tokens. It outperformed a Mamba2-780M trained from scratch on 300B tokens and reached an average comparable to the original 1.3B. Nemotron-H 8B → 4B, with 380B KD tokens, retained >96% of the 8B's accuracy. [PP] — [Minitron-SSM, arXiv 2504.11409](https://arxiv.org/abs/2504.11409)
- Qwen team, Qwen3-Next-80A3B → 23A2B (3.4× smaller) with 120B tokens: pruned + KD averaged 73.45 vs the teacher's 82.68 (86.5%). Random init + KD scored 61.66; pruned + LM loss only scored 69.96. [PP] — [SlimQwen, arXiv 2605.08738](https://arxiv.org/abs/2605.08738)
- NVIDIA best practices:
  - Use activation-based, forward-only importance on 1,024 calibration samples.
  - Prefer width over depth (validated up to 15B) and use single-shot importance ("iterative importance estimation provided no benefit").
  - Retrain with distillation loss only, logit-only unless depth is cut significantly.
  - Width pruning has higher loss right after pruning but overtakes depth pruning after short retraining.
  - [BL] — [NVIDIA blog, Llama-3.1-Minitron 4B](https://developer.nvidia.com/blog/how-to-prune-and-distill-llama-3-1-8b-to-an-nvidia-llama-3-1-minitron-4b-model/)
  - Conflict: this blog says width pruning starts with *higher* loss right after one-shot pruning, while the paper says width pruning gives "a lower initial loss" on its retraining curve ([arXiv 2408.11796](https://arxiv.org/abs/2408.11796)). The two likely measure different points (before vs. after retraining starts). Both agree width wins after retraining.
- Compressed LLMs evaluated without retraining (unstructured and N:M sparsity): "all pruning methods suffer significant performance degradation, sometimes at trivial sparsity ratios (e.g., 25-30%)" on knowledge-intensive tasks, while perplexity barely changes. Quantization preserved knowledge better than pruning. [PR, ICLR 2024] — [LLM-KICK, arXiv 2310.01382](https://arxiv.org/abs/2310.01382)

### Inferences
- **Retention vs. removal, with recovery** (my synthesis):
  - ≤15% removed: 98-100% retained, cheap recovery.
  - ~30% removed: 94-97% retained.
  - 44-50% removed: 84-93% retained, rising toward ~93% only with ≥100B tokens of general distillation.
- **Narrow-task recovery.** In-domain recovery of a narrow task should sit at the top of these ranges. The text-vs-multimodal result says light pruning damages alignment, which in-domain data repairs cheaply. The team's own FFN prune of 4.54B → 3.97B (−12.6%, per the brief) lost nothing, which fits the ≤15% regime.
- **Thin sub-1B evidence.** The only sub-1B prune-plus-recovery result found is the Mamba2 1.3B → 0.78B language model (positive; 40% removed; 10.5B tokens). No study reports prune + KD of a sub-1B VLM.
- **Small models have less slack.** The "advantage shrinks with pruning ratio and target size" result (2606.14150) and MobileLLM's depth sensitivity (Q5) both point the same way. Expect our 0.73B to tolerate less removal than the 3-8B models above at the same percentage.
- **Methods excluded by the stock-class constraint** (my reading of the method designs; verify if any becomes relevant):
  - SliceGPT needs extra transformation matrices on the residual path.
  - DISP-LLM uses per-layer index selection over hidden dimensions.
  - Per-layer non-uniform FFN widths (Týr-the-Pruner, DarwinLM-style) cannot be expressed: Qwen3.5 has a single `intermediate_size`.
- **Methods that fit.** Uniform Minitron-style width pruning (FFN, hidden, heads), whole-layer removal, and vocabulary trimming all map to config fields.

### Gaps
- No prune + KD study of a sub-1B VLM, and none of any Qwen3.5 model with recovery training.
- ShortGPT ([2403.03853](https://arxiv.org/abs/2403.03853)), LLM-Pruner ([2305.11627](https://arxiv.org/abs/2305.11627)), Sheared-LLaMA ([2310.06694](https://arxiv.org/abs/2310.06694)), Shortened LLaMA ([2402.02834](https://arxiv.org/abs/2402.02834)), SlimGPT ([2412.18110](https://arxiv.org/abs/2412.18110)) and "Unreasonable Ineffectiveness of the Deeper Layers" ([2403.17887](https://arxiv.org/abs/2403.17887)) were found but not read in full. Their headline retention numbers are not verified here.
- GPU-hour figures are rarely reported. Minitron reports nodes and tokens but not wall-clock time.

## Q2. Pruning the Qwen3.5 hybrid (Gated DeltaNet + gated full attention, tied embeddings, MTP): which parts are safest to drop or narrow?

### Takeaway
Direct evidence on Qwen3.5-0.8B itself, from ablation without recovery, plus the closest hybrid compression studies (Nemotron-H, Qwen3-Next) gives a consistent ranking:
- Safest: FFN width and hidden or embedding channels.
- Riskier: SSM or linear-attention heads.
- Riskiest: whole layers, especially early layers and particular full-attention layers.

If depth must be cut, late layers are much safer than early ones. Dropping the last layers beat similarity-based selection on Qwen3-Next.

### Cited Findings
- Qwen3.5-0.8B architecture:
  - 24 layers in the pattern 6 × (3 × (Gated DeltaNet → FFN) + 1 × (Gated Attention → FFN)), hidden size 1024, FFN 3584.
  - Gated DeltaNet: 16 QK heads and 16 V heads, head dim 128, conv kernel 4.
  - Gated attention: 8 Q heads and 2 KV heads, head dim 256, output gate on.
  - Vocabulary 248,320 (padded), tied embeddings.
  - `mtp_num_hidden_layers: 1`, no dedicated MTP embeddings.
  - [MC] — [Qwen3.5-0.8B model card](https://huggingface.co/Qwen/Qwen3.5-0.8B); [config.json](https://huggingface.co/Qwen/Qwen3.5-0.8B/raw/main/config.json)
- Component ablation of Qwen3.5-0.8B base, which the authors count as 752M parameters, with no recovery training:
  - Removing all 18 Gated DeltaNet layers: MMLU .489 → .250, GSM8K .350 → .000, WikiText-2 perplexity 7.6 → 268,337 (≈35,200×).
  - Removing all 6 attention layers: MMLU → .214, perplexity → 625 (≈82×).
  - Single-layer sensitivity is concentrated in a few layers: attention layer 15 is the largest drop, then linear layer 0, then attention layers 7 and 3 and several early linear layers. Late layers show smaller drops.
  - Random 6-layer removals that included layer 0 gave perplexity 204,370; trials excluding layer 0 averaged ~350.
  - The hybrid tolerated random layer removal far better than Qwen2.5-0.5B: 5,398× vs 640,850× normalized perplexity at 6/24 layers.
  - [PP] — [Borobia et al., arXiv 2603.22473](https://arxiv.org/abs/2603.22473)
- Nemotron-H 8B → 4B, the closest hybrid compression study:
  - Accuracy sensitivity: depth most sensitive, then Mamba heads; "FFN and embedding dimensions have less impact".
  - Pruning whole heads beats pruning head channels on LM loss, latency and throughput.
  - Mamba heads must be permuted only within their group ("group-aware") to keep SSM semantics.
  - Attention layers were not pruned (only 8% of layers).
  - Per-layer KL importance: the most important layers sit at the start and end. The first attention layer was among the least important, while other attention layers were more critical than their neighbours.
  - Depth-only pruning below 44 of 52 layers hurt math and coding even after 126B tokens.
  - The final model was width-only.
  - [PP] — [Minitron-SSM, arXiv 2504.11409](https://arxiv.org/abs/2504.11409)
- Same Gated DeltaNet + gated attention hybrid family as Qwen3.5:
  - Qwen3-Next was cut from 48 to 36 blocks by removing 3 full-attention and 9 linear blocks (the 3:1 ratio kept) and from hidden 2048 to 1536, using RMSNorm-activation importance on 1,024 calibration samples.
  - On a 24-layer 15A2B teacher, one-shot removal of the last 4 layers kept MMLU at 73.86 vs 75.62, while activation-similarity selection gave 41.95.
  - GSM8K collapsed one-shot (82.41 → 2.05) but recovered to 77.86 after 120B KD tokens.
  - Progressive two-stage pruning beat one-shot at equal tokens (MMLU 77.39 vs 75.86).
  - [PP] — [SlimQwen, arXiv 2605.08738](https://arxiv.org/abs/2605.08738)
- Llama 3.1 8B (non-hybrid): removing a contiguous block of layers beat importance-ranked non-contiguous removal (Winogrande 0.595 vs 0.50). First and last layers were most important, and LM-loss-based layer importance did not produce the best downstream model. [PP] — [arXiv 2408.11796](https://arxiv.org/abs/2408.11796)
- Qwen3-VL decoder: a layer set chosen by adjacent-layer CKA that included early block 2 collapsed classification (ImageNet-1K hit@1 0.1 vs 44.3 for the released set). Probe scores alone are unsafe for choosing layers. [PP] — [Eddy-VL, arXiv 2607.16316](https://arxiv.org/abs/2607.16316)
- MTP: distilling the MTP module ("MTP KD") gave consistent gains and better speculative-decoding acceptance on Qwen3-Next. [PP] — [arXiv 2605.08738](https://arxiv.org/abs/2605.08738)

### Inferences
- **Parameter accounting for our checkpoint.** Computed from the official config; it reproduces the paper's 752M and the brief's 729.7M.

  | Component | Params | Share of 729.7M |
  |---|---|---|
  | Tied token embedding (~128k rows × 1024) | ≈131.1M | 18.0% |
  | FFN (24 × 3 × 1024 × 3584) | 264.2M | 36.2% |
  | Gated DeltaNet mixers (18 × ~10.54M) | 189.8M | 26.0% |
  | Gated attention mixers (6 × ~7.34M) | 44.0M | 6.0% |
  | Vision tower + merger (Q4) | ≈100.6M | 13.8% |

  - The language model with 248,320 rows totals 752.4M, which matches the ablation paper's count.
  - The totals reproduce 729.7M only if no MTP weights are present. A one-layer MTP module (attention + FFN + projection) would add roughly 20M.
- **Score effect per knob.** Multiplier gain = (729.7/P_new)^0.1.

  | Change | Params saved | Multiplier gain |
  |---|---|---|
  | FFN 3584 → 3072 | −37.7M | +0.53% |
  | FFN 3584 → 2560 | −75.5M | +1.10% |
  | FFN 3584 → 2048 | −113.2M | +1.70% |
  | Gated DeltaNet heads 16 → 12 (all 18 layers) | −47.4M | +0.67% |
  | Gated DeltaNet heads 16 → 8 | −94.7M | +1.40% |
  | Hidden 1024 → 896 | −78.9M | +1.15% |
  | Drop one Gated DeltaNet layer with its FFN | −21.6M | +0.30% |
  | Drop one attention layer with its FFN | −18.4M | +0.25% |
  | Attention Q heads 8 → 6 (all 6 layers) | −9.4M | +0.13% |

- **Gated DeltaNet head pruning.** With 16 K and 16 V heads (1:1), there is no Mamba-style group constraint. Pruning a head means slicing its q/k/v/z rows of `in_proj`, its b/a gates, conv1d channels, `A_log`, `dt_bias` and `out_proj` columns. The gated RMSNorm is per head-dim and is untouched. This mirrors Minitron-SSM's head pruning, which beat head-dim pruning. No study has done this to Gated DeltaNet, so treat it as medium risk: the ablation shows the linear path dominates likelihood.
- **Hidden-size pruning** touches the tied embedding, every norm, all projections and the vision merger output (`out_hidden_size`), all config-expressible. At 1024 wide it is riskier than in the 3-5k-wide models where it was validated. MobileLLM finds narrow sub-1B models are depth-hungry, so trading width for depth is no free lunch.
- **Depth.** Never drop layer 0 or attention layers 3, 7 and 15 (0-based), the most sensitive in the ablation. If testing depth, try late Gated DeltaNet layers (about 20-22) first, keep the final layer (Minitron), and keep the layer-type pattern editable through `layer_types`. Each layer is worth only +0.25-0.30% on the multiplier, so depth is a poor trade.
- **MTP.** Confirm that the submitted safetensors has no `mtp.*` tensors, since P counts every tensor. MTP-KD can still serve as an auxiliary training loss with the head dropped at export, if the stock class loads cleanly without it (verify locally).

### Gaps
- No published pruning of Gated DeltaNet heads, and no recovery-trained layer-removal study on Qwen3.5 small models. The Qwen3.5-0.8B ablation has no recovery training.
- Not verified: whether the stock HF Qwen3.5 class accepts an arbitrary `layer_types` list and non-default `linear_num_*_heads` without code changes, and whether flash-linear-attention kernels impose head-count constraints. Check against the local transformers source.
- Jet-Nemotron/PostNAS-style evidence on which few full-attention layers carry retrieval was not retrieved.

## Q3. Vocabulary and embedding reduction: quality effects and the embedding share of sub-1B models

### Takeaway
In sub-1B models the vocabulary is a large share of parameters, so trimming it is the cheapest P reduction available. Trimming by writing system is exact. Corpus-based trimming of BPE vocabularies is safe only with "merge closure" and a measured re-split rate, because the usual practice silently breaks the tokenizer. Our checkpoint still spends ~18% of P on 128k embedding rows.

### Cited Findings
- In a 125M model with a 32k vocabulary and 512 dimensions, input + output embeddings are >20% of parameters. Tying them saved 16M (11.8%) for a 0.2-point accuracy drop. [PR, ICML 2024] — [MobileLLM, arXiv 2402.14905](https://arxiv.org/abs/2402.14905)
- For BLOOM-560M the vocabulary is "nearly 50% of all model parameters", and trimming cut small-model memory by nearly 50%. Speedups (up to 25%) appeared on CPU only, none on GPU. Script-based trimming kept outputs identical for English and Spanish (0-1 of 50 prompts changed on BLOOM-560M) but changed 30-40% of Chinese outputs. Corpus-based selection altered outputs less but removed fewer rows. [PP] — [Bogoychev et al., arXiv 2311.09709](https://arxiv.org/abs/2311.09709)
- Ushio et al. showed that removing vocabulary entries absent from a target-language corpus retains accuracy without retraining. They used Unigram vocabularies, which have no merges. [PR, Findings EMNLP 2023, as summarized in] — [Vocabulary Tax, arXiv 2611.19913](https://arxiv.org/abs/2611.19913); original: [arXiv 2305.15020](https://arxiv.org/abs/2305.15020)
- Vocabulary Tax study (Nov 2026):
  - The usual corpus rule (keep pieces seen as tokens) breaks BPE: a median 828 kept rows (5.0%) become unreachable, and the real re-split rate of new text is 1.9× the nominal rate. Merge closure (also keep every kept piece's merge parents) fixes this at the cost of 5.9% more rows.
  - With closure and a passing certificate, a median 89.7% of rows can be removed with bits-per-character rising at most 2.0%.
  - Qwen3-0.6B: the script rule removed 28.9% of rows with unchanged predictions (100% greedy match). The corpus rule removed 86.7-89.1% of rows, changed bits per character by −1.04% to +0.54% (median), and kept greedy continuations identical only 76-85% of the time.
  - English web text needs much more trimming text: 7.69% real re-split at 4,000 lines. Under domain shift the real rate was 1.7× higher.
  - Qwen3.5's tokenizer was not in their census.
  - [PP] — [arXiv 2611.19913](https://arxiv.org/abs/2611.19913)
- Qwen3.5-0.8B ships 248,320 embedding rows (padded) with tied input and output embeddings. Image and video special tokens sit at IDs 248053-248057. [MC] — [config.json](https://huggingface.co/Qwen/Qwen3.5-0.8B/raw/main/config.json)

### Inferences
- **Size of the lever.** The untrimmed 248,320 × 1024 embedding is 254M, about 34% of an untrimmed ~852M checkpoint. At ~128k rows it is ~131M (18% of 729.7M).
- **Value per row.** Each 1,000 rows removed saves 1.02M parameters, worth +0.014% on the multiplier:

  | Target rows | Params saved | Multiplier gain |
  |---|---|---|
  | 64k | −65.5M | +0.94% |
  | 48k | −81.9M | +1.20% |
  | 32k | −98.3M | +1.46% |

  No model capacity is lost, provided coverage holds.
- **Safe recipe.**
  - Always keep: the 256 byte-level base pieces, special, vision and tool tokens, digits and punctuation, and every token of every class name and answer string in allowed training data, including coordinate and number formats for detection.
  - Add corpus pieces from all allowed prompts and answers, apply merge closure, and rebuild the tokenizer.
  - Measure the real re-split rate on held-out validation text (target <1%).
  - Remap embedding rows and special-token IDs in the config (already done once for the 128k trim), then fine-tune briefly.
- **Main risk.** Open-ended answers containing names absent from the trimming corpus get re-split into pieces the model never learned to emit. The Vocabulary Tax greedy-match rates of 76-85% show predictions do move without retraining. Rare classes are hit first, so per-class checks are essential (Q6).

### Gaps
- No study trims a VLM's vocabulary to a domain and then fine-tunes. No evidence for Qwen3.5's 248k tokenizer specifically.
- No measured accuracy impact on generative many-class classification; the quality numbers cover bits-per-character, greedy match and Belebele only.

## Q4. Vision encoder: share of P, and effects of dropping or narrowing ViT blocks on fine-grained recognition and small or low-resolution images

### Takeaway
The vision tower is only ~14% of our P, about +0.10% multiplier per ViT block removed. Shallow 12-block ViTs, which is what Qwen3.5-0.8B uses, show very little depth redundancy. Vision-encoder quality drives fine-grained classification disproportionately. The encoder is a poor pruning target here.

### Cited Findings
- Qwen3.5-0.8B vision config: depth 12, hidden 768, MLP 3072, 12 heads, patch 16, temporal patch 2, spatial merge 2, output hidden size 1024, and DeepStack visual indexes empty. [MC] — [config.json](https://huggingface.co/Qwen/Qwen3.5-0.8B/raw/main/config.json)
- SmolVLM paired a 93M SigLIP-B/16 or a 428M SigLIP-SO400M with 135M, 360M and 1.7B language models:
  - With the 135M LM, the large encoder hurt.
  - With the 360M LM, it improved performance 11.6% for 66% more parameters.
  - Only at 1.7B was it a small (10%) parameter increase.
  - "Compact multimodal models benefit from a balanced encoder-LM parameter allocation."
  - SmolVLM-256M = 93M encoder + 135M LM; 500M = 93M + 360M; 2.2B = 400M + 1.7B.
  - [PP] — [SmolVLM, arXiv 2504.05299](https://arxiv.org/abs/2504.05299)
- A better LLM raised fine-grained classification and general VQA about equally: Vicuna → Qwen2-7B gave +7.5 pp vs +7.4 pp. A better vision encoder disproportionately helped fine-grained classification: CLIP-L → DFN-H with pretraining gave +4.5 pp vs +1.2 pp. Unfreezing the LLM during pretraining added +5.5 pp fine-grained. [PP] — [Ghosh et al., arXiv 2602.17871](https://arxiv.org/abs/2602.17871)
- Freezing the vision encoder barely changed image-level tasks but cut COCO detection AP from 19.7 to 6.9. Region- and pixel-level tasks need an adaptable encoder. [PR, CVPR 2024] — [Florence-2, arXiv 2311.06242](https://arxiv.org/abs/2311.06242)
- In fine-tuned PaliGemma 2, detection and OCR/text performance "strongly depends on resolution". LM size gave "small but consistent improvements" on COCO detection. [PP] — [PaliGemma 2, arXiv 2412.03555](https://arxiv.org/abs/2412.03555)
- Training-free ViT depth pruning:
  - ViT-Base (12 blocks, 768 wide, the same shape as Qwen3.5-0.8B's tower) fell from 80.32 to 73.22 after removing one block and to 3.25 after four.
  - DeiT-Base (same architecture) tolerated about twice as many removals.
  - Deep DINOv2-Giant (40 blocks) lost <1% after removing 20% of blocks.
  - With a re-fit head, moderate pruning stayed within 2 pp on 12 downstream sets that include medical and microscopy data.
  - LLM-derived pruning rules "do not transfer directly to vision backbones".
  - [PP] — [Viespoli & Nanni, arXiv 2610.15005](https://arxiv.org/abs/2610.15005)
- Pruning increases sensitivity to corruptions (ImageNet-C) and natural adversarial images, more so at higher sparsity. Pruning-identified exemplars over-index on fine-grained classes (43.55% of them vs 8.9% of non-PIEs) and on corrupted or low-quality images. [PP, widely cited] — [Hooker et al., arXiv 1911.05248](https://arxiv.org/abs/1911.05248)
- The LVLM pruning study left the vision encoder frozen and unpruned, naming encoder pruning as future work. [PP] — [arXiv 2604.24380](https://arxiv.org/abs/2604.24380)

### Inferences
- **Tower size.** By my count the tower is 12 × 7.09M blocks (85.1M) + patch embed 1.2M + position embedding 1.8M + merger 12.6M ≈ 100.6M (13.8% of P).
- **Value of cuts.** One block = −7.09M (≈+0.10% multiplier). Narrowing the ViT MLP 3072 → 2304 saves about 14M (+0.2%).
- **Recommendation: do not touch the vision tower.** The gain is tiny, and the closest-shaped ViT is fragile to depth removal.
- **Risk profile.** Fine-grained classification and detection (our task mix) are the capabilities most sensitive to encoder quality.
- **Small or low-resolution images.** No direct evidence. Pruning's amplified sensitivity to corrupted inputs suggests low-quality inputs suffer more, so this should be checked by image-size stratum if the encoder is ever pruned.

### Gaps
- No study prunes the vision tower of a small generative VLM with recovery training.
- No evidence specific to small, low-resolution or biomedical images under ViT compression.
- SmolVLM's numeric size table (256M/500M/2.2B) is only in images on the HF blog and was not extractable ([HF blog](https://huggingface.co/blog/smolervlm)).

## Q5. Accuracy vs. size at the small end after task fine-tuning: elasticity d ln(acc)/d ln(P) and where the capacity cliff is

### Takeaway
After task fine-tuning, perception, grounding and detection tasks at the small end scale very weakly with size: elasticity ≈0.01-0.04, well below the 0.1 break-even exponent. OCR, infographics and diagram reasoning scale more (≈0.09-0.25). Zero-shot elasticities at 0.8B → 2B are much larger (≈0.07-0.30 for VLM benchmarks, 0.3-0.7 for language knowledge). The team's measured ≈0.043 fits the fine-tuned pattern. The cliff is in knowledge and reasoning below ~1B, not in perception.

### Cited Findings
- Qwen3.5 2B vs 0.8B vision-language scores, thinking / non-thinking where both are reported:

  | Benchmark | 2B | 0.8B |
  |---|---|---|
  | RefCOCO avg | 84.8 / 84.3 | 79.3 / 77.8 |
  | ODInW13 | 35.9 / 40.5 | 31.6 / 33.2 |
  | CountBench | 91.4 / 86.8 | 77.0 / 68.6 |
  | OCRBench | 84.5 / 85.4 | 74.5 / 79.1 |
  | MMBench | 83.3 | 69.9 |
  | MMMU | 64.2 | 49.0 |
  | SLAKE | 74.4 / 67.5 | 62.6 / 59.5 |
  | PMC-VQA | 48.8 / 54.0 | 40.4 / 45.5 |

  Language knowledge and reasoning: MMLU-Pro (non-thinking) 55.3 vs 29.7; GPQA (thinking) 51.6 vs 11.9; AA-LCR 25.6 vs 4.7. [MC] — [Qwen3.5-0.8B model card](https://huggingface.co/Qwen/Qwen3.5-0.8B)
- Florence-2-B (0.23B) vs -L (0.77B), fine-tuned generalist:

  | Task | B | L |
  |---|---|---|
  | COCO det mAP | 41.4 | 43.4 |
  | RefCOCO val | 92.6 | 93.4 |
  | RefCOCO+ val | 86.8 | 88.3 |
  | RefCOCOg val | 89.8 | 91.2 |
  | VQAv2 | 79.7 | 81.7 |
  | TextVQA | 63.6 | 73.5 |
  | COCO caption CIDEr | 140.0 | 143.3 |
  | Flickr30k R@1 | 84.0 | 85.2 |

  Zero-shot: COCO det 34.7 vs 37.5; RefCOCO val 53.9 vs 56.3. [PR] — [Florence-2, arXiv 2311.06242](https://arxiv.org/abs/2311.06242)
- PaliGemma 2 fine-tuned, 3B vs 10B at 224px: RefCOCO val 73.4 → 75.9, GQA 66.2 → 67.2, VQAv2 83.0 → 84.3, OKVQA 64.2 → 68.0, CountBenchQA 81.0 → 84.0, AI2D 74.7 → 83.1, InfoVQA 25.2 → 33.6, RSVQA-lr 93.0 → 92.8. COCO detection mAP at 448px: 38.5 vs 39.2. Going to 28B "often only leads to moderate improvements, or no improvements at all". [PP] — [PaliGemma 2, arXiv 2412.03555](https://arxiv.org/abs/2412.03555)
- In sub-billion LMs, depth matters more than width: ~30 layers is optimal, and models with <10 layers "perform poorly". [PR] — [MobileLLM, arXiv 2402.14905](https://arxiv.org/abs/2402.14905)
- The advantage of pruned initialization over scratch training shrinks as the target gets smaller. Depth pruning: +3.7 points at 4B down to −0.2 at 1.5B. Width pruning: +5.0-8.0 at every size. [PP] — [arXiv 2606.14150](https://arxiv.org/abs/2606.14150)
- SmolVLM-256M and 500M "do great when fine-tuned", and the 256M model surpasses Idefics-80B, but numeric comparisons are only in an image. [BL] — [HF blog](https://huggingface.co/blog/smolervlm)

### Inferences
- **Elasticities**, computed as ln(score ratio)/ln(size ratio). Nominal size ratios: 2.5 for Qwen3.5, 3.35 for Florence-2, 3.23 for PaliGemma 2.

  | Setting | Elasticity |
  |---|---|
  | Qwen3.5 zero-shot: RefCOCO | 0.073 / 0.088 |
  | Qwen3.5 zero-shot: OCRBench | 0.138 / 0.084 |
  | Qwen3.5 zero-shot: ODInW13 | 0.14 / 0.22 |
  | Qwen3.5 zero-shot: SLAKE | 0.19 / 0.14 |
  | Qwen3.5 zero-shot: PMC-VQA | 0.21 / 0.19 |
  | Qwen3.5 zero-shot: MMBench | 0.19 |
  | Qwen3.5 zero-shot: MMMU | 0.30 |
  | Qwen3.5 zero-shot: MMLU-Pro | 0.68 |
  | Florence-2 fine-tuned: RefCOCO family | 0.007-0.014 |
  | Florence-2 fine-tuned: COCO det | 0.039 |
  | Florence-2 fine-tuned: VQAv2 / captioning / Flickr30k | 0.012-0.021 |
  | Florence-2 fine-tuned: TextVQA | 0.12 |
  | Florence-2 zero-shot: COCO det / RefCOCO | 0.064 / 0.036 |
  | PaliGemma 2 fine-tuned: RefCOCO | 0.029 |
  | PaliGemma 2 fine-tuned: GQA / VQAv2 | 0.013 |
  | PaliGemma 2 fine-tuned: CountBench | 0.031 |
  | PaliGemma 2 fine-tuned: OKVQA | 0.049 |
  | PaliGemma 2 fine-tuned: AI2D | 0.091 |
  | PaliGemma 2 fine-tuned: InfoVQA | 0.245 |
  | PaliGemma 2 fine-tuned: RSVQA | ≈0 |
  | PaliGemma 2 fine-tuned: COCO det | 0.015-0.026 |
  | Team, in-domain, 0.8B → 2B (+4%) | ≈0.043 |

  Fine-tuning shrinks size elasticity roughly 3-5× versus zero-shot. The team's 0.043 sits in the fine-tuned perception band.
- **What the scaling curve alone implies.** At elasticity 0.043, a model *on the natural size curve* would lose 1.6% at 0.5B (vs +3.85% from the multiplier) and 2.9% at 0.365B (vs +7.2%). Shrinking would pay if prune + KD reached the natural curve.
- **What actually decides it.** The real question is the prune + KD *penalty below that curve* at a 10-day token budget. Q1 suggests the penalty is small at ≤15% removal and large beyond ~30-45%.
- **Capacity cliff.** It sits in knowledge and reasoning below ~1B (Qwen3.5 0.8B vs 2B: GPQA 11.9 vs 51.6, MMLU-Pro 29.7 vs 55.3), while grounding and OCR degrade gently.
- **Where our task is exposed.** Many-class open-ended classification partly depends on the LM's knowledge of class names, the factual-recall axis. That makes it the axis most exposed to pruning (LLM-KICK, Q6) and the one where unseen or rare classes suffer first.

### Gaps
- No published fine-tuned size sweep of a small VLM on biomedical many-class classification. All fine-tuned elasticities above come from natural-image tasks.
- No SmolVLM 256M/500M/2.2B numbers, and no InternVL3.5 1B/2B or MobileVLM tables were retrieved.
- The 0.8B/2B ratio uses nominal sizes; the exact Qwen3.5-2B parameter count was not checked.

## Q6. Practical recipe for 0.73B → ~0.45-0.6B prune + KD: importance metrics, calibration data, KD loss, data, GPU-hours, checks for silent quality loss

### Takeaway
Use Minitron-style activation importance (1,024 calibration samples is standard; 10-15 already plateau for LVLMs). Prune width uniformly and progressively. Before committing, rank candidate architectures with a short KD run, not with zero-shot loss. Recover with logit KD combined with a CE/SFT term and a hidden-state MSE term; offline top-100 teacher logits are enough. Guard against silent loss with per-class, rare-class and greedy-agreement checks, not perplexity.

### Cited Findings
**Importance and calibration**
- Minitron:
  - Activation-based importance from FFN, attention and LayerNorm activations, aggregated by mean over sequence and L2 over batch, on 1,024 calibration samples.
  - Single-shot importance.
  - For width pruning, retaining attention heads and pruning the other dimensions gave stronger accuracy.
  - [PP] — [arXiv 2408.11796](https://arxiv.org/abs/2408.11796)
- Minitron-SSM:
  - Mamba head and channel scores come from `W_x` activations, which gave the best zero-shot LM loss.
  - FLAP importance was no better after KD.
  - Zero-shot loss is unreliable for ranking: they used 3.8B-token "lightweight KD" on the top 22 of >100 candidate architectures before choosing, then 380B tokens for the final model.
  - Calibration: 1,024 samples × 8,192 tokens.
  - [PP] — [arXiv 2504.11409](https://arxiv.org/abs/2504.11409)
- SlimQwen scored hidden-size importance by mean-absolute RMSNorm outputs summed over layers, on 1,024 calibration samples. Progressive two-stage pruning beat one-shot. [PP] — [arXiv 2605.08738](https://arxiv.org/abs/2605.08738)
- LVLM pruning: calibration on 10-15 samples already plateaued, and importance looked like "a structural property of the model". [PP] — [arXiv 2604.24380](https://arxiv.org/abs/2604.24380)

**KD loss**
- Minitron used forward-KL on logits only and dropped the LM cross-entropy. When the distillation data differs from the teacher's training data, "teacher correction" (fine-tuning the teacher on that data first) gave over a 6% reduction in LM validation loss. [PP] — [arXiv 2408.11796](https://arxiv.org/abs/2408.11796)
- In LVLM recovery, SFT + hidden-state L2 was best at every ratio. Logit KD (KL or reverse KL) alone was worse than SFT at high ratios. [PP] — [arXiv 2604.24380](https://arxiv.org/abs/2604.24380)
- Recovery of a ~3.2B compressed student from Llama-3.1-8B:
  - An intermediate-layer loss alone collapsed the student (MMLU ≈28%).
  - Logit KL was indispensable (MMLU 59.9).
  - Logit KL + hidden-state MSE was best (60.6 MMLU, 67.5 GSM8K).
  - Offline top-100 cached logits matched online KD loss, ran ~29% faster per iteration and cut peak memory from ~103 to 78 GB.
  - Naive sequence packing cost about one MMLU point.
  - [PP] — [Ryskulov et al., arXiv 2608.03796](https://arxiv.org/abs/2608.03796)
- When a substantially pre-trained 1B student continued training on curated data (OLMo-2, 60B tokens), forward and reverse KL distillation improved reasoning but slowed factual recall versus plain next-token prediction: TriviaQA 56.7 for next-token prediction vs 53.9 forward-KL and 53.1 reverse-KL with a 7B teacher. The same held for a 360M student. "Switch Distillation" fixes this: distill only on the 20% of tokens where the teacher is lowest-entropy and use CE on the rest. [PP] — [He et al., arXiv 2609.01532](https://arxiv.org/abs/2609.01532)
- Adding the LM (CE) loss to KD improved knowledge benchmarks (MMLU 74.93 vs 74.16), and pruned + KD beat pruned + LM loss only (73.45 vs 69.96 average). [PP] — [SlimQwen, arXiv 2605.08738](https://arxiv.org/abs/2605.08738)

**Tooling**
- NVIDIA Megatron-Bridge/ModelOpt implements Minitron pruning for "GPT and Mamba-based models loaded from HuggingFace".
  - NAS defaults: 1,024 calibration samples, at most 20% depth and 40% width per hyperparameter, top 10 candidates scored on MMLU.
  - Manual export example: Qwen3-8B to hidden 3584 and FFN 9216.
  - "Knowledge Distillation is required to recover the performance."
  - Gated DeltaNet support is not mentioned.
  - [MC] — [Megatron-Bridge pruning docs](https://docs.nvidia.com/nemo/megatron-bridge/latest/modelopt/pruning.html)

**Silent-loss checks**
- At 30/50/70/90% sparsity on ResNet-50/ImageNet, top-1 moved only 76.68 → 76.46 / 75.87 / 75.02 / 72.60, while 68 / 170 / 372 / 637 classes were significantly affected. "Compression cannibalizes performance on a small subset of classes." Quantization caused less disparate harm than pruning. [PP] — [Hooker et al., arXiv 1911.05248](https://arxiv.org/abs/1911.05248)
- Perplexity misses capability loss in compressed LLMs. Compressed models produce fluent but factually wrong answers and repetitive text. [PR] — [LLM-KICK, arXiv 2310.01382](https://arxiv.org/abs/2310.01382)
- In Qwen3.5-0.8B, benchmark accuracy and perplexity disagree about which component matters, and random-layer controls show accuracy tracks the *amount and position* of removed computation. [PP] — [arXiv 2603.22473](https://arxiv.org/abs/2603.22473)

### Inferences
**Suggested pipeline (≈10 days, 4 H100s)**
1. **Day 0-1, accounting and vocabulary.**
   - Verify there are no `mtp.*` tensors.
   - Re-trim the vocabulary with merge closure, keeping class and answer strings (Q3).
   - Brief in-domain fine-tune, then a paired validation comparison.
2. **Day 1-3, FFN prune.**
   - Score FFN neurons on 256-1,024 in-domain multimodal calibration samples (activation mean/L2).
   - Prune uniformly, 3584 → 3072, then KD.
   - Then 3072 → 2560 progressively, then KD again.
3. **Day 3-6, optional Gated DeltaNet head prune.**
   - Gated DeltaNet heads 16 → 12, using activation scores on the head's `in_proj` outputs, analogous to `W_x`.
   - Hidden 1024 → 896 is only for a branch experiment.
4. **Day 6-9, final run and evaluation.**
   - Final longer KD on the best candidate, full evaluation, and decision gates (Q7).
   - Keep the vision tower unchanged and depth unchanged unless an ablation shows late Gated DeltaNet layers are free.

**Loss**
- L = α·CE(labels) + β·KL(teacher ∥ student) on answer and caption tokens + γ·MSE(selected hidden states, mapped layers), with α ≥ 0.3 to protect class-name recall.
- A Switch-style entropy routing is optional.
- Teacher: the current fine-tuned 0.73B model, already "corrected" to our data. The fine-tuned 2B is a candidate second teacher if tokenizers match after trimming.
- Cache offline top-100 logits only at supervised positions. For short answers this is a few GB.

**Ranking candidates**
- Never pick a pruned configuration by zero-shot loss.
- Run a short KD per candidate, ~1-5% of the final budget (≈0.1-0.5B tokens here, scaled from Minitron-SSM's 3.8B/380B), then compare paired validation accuracy.

**Compute (assumptions, not measured)**
- H100 dense BF16 peak taken as ~1 PFLOP/s (vendor-spec order of magnitude, not verified here), with 15-30% achieved utilization for a sub-1B hybrid VLM.
- Per training token: 6 × 0.5B (student) + 2 × 0.73B (teacher forward, removable with offline logits) ≈ 4.5 GFLOP for the LM. The vision tower adds cost on image tokens.
- That gives ≈33-67k tokens/s per GPU, so ≈0.5-1B tokens per hour on 4 GPUs: 1B tokens ≈ 1-2 h; 10B ≈ 10-20 h; 20B ≈ 20-40 h. Halve these if GPUs are shared with other jobs.
- So the window allows roughly 3-6 full prune → KD → evaluate cycles. The binding limit is the amount of allowed in-domain data (multiple epochs), not FLOPs.
- For comparison: Mamba2 1.3B → 0.78B used 10.5B tokens; LVLM recovery at ≤30% compression used 5% of a 665k-conversation SFT set with LoRA.

**Checks that catch silent loss**
- Paired accuracy on ≥10k validation items: with ~8% discordant items, the 95% CI on the difference is ≈ ±0.55 pp absolute, about ±1% relative. That is just enough to resolve the 1-3% effects at stake.
- Macro-F1 and per-class recall, with a list of classes whose recall drops beyond noise (Hooker-style).
- Accuracy on the rarest-decile classes and on classes held out of training.
- A teacher-student disagreement rate, as a PIE-style flag.
- Exact-match agreement of greedy outputs with the parent.
- Output-format validity, including the coordinate syntax for detection and grounding.
- Detection/grounding IoU metrics separately from classification.
- Stratification by image size, resolution and modality.
- Repetition/degeneration rate.
- Never rely on perplexity or KD loss alone.

### Gaps
- No public recipe prunes Gated DeltaNet heads, and ModelOpt's Gated DeltaNet support is unconfirmed. Custom importance hooks are likely needed.
- No measured MFU for Qwen3.5 small models on H100. The throughput above is an estimate.
- Not established: whether the fine-tuned 2B model is a better teacher than the 0.73B parent (capacity-gap effects at this scale).

## Q7. Does shrinking pay? Score math and feasibility verdict for a 10-day, 4×H100 window

### Takeaway
Only conservative, near-lossless cuts are likely to pay: vocabulary re-trim + FFN width prune, optionally plus Gated DeltaNet heads, landing at ~0.55-0.63B. The upside is a +1.5-3% score multiplier, and break-even retention is 97-98.5%. Literature and the team's own FFN result say ≤15% removal is achievable at that level. Aggressive shrinking to ≤0.45B needs ≥94-95% retention at ≥40-45% removal, which only multi-hundred-billion-token runs on larger models have reached. Verdict: feasible as a bounded, gated 10-day experiment with expected net +1-2% (range about −2% to +3%). Not a moonshot.

### Cited Findings
- Retention at ≤15% LLM removal is 98.1-99.1%, and at ~30% it is 94.4-96.4%, both with light LVLM recovery. [PP] — [arXiv 2604.24380](https://arxiv.org/abs/2604.24380)
- Retention at −44% after 94B distillation tokens: MMLU 92.6%, HellaSwag 93.0%, Winogrande 95.1% (width). [PP] — [arXiv 2408.11796](https://arxiv.org/abs/2408.11796)
- Retention at −50% structured pruning: 84-86% after 10-50B tokens and 92-94% after 250-500B tokens. [PP] — [arXiv 2606.14150](https://arxiv.org/abs/2606.14150)
- On a Qwen3-VL decoder, −9.5% depth pruning with small-data distillation retained 91.7%, a cautionary case for depth cuts. [PP] — [arXiv 2607.16316](https://arxiv.org/abs/2607.16316)
- A 40% prune of a 1.3B hybrid-SSM language model matched the parent with 10.5B tokens, the one positive sub-2B case. [PP] — [arXiv 2504.11409](https://arxiv.org/abs/2504.11409)

### Inferences
- **Break-even math** (multiplier = (729.7/P)^0.1; break-even retention = (P/729.7)^0.1):

  | Target P | Removed | Multiplier gain | Break-even retention |
  |---|---|---|---|
  | 650M | −11% | +1.16% | 98.85% |
  | 600M | −18% | +1.98% | 98.06% |
  | 550M | −25% | +2.87% | 97.21% |
  | 500M | −31% | +3.85% | 96.29% |
  | 450M | −38% | +4.95% | 95.28% |
  | 400M | −45% | +6.20% | 94.16% |
  | 365M | −50% | +7.18% | 93.30% |

- **Candidate packages:**
  - Conservative: vocab → 64k rows + FFN → 3072 gives P ≈ 626.5M, multiplier +1.54%, break-even 98.5%. Expected loss ≈0-0.5% (the vocabulary part is near-free if coverage holds; the team's 12.6% FFN prune was lossless), so expected net ≈ +1-1.5%.
  - Moderate: vocab → 64k + FFN → 2560 + Gated DeltaNet heads 16 → 12 gives P ≈ 541M, multiplier +3.03%, break-even 97.1%. Expected loss ≈1-3% per the 15-30% LVLM retention range, so expected net ≈ 0 to +2%, with more variance.
  - Aggressive (≤0.45B, which needs hidden or depth cuts): break-even ≤95.3% at ≥38% removal. The evidence says 84-93% without ≥100B tokens, which is not attainable in-window. Expected net negative.
- **Asymmetric risk.** Pruning losses concentrate on rare and fine-grained classes and factual recall (Hooker; LLM-KICK; KD's recall penalty). Top-line validation can hide them, so a 1% headline gain can mask larger losses on long-tail classes.
- **Gate rules:**
  - Keep a step only if paired validation shows ≤0.5% relative loss (inside the CI) and no class-level regressions beyond noise.
  - Otherwise revert. Each step is independently reversible.
- **Cheaper alternatives come first.** The vocabulary re-trim with merge closure is the highest value-per-risk lever (up to ~+1.2-1.5% at ~0 capacity cost) and should precede any width pruning. Vision-tower and depth pruning are not worth their risk at +0.1-0.3% per unit.
- **Bottom line.** Expect at most +3% from shrinking and plan for +1-2%. It is worth doing only if it does not displace accuracy work with larger expected gains, since a 1% base-accuracy gain is worth as much as a ~10% parameter cut.

### Gaps
- No direct measurement of prune + KD retention for a sub-1B VLM on many-class biomedical classification. All retention priors are borrowed from 3-8B models and general benchmarks.
- Expected-value figures assume validation reflects the hidden evaluation's class mix. Long-tail and held-out-class behaviour is the main unknown, and it must be estimated only from allowed validation data.
