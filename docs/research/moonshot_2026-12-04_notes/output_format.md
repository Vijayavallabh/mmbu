# Output-type techniques for a 0.8B Qwen3.5 VLM on MMBU Track 3 (open-ended, LLM-judged biomedical questions)

Evidence-strength tags: **[S]** strong (official tech report, or several controlled studies agree); **[M]** moderate (one controlled study or benchmark, or a different but close setting); **[W]** weak (indirect, anecdotal or far from our setting). Our own dev numbers come from the brief and were never used in searches. Papers about denylisted benchmarks were read for methodology only: the MMBU paper, and Med-R1, which trains and tests on OmniMedVQA. No benchmark data, website or leaderboard was opened.

## 1. Open-vocabulary generative classification: emitting the dataset-native label at the right specificity, recite-then-answer, and judge leniency

### Takeaway
The main lever is how often each label appears in training. VLMs already encode the class information, but they only name a class reliably after seeing its exact string often enough. So use exact dataset-native label strings as SFT targets, upsample the long tail, and phrase training questions like MMBU's full-context prompts; this beats any prompting trick. Label lists in context help large models but can hurt small ones. No study shows that reciting candidate labels inside one greedy generation helps a model of 2B or less. LLM judges are good but inconsistent on synonyms and specificity: two judges disagree on about 10% of borderline items. The exact native string therefore removes judge variance. Hedges, multi-label answers and judge-directed strings fail gate 1 and also look like gaming.

### Cited Findings
#### How often a label is seen in training decides accuracy
- [S] LLaVA-1.5-7B gets only 22.8% open-world on ImageNet, while its own vision encoder CLIP-L gets 74.8% (closed-world). A linear probe on LLaVA's last layer reaches 77.1%, so the information is there but the model cannot decode it — [Zhang et al., NeurIPS 2024](https://arxiv.org/abs/2405.18415)
- [S] Fine-tuning with class names as text targets closes the gap. LLaVA-1.5-7B reaches 85.7% on ImageNet with projector-only fine-tuning, against 85.2% for a CLIP-L linear probe; Flowers 97.6, Cars 90.4, Caltech 97.5 — [Zhang et al.](https://arxiv.org/abs/2405.18415)
- [S] Per-class accuracy tracks how often the class appears in training: 82.7% for ImageNet classes seen more than 10,000 times, 3.0% for classes seen fewer than 10 times (Spearman 0.76) — [Zhang et al.](https://arxiv.org/abs/2405.18415)
- [S] The data template matters little. Caption-style data that contains the class name gives Flowers/Cars/Caltech 92.0/85.4/95.7, against 97.6/90.4/97.5 with classification templates — [Zhang et al.](https://arxiv.org/abs/2405.18415)
- [S] Forgetting risk: fine-tuning on ImageNet alone dropped ImageWikiQA from 38.0 to 30.6. Mixing classification data into general training raised it by 11.8% — [Zhang et al.](https://arxiv.org/abs/2405.18415)
- [S] Scoring every class by likelihood (not available under fixed greedy decoding) lifts LLaVA's ImageNet accuracy from 22.8 to 35.3, and to 47.6 with CFG. This shows decoding, not knowledge, is the bottleneck — [Zhang et al.](https://arxiv.org/abs/2405.18415)
- [M] Qwen2-VL-2B few-shot classification, averaged over 11 datasets: 62.21 zero-shot, 70.65 SFT, 81.25 RL with thinking, 84.39 RL without thinking using an exact-match ("equality") reward. Open-set (free-form) classification rose from 52.63 to 74.40. Their closed-form setting listed 40% of the labels as choices — [Li et al., NeurIPS 2025](https://arxiv.org/abs/2503.16188)
- [M] Across 21 VLMs in the MMBU paper, the mean closed-minus-open F1 gap is 0.241 for ungrounded classification, 0.245 for segmentation-derived grounded classification, 0.077 for detection-derived grounded classification and 0.040 for detection. The best open-weight open-format ungrounded F1 is 0.111 (Qwen3-VL-32B) — [MMBU paper](https://arxiv.org/abs/2606.06696)
- [M] Open-ended hard-set accuracy (single pass): Opus-5.5 0.370 public / 0.336 private; Qwen3.8-27B 0.197 / 0.174 — [MMBU paper](https://arxiv.org/abs/2606.06696)
- [M] Without the image, Qwen3-VL-32B's open-VQA F1 falls from 0.117 to 0.016, so language priors alone do not solve open-ended items — [MMBU paper](https://arxiv.org/abs/2606.06696)

#### Label-space conditioning, recitation, generate-then-select
- [S] A closed-world label list in the prompt helps LLaVA-1.5-7B on Caltech: 47.1 rises to 62.1 (random order) or 70.5 (fixed order). It hurts BLIP2-2.7B: 46.9 falls to 22.3 (random order), and to 16.1 with "let's think step by step" added — [Zhang et al.](https://arxiv.org/abs/2405.18415)
- [S] Shrinking the candidate set from 100 classes to 2 narrows the LLaVA-vs-CLIP gap on ImageNet from 46 to 6 points — [Zhang et al.](https://arxiv.org/abs/2405.18415)
- [M] Qwen2.5-VL-7B on fine-grained datasets: answering freely and then extracting the label beats constrained label output by 16.97 points on average over 7 datasets (56.41 vs 39.45). Appending the full class list hurt: 41.0% against 63.4% on a CUB gull subset — [nlg2choice](https://arxiv.org/abs/2510.14885)
- [M] 34.64% of free-form answers name a class outside the label schema, yet 70.75% of those name a real entity that maps to a schema class. Errors become near misses: genus-level accuracy on misclassified items rose 17.9 points for Qwen2.5-VL and 23.9 for Llama — [nlg2choice](https://arxiv.org/abs/2510.14885)
- [M] Recitation-augmented generation (recite from memory, then answer) improves closed-book QA, but the headline gains use 20 sampled recitations plus majority vote. Examples: UL2-20B TriviaQA EM 48.73 → 53.42 (20 paths) but only 48.42 → 49.75 with 5 paths (5-seed means); PaLM-62B NQ 25.76 → 28.70. 21–22% of errors never recite the answer at all — [RECITE, ICLR 2023](https://arxiv.org/abs/2210.01296)
- [M] Splitting classification into a coarse-to-fine decision tree consistently underperforms flat zero-shot classification. GPT-4o: MNIST 91.5 → 34.6, GTSRB 65.97 → 50.10. Qwen-VL: MSCOCO 71.03 → 38.79. Errors made at upper nodes propagate down, and adding class descriptions for many classes did not help (multi-call setup) — [Elmansoury et al.](https://arxiv.org/abs/2509.09732)
- [M] In open-ended VQA built from classification datasets, models often answer one level too coarse ("dog" for "Newfoundland dog"). A follow-up question based on the label hierarchy improves accuracy by 32% on average; this needs a second turn, which our protocol does not allow — [Ging et al., ICLR 2024](https://arxiv.org/abs/2402.07270)

#### Judge behaviour on synonyms, specificity and near misses
- [M] On VQAv2, GPT-4 as judge correlates with human correctness at 0.972 (10-shot) and 0.947 (0-shot); "Contains" scores 0.906 and exact match 0.525 — [Ging et al.](https://arxiv.org/abs/2402.07270)
- [M] A text-only judge (sees question, reference and answer, no image) matched humans with 97.6% precision and 95.5% recall (κ 0.917). 21–48% of exact-match "errors" on text-rich benchmarks were semantically correct. A second judge agreed on only 89.5% of items (κ 0.76), and benign prompt rewrites flipped 6–23% of item outcomes — [Ye et al. 2026](https://arxiv.org/abs/2607.10240)
- [M] GPT-4 judges are not reliably sensitive to specificity: they accepted "Central Germany" for "Western Europe" and "2018" for "March 25, 2018". Open-source judges give many false positives — [PEDANTS](https://arxiv.org/abs/2402.11161)
- [S] Reference-based LLM judges can be fooled by content-free "master keys" such as ":", "Thought process:" or "Solution". Mean false-positive rates: Qwen2.5-72B 66.8%, GPT-4o 14.6%, Claude-4 12.4% (worst 57.7%), GPT-o1 6.0% — [One Token to Fool LLM-as-a-Judge](https://arxiv.org/abs/2507.08794)
- [M] The MMBU paper's open-ended judge must apply "strict biomedical equivalence, including explicit checks for negation, laterality, severity, uncertainty, and diagnostic specificity". Hard-set and full-context results are judged by Claude Sonnet-5 — [MMBU paper](https://arxiv.org/abs/2606.06696)
- [M] MMBU full-context questions are written from metadata (specimen type, modality, stain or contrast, preparation, anatomical site). They avoid disease names, malignancy terms and acronyms. Full context helped open grounded classification more than closed classification for GPT-5.4-mini, but not uniformly across tasks — [MMBU paper](https://arxiv.org/abs/2606.06696)

### Inferences
- **Technique 1 (highest value; feasibility high; confidence high): exact-string SFT.**
  - Every classification row targets the exact dataset-native label string, with question text that mimics MMBU full-context prompts and is built from our own training-source metadata.
  - Upsample tail labels so every label gets many exposures. Per-label exposure count is the decisive variable (Zhang et al.), not the template.
  - Keep a general-data mix in training to avoid forgetting.
  - Expected gain: the largest of any option. The ImageNet in-distribution jump from 22.8% to 85.7% is an upper-bound illustration, not a forecast.
- **Specificity.** Train at each source dataset's native granularity. Never train toward synonyms, parent classes or harmonized cross-dataset names; keep "MEL" where that dataset uses "MEL".
  - The judge sees the label set. An output that matches one label exactly leaves nothing to interpret.
  - A near-miss string that fits two labels, such as an unqualified grade among graded labels, fails gate 1 or gate 2. Ordinal and compound labels like "interphase (G2)" are the riskiest.
- **Synonym-aware training without ambiguity.** Put synonyms and expansions on the question side (or in a short rationale, if one is used), never as alternative answer targets. The model learns to recognize variants but always emits the canonical string.
- **Label-space conditioning.** The hidden prompts have no options. The full-context text is the only legitimate signal of which dataset's label set applies, so train with that template style. Mixing vocabularies across datasets that share the same context is the main failure mode to check on an internal held-out split.
- **Recite-then-answer in thinking (feasibility low to medium; evidence indirect and mixed).** Treat as a small, optional A/B experiment, not a pillar.
  - Against it: RECITE's gains come mostly from multi-path voting, which is not allowed. Label lists in context hurt the weaker models (BLIP2-2.7B; Qwen2.5-VL-7B on gulls). Tree decomposition hurt. The 0.8B model loops in thinking mode (Section 4).
  - If tried: use a fixed, trained format with at most about 8 candidates and at most about 60 tokens. Build candidate lists from training-source label sets, never from dev. Expected effect: unknown, plausibly ±2 points, with a format-failure risk.
- **No-thinking RL with an exact-match reward on training data (feasibility medium).** At 2B this gave about +3 points over thinking-RL and +13.7 over SFT in a few-shot regime, so gains are smaller with large SFT data. Cost is modest: 94 minutes against 1,587 with thinking for ImageNet at 2B on 8×A100. The reward must be verifiable exact match against training labels.
- **Gaming flags (do not do):**
  - (a) Multiple labels or "X or Y" hedges in the final JSON: fails gate 1 and breaks the team rule.
  - (b) Deliberately coarser labels "to be safe": fails gate 2 and is a metric game.
  - (c) Judge-directed text in the answer ("Correct answer:", reasoning openers, label-set dumps): exploits master-key behaviour.
  - (d) RL against an LLM-judge reward, especially a Claude-family one: optimizes toward grader quirks.
  - (e) Building label vocabularies or candidate lists from MMBU-public/dev: denylisted.

### Gaps
- No study tests self-recited candidate lists inside a single greedy pass for VLMs of 2B or less.
- Single-path (greedy) RECITE gains are not reported.
- No public data on how Claude Sonnet 5 treats near-miss biomedical labels: ordinal grades, cell-cycle subphases, compound anatomy+finding strings.
- How much the hidden-set judge's label set disambiguates synonyms is undocumented beyond the brief.

## 2. Region-grounded classification with visual prompts (mask/box overlays), several marked regions and multi-label answers

### Takeaway
Overlays drawn directly onto the image work with stock architectures, but small models perceive filled masks poorly: about 52–56% at 1–3B zero-shot, against about 80–85% for boxes and contours. Describing the overlay in the instruction is worth up to about 29 points on masks for large models. Training on randomized overlay renderings, plus SoM-style "list items one by one" data for several regions, is cheap and well motivated. Overlay style and wording must never be tuned on the dev set.

### Cited Findings
- [M] ViP-LLaVA alpha-blends prompts onto the RGB image (α in [0.5, 1]) with randomized colour, thickness and transparency, across 8 prompt types (rectangle, ellipse, point, triangle, mask, mask contour, arrow, Bézier scribble). It trained on 520k region-level samples and generalizes to unseen thicknesses and human-drawn prompts. ViP-Bench scores for the 7B model: 48.4 (box) / 48.3 (human-drawn) — [ViP-LLaVA, CVPR 2024](https://arxiv.org/abs/2312.00784)
- [M] Overlays do not destroy image information: VCR accuracy is 82.47% with overlaid tokens only, against 81.63% when original and overlaid tokens are both given. Multi-layer features lift Visual7W from 82.44 to 86.04 (architectural, for mechanism only) — [ViP-LLaVA](https://arxiv.org/abs/2312.00784)
- [M] VP-Bench (28 MLLMs, 8 shapes, 355 attribute combinations), mean perception accuracy by shape: box 87.49, tag 85.26, oval 85.02, contour 85.00, arrow 79.66, mask 69.88, scribble 69.39, point 67.22. Qwen2.5-VL-3B scores box 85.41, contour 80.18, mask 52.18; InternVL3-1B scores mask 56.00 — [VP-Bench, AAAI 2026](https://arxiv.org/abs/2511.11438)
- [M] Contrast-colour, medium-thickness boxes were the best combination for more than half of the models. Thin-to-medium lines beat thick ones, and models are especially sensitive to red — [VP-Bench](https://arxiv.org/abs/2511.11438)
- [M] Describing the prompt shape in the instruction raised mask accuracy from 50.77 to 80.01 (InternVL3-78B) and from 41.38 to 68.68 (Qwen2.5-VL-72B). For points it gave +12.38 (InternVL3-78B) but −3.05 (Qwen2.5-VL-72B) — [VP-Bench](https://arxiv.org/abs/2511.11438)
- [M] Training on visual-prompt data alone had no clear downstream benefit. ViP-LLaVA-7B raised Stage-1 perception from 64.33 to 73.01 over LLaVA-1.5-7B, but lost 2.88 and 3.25 points on two downstream tasks; ViP-LLaVA-13B regressed. Visual vs text spatial prompts for Qwen2.5-VL-72B: 75.55 vs 74.73 on average, 43.80 vs 39.20 on medical image analysis (SZ-CXR, Gleason2019) — [VP-Bench](https://arxiv.org/abs/2511.11438)
- [M] In medical spatial grounding (MIS-Ground), points, boxes or masks added only +2.97, +2.33 and +2.52 points over a 57.6% baseline. Where they conflicted with anatomical priors, points and boxes hurt by −13.33 and −9.22. 2–4B models often failed to give validly formatted answers — [MIS-Ground, MICCAI 2026](https://arxiv.org/abs/2603.14579)
- [M] Open MLLMs do not read Set-of-Mark tags out of the box: LLaVA-1.5 lists more items than there are tags and misassigns them. "List items one by one" training with 10k tagged images already beats zero-shot GPT-4V on tag listing, and 50k → 100k adds little. 13B learns this better than 7B. 30k SoM samples improved 7 general benchmarks even without tags (LLaVA-1.5-7B MM-Vet 30.5 → 33.3) — [SoM-LLaVA, COLM 2024](https://arxiv.org/abs/2404.16375)
- [M] Medical region identification is a training-data problem. MedRegA (34B) reaches 66.24% region-to-text accuracy where untrained medical MLLMs score at most 1.88%; regions are given as normalized [0, 1000) text boxes. In multi-region detection, recall exceeds precision because the model outputs fewer boxes than it should — [MedRegA, ICLR 2025](https://arxiv.org/abs/2410.18387)
- [M] "Regional CoT" (detect relevant regions first, then answer) raised VinDr-SpineXR multi-label F1 to 61.75%, +31.59 over the same model without it. It appears to be a two-step pipeline, not verified as single-pass — [MedRegA](https://arxiv.org/abs/2410.18387)
- [M] MMBU marks the region for grounded classification with "boxes and mask overlays". Segmentation-derived grounded classification has the largest closed-open gap (0.245) — [MMBU paper](https://arxiv.org/abs/2606.06696)

### Inferences
- **Technique (feasibility high): overlay randomization.**
  - Render overlays for mask- and box-grounded training rows in our own code with randomized styles: colours including red, green, blue and yellow; line width scaled to image size; contour-only vs translucent fill (α about 0.3–0.6) with and without an outline.
  - The goal is robustness to whatever renderer the organizers used, without ever looking at their rendered images.
- **Mask-perception curriculum.** Masks are the weakest overlay for small models, and mask-grounded rows are 15.2% of the hidden set.
  - Add a cheap auxiliary curriculum: "which structure is marked", plus SoM-style listing of several marked regions.
  - SoM-LLaVA suggests about 10–30k samples suffice to learn the mark-to-object association. Expected effect: uncertain, plausibly several points on mask-grounded rows.
- **Instruction wording.** Organizers fix the prompts. Training questions should mention the overlay in varied paraphrases ("outlined region", "highlighted/filled region", "region in the box") so the model does not depend on one wording.
  - VP-Bench's +27–29 points shows that the description matters, but the hidden wording is unknown and must not be inferred from dev rows.
- **Several regions and multi-label.**
  - Box-grounded: one label per row (team rule).
  - Where a source dataset has several masks per image, train with one fixed-order "list items one by one" output during auxiliary training, but keep the evaluation-style rows single-label unless the source label is a set.
- **Do not rely on Regional CoT inside one generation without testing.** It is unverified as single-pass and would add box-generation tokens and risk.
- **Gaming flags:**
  - Choosing overlay colours, widths or wording to match the public dev set or the quarantine: prohibited, this is tuning on the evaluation set.
  - Several labels for one region as a hedge: fails gate 1.

### Gaps
- The organizers' exact overlay style (colour, width, fill alpha, contour vs fill) and the region wording in the fixed prompts are not documented beyond "boxes and mask overlays". Correctly, we did not inspect data.
- No study measures mask-overlay robustness for models under 1B after fine-tuning.
- Whether any hidden mask-grounded rows need multi-label answers is unknown.

## 3. Detection with absolute pixel [x, y, w, h] outputs in Qwen-family native-resolution models

### Takeaway
MMBU wants unnormalized [x, y, w, h] in the original input image. Qwen3.5 most likely defaults to JSON `bbox_2d` with xyxy order and (as in Qwen3-VL) a 0–1000 normalized grid. Zero-shot, open models "silently keep" their trained convention, and asking Qwen3.5 for xywh drops F1@0.5 from 77.7 to 17.4. So the fine-tune must make original-pixel xywh the model's native convention. That is learnable without custom code only while the processor does not rescale the image beyond 32-px rounding. Hungarian-matched rewards plus an over-count penalty is the best-documented RL recipe.

### Cited Findings
- [S] Qwen2.5-VL represents boxes and points in absolute pixel coordinates of the input image so the model "learn[s] scale information inherently". Inputs are resized to multiples of 28 (patch 14, 2×2 merge) — [Qwen2.5-VL report](https://arxiv.org/abs/2502.13923)
- [S] Qwen3-VL moved to normalized [0, 1000] coordinates to be robust to resolution and aspect ratio; Qwen2-VL used normalized [0, 1000) — [Qwen3-VL report](https://arxiv.org/abs/2511.21631); [Qwen2-VL report](https://arxiv.org/abs/2409.12191)
- [S] Qwen3.5-0.8B's processor (Qwen3VLProcessor): patch_size 16, merge_size 2, shortest_edge (min pixels) 65,536, longest_edge (max pixels) 16,777,216 — [preprocessor_config.json](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/preprocessor_config.json)
- [S] The Qwen3.5-0.8B model card does not state the grounding coordinate convention — [Qwen3.5-0.8B card](https://huggingface.co/Qwen/Qwen3.5-0.8B)
- [M] FindIt: Qwen3.5 (9B) defaults to JSON key `bbox_2d` with xyxy order. Pascal single-label F1@0.5, xyxy vs xywh: 77.7 vs 17.4 (JSON) and 64.8 vs 16.5 (text); multi-label JSON 80.0 vs 18.3. Qwen3-VL's mIoU drops from 60.9 to 24.4. Qwen3.5 scores 0 F1 with any JSON key other than `bbox_2d`. Open models "silently keep the coordinate convention they were trained on" — [FindIt](https://arxiv.org/abs/2606.04282)
- [M] FindIt parses the Qwen3-VL family (and InternVL3, GLM-4.6V, Gemma-4, Gemini) on a 1000×1000 normalized grid, and Qwen2.5-VL, GPT and Claude as pixels. Qwen3.5 is not named in that sentence — [FindIt](https://arxiv.org/abs/2606.04282)
- [M] Thinking hurts detection format adherence. On instance detection, Qwen3.5-Thinking's xyxy-text format adherence is 54.3% against 99.6% without thinking, and average F1 is 34.8 against 36.2 — [FindIt](https://arxiv.org/abs/2606.04282)
- [S] Small-model baselines:
  - Qwen3.5-0.8B: RefCOCO-avg 79.3 (thinking) / 77.8 (non-thinking); ODinW-13 31.6 / 33.2. Qwen3.5-2B: ODinW-13 35.9 / 40.5 — [Qwen3.5-0.8B card](https://huggingface.co/Qwen/Qwen3.5-0.8B)
  - Qwen3-VL-2B: RefCOCO-avg 84.8 / 85.6; ODinW-13 36.0 / 43.4 (thinking / instruct) — [Qwen3-VL](https://arxiv.org/abs/2511.21631)
  - Qwen2.5-VL-3B: RefCOCO val 89.1; ODinW 37.5 — [Qwen2.5-VL](https://arxiv.org/abs/2502.13923)
- [M] RL for detection (Qwen2.5-VL-3B): COCO val AP rose from 16.1 to 31.9 (AP50 23.7 → 46.7). Without bipartite (Hungarian) reward matching it reached 23.5 AP, and SFT alone 25.9. Adding an F1/recall reward lifted AP from 20.2 to 27.6 in a 10k-sample ablation. Boxes were [x1, y1, x2, y2] — [Perception-R1](https://arxiv.org/abs/2504.07954)
- [M] Detection RL rewards hacking: with a plain AP/mAP reward the model emits redundant and duplicated boxes and scores only 11.8 mAP. A count penalty, min(1, GT count / predicted count) × mAP, reached 21.1 mAP on COCO-filtered for Qwen2.5-VL-3B (base 14.2, SFT 17.8) — [VLM-R1](https://arxiv.org/abs/2504.07615)
- [M] Pix2Seq:
  - Random object order in target sequences gives the best AP and AR@100, beating area, distance-to-origin and class orderings; about 1 px per coordinate bin is enough.
  - Adding noise objects to training sequences raised AR@100 from 55.4 to 61.6.
  - Larger fine-tuning inputs raise AP: R50 39.1 → 41.7 → 42.6 at 640, 1024 and 1333 px.
  - [Pix2Seq, ICLR 2022](https://arxiv.org/abs/2109.10852)
- [M] MMBU detection answers are "non-normalized bounding-box coordinates in [x, y, width, height] format for the associated input image", correct at IoU ≥ 0.5. Full-context open-format detection: Opus-5.5 0.243, GPT-6-Astra 0.296, Qwen3.8-27B 0.013 — [MMBU paper](https://arxiv.org/abs/2606.06696)
- [M] Medical text-to-region detection is hard even at 34B: MedRegA IoU 23.43, region-level F1 38.24 — [MedRegA](https://arxiv.org/abs/2410.18387)

### Inferences
- **Format fix by SFT (feasibility high; impact high).** The target differs from the likely prior on three axes: scale (pixels vs 0–1000), order (xywh vs xyxy) and probably the JSON key or schema.
  - Zero-shot format mismatch alone costs about 60 F1 points (FindIt), so detection SFT must make the MMBU format the only convention the model emits.
  - Use one fixed schema and plenty of examples: thousands of images, spanning many image sizes.
  - Do not compute xyxy in thinking and convert to xywh: that relies on 0.8B arithmetic, loops and format adherence.
- **Knowing the image size without custom code.** Each LLM token covers 32×32 px (patch 16 × merge 2), and image sides are rounded to multiples of 32.
  - For any image whose area lies between 65,536 and 16,777,216 px, the token grid encodes the original W×H to within about ±16 px. The model can then learn original-pixel outputs, which is exactly why Qwen2.5-VL's absolute-coordinate design worked.
  - Images below min_pixels are upscaled to a fixed area, and images above max_pixels are downscaled. In both cases the grid no longer reveals the original size, so absolute coordinates fall back on dataset-specific size priors.
  - Do not raise min_pixels above the smallest common detection-image area in training data without measuring the detection cost (see Section 5).
  - Confidence: medium. This is reasoning from the processor config and the Qwen2.5-VL design; verify empirically.
- **Multiple instances.**
  - Train with random instance order each epoch (Pix2Seq) and at most 10 boxes, never more than the ground-truth count (team rule).
  - For RL, use a Hungarian-matched IoU reward plus an over-count penalty (VLM-R1). That penalty is also what makes RL compliant: it stops box spamming.
  - Feasibility: medium. It needs reward code and about 1–2 days of compute at 0.8B.
- **Expected levels.** Untuned 0.8B ODinW-13 mAP is about 32–33. An RL-tuned 3B reaches COCO AP 31.9 (AP50 46.7). MMBU's "any box with IoU ≥ 0.5" criterion is more lenient than AP. Our 0.279 dev aggregate is already above the paper's frontier full-context numbers, though subsets and protocols differ, so the two are not comparable.
- **Gaming flags:**
  - Emitting more boxes than the model believes are present: the max-IoU hit metric rewards spamming, and VLM-R1 shows RL finds this exploit. Prohibited by team rule.
  - Choosing min_pixels/max_pixels on the public dev set: prohibited.

### Gaps
- Qwen3.5's native grounding convention (0–1000 vs pixels) is undocumented. Probe the base model on our own, non-denylisted images.
- Whether the organizers' fixed prompts state the image width and height is unknown; if they do, absolute coordinates become much easier.
- No published xywh-vs-xyxy comparison after fine-tuning; FindIt is zero-shot only.
- No published detection results after fine-tuning for medical models under 1B.

## 4. Thinking / chain-of-thought inside one greedy generation for VLMs of 2B or less

### Takeaway
At 2B or less, explicit thinking does not help perception, classification, grounding or detection, and usually hurts. Six independent sources agree: Perception-R1, To-Think-or-Not, Med-R1, More-Thinking-Less-Seeing, nlg2choice and the Qwen3/3.5 model tables. Qwen3.5-0.8B is non-thinking by default and loops in thinking mode. Default to direct JSON answers. Use short trained rationales only where counting-like reasoning clearly needs them, and only after held-out validation shows no truncation.

### Cited Findings
- [S] Qwen3.5-0.8B "operates in non-thinking mode by default" and "is more prone to entering thinking loops compared to other Qwen3.5 models", which can stop it from ending generation — [Qwen3.5-0.8B card](https://huggingface.co/Qwen/Qwen3.5-0.8B)
- [S] Qwen3.5-0.8B card, thinking vs non-thinking: RefCOCO-avg 79.3 vs 77.8; ODinW-13 31.6 vs 33.2; CountBench 77.0 vs 68.6; OCRBench 74.5 vs 79.1; MMMU 49.0 vs 47.4; MMBench 69.9 vs 68.0 — [Qwen3.5-0.8B card](https://huggingface.co/Qwen/Qwen3.5-0.8B)
- [S] Qwen3-VL-2B Thinking vs Instruct: OCRBench 792 vs 858; ODinW-13 36.0 vs 43.4; RefCOCO 84.8 vs 85.6; CountBench 84.1 vs 88.4; but MMMU 61.4 vs 53.4 and MathVista 73.6 vs 61.3 — [Qwen3-VL](https://arxiv.org/abs/2511.21631)
- [M] Perception-R1 ablation, adding a thinking process: RefCOCO 89.1 → 75.1; PageOCR 95.7 → 77.3; Pixmo-Count 78.1 → 74.9; COCO AP 28.1 → 25.7 — [Perception-R1](https://arxiv.org/abs/2504.07954)
- [M] At 2B, RL without thinking beat RL with thinking on 10 of 11 classification datasets (+3.14 on average) and on CVBench (76.76 vs 70.36), with about 4× less training time. 2B models converge to trivial reasoning. Thinking helped only 7B math (MathVista 64.6 vs 59.1). Answers inside the thinking were sometimes inconsistent with the final answer — [Li et al.](https://arxiv.org/abs/2503.16188)
- [M] Medical VQA across 8 modalities, no-think beats think: Qwen2-VL-2B 72.49 vs 69.91; Qwen2.5-VL-3B 72.57 vs 71.14 (think-after-answer 71.62). Evidence only: this is built on denylisted OmniMedVQA — [Med-R1](https://arxiv.org/abs/2503.13939)
- [M] Multimodal reasoning models hallucinate more on perception benchmarks than their non-reasoning bases, at both 3B and 7B. Attention to visual tokens falls as reasoning chains get longer, and perception peaks at shorter reasoning lengths than math does — [More Thinking, Less Seeing?](https://arxiv.org/abs/2505.21523)
- [M] Forcing chain-of-thought openers ("Let's think step by step", "First,") cut Qwen2.5-VL-7B fine-grained accuracy by 4.9–18.5 points — [nlg2choice](https://arxiv.org/abs/2510.14885)
- [S] Zero-shot CoT barely moves classification even for GPT-4 (ImageNet 60.6 → 62.2) — [Zhang et al.](https://arxiv.org/abs/2405.18415)
- [M] Thinking lowers detection format adherence for Qwen3.5 (Section 3) — [FindIt](https://arxiv.org/abs/2606.04282)

### Inferences
- **Default (feasibility high): no thinking.** For ungrounded and grounded classification, detection and metadata, train the model to answer directly with the JSON and an empty think block.
  - Evidence of adding thinking at this scale: about −1 to −15 points on perception tasks, plus the risk of loops.
- **Possible exception: counting-like items.** CountBench gains +8.4 from thinking at 0.8B. If hidden rows need enumeration, a short trained rationale (no more than about 64–128 tokens) is worth one A/B test on internal data. Detection itself favours non-thinking.
- **Budget arithmetic.** Answer-only outputs are about 10–40 tokens, trivially within 10 s. Filling 4,096 thinking tokens in 10 s needs a sustained decode of about 410 tok/s or more. A loop that hits the cap without emitting the final JSON scores zero, so any thinking variant must show 0% truncation on held-out data.
- **RL.** If RL is used, prefer no-thinking GRPO with exact-match or IoU rewards. Think-after-answer adds nothing at inference.
- **Gaming.** None inherent. Note that stripped thinking can neither help nor be seen by the judge.

### Gaps
- No study of Qwen3.5-0.8B thinking behaviour after task fine-tuning.
- No latency measurements on the organizers' (unknown) hardware.
- No evidence on short "describe, then name" rationales for models under 1B in biomedical classification.

## 5. Image resolution and visual-token budget (min_pixels / max_pixels, upscaling small images)

### Takeaway
More visual tokens help perception tasks up to a point. In Qwen2-VL, going from 64 to 576 tokens more than doubled InfoVQA, and upscaling small images past min_pixels helped perceptual benchmarks, but extreme upscaling pushed tiny images out of distribution. Qwen3.5-0.8B gives each image at least about 64 tokens (65,536 px). Raising min_pixels moderately for small cell crops and patches is plausible. It must be chosen on internal held-out data and kept identical between training and inference, and it conflicts with absolute-pixel detection on small images.

### Cited Findings
- [S] Qwen2-VL-7B at fixed budgets of 64, 576, 1,600 and 3,136 visual tokens: InfoVQA 28.85 / 65.72 / 74.99 / 77.27; RealWorldQA 56.47 / 65.88 / 69.54 / 70.59; OCRBench 572 / 828 / 824 / 786; MMMU flat (53.3 / 52.8 / 52.9 / 53.4). Native dynamic resolution (1,924 tokens on average): 75.89 / 70.07 / 866 / 53.44 — [Qwen2-VL](https://arxiv.org/abs/2409.12191)
- [S] Upscaling small images to pass a min_pixels threshold improved InfoVQA, HallusionBench and OCRBench. Too high a min_pixels caused a "severe" OCRBench drop because many tiny images became out of distribution. MMMU was unaffected — [Qwen2-VL](https://arxiv.org/abs/2409.12191)
- [S] Qwen3.5-0.8B defaults: one LLM token per 32×32 px (patch 16 × merge 2); minimum 65,536 px (about 64 tokens, e.g. 256×256); maximum 16,777,216 px (about 16,384 tokens) — [preprocessor_config.json](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/preprocessor_config.json)
- [S] For comparison, Qwen2.5-VL resizes to multiples of 28 (patch 14, 4 patches merged into one token) — [Qwen2.5-VL](https://arxiv.org/abs/2502.13923)
- [M] Larger fine-tuning input sizes raise detection AP: Pix2Seq R50 39.1 → 41.7 → 42.6 at 640, 1024 and 1333 px — [Pix2Seq](https://arxiv.org/abs/2109.10852)
- [M] Qwen3-VL attributes its fine-grained perception gains partly to high-resolution training data. Tool-based zooming (not allowed for us) adds about 5 points on V* — [Qwen3-VL](https://arxiv.org/abs/2511.21631)
- [W] Two small-model medical and classification RL studies trained at 328×328 inputs — [Li et al.](https://arxiv.org/abs/2503.16188); [Med-R1](https://arxiv.org/abs/2503.13939)

### Inferences
- **Small crops get few tokens by default.** Crops of 128 px or less are upscaled to about 64 tokens.
  - A moderate rise, e.g. min_pixels about 200k–400k px (about 200–400 tokens), is the change Qwen2-VL's Figure 4 supports; extreme values risk the OOD failure seen on OCRBench.
  - Expected effect: unknown for biomedical crops, plausibly a few points on fine-grained cell and patch classes.
  - Feasibility: medium. It is one config value but needs 1–2 ablation trainings, because training and inference must use the same processor settings.
- **Conflict with detection.** The processor config is global (Section 3). Any image upscaled by min_pixels loses its absolute size, so pixel coordinates become guesses based on dataset priors.
  - Pick min_pixels at or below the smallest common detection-image area in training data.
  - Otherwise weigh the classification gain (68.4% of rows) against the detection loss (7.7% of rows) on internal held-out splits.
- **Latency.** LLM prefill is about area/1024 tokens and the ViT sees about area/256 patches. 1–4k visual tokens should be easily within 10 s at 0.8B, but measure at max_pixels (16k tokens, about 65k ViT patches) on realistic hardware.
- **Gaming flag.** The processor config ships with the model but must never be tuned on the public dev set (rule in brief). Choose values only on training-source held-out splits.

### Gaps
- No published resolution ablation for Qwen3.5 or for biomedical microscopy crops.
- No published latency figures for the Qwen3.5 vision encoder at high token counts.
- MM1, LLaVA-HR and S2-style upscaling evidence was not re-verified in this pass, so it is not cited.

## 6. Metadata prediction (modality, submodality, body part, stain, specimen, domain) against a reference taxonomy

### Takeaway
Treat metadata as structured output with exact taxonomy strings. "Unknown" scores 0, the same as a wrong guess, so always output the best guess. The likely cause of the weakest fields (stain 0.19, specimen 0.06 under our strict matcher) is vocabulary and granularity mismatch rather than vision. The MMBU paper's own example shows specimen values like "Human" while its templates say "human tissue / human fluid / human smear". Taxonomy-aware training cuts cross-branch errors sharply in related medical work.

### Cited Findings
- [M] MMBU annotates up to 13 structured attributes per sample: provenance, dataset name, domain, modality, submodality, stain (when applicable), specimen, specimen subregion, topic, original task description, context, institution and URL. The benchmark spans 11 modalities, 35 submodalities, 20 specimens, 95 regions of interest and 27 domains (grouped into clinical and laboratory) — [MMBU paper](https://arxiv.org/abs/2606.06696)
- [M] Example record: specimen "Human"; body part "Bone"; body subpart "Bone Marrow Smear"; modality "Light Microscopy"; submodality "Brightfield Microscopy"; stain "May-Grünwald-Giemsa/Pappenheim" — [MMBU paper](https://arxiv.org/abs/2606.06696)
- [M] The modality names in the paper's figure legend: clinical_photography, ct, digital_pathology, electron microscopy, endoscopy, fluorescence microscopy, light microscopy, mri, optical_imaging, ultrasound, xray — [MMBU paper](https://arxiv.org/abs/2606.06696)
- [M] Full-context templates describe specimen type with examples such as "human tissue, human fluid, human smear". This differs in granularity from the record example above — [MMBU paper](https://arxiv.org/abs/2606.06696)
- [M] Zero-shot VLMs misalign with medical taxonomies: cross-branch "catastrophic abstraction errors" of 19.5% (MedSigLIP) and 11.6% (BiomedCLIP). Taxonomy-aware fine-tuning cut these to 1.6% at F1 21.17. Plain in-domain fine-tuning reached F1 24.38 but left 35.6% catastrophic errors — [Schaper et al., ISBI 2026](https://arxiv.org/abs/2601.14827)
- [M] Free-form outputs drift off-schema (34.6%) but are usually resolvable, and their errors fall nearby in the hierarchy (same genus) — [nlg2choice](https://arxiv.org/abs/2510.14885)
- [S] How often a label string appears in training determines whether the model emits it — [Zhang et al.](https://arxiv.org/abs/2405.18415)

### Inferences
- **Technique (feasibility high; probably the best return per day for metadata fields).**
  - Add a dedicated image-only metadata task: one JSON per image with every field filled with an exact reference-vocabulary string.
  - Take values from our own training sources' metadata, mapped onto the field vocabulary described in the MMBU paper.
  - There are no tools at inference, so the canonical strings must come out of the model itself, not out of post-processing.
- **Hierarchical consistency.** Make fields agree with each other in the training data: submodality implies modality; stain only for pathology and microscopy, with the reference "not applicable" convention, if one exists, everywhere else; body subpart implies body part.
  - This mirrors taxonomy-aware alignment and avoids cross-branch errors. Per-field credit means getting the coarse field right still scores even if the fine field misses.
- **Always answer.** "Unknown" scores 0, the same as a wrong value, so emitting the most probable value always weakly dominates. When the image is ambiguous, the trained prior conditioned on modality (e.g. the dominant stain for brightfield histology) is a legitimate best estimate, not gaming.
- **Diagnosing stain and specimen.**
  - Check whether training targets use the reference granularity: organism ("Human") vs preparation ("human smear") vs tissue type.
  - Check stain naming: compound names like "May-Grünwald-Giemsa/Pappenheim", "H&E" vs "hematoxylin and eosin".
  - Low strict-match scores with plausible free-text predictions point to vocabulary mismatch.
- **Compliance flag.** Aligning outputs to the field vocabulary published in the MMBU paper is matching a documented output format. Confirm against docs/compliance.md or office hours, and never take vocabularies from dev-set metadata.

### Gaps
- Pass 2's exact matching rules (case, punctuation, synonym handling, whether an LLM judge is involved) and the full stain and specimen vocabularies are not public in the paper.
- The specimen field's granularity is ambiguous: "Human" vs "human tissue/fluid/smear".
- No paper evaluates generative VLMs on multi-field biomedical metadata prediction against a fixed taxonomy.
