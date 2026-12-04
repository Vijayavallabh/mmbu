# MMBU Track 3 moonshot strategy: biomedical VLM landscape, MMBU failure modes, and transferable recipes (as of 2026-12-04)

Evidence tags: **[S]** primary source with a controlled comparison or a broad multi-model evaluation; **[M]** primary preprint, single study, narrow setting or self-reported numbers; **[W]** web-search summary, secondary page, or values parsed from figure text. Everything about MMBU, GMAI-MMBench, OmniMedVQA, Micro-Bench and MicroVQA comes from paper text only. No benchmark data, organizer website or visualization file was opened, and no benchmark questions, options or answers are reproduced. Our own team numbers were kept out of every search query.

## 1. Best small (≤4B) and mid-size biomedical VLMs as of late 2026: data, training stages, results, and which ingredients mattered

### Takeaway
No open biomedical VLM handles MMBU-style open-ended perception well. In the MMBU paper every open-weight model is at or below 0.111 open-ended ungrounded micro-F1 and near zero on open detection, and only OctoMed-7B and MedGemma-4B consistently beat their own bases. Across the strongest 2025–2026 recipes (OctoMed, Hulu-Med, Sage-Med, Lingshu, MedGemma 1/1.5), the levers that held up in ablations were:
- training data that matches the evaluated task format (classification data for classification);
- broad modality coverage;
- keeping medical text and general-domain data in the mix;
- class balancing;
- synthetic long captions and CoT;
- staged alignment;
- RL only after a strong SFT stage (gains small and task-dependent).

### Cited Findings

#### How the named models fare on MMBU itself (MMBU paper Table 2, micro-F1, 21 models)
- Open-ended ungrounded classification F1 (closed F1 in parentheses): Opus-5 0.128 (0.478); Qwen3-VL-32B 0.111 (0.350), the best open-weight open score; InternVL3.5-8B 0.110 (0.381); Qwen3-VL-8B 0.088 (0.321); OctoMed-7B 0.086 (0.351); OctoMed-2-8B 0.081 (0.342); Qwen3-VL-4B 0.079 (0.293); Lingshu-32B 0.061 (0.333); Lingshu-7B 0.047 (0.150); Qwen2.5-VL-7B 0.043 (0.249); Gemma-3-4B 0.042 (0.296); MedGemma-1.5-4B 0.042 (0.278); MedGemma-4B 0.041 (0.317); Qwen2.5-VL-3B 0.025 (0.109); LLaVA-Med-7B 0.018 (0.157). The random closed baseline is 0.199. [S] — [MMBU, arXiv 2606.06696](https://arxiv.org/abs/2606.06696)
- Open-ended object detection F1 (IoU ≥ 0.5): Opus-5 0.143; Qwen2.5-VL-32B 0.047; Gemma-3-4B 0.025; MedGemma-4B 0.018; Qwen2.5-VL-3B 0.017; Qwen2.5-VL-7B 0.012; OctoMed-7B 0.009; OctoMed-2-8B 0.006; Lingshu-32B 0.004; Qwen3-VL-32B 0.003; Qwen3-VL-4B and Qwen3-VL-8B 0.001; MedGemma-1.5-4B 0.000. [S] — [MMBU](https://arxiv.org/abs/2606.06696)
- Grounded classification from segmentation masks: in the closed format MedGemma-4B leads open-weight models (0.402; Opus-5 0.418). In the open format everyone collapses (Opus-5 0.086, Qwen3-VL-32B 0.082, MedGemma-4B 0.043). [S] — [MMBU](https://arxiv.org/abs/2606.06696)
- Medical model vs its base, head-to-head on MMBU:
  - MedGemma-4B: 18.7% wins / 13.4% losses. OctoMed-7B: 15.5% / 9.9%. Lingshu-32B: 13.8% / 12.4%. Ties dominate.
  - "Only about half of the adapted models outperform their base counterparts."
  - "Only OctoMed-7B and MedGemma-4B consistently exhibit improvements" across domains.

  [S] — [MMBU](https://arxiv.org/abs/2606.06696)
- Transfer from legacy benchmarks: every adapted model improves on PathVQA, VQA-RAD and SLAKE, but "OctoMed improves on both; MedGemma improves on legacy benchmarks but remains flat on MMBU; and Lingshu models improve on legacy benchmarks but degrade on MMBU". [S] — [MMBU](https://arxiv.org/abs/2606.06696)
- Across the plotted pairs, a larger medical training set goes with a higher win rate over the base (y = 0.20x + 9.74, R² = 0.41). The paper stresses this is observational. [M] — [MMBU](https://arxiv.org/abs/2606.06696)

#### MedGemma 4B (Google; report v4, Apr 2026) and MedGemma 1.5 4B (Jan 2026)
- The base is Gemma 3 4B. The vision encoder, MedSigLIP, is SigLIP-400M fine-tuned on more than 33M medical image–text pairs (635k across modalities plus 32.6M histopathology patches). Medical data was mixed at only 2% weight with the original WebLI data to retain general performance. [S] — [MedGemma report](https://arxiv.org/abs/2507.05201)
- The multimodal decoder was continually pretrained from Gemma 3 pretrained checkpoints, with medical image data at 10% weight, for about 5 epochs of the medical mixture. The checkpoint was chosen on CXR report generation and on radiology, dermatology and ophthalmology VQA validation sets. [S] — [MedGemma report](https://arxiv.org/abs/2507.05201)
- Post-training combined text distillation from a large instruction-tuned teacher with RL: "For multimodal training, we found that RL enables better generalization compared to supervised fine-tuning, so all multimodal post-training was performed via RL." [M: stated; no ablation table in the excerpt read] — [MedGemma report](https://arxiv.org/abs/2507.05201)
- Data-hygiene choices:
  - PathVQA and MedVQA were removed for data-quality issues.
  - PAD-UFES-20 was excluded from post-training.
  - Only single-panel PMC-OA images were used.
  - CT slices were encoded as three windows in the RGB channels (bone/lung, soft tissue, brain).
  - Input was 896×896, though "many medical vision tasks worked reasonably well at 448×448".

  [S] — [MedGemma report](https://arxiv.org/abs/2507.05201)
- Gains over Gemma 3 4B:

  | Benchmark | MedGemma 4B | Gemma 3 4B |
  |---|---|---|
  | SLAKE token-F1 | 72.3 | 40.2 |
  | VQA-RAD | 49.9 | 33.6 |
  | MedXpertQA-MM | 24.4 | 22.3 |
  | PathMCQA | 69.8 | 37.1 |
  | US-Derm MCQA | 71.8 | 52.5 |
  | EyePACS | 64.9 | 14.4 |
  | CheXpert (OOD) macro-F1 | 48.1 | 32.6 |

  [S] — [MedGemma report](https://arxiv.org/abs/2507.05201)
- MedGemma 1.5 4B (released 2026-01-13) adds 3D CT/MRI volumes, whole-slide pathology, longitudinal CXR and anatomical localization. Over MedGemma 1 it reports 3D MRI condition classification up 11 points and 3D CT up 3 points; the model card says 2D image interpretation improved only modestly. [W: search summary of these pages] — [Google Research blog](https://research.google/blog/next-generation-medical-image-interpretation-with-medgemma-15-and-medical-speech-to-text-with-medasr/); [model card](https://developers.google.com/health-ai-developer-foundations/medgemma/model-card); [arXiv 2604.05081](https://arxiv.org/abs/2604.05081)
- On MMBU, MedGemma-1.5-4B sits slightly below Gemma-3-4B on most closed scores. The exception is detection-derived grounded classification (0.204 vs 0.183). Its open detection score is 0.000. [S] — [MMBU](https://arxiv.org/abs/2606.06696)

#### OctoMed-7B (Microsoft Research / UW-Madison, Nov 2025)
- Training setup: Qwen2.5-VL-7B-Instruct, fully fine-tuned with SFT only (3 epochs, lr 5e-5, batch 512).
- Data: 8,095,571 instances (3,687,105 vision-language and 4,408,466 text-only), 494,328 unique images and 1.81M unique questions. Mean CoT length is 840 tokens.
- Traces were distilled from DeepSeek-R1 and GPT-4o, keeping only those whose final answer was correct (rejection sampling).

  [S] — [OctoMed](https://arxiv.org/abs/2511.23269)
- Images were capped at 262,144 pixels (512×512) with smart-resize. Classification tasks used stratified sampling to balance classes. Training text was deduplicated against tests with 16-gram matching, and images with exact hashing. [S] — [OctoMed](https://arxiv.org/abs/2511.23269)
- Ablation by question source:
  - Classification-only training gives +34.5% on classification but −23.7% on text-only tasks and −13.6% on multimodal reasoning.
  - Combining all sources gives +17.7% overall and +35.2% on classification, with no in-domain degradation.
  - The authors' summary: models "perform best when trained on data that matches the downstream task type".

  [S] — [OctoMed](https://arxiv.org/abs/2511.23269)
- Several valid reasoning traces per example and wider modality coverage beat simply training for more epochs. Fine-tuning the same student on PubMedVision or LLaVA-Med data gave marginal gains and did not surpass the base on multimodal and text reasoning. [S] — [OctoMed](https://arxiv.org/abs/2511.23269)
- Results (OctoMed's own evaluation, Table 2):
  - Multimodal classification average: 67.29, vs Lingshu-7B 54.66, QoQ-Med-7B 56.24, MedGemma-27B 50.97, GPT-4o (its own teacher) 53.96 and Qwen2.5-VL-7B 30.49.
  - MMMU-Pro (health): 42.52. MedXpertQA-MM: 36.65.

  [S, self-evaluated] — [OctoMed](https://arxiv.org/abs/2511.23269)
- On MMBU, OctoMed-7B's open-ended score barely depends on the image: 0.048 with the image vs 0.045 without. Its closed score does (0.361 vs 0.161). [S] — [MMBU, Table 3](https://arxiv.org/abs/2606.06696)
- OctoMed-2-8B (Qwen3-VL-8B base, SigLIP2-SO400M encoder) appears in MMBU's tables, which cite the OctoMed paper. I found no separate primary report. [W/unverified] — [MMBU, Table 7](https://arxiv.org/abs/2606.06696)

#### Lingshu-7B/32B (Alibaba DAMO; v5, Sep 2026)
- Lingshu fine-tunes Qwen2.5-VL-7B/32B on 3.75M open-source plus 1.30M synthetic medical samples, in four stages:
  1. Shallow alignment on PMC-OA + ROCO (about 927K), with the LLM frozen.
  2. Deep alignment on about 4.1M medical and general captions, including synthetic long captions.
  3. Instruction tuning on about 7.1M samples: medical multimodal (including PathVQA, PMC-VQA, SLAKE, VQA-RAD, MIMIC-CXR), general multimodal, medical text and general text.
  4. Medical RL on about 100K samples.

  [S] — [Lingshu](https://arxiv.org/abs/2506.07044)
- Synthetic VQA comes from three sources:
  - Templates over labelled imaging datasets: the answer is the original annotation, and distractors are sampled from that dataset's own label space.
  - Self-instruct VQA generated by GPT-4o.
  - CoT traces from GPT-4o, kept only if they pass a consistency filter.

  [S] — [Lingshu](https://arxiv.org/abs/2506.07044)
- Ablations:
  - Medical text and general-domain data carry knowledge absent from medical multimodal data.
  - Removing synthetic multimodal data hurts most on OmniMedVQA, the broadest-modality benchmark.
  - Removing the distilled medical reasoning text hurts about as much as removing all medical text.
  - Keeping captions in Stage 3 matters.
  - The caption-alignment stages give a higher ceiling than fine-tuning directly on Stage 3 data.
  - RLVR: "our initial exploration does not yield significant improvements".

  [S] — [Lingshu](https://arxiv.org/abs/2506.07044)
- On MMBU, Lingshu-7B falls below its base on closed ungrounded classification (0.150 vs Qwen2.5-VL-7B 0.249). Lingshu-32B is below its base in most domains (radar area 0.70 vs 1.03). [S] — [MMBU](https://arxiv.org/abs/2606.06696)

#### Hulu-Med (Zhejiang University; Oct–Nov 2025; 7B/14B/32B, plus 4B, 30B-A3B and 235B-A22B variants cited later)
- Training data: 16.7M samples (9M medical multimodal, 4.9M medical text, 1.3M general multimodal, 1.5M general text), covering 12 anatomical systems and 14 modalities.
- Architecture: a SigLIP-based encoder with 2D RoPE (native resolution), paired with Qwen2.5-7B, Qwen3-14B or Qwen2.5-32B decoders.
- Three training stages:
  1. 1.4M short-caption alignment pairs, with the LLM frozen.
  2. 4.9M samples of continued medical pretraining, including 2.3M synthetic long captions.
  3. Mixed-modality instruction tuning.
- Cost: about 4,100 GPU-hours for 7B and 38,000 for 32B.

  [S] — [Hulu-Med](https://arxiv.org/abs/2510.08668)
- Ablations:
  - One generalist beats five separately trained modality-specific specialists (ultrasound, OCT, fundus, microscopy, dermoscopy).
  - Performance rises monotonically with data volume.
  - Removing general text, general multimodal data or medical text each hurts.
  - The best mixes were 3:1 medical:general and 1:1 text:multimodal.
  - Synthetic long captions raise OmniMedVQA, and synthetic CoT raises MedXpertQA.

  [S] — [Hulu-Med](https://arxiv.org/abs/2510.08668)
- The full 7B ablation model scores OmniMedVQA 84.2, MedXpertQA-MM 29.0 and MMMU 51.4. [W: parsed from figure text] — [Hulu-Med](https://arxiv.org/abs/2510.08668)
- Synthetic captions were rewritten with Gemini-2.5-Pro. This matters only because our rules restrict which models may produce synthetic text. [S] — [Hulu-Med](https://arxiv.org/abs/2510.08668)
- A HuluMed-4B variant exists and is used as a distillation student. [M] — [HuluOPD](https://arxiv.org/abs/2611.32021)

#### Sage-Med-Preview-35B-A3B (Shanghai AI Lab, 2026-11-25): the newest large entrant
- An MoE with 35B total and 3B activated parameters, initialized from Intern-S2-Preview-35B-A3B and curated from 322.7M candidate records. Training: continual pretraining on 83.8M samples, mid-training on 28.1M, three SFT stages (6.1M, 9.6M, 6.2M), then adaptive RL with difficulty sampling and capability replay. [M] — [Sage-Med](https://arxiv.org/abs/2611.34575)
- It averages 58.26% on 31 public multimodal benchmarks, vs 50.99% for Hulu-Med-235B-A22B and 52.24% for Intern-S2-Preview, and approaches GPT-6.2-Sol on several task families. [M, self-evaluated] — [Sage-Med](https://arxiv.org/abs/2611.34575)
- The paper's diagnosis: "existing medical MLLMs tend to underperform frontier general-purpose MLLMs... scaling model size primarily improves text capabilities rather than multimodal perception, and enabling reasoning modes fails to close this visual gap". [M] — [Sage-Med](https://arxiv.org/abs/2611.34575)
- Stage gains on a 20-benchmark macro average: SFT1 61.26 → SFT2 61.45 → SFT3 62.02 → plus RL 63.03, so RL added 1.01 points. [M] — [Sage-Med](https://arxiv.org/abs/2611.34575)
- Data-composition pilots:
  - Qwen3-VL-8B: raising the text share from 29.4% to 38% gave +1.09 points.
  - Qwen3-VL-4B: raising the short-answer share from 15% to 25% gave +1.87 points; 30% gave +1.44.
  - The final SFT mix used 25% short, 50% medium and 25% long reference answers.

  [M] — [Sage-Med](https://arxiv.org/abs/2611.34575)
- Zero-shot on specialized benchmarks (Sage-Med Table 2), Qwen3.5 small models are strong medical bases:

  | Model | PathVQA | Fundus-MMBench | ChestAgentBench | UWF-DR |
  |---|---|---|---|---|
  | Qwen3.5-4B | 0.543 | 0.532 | 0.692 | 0.767 |
  | Qwen3.5-9B | 0.573 | 0.540 | 0.743 | 0.742 |
  | MedGemma-4B | 0.487 | 0.498 | 0.556 | 0.626 |
  | Qwen3-VL-4B | 0.402 | 0.447 | 0.542 | 0.598 |
  | ClinFusion-8B (strongest <10B medical model there) | 0.685 | – | 0.768 | – |
  | MedVLM-R1-2B | 0.359 | – | – | – |

  [M] — [Sage-Med](https://arxiv.org/abs/2611.34575)

#### Older and smaller models, and other entrants
- HuatuoGPT-Vision was trained on PubMedVision (1.3M samples, 9 modalities) [S] — [Hulu-Med, Ext. Table 1](https://arxiv.org/abs/2510.08668). Fine-tuning a modern 7B on PubMedVision gave only marginal gains [S] — [OctoMed](https://arxiv.org/abs/2511.23269).
- MedVLM-R1, Med-R1 and QoQ-Med skip SFT and train with RL only. QoQ-Med-VL-7B produces near-uniform reasoning lengths across tasks; OctoMed instead lengthens reasoning on hard tasks and shortens it on easy ones (about 320 tokens on PMC-VQA). [S] — [OctoMed](https://arxiv.org/abs/2511.23269)
- BiomedGPT (0.182B) scores 0.0000 on many modern specialized benchmarks in Sage-Med's suite (e.g., PET, FETAL, UWF-DR). [M] — [Sage-Med](https://arxiv.org/abs/2611.34575)
- LLaVA-Med-7B scores below LLaVA-v1.5-7B on all three closed classification tasks on MMBU. [S] — [MMBU](https://arxiv.org/abs/2606.06696)
- OpenMedQ (Stanford/Ghent, MIDL 2026 short paper) is a LLaVA-style model: ViT-B initialized from BiomedCLIP plus LLaMA-7B initialized from PMC-LLaMA, trained with LoRA at 224×224 on 14 datasets (about 3.35M samples). Its pretraining mix includes OmniMedVQA and μ-Bench, both evaluation benchmarks. Weights are promised "upon acceptance". [M; release unverified] — [OpenMedQ](https://arxiv.org/abs/2606.12953)

#### Microscopy-specific evidence (Micro-Bench, MicroVQA)
- Micro-Bench (μ-Bench):
  - The best model, GPT-4o, reached 62.68% on coarse-grained perception and 51.73% on fine-grained perception.
  - Specialist biomedical models often underperform generalists.
  - Pathology fine-tuning (PLIP, QuiltNet) causes catastrophic forgetting on other microscopy tasks.
  - Linearly interpolating fine-tuned and base weights (α = 0.5) improves performance across all of μ-Bench, including the pathology subset.

  [S, older models] — [μ-Bench](https://arxiv.org/abs/2407.01791)
- MicroVQA: frontier models score 61.5% (GPT-5.1), 68.8% (Gemini-3-Pro) and 63.5% (Gemini-2.5-Pro). B-Clean removes every question any of these models answers without the image, which is 77% of the questions. On the remainder the scores fall to 15.4%, 23.2% and 22.1%. [S] — [MIRAGE](https://arxiv.org/abs/2603.21687)

### Inferences
- **"Best biomedical VLM" is the wrong frame for MMBU.** The legacy-benchmark leaders (Lingshu, MedGemma) do not transfer, and the open-weight ceiling on open-ended answers is set by answer format and label vocabulary. The models that transfer best (OctoMed, MedGemma) used class-balanced classification-format data and broad modality coverage, which is what our 406-dataset registry already does.
- **Small size costs less for MMBU-style perception than for knowledge tasks.** Sage-Med reports that scale mainly buys text capability. Qwen3.5-4B is close to Qwen3.5-9B on specialized perception benchmarks. Qwen3.5-0.8B also closes most of its gap to 4B models after distillation (see Q5).
- **Literature-derived corpora are low priority for MMBU.** PMC-OA, ROCO, PubMedVision and LLaVA-Med add general knowledge, but MMBU excluded literature-derived datasets, and OctoMed found that such SFT data gives marginal gains on a modern base.
- **RL is a refinement, not the engine.** Reported gains are about +1 point (Sage-Med) or "not significant" (Lingshu). Larger gains appear only when the reward is exact and aligned with the task (see Q3).
- **OctoMed's open-ended answers ignore the image.** Its near-zero image benefit suggests long-CoT distillation teaches answer priors more than perception for open-ended labels, so prefer short, image-conditioned label targets.

### Gaps
- Citrus-V, QoQ-Med, GMAI-VL, UniMedVL, BiomedGPT and ClinFusion were not read from their primary papers. Their numbers here come only from the comparison tables in Sage-Med and OctoMed.
- I did not extract late-2026 head-to-head numbers on GMAI-MMBench or OmniMedVQA. The Sage-Med Fig. 5 values were unlabeled in the text extraction, and Lingshu's main results table was not retrieved.
- OctoMed-2-8B has no primary source. The MedGemma 1.5 specifics come from a search summary of Google's blog, model card and arXiv 2604.05081, not from a direct read.
- No published MMBU numbers exist for Hulu-Med, Sage-Med, ClinFusion or any Qwen3.5 model.

## 2. What the MMBU paper (arXiv 2606.06696 v2, 2 Oct 2026) reports about why models fail

### Takeaway
MMBU failures come mainly from answer generation and localization, not from recognition alone:
- closed-minus-open gaps average about 0.24 F1 for ungrounded and mask-grounded classification;
- open detection is near zero for every open-weight model;
- medical adaptation gives small, model-dependent gains that do not carry over from legacy benchmarks;
- some questions can be answered from language priors alone;
- the scoring protocol (context, structured CoT, judge) changes open-ended scores for the same model by up to roughly 4×.

The hidden set is open-ended. An LLM judges answers for strict biomedical equivalence, and detection answers must be pixel-space [x, y, w, h] boxes.

### Cited Findings

#### Construction (what the hidden set is made of)
- MMBU covers 410 public datasets (250 classification, 84 segmentation, 76 detection), 11 modalities, 35 submodalities, 27 domains, 20 specimens and 95 regions, with 8 annotators. [S] — [MMBU](https://arxiv.org/abs/2606.06696)
- Inclusion criteria: public access with clear licensing, high-quality images, and human-generated labels (LLM-annotated datasets excluded). The paper also states: "To avoid data contamination, we excluded datasets frequently used to train medical VLMs (e.g., literature-derived datasets)". Experts first picked 122 datasets; a discovery agent then searched Zenodo, Kaggle, Papers with Code and Hugging Face, and the pool went from 1.2K candidates to 440 to the final 410. [S] — [MMBU](https://arxiv.org/abs/2606.06696)
- All source formats (TIFF, JPEG, DICOM, NIfTI, SVS, NDPI, MRXS, OME-TIFF) were standardized to PNG. [S] — [MMBU](https://arxiv.org/abs/2606.06696)
- There are three template conditions: No Context, Modality and Full Context.
  - Annotators wrote the Full Context templates from dataset metadata: specimen type, imaging modality, stain or contrast, preparation method and anatomical site.
  - Templates are grounded in pixel-level content and avoid disease names, clinical outcomes, malignancy terms and acronyms.

  [S] — [MMBU](https://arxiv.org/abs/2606.06696)
- Task structure:
  - There are four task families: ungrounded classification, grounded classification from masks, grounded classification from boxes, and detection. Each comes in closed and open formats, giving 8 configurations; with 3 templates each, that is 24 setups.
  - The full-context subset has about 25,000 items.
  - The hard set has 12,465 items: 3,162 public and 9,303 private. "The private subset additionally includes sources with licensing restrictions", and the two subsets differ in source composition.

  [S] — [MMBU](https://arxiv.org/abs/2606.06696)
- For grounded classification, "Boxes and mask overlays identify the supplied regions". Detection answers use "non-normalized bounding-box coordinates in [x, y, width, height] format for the associated input image". [S] — [MMBU, Fig. 8 caption](https://arxiv.org/abs/2606.06696)

#### Scoring
- In the main comparison, Qwen3-32B judges open-ended classification answers for semantic equivalence; Gemma4-31B and Sonnet-5 are used to check sensitivity to the judge. The judge "receives only the model response and ground-truth answer and is instructed to apply strict biomedical equivalence, including explicit checks for negation, laterality, severity, uncertainty, and diagnostic specificity". Open detection requires IoU ≥ 0.5. [S] — [MMBU](https://arxiv.org/abs/2606.06696)
- The full-context and hard-set comparison uses structured chain-of-thought prompts, full metadata context and Sonnet-5 judging. Leaderboard hard-set runs are "single pass without tools". The paper warns that differences between its Table 2 and Table 4 "should therefore not be attributed solely to model capability". [S] — [MMBU](https://arxiv.org/abs/2606.06696)

#### Open vs closed, and task difficulty
- Mean closed-minus-open F1 gap over 21 models: ungrounded 0.241, mask-grounded 0.245, box-grounded 0.077, detection 0.040. These gaps mix answer-space constraints, output requirements and scoring, and "do not isolate visual grounding". [S] — [MMBU](https://arxiv.org/abs/2606.06696)
- The best closed ungrounded F1 is 0.478 (Opus-5), and every closed score is below 0.5. [S] — [MMBU](https://arxiv.org/abs/2606.06696)
- Detection:
  - Every open-weight model scores below the closed random baseline (0.172); only Opus-5 exceeds it (0.203).
  - Most open detection scores are near zero.
  - The paper contrasts recognizing content in a supplied region with locating it, and notes that open detection requires generating coordinates.

  [S] — [MMBU](https://arxiv.org/abs/2606.06696)

#### Full-context and hard-set results (Table 4)
- Opus-5.5 (open-format scores under the full-context protocol):

  | Eight-task mean | Hard-set public | Hard-set private | Ungrounded | Box-grounded | Mask-grounded | Detection |
  |---|---|---|---|---|---|---|
  | 0.453 | 0.370 | 0.336 | 0.322 | 0.326 | 0.517 | 0.243 |

  [S] — [MMBU](https://arxiv.org/abs/2606.06696)
- Other models in Table 4:
  - GPT-6-Astra: 0.425 / 0.348 / 0.304, with the best open detection (0.296).
  - GPT-6.1-Sol: hard set 0.338 public / 0.298 private.
  - Qwen3.8-27B: 0.272 / 0.197 / 0.174; open ungrounded 0.169, open box-grounded 0.141, open mask-grounded 0.334, open detection 0.013.

  [S] — [MMBU](https://arxiv.org/abs/2606.06696)
- The same model scores very differently under the two protocols. Opus-5's open ungrounded score is 0.128 in Table 2 and 0.272 in Table 4; its open mask-grounded score is 0.086 and 0.345; its closed detection is 0.203 and 0.488. [S] — [MMBU](https://arxiv.org/abs/2606.06696)
- All nine models score lower on the private split than on the public one, and private accuracy stays below 0.34. [S] — [MMBU](https://arxiv.org/abs/2606.06696)

#### Context, metadata and language priors
- Context ablation (GPT-5.4-mini and InternVL3.5-8B only): for GPT-5.4-mini, full context improves open grounded classification more visibly than closed; for InternVL3.5-8B it improves closed detection. The paper concludes "additional metadata does not benefit every output format equally". [M: 2 models] — [MMBU](https://arxiv.org/abs/2606.06696)
- Image ablation: all five tested models do better with images, yet text-only closed F1 still beats random for Qwen3-VL-32B (0.211), MedGemma-1.5-4B (0.201) and InternVL3.5-8B (0.226). The open-ended image benefit ranges from +0.003 (OctoMed-7B) to +0.101 (Qwen3-VL-32B). [S] — [MMBU](https://arxiv.org/abs/2606.06696)
- The paper cites MIRAGE: without images, frontier models keep on average 70–80% of their image-enabled accuracy, and medical benchmarks are the most susceptible (60–99%). [S] — [MIRAGE](https://arxiv.org/abs/2603.21687)

#### Size, medical vs general, modality
- Within the Qwen2.5-VL and Lingshu families, larger variants generally classify better, but gains depend on the task. Among open-weight models, Qwen3-VL-32B leads open ungrounded classification (0.111). [S] — [MMBU](https://arxiv.org/abs/2606.06696)
- Broken down by submodality, medical models beat non-medical ones 62.28% of the time, with an average F1 lead of only 0.08. Their largest advantages are in Near-Infrared Imaging, Phase Contrast Microscopy and Specular Microscopy. [S] — [MMBU](https://arxiv.org/abs/2606.06696)
- Scores are generally lower for electron microscopy than for MRI or light microscopy, and higher for near-infrared than for OCT angiography. Model-family rankings change across microscopy submodalities. [S] — [MMBU](https://arxiv.org/abs/2606.06696)
- The introduction, citing prior work, says biomedical VLMs are "highly sensitive to prompt variation and batch effects" and "often fail to consistently outperform their general-domain counterparts after biomedical adaptation". [S, citing prior work] — [MMBU](https://arxiv.org/abs/2606.06696)
- On the same images, newly written full-context questions vs the original GMAI-MMBench questions change performance by different amounts for different models, so question wording matters. [S] — [MMBU, Fig. 24](https://arxiv.org/abs/2606.06696)
- Item-level correctness for 17 models on the displayed items ranges from 9.8% (Qwen2.5-VL-3B) and 12.1% (Lingshu-7B) to 42.8% (GPT-5.4-mini). The "Overall" label reads 87.0%, which may mean items answered correctly by at least one model. [W: figure labels; protocol not stated] — [MMBU, Fig. 14](https://arxiv.org/abs/2606.06696)

### Inferences
- **The biggest recoverable loss is the open-ended answer format.** A fine-tuned small model should output the exact dataset-native label string. The answer should be specific rather than generic, unhedged, and keep laterality and severity exactly, because the judge sees only the response and the label.
- **Qwen3-VL's near-zero detection fits a coordinate-convention mismatch.** Qwen3-VL scores 0.001–0.003 on open detection while Qwen2.5-VL scores 0.012–0.047. MMBU wants pixel [x, y, w, h], whereas Qwen3-VL defaults to normalized 0–1000 [x1, y1, x2, y2] (see Q3). If Qwen3.5 inherits the Qwen3-VL convention, our fine-tune must teach MMBU's frame explicitly. This is my hypothesis; the paper does not test it.
- **Context and reasoning matter a lot for frontier models.** Opus-5 roughly doubles its open ungrounded score and quadruples its open mask-grounded score under the full-context protocol. Since the hidden set uses full context, training on full-context-style prompts is required, not optional.
- **Mask-overlay data should pay off well per row.** Under full context, open mask-grounded classification is the easiest open task for frontier models (Opus-5.5 0.517 vs 0.322 ungrounded; Qwen3.8-27B 0.334 vs 0.169).
- **Some private sources may be out of reach.** The private set includes licence-restricted sources, so full coverage may be impossible, and generalization beyond the covered datasets still matters for the private split.

### Gaps
- The paper gives no per-dataset or per-label error analysis, no experiment training on MMBU source training splits, and no small fine-tuned baseline.
- The text does not state overlay rendering details (colour, alpha, outline vs fill) or how detection with several instances is scored. I did not view the figures as images.
- I did not look for the challenge brief PDF, to avoid the organizers' website, which hosts the visualization file.

## 3. Adjacent-domain winning recipes that transfer to one small generative VLM

### Takeaway
The most transferable lessons come from research on generative-VLM classification rather than from leaderboard write-ups:
- generative VLMs classify poorly mainly because label strings are rare in their training data, and adding that data fixes it;
- RL with an exact-match reward and no thinking beats both SFT and thinking-RL for small models;
- tail classes need explicit up-weighting during RL;
- visual prompts drawn on the image teach region focus;
- general models with strong bases often match domain specialists, unless the evaluation format matches the specialist's training format.

Competition write-ups (ImageCLEFmed, LifeCLEF, Kaggle) rely mostly on ensembles, which the rules exclude; their transferable parts are augmentation, metadata fusion and class balancing.

### Cited Findings

#### Why generative VLMs underperform at classification (Stanford, NeurIPS 2024)
- VLMs classify worse than their own CLIP encoders, and the cause is data. The classification information sits in the latent space but "can only be effectively decoded with enough training data". Per-class accuracy tracks how often the class name appears in training (Spearman 0.76 on ImageNet): 82.7% for classes with more than 10,000 occurrences vs 3.0% for classes with fewer than 10. [S] — [Zhang et al. 2024](https://arxiv.org/abs/2405.18415)
- With classification data, the text-generation objective matches cross-entropy: fine-tuned LLaVA1.5-7B reaches 85.7% on ImageNet vs 85.2% for its fine-tuned CLIP-L encoder. The data format matters little; caption-style data that contains the label works nearly as well as classification templates. [S] — [Zhang et al. 2024](https://arxiv.org/abs/2405.18415)
- Mixing ImageNet (1.28M images) into the 665K LLaVA instruction set raises ImageNet accuracy from 22.8% to 84.4% and a downstream knowledge-QA set by 11.8 points. Fine-tuning on classification alone harms general ability (30.6 vs 38.0). [S] — [Zhang et al. 2024](https://arxiv.org/abs/2405.18415)
- CoT barely helps classification: GPT-4's ImageNet accuracy goes from 60.6% to 62.2% with CoT. [S] — [Zhang et al. 2024](https://arxiv.org/abs/2405.18415)

#### RL for classification and detection with small VLMs
- No-Thinking-RFT uses an exact-match reward, a "directly output the answer" prompt and no format reward. Results on Qwen2-VL-2B, 4-shot, averaged over 11 datasets:

  | Method | 4-shot average | Base-to-new harmonic mean |
  |---|---|---|
  | Zero-shot | 62.21 | 64.12 |
  | SFT | 70.65 | 69.03 |
  | Thinking-RFT | 81.25 | 80.15 |
  | No-Thinking-RFT | 84.39 | 82.64 |

  Small models produce trivial CoT under Thinking-RFT. No-Thinking-RFT also wins few-shot detection at 2B and 7B. Fine-tuning on ImageNet took 94 min vs 1,587 min for Thinking-RFT. [S] — [Li et al., NeurIPS 2025](https://arxiv.org/abs/2503.16188)
- RFT shows a "free-lunch" cross-dataset gain: fine-tuning on one classification dataset also improves others. [S] — [Li et al.](https://arxiv.org/abs/2503.16188)
- RL reshapes the vision encoder. GRPO vs SFT on Qwen2.5-VL-3B with the same step budget gives +3.1 on average, +3.4 on vision-centric tasks, and +1.93 on an ImageNet linear probe of the encoder. DPO with 3K samples beat SFT with 40K. [S] — [PIVOT, "RL makes MLLMs see better than SFT"](https://arxiv.org/abs/2510.16333)
- Open-world fine-grained classification (SpeciaRL):
  - Reasoning LMMs are over-generic: about 75% of Qwen2.5-VL-7B's predictions on very fine-grained sets are "Generic", although best-of-64 sampling shows the model knows more.
  - SpeciaRL's GRPO reward is anchored to the specificity of the best rollout, judged by an LLM verifier (Qwen3-30B-A3B).
  - It gives the best specificity–correctness harmonic mean on fine-grained sets: 0.883, vs SFT 0.866, binary-reward RFT 0.825 and the base 0.790.
  - It trained on only 3,000 CUB images and was tested out of domain. Graded rewards beat the binary exact-match reward.

  [M] — [SpeciaRL](https://arxiv.org/abs/2603.03197)
- Long tail (TARS):
  - Vanilla GRPO after SFT does not reliably help tail classes; on Qwen3-VL-8B it cut Few-class accuracy from 52.4 to 45.2.
  - TARS rescales GRPO advantages by "tailness" (class rarity × the SFT model's per-class error).
  - On iNat-Sciuridae with Qwen3-VL-8B it reaches 71.3% overall, vs 64.8% for vanilla GRPO and 63.0% for SFT. On Qwen2.5-VL-3B, overall goes from 57.4 (SFT) to 62.7 (TARS).
  - It complements class-balanced sampling (65.7 → 68.8) and also improves detection F1 on IP102 and PlantDoc.
  - It cites Visual-RFT (GRPO with accuracy and IoU rewards) as the basis for RL-based recognition and detection.

  [M] — [TARS](https://arxiv.org/abs/2611.37281)

#### Region prompting for grounded classification
- MedVP fine-tunes ViP-LLaVA-7B on images with alpha-blended visual prompts (scribble, rectangle, ellipse) plus text such as "Carefully observe the area in the red box". Ablation with vs without visual prompts:

  | Benchmark | Without | With |
  |---|---|---|
  | VQA-RAD closed | 92.92 | 97.27 |
  | SLAKE open | 72.56 | 79.22 |
  | PMC-VQA | 54.14 | 58.30 |

  Ellipses and rectangles beat scribbles, and mixing shapes during training makes the model robust to any single shape. [M] — [MedVP](https://arxiv.org/abs/2501.02385)

#### Remote sensing VLMs (domain-specific vs general)
- General-purpose MLLMs such as Qwen3-VL, GLM-4.6V-Flash, InternVL3.5 and GPT-4o "can match or even outperform these specialized models on several RSISU tasks without remote sensing-specific fine-tuning".
- Remote-sensing specialists keep the edge where the evaluation format matches their tuning, such as RSVQA-HR and visual grounding: RSThinker reaches VRSBench Acc@0.5 of 90.4 vs 53.3 for Qwen3-VL.
- One specialist, GeoLLaVA-8K, overfit its instruction patterns and failed diverse queries.
- The authors conclude that "the quality and diversity of instruction data, the alignment strategy, and the reasoning capability of the base model are often more important than parameter scale alone".

[M: survey with its own evaluations] — [Remote-sensing survey, arXiv 2607.20284](https://arxiv.org/abs/2607.20284)

#### Medical VQA challenges and Kaggle
- ImageCLEFmed MEDVQA-GI 2025 (GI endoscopy VQA):
  - 45 teams registered for the VQA subtask (the overview's summary table lists 31), and 5 submitted runs.
  - Most teams fine-tuned Florence-2 with LoRA, including the 0.3B variant.
  - The top private-set ROUGE-L (0.92) and METEOR (0.50) came from a fine-tuned BLIP2 model; the team attribution in the overview's table and text appears inconsistent.
  - Helpful tricks: domain augmentations (flip, jitter, crop), location tokens in the prompt, and removing specular highlights and black borders.
  - The test set came from unreleased mixed sources, to measure generalization.

  [S] — [MEDVQA-GI 2025 overview](https://ceur-ws.org/Vol-4038/paper_171.pdf)
- FungiCLEF 2025 (2,427 classes, few-shot): the winner reached 78.9% top-5 accuracy with prototypical networks over several pretrained embedding models, an ensemble. Its ablation found image augmentation the largest contributor, followed by a learned embedding projection. Another notebook reports additive gains from fusing image, text and metadata features. [W: search summary; the specific papers were not verified] — [CEUR-WS Vol-4038](https://ceur-ws.org/Vol-4038/)
- PlantCLEF 2025: one participant used a multi-head ViT that exploits plant taxonomy and image metadata; its rank is not confirmed. [W: search summary; attribution to this link not verified] — [arXiv 2509.17602](https://arxiv.org/abs/2509.17602)
- RSNA 2024 Lumbar Spine Degenerative Classification (1,874 teams, classification plus localization) was won by the team "Avengers". I found no technical write-up. [W] — [RSNA announcement](https://www.rsna.org/news/2024/november/2024-ai-challenge-winners)

#### Coordinate conventions (for MMBU detection)
- Qwen2.5-VL outputs absolute pixel coordinates for the input image. Qwen3-VL switched to relative coordinates normalized to [0, 1000] (some sources say 0–999), with boxes as [x_min, y_min, x_max, y_max]. In absolute mode, Qwen3-VL coordinates refer to the resized (processed) image, not the original. [W: secondary sources] — [DeepWiki: Qwen3-VL grounding](https://deepwiki.com/QwenLM/Qwen3-VL/5.2-spatial-understanding-and-2d-grounding); [Qwen3-VL issue 1616](https://github.com/QwenLM/Qwen3-VL/issues/1616)

### Inferences
- **Label frequency, not model size, sets per-class accuracy.** Zhang et al. explain MMBU's open-ended collapse and prescribe the remedy we already follow: every dataset-native label string must appear often enough in training. A per-label frequency floor (upsampling rare labels) is the cheapest lever.
- **Best-evidenced RL recipe for a 0.8B model:** a second stage of exact-match GRPO with no thinking. Tail-aware advantage scaling (TARS) adds to it. A graded specificity signal (SpeciaRL) targets MMBU's "diagnostic specificity" check, but see the judge-in-the-loop caution in Q5.
- **Visual prompts at training time should transfer to grounded classification** if they match MMBU's overlay style (mask overlays and boxes). Randomizing colour, line width and alpha is the MedVP-style hedge against the unknown overlay style.
- **Remote-sensing evidence mirrors MMBU.** Domain tuning wins only where task format and data distribution match. MMBU's format is dataset-native labels, so format-matched SFT on source training splits is the "specialist" advantage available to us.
- **Small fine-tuned models win small-data medical VQA.** The GI-VQA challenge was won by fine-tuned sub-1B to few-B models (Florence-2, BLIP2) with LoRA and augmentation, which supports using a sub-1B model when training is format-matched.

### Gaps
- I read no primary write-up of the winning FungiCLEF, PlantCLEF or SnakeCLEF 2025 entries, or of recent Kaggle medical-imaging solutions. Their ensemble-heavy methods transfer poorly to a single autoregressive model anyway.
- I found no study measuring generative-VLM detection with pixel [x, y, w, h] outputs specifically, nor any statement of how Qwen3.5 encodes coordinates.

## 4. Track 2: which instruct bases adapt best, and how to maximize the adaptation delta honestly

### Takeaway
Measured adaptation gains are usually small and depend on the base. On MMBU, MedGemma and OctoMed gained while Lingshu lost, and controlled studies show most medical VLMs tie their bases once prompts are tuned for each model and statistics are applied. Instruction-tuned bases respond to SFT better than reasoning-post-trained ones. Stronger bases reach higher final scores even when weaker bases improve more during training. On an open-ended label-string benchmark, most honest delta comes from:
- coverage of source training splits;
- teaching the exact answer format and coordinate frame;
- not eroding general instruction following.

### Cited Findings
- MMBU: medical adaptation "yields limited but measurable gains", ties dominate the head-to-heads, and win rate correlates with training-data size (R² = 0.41). [S] — [MMBU](https://arxiv.org/abs/2606.06696)
- MMBU radar-area deltas (descriptive; medical model minus base): OctoMed-7B +0.40, MedGemma-1.5-4B +0.20, MedGemma-4B +0.17, Lingshu-7B +0.07, LLaVA-Med −0.16, Lingshu-32B −0.33. [M: geometric summary] — [MMBU, Table 9](https://arxiv.org/abs/2606.06696)
- Controlled study (CMU/JHU) that tunes prompts separately for each model and uses bootstrap testing:
  - Zero-shot, medical VLMs win only 6.3% of (model pair, dataset) comparisons, tie 75.0% and lose 18.8%.
  - After task SFT the split is 16.7% / 66.7% / 16.7%.
  - Tuning the prompt only for the medical model and skipping statistics inflates the visual win rate to 62.5%.

  [S] — [Jeong et al.](https://arxiv.org/abs/2411.08870)
- SFT gains on medical classification were consistent across Qwen2.5-VL-7B, InternVL3.5-8B and Qwen3-VL-8B-Instruct. The reasoning-post-trained InternVL3.5-8B gained less on reasoning tasks: "SFT is more effective when applied prior to reinforcement learning". [S] — [OctoMed](https://arxiv.org/abs/2511.23269)
- Base initialization: Intern-S2-Preview beat Qwen3.5-35B-A3B by 4.31, 2.54 and 2.72 points after SFT1–3, while the Qwen-initialized model improved more across SFT (+2.35 vs +0.76). In the authors' words: "This trajectory distinguishes the capacity to improve during adaptation from the capability ultimately achieved." [M] — [Sage-Med](https://arxiv.org/abs/2611.34575)
- Qwen3.5-9B as a specialist base: fully fine-tuning it for 3 epochs on 29k–380k curated examples per modality produced ultrasound and pathology specialists that "outperform the generalist medical VLMs of similar or larger size that we evaluate on every benchmark". [M] — [HuluOPD](https://arxiv.org/abs/2611.32021)
- Qwen3.5-9B zero-shot is already competitive on several specialized medical benchmarks, e.g. ChestAgentBench 0.743 vs 0.731 for Lingshu-7B and 0.556 for MedGemma-4B. [M] — [Sage-Med, Table 2](https://arxiv.org/abs/2611.34575)
- In remote sensing, strong general bases often match domain-tuned models, and domain tuning wins where the evaluation format matches the tuning data. [M] — [Remote-sensing survey](https://arxiv.org/abs/2607.20284)
- Narrow-domain fine-tuning can erase base knowledge; interpolating fine-tuned and base weights recovers it and improves the target domain too. [S] — [μ-Bench](https://arxiv.org/abs/2407.01791)
- Mixing classification data with general instruction data avoids losing general skills, whereas classification-only fine-tuning degrades them. [S] — [Zhang et al.](https://arxiv.org/abs/2405.18415); [OctoMed](https://arxiv.org/abs/2511.23269)
- Open-weight bases near our Track 2 size score low on MMBU's open-ended tasks before adaptation: Qwen3-VL-8B gets 0.088 open ungrounded and 0.001 open detection, InternVL3.5-8B 0.110 and 0.019. Under full context, Qwen3.8-27B reaches only 0.174 private hard-set accuracy. [S] — [MMBU](https://arxiv.org/abs/2606.06696)
- OpenMedQ's pretraining mix contains OmniMedVQA and μ-Bench, so third-party medical checkpoints can carry evaluation-benchmark data. [M] — [OpenMedQ](https://arxiv.org/abs/2606.12953)

### Inferences
- **Where honest delta comes from.** With S = base × (T − T_base), both the final T and the gap matter. Bases in the 8–9B class start near zero on open detection and below 0.12 on open classification, so honest delta mostly comes from three things, none of which touches evaluation data:
  1. coverage of MMBU-source training splits;
  2. exact label strings and specificity;
  3. the pixel [x, y, w, h] detection frame and overlay-referenced grounded prompts.
- **Base choice.** Instruction-tuned bases make better SFT starting points than reasoning-post-trained ones (OctoMed), and stronger bases end higher (Sage-Med). Qwen3.5-9B looks well placed: strong zero-shot medical perception, proven as a fine-tuning base in HuluOPD, and the same tokenizer as our 0.8B model, which helps distillation. Sage-Med warns that the base with the largest gain is not necessarily the one with the highest final T.
- **Guard against regressions that lower T.** Lingshu shows that huge instruction mixes can degrade broad perception. Keep general instruction data (Hulu-Med found 3:1 medical:general best). If general instruction following or accuracy on untrained sources drops, consider interpolating weights with the base (μ-Bench).
- **Stay on clean bases.** Starting from third-party medical checkpoints (Lingshu, Hulu-Med, OpenMedQ) would import unknown training data. OpenMedQ's mix includes OmniMedVQA and μ-Bench, both on our denylist. Clean Qwen3.5 bases are also the compliance-safe choice.
- **Report internal deltas Jeong-style.** Use the same prompts for base and tuned model, a paired bootstrap over items, and report ties.

### Gaps
- No public study compares Qwen3.5-9B, Qwen3-VL-8B, InternVL3.5-8B and Gemma 3/4 as adaptation bases on the same biomedical label-string task, so the base-selection evidence is indirect.
- I found nothing measuring how a base's zero-shot score on MMBU relates to the score it can reach after identical fine-tuning.

## 5. Underexplored opportunities a top lab would pursue (within the stated rules)

### Takeaway
The highest-leverage moves are training-signal choices most teams will skip:
- exact answer-contract training (label-frequency floors, specificity, laterality);
- input rendering that is faithful to MMBU (full-context metadata templates, mask and box overlays, the PNG conversion path);
- the detection coordinate frame;
- no-thinking exact-reward RL with tail amplification;
- on-policy distillation of our own Qwen3.5-9B, or of per-modality specialists, into the 0.8B.

To measure these honestly without touching the dev set, use a private judge replica run on our own holdouts from training splits, plus image-ablation probes.

### Cited Findings
- Multi-specialist on-policy distillation into Qwen3.5-0.8B (HuluOPD):
  - Distilling from one specialist lifts the 0.8B's average from 53.58 to 69.97, i.e. from 69% to 90% of the teachers' scores.
  - Distilling from five specialists at once keeps 89% of their QA performance with 2% of their combined parameters. On HuluOPD's own suite, which includes third-party benchmarks, the 0.8B student beats Hulu-Med-30B-A3B (36× larger) by 1.4 points on average.
  - Recipe: warm-up SFT on 10k–50k cached teacher responses per modality, then 2 epochs of on-policy distillation with each prompt routed to its modality's teacher, using only unlabeled prompts.
  - Students inherit teacher errors but gain about 10× more than they lose.

  [M] — [HuluOPD](https://arxiv.org/abs/2611.32021)
- Under the same recipe a 4B student (HuluMed-4B) keeps 94% of the teachers' performance, vs 89% for the 0.8B. Before distillation the averages were 58.25 (4B) and 53.58 (0.8B). [M] — [HuluOPD](https://arxiv.org/abs/2611.32021)
- On-policy distillation can collapse into repetition when the teacher's language style differs from the student's. A cheap pre-check predicts this: score 128 student samples with the teacher without the image, about 15 minutes on one GPU. AdaOPD then mixes SFT on teacher outputs with on-policy distillation according to the measured gap. With a teacher close in style (VQA, gap 0.64 nats), plain on-policy distillation was best or tied on 2 of 3 VQA benchmarks. [M] — [AdaOPD](https://arxiv.org/abs/2612.02892)
- Compact medical VLMs answer from priors: a question-only model scores 85.48% on PathVQA closed yes/no. ECDD pairs each training image with an evidence-ablated control. It raised accuracy on the prior-conflict subset from 61.89% (SFT) to 66.39%, and overall accuracy also rose slightly (88.55 → 89.35). The staged recipe includes an extra epoch, so the gain is not attributed to the new loss alone. [M] — [ECDD](https://arxiv.org/abs/2610.23469)
- A text-only 3B model trained on image-stripped QA pairs beat frontier VLMs and radiologists on a held-out chest X-ray VQA test. Benchmark scores can therefore be prior-driven; B-Clean removes questions answerable without the image. [S] — [MIRAGE](https://arxiv.org/abs/2603.21687)
- Thinking does not help small-model perception RL and costs about 17× the training time [S] — [Li et al.](https://arxiv.org/abs/2503.16188). Sage-Med reports that reasoning modes do not close the visual gap [M] — [Sage-Med](https://arxiv.org/abs/2611.34575).
- The share of short answers can be tuned: in a Qwen3-VL-4B pilot, 25% short answers beat both 15% and 30%. [M] — [Sage-Med](https://arxiv.org/abs/2611.34575)
- MedGemma kept medical data at 2% weight (encoder) and 10% (decoder) to preserve general skills [S] — [MedGemma](https://arxiv.org/abs/2507.05201). Hulu-Med found a 3:1 medical:general mix optimal [S] — [Hulu-Med](https://arxiv.org/abs/2510.08668).
- Interpolating base and fine-tuned weights (α = 0.5) improved both general and target-domain microscopy performance. [S] — [μ-Bench](https://arxiv.org/abs/2407.01791)
- Per-class accuracy is tied to class frequency, and caption-style exposure to a label teaches it about as well as classification templates. [S] — [Zhang et al.](https://arxiv.org/abs/2405.18415)

### Inferences (candidate moves, ranked by evidence × expected MMBU gain)
1. **Answer-contract SFT.**
   - Train the target as the bare dataset-native label, never hedged or listing several candidates, with laterality and severity kept exactly.
   - Enforce a per-label frequency floor (Zhang et al.) and per-dataset class balancing (OctoMed).
   - Typical teams will train chatty answers or normalized synonyms, but MMBU's judge checks specificity and sees only the response.
2. **Inputs faithful to MMBU.**
   - Render training prompts in all three template styles: no context; modality only; full context with specimen, modality, stain, preparation and anatomy, written without acronyms or disease names.
   - Convert source images through the same PNG path, including how 3D volumes are sliced to 2D.
   - Draw mask and box overlays for grounded classification with randomized styles (MedVP).
   - Most teams will feed raw dataset images and a generic question.
3. **Detection frame.**
   - Train and validate pixel-space [x, y, w, h] in the original PNG's dimensions, and verify the processor's resize mapping (Qwen3-VL's absolute mode refers to the resized image).
   - MMBU shows near-zero open detection for Qwen3-VL, so most teams will likely lose this 7.7% slice almost entirely.
4. **No-thinking exact-reward GRPO after SFT.**
   - Reward the exact dataset-native label (plus a curated synonym table built from dataset documentation), with TARS-style tail amplification and an IoU reward for detection (Visual-RFT/TARS).
   - Keep answers short: thinking is stripped anyway and adds latency under the 10 s limit.
   - Caution: a reward from an LLM judge in the loop (SpeciaRL-style) could look like optimizing toward the evaluation judge, which our compliance policy treats as a disqualification risk. Use it only with explicit sign-off.
5. **Distill Track 2 into Track 3.**
   - Use our fine-tuned Qwen3.5-9B (same tokenizer), or per-modality Qwen3.5-9B specialists, as on-policy teachers for the 0.8B.
   - Run the SFT warm-up and an AdaOPD-style language-gap check first (HuluOPD).
   - The brief allows teachers with disclosure; teacher licences and disclosure wording are for the rules owner to confirm.
6. **Merge rather than over-train.** When accuracy on untrained sources or format robustness drops, interpolate SFT/RL checkpoints with each other or with the base (μ-Bench) instead of adding epochs. OctoMed found more coverage beats more epochs.
7. **Honest internal evaluation.**
   - Build a judge replica (a Qwen3-32B-class judge with the strict-equivalence checks MMBU describes), run only on our own holdouts carved from official training splits; never on the dev/public set.
   - Add per-dataset image-ablation (blank-image) probes to find prior-driven datasets (MMBU Table 3, MIRAGE).
   - Report paired bootstrap confidence intervals (Jeong et al.).
8. **Parameter-efficiency arithmetic (Track 3).**
   - Using the brief's S = base × (4.66e9/P)^0.1: P = 0.8B gives ×1.193, 2B ×1.088, 3B ×1.045, and 4B ×1.015.
   - A 4B entry therefore needs about 17.5% higher base than our 0.8B just to tie. In HuluOPD the distilled 4B and 0.8B students differ by only about 4–6% relative, which favours the 0.8B.
   - How P is counted for MoE A3B models such as Sage-Med or Qwen3.5-35B-A3B is a rules question outside this brief.

### Gaps
- There is no public evidence on 0.8B-class VLMs trained on hundreds of biomedical classification datasets at once. HuluOPD (5 modalities, about 90 datasets) is the closest.
- It is unknown whether Qwen3.5 small models follow Qwen3-VL's 0–1000 coordinate convention. The team can check this locally from the model's processor and chat template.
- The effect of full-context vs no-context training prompts rests on a 2-model ablation in the MMBU paper; we would need our own ablation.
- I found but did not read three potentially relevant papers on fast decisions and grounding for small medical VLMs: MedJev, a "System One" medical decision model ([arXiv 2611.20992](https://arxiv.org/abs/2611.20992)); MedSIGHT ([arXiv 2606.06760](https://arxiv.org/abs/2606.06760)); and Localization Lens ([arXiv 2610.04502](https://arxiv.org/abs/2610.04502)).
