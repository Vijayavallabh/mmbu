# Track 3 small-base scan (2026-12-04)

Scope: open-weight VLMs with at most 4.66e9 total parameters, released or updated since 2026-01-01, plus strong late-2025 models, as possible replacements for Qwen3.5-0.8B before the Dec 10 base deadline.
Method: Hugging Face repo metadata (API safetensors totals, configs, licence tags, gating), model cards, licence text, the vLLM v0.32.0 and transformers v5.19.0 source registries, the ms-swift model list and the MMBU paper. No weights or data were downloaded, no terms were accepted, and no evaluation data was opened.
Evidence key: [S] strong (repo metadata, configs, pinned-tag source files, paper tables). [M] medium (benchmark numbers that one vendor measured, including numbers it reports for rival models). [W] weak (vendor claims without numbers in text, numbers only in images, a single in-house aggregate).
Multiplier: (4.66e9/P)^0.1. Break-even: the base accuracy a candidate needs, relative to Qwen3.5-0.8B's, to tie its score S.

## Takeaway

1. **No new architecture beats the incumbent on score economics.** Every small VLM in this period that runs on the runner and is not just Qwen3.5 must beat Qwen3.5-0.8B's base accuracy by 2-16% before its smaller multiplier is offset (table below), and none has medical or fine-grained evidence that it can. LFM3-VL-2B is the strongest new small model, but vLLM 0.32.0 and transformers 5.19.0 cannot load it.
2. **The only cheap pilots are two drop-in Qwen3.5-0.8B derivatives from Tether/QVAC.**
   - `qvac/VisionPsy2-850M` (2026-10-23, P = 852,985,920). It has the same architecture, the same vocabulary and a byte-identical chat template. Its developers claim a 69.30 in-house average against 59.70 for Qwen3.5-0.8B and 69.25 for Qwen3.5-2B. [S] for the facts, [W] for the scores.
   - `qvac/VisionPsy2-490M` (2026-10-27, P = 487,670,592). It is a depth-, width- and vocabulary-pruned Qwen3.5-0.8B. Its multiplier is 6.0% higher than the 0.8B's, so it needs only 0.943x the 0.8B base accuracy to break even. [S] for the facts.
3. **Free gain with no base change.** The safetensors of Qwen3.5-0.8B hold an MTP head of 20,452,864 parameters, and its tied embedding table is 254.3M, 29.1% of P.
   - Dropping the MTP head gives +0.24% S.
   - Also trimming the vocabulary from 248,320 to 64K-144K tokens gives +1.6% to +2.8% S. VisionPsy2-490M shows that a trimmed Qwen3.5 tokenizer still loads with stock code.
   - Both are packaging changes, so they need user approval and organizer confirmation.
4. **MedGemma is out for Track 3.**
   - MedGemma-2-E4B-it is 7,996,156,490 parameters and an E-model, so it is invalid.
   - MedGemma-1.5-4B is valid at 4.30B but gated (HAI-DEF terms), has a multiplier of 1.008 (-14.7% versus the 0.8B), and scores below Gemma-3-4B on most closed MMBU tasks and 0.000 on open detection.
5. **Verdict: yes, one short pilot, but only of the drop-in derivatives.**
   - Pilot VisionPsy2-850M, and VisionPsy2-490M as well if a second GPU slot is free, against Qwen3.5-0.8B with the identical recipe.
   - Do not pilot any new-architecture candidate before Dec 10.

## Gates every candidate must pass

- **(G1) Size:** P is at most 4.66e9, counted from the safetensors total, including the vision tower and all embeddings.
- **(G2) Runner:** the model loads in stock vLLM 0.32.0 and transformers 5.19.0 without trust_remote_code.
- **(G3) Weights and licence:** public, ungated BF16 weights under a licence compatible with our CC BY-NC-SA 4.0 release.
- **(G4) Training:** ms-swift support is preferred, since our pipeline uses it.

Runner support was checked by grepping for each architecture name in:
- [vllm v0.32.0 registry.py](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/model_executor/models/registry.py)
- [vllm v0.32.0 transformers_utils/config.py](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/transformers_utils/config.py)
- [transformers v5.19.0 auto_mappings.py](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/auto/auto_mappings.py)

ms-swift support comes from [Supported-models-and-datasets.md (main)](https://github.com/modelscope/ms-swift/blob/main/docs/source_en/Instruction/Supported-models-and-datasets.md). All of these are [S].

## Candidates that pass G1 and G2 (sorted by P)

Totals come from `https://huggingface.co/api/models/<repo>` (safetensors.total) [S].

**Abbreviations used in the table and below**

| Short form | Meaning |
|---|---|
| MMB | MMBench |
| RWQA | RealWorldQA |
| RefCOCO-M | the RefCOCO-M grounding benchmark (a different metric from RefCOCO avg) |
| VP2 | VisionPsy2 |
| tf | transformers |
| MCPM | MiniCPM-V |
| NMV | North-Micro-Vision-Instruct |
| Q | Qwen3.5 (so Q2B is Qwen3.5-2B) |
| G4E2B | Gemma-4-E2B |
| in-house | the vendor's own evaluation |

| Model (created) | P total | mult (vs 0.8B) | break-even | Licence / gated | Arch; vLLM 0.32.0 / tf 5.19.0 | ms-swift | Published evidence at similar P | Call |
|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen3.5-0.8B (2026-02-28) | 873,438,784 (of which MTP head 20,452,864) | 1.1823 | 1.000 | Apache-2.0 / no | Qwen3_5ForConditionalGeneration; yes / yes | yes (qwen3_5) | Card, non-thinking: SLAKE 59.5, PMC-VQA 45.5, MedXpertQA-MM 25.3, RefCOCO avg 77.8, CountBench 68.6, MMStar 55.9 [M] | incumbent |
| qvac/VisionPsy2-490M (2026-10-27) | 487,670,592 | 1.2532 (+6.0%) | 0.943 | Apache-2.0 / no | Same class; config: 16 layers (from 24), MLP 1828 (from 3584), vocab 144,256 (from 248,320), no MTP, vision tower unchanged, no auto_map [S]; vLLM yes by arch | qwen3_5 type (inferred) | In-house 26-benchmark average 60.98 vs Qwen3.5-0.8B 59.70 [W]. MMMU 32.33, so knowledge drops [W]. Vocabulary pruned to Latin/ASCII/emoji | pilot B (optional) |
| qvac/VisionPsy2-850M (2026-10-23) | 852,985,920 | 1.1851 (+0.2%) | 0.998 | Apache-2.0 / no | Qwen3.5-0.8B minus MTP: vocab 248,320, 24 layers, tied, no auto_map; chat template sha256 identical to Qwen3.5-0.8B's [S] | qwen3_5 type (inferred) | In-house, non-thinking: 69.30 vs Q2B 69.25, Q0.8B 59.70, MCPM-4.7-1B 66.27, LFM3-VL-2B 68.36 [W]. That harness gives Q0.8B MMB v1.1 60.45 against 68.0 on Qwen's own card, so part of the gain is answer-format alignment | **pilot A** |
| openbmb/MiniCPM-V-4.6 (2026-04-13) | 1,300,428,016 | 1.1361 (-3.9%) | 1.041 | Apache-2.0 / no | MiniCPMV4_6ForConditionalGeneration; yes / yes. LM = Qwen3.5-0.8B shape (24 layers, hidden 1024); vision = SigLIP2-so400m shape (27 layers, 1152 wide, 980 px, patch 14) [S] | yes (minicpmv4_6; Megatron yes) | Claims "outperforms Qwen3.5-0.8B on most tasks, Qwen3.5-2B-level on OpenCompass, RefCOCO, HallusionBench, MUIRBench, OCRBench"; numbers only in images [W] | no (new pipeline; no medical evidence) |
| openbmb/MiniCPM-V-4.7-1B (2026-10-06) | 1,554,476,272 | 1.1160 (-5.6%) | 1.059 | Apache-2.0 / no | MiniCPMV4_7; yes / yes. Same LM and vision shapes as 4.6, but an untied LM head adds about 254M [S] | yes (needs tf >= 5.18) | Liquid's table: average 57.5 vs Q2B 64.0 [M]. VP2's table: 66.27 vs Q0.8B 59.70 [M] | no |
| LiquidAI/LFM2.5-VL-450M (2026-04-08) | 448,718,848 | 1.2637 (+6.9%) | 0.936 | LFM Open License v1.0 (Apache-derived; commercial use capped at US$10M revenue; derivatives allowed with licence and notices) / no | Lfm2VlForConditionalGeneration; yes / yes | not listed (TRL/Unsloth notebooks) | MMStar 43.0, RWQA 58.4, MMB 60.9, MMMU 32.7, CountBench 73.3, RefCOCO-M 81.3 [M]. Card: "not well-suited for knowledge-intensive tasks". VP2-490M beats it on 25 of 26 benchmarks [W] | no (VP2-490M dominates) |
| LiquidAI/LFM2.5-VL-1.6B (2026-01-05) | 1,596,625,904 | 1.1131 (-5.9%) | 1.062 | LFM v1.0 / no | Lfm2Vl; yes / yes | not listed | MMStar 50.7, MMMU 40.6, both below Qwen3.5-0.8B's card [M]. Cohere's table: RefCOCO 0.581 vs Q2B 0.785 [M] | no |
| Qwen/Qwen3.5-2B (reference) | 2,274,069,824 | 1.0744 (-9.1%) | 1.100 | Apache-2.0 / no | yes / yes | yes | Our 2B fine-tune ties the 0.8B on score, which implies its base accuracy is about 1.10x the 0.8B's | reference |
| CohereLabs/North-Micro-Vision-Instruct (2026-08-10) | 2,484,847,856 | 1.0649 (-9.9%) | 1.110 | Apache-2.0 / no | CohereCompass; yes / yes. The card still says vLLM support is "coming soon", but the class is in the v0.32.0 registry | not listed | Cohere's own table: below Q2B on MMB (0.687 vs 0.760), MMStar (0.518 vs 0.614), RefCOCO (0.732 vs 0.785) and MMMU (0.329 vs 0.474) [M] | no |
| mistralai/Ministral-3-3B-Instruct-2512 (Dec 2025) | 3,849,090,048 | 1.0193 (-13.8%) | 1.160 | Apache-2.0 / no (instruct repo is FP8; a -BF16 repo exists) | Mistral3; yes / yes | yes (mistral_2512) | Cohere's table: MMStar 0.531, RefCOCO 0.317, MMMU 0.508 [M] | no |
| InternVL3.5-1B-HF / 2B-HF (Aug 2025) | 1,060,897,792 / 2,348,347,392 | 1.1595 / 1.0709 | 1.020 / 1.104 | Apache-2.0 / no | InternVLForConditionalGeneration; yes / yes. Repos carry a custom_code tag | yes (internvl3_5) | LFM card: 1B MMStar 50.3 [M]. VP2's table: 1B 58.90 vs Q0.8B 59.70 [W] | no (old; 4B-HF is 4,732,489,216, over the limit) |
| SmolVLM2 256M / 500M / 2.2B (Feb 2025; card updated Nov 2026) | 256,484,928 / 507,482,304 / 2,246,784,880 (F32) | 1.336 / 1.248 / 1.076 | 0.885 / 0.947 / 1.099 | Apache-2.0 / no | SmolVLM; yes / yes | not listed | 500M: MMStar 38.2, MMMU 34.1 [M]. Dominated by LFM2.5-VL-450M and VP2-490M | no |
| ibm-granite/granite-vision-5.0-4b (2026-10-14) | 3,997,203,904 | 1.0155 | 1.164 | Apache-2.0 / no | Granite4Vision; yes / yes | not listed | Document, chart and table specialist | no |
| tencent/WeVisOne-VL-2B (2026-10-22) | 2,441,744,384 | 1.0670 | 1.108 | Apache-2.0 / no | Qwen3VL; yes / yes | qwen3_vl | Perception specialist (detection, pointing, counting, segmentation). Masks need an extra mask_decoder.pt and a pip package (paper 2610.31329) | no (possible idea source for detection output formats) |
| google/medgemma-1.5-4b-it (2026-01-07) | 4,300,079,472 | 1.0081 | 1.173 | HAI-DEF / gated (auto) | Gemma3; yes / yes | not listed | MMBU Table 2: closed ungrounded F1 0.278 vs 0.296 for Gemma-3-4B; open detection 0.000 [S] | no (gated, flat) |
| MBZUAI/MedMO-4B-Next (2026-03-11) | 4,437,815,808 | 1.0049 | 1.177 | Apache-2.0 / no | Qwen3VL; yes / yes | qwen3_vl | Reports OmniMedVQA 90.6 [M]. OmniMedVQA is on our denylist, so its training data probably overlaps that set: a compliance risk | no |

## Ruled out (fails G1 or G2) [S]

**Over 4.66B, or an E-model**
- **Gemma 4 E2B-it:** 5,123,178,051. Gemma 4 is Apache-2.0 and ungated.
- **Gemma 4 E4B-it and MedGemma-2-E4B-it:** 7,996,156,490 each.
- **Gemma 4 12B:** no small non-E Gemma 4 exists.
- **InternVL3.5-4B-HF:** 4,732,489,216.
- **Molmo2-4B:** 4,850,869,200.
- **Molmo3-4B (2026-11-24):** 4,876,182,016, and it needs custom code.
- **Microsoft Mage-VL:** 4,741,793,792.
- **Hulu-Med-4B:** 4,833,079,536.
- **Tencent WeVisOne-VL-4B:** 4,830,581,248.
- **Moondream 3:** moondream3-preview is 9,268,626,928 and moondream3.1-9B-A2B (2026-06-30) is 9,273,869,808.
- **Phi-4-multimodal-instruct:** 5,574,460,384, and it needs custom code. No Phi-5 vision model exists.
- **Inkling 2 Small:** thinkingmachines/Inkling-2-Small is 594,050,672,720. It is not small.

**Runner cannot load it**
- **LiquidAI/LFM3-VL-2B (2026-10-19; 1,918,181,888: 1.73B LM, 164M vision, 25M projector):** neither registry has lfm3_vl. The card needs transformers >= 5.21, and ms-swift lists it with transformers >= 5.23.
  - It is the strongest new small model: Liquid's 62-benchmark table gives it 71.4 with thinking and 62.1 without, against 64.0 for Qwen3.5-2B and 73.4 for Qwen3.5-4B, with visual grounding 77.3 against 61.2 for Qwen3.5-2B [M].
  - Watch it, but it is unusable on vLLM 0.32.0.
- **LFM3-Omni-2B and Liquid d1-*:** they use the same LFM3 or a custom D1 architecture.
- **PerceptronAI Isaac-0.2-1B (1,268,091,120) and 2B-Preview (2,567,073,008):** CC-BY-NC-4.0 and custom code. vLLM 0.32.0 has an Isaac model and config, but transformers 5.19.0 has none.
- **xiaomi-research/xiaomi-lens-0 (4,622,144,192):** the custom XiaomiLensQwen3_5 class plus a mask decoder.
- **nvidia/LocateAnything-3B (3,830,665,968):** NVIDIA licence and custom code.
- **Custom code:** jina-vlm (2,481,403,760; CC-BY-NC), vikhyatk/moondream2 (1,927,237,104), Ovis2.5-2B (2,570,429,672; Ovis2.6 exists only as 30B-A3B and 80B-A3B), MiniCPM-V-4 (4,059,533,040), AndesVL, and Florence-2 (not a chat model; no 2026 successor).

**Not released**
- No SmolVLM3 exists; HuggingFaceTB has published no VLM since Feb 2025.
- No InternVL4 exists; OpenGVLab's last VLMs date from Sep-Oct 2025.
- Qwen has released no small model after Qwen3.5. Qwen-Drive-1.0-4B is a domain fine-tune.

## Published results on medical, fine-grained and perception benchmarks

- **Qwen3.5 card, medical, thinking/non-thinking:**

  | Benchmark | Qwen3.5-0.8B | Qwen3.5-2B | Qwen3-VL-2B |
  |---|---|---|---|
  | SLAKE | 62.6 / 59.5 | 74.4 / 67.5 | 61.1 |
  | PMC-VQA | 40.4 / 45.5 | 48.8 / 54.0 | 42.4 |
  | MedXpertQA-MM | 17.1 / 25.3 | 26.9 / 19.1 | 13.0 |

  These are the only published medical VQA numbers at 2B parameters or fewer among the candidates (https://huggingface.co/Qwen/Qwen3.5-0.8B) [M].
- **Grounding and counting, same card:**

  | Benchmark | Qwen3.5-0.8B | Qwen3.5-2B |
  |---|---|---|
  | RefCOCO avg | 79.3 / 77.8 | 84.8 / 84.3 |
  | CountBench | 77.0 / 68.6 | 91.4 / 86.8 |
  | ODinW13 | 31.6 / 33.2 | 35.9 / 40.5 |

  [M]
- **MMBU paper (arXiv 2606.06696 v2, Tables 2 and 7):**
  - It evaluates no model of 2B or fewer. The smallest are Qwen2.5-VL-3B, Qwen3-VL-4B, Gemma-3-4B and MedGemma(-1.5)-4B.
  - Open detection F1: Qwen3-VL-4B 0.001, Gemma-3-4B 0.025, MedGemma-1.5-4B 0.000.
  - So no published MMBU evidence favours any new small base [S].
- **Rival-measured comparisons:**
  - Cohere's North-Micro-Vision card (https://huggingface.co/CohereLabs/North-Micro-Vision-Instruct): Qwen3.5-2B leads that table on MMB, MMStar, RWQA, OCRBench and RefCOCO, despite the vendor being a competitor [M].
  - Liquid's LFM3-VL-2B card (https://huggingface.co/LiquidAI/LFM3-VL-2B): averages 64.0 for Q2B, 57.5 for MiniCPM-V-4.7-1B and 53.6 for Gemma-4-E2B [M].
- **No fine-grained species or cell benchmarks** (FGVC style) appear on any of these cards.

## Verdict

**Yes, but only drop-in Qwen3.5-0.8B derivatives are worth a short pilot before Dec 10.** Start by about Dec 6 so a decision is possible by Dec 9.

**Pilot A: qvac/VisionPsy2-850M.**
- Change only the model path in the existing Qwen3.5-0.8B recipe: same data, steps and seed.
- It needs no new code: the architecture, tokenizer and chat template are identical (our compliance rule keeps the template byte-identical).
- Switch only if the gain lies outside run-to-run noise. A tie is not worth the extra provenance and disclosure burden, because the +0.24% from dropping MTP is available without switching.
- Expect little: the vendor's +9.6 comes from in-house runs and is partly answer-format alignment, which our own SFT already provides; and our accuracy is limited by data coverage.

**Pilot B: qvac/VisionPsy2-490M, only if a second GPU slot is free.**
- It uses the same pipeline. Switch if its base is at least about 0.96x the 0.8B run (0.943x is the exact break-even).
- Pre-check first: tokenize every training label string with its pruned tokenizer and look for garbled or byte-fallback output on Greek letters, µ and °.
- Main risk: the knowledge loss shown by its MMMU of 32.33.

**Do not pilot before Dec 10:**
- **MiniCPM-V-4.6.** It is the only candidate with a materially bigger vision tower on the same LM, but it needs +4.1% to break even and a new processor, template and box format. In VP2's table, VP2-850M, with Qwen's small ViT, beats MiniCPM's 4.7-1B (same vision tower).
- **LFM2.5-VL, North-Micro-Vision, Ministral-3-3B, InternVL3.5 and SmolVLM2.**

**Revisit after Dec 10 only if the organizers update the runner:** LFM3-VL-2B.

## Needs a user or organizer decision before acting

1. **Third-party base.** Is a community derivative such as Tether/QVAC's acceptable as the declared Step-1 base? If unsure, ask the organizers.
2. **Base training data.** It would enter our disclosure:
   - VisionPsy2 was further trained on [nvidia/Nemotron-Image-Training-v3](https://huggingface.co/datasets/nvidia/Nemotron-Image-Training-v3) (CC-BY-4.0; its 76 subsets include pmc_vqa and slake_med).
   - It was also trained on a subset of [HuggingFaceM4/FineVision](https://huggingface.co/datasets/HuggingFaceM4/FineVision) (185 subsets including pathvqa, vqarad and pmc_vqa(mathv360k); subset licences vary).
   - Neither lists a denylisted set by name. This was checked only from subset names in dataset metadata [M].
3. **Packaging changes on our own Qwen3.5-0.8B checkpoint.**
   - Changes: dropping MTP (+0.24% S); also trimming the vocabulary (to 144,256: +1.58%; to 100K: +2.22%; to 64K: +2.78%).
   - These keep the declared base and could be done after Dec 10.
   - They change the tokenizer IDs, though not the chat template text, and they target the P term. Treat them like other packaging deviations: get user approval and organizer confirmation first. Byte-level BPE fallback must be kept for rare symbols.

## Asides for the MedGemma 2 and Track 2 thread (outside this task's scope)

- **The licence-clean twin of MedGemma 2.** google/medgemma-2-26B-A4B-it (25,805,936,206 parameters; gated; HAI-DEF) has exactly the same total as its parent google/gemma-4-26B-A4B-it, which is Apache-2.0 and ungated (gated=false) [S]. If a Gemma-4-family Track 2 base is wanted, the parent avoids HAI-DEF gating.
- **thinkingmachines/Inkling-2-Mini (2026-11-17) is not usable on the runner.**
  - Hugging Face counts it at 26,388,646,440, but the checkpoint is NVFP4 (modelopt; U8 holds 20.38B packed), so the true parameter count is higher and the weights are not BF16.
  - Inkling2LoopForConditionalGeneration is in neither vLLM 0.32.0 nor transformers 5.19.0 [S].

## Sources

1. HF API listings (pipeline_tag image-text-to-text and any-to-any, sorted by likes, trending and createdAt; per-author listings) and per-repo metadata: `https://huggingface.co/api/models/<repo>` [S]
2. vLLM v0.32.0 registry.py and transformers_utils/config.py (links above) [S]
3. transformers v5.19.0 models/auto/auto_mappings.py [S]
4. ms-swift Supported-models-and-datasets.md (main) [S]
5. https://huggingface.co/Qwen/Qwen3.5-0.8B (benchmark table) and its config.json [M]/[S]
6. https://huggingface.co/qvac/VisionPsy2-850M with its config.json and chat_template.jinja [W]/[S]
7. https://huggingface.co/qvac/VisionPsy2-490M with its config.json [W]/[S]
8. https://huggingface.co/openbmb/MiniCPM-V-4.6 and https://huggingface.co/openbmb/MiniCPM-V-4.7-1B with their config.json files [W]/[S]
9. https://github.com/OpenBMB/MiniCPM-o/blob/main/docs/minicpm_v4dot7_en.md and minicpm_v4dot6_en.md (numbers in images only) [W]
10. https://huggingface.co/LiquidAI/LFM2.5-VL-450M and https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B [M]
11. https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B/blob/main/LICENSE (LFM Open License v1.0) [S]
12. https://huggingface.co/LiquidAI/LFM3-VL-2B [M]
13. https://huggingface.co/CohereLabs/North-Micro-Vision-Instruct [M]
14. https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512 [S]
15. https://huggingface.co/ibm-granite/granite-vision-5.0-4b [S]
16. https://huggingface.co/tencent/WeVisOne-VL-2B [S]
17. https://huggingface.co/xiaomi-research/xiaomi-lens-0 [S]
18. https://huggingface.co/MBZUAI/MedMO-4B-Next [M]
19. arXiv 2606.06696 v2 (MMBU), Tables 2 and 7 [S]
20. https://huggingface.co/thinkingmachines/Inkling-2-Mini config.json [S]
21. HF dataset metadata for HuggingFaceM4/FineVision and nvidia/Nemotron-Image-Training-v3 (subset names only) [M]
