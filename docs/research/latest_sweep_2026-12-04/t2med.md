# t2med: Track 2 and medical bases (MedGemma 2, Gemma 4 and other open instruct VLMs at or under 27B total), 2026-12-04

Evidence tags:
- **[S]** primary source read today: official terms, model card, repo metadata, source code, or a controlled multi-model study.
- **[M]** primary but self-reported, single-study or vendor claim.
- **[W]** secondary, not re-read today, or inferred mapping.
- **[I]** our own logs.
- **[C]** computed here.

Repo metadata (safetensors totals, gating, licence tags, architectures), chat templates and the vLLM v0.32.0 model registry were saved under `/home/prachh/work/mmbu/scratch/research_1204/t2med_hfmeta/`.

Nothing was downloaded beyond metadata and templates: no weights or data. No terms were accepted, no gated file was opened, and no evaluation data was opened. No project numbers went into any web query.

## Takeaway

**Keep Qwen3.5-9B as the Track 2 base. Declare neither MedGemma 2 nor any other listed model on current evidence.**

Why the scoring favours our base:
- S2 = (0.8T + 0.2C) x (T − T_base). At our operating point, one point of T_base costs as much S2 as 0.78 points of final T [C].
- Our base's default thinking already gives it a structurally low T_base. Stock Qwen3.5-9B under default settings scores dev T 0.1335. It truncates 1,264 of 3,147 Pass-1 answers (40.2%), and its Pass-1 parse rate is 0.598 [I].
- Any base that answers without truncation, or knows more medicine zero-shot, raises T_base. That is exactly what the formula penalises.

**Why not MedGemma 2** (the user's question). The reasons are independent, and any one of them is enough:
1. **Licence.**
   - Both sizes are gated and governed by the HAI-DEF Terms of Use, which must be accepted to download.
   - The terms let us distribute a fine-tuned derivative publicly. They contain no gating clause.
   - However, the terms require us to pass the HAI-DEF use restrictions on "as an enforceable provision", ship a copy of the terms, and add a NOTICE file.
   - CC BY-NC-SA 4.0 §3(b)(3) forbids adding restrictions to Adapted Material. Under our strict reading the weights are Adapted Material of NC-SA data, so a MedGemma 2 derivative cannot be released cleanly under CC BY-NC-SA 4.0.
   - HAI-DEF also counts distillation into another model, and training on synthetic MedGemma outputs, as producing a "Model Derivative". So using MedGemma 2 as a teacher would carry the same licence into the Track 3 student.
2. **Scoring.**
   - MedGemma 2 is pre-adapted: the vendor's medical gains over Gemma 4 (e.g. PathMCQA 68.0 vs 49.6) land in T_base, not in our delta.
   - Its template turns thinking off by default, so it loses the truncation handicap that keeps our T_base low.
   - The MMBU paper found the MedGemma line flat on MMBU.
3. **Rule risk.** Our plan still lists "medically pre-adapted bases" as something to avoid, because an earlier draft rule may still apply. That organizer question is unanswered.
4. **Track 3.** Neither size is eligible:
   - 26B-A4B has 25.8B total parameters.
   - E4B has 8.0B total including per-layer embeddings, which the FAQ counts.
5. **Cost.**
   - It would be a new MoE training stack (25.8B total) for a base that must be declared by Dec 10.
   - Gemma 4 26B-A4B-it has the same architecture and the same parameter count, under Apache-2.0 and ungated. It beats MedGemma 2 on licence and almost certainly has the lower (better for us) T_base.

**The only kind of switch that could raise S2** is a base whose default-settings T_base is clearly below ours (≤ ~0.12 on dev) and that still fine-tunes to the break-even T in the table below.
- Strong, medical or non-thinking bases move the wrong way.
- Weak or thinking-by-default bases (MiMo-VL-2508, GLM-4.6V-Flash, OctoMed-8B) could in principle win on delta. Picking a base for its low default score could look like metric gaming, so it needs the user's sign-off (CLAUDE.md escalation rule) before anyone tests it.

**Cheapest decisive test (about 1-2 GPU-h, before Dec 10).**
- Run stock Gemma 4 26B-A4B-it under default settings (thinking off, max_new_tokens 4,096, strict official parser) on the same items where stock Qwen3.5-9B was scored under its default (thinking on).
  - Use dev: compliance §2(e) allows judge-scoring stock bases, and the stock 9B is already scored there.
  - Add MSV-OOD as a second signal, since the FAQ discourages dev as the only signal.
- Rule: a switch needs roughly 0.8 x (T_base_candidate − 0.1335) more final T than our 9B.
  - If the candidate's T_base is ≥ 0.15, stop. Break-even would then need at least +1.3 final-T points, with no evidence that a 3.8B-active MoE delivers that on coverage-limited data. MedGemma 2 would score higher still, so it is ruled out without being downloaded.
  - If T_base ≤ 0.12, run a 1-epoch SFT pilot on v9.1 that must reach the break-even T in the table.
  - In between, default to stop.

## Scoring arithmetic [C from I]

- **Formula.** S_Adapt = (0.8T + 0.2C) x (Acc_med − Acc_base): Track 2 section of the brief, repo copy `MMBU_challenge_update.pdf`. The organizer e-mail of 2026-12-04 adds: "Track 2 base is measured with default settings" (`docs/office_hours_log.md`) [S].
- **Current numbers (dev, local judge).**
  - SFT 9B v9.1: base 0.3468, T 0.2536, so C = 0.7196.
  - Stock 9B: T 0.1335.
  - S2 = 0.3468 x 0.1201 = **0.04165**. Sources: `logs/dev_scores/sft_t2_9b_v91.json`, `stock_qwen3.5_9b.json`, `internal_levers.md` [I].
- **Sensitivities.**
  - dS2/dT_base = −0.347 per unit.
  - dS2/dT = +0.443 per unit.
  - So 1 point of T_base is worth 0.78 points of final T [C].
- **Stock 9B, default thinking:**
  - max_new_tokens 4,096
  - Pass-1 truncated 1,264/3,147 (40.2%)
  - unclosed think 1,214
  - parse_ok 0.5983
  - accuracy among parsed items 0.1335/0.5983 = 0.223 [I] [C]

  If a base answered every item without truncation at that rate, T_base could reach about 0.22 and S2 would drop by about 75%. This upper bound shows how much default thinking is worth to us. Truncated items are likely the harder ones, so the true gain is smaller [C, inference].
- **Break-even final T** for a candidate base, with C held at 0.72:

| Candidate T_base | Break-even T | vs our 9B v9.1 (0.2536) |
|---|---|---|
| 0.08 | 0.213 | −4.1 pts |
| 0.10 | 0.228 | −2.6 |
| 0.12 | 0.243 | −1.1 |
| 0.1335 (stock 9B) | 0.254 | 0 |
| 0.15 | 0.267 | +1.3 |
| 0.17 | 0.283 | +2.9 |
| 0.20 | 0.307 | +5.3 |
| 0.22 | 0.323 | +7.0 |

- **What capacity buys us.**
  - Within Qwen3.5, on the same data, the elasticity of ln T to ln P is 0.124 [I]. Taken at face value, 25.8B total vs 9.65B gives about +3.3 T points.
  - That figure is an upper bound: the MoE has only 3.8B active, the comparison crosses model families, and dev accuracy is coverage-limited (22-25% of items covered at ~0.70, the rest at 0.02-0.10) [I].
  - A Gemma-4-class base therefore breaks even only if its T_base is ≤ ~0.16.

## Candidate table (≤27B total unless marked)

Totals come from HF safetensors metadata; vLLM status from the v0.32.0 registry [S].

| Model | Total params | Active | Licence / gating | Default thinking (sets T_base) | vLLM 0.32.0 / custom code | MMBU or comparable evidence | Track 2 verdict |
|---|---|---|---|---|---|---|---|
| **Qwen3.5-9B (ours)** | 9,653,104,368 | dense | Apache-2.0, ungated | **On** (template thinks unless enable_thinking=false; card: "thinking mode by default") | yes / none | MMMU-Pro 70.1, MedXpertQA-MM 49.9, SLAKE 79.0 (card) [M]; dev T 0.1335 stock → 0.2536 SFT [I] | keep |
| MedGemma 2 26B-A4B-it | 25,805,936,206 | 3.8B (card) | HAI-DEF, gated (auto-approve) | Off (card examples; toggled by `<\|think\|>` in system prompt) | yes (Gemma4) / none | vs Gemma 4 26B: PathMCQA 68.0/49.6, US-DermMCQA 77.2/70.2, MIMIC-CXR 89.8/84.9, CheXpert 51.2/49.3 [M]; no MMBU | no (licence, T_base, rule risk) |
| MedGemma 2 E4B-it | 7,996,156,490 (PLE incl.) | 4.5B effective | HAI-DEF, gated | Off | yes / none | text: MedQA 82.3 vs Gemma 4 E4B 74.0 [M] | no; invalid for Track 3 |
| Gemma 4 26B-A4B-it | 25,805,936,206 | 3.8B (8 of 128 experts + 1 shared) | Apache-2.0, ungated | **Off** (`enable_thinking \| default(false)`) | yes / none | MMMU-Pro 73.8, MedXpertQA-MM 58.1 (card) [M] | only clean "bigger" option; likely higher T_base; test first |
| Gemma 4 12B-it ("Unified") | 11,959,730,224 | dense, encoder-free, no PLE | Apache-2.0 | Off (Gemma 4 toggle) [W] | yes (Gemma4Unified) / none | none found | untested new architecture; no |
| Gemma 4 31B-it | 31,273,088,876 | dense | Apache-2.0 | Off | yes | MedXpertQA-MM 61.3 [M] | over 27B |
| InternVL3.5-8B-HF / 14B-HF / GPT-OSS-20B-A4B-HF | 8,528,318,464 / 15,119,523,840 / 21,232,768,704 | dense / dense / ~4B | Apache-2.0 | Off (thinking needs a special system prompt) | yes / none (HF format) | InternVL3.5-8B: MMBU open ungrounded 0.110 (closed 0.381), among the best open 8B zero-shot [S] | high zero-shot means high T_base; no |
| InternVL3.5-30B-A3B-HF | 30,848,730,112 | ~3B | Apache-2.0 | Off | yes | — | over 27B |
| InternVL4 | — | — | — | — | — | no OpenGVLab InternVL4 repo exists; successors are Intern-S2 (36.1B) and Sage | n/a |
| GLM-4.6V-Flash | 10,292,777,472 | dense | MIT | **On** (template adds an empty think only for enable_thinking=false or "/nothink") | yes (Glm4v) / none | no medical numbers on card | low-T_base candidate; new pipeline; user call |
| GLM-4.1V-9B-Thinking | 10,292,777,472 | dense | MIT | always thinks | yes / none | — | same as above |
| MiMo-VL-7B-RL-2508 | 8,306,217,216 | dense | MIT | **On**; "/no_think" must end the user message | yes (Qwen2.5-VL arch) / none | MMMU 70.6 [M] | low-T_base candidate; older backbone |
| Kimi-VL-A3B-Instruct / -Thinking-2506 | 16,407,657,776 | ~3B (A3B) [W] | MIT | Instruct off / Thinking always | yes (KimiVL) / **custom code** (.py modeling, processing, tokenizer) | — | excluded (trust_remote_code) |
| Hulu-Med 4B / 7B / 14B | 4,833,079,536 / 8,044,744,944 / 15,212,577,520 | dense | Apache-2.0 | — | **not in vLLM registry** / custom code (HulumedQwen2/3) | — | excluded |
| Hulu-Med-Flash-Preview-27B / Hulu-Med-30A3 | 30,324,224,752 / 31,070,754,032 | dense / ~3B | Apache-2.0 | — | yes (Qwen3.5 / Qwen3-VL-MoE) | — | over 27B; the 27B is >27B active, so API required |
| Lingshu-7B (-32B) | 8,292,166,656 (33,452,718,336) | dense | MIT | none (Qwen2.5-VL template) | yes / none | MMBU: Lingshu-7B closed 0.150 vs base 0.249; open 0.047 vs 0.043 [S] | degraded vs base; trained on MIMIC-CXR [W]; no |
| Sage-Med-Preview | 35,253,613,888 (**F32**) | ~3B | no licence tag on HF | — | yes (InternS2Preview) / **custom code** | 58.26% avg on 31 benchmarks (own) [M] | excluded (size, custom code, licence unclear) |
| OctoMed-8B (= MMBU's "OctoMed-2-8B" [W]) / OctoMed-4B | 8,767,123,696 / 4,826,771,968 | dense | Apache-2.0 | **On**: `<think>` by default; card recommends 8,192 new tokens | yes (Qwen3-VL) / none | OctoMed-2-8B vs Qwen3-VL-8B: open ungrounded 0.081 vs 0.088, closed 0.342 vs 0.321 [S] | pre-adapted, training data undisclosed (8M R1/GPT-4o traces); no |

## Cited findings

### MedGemma 2
- **Repos and dates.**
  - `google/medgemma-2-26B-A4B-it` and `google/medgemma-2-E4B-it` were created 2026-12-01. The card's release notes say "Dec 3, 2026: Initial release". Gated "auto"; licence tag "other" (HAI-DEF). Both use the `Gemma4ForConditionalGeneration` architecture [S]. Links: [26B card](https://huggingface.co/google/medgemma-2-26B-A4B-it), [E4B card](https://huggingface.co/google/medgemma-2-E4B-it), [HF API](https://huggingface.co/api/models/google/medgemma-2-26B-A4B-it).
- **Parameters.**
  - Safetensors totals: 25,805,936,206 and 7,996,156,490. These are exactly the parameter counts of gemma-4-26B-A4B-it and gemma-4-E4B-it.
  - The card says "no modifications to the Gemma 4 base architecture". It gives 25.2B total / 3.8B active for the 26B; the gap to 25.8B is the ~550M vision encoder. The E4B is about 8B with per-layer embeddings, 4.5B effective [S].
- **Thinking.**
  - Enabled by `<|think|>` at the start of the system prompt, or `enable_thinking=True`. The card examples pass `enable_thinking=False`.
  - The card's budgets: 1,024-4,096 new tokens without thinking, 8,192-16,384 with thinking [S]. The gated template was not read.
  - The organizers' runner gives no system prompt, so default settings mean no thinking [C].
- **Results vs Gemma 4 26B** (card) [M, vendor]:
  - MIMIC-CXR macro-F1 89.8 vs 84.9
  - CheXpert 51.2 vs 49.3
  - PathMCQA 68.0 vs 49.6
  - US-DermMCQA 77.2 vs 70.2
  - Chest ImaGenome IoU 54.2 vs 34.1
  - The 4B is below MedGemma 1.5 4B on some imaging tasks (MIMIC-CXR 86.3 vs 89.5; PathMCQA 63.3 vs 70.0).
  - No SLAKE, VQA-RAD, MMBU or open-ended label numbers. No fine-tuning results: "Developers are expected to fine-tune" [S].
- **Training data** (E4B card) [S]:
  - Includes MIMIC-CXR, PMC-OA, SLAKE, VQA-RAD, MIMIC-IV-Note, CAMELYON, ISIC and TCGA, plus "de-identified, licensed datasets or datasets collected internally".
  - None of our denylisted eval sets is named.
  - The card warns "there is a risk of data contamination".
- **Runtimes.** transformers ≥5.10.1 is needed for Gemma 4, and ≥5.15.0 is recommended. `vllm serve` works [S].

### HAI-DEF terms vs our CC BY-NC-SA 4.0 release
- **Distribution.** HAI-DEF §3.1 allows distribution of HAI-DEF or "Model Derivatives" only if you [S]:
  1. include the §3.2 use restrictions "as an enforceable provision in any agreement" and notify later users;
  2. give every third-party recipient a copy of the Agreement;
  3. seek Health Regulatory Authorization "when applicable";
  4. mark modified files;
  5. ship a NOTICE file: "HAI-DEF is provided under and subject to the Health AI Developer Foundations Terms of Use found at …".

  Your own terms for your modifications are allowed if they "must not conflict with the terms of this Agreement". No clause requires gating or access controls, or limits public distribution. Acceptance happens by use or distribution. The terms were last modified 2024-11-15. [Terms](https://developers.google.com/health-ai-developer-foundations/terms)
- **Model Derivatives** (§1.1(h)) include any model made "by transfer of patterns of the weights, parameters, operations, or Output of HAI-DEF … including distillation methods … or methods based on the generation of synthetic data Outputs by HAI-DEF for training that model". Outputs themselves are not derivatives. §4.6: on breach Google may terminate, and then you "must delete and cease use and Distribution" [S].
- **Use restrictions.**
  - §3.2: the Prohibited Use Policy; nothing that could make Google a medical-device "manufacturer"; nothing unlawful [S].
  - The policy (last modified 2024-11-14) bars, among other things, unlicensed medical practice, misleading health-expertise claims and automated decisions affecting well-being in healthcare [S]. [Policy](https://developers.google.com/health-ai-developer-foundations/prohibited-use-policy)
- **CC BY-NC-SA 4.0.**
  - §3(b)(1): the Adapter's License must be BY-NC-SA or a compatible licence.
  - §3(b)(3): "You may not offer or impose any additional or different terms or conditions on … Adapted Material that restrict exercise of the rights granted under the Adapter's License".
  - §2(a)(5)(C): no downstream restrictions [S]. [Legal code](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en)
- **Inference** [C, not legal advice]:
  - A MedGemma 2 derivative can be public and ungated.
  - It cannot carry a plain CC BY-NC-SA 4.0 licence: the weights stay under HAI-DEF, and the mandatory flow-down is an additional restriction.
  - Under the strict reading in `docs/licence_compatibility_2026-11-27.md`, that conflicts with the NC-SA datasets. Those are 92 entries and 23.7% of v9.1 samples, a larger and contractual risk than the BY-SA risk already accepted.
  - The challenge itself accepts "any licence with disclosure" (FAQ), so this is our own data-obligation problem, not a challenge rule.
  - Downloading needs the user to accept the gate. This is an outward-facing action under CLAUDE.md.

### Gemma 4
- Sizes and licence [S]:
  - 26B-A4B-it: 25,805,936,206 total
  - 31B-it: 31,273,088,876 total
  - 12B-it "Unified": 11,959,730,224 total, encoder-free, `Gemma4UnifiedForConditionalGeneration`, created 2026-05-23
  - E4B-it: 7,996,156,490 total
  - All Apache-2.0 and ungated. 26B-A4B-it was created 2026-03-11.
  - The card lists the 26B A4B as MoE, 8 of 128 experts plus 1 shared, 3.8B active.

  [Card](https://huggingface.co/google/gemma-4-26B-A4B-it), [HF API](https://huggingface.co/api/models/google/gemma-4-26B-A4B-it)
- **Thinking.** The template contains `enable_thinking = enable_thinking | default(false)`, so thinking is off by default [S] (`t2med_hfmeta/tpl_gemma4_26b.jinja`).
- **Card benchmarks** (31B / 26B-A4B / E4B) [M]:
  - MMMU-Pro 76.9 / 73.8 / 52.6
  - MedXpertQA-MM 61.3 / 58.1 / 28.7
  - For comparison, Qwen3.5-9B scores MMMU-Pro 70.1 and MedXpertQA-MM 49.9.

### Qwen3.5-9B (ours)
- 9,653,104,368 total (BF16 9,653,100,528 + F32 3,840). Apache-2.0. Created 2026-02-27 [S]. [HF API](https://huggingface.co/api/models/Qwen/Qwen3.5-9B)
- **Thinking.** The card says "Qwen3.5 models operate in thinking mode by default". The template only closes thinking when `enable_thinking` is defined and false [S]. [Card](https://huggingface.co/Qwen/Qwen3.5-9B)
- Card: MMMU 78.4, MMMU-Pro 70.1, SLAKE 79.0, PMC-VQA 57.9, MedXpertQA-MM 49.9 [M].
- **Other evidence.** Qwen3.5-9B fully fine-tuned into modality specialists beats generalist medical VLMs of similar or larger size (HuluOPD) [M]. It is competitive zero-shot on specialised benchmarks, e.g. ChestAgentBench 0.743 vs MedGemma-4B 0.556 (Sage-Med Table 2) [M]. Both come via `docs/research/moonshot_2026-12-04_notes/landscape.md` and were not re-read today [W]. [HuluOPD](https://arxiv.org/abs/2611.32021), [Sage-Med](https://arxiv.org/abs/2611.34575)

### Other candidates (metadata [S] unless noted)
- **InternVL3.5.**
  - HF-format repos are native transformers with no `.py` files. Apache-2.0.
  - Thinking is "off by default"; it is enabled with a special system prompt.
  - The card lists 4B 4.7B, 8B 8.5B, 14B 15.1B, 20B-A4B 21.2B and 30B-A3B 30.8B total. The vision encoder is 0.3B.
  - No InternVL4 is mentioned [S]. [Card](https://huggingface.co/OpenGVLab/InternVL3_5-8B-HF)
- **GLM.**
  - GLM-4.6V-Flash and GLM-4.1V-9B-Thinking: 10,292,777,472 total, MIT, `Glm4vForConditionalGeneration`.
  - The Flash card asks for vLLM ≥0.12.0 and transformers ≥5.0.0rc0.
  - GLM-5.x is far larger (GLM-5.3-Flash 321.3B) [S]. [Card](https://huggingface.co/zai-org/GLM-4.6V-Flash)
- **MiMo-VL-7B-RL-2508.** Thinking is on by default; "/no_think" must be "the very last part of user message". MIT. Compatible with `Qwen2_5_VLForConditionalGeneration`. MMMU 70.6 [S/M]. [Card](https://huggingface.co/XiaomiMiMo/MiMo-VL-7B-RL-2508)
- **Kimi-VL.** The repos ship `configuration_/modeling_/processing_kimi_vl.py` and `tokenization_moonshot.py`, so trust_remote_code is needed. That violates our no-custom-code constraint [S].
- **Hulu-Med.**
  - 4B, 7B and 14B use custom architectures `HulumedQwen2/3ForCausalLM` with `.py` files; neither is in the vLLM v0.32.0 registry.
  - The newer native repos (Flash-Preview-27B with Qwen3.5 architecture; 30A3) are 30.3B and 31.1B total [S].
- **Lingshu.**
  - MIT, Qwen2.5-VL architecture.
  - On MMBU it degrades vs its base [S] ([MMBU](https://arxiv.org/abs/2606.06696) Table 2).
  - Its training mix includes MIMIC-CXR [W via landscape.md].
- **Sage-Med-Preview.** 35.25B parameters stored in F32, custom code, no licence tag; initialised from Intern-S2-Preview (36.1B) [S].
- **OctoMed.**
  - OctoMed-8B's base is Qwen3-VL-8B-Instruct. Apache-2.0.
  - It reasons in `<think>` by default. The card suggests max_new_tokens 8,192 and temperature 0.6, and states the model is "fine-tuned mainly for multiple-choice VQA".
  - Training data: >8M traces distilled from DeepSeek-R1 and GPT-4o; the card does not say whether any eval sets were used.
  - The card's vLLM example sets `trust_remote_code=True` (vLLM 0.11.2), although the repo has no `.py` files [S]. [Card](https://huggingface.co/OctoMed/OctoMed-8B)
  - Mapping it to MMBU's "OctoMed-2-8B" (Qwen3-VL-8B, SigLIP2-SO400M) is my inference [W].

### vLLM 0.32.0 and transformers 5.19.0
- v0.32.0 (18 Oct) requires `transformers>=5.16.1,<5.20.0`, so 5.19.0 fits [S]. [Release](https://github.com/vllm-project/vllm/releases/tag/v0.32.0)
- **Registered architectures** at tag v0.32.0 [S] ([registry.py](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/model_executor/models/registry.py)):
  - Gemma4ForConditionalGeneration
  - Gemma4UnifiedForConditionalGeneration
  - Qwen3_5ForConditionalGeneration
  - InternVLForConditionalGeneration
  - Glm4vForConditionalGeneration
  - Qwen2_5_VL (covers MiMo-VL, Lingshu and OctoMed-7B)
  - Qwen3VL (covers OctoMed-4B/8B)
  - Qwen3VLMoe
  - KimiVLForConditionalGeneration
  - InternS2PreviewForConditionalGeneration
  - **Not registered:** HulumedQwen2/3ForCausalLM.

### MMBU paper (arXiv 2606.06696 v2, 2 Oct 2026) [S]
- **Coverage.** 21 models in Table 2. No Gemma 4, MedGemma 27B/2, Qwen3.5, GLM, MiMo or Kimi. The only open-weight model in the full-context table is Qwen3.8-27B: Full 0.272, public hard 0.197, private hard 0.174.
- **Open ungrounded / closed micro-F1:**

  | Model | Open | Closed |
  |---|---|---|
  | InternVL3.5-8B | 0.110 | 0.381 |
  | Qwen3-VL-8B | 0.088 | 0.321 |
  | OctoMed-2-8B | 0.081 | 0.342 |
  | OctoMed-7B | 0.086 | 0.351 |
  | Qwen2.5-VL-7B | 0.043 | 0.249 |
  | Lingshu-7B | 0.047 | 0.150 |
  | MedGemma-4B | 0.041 | 0.317 |
  | Gemma-3-4B | 0.042 | 0.296 |

- **Head-to-head vs base** (wins / losses):
  - MedGemma-4B 18.7% / 13.4%
  - OctoMed-7B 15.5% / 9.9%
  - Lingshu-32B 13.8% / 12.4%
- **Quotes:**
  - "only about half of the adapted models outperform their base counterparts"
  - "MedGemma improves on legacy benchmarks but remains flat on MMBU"
  - Win rate vs medical training-data size: R² = 0.41.

### How much fine-tuning gains over the base
- **Ours** [I]: Qwen3.5-9B dev T rose from 0.1335 (stock, default thinking) to 0.2536 (v9.1 SFT), +12.0 points.
  - Part of that gain is format and truncation repair, not knowledge. The stock model's parse rate was 0.598.
  - Fine-tuning also erased some base knowledge: the stock 9B beats our 9B on fluorescence (0.187 vs 0.094) and infectious disease (0.294 vs 0.191) (`docs/strategy_update_2026-12-04.md`).
- **Published** [W via landscape.md]:
  - OctoMed SFT on Qwen2.5-VL-7B: +17.7% overall on its own suite [S in source].
  - Controlled study: medical VLMs mostly tie their bases (Jeong et al. [arXiv 2411.08870](https://arxiv.org/abs/2411.08870)) [S in source].
  - Sage-Med: the Qwen3.5-35B-A3B start gained more during SFT (+2.35 vs +0.76), but the Intern-S2 start ended higher [M].
- **Missing.** No fine-tuning results were found for MedGemma 2, Gemma 4, GLM-4.6V-Flash, MiMo-VL-2508 or Kimi-VL on any MMBU-like open-ended task.

## Verdict
- **Switching does not plausibly raise S2.**
  - For the strong candidates (Gemma 4 26B-A4B, MedGemma 2, InternVL3.5-14B/20B-A4B), the default settings remove the truncation handicap, and zero-shot medical strength raises T_base. With T_base at 0.15-0.20 they would need +1.3 to +5.3 final-T points over our 9B. Our T is coverage-limited, and its measured capacity elasticity (0.12) gives at most ~+3 points for 2.7x the parameters. That is a likely loss before counting porting cost and forgetting risk [C].
  - MedGemma 2 also fails on licence (HAI-DEF flow-down vs CC BY-NC-SA ShareAlike) and gating (user acceptance needed), and it carries unresolved rule risk on medically pre-adapted bases.
- **Cheapest decisive test** (Dec 5-6, about 1-2 GPU-h on one H100 with vLLM 0.32.0, plus local judge time):
  - Score stock Gemma 4 26B-A4B-it (Apache-2.0; same architecture and parameter count as MedGemma 2) under default settings with the strict official parser.
  - Score it on dev, where the stock 9B already has T_base 0.1335 (compliance §2(e) allows judge-scoring stock bases), and on MSV-OOD v1 (328 items) as a second signal.
  - If T_base ≥ 0.15, the switch question is closed. That closes MedGemma 2 too, without downloading it, since its vendor medical gains would only raise T_base further.
  - Only if T_base ≤ 0.12: run a 1-epoch SFT pilot on v9.1 and require T ≥ the break-even in the table. In between, default to stop.
- **Lever the user must decide on.** A weaker or thinking-by-default base (MiMo-VL-7B-RL-2508 or GLM-4.6V-Flash, both MIT, vLLM-native, no custom code) could raise S2 if its stock T_base is ≤ ~0.10 and it fine-tunes to ≥ 0.23.
  - Choosing a base for a low default score is legitimate under the brief's wording ("rewards the value added by domain adaptation, not the strength of the foundation"). It still looks like metric gaming, so it needs the user's approval before even the T_base test.
  - Each would need a new training stack, and the base must be final on the Step-1 form by Dec 10.
- **Size rule.** The brief and the Submission Guide tie the 27B threshold to *active* parameters: API above 27B active; tensor_parallel_size 1. Our 27B-total rule is stricter. Under the official wording, MoE bases such as Qwen3.5-35B-A3B (35,951,822,704 total) would be eligible. That is a separate user decision, not evaluated here.

## Gaps
- No MMBU or open-ended label-string results exist for MedGemma 2, Gemma 4, Qwen3.5, GLM-4.6V, MiMo-VL or Kimi-VL.
- No fine-tuning-gain data exists for MedGemma 2 or Gemma 4.
- The MedGemma 2 chat template was not read (gated). Its thinking default is inferred from the card and the Gemma 4 template.
- The Kimi-VL active count (~3B) comes from the model name only.
- The OctoMed-8B = "OctoMed-2-8B" mapping is inferred.
- The licence analysis is my reading of the texts, not legal advice.
