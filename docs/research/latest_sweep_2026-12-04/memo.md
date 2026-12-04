# Decision memo: MedGemma 2, base choices, and what to adopt now (2026-12-04)

This memo synthesizes three research notes in `/home/prachh/work/mmbu/scratch/research_1204/`:
- `small.md` (**sm**): Track 3 small bases.
- `t2med.md` (**t2**): Track 2 and medical bases.
- `data_tools.md` (**dt**): datasets and tools.

Every claim below comes from those notes. They hold the primary links; the key ones are listed at the end.

**Evidence tags** (one scale for all three notes):

| Tag | Meaning | Note tags mapped to it |
|---|---|---|
| S | Strong: repo metadata, configs, licence text, paper tables or release notes, read directly | sm and t2 [S], dt [P] |
| M | Medium: numbers reported by a vendor or a single study | sm and t2 [M] |
| W | Weak: in-house aggregates, claims without numbers, search summaries, secondary sources | sm and t2 [W], dt [S] |
| L | Our own logs | t2 [I] |
| C | Computed | t2 [C] |
| J | Judgment | dt [I] |

## Bottom line

| Question | Decision | Action before Dec 10 |
|---|---|---|
| MedGemma 2 | Use it in neither track | None; leave its gate unaccepted |
| Track 3 base | Keep Qwen3.5-0.8B | Run a path-swap pilot of qvac/VisionPsy2-850M, plus -490M if a GPU slot is free. Ask now about dropping MTP and trimming the vocabulary |
| Track 2 base | Keep Qwen3.5-9B | Optional 1-2 GPU-h check of the T_base of stock google/gemma-4-26B-A4B-it |
| Adopt now | vLLM 0.32.0 scoring parity, then SPIDER, ERDES, ZN TB smear and AIR-LEISH | Section 4 |

Source coverage limits dev accuracy, not model capacity: 22-25% of items are covered and score about 0.70, the rest score 0.02-0.10 (t2 L). The levers that matter are therefore data likely to be an MMBU source, and the score terms we control (T_base in Track 2, P in Track 3). A bigger or more medical base is not one of them (J).

## 1. Why we are not using MedGemma 2

Neither size can enter Track 3. In Track 2 it has four problems:
- Its strength raises T_base, which a delta score penalises.
- Its licence cannot sit under our CC BY-NC-SA 4.0 release.
- MMBU shows the MedGemma line flat.
- It arrived about a week before the base must be declared.

Any one of these is enough (t2).

**What it is**
- The two models are google/medgemma-2-26B-A4B-it and google/medgemma-2-E4B-it. Both repos were created on 2026-12-01; the card's release notes say "Dec 3, 2026: Initial release" (t2 S).
- Both are Gemma 4 with "no modifications to the Gemma 4 base architecture". Gemma4ForConditionalGeneration is in the vLLM 0.32.0 registry, so the runner could load them. The reasons below are not technical (t2 S).

**Size, counting P as the FAQ does**
- **26B-A4B:** 25,805,936,206 total and 3.8B active, exactly the total of gemma-4-26B-A4B-it (t2 S, sm S). That is 5.5x the Track 3 limit (C). The card's "25.2B" leaves out the ~550M vision encoder, which the FAQ counts (t2 S).
- **E4B:** 7,996,156,490 total including per-layer embeddings; the card calls it "4.5B effective". The FAQ counts per-layer embeddings, so P is 8.0B, 1.7x the 4.66B limit (sm S, t2 S, C).
- **No Gemma 4 fits Track 3 either.** E2B is 5,123,178,051, and there is no small non-E Gemma 4 (sm S).
- **MedGemma-1.5-4B** (4,300,079,472) is the only MedGemma under the limit (sm S):
  - It is gated, and its multiplier is 14.7% below our 0.8B's.
  - On MMBU it scores closed F1 0.278 against 0.296 for Gemma-3-4B, and 0.000 on open detection.

**Licence**
- Both sizes are gated (auto-approve) under the HAI-DEF Terms of Use (t2 S).
- A fine-tuned derivative may be public and ungated, because the terms contain no gating clause (t2 S).
- Distribution has conditions, though (t2 S):
  - It must pass on the HAI-DEF use restrictions "as an enforceable provision", include a copy of the terms and add a NOTICE file (§3.1).
  - On breach, Google may terminate. The weights must then be deleted and no longer distributed (§4.6).
- CC BY-NC-SA 4.0 §3(b)(3) forbids adding restrictions to Adapted Material (t2 S). Under our strict reading, our weights are Adapted Material of our NC-SA data: 92 entries and 23.7% of v9.1 samples. A MedGemma 2 derivative therefore cannot be released cleanly under CC BY-NC-SA 4.0 (t2 C; our reading, not legal advice).
- Distilling from MedGemma 2, or training on its synthetic outputs, also creates a "Model Derivative" (§1.1(h)). So it cannot serve as a Track 3 teacher without the same problem (t2 S).
- The challenge accepts any licence with disclosure. The conflict is with our own data obligations (t2 S).
- Accepting the gate is an outward-facing action that only the user can take (t2).

**Track 2 scoring**
- S2 = (0.8T + 0.2C) x (T − T_base), where T_base is run at default settings (t2 S). One point of T_base costs as much S2 as 0.78 points of final T (t2 C).
- Stock Qwen3.5-9B thinks by default and truncates 40.2% of its answers at 4,096 new tokens. That truncation holds its T_base at 0.1335 (t2 L).
- MedGemma 2 does not think by default, so it lacks that handicap (t2 S/J). This comes from its card and the Gemma 4 template; its own gated template was not read.
- Its vendor gains over Gemma 4 would land in T_base, not in our delta (t2 M):
  - PathMCQA 68.0 vs 49.6
  - US-DermMCQA 77.2 vs 70.2
  - MIMIC-CXR macro-F1 89.8 vs 84.9
- The E4B fits Track 2 on size but has the same licence and T_base problems. The vendor also places it below MedGemma 1.5 4B on some imaging tasks, e.g. PathMCQA 63.3 vs 70.0 (t2 M).

**MMBU evidence**
- The MMBU paper (arXiv 2606.06696 v2) says "MedGemma improves on legacy benchmarks but remains flat on MMBU", and "only about half of the adapted models outperform their base counterparts" (t2 S).
- MedGemma-4B vs Gemma-3-4B: open 0.041 vs 0.042, closed 0.317 vs 0.296 (t2 S).
- MedGemma 2 has no MMBU, SLAKE, VQA-RAD or open-ended results, and no fine-tuning results ("Developers are expected to fine-tune") (t2 S).

**Other facts**
- **Training data:** MIMIC-CXR, MIMIC-IV-Note, PMC-OA, SLAKE, VQA-RAD, CAMELYON, ISIC and TCGA, plus internal sets. No denylisted eval set is named, and the card warns "there is a risk of data contamination" (t2 S).
- **Rule risk:** our plan still lists medically pre-adapted bases as something to avoid, because an earlier draft rule may still apply. The organizer question is unanswered (t2).
- **Timing:** the base must be final on the Step-1 form by Dec 10, and the 26B would need a new MoE training stack (t2).
- **Clean twin:** google/gemma-4-26B-A4B-it has the same architecture and parameter count. It is Apache-2.0, ungated, and has thinking off by default (t2 S, sm S). If a Gemma-4-family base is ever tested, test that one (section 3).

**What would reopen the question.** All three of the following would be needed (J):
- a licence path for the NC-SA share of our data;
- an organizer ruling that pre-adapted bases are allowed;
- evidence that a pre-adapted base fine-tunes well above its own T_base on MMBU-style open-ended tasks.

## 2. Track 3 base: keep Qwen3.5-0.8B, run one cheap pilot

**Decision.** Keep Qwen3.5-0.8B (873,438,784 parameters, Apache-2.0) (sm S).
- Pilot qvac/VisionPsy2-850M by swapping only the model path.
- Also pilot VisionPsy2-490M if a second GPU slot is free.
- Pilot no new architecture before Dec 10 (sm).

**Why no other model deserves a pilot**
- **Size alone does not pay.**
  - Our fine-tuned Qwen3.5-2B ties the 0.8B on score, which implies about 1.10x the base accuracy for 2.6x the parameters (sm). That is an accuracy exponent of about 0.10, the same as the score's, so a size change alone is roughly score-neutral (C).
  - t2's elasticity of 0.124, measured on Track 2 data, would tilt this slightly toward larger models (t2 L).
  - A switch must therefore be a better model at the same size, or a smaller one that loses less than this trend predicts.
- **Larger non-Qwen candidates cost too much.** Every one that loads on the runner needs 2% (InternVL3.5-1B) to 18% (MedMO-4B-Next) more base accuracy to break even. For example, MiniCPM-V-4.6 needs 1.041x, North-Micro-Vision 1.110x and Ministral-3-3B 1.160x. None of them has medical evidence (sm S/M).
- **Smaller ones lose to VisionPsy2-490M.** It dominates LFM2.5-VL-450M and SmolVLM2 (sm M/W).
- **The strongest new small model cannot load.** LiquidAI/LFM3-VL-2B (1,918,181,888) needs transformers ≥5.21, so it fails on vLLM 0.32.0 and transformers 5.19.0 (sm S). Revisit it only if the runner changes.
- **MMBU evaluates no model of 2B or fewer,** so no published MMBU evidence favours any new small base (sm S).
- **Medical small models are out** (sm S/M):
  - MedGemma-1.5-4B: see section 1.
  - Hulu-Med-4B: 4,833,079,536, over the limit.
  - MedMO-4B-Next: it reports results on OmniMedVQA, a denylisted set.

**Pilot candidates.** Both are from Tether/QVAC, Apache-2.0 and ungated (sm).

| | A: qvac/VisionPsy2-850M | B: qvac/VisionPsy2-490M (optional) |
|---|---|---|
| P | 852,985,920: Qwen3.5-0.8B without its MTP head (S) | 487,670,592 (S): 16 layers (from 24), MLP 1828 (from 3584), vocabulary 144,256 (from 248,320), no MTP, same vision tower |
| Multiplier vs our 0.8B | +0.24%; break-even 0.998x (C) | +6.0%; break-even 0.943x (C) |
| Fit | Same class and vocabulary; byte-identical chat template; no code change (S) | Same class; the pruned tokenizer loads with stock code (S) |
| Vendor evidence (W) | In-house average 69.30, against 59.70 for Qwen3.5-0.8B and 69.25 for Qwen3.5-2B. The same harness scores Qwen3.5-0.8B 60.45 on MMBench, against 68.0 on Qwen's own card. Part of the gain is therefore answer-format alignment, which our SFT already supplies | In-house 60.98 vs 59.70. MMMU 32.33 points to knowledge loss |

**Cheapest decisive test.** Run the existing Qwen3.5-0.8B recipe with only the model path changed: same data, steps and seed. Start by Dec 6 and decide by Dec 9 (sm). Score both arms on MSV and the proxy (dt).
- **Pass bar for A:** a base gain above the 1.5-point noise floor (sm, dt). A tie is not enough, because dropping our own MTP head gives the same +0.24% without switching (sm C).
- **Pass bar for B:** a base of at least about 0.96x the 0.8B arm (sm).
  - 1.58 points of its 6.0% multiplier edge come from dropping MTP and using a 144,256-token vocabulary, which our own 0.8B can also do (see the free lever below). Against a trimmed 0.8B, its break-even is about 0.958x (C).
  - The size trend above predicts 0.943x for it at exponent 0.10, exactly its break-even, so B is a coin flip unless its pruning beats the trend (C).
  - Pre-check: tokenize every training label string with its pruned tokenizer and look for byte-fallback on Greek letters, µ and ° (sm).
- **Before switching to either:** the user, and possibly the organizers, must accept a community derivative as the declared Step-1 base (sm M).
  - Its training data then enters our disclosure:
    - nvidia/Nemotron-Image-Training-v3: CC-BY-4.0; its subsets include pmc_vqa and slake_med.
    - Part of HuggingFaceM4/FineVision: its subsets include pathvqa and vqarad; licences vary by subset.
  - Neither names a denylisted set, but this was checked from subset names only.

**Free lever on our own checkpoint: ask now**
- Qwen3.5-0.8B's tied embedding table is 254.3M parameters, 29.1% of P (sm S).
- Dropping the 20,452,864-parameter MTP head gives +0.24% S (sm C).
- Also trimming the vocabulary raises the gain (sm C):

| Vocabulary kept | S gain (with MTP dropped) |
|---|---|
| 144,256 tokens | +1.58% |
| 100K tokens | +2.22% |
| 64K tokens | +2.78% |

- It keeps the declared base, so it can happen after Dec 10 (sm).
- It changes token IDs (not the template text), targets the P term and must keep byte-level fallback. It therefore needs the user's approval and then the organizers' confirmation (sm).
- It is the largest gain in the notes that keeps our base (J).

## 3. Track 2 base: keep Qwen3.5-9B

**Decision.** Keep Qwen3.5-9B (9,653,104,368 parameters, Apache-2.0). Declare no other listed model on current evidence (t2 S).

**Why**
- **Current dev numbers (local judge):** SFT v9.1 reaches T 0.2536 with C 0.7196. Stock T_base is 0.1335, so S2 = 0.3468 x 0.1201 = 0.04165 (t2 L).
- **A stronger base raises T_base.** A base that answers without truncation, or knows more medicine zero-shot, scores higher by default. To tie our S2 with C held at 0.72, a candidate must reach this final T (t2 C):

| Candidate T_base | 0.10 | 0.12 | 0.1335 (ours) | 0.15 | 0.17 | 0.20 |
|---|---|---|---|---|---|---|
| Break-even T | 0.228 | 0.243 | 0.254 | 0.267 | 0.283 | 0.307 |

- **Capacity buys little.**
  - Within Qwen3.5, the elasticity of T to parameters is 0.124 (t2 L). So 25.8B vs 9.65B gives at most about +3.3 T points.
  - That is an upper bound: the MoE has only 3.8B active, the comparison crosses model families, and dev accuracy is coverage-limited (t2 C).
- **Strong bases are a likely loss.** Gemma 4 26B-A4B, MedGemma 2 and InternVL3.5-14B or 20B-A4B would sit at an expected T_base of 0.15-0.20. They would need +1.3 to +5.3 final-T points, before porting costs (t2 C/J).
- **Excluded on hard constraints** (t2 S):
  - Kimi-VL: custom code.
  - Hulu-Med 4B, 7B and 14B: custom code, and not in the vLLM 0.32.0 registry.
  - Sage-Med-Preview: 35.25B in F32, custom code, no licence tag.
  - Lingshu-7B: below its own base on MMBU (closed 0.150 vs 0.249).
  - OctoMed-8B: medically pre-adapted, with undisclosed training data.

**Cheapest decisive test** (optional; Dec 5-6; about 1-2 GPU-h on one H100, plus local judge time) (t2)
- Score stock google/gemma-4-26B-A4B-it at default settings: thinking off, 4,096 new tokens, strict official parser.
  - Use the dev items on which stock Qwen3.5-9B was scored; compliance §2(e) allows judge-scoring stock bases.
  - Add MSV-OOD v1 (328 items) as a second signal, since the FAQ discourages using dev as the only one.
- **Pass bar:**
  - T_base ≥ 0.15: stop. This closes the Gemma 4 family.
  - T_base ≤ 0.12: run a 1-epoch SFT pilot on v9.1. It must reach the break-even T (0.243 at T_base 0.12).
  - In between: stop.
- **Expect "stop".** Gemma 4 26B's card scores are above our 9B's: MMMU-Pro 73.8 vs 70.1, MedXpertQA-MM 58.1 vs 49.9 (t2 M). Even a pass would need a new MoE training stack finished before Dec 10 (t2). Skip the test if GPUs are tight (J).

**Not without the user's sign-off**
- A weak or thinking-by-default base could raise S2 if its stock T_base is ≤ ~0.10 and it fine-tunes to ≥ 0.23 (t2 C). The candidates are MiMo-VL-7B-RL-2508 and GLM-4.6V-Flash: MIT, vLLM-native, no custom code.
- The brief's wording allows this ("rewards the value added by domain adaptation, not the strength of the foundation"). But picking a base for its low default score can look like metric gaming (t2).
- It therefore needs the user's approval before even the T_base test. Each candidate would also need a new training stack by Dec 10 (t2).

## 4. Adopt now, ranked by expected value per day

This order merges dt's separate dataset and tool rankings (J). Every new dataset also needs a ledger row that the user stamps before download.

| # | Item | Effort | Gate | Why |
|---|---|---|---|---|
| 1 | **vLLM 0.32.0 as the only scoring stack** (finish the 0.19.1-vs-0.32.0 parity job) | ~0.5 day, already queued | none | It removes a runner-vs-scorer bias of unknown sign from every remaining choice, including the pilots above, where the noise floor is 1.5 base points. Modality-sorted encoder batching gives 6.5-8.2% more req/s. Check the `max_tokens` change (#57035) and that `gdn_prefill_backend` still exists (dt S/J) |
| 2 | **SPIDER** (HistAI: skin, colorectal, thorax, breast) | 1.5-2 days; ~490 GB streamed, keeping central patches | the user accepts the HF click-through; CC BY-NC 4.0 (tier B) | 408,235 pathologist-verified patches with 69-70 native class strings, and an official slide-level split (339,330 / 68,905). Public since March 2025; the FAQ names HISTAI as allowed with disclosure. Up to four sources in pathology, a top dev cell with about 10 T points of ceiling (dt S/J) |
| 3 | **ERDES** (ocular POCUS video, Zenodo 18644370) | 0.5-1 day | tier A (CC BY 4.0) | Official splits. Public since Aug 2025, so it could predate MMBU (dt S/W/J) |
| 4 | **Ziehl-Neelsen TB smear** (Mendeley 34gymtj5yc v9) | 0.5 day | tier A (CC BY 4.0) | 1,438 images and 11,447 bacilli boxes, with an official split. Infectious disease is where our fine-tuning lost most: stock 9B 0.294 vs ours 0.191 (dt S, t2 L) |
| 5 | **AIR-LEISH** (Zenodo 17384855) | 0.5 day | tier A (CC BY 4.0) | 180 images and 8,140 amastigotes with polygons and boxes; official 70:20:10 split; same infectious-disease cell (dt S) |
| 6 | **ms-swift 4.5.3 GKD** in on-policy reverse-KL mode, for line A5 | ~0.5 day of configuration, only if A5 triggers | none | Already in our pinned stack: lmbda 1, beta 1, and the 9B served by `swift deploy` with top-k logits. No env change (dt S/W/J) |
| 7 | **mergekit model_stock or TIES** as an extra soup arm | 0.25-0.5 day on CPU | choose on MSV and the proxy only | Small expected gain. Verify that the FP32 A_log and norm tensors and the vision tower survive (dt W/J) |
| 8 | **UTSW-Glioma** (TCIA) | 1-1.5 days including dedup | licence unverified | 625 patients; IDH, 1p/19q, MGMT and grade labels; 362 masks. Dedup against BraTS 2021, UCSF-PDGM and UPENN-GBM (dt S/J) |

**Also worth a slot**
- **BUS-CoT** is already a candidate and deserves a wave slot. It has the richest native breast-ultrasound label vocabulary among the known candidates. Its licence must be read on figshare (dt S/J).
- **Alternates:** idr0167 (fluorescence cell cycle, CC BY 4.0) and PANTHER (pancreatic MRI, CC BY-NC 4.0) (dt S/W).

**Not now** (dt)
- **HISTAI whole-slide collection:** needs manual approval; free-text labels; no split.
- **RSNA-ICA, CMR-MULTI and CMRx4DFlow2026:** restricted or embargoed.
- **FOMO260K and MOSAICMRI:** unlabelled.
- **CellImageNet:** its labels come from transcriptomics, not from people looking at images.
- **ModelOpt 0.50.0 Minitron pruning:** unreleased.
- **A switch to TRL 1.19 or verl:** each needs a new env. Keep TRL's multi-teacher DistillationTrainer and verl 0.9.1's Qwen3.5-2B OPD script as A5 fallbacks.

## 5. What is uncertain

**Uncertainties that could change a decision**
- **Track 2's T_base rests on truncation.**
  - The stock 9B truncates 40.2% of its answers at 4,096 new tokens (t2 L). If the official T_base run allows more tokens, T_base rises.
  - In the upper-bound case, every item parses at the current accuracy: T_base reaches about 0.22 and S2 falls by about 75% (t2 C).
  - The notes do not confirm the runner's token budget.
- **Track 2 size rule.**
  - The brief ties the 27B limit to active parameters; our 27B-total rule is stricter.
  - Under the official wording, Qwen3.5-35B-A3B (35,951,822,704 total) would be eligible. It was not evaluated, including runner support (t2 S).
- **Pre-adapted bases.** The organizer question is unanswered (t2).
- **Track 3 third-party base and packaging lever.** Both need the user and then the organizers (sm).

**Weak evidence behind current calls**
- **VisionPsy2's gains are in-house** (sm W).
- **One run cannot settle pilot B.** Its 0.96x bar is a 4% gap: about 1.2 points at a base near 0.3 (our Track 3 dev base is 0.299, per the task brief). That sits inside the 1.5-point noise floor (C), so a near-tie needs a second seed before switching (J).
- **MedGemma 2 is unmeasured.** It has no MMBU results, and its template was not read (t2).
  - The claim that its medical gains would only raise T_base is an inference. On MMBU closed tasks, MedGemma-1.5-4B (0.278 vs 0.296) and Lingshu-7B (0.150 vs 0.249) both scored below their bases (sm S, t2 S).
  - The licence and rule reasons stand either way.
- **The Track 2 stop rule is conservative.** t2's break-even for a Gemma-4-class base (T_base ≤ ~0.16) assumes about +2 points from capacity. At its own +3.3-point upper bound, the line is about 0.175 (C).
- **No fine-tuning results exist** for MedGemma 2 or Gemma 4 on any MMBU-like open-ended task (t2).
- **The licence analysis** is our reading of the texts, not legal advice (t2).

**Runner and judge**
- The official judge may be a System-One decision model served by vLLM 0.32.0 (`POST /v1/systemone`). That could explain part of the 3.5-point gap between our strict matcher and our local judge (dt J).
- The organizers' `ryandcunha/mmbu-jev-*` models stay denylisted. Any other decision-model judge on MSV needs a user ruling and never enters RL (dt).

**Datasets**
- **Value assumes the dataset is an MMBU source.**
  - MMBU v1 was submitted on 2026-06-04 with no stated cut-off. Data first public after about May 2026 therefore helps generalization only.
  - Our broad additions so far measured at or below noise (dt S/J).
- **SPIDER pays off only on the hidden set.** NC sources sit only in the private set (dt), and dev cannot measure that gain (J).
- **Open dating and licence checks.** The ZN TB set is version 9 (23 May 2026), and its earlier versions need dating (dt J). UTSW-Glioma's licence is unverified (dt S).
- **SPIDER patch size.** Its 224 px central patches are below dev's 25th-percentile size of 299 px. The adapter can emit the 3 x 3 context at 672 px instead (dt J).

**Decisions for the user**
1. MedGemma 2: confirm that its gate stays unaccepted.
2. Track 3: may a community derivative be the declared base if its pilot passes, and should the organizers be asked?
3. Track 3: approve dropping MTP and trimming the vocabulary, then ask the organizers?
4. SPIDER: accept its HF gate, stamp its ledger rows, and approve streaming about 490 GB.
5. Judge: may any System-One or decision-model judge score MSV or proxy runs?
6. Track 2: allow or rule out testing deliberately weak or thinking-by-default bases.
7. Track 2: keep the 27B-total rule, or adopt the official active-parameter wording.

## Key links (from the notes)

**Models and licences**
- MedGemma 2: https://huggingface.co/google/medgemma-2-26B-A4B-it and https://huggingface.co/google/medgemma-2-E4B-it
- HAI-DEF terms: https://developers.google.com/health-ai-developer-foundations/terms
- CC BY-NC-SA 4.0 legal code: https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en
- Gemma 4 26B-A4B-it: https://huggingface.co/google/gemma-4-26B-A4B-it
- MMBU paper: https://arxiv.org/abs/2606.06696
- Qwen3.5: https://huggingface.co/Qwen/Qwen3.5-0.8B and https://huggingface.co/Qwen/Qwen3.5-9B
- VisionPsy2: https://huggingface.co/qvac/VisionPsy2-850M and https://huggingface.co/qvac/VisionPsy2-490M
- LFM3-VL-2B: https://huggingface.co/LiquidAI/LFM3-VL-2B

**vLLM 0.32.0**
- Release notes: https://github.com/vllm-project/vllm/releases/tag/v0.32.0
- Model registry: https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/model_executor/models/registry.py
- System One PR: https://github.com/vllm-project/vllm/pull/59299

**Datasets**
- SPIDER: https://huggingface.co/datasets/histai/SPIDER-skin, https://arxiv.org/html/2503.02876v2 and https://github.com/histai/spider
- ERDES: https://zenodo.org/records/18644370
- ZN TB smear: https://data.mendeley.com/datasets/34gymtj5yc
- AIR-LEISH: https://pmc.ncbi.nlm.nih.gov/articles/PMC12966434/
- UTSW-Glioma: https://pmc.ncbi.nlm.nih.gov/articles/PMC13287574/

**Training tools**
- ms-swift releases: https://github.com/modelscope/ms-swift/releases
- ms-swift GKD docs: https://swift.readthedocs.io/en/v4.4/Instruction/GKD.html
