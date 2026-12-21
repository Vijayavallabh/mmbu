# Literature update supporting the MMBU solution (state of 2026-12-20)

Written 2026-12-21 from the verified notes of the 2026-12-20/21 literature pass. It updates
`docs/research/moonshot_strategy_2026-12-04.md` (called "the Dec-4 review" below) and does not repeat it. Revised
2026-12-21 by about 09:30 CET (file saved 09:30) by a first audit pass, which corrected wording against the verifier
files and added the 09:30 internal status (Section 0.3). A second audit on 2026-12-21 (from 09:32 CET) checked the text
against the verifier files, the dataset findings and the primary sources; its changes are listed in the Audit log at
the end.

---------------------------------------------------------------------------------------------------------------------

## 0. How to read this document

### 0.1 Inputs and verification status

| Topic | Notes file (scratchpad/litupdate/) | Verifier file | Verdicts |
|---|---|---|---|
| B1 MoE expert pruning | B1_moe_pruning.md | verify_B1_moe_pruning.md (present) | 10 confirmed, 5 qualified, 0 refuted; 5 researcher entries had no verdict |
| B2 MoE recovery training | B2_moe_recovery.md | verify_B2_moe_recovery.md (present) | 10 confirmed, 5 qualified |
| C1 soups and weight averaging | C1_soups.md | verify_C1_soups.md (present) | 8 confirmed, 7 qualified |
| C2 forgetting-aware tuning | C2_forgetting.md | verify_C2_forgetting.md (present) | 11 confirmed, 4 qualified |
| C3 compact medical VLMs, counting, grounding | C3_compact_med_vlm.md | verify_C3_compact_med_vlm.md (present) | 8 confirmed, 7 qualified; 1 entry had no verdict |
| D1 LLM judging | D1_llm_judge.md | verify_D1_llm_judge.md (present) | 7 confirmed, 7 qualified |
| D2 thinking mode | D2_thinking.md | verify_D2_thinking.md (present) | 12 confirmed, 3 qualified |
| D3 unseen sources, contamination | D3_unseen_sources.md | verify_D3_unseen_sources.md (present) | 4 confirmed, 11 qualified |
| A datasets | scratchpad/newdata/deep_research_A.md | 3-vote verification inside that run | 13 findings from 18 surviving claims; 7 claims refuted or failed |

All eight verifier files exist; none is missing. No entry in parts B-D was refuted or marked unverifiable. The dataset run
reported that no claim on parts B-D survived its own verification, so the topic notes above are the only verified
source for B-D [A: deep_research_A, Summary].

### 0.2 Evidence rules

- Only entries a verifier marked confirmed **(C)** or qualified **(Q)** are used as evidence. For (Q) entries the
  verifier's corrected finding is used, and the correction is stated.
- Quotes are copied from the notes where a verifier found them verbatim in the cited version. Where the verifier found
  that a sentence differs between versions, the version is named.
- **[VA]** marks a verifier-added lead: a paper a verifier found during its missed-work search, whose existence and
  quoted text or numbers that verifier checked, but which has no full verdict. [VA] items appear only as context and
  are never the only support for an implication. They are listed in Appendix B.
- Researcher entries without a verdict, and the refuted dataset claims, are listed in Appendix A and are not used.
- **NEW** marks items dated after 2026-12-04. Announcements of forthcoming releases are not counted as results.
- **[int]** marks our own records (progress.md, the MoE addendum, the task brief). **[arith]** marks arithmetic.
  **[judg]** marks a judgment made in this document.
- For the first draft, arXiv metadata (titles, authors, dates) was re-read for 26 ids whose citation was incomplete in
  the notes, and the abstracts of five [VA] leads were read for their quoted sentences (2403.13341, 2505.12082,
  2507.23279, 2609.33044, 2510.12680). No other primary source was re-read for that draft.
- The first audit pass reported matching 19 quoted phrases from four soup papers against the verifiers' cached full
  texts (Sparse Model Soups v3, 2612.17722v1, Juneja et al. v5, Model soups v3), all verbatim, and re-checking every
  qualified entry's correction against the verifier files.
- The second audit (Audit log) checked all 120 cited arXiv ids against the arXiv API (existence, title, latest version,
  dates). It matched every quote whose source has a cached full text in C1_pdfs/, C2v/ or C3v_txt/ (the C.1-C.4
  entries), after normalising whitespace, hyphenation and math fonts. It re-read primary text (PDFs streamed through
  pdftotext, no copies kept) for 2612.19633, 2607.16721, 2609.34117, 2406.12624v6, 2612.13242, 2612.08664 and
  2610.00421, and abstracts for 2611.31576, 2607.11997, 2505.12082, 2403.13341, 2609.33044, 2510.12680, 2611.27759,
  2507.23279 and 2612.12529. Quotes from B, D.1-D.3 sources without a cached text rest on the verifier files.

### 0.3 Internal context used to judge relevance [int]

- **X_P** is Qwen3.6-35B-A3B with 72 of 256 routed experts kept per layer (71.9% removed), 11.4B total and 3.4B active
  parameters (progress.md, 2026-12-20 20:00 and 20:15). Run 1 trained with routed experts frozen and
  `--router_aux_loss_coef 0.001` (progress.md l.3203; MoE addendum l.181); the heal's flags set the same coefficient,
  "because ms-swift's default is 0" (MoE addendum l.216).
  Heal 42 trained the kept experts' gate/up, the shared expert's gate/up and the router (6,129,582,080 of 11,939,550,576
  parameters; attention, norms and all down projections frozen; MoE addendum §2.3 step 4) at LR 1e-5 for 2 epochs
  (10,124 steps); its export was verified at 2026-12-20 23:47 and its scoring started 2026-12-21 00:41 (progress.md).
- **G1** (uniform soup of three 9B gate/up-only runs, Track 2): MSV-ID Pass 1 -6.12 points against rc5's run (95% CI
  -7.00 to -5.27; n 6,702), Pass 2 -0.08; MSV-new Pass 1 -8.99; proxy +0.98 (CI -0.36 to +2.33); against the runs' mean
  -6.42 on MSV-ID Pass 1 and -0.21 on the proxy; largest losses CT -17.2 and MRI -11.0 (progress.md, 2026-12-20 20:54).
- **G1 weight diagnostic:** the runs' gate/up changes have pairwise cosine 0.38-0.39 (0.27-0.32 in early and middle
  layers, 0.70-0.77 in the last layers), and the soup's change is 0.77 of one run's. rc5's 0.8B full-SFT runs have MLP
  cosine 0.39 (attention 0.33, vision 0.44, overall 0.92), and their soup passed its bars (progress.md, 2026-12-20 21:00).
- **The pinned MoE gate** defines X_P as "the soup of the heals exported by K4". Its bar X6 (soup only) requires the
  proxy score to be at least the runs' mean (paired CI lower bound at least -1.0) and MSV-ID Pass 1 and Pass 2 at least
  the runs' mean - 1.0. The addendum allows "no retries with another keep count, seed, criterion or dataset"
  (docs/overhaul_addendum_moe_2026-12-20.md, "Bars on X" and "Order and standing rules"). Failing X6 "would drop X_P with
  no fallback" (progress.md, 2026-12-20 21:00).
- **Pending proposals:** skip G5 (a 5-run 9B soup) and skip heal seed 2, so that X_P = heal 42 alone and GPUs 3-6
  "return about a day earlier" (progress.md, 2026-12-20 21:00).
- **Status at 2026-12-21 09:30** (progress.md; recorded after the topic notes were written):
  - F1, the four-run v9.4 0.8B full-SFT soup, was adopted as Track 3's package and is R for the MoE gate. It beat its
    runs' mean by 2.44 points and its best run by 1.24, then passed its one dev look.
  - C1, the v9.5 counting extension, was not adopted. It replaces 1,507 counting rows with about 13,000 drawn from
    approved entries [A13]. On the counting slice M1, C1 - rc5 = +0.58 points (CI -4.03 to +5.48) against a required +5:
    "The v9.5 counting extension did not measurably raise counting on M1." Its soup still beat its runs' mean by 3.52.
  - Heal 42 was predicted and judged on every set by about 01:20. X is decided after R, and X's ingredients are final
    at K3 (Tue 2026-12-22 12:00), so the heal-seed-2 question stays open until then.
  - E5 is NO-GO (no Track-2 MoE fine-tune). G5 is held pending the user's answer to the proposal to skip it.
- **Our harness replica** decodes greedily (temperature 0, seed 0, n 1) with at most 4,096 new tokens, thinking
  included (eval/harness_replica/run_official.py, docstring).

---------------------------------------------------------------------------------------------------------------------

## 1. What changed since 2026-12-04

1. **MoE expert pruning moved into scope, and three 2026 studies prune our exact base.** With 75% of routed experts
   removed by REAP from Qwen3.6-35B-A3B, GSM8K fell from 0.962 to 0.742 and HumanEval+ from 0.917 to 0.331 [SlimWise].
   At 25% keep with coding calibration, HumanEval+ fell from 0.890 to 0.787 [Jha-code]. With biomedical calibration and
   no training, REAP at 75% kept 96.7% of generation utility, while "classification tasks show a gradual performance
   decline before dropping severely" [Yamaguchi]. No expert-pruning study of a vision-language MoE above 50% removal, or
   on medical images, was found by the researchers or the verifiers [B1 notes, "Not found"; verify_B1, implication 8].
   The nearest leads are training-free merging of VLM MoEs at 62.5-75% [VA: M2-Merge, NEW] and a speech-centric
   omni-modal MoE pruned to 32 of 128 experts and then fine-tuned [VA: PW-Pruning]; neither uses medical images
   [verify_B1, implication 8].

2. **Heals recover part of the gap, and recovery grows with what is trained.** A 100M-token distillation heal left the
   75%-pruned Qwen3.6 7.1-18.6 points below base [SlimWise]. A LoRA self-distillation heal closed 52% (HumanEval+) and
   23% (MBPP+) of the gap at 25% keep [Jha-code]. Recovery rises from router-only to router plus experts to
   full-parameter adjustment [PostCompAdj]. In one study, recovery experiments twice silently evaluated the unhealed
   model, once through "a precision path that rounded small updates away at merge time"; the author therefore requires a
   byte-level tensor diff plus a frozen-parameter check before believing any recovery number [Jha-code].

3. **For the mask, REAP-type saliency degrades far less than frequency-type criteria on Qwen models at 75% removal,
   though not least of all tested methods, and the calibration set moves the mask more than resampling does.** On
   Qwen3-30B-A3B MATH-500 with 75% removed (full model 96.40), REAP scored 76.07 while EASY-EP scored 31.73 and
   frequency 1.40; the paper's reconstruction-optimized selection scored 88.40 [OptEP (Q)]. On Qwen3.6 at 25% keep,
   routing-mass selection collapsed and REAP led MAN [Jha-code]. Prune sets agree at Jaccard above 0.95 across
   resamples but about 0.6 across calibration sets [HOPE]. In Qwen3-VL, vision-exclusive experts can be removed for
   under one point, while text positions carry the dependence [Lit-Up].

4. **No study averages seeds of a fine-tuned or pruned MoE, and the general seed-soup literature mostly reports gains,
   so it cannot predict the sign of a heal soup.** Uniform soups of seed-varied retrains beat the best candidate at 70%
   one-shot sparsity on T5 (24.51 vs 24.12) [SMS (Q)]. Two seed lineages averaged beat both endpoints in 14 of 14
   comparisons, in math RLVR on dense Qwen3 models with identical data order [PostTrainArith, NEW]. Three-seed LoRA
   soups of an 8B masked-diffusion VLM landed +0.4 [-2.2, +2.9] against the best seed [Canvas, NEW]. Failures occur
   when runs sit in separate basins [Juneja; ModelSoups]. Three verifiers concluded that not souping the heal is a
   judgment from our own G1 result and from cost, not a literature result [verify_B2 §2.1; verify_C2, implication 1;
   verify_D3, implication 1].

5. **Weight cosine does not predict merge success; the shrinkage arithmetic is exact but says nothing about accuracy.**
   Per-pair accuracy drop correlated 0.12 with task-vector cosine and 0.75 with a function-space forecast [Linearize].
   Seed-only RL updates with cosine 0.03 still averaged to gains [PostTrainArith]. For k equal-norm runs with pairwise
   cosine c, a uniform soup keeps sqrt((1+(k-1)c)/k) of a run's norm: 0.77 for three runs and 0.83 for two at c = 0.38
   [arith; checked in verify_B2 §2.1 and verify_C1 #6-7]. Model Stock would keep only 0.46 of a run's change for two
   seeds [ModelStock; verify_C1 #7].

6. **Two router findings matter for MoE post-training.** HARC reports "routing breakdown" in cross-task MoE merges, but
   on Qwen3-30B-A3B plain weight averaging cost 0.59 points, and later work finds that most route changes come from
   changed router inputs, not from router parameters [HARC (Q); VA: RoutingDrift]. Re-applied load-balancing loss at
   1e-3 trailed soft router anchoring on both tested models, while against no auxiliary loss the evidence is mixed
   [RouterPriorBias (Q)].
   In a LoRA adaptation grid, a coefficient of 1e-3 lowered the downstream average by 1.7 points against zero
   [MoE-PEFT (Q)]. Run 1 and heal 42 used 0.001 [int].

7. **New evidence on thinking under greedy decoding with a fixed cap supports non-thinking packaging.** Greedy decoding
   raised Qwen3.5-9B's MATH-500 loop share to 32.8% at an unchanged 32,768-token limit, against 2.2% under the paper's
   frozen sampling protocol with presence penalty 1.5 [LoopEscape (Q), NEW]. Greedy decoding collapsed a post-trained
   medical model's thinking mode to 14.0% from 83.5% [MG2-audit, NEW]. On lay-caption generation scored by a 3B
   evaluator, our exact MoE base scored 47.7 with thinking and 61.5 without under greedy decoding at 1,024 tokens
   [MEDLAYXPLAIN]. Thinking still wins CountBench for Qwen3-VL at 4B and 8B and loses ODinW-13 at every size
   [Qwen3-VL (Q)].

8. **Scoring choices move open-ended accuracy as much as model changes do.** Relaxing a parser from strict to loose moved
   a 15-run ladder by a median 28.25 pp and reordered the top checkpoint [Ruler, NEW]. Fuzzy string matching scored
   open-ended answers 4.7-17.4 points higher than an LLM judge across 372 agricultural image datasets [Ranario (Q)]. A
   decision-model judge rejected only 63.4% of wrong answers without a reference, while judges given a gold-labelled
   reference rejected more than 90% [Dan (Q), NEW]. Under binary answer matching, verbose, multi-answer and conflicting
   responses "do not increase scores and often reduce them" [Khatore].

9. **Unseen-source accuracy: fine-tuning gains are mostly in-distribution, coverage transfers, and pooled OOD numbers
   hide source-level effects.** QLoRA fine-tuning of MedGemma 1.5 and Gemma 4 on a photoacoustic image-quality rating
   task raised the in-distribution median agreement (Kendall tau) from 0.15 to 0.95, but the out-of-distribution
   median only from 0.01 to 0.05 [Grohl (Q), NEW]. Qwen3.5-9B SFT on 30 datasets scored 60.1 in-distribution and 35.8 on
   held-out slices, still 27.5 above zero-shot [Med-Agentic (Q)]. Medical MLLMs generalized to datasets in which at
   least part of the modality, anatomy and task elements were present in training [Med-MAT]. In label-guided searches,
   small weight displacements moved OOD accuracy either way while in-distribution outputs stayed approximately unchanged
   [EditableOOD (Q), NEW]. A 64-bit dHash flagged 93% of a clean chest-radiograph control as leaked [Vangala (Q)].

10. **New open data for counting, grounding and metadata coverage were verified, but none can enter training before
    2026-12-28.** Verified sources include CellFMCount (431,321 cell dots), Cholec80-Boxes (tool boxes), FAR-POLYP-SEG
    (polyp masks), the MILK10k training split and seven IHC sets; the MILK10k test split and TUM-HER2-TwoScans are
    evaluation-only [A1-A12]. The approved plan admits no new dataset, ledger row or download in this window [A13]. On a
    subpart-counting benchmark, predicting each category's most common training count reached 80.6% [SPINventory, NEW].

### 1.1 Status of Dec-4 review statements

| Dec-4 review statement | Status after this pass |
|---|---|
| "Averaging fine-tunes from the same initialization is standard practice in Llama 3 and OLMo 2" | Qualified. Seed-only runs can sit in separate basins with lower in-distribution accuracy [Juneja]; our 9B gate/up soup lost 6.12 MSV-ID points [int]; in-basin full fine-tunes still average well [SMS (Q); PostTrainArith]. |
| MLP gate/up-only tuning: +30.5 learning, -2.1 held-out | Confirmed in v3 (ECCV 2026); held-out change is -4.6 on Qwen2.5-VL and -8.7 on LLaVA-NeXT; the last 4-5 layers drive the shift [Zhu-LMM]. |
| "WiSE-FT bought 4-6 points under distribution shift for CLIP" | For generative VLMs WiSE-FT "requires careful selection of task-dependent blending coefficients" [Zhu-LMM]; our 9B sweep failed its bar [int: C2 notes §0]. |
| "Thinking or recite-then-answer hurts perception at this size" | Strengthened for greedy decoding with a fixed cap [LoopEscape (Q); MG2-audit; MEDLAYXPLAIN]; qualified for counting at 4B and above, and for the 0.8B card under vendor sampling [Qwen3-VL (Q); verify_D2, implication 1]. |
| "the exact dataset-native label string is the only answer that leaves it nothing to interpret" | Supported: hedges do not raise binary-matching scores [Khatore]. Lenient judges accept many under-specified answers [Thakur (Q)], which is not a strategy to use [judg]. Judges given a gold-labelled reference reject over 90% of wrong answers [Dan (Q)], but that result covers wrong short numeric or entity answers, not hedges, synonyms or coarser labels [verify_D1, implications 2 and 7]. |
| xywh instead of native xyxy drops Qwen3.5 F1@0.5 from 77.7 to 17.4 | Extended: pixel-coordinate readout is weak zero-shot in Qwen3-VL [Readout]; after SFT, all 588 detection responses of a Qwen3.5-9B adapter were valid coordinate lists [Sabir]. |
| A second LLM judge agrees with the first on 89.5% of items | Extended: scorer choice moves accuracy by 4.7-17.4 points [Ranario (Q)], and a parser change by a median 28.25 pp [Ruler]. |
| No MoE discussion; the only pruning line is a dense "FFN prune + KD heal" row | Superseded: X_P is a pruned and healed MoE; see Section B. |
| Track 2: ask for a symmetric (non-thinking) base measurement | The base is measured with default settings, thinking on [int: task brief]; greedy loops and a shared cap depress thinking-mode scores [LoopEscape (Q); CouplingTax (Q); MG2-audit]. |

---------------------------------------------------------------------------------------------------------------------

## A. Datasets (verified findings of the 2026-12-20 dataset run)

All facts in this section come from deep_research_A.md, findings F1-F13 [A1-A13]. F1-F12 passed that run's
three-vote verification, F5 and F11 by 2-1; F13 is a local repository check by its synthesis step and was not voted
[A: F13]. Licences were read on 2026-12-20 and can change [A: Caveats]. Whether any of these
datasets is a source of the challenge's own data was not assessed [A: Caveats].

| Key | Dataset | What it adds | Size | Licence as read | Use class | Local status | Main caveat |
|---|---|---|---|---|---|---|---|
| A1 | CellFMCount | Fluorescence cell counting; stains DAPI, Cy3, AF488, PI; markers Ki67, TuJ1, MAP2ab, RIP, GFAP | 3,023 images; 431,321 dots | CC BY-SA 4.0 | Training candidate (post-deadline) | Absent from ledger, registry, denylist | Counts 143 ± 316 per image, up to 2,546; no split on Zenodo; overlap with the group's IDCIA set (262 images) not stated |
| A2 | IHC sets listed in Sepia's appendix | Stain and marker coverage, IHC classification, point counts | CISH 2,898 core images (13 markers); ADEL 418 HER2 images; HER2-IHC-40x 9,940 patches (official 8,093/1,847 split); IGNITE 83,498 nuclei and 845,501 cells; HER2match 17 slides; PRECISE 24,387 annotations; HANCOCK (PD-L1) | CISH CC0; ADEL CC BY 4.0; HER2-IHC-40x CC BY-SA 4.0; IGNITE and HER2match CC BY-NC-SA 4.0; PRECISE CC BY 4.0; HANCOCK CC BY per its download page (URL not recorded) | Training candidates; keep HER2-IHC-40x and IGNITE official test sets as holdouts; **PRECISE is filed as an unseen-source validation candidate (msv_ood) and then must not be trained on** | IGNITE, ADEL, PRECISE are registry candidates without ledger rows; the rest absent | Not cleared: IMPRESS-pCR (licence not established), MSK-Lung-PDL1 (access terms not checked); use original hosts, since the wearewaiv copies are gated |
| A3 | Patherea | Ki-67 per-cell point labels | 202,807 labels over 100 annotated samples, only 71 unique | CC BY-NC 4.0 (verifier's reading of the repository; a separate claim about the Hugging Face card's licence tags, gating and files was refuted 0-3, so re-read the card before any ledger row) | Training candidate after deduplication | Absent | The 29 breast regions were annotated twice; keep one copy, or both on one side of any holdout; the v1.1 release is smaller than the paper's totals |
| A4-A5 | Cholec80-Boxes | Surgical-tool boxes; detection, box-grounded classification, instrument counts | 15,691 frames from videos 41-45 at 1 Hz, 854×480, 7 tool classes | CC BY-NC-SA 4.0 (tier B) | Training candidate | No ledger row; cholec80_tool and cholec80_phase are approved | Box rows from videos 41-45 must fall on the same holdout side as those videos in the approved entries; the content description rests on a 2-1 vote |
| A6 | FAR-POLYP-SEG | Polyp masks (boxes and counts derivable from masks); Healthy/Polyp frame class | 8,181 frames from 455 patients; 432 polyp frames | CC BY 4.0 (tier A) | Training candidate | Absent | One centre; no boxes, histology or size labels; patient-grouped 5-fold manifests on GitHub |
| A7 | MILK10k | Paired clinical and dermoscopic images; 11 diagnoses; anatomic-site metadata | Training split 10,480 images of 5,240 lesions | CC BY-NC 4.0 (tier B) | Training split: candidate. **Test split (958 images, 479 lesions): evaluation-only** | Registry candidate without ledger row | Hash-check overlap with the approved ISIC 2016-2020 images |
| A8 | FM-ULTRASOUND (NEW report, 2026-12-05) | Multi-task ultrasound (12 segmentation, 9 classification, 3 detection, 3 landmark tasks) | 68,988 internal images (40,388 train / 6,743 val / 21,857 test) | Paper states CC BY 4.0; conflicts with CAMUS's CC BY-NC-SA 4.0 | Limited: mostly repackages sets already in the ledger; validation and test are not disclosed | Absent | Only about 6.4k training images were not public before |
| A9 | OCT5k | OCT layer masks and biomarker boxes | 5,016 layer labels on 1,672 B-scans; 4,698 boxes on 566 scans | Labels CC0; Rasti images no licence (tier C); Kermany images CC BY 4.0 | Only boxes on Kermany images look usable | Registry candidate without ledger row | Must follow kermany2018_oct's patient grouping; medium confidence |
| A10 | CLARUS-700 | Ultra-widefield fundus multi-labels, quality grades, laterality | 1,051 images from 674 patients; official patient split 737/150/164 | Unresolved (figshare field null; DataCite lists CC0 1.0) | Pass-1 classification and Pass-2 metadata only | Absent | Confirm the licence on the record before a ledger row |
| A11 | Sepia (NEW, 2026-12-10) | Evaluation framework for pathology encoders on IHC | 17 public datasets and 4 external test sets; 22 evaluation columns | Repository CC BY-NC 4.0; dataset mirrors gated or private | **Context and evaluation reference only; not a training corpus** | — | Tests no generative VLM; the framing rests on a 2-1 vote |
| A12 | TUM-HER2-TwoScans (NEW, created 2026-12-08) | 200 HER2 slides scanned on two scanners | 200 slides, 50 per score | CC BY-NC-ND 4.0, gated | **Evaluation-only** (test split only; tier C) | — | No-derivatives term |
| A13 | Policy finding | — | — | — | None of these can enter training before 2026-12-28 | — | The approved plan's list of things it will not do includes "add new datasets ... in this window" |

Supporting quotes from the dataset run:
- Cholec80-Boxes, Zenodo description: frames "extracted from five videos of the Cholec80 dataset ... at a rate of 1 Hz"
  [A5].
- MILK10k test split, challenge page: ground truth "Not Available ... currently being used in a Live Challenge" [A7].
- OCT5k, paper's Usage Notes: "The data set consists of annotations only" [A9].
- Sepia, GitHub README: "Dataset and model licences are set by their providers" [A11].
- Approved plan (docs/overhaul_plan_2026-12-19.md l.590), in its list of things it will not do: "add new datasets,
  general or replay data, or non-Qwen synthetic text in this window" [A13; int].

What the dataset findings mean [A13]:
- Open, non-credentialed counting data exist for cells and nuclei (A1, A2, A3), instruments (A4) and polyps (A6).
- IHC, ultra-widefield fundus and clinical-versus-dermoscopic sets would widen Pass-2 stain and submodality coverage after
  the challenge (A2, A7, A10).
- FM-ULTRASOUND shows why hash deduplication is needed before any training use (A8).
- Nothing verified in the dataset run contradicts the 0.8B, MoE or 9B recipes.
- Any choice of which modality gets new counting data must not be driven by the dev set's makeup (plan l.214, as recorded
  in A13).

---------------------------------------------------------------------------------------------------------------------

## B. MoE expert pruning and recovery

The Dec-4 review did not discuss MoE models; its only pruning line was a dense "FFN prune + KD heal" row. X_P makes
four questions relevant: how much one-shot pruning at about 72%
removal costs, which criterion and calibration to trust, how much a heal recovers, and whether heal seeds can be
averaged.

### B.1 Same-base analogues of X_P

| Study | Setting | Experts removed | Calibration | Training after pruning | Result |
|---|---|---|---|---|---|
| [Yamaguchi] (C) | Qwen3.6 35B, 256 experts; text-only biomedical tasks; thinking off | Up to 87.5% in 12.5% steps | 128 MedINST training demonstrations | None | REAP at 75%: generation keeps 96.7% of baseline utility; EASY-EP MultiMedQA .838 at 50% and .665 ± .137 at 75% |
| [SlimWise] (Q) | Qwen3.6-35B-A3B; thinking on; sampled decoding | 75% (m' = 64), same count in every layer | REAP calibration mixture | Distillation from the unpruned teacher (α_CE = 0.1, top-64 KL) on about 100M tokens; trains a new second shared expert (its down projection initialized to zero), the routers (LR one tenth) and norms; the original shared expert, routed experts and attention frozen | REAP at 75%: GSM8K .962 → .742, MATH-500 .983 → .831, HumanEval+ .917 → .331, MBPP+ .969 → .524; after distillation .886 / .912 / .805 / .783, still 7.1-18.6 below base |
| [Jha-code] (Q) | Qwen3.6-35B-A3B; coding; greedy pass@1 at Q8_0 | 75% (25% keep) | 2,047 coding-heavy prompts | Self-distillation on base-model answers; LoRA r64 on attention, linear attention and the shared expert; routers in full; routed experts frozen | HumanEval+ .890 → .787 → .841 (52% of the gap); MBPP+ .772 → .659 → .685 (23%) |

- **[Yamaguchi]** "On the Utility and Factual Reliability of Pruned Mixture-of-Experts Models in the Biomedical Domain",
  arXiv 2607.01444v1 (2026-07-01). (C)
  - Sec. 5.1: "For instance, at a 75% pruning ratio, Qwen3.6 under REAP retains 96.7% of its baseline utility (a
    negligible 3.3% drop). In contrast, classification tasks show a gradual performance decline before dropping
    severely."
  - Abstract: "When shifting to the general domain, both utility and reliability degrade rapidly."
  - Sec. 6: "dual-domain calibration mitigates general utility degradation, boosting it from .387 to .597 at 75%
    pruning", at a cost in biomedical utility (MultiMedQA .665 → .563); both are EASY-EP results (Table 2).
  - Verifier caveats: n = 3 calibration seeds, so .665 vs .563 is within about one SD (.137). The unpruned thinking-off
    baseline (.802) is below the 50% EASY-EP model (.838). REAP at 50% averages only .731 on the same nine tasks
    [verify_B1 #1]. "Classification" means biomedical MCQA and NLP tasks, not image labels; "general domain" means
    IFEval, GSM8K, HumanEval and MMLU [verify_B2 E5].
- **[SlimWise]** "SlimWise: Decoupling Expert Pruning Across Prefill and Decode for Efficient MoE Serving", arXiv
  2609.34117v1 (2026-09-28). (Q in verify_B1; C in verify_B2)
  - Setup quotes: "Qwen3.6-35B-A3B (m = 256, k = 8, 40 layers)"; "Each configuration retains the same number of experts
    in every layer"; "All benchmarks use sampled decoding with thinking enabled".
  - "At m'=64 (75% pruning), conventional pruning substantially degrades accuracy and shortens median responses across
    all four benchmarks." Median GSM8K length fell from 1.7k to 0.3k tokens.
  - L44: "we restrict training to the always-on components like the shared expert, routers, and normalization layers,
    leaving the routed expert weights and attention parameters frozen. Together they account for 0.42% of the
    parameters in Qwen3.6-35B-A3B ... Because even small router updates can change token-to-expert assignments, we set
    the router learning rate to one-tenth that of the other trainable parameters."
  - Correction: the trained shared expert is a new one: "We freeze the original shared expert (SE1 in Figure 1a) and add
    a second expert of the same intermediate width (SE2), with its down projection initialized to zero." The heal is
    distillation on teacher-generated thinking rollouts, 8,000 steps at batch 8 [verify_B1 #2; verify_B2 E8].
  - Correction: SlimWise's own method prunes the decoder only and reuses the full model's prefill cache, so its headline
    numbers do not transfer to whole-model pruning; the conventional-pruning rows above are whole-model [verify_B2 E8].
    The "after distillation" figures are Table 2's "+ Distill.†" row directly under REAP: a conventionally pruned
    student distilled on its own prefill caches, which the paper later reuses as "the same conventionally distilled
    student" for its SlimWise + Distill.† row (checked in the primary text by this audit).
- **[Jha-code]** Anik Jha, "Half the Experts, All the Code: One-Shot Domain Pruning of Mixture-of-Experts LLMs for
  Coding", arXiv 2607.16721v1 (2026-07-18). (Q in verify_B1; C in verify_B2)
  - L89: "we adapt every other linear projection (attention, the linear-attention projections, the shared expert) with
    LoRA rank 64, train the router matrices in full, and the routed experts stay exactly frozen (verified byte-identical
    after training)."
  - L90: "HumanEval+ from 0.787 to 0.841 (recovering 52% of the gap to base, net +9 problems), and MBPP+ from 0.659 to
    0.685 (recovering 23% of its gap, net +10 problems)." General-text perplexity went 5.20 → 30.9 → 9.4.
  - L85: "Deep pruning's damage is diffuse capacity loss, not item-specific expert deletion, which is why better
    selection cannot repair it."
  - L92: "A byte-level tensor diff plus a frozen-parameter check is therefore a required gate before believing any
    recovery number".
  - Sec. 5.6: "Re-profiling on the base model's own greedy outputs (on-policy calibration ...) lifts the 25%-keep
    specialist from 0.787 to 0.817 HumanEval+; protecting the top general-traffic experts before filling the budget by
    saliency (a union guard) reaches 0.829."
  - Correction: the on-policy and union-guard results are single runs on n = 164 without a CI. For the heal, "Neither
    single-benchmark gain is decisive on its own (n = 164 and n = 378 respectively) ... 43 problems flip to passing
    against 24 lost (exact McNemar p = 0.027)". The heal never edits kept experts [verify_B1 #3].

### B.2 What fails first after deep expert pruning

- **[RouterKD]** Hyeon & Do, "Is Retraining-Free Enough? The Necessity of Router Calibration for Efficient MoE
  Compression", arXiv 2603.02217v1 (2026-02-10). (C)
  - Qwen3-30B-A3B-Instruct-2507, 128 → 80 experts (37.5% removed), REAP calibrated on a "50/50 mixture of allenai/c4 and
    ... evol-codealpaca-v1". Table 2, original → REAP → REAP + Router KD: MedMCQA .5420 → .4100 → .4109; MedQA .4556 →
    .4218 → .4266; MMLU .7112 → .6483 → .6507; GSM8K .8628 → .8802.
  - Caveats: MedQA drops only 3.4 points; merging and MoBE editing lose MedMCQA too; no expert-weight heal was tested
    [verify_B1 #10].
- **[REAP]** Lasby et al., "REAP the Experts: Why Pruning Prevails for One-Shot MoE compression", arXiv 2510.13999v3
  (2026-05-13; ICLR 2026). (C)
  - On Qwen3-30B-A3B at 50% removal, the multiple-choice average fell from .721 to .503 while the code average fell
    from .558 to .541 (Table 2) [verify_B1 #6].
  - "C4 calibration results in a collapse in accuracy, with several compressed model instances failing to produce
    coherent outputs, resulting in 0% accuracy."
  - REAP saliency is conditional on routed tokens (Eq. 9); the README notes that "top-k router logits are now correctly
    renormalized to sum to 1" (2026-03-11). A read-only check found that the local Qwen3.5/3.6 MoE router renormalizes
    its top-k weights [verify_B1 #6].
- **[HOPE]** Tseng, Kaul, Zancato, Xia & Soatto, "Higher-order pruning of experts in mixture-of-experts language models",
  arXiv 2609.18916v3 (2026-09-29). (Q in verify_B1; C in verify_B2)
  - On Qwen3.5-35B-A3B at 50% removal with REAP, MMLU fell from 65.15 to 50.15 with Evol-CodeAlpaca calibration and to
    38.10 with SWE-bench-verified calibration (Table S1); HOPE itself scored 29.77 at 50% with Evol-CodeAlpaca
    [verify_B1 #7].
  - Correction: "knowledge is the first casualty" does not follow. With Evol-CodeAlpaca calibration LiveCodeBench falls
    more than MMLU (at 50%: MMLU -15.0, LiveCodeBench -35.8), with the other calibration set the order reverses, and the
    base harness looks anomalous (IFEval 21.2) [verify_B1 #7].
- **[Jha-retry]** Anik Jha, "Reasoning Again with a Quarter of the Experts: Retry First, Then Train", arXiv 2611.20419v2
  (2026-11-27). (C)
  - On a 256-expert, top-8, one-shared-expert 122B model pruned to 64 experts per layer: "Pruning raises the share of
    problems that end in a loop at the limit by +36.7 pp ... and accounts for a +30.0 pp drop in solved problems"
    (71 solved and 44 loops, against 107 and 0 unpruned).
  - Caveats: both arms are 2-bit GGUF; the task is long-form code reasoning (16-32K tokens) [verify_B1 #9].
- **[PruneDontMerge]** Rasymas & Kvedaras, "Prune, Don't Merge: Expert Compression of Mixture-of-Experts LLMs on
  Multilingual Production Tasks", arXiv 2611.12240v1 (2026-11-09); journal version in Information 17(12),
  doi:10.3390/info17121260, published 2026-12-07 (NEW). (C)
  - On an open-label categorisation task judged in production, REAP at 25% removal changed the score by -1.0 (CI -2.2 to
    0.4; adjusted p = 1.000) and REAP at 50% by -6.7; yet at 25% "only 78.0% of its categories equal the base model's".
  - On discriminative tasks "the schema keeps JSON valid in at least 99.9% ... so the failures there are wrong answers";
    output-contract failures dominate long generation. Guidance: "Treat 25% as the limit for generative products."
    [verify_B1 #12]
- **[NoSilverBullets]** Chen & Frieder, "No Silver Bullets for Top-Ranked ARC-AGI-2 & 3 Agents", arXiv 2612.07885v2
  (2026-12-09; v1 2026-12-04, so NEW is borderline). (C)
  - On a 512-expert model, pruning to 128 experts "collapses the output protocol"; the verifier notes these are "Two
    older task-score measurements ... under a different harness" [verify_B1 #14].

### B.3 Criterion and calibration

- **[OptEP]** Markovic-Voronov et al., "Reconstruction-Optimized Expert Pruning for Mixture-of-Experts Language Models",
  arXiv 2610.27123v1 (2026-10-19). (Q)
  - Qwen3-30B-A3B, MATH-500, 32 of 128 experts kept (Table 1/5): full 96.40; REAP 76.07; EASY-EP 31.73; frequency 1.40;
    M-SMoE merging 1.33; OptEP 88.40; OptEP with expert weight update 87.40-90.20. Qwen3-235B-A22B at the same ratio:
    REAP 84.07, OptEP with update 94.67, full 97.60.
  - "The same base model is used to generate the calibration traces".
  - Correction: these are not the only 75% numbers on a Qwen MoE ([Yamaguchi], [Jha-code]). The same tables show
    EASY-EP and frequency collapsing at 75%, which is evidence against frequency-retaining criteria at this ratio
    [verify_B1 #8].
- **[Jha-code]** Table 3, 25% keep on Qwen3.6: REAP .787, MAN .720, routing mass "collapse (2/8)". On Gemma, "routing
  mass beats REAP by 12.8 points, CI [+6.7, +18.9]", so the winning criterion flips between model families
  [verify_B1 #3].
- **[ScoreExperts]** Liu, Zhang, Ma, Chen, Yuan, "How to Score Experts for One-Shot MoE Expert Pruning: A Systematic
  Formulation and Selection Principle", arXiv 2606.15716v2 (2026-10-30; EMNLP 2026 Findings). (C)
  - "task-agnostic pruning should favor routed-token-averaged, gate-free activation-based criteria, whereas task-specific
    pruning can benefit from retaining routing-frequency and gate-weight information."
  - "routing frequency itself is a major source of calibration dependence".
  - Only 25% and 50% removal were tested [verify_B1 #13].
- **[NoSilverBullets]** gEAN: "REAP divides the same total by the number of calls to the expert; gEAN retains the
  frequency contribution." gEAN had lower deviation than REAP at every tested size on one 512-expert model, but
  deviation is "a token-fidelity measure, not a task score" and the fit "is not a validated conversion from pruning
  statistics to task score" [verify_B1 #14].
- **[HOPE]** L85: "Over 3 random trials, prune-set stability is high (> 0.95 Jaccard similarity on average) ... As
  expected, stability across different calibration sets is somewhat lower ... (HOPE's average calibration Jaccard index
  is 0.60, versus REAP's 0.61)." [verify_B2 E4]
- Verifier-added context:
  - [VA: WhatWeKeep] (arXiv 2610.41366v1): per the B1 verifier, the calibration domain moves the mask 4-9 times more
    than resampling does [verify_B1, missed work]. The researcher's entry for this paper (B1 notes E5) received no
    verdict, so none of its other statements is used.
  - [VA: OverDispersed] (arXiv 2609.04453v1): "activation-aware scoring preserves mathematical reasoning but severely
    degrades knowledge-intensive science (an 18-point gap on GPQA), whereas frequency-based scoring exhibits the reverse"
    [verify_B1, missed work].
  - [VA: LayingOff] (arXiv 2612.01722v1): in biomedical domain-conditioned pruning of OLMoE at 25% removal, accuracy is
    "7 to 13 points below the unpruned model" [verify_B1, missed work].

### B.4 Modality

- **[MAEP]** Donggeun Kim, "Modality-Aware Expert Pruning for MoE-Based Multimodal Large Language Models", arXiv
  2611.05927v1 (2026-11-04; NeurIPS 2026). (C)
  - "Text-side importance serves as a preservation signal while vision-side importance serves as a pruning signal, and
    experts are ranked globally across layers." The vision-side signal comes from low-attention vision tokens.
  - "The advantage of modality-aware pruning grows with sparsity: at 25% REAP stays within ~2 points of MAEP, while at
    50% the gap widens to 2–6 points".
  - Qwen3-VL-30B-A3B at 50%: average retention REAP 86.6, MAEP 88.3, HC-SMoE 85.5; MMLU-Redux 79.0 → 56.0 / 53.0 / 56.0.
    On Qwen3-VL the lead is only 1.7 points, and MAEP is worse on MMLU-Redux [verify_B1 #4].
  - Ablation (InternVL3.5, 50%): without the modality split, ChartQA fell from 76.7 to 41.2; adding chart data to
    calibration "recovers 13.9 points on ChartQA"; a two-stage prune "is strictly worse" [verify_B1 #4].
  - Training-free; nothing above 50% [B1 notes E4].
- **[Lit-Up]** Ge, Li, Geng, Qiu, "Lit Up but Not Needed: Scoped Lesions Show Where Multimodal Mixture-of-Experts Depend
  on Their Experts", arXiv 2611.31576v1 (2026-11-23). (C)
  - Abstract: "In Qwen3-VL they receive a quarter of all image-token routing, and lesioning all of them costs less than
    one percentage point on average over eight perception benchmarks and free-form OCR, no more than lesioning a random
    set of the same size."
  - Abstract: "In Qwen3-VL, silencing every expert at every image position costs 3 points, against 45 at text positions,
    where the dependence sits in dual-use experts that text-only tasks need as well."
  - "Expert selection, pruning and skipping should follow the lesion, not the map."
  - Caveats: the lesions remove 3-12% of experts, not 72%; general perception benchmarks only; Qwen3.5/3.6 and medical
    images untested; image-side dependence is 26 points in Gemma4 [verify_B1 #5].
- Verifier-added context:
  - [VA: M2-Merge] (arXiv 2612.21671v1, NEW, 2026-12-14): training-free expert merging of VLM MoEs at 62.5-75%
    reduction; "experts essential to the smaller population can receive diluted scores"; at 75% it retained 63.0%
    (DeepSeek-VL2-Tiny) and 67.4% (Kimi-VL) of performance; no REAP baseline and no heal [verify_B1, missed work].
  - [VA: PW-Pruning] (arXiv 2610.26891v1): on a speech-centric omni-modal MoE pruned to 32 of 128 experts and then
    fine-tuned, separate input-phase and answer-phase statistics beat pooled selection by 3.20 and 4.38 points over
    three runs [verify_B1, missed work].

### B.5 Merging versus pruning at high ratios

- [REAP]: "M-SMoE produce mean decreases in accuracy >5% at 25% compression and >20% at 50% compression"; merging does
  well on multiple choice, where at 50% HC-SMoE beat REAP (.542 vs .503) [verify_B1 #6].
- [OptEP (Q)]: at 75% removal on MATH-500, M-SMoE merging scored 1.33 against REAP's 76.07 [verify_B1 #8].
- [PruneDontMerge]: "REAP is significantly better in 16 of 20 comparisons and REAM in 2" [B1 notes E6; verify_B1 #12].
- [NoSilverBullets]: "Expert-merging variants reduced deviation by at most 1% in these comparisons." [B1 notes E17;
  verify_B1 #14]

### B.6 Recovery (healing)

- **[PostCompAdj]** Hyeon & Do, "Beyond Retraining-Free MoE Compression: A Cost-Normalized Study of Post-Compression
  Adjustment", arXiv 2609.06076v2 (2026-09-29; EMNLP 2026 Main). (C)
  - L7: "Using only 3,000 C4 examples and a single epoch of adjustment, FULL FT recovers 37.3% of the
    original-to-compressed performance gap on average."
  - L123: "For both LM fine-tuning and KD, recovery increases from router-only to router+top-k experts,
    router+all-experts, and full-parameter adjustment. The large gain from router+all-experts to full adjustment
    suggests that compression-induced noise propagates beyond MoE modules into dense/shared components."
  - L23: "Router-only adjustment can alleviate some routing mismatch, but it is not sufficient to recover expert function
    distortion and router-expert interaction error."
  - Caveats: only 25-50% of experts removed; 37.3% averages pruning and merging (pruning alone: +2.87 pp for full FT);
    text-only C4; Qwen3-30B-A3B has no shared expert [verify_B2 E2].
- **[HOPE]** L87: "HOPE outperformed REAP both before and after SFT (Figure 6): that is, fine-tuning narrows the gap but
  does not close it." The SFT was full-parameter at LR 1e-6 for about 1B tokens on Qwen3.5-122B-A10B at 50%; the text
  description implies about 28-48% of the gap closed [verify_B2 E4].
- **[Martin]** Martin, Bandarkar & Peng, "Extracting Small Translation Specialists from LLMs by Aggressively Pruning
  Experts", arXiv 2605.28042v2 (2026-08-31; EMNLP 2026 Main). (Q)
  - Corrected finding: on GPT-OSS-20B translation, recovery used full fine-tuning, justified by an untested claim that
    PEFT cannot refit pruned blocks; 10k-sample sequence-level distillation "clos[ed] over half of the drop" at 68.75%
    pruning and left 75%-pruned models about 0.04 xCOMET below the parent. The paper has no LoRA or PEFT recovery run,
    and [Jha-code] reports the opposite on our base [verify_B2 E3].
- **[LORE]** Tan, Wang, Bai, Gong, Li, Jin, Du & Li, "LORE: Learning to Omit Redundant Experts", arXiv 2612.15200v2
  (2026-12-10; NEW). (Q)
  - Corrected finding: a routing-cost regularizer during SFT concentrates traffic before usage-based pruning; best average
    at 25% and 50% on OLMoE-7B and Qwen3-30B-A3B-Base, "retaining over 96%" on Qwen3 at 50%. It measures no
    post-pruning fine-tuning; its 75% sentence ends "governed primarily by the pruning budget rather than ρ" and concerns
    a regularization sweep, not healing [verify_B2 E13].
- **[SlimQwen]** Tang et al. (Qwen team), "SlimQwen: Exploring the Pruning and Distillation in Large MoE Model
  Pre-training", arXiv 2605.08738v2 (2026-05-18). (C)
  - Table 1, Qwen3-Next-80A3B compressed to 23A2B with 120B tokens: teacher 82.68; pruned + LM loss 69.96; pruned + KD
    loss 73.45 (the KD loss combines LM, KD and MTP terms). At 400B tokens, "no single one-shot pruning or merging method
    establishes consistent superiority" [verify_B1 #15].
- **[RouterKD]** and **[PostCompAdj]** L23 both find that router-only repair does not restore lost function (above).

### B.7 Router learning rate and auxiliary load-balancing loss in post-training

- **[RouterPriorBias]** Lee, Kim, Han, Yun, Choi & Yoo, "Router Prior Bias: Preserving Base Routing Structure in MoE
  Post-Training", arXiv 2609.08115v1 (2026-09-08); Findings of ACL: EMNLP 2026, pp. 50281-50301, doi
  10.18653/2026.findings-emnlp.2339. (Q)
  - L18: "Re-applying the pre-training load-balancing loss during MoE post-training degrades downstream performance
    relative to leaving the inherited routing softly anchored ... Whether soft anchoring additionally outperforms an
    unanchored no-load-balancing baseline is model-dependent, and we report both directions."
  - Corrected finding: load-balancing loss (LBL) at 1e-3 trails soft anchoring on both models. Against no auxiliary loss
    the evidence is mixed: no auxiliary loss is better on Qwen3-30B-A3B-Base (math 56.96 vs 54.94 ± 1.87; coding 64.10 vs
    62.97) and on Moonlight with OpenR1-Math (40.44 vs 31.20), while LBL is slightly better on Moonlight's main corpora.
    These are 5-epoch full post-training runs of base models, not recovery after pruning [verify_B2 E6].
- **[MoE-PEFT]** Li, Ye, He, Ye, Yang & Chen, "An Empirical Study of Parameter-Efficient Fine-Tuning for
  Mixture-of-Experts LLMs", arXiv 2610.26370v1 (2026-10-19). (Q)
  - L43: "Figure 6 shows a 68.5% downstream average without auxiliary loss; coefficients of 10^{-4} , 10^{-3} , 10^{-2}
    , and 10^{-1} yield 68.1%, 66.8%, 64.6%, and 58.6%. At 10^{-3} , MMLU-Pro rises 1.2 points, IFEval falls 2.5, and
    the downstream average falls 1.7 relative to zero."
  - L247: "A coefficient around 10^{-4} is a safe choice when routing regularization is required".
  - Corrected finding: at a comparable LoRA budget, expert-only adaptation gives the best downstream average (68.6 vs
    67.0 for attention plus experts), but attention plus experts retains more general capability (MMLU-Pro -1.8 vs -3.3;
    IFEval -1.0 vs -3.6) [verify_B2 E7].
- **[SlimWise]** sets the router learning rate to one tenth of the other trainable parameters (L44 and L142: "a learning
  rate of 10^{-4} , reduced to 10^{-5} for routers") [verify_B2 E8].

### B.8 Averaging fine-tuned MoE checkpoints

- **[HARC]** Huang, Shi, Quan, Wang, Zhang & Wang, "When Model Merging Breaks Routing: Training-Free Calibration for MoE",
  arXiv 2606.03391v1 (2026-06-02; ICML 2026, PMLR 306 per the paper). (Q in verify_B1 and verify_C1; C in verify_B2)
  - Abstract: "We identify a critical failure mode in MoE merging, termed routing breakdown, in which the merged router
    fails to dispatch tokens to suitable experts."
  - Individual specialists → weight averaging → averaging + HARC: OLMoE 40.05 → 34.43 → 34.93 (HumanEval+ 33.50 →
    20.27); Qwen3-30B-A3B 75.83 → 75.24 → 75.51 [verify_B1 #11].
  - Corrections: all merges combine different-task fine-tunes; the 50.11% expert-mismatch figure was measured for WUDI
    merging, not weight averaging [verify_B2 E9]. Later work on DeepSeekMoE, OLMoE and Qwen3-MoE disputes the mechanism:
    "In 77.7–96.9% of changed-route events, input-only replacement changes the source expert set, whereas parameter-only
    replacement does not", router-parameter changes account "for at most 1.8%", and "source-route restoration does not
    establish reliable task benefits in the evaluated merged models" ([VA: RoutingDrift], arXiv 2609.32821v1, quoted
    by verify_B1 #11 and verify_B2 §2.2).
- **[DiLoCo-MoE]** Xin, "Distributed MoE Pretraining with DiLoCo: Routing Stability Under Infrequent Synchronization",
  arXiv 2612.01273v1 (2026-12-01). (C)
  - L10: "Routers stay aligned, and merging does not break the model. Late in training, workers pick the same experts
    for 94–97% of tokens."
  - L59: "With two workers, merging costs a little (+0.011 and +0.014)."
  - Caveats: a 78M-parameter model trained from scratch and merged every 16-256 steps; syncing expert layers less often
    than shared layers cost up to 0.95 in validation loss [verify_B2 E15]. It does not cover one-shot averaging of
    independently fine-tuned runs [verify_C1 #12].
- **Not found:** any study that averages seeds of a fine-tuned or pruned MoE, or that compares a gate/up-only heal with
  other heal scopes [B1 notes; B2 notes §5; C1 notes §6; C2 notes §6; confirmed by verify_B2 §2.1].

### B.9 Active versus total parameters

- **[Parrots]** Jelassi et al., "Mixture of Parrots: Experts improve memorization more than reasoning", arXiv
  2410.19034v2 (2025-03-01; ICLR 2025). (C)
  - L92: "We observe that performance on world-knowledge tasks is governed by the total number of parameters while
    performance on reasoning tasks depends more on the number of active parameters (Figure 1)."
  - Caveat: models trained from scratch; nothing on pruning a trained MoE [verify_B2 E14].

### B.10 Synthesis for X_P

- One-shot removal near 75% costs a lot on our base, and in-domain calibration protects in-domain generation more than
  classification [SlimWise; Jha-code; Yamaguchi].
- Published heals closed between about a quarter and four fifths of the pruning gap, and none closed it fully: 23% and
  52% with LoRA self-distillation at 75% removal [Jha-code]; 53-81% across four benchmarks with distillation from the
  unpruned teacher at 75% [SlimWise (Q); arith from its Table 2 rows]; about 28-48% after full-parameter SFT at 50%
  [HOPE]; just over half at 68.75% [Martin (Q)]. Recovery grows when more parameter groups are trained [PostCompAdj].
  A layer-wise reconstruction update of the kept experts' weights (EWU) kept 97% of baseline MATH-500 accuracy at 75%
  removal on Qwen3-235B-A22B (94.67 vs 97.60), a case the range above leaves out [OptEP (Q); verify_B2, implication 6].
  Our heal trains on far more in-domain data than these studies [verify_B2 §2.6], so these fractions are a weak prior
  for X_P [judg].
- Losses concentrate where the calibration data do not reach and on knowledge-type items [Yamaguchi; RouterKD; REAP],
  with the caveat that "knowledge first" is not established in every study [HOPE (Q)]. None of these three studies
  trains expert weights after pruning ("no expert-weight heal was tested" in [RouterKD], which calibrates only the
  routers), so they do not show where heal data reach [judg].
- Of the established saliency criteria compared on Qwen at this ratio, REAP degrades far less than frequency-type
  criteria, which collapse [OptEP (Q); Jha-code]; OptEP's own reconstruction-optimized selection did better than REAP
  at 75% (88.40 vs 76.07 on MATH-500) [OptEP (Q)].
- Evidence on modality guards points to protecting the experts of the smaller token population, which in a VLM are text
  and answer tokens, not image-heavy experts [Lit-Up; MAEP; verify_B1, implication 5].
- Pruning beats merging for generation at 25-50% removal [REAP; PruneDontMerge] and at 75% on MATH-500 (M-SMoE
  1.33 vs REAP 76.07) [OptEP (Q)]; merging stays competitive on multiple choice [REAP], and the training-free VLM-MoE
  merges at 75% have no pruning baseline [VA: M2-Merge].
- For averaging heal seeds, the MoE-specific evidence is cross-task or toy-scale [HARC (Q); DiLoCo-MoE].

---------------------------------------------------------------------------------------------------------------------

## C. Post-training

### C.1 Soups and weight averaging

**Where uniform seed soups work.**
- **[SMS]** Zimmer, Spiegel & Pokutta, "Sparse Model Soups: A Recipe for Improved Pruning via Model Averaging", arXiv
  2306.16788v3 (2024-03-23; ICLR 2024). (Q in verify_B2, verify_C1, verify_C2)
  - The often-quoted sentence is verbatim: "as sparsity increases, this benefit declines, with UniformSoup collapsing in
    performance."
  - Correction: the collapse appears at 99% one-shot unstructured sparsity and above ("this problem occurs at 99% pruned
    in One Shot and above"). Elsewhere: "With just the random seed varied for the m models, none appear to diverge to a
    different basin, rendering greedy subset selection unnecessary. The uniform approach predominantly outperforms the
    greedy one." [verify_B2 E10; verify_C2 #3]
  - Uniform soup against the best candidate: T5/WMT16 at 70% one-shot with 2-epoch retraining 24.51 vs 24.12; MaxViT at
    85% 77.59 vs 77.37; ResNet-18 at 95% 95.03 vs 94.63; structured filter pruning to 80% 71.56 vs 70.61 [verify_C2 #3].
  - Corrected finding: seed-varied retrains of one masked network average well up to 98% unstructured sparsity; the
    paper "does not predict harm at 72% structured expert removal; if anything, it predicts no harm" [verify_B2 E10].
- **[PostTrainArith]** Zhou & Li, "The Arithmetic of LLM Post-Training: Merging and Distillation on a Moving
  Recipient", arXiv 2612.17722v1 (2026-12-10; NEW). (C in verify_C2; Q in verify_C1)
  - Sec. 6.3: "Averaging two fully trained lineages (K=4128) exceeds both endpoints in all 14 comparisons on E_in by up
    to 10.5 points." Sec. 1: "equal-compute two-run soups beat single full-length runs in 24 of 28 comparisons".
  - App. H: "The two mature RLVR updates have global cosine 0.03 despite 41% overlap among their largest-magnitude
    coordinates."
  - Extrapolating one lineage along its own update (ExPO) "adds at most 2.5 points".
  - Context: Qwen3 0.6B-8B lineages "differing solely in random seed" with identical data order; SFT then math RLVR at LR
    1e-6 "with reasoning mode disabled"; the 0.03 cosine covers the RLVR parts only [verify_C1 #9; verify_C2 #6].
  - Precision: merges were computed in FP32 and stored in BF16; "BF16 rounding leaves stored A_K−H_K with norm ratio
    1.27–1.30 and cosine 0.77–0.79 to nominal ½Δ^R_s", and the merges still beat both parents, so BF16 distortion was
    not shown to hurt [verify_C1 #9].
- **[Canvas]** Xia, Cheng, Bao, Liu, "The Canvas Reads the Tail: Diagnosing and Fixing Stopping in Masked-Diffusion VLMs
  for Table-to-LaTeX", arXiv 2612.08794v1 (2026-12-05; NEW). (C)
  - LLaDA-V 8B, LoRA rank 64, 500 steps at batch 8. Soups minus the nine seeds: +3.3 [+0.6, +6.0]; soups against each
    recipe's best seed: +0.4 [-2.2, +2.9], a CI that includes losses (Table 8).
  - App. C: "A soup averages the merged full weights (effective ΔW=BA, after merge_and_unload, in fp32 then cast back to
    bf16) of the three seeds of one recipe with equal weights" [verify_C1 #15].
- **[ModelSoups]** Wortsman et al., "Model soups: averaging weights of multiple fine-tuned models improves accuracy
  without increasing inference time", arXiv 2203.05482v3 (2022-07-01; ICML 2022). (C in verify_C1 and verify_D3; Q in
  verify_C2)
  - CLIP ViT-B/32, ImageNet / distribution shifts: best individual 80.38 / 47.83; uniform soup 79.97 / 51.45; greedy
    soup 81.03 / 50.75 (Table 3).
  - §2: "the greedy soup can be no worse than the best individual model on the held-out validation set."
  - §3: "we observe that the interpolation advantage is correlated with the angle φ and that varying the learning rate,
    seed, or data augmentation can produce solutions which are more orthogonal" [verify_C2 #2]. In this paper, more
    orthogonal fine-tunes gain more from interpolation, which cuts against reading a low cosine as a warning.
- **[WARM]** Ramé et al., "WARM: On the Benefits of Weight Averaged Reward Models", arXiv 2401.12187v1 (2024-01-22; ICML
  2024). (Q)
  - Sec. 4.2: "WA acts as a regularization towards the predictive mechanisms that are invariant across runs ... it would
    underweight the run-specific features (with low probability of being learned) inducing memorization."
  - Correction: Observation 3 compares weight averaging with prediction ensembling, not with the individual runs;
    against the runs, weight averaging is better when the runs are linearly connected (Obs. 1). WARM therefore does not
    predict a soup that loses to every member on in-distribution data; in WARM's framework that is a failure of linear
    mode connectivity [verify_C1 #5; verify_D3 E15].

**Where they fail.**
- **[Juneja]** Juneja, Bansal, Cho, Sedoc, Saphra, "Linear Connectivity Reveals Generalization Strategies", arXiv
  2205.12411v5 (2023-01-23; ICLR 2023). (C)
  - Abstract: "some pairs of finetuned models have large barriers of increasing loss on the linear paths between them."
  - "interpolated models that fall on barriers of elevated test loss do lead to lower ID accuracy."
  - With data order as the only source of noise, the split was rare: "a single model out of 48 falling into the outlier
    cluster" [verify_C1 #2].
- **[ModelSoups]** App. J.5: "Uniform soups show worse performance than the best individual model on all experiments,
  which could be an artifact of the broad range of hyperparameters used in the search." In Table J.1 the uniform soup is
  below the best model in 19 of 20 GLUE cells, over a sweep of LR 1e-6 to 1e-3, batch 8-64 and 2-5 epochs [verify_C1
  #1]. Sec. 3.3.1: barriers appear "mainly ... when fine-tuning with high learning rates".
- **[DiWA]** Ramé et al., "Diverse Weight Averaging for Out-of-Distribution Generalization", arXiv 2205.09739v2
  (2023-01-27; NeurIPS 2022). (C) Sec. 3.1: "Empirically, we show that DiWA works under two conditions: shared
  initialization and mild hyperparameter ranges." The paper gives no distance threshold [verify_C1 #4].
- **[Horoi]** Horoi, Wolf, Belilovsky & Dziugaite, "From Memorization to Parameter Interference: How Overtraining Experts
  Harms Model Merging", arXiv 2506.14126v2 (2026-06-16; ICML 2026; v1 2025-06-17 titled "Less is More: Undertraining
  Experts Improves Model Upcycling"). (C)
  - v1 abstract: "We trace this degradation to the memorization of a small set of difficult examples that dominate late
    fine-tuning steps and are subsequently forgotten during merging."
  - L73 (v1; not checked against v2): "Hard examples are overwhelmingly forgotten when merging, with over 50% of
    forgotten data points being in the top 30% in terms of data difficulty."
  - Caveat: different-task merges (8 vision or 7 NLP experts); seed soups untested [verify_C2 #4; verify_B2 E11].
- **[Qin]** Qin et al., "Exploring Mode Connectivity for Pre-trained Language Models", arXiv 2210.14102v1 (2022-10-25;
  EMNLP 2022). (Q)
  - "the linear mode connectivity of fine-tuning is better than adapter tuning"; the authors "hypothesize that more
    tunable parameters may yield better mode connectivity".
  - Correction: with the same initialization and only data order varied, adapters showed "a slight but negligible
    performance drop near the midpoint", so the paper does not explain a seed-only gate/up soup losing 6 points
    [verify_C1 #3].

**What predicts the outcome.**
- **[Linearize]** Hidekel & Raviv, "Watch Where You Linearize: Predicting and Correcting Model-Merging Interference",
  arXiv 2611.25000v1 (2026-11-18). (C) Table 1 caption: "At α=0.4 the per-pair accuracy drop correlates at 0.75 with the
  forecast and at 0.12 with task-vector cosine." Also: "Scores computed from the task vectors alone do not substitute for
  it" [verify_C1 #10]. CLIP multi-task merges.
- **[MonoSoup]** Abdollahpoorrostam, Dimitriadis, Hazimeh & Frossard, "Model soups need only one ingredient", arXiv
  2602.09689 (v1 2026-02-10; v2 2026-06-18, ICML 2026). (Q)
  - v1: "merging is effective when the fine-tuning updates are well-aligned, but fails when conflicting updates
    interfere."
  - Correction: the 2,409 pairs are CLIP fine-tunes from different hyperparameter settings, not seeds; the alignment
    filter is the average layer-wise cosine; per layer, our 0.8B runs (0.33-0.44) look like the 9B runs, so a value near
    0.4 would not separate good from bad soups [verify_C2 #5].
- **[OptMerge]** Wei et al., "OptMerge: Unifying Multimodal LLM Capabilities and Modalities via Model Merging", arXiv
  2505.19892v3 (2026-03-03; ICLR 2026). (Q) Sec. 1: "merging performance is influenced by the learning rate and
  iterations, which control the extent of parameter drift. Smaller parameter changes sacrifice task performance but lead
  to more effortless merging." Correction: the rise-then-decline evidence over training steps comes from CLIP-ViT
  multi-task merges, not from the MLLMs [verify_C1 #13].

**Shrinkage, rescaling and alternatives.**
- **[WARP]** Ramé et al., "WARP: On the Benefits of Weight Averaged Rewarded Policies", arXiv 2406.16768v1
  (2024-06-24). (C) "LERP tends to pull the merged model towards the initialization, especially as the angle Ω between
  task vectors is near-orthogonal", while "SLERP preserves their norms"; App. C.2: "for supervised fine-tunings, ... Ω
  typically range between 40° and 80°." The evidence is for RL policies [verify_C1 #6; verify_C2 #1].
- **[ModelStock]** Jang, Yun & Han, "Model Stock: All we need is just a few fine-tuned models", arXiv 2403.19522v2
  (2025-08-01; ECCV 2024). (C) Eq. 2: "w_H = 2cos θ/(1+cos θ) · w_12 + (1 − 2cos θ/(1+cos θ)) · w_0". At cosine 0.38 a
  two-seed merge keeps 0.46 of a run's change and a three-seed merge 0.50 [verify_C1 #7]. It was validated on seed-only
  CLIP fine-tunes; the case against it here is our internal 9B result [verify_C1 #7].
- **[DisTaC]** Yoshida et al., "DisTaC: Conditioning Task Vectors via Distillation for Robust Model Merging", arXiv
  2508.01148v3 (2026-03-02; ICLR 2026). (Q) "Model performance is more robust to shrinking the task vector than to
  stretching it". Correction: MAGIC (arXiv 2512.19320v1), cited only for its caution, actually finds that calibrated
  magnitude restoration after merging helps ("+4.3% on eight datasets"; "+8.0% on Llama"), with only magnitude-sensitive
  layers hurt by scaling up [verify_C1 #11].
- **[LAWA]** Sanyal et al., "Early Weight Averaging meets High Learning Rates for LLM Pre-training", arXiv 2306.03241v2
  (2023-12-11). (C) "models trained with high learning rates observe higher gains due to checkpoint averaging", and "the
  gains start diminishing towards the final stages due to the LR scheduler" [verify_C1 #14].

**Our numbers against the literature.**
- [arith; verify_B2 §2.1; verify_C1 #6-7] For k equal-norm runs with pairwise cosine c, the uniform soup's update has
  sqrt((1+(k-1)c)/k) of one run's norm and moves (1+(k-1)c)/k along each run's own update. At c = 0.38: k = 2 gives 0.83
  and 0.69; k = 3 gives 0.77 and 0.59, which matches G1's measured 0.77 [int]. The shared component is kept whole and the
  seed-specific parts are divided by k [verify_B2 §2.1].
- [verify_C1, implication 2] At c = 0.38 a two-seed midpoint is 0.87 times as far from each member as a three-seed
  centroid; under a quadratic barrier the loss ratio would be 0.75. This is geometry under an assumption, not a result.
- G1 lost 6.42 points against the runs' mean on MSV-ID Pass 1 [int]. The verifiers read this as an error barrier between
  seeds, not as a bad ingredient and not as the WARM effect [verify_C2 #2; verify_C1 #5; verify_D3 E15].

**Verifier-added context.**
- [VA: FAPFT] (arXiv 2312.15681v1): soups of partially fine-tuned ViTs beat full-fine-tuning soups ("Soup-FAPFT achieves
  an accuracy gain of 0.81% and 0.32%"), so partial fine-tunes are not inherently non-averageable [C1 notes §3;
  verify_C1, missing work].
- [VA: Kozodoi] (arXiv 2607.11997v2, ICML 2026 workshop): experts fine-tuned on five different domains from Qwen3.5
  0.8B, 2B and 4B (LoRA per verify_B2), then merged; "simple averaging degrades sharply with overfitting" (abstract,
  checked by the second audit) [B2 notes §2; verify_B2 §2.8]. These are multi-task merges, not seed soups.
- [VA: FissionFusion] (arXiv 2403.13341v2): for medical image classifiers, applying model soups "faces challenges and
  results in suboptimal performance" (abstract, read for this document). Its soups vary hyperparameters, not seeds.
- [VA: RealWorldSoups] (arXiv 2612.08664v1, NEW): "While linear mode connectivity is a necessary condition for productive
  model soups, it is not sufficient" [C1 notes §3; verify_C1, missing work]. Its ingredients are data-partition
  specialists, not seeds.
- [VA: PMA] (arXiv 2505.12082v3): in dense and MoE pretraining, "merging checkpoints trained with constant learning rates
  not only achieves significant performance improvements but also enables accurate prediction of annealing behavior"
  (abstract, read for this document). This is within-run averaging.

### C.2 Forgetting-aware fine-tuning

- **[Zhu-LMM]** Zhu, Gong, Xiao, Liu & Hoiem, "How to Teach Large Multimodal Models New Skills", arXiv 2510.08564v3
  (2026-10-22; ECCV 2026 Spotlight). (C)
  - Already in the Dec-4 review. New details: v3 reads "the up&gate layers of the MLP (+30.5/-2.1)"; held-out change is
    -24.6 (LLM) vs -4.6 (gate&up) on Qwen2.5-VL and -35.9 vs -8.7 on LLaVA-NeXT; App. E.2: "Late layers drive the
    effect. The last 4–5 transformer layers account for the vast majority of the shift" [verify_C2 #7].
  - §5.4: "WiSE-FT can preserve held-out accuracy better than LwF but requires careful selection of task-dependent
    blending coefficients".
- **[Li-MLLM]** Li, Zhang, Wang, Lyu & Yeung-Levy, "Fine-tuning MLLMs Without Forgetting Is Easier Than You Think", arXiv
  2603.14493v1 (2026-03-15). (C)
  - "Takeaway 1: Forgetting is not inevitable; it arises from over-optimization. Simple regularization (small learning
    rate or parameter-efficient training) preserves capabilities."
  - Rare domains: "keeping OOD^T-OOD^I within ≤ 2.5pp while yielding large ID gains (+66pp on BSCCM, +26pp on PitVis)".
  - Caveat: the paper's "small learning rate" is 1e-6; 1e-5 is its forgetting regime for full-LLM tuning; gate/up-only
    tuning at 1e-5 was not tested [verify_C2 #8].
- **[Joshi]** Joshi, Srebro & Malach, "Tune for Retention, Not Just Gain: SFT Forgets Far Less than You Think", arXiv
  2611.34579v1 (2026-11-25). (C) "lower learning rates (and batch sizes) cause only little forgetting, whereas aggressive
  ones can cause catastrophic forgetting." Appendix: "Below the critical learning-rate threshold where catastrophic
  degradation begins, we find that smaller batch sizes generally match or improve new-task gains." Text-only
  (Qwen2.5-7B, Llama-3.1-8B) [verify_C2 #9].
- **[Biderman]** Biderman et al., "LoRA Learns Less and Forgets Less", arXiv 2405.09673v2 (2024-09-20; TMLR). (C)
  "LoRA substantially underperforms full finetuning. Nevertheless, LoRA better maintains the base model's performance on
  tasks outside the target domain." [verify_C2 #10]
- **[ESFT]** Wang et al., "Let the Expert Stick to His Last: Expert-Specialized Fine-Tuning for Sparse Architectural
  Large Language Models", arXiv 2407.01906v2 (2024-07-05; EMNLP 2024). (C)
  - §6.3: "training shared parameters is more likely to cause overfitting on downstream tasks and forgetting on general
    tasks compared to training non-shared parameters."
  - Table 3 (specialised / general): relevant experts only 49.4 / 61.5; plus shared 49.8 / 60.7; plus non-expert 50.8 /
    60.3; full fine-tuning 51.0 / 58.8. "Shared parameters" there include gates, attention and embeddings; this is task
    customisation of an unpruned text MoE, not recovery [verify_C2 #11; verify_B2 E12].
- **[Illusion]** Zeng et al., "The Illusion of Expertise: Narrow Finetuning Induces Persistent Domain Priors in
  Vision-Language Models", arXiv 2611.39855v1 (2026-11-29); EMNLP 2026 main, pp. 37926-37947, doi
  10.18653/2026.emnlp-main.1668. (Q)
  - §4.3: "base Qwen2.5-VL-3B-Instruct scores 0.550 on MMStar; after AdaptLLM finetuning it scores 0.347 on Biomed (
    -37% relative)". The collapse is measured on AdaptLLM's released checkpoints [verify_C2 #12].
  - Correction: "The illusion of expertise is therefore an out-of-distribution phenomenon, not a universal visual
    blindness"; 1:1 generic mixing cut the sensitivity gap by 20% ("Generic mixing is real but modest") [verify_C2 #12].
- **[OPD]** Adhikari, Strub & Hosking, "Recovery, Transfer and Forgetting with On-Policy Distillation", arXiv
  2612.13544v2 (2026-12-10; NEW). (C) "OPD does not induce forgetting"; "The students of SFT teachers recover 75% of the
  experts' gain, and transfer 28%". Students are 30B-A3B MoEs and, in one setting, a Qwen3-4B student from a different
  initialization; text-only [verify_C2 #13].
- **[Dowser]** Hwang, Son & Kim, "Model-Dowser: Data-Free Importance Probing to Mitigate Catastrophic Forgetting in
  Multimodal Large Language Models", arXiv 2602.04509v7 (2026-06-01; ICML 2026). (C) "post-merging methods degrade
  rapidly once fine-tuning extends to earlier decoder layers". The tested methods are selective sparse edits (Grafting,
  DARE, Tailor), not WiSE-FT, LiNeS or soups [verify_C2 #14].
- **[WiSE-FT]** Wortsman et al., "Robust fine-tuning of zero-shot models", arXiv 2109.01903v3 (2022-06-21; CVPR 2022).
  (C) Already in the Dec-4 review. The verifier adds: "more aggressive fine-tuning (e.g., using a larger learning rate)
  ... can also reduce accuracy under distribution shift by a large amount" [verify_C2 #15].
- Internal results that these papers bear on [int: C2 notes §0, from progress.md]: the 9B WiSE-FT sweep (full-SFT 9B)
  failed its bar; the gate/up-only 9B against full SFT gave proxy +3.27 and MSV-ID -1.58.

### C.3 Compact medical VLMs

- **[MG2-audit]** Bayat Toksöz & Işık, "How robust are MedGemma 2's medical gains? An independent, contamination-aware
  audit against its own base model", arXiv 2612.12130v1 (2026-12-07; NEW). (C in verify_C3 and verify_D2; Q in
  verify_D3)
  - MedGemma 2 was "released 3 December 2026". "The card's MedQA comparison replicated: 84.0% versus 75.6% with thinking
    on (difference +8.3 pp, 95% CI 6.0 to 10.7)." "At 26B, MedGemma 2 did not outperform Gemma 4 on MedQA, MMLU medical
    or MedXpertQA."
  - Text-only; the audit was "recorded in an internal, dated plan rather than in a public registry" [verify_C3 #15;
    verify_D3 E13].
- **[MedMO]** Deria et al., "MedMO: Grounding and Understanding Multimodal Large Language Model for Medical Images", arXiv
  2602.06965v2 (2026-03-11; CVPR 2026). (Q)
  - "High-resolution training on 3M samples at 1280×1280 resolution to enhance spatial localization and fine-grained
    visual grounding"; "Stage 2 provides the largest gain".
  - DeepLesion IoU: "Fleming-VL-8B, InternVL3-8B, and Qwen3VL-8B obtain 0.00%", against 38.5 for MedMO-8B. RL after SFT
    added +4.5 (NIH), +0.4 (DeepLesion) and +0.4 (Bacteria).
  - Correction: Stage 2 also introduces the first grounding data, so resolution is confounded with grounding data.
    OmniMedVQA, which is on our denylist, appears only as an evaluation benchmark [verify_C3 #9].
- **[InfiMed]** Zhu et al., "InfiMed-Foundation: Pioneering Advanced Multimodal Medical Models with Compute-Efficient
  Pre-Training and Multi-Stage Fine-Tuning", arXiv 2509.22261v1 (2025-09-26). (Q)
  - Stage 3: "To ensure inter-dataset balance, we down-sample large datasets to bring all sources to a similar scale,
    avoiding domination by high-resource datasets."
  - Correction: the 4B ablation average rose from 53.4 to 56.4, but adding Stage 3 also lowered PMC-VQA by 2.2 and
    OmniMedVQA by 1.0; 59% of Stage 3 is general data; MMMU-Med and MedXpertQA barely moved [verify_C3 #10].
- **[Sabir]** Sabir et al., "Multimodal Medical Image Parsing with Task-Specific Low-Rank Adapters", arXiv 2610.19901v1
  (2026-10-14; FLARE 2026 Task 3). (C) The closest public analogue to our task mix: one Qwen3.5-9B with 4-bit LoRA for
  classification, multi-label, counting, detection, regression and reports.
  - "An output-format audit of internal adapted-model predictions found valid nested coordinate lists in all 588
    detection responses, valid integers in all counting responses, and no empty answers or leaked reasoning tags."
  - "counting MAE falls from 118.14 to 11.73 internally and from 405.60 to 213.66 publicly, where dense cell images
    remain difficult."
  - Rare groups were oversampled to "\min(6n,250)" without an ablation; one seed [verify_C3 #11].
- **[MoLoRA]** Chen et al., "Two-Stage Mixture-of-LoRA for Multi-Task Medical Vision-Language Learning", arXiv
  2609.14350v2 (2026-11-26; FLARE 2026 Task 3). (C)
  - Modality-balanced resampling moved balanced accuracy from 0.5651 | 0.8683 to "0.5656 | 0.8694", confounded with 3
    extra epochs.
  - "Autoregressive coordinate generation is sensitive to small formatting and localization errors, which can
    invalidate an otherwise plausible box under an IoU threshold." [verify_C3 #12]
- **[Safwan]** Safwan, Khan, Shaikh & Tahir, "Towards Grounded GI Endoscopy VQA via Multi-Task Learning on Small VLMs",
  arXiv 2607.27122v1 (2026-07-29; EMA4MICCAI 2026). (Q)
  - "+1.37pp for Qwen3.5 (80.35 to 81.72)" from multi-task training, with Qwen3.5 0.8B under 1-epoch QLoRA on 50k rows;
    count questions stayed flat (finding count 81.0 → 81.5; instrument count 96.5 → 96.2).
  - Correction: the multi-task recipe adds grounding and an LLM-written description task; no ablation isolates grounding;
    single runs, LLM-judged [verify_C3 #1].
- **Mixture design.**
  - [Cambrian-1] Tong et al., "Cambrian-1: A Fully Open, Vision-Centric Exploration of Multimodal LLMs", arXiv
    2406.16860v2 (2024-12-04; NeurIPS 2024). (C) Per-source caps: "a threshold between 250k and 350k work the best for
    Cambrian-10M" (Table 7 averages 53.7 / 54.3 / 54.3 / 54.2); "an excessive OCR ratio compromises general VQA and
    vision-centric performance" [verify_C3 #5].
  - [Molmo2] Clark et al., "Molmo2: Open Weights and Data for Vision-Language Models with Video Understanding and
    Grounding", arXiv 2601.10611v4 (2026-04-02). (C) "manually assign each category a sampling rate ... proportionally
    to the square root of each dataset size"; long outputs are down-weighted ("a fixed weight of 0.1 for video captions
    and 0.2 for pointing"; 4/sqrt(n) for other tasks); token weighting changed QA average by +0.8 and caption F1 by -0.5
    [verify_C3 #4].
  - [BenBaruch] Ben Baruch et al., "Cross-Prompt Inference Mitigates Rare-Class Suppression in Imbalanced VLM
    Finetuning", arXiv 2610.21470v1 (2026-10-15). (Q) "rare class recall can fall well below the model's zero-shot level
    while performance on frequent classes improves." Correction: the roughly 30:1 collapse corresponds to 1-2 training
    images per rare class (CUB at 29:1 with 1 image; Aircraft at 30:1 with 2), on 20-class subsets with full LM
    fine-tuning at LR 1e-5 [verify_C3 #6].

### C.4 Counting and grounding

- **[Gautam]** Gautam, Riegler & Halvorsen, "Point, Detect, Count: Multi-Task Medical Image Understanding with
  Instruction-Tuned Vision-Language Models", arXiv 2505.16647v1 (2025-05-22; IEEE CBMS 2025). (Q) "On the standalone
  Counting Only task, our model achieved a remarkably low MAE of 0.26 and MSE of 2.62, compared to MAE = 9.86 and MSE =
  389.04 for the public Qwen2.5-VL-7B-Instruct checkpoint." Correction: there is no single-task-trained control, the
  abstract says multi-task training "improves robustness", and the split procedure is not described [verify_C3 #2].
- **[Alghisi]** Alghisi et al., "Getting to the Point: Pointing Improves LVLMs at Counting" (v1 title "Why Pointing
  Improves LVLMs"), arXiv 2603.21746v2 (2026-05-28). (Q)
  - v2: "In general, models fine-tuned under PtC achieve higher accuracy than those trained on DC".
  - Out-of-distribution counts (10-18 objects): Qwen2.5-VL-3B direct count 31.66, point-then-count 19.52, count of its
    own coordinates 81.65 (v1 Table 1 and v2 appendix Table 13, full OOD set; v2's main Table 2 uses an 11% stratified
    subset: 30.86 / 19.44 / 80.20); its final answer matched its own points in 20.56% of cases (v2 Table 4).
  - Correction: in-distribution, point-then-count was at least as good as direct counting even at 3B; no model below 3B
    was tested [verify_C3 #3].
- **[Molmo2]** Table 9: "pointing before counting is much better than directly predicting the count (Table 9a), and that
  upsampling high-frequency points improves both counting and pointing (Table 9c)". The ablations use 4B models on
  video counting; upsampling cost -0.9 on one benchmark [verify_C3 #4].
- **[SPINventory]** Li & Gurari, "SPINventory: A Dataset for Subpart Instance Segmentation", arXiv 2612.15866v1
  (2026-12-09; NEW). (C) "simply predicting each category's most common training count without examining the image
  achieves 80.6% accuracy; models may rely on learned expectations of instance counts rather than visual evidence."
  Zero-shot count accuracy: Qwen3-VL-8B 59.7, Qwen3.5-9B 55.7, Molmo2-8B 51.6; 39.5-42.6% on items whose count differs
  from the modal count [verify_C3 #14].
- **[UAVLM]** Elhagry, Al Khatib & Swikir, "UAVLM: A Large-Scale Rule-Augmented UAV Vision-Language Dataset and
  Edge-Deployable Model Family", arXiv 2612.09508v1 (2026-12-06; NEW). (C) Templated fine-tuning gains of "+21.3 , +21.7
  , and +19.0 points" were "concentrated on the grammar-constrained [refer] and [count] turns where zero-shot output is
  most often unparseable". For the rule-enabled generator's outputs (Table VII), "counting is 97.2% valid yet 64.7%
  exact, so syntactically valid integers still miss dense inventories" [C3 notes R14; verify_C3 #13]. Remote sensing,
  not medical.
- **[Readout]** Frontera Del Valle, "What Looks Like a Capability Limit in Vision-Language Models Is a Readout Limit",
  arXiv 2609.27408v1 (2026-09-23). (C) "Under pixel coordinates the older model leads by 39 points; under a normalized
  coordinate convention the newer one leads by 54." Zero-shot, multiple-choice reading of coordinates, 200 COCO images
  [verify_C3 #8].
- **[Hi-Token]** Zhu et al., "Hi-Token: Hierarchical Coordinate Tokenization for Generative Visual Grounding", arXiv
  2608.03471v3 (2026-10-25). (Q) v1/v2 wording: "Hi-Token improves RefCOCO mIoU, P@0.5, and P@0.95 by 14.1, 14.9, and
  8.7 points over flat coordinate tokens"; v3 says "over atomic coordinate tokens". A local read-only check confirmed
  that the Qwen3.5 tokenizer isolates every digit (`\p{N}`), so plain-number pixel coordinates are already emitted digit
  by digit [verify_C3 #7].
- **[Qwen3-VL]** coordinate convention (added by the C3 verifier): "we adopt a normalized coordinate system scaled to the
  range [0, 1000]" [verify_C3, missed work].
- **Resolution** (verifier's correction to the C3 implications): train/test crop mismatch cut PixMo-Count from 85.2 to
  73.9 in the original Molmo paper (arXiv 2409.17146v2, appendix Table 12), and brief high-resolution fine-tuning
  restored it; in FLARE, raising the image budget from 768² to 2048² had mixed, confounded effects ("Runs also used
  different GPUs and micro-batch shapes") [verify_C3, implication I9; Sabir].

---------------------------------------------------------------------------------------------------------------------

## D. Evaluation

### D.1 LLM judging of open-ended answers

- **[Chandak]** Chandak, Goel, Prabhu, Hardt & Geiping, "Answer Matching Outperforms Multiple Choice for Language Model
  Evaluation", arXiv 2507.02856v1 (2025-07-03). (Q)
  - Abstract: "We find answer matching using recent models--even small ones--achieves near-perfect agreement, in the range
    of inter-annotator agreement. In contrast, both multiple choice evaluation and using LLM-as-a-judge without reference
    answers aligns poorly with human grading."
  - Correction: on MATH the π = 0.97 is against rule-based ground truth; the human-graded subsets were filtered to
    questions "specific enough to be answered without choices, and have a unique correct answer", which "reduced the
    dataset size by more than half". The result assumes an unambiguous reference, which label sets with synonyms and
    granularity levels do not guarantee [verify_D1 E1].
- **[Thakur]** Thakur, Choudhary, Ramayapally, Vaidyanathan & Hupkes, "Judging the Judges: Evaluating Alignment and
  Vulnerabilities in LLMs-as-Judges", arXiv 2406.12624v6 (2025-08-18; GEM² 2025). (Q)
  - §1 (v6): "high percent agreement can still give scores that differ 10-20 points from the human-assigned scores".
  - v6 wording: "We find that smaller models are more likely to judge positively when in doubt".
  - Table 2: GPT-4 caught 33.9% and Llama-3 70B 23.3% of under-specified answers, against 98.3% and 96.6% of
    incorrect-entity answers; from 900 annotated outputs of one exam-taker [verify_D1 E2].
- **[Khatore]** Khatore, Sridharan, Sulahian, Smith & Feng, "Gaming the Answer Matcher: Examining the Impact of Text
  Manipulation on Automated Judgment", arXiv 2601.08849v1 (2025-12-22; AAAI 2026 AIGOV workshop). (C) Verbose,
  multi-answer and conflicting responses: "these manipulations do not increase scores and often reduce them.
  Additionally, binary scoring ... is more robust to attacks than continuous scoring". Natural manipulations only; four
  matchers; text [verify_D1 E3].
- **[Dan]** Dan, Li, Zhang & Xue, "Decision Models Are Fast but Lenient Judges", arXiv 2612.12159v1 (2026-12-07; NEW).
  (Q)
  - Abstract: a decision model "rejects only 63.4% of incorrect responses, compared with 93.7% for gpt-6-luna with
    reasoning enabled ... providing a trusted reference answer substantially improves it."
  - §4: "With a trusted reference answer in the input, all four judges in Table 4 reject more than 90% wrong answers".
  - Correction: this holds when the reference is labelled "The correct (gold) answer is:"; with a plain "Reference:"
    label, balanced accuracy was 80.9-92.8. String-match parity is partly by construction. Items are short numeric or
    entity answers; synonyms and granularity were not tested [verify_D1 E4].
- **[Rao]** Rao & Callison-Burch, "Decision Models vs. LLMs as Rubric Judges: Cheaper, Faster, and Wrong in the Same
  Places", arXiv 2609.29769v3 (2026-10-13). (C) "The two kinds of judge err alike, agreeing more with one another than
  with the human-annotated judgment labels on ordinal criteria." Rubric criteria, not reference matching [verify_D1 E5].
- **[Ruler]** Xin & Chen, "When the Gain Is in the Ruler: Criteria, Sampling, and Models: Quantifying Measurement
  Sensitivity in Post-Training and Agent Evaluation", arXiv 2612.16742v1 (2026-12-10; NEW). (C)
  - Strict to loose parser on a 15-run ladder: "Median +28.25 pp, max +52.91 pp; top model 13th → 1st".
  - "On a matched 396-item subset, disagreement follows criterion (39.4%) >> sampling (13.1%) > model family (12.1%)."
  - "Model-family disagreement (11.1% across 1,963 votes) lies within the single-model resampling noise floor". No
    human anchor [verify_D1 E6].
- **[Ranario]** Ranario, Sridhar, Smith et al., "Open-weight vision-language models remain unreliable for agricultural
  image understanding across 372 datasets", arXiv 2512.15977v4 (2026-11-30). (Q)
  - "Open-ended questions lower accuracy by 12.0-27.7 points"; "fuzzy string matching scores open-ended answers
    4.7-17.4 points higher than the judge."
  - Correction: the judge (Gemma-4-31B) sees the full class list and accepts an answer only if it identifies the class
    "specifically enough to rule out every other listed class"; its error rate is unknown; it is more lenient than fuzzy
    matching on quality and maturity labels for 6 of 8 models; "individual answers are not reproducible" refers to the
    evaluated models' sampling, not to judge verdicts [verify_D1 E7].
- **[Belmadani]** Belmadani et al., "Who Judges the Judge? Evaluating LLM-as-a-Judge for French Medical open-ended QA",
  arXiv 2603.04033v1 (2026-03-04; HeaLing at EACL 2026). (C) "LLM-based judgments are strongly influenced by the model
  that generated the answer"; "Qwen-80B performs best on answers generated by Qwen-based models". One physician labelled
  the 500 answers [verify_D1 E8].
- **[MedQADE]** Philipp et al., "Evaluating Large Language Model Raters for German Open-Response Clinical Questions",
  arXiv 2607.01103v3 (2026-10-06). (Q) "Gemini 3 Flash approached the leave-one-out physician reference (kappa = 0.694 vs
  0.709). Four of five models rated their own responses more favorably than out-of-family evaluators; five of six
  intra-family comparisons were positive." Correction: kappa is on the 200-item core with overlapping CIs; same-family
  effects range +4.00 to +11.54 pp; Qwen3-4B showed -4.42 self-preference [verify_D1 E9].
- **[Ansari]** Ansari et al., "The Judge Is Not Impartial: Self-Preference in Medical LLM Evaluation", arXiv
  2611.18616v1 (submitted 2026-09-09). (C) "doubling length was associated with a 1.31-place improvement in rank and a
  0.59 increase in rubric score". Rubric and ranking judging of long answers [verify_D1 E10].
- **[ReasonOverSee]** Chen et al., "When Reasoning Overrides Seeing: Diagnosing Conflicts Between Visual Evidence and
  Reasoning Chains in Multimodal Judges", arXiv 2612.16726v1 (2026-12-10; NEW). (Q) "erroneous reasoning chains can
  mislead a VLM judge into accepting an incorrect generated answer that it correctly rejects under answer-only judging."
  Correction: the headline table uses rendered synthetic scenes; effects vary widely by judge; text-only judges untested
  [verify_D1 E11].
- **[Singh]** Singh et al., "The pitfalls of multiple-choice questions in generative AI and medical education",
  Scientific Reports 15:42096 (2025-11-26), doi 10.1038/s41598-025-26036-7. (C) "an average absolute deterioration of
  39.43% in performance on free-response questions relative to multiple-choice"; the free-response grader was GPT-4o and
  the human comparison is unpaired [verify_D1 E12].
- **[Aloe-Vision]** Guasch-Martí et al., "Aloe-Vision: Robust Vision-Language Models for Healthcare", arXiv 2606.27500v1
  (2026-06-25; MIDL 2026). (C) "Across all models, performance on MCQ is consistently higher than on open-ended tasks";
  Qwen3-VL-8B 58.79 vs 38.24 [verify_D1 E13].
- **[MORQA]** Yim et al., "MORQA: Benchmarking Evaluation Metrics for Medical Open-Ended Question Answering", arXiv
  2509.12405v1 (2025-09-15). (Q) LLM evaluators beat traditional metrics in correlation with experts. Correction: the
  multi-reference gain is not general: "In the case of DermaVQA, however, adding more than one reference did not
  consistently improve correlations" [verify_D1 E14].
- Verifier-added context:
  - [VA: GRASP] (arXiv 2610.34561v2, version of 2026-12-09, NEW version): an LLM judge of short medical-VQA answers matched two
    physicians on 168 of 179 consensus pairs (93.9%, kappa 0.87), and "Its errors concentrate on borderline differences
    in specificity and granularity" [verify_D1, missed work].
  - [VA: Pinned] (arXiv 2609.33044v2): identical inputs to the same temperature-zero cloud-served judge gave "per-item
    flip rates of roughly 5% on average and about 40% on the close-call items" (abstract, read for this document). Our
    local judge is not cloud-served, so the size of this effect for us is unknown [judg].
- Compliance note: papers about "Jev" decision models are cited for their general findings only. No such model, and no
  organizer model, is used for any evaluation or training (configs/denylist.yaml lists `ryandcunha/*`, whose comment
  includes `mmbu-jev-*`) [int].

### D.2 Thinking mode, reasoning length and truncation

- **[MEDLAYXPLAIN]** Jang et al., "MEDLAYXPLAIN: Benchmarking the Expert-Lay Gap in Medical Vision-Language Models",
  arXiv 2606.21194v1 (2026-06-19). (C)
  - "Thinking mode proves counterproductive, as Qwen3.6-35B-A3B with thinking enabled (47.7) scores 13.8 points below its
    non-thinking variant (61.5), with chain-of-thought deliberation consuming the 1,024-token budget before producing
    the patient-facing answer (Section M.1)." Decoding: "Temperature = 0.0, max tokens = 1,024, greedy".
  - Caveats: the score is a 3B distilled evaluator on lay-caption generation; the causes are qualitative; two reference
    metrics did not favour the non-thinking variant (RaTEScore 52.6 vs 50.1; SARI 29.2 vs 28.6) [verify_D2 #1].
- **[MG2-audit]** (entry in C.3). §3.2: "With greedy decoding, MedGemma 2's thinking mode collapsed ... its accuracy was
  14.0% (95% CI 9.5 to 19.0), against 83.5% for the same model and items under card sampling. In all, 172 of 200
  responses hit the 8,192-token limit, and 144 of these ended in a detectable loop. The truncated items were not
  unusually hard: MedGemma 2 answered 80.8% of them correctly under card sampling."
  - "Gemma 4's thinking mode did not collapse (78.5% greedy versus 77.5% sampled). With thinking off, greedy decoding was
    harmless".
  - Recommendation: report "the thinking setting, the token limit, the decoding settings and the error breakdown (wrong,
    unanswered, truncated, looping)".
  - Loop rule: "a truncated response was also flagged as a loop when a 100-character segment from its end recurred at
    least four times in its last 4,000 characters".
  - Caveats: the collapse is specific to the post-trained model; thinking-off greedy decoding was harmless at a 4,096
    cap, but at a 1,024 cap it truncated 37 of 200 and scored 74.0 vs 81.0 sampled [verify_D2 #2].
- **[LoopEscape]** Hong & Jang, "Beyond Loop Escape: Recurrent Horizon Truncation and the Limits of Feature Hijacking in
  LLM Weight-Space Editing", arXiv 2612.19633v1 (2026-12-12; NEW). (Q)
  - Sec. 5.4: "We therefore tested them with greedy decoding, where base loop shares are 0.458 and 0.328" (Qwen3.5-4B
    and 9B; 2.7% and 2.2% under the frozen sampling protocol with presence penalty 1.5).
  - Sec. 1: "Forcing runs that reach the token limit to answer already raises the 0.8B model's MATH-500 accuracy from
    8.6% to 55.4%".
  - Corrections: "loop share" counts generations where a 64-token window recurs a third time; the 2-3% capped figure is
    MATH-500 only, and on OlympiadBench the 4B and 9B reach the limit in 26% and 21% of runs, mostly without a detected
    loop; the 0.8B's 93.0% capped share is another group's number, and this paper's own 0.8B loop share is 90.6% under
    sampling [verify_D2 #3]. Text-only math.
- **[CouplingTax]** Nie et al., "The Coupling Tax: How Shared Token Budgets Undermine Visible Chain-of-Thought Under
  Fixed Output Limits", arXiv 2605.07686v1 (2026-05-08). (Q)
  - §3.3: "At b=1024, 9B nothink remains 94.6% [93.3, 95.7] while think@1024 is 41.8%; even at b=2048, 9B thinking
    reaches only 66.8%." §1: "At 27B on GSM8K, the tax also persists at a 4096-token cap (nothink 98.0% vs. think
    87.5%)". Greedy decoding throughout.
  - Correction: the natural-stop vs truncated contrast (99.0% vs 31.8%) is Qwen3-8B, not Qwen3.5; truncated-sample
    accuracy relies on last-number extraction, without which think@512 on GSM8K "drops to <6%" [verify_D2 #4].
- **[WaitWait]** Pipis et al., "Wait, Wait, Wait... Why Do Reasoning Models Loop?", arXiv 2512.12895v3 (2026-10-13;
  ICML 2026 spotlight). (C) "they often loop, repeating the same text at low temperatures or with greedy decoding";
  "Larger models tend to loop less, and distilled students loop significantly even when their teachers rarely do";
  "Looping at temperature 0 is then significantly higher on hard than easy problems (e.g., 51% vs. 13% for
  OpenThinker-3 1.5B)" [verify_D2 #5].
- **[Qwen3-VL]** Bai et al. (Qwen Team), "Qwen3-VL Technical Report", arXiv 2511.21631v2 (2025-11-27). (Q)
  - 30B-A3B thinking vs instruct (Table 3): ODinW-13 42.3 vs 47.5; OCRBench 839 vs 903; RefCOCO-avg 89.3 vs 89.7;
    CountBench 90.0 vs 89.8; MMStar 75.5 vs 72.1; HallusionBench 66.0 vs 61.5.
  - Corrections: no vision-specific decoding settings were found; thinking wins DocVQA, InfoVQA and ChartQA; CountBench
    favours thinking at 4B (89.4 vs 84.9) and 8B (91.5 vs 80.5) and instruct at 2B (88.4 vs 84.1); ODinW-13 favours
    instruct at every size (by 4.8-8.8 points). Thinking and instruct are separate checkpoints [verify_D2 #6].
- **[Qwen3]** Yang et al. (Qwen Team), "Qwen3 Technical Report", arXiv 2505.09388v1 (2025-05-14). (C) Answering from
  partial thinking needs the harness to "manually halt the thinking process and insert the stop-thinking instruction".
  The Qwen3-8B card: "DO NOT use greedy decoding, as it can lead to performance degradation and endless repetitions."
  [verify_D2 #7]
- **[Qwen3.6-card]** Qwen Team, Hugging Face model card "Qwen/Qwen3.6-35B-A3B", revision 345d467b (lastModified
  2026-11-07). (C) "Qwen3.6 models operate in thinking mode by default"; "We recommend using an output length of 32,768
  tokens for most queries"; "Qwen3.6 does not officially support the soft switch of Qwen3, i.e., /think and /nothink."
  [verify_D2 #8]
- **[MedThinkVQA]** Yao et al., "Medical thinking with multiple images", arXiv 2604.16506v2 (2026-05-04; ICLR 2026). (C)
  Non-thinking → thinking on five-option multi-image diagnosis: Qwen3.5-0.8B 0.3139 → 0.2097; 2B 0.3250 → 0.3000; 9B
  0.3694 → 0.4417; 27B 0.4500 → 0.5056; 35B-A3B 0.4111 → 0.4500. "small Qwen3.5 models fail to reliably translate
  additional reasoning tokens into accuracy gains." Decoding settings were not found [verify_D2 #9].
- **[ClinThink]** Hong et al., "Benchmarking the Thinking Mode of Multimodal Large Language Models in Clinical Tasks",
  arXiv 2511.03328v1 (2025-11-05). (C) "the improvement from activating the thinking mode remains marginal compared to
  the standard non-thinking mode for the majority of the tasks", with "no restrictions on the number of reasoning tokens"
  [verify_D2 #10].
- **[LookLight]** Jin et al., "Look Light, Think Heavy: What Multimodal Chain-of-Thought Reasoning Can and Cannot Do",
  ACL 2026 (Long), pp. 8567-8608, doi 10.18653/v1/2026.acl-long.387; arXiv 2606.22565v1 (2026-06-21). (C) "For
  perception tasks, CoT can lead to undesirable side effects, such as reduced performance in visual grounding and object
  counting." Average drops: grounding 4.6%, knowledge-based VQA 3.3%, counting 4.8%; prompted CoT on 2025 models
  [verify_D2 #11].
- **[MoreThought]** Tian et al., "More Thought, Less Accuracy? On the Dual Nature of Reasoning in Vision-Language
  Models", arXiv 2509.25848v3 (2026-03-29; ICLR 2026). (C) "longer reasoning length may gradually impair perceptual
  grounding"; the same section says "In the early stages, reasoning yields substantial gains across benchmarks", so it
  supports shorter reasoning, not direct answering as such [verify_D2 #12].
- **[TTS-VLM]** Sammani, Chamiti & Deligiannis, "On Test-Time Scaling for Vision-Language Models", arXiv 2606.28864v2
  (2026-07-01; ECCV 2026). (C) "Perception and hallucination benchmarks favor concise outputs, and extra test-time
  compute that enables verbosity often drives LVLMs to overthink and hallucinate" [verify_D2 #13].
- **[LookingWithoutSeeing]** Ghazanfari, Heidari Sorkhehdizaj & Wei, "Looking Without Seeing: Visual Grounding Is Frozen
  at the Prompt in Vision-Language Models", arXiv 2612.18988v2 (2026-12-14; v1 2026-12-11; NEW; AAAI 2027). (C) "Pooled
  over ten VLMs (2B to 32B), 87% of the image's accuracy gain is already secured when only the prompt can see the
  image." "Reasoning aloud neither improves accuracy (−2.9 points) nor moves the depth at which the answer locks in".
  Greedy, multiple-choice benchmarks [verify_D2 #14].
- **[QuantThink]** Fan et al., "Quantized Models That Think Too Long: A Think-Budget Remedy for Speedup Dilution", arXiv
  2612.12635v1 (2026-12-08; NEW). (C) "We show that quantization delays the thinking-to-answer transition by suppressing
  the terminator, which truncated responses confirm." W4A4 Qwen3.6-27B: 8 of 198 GPQA responses never emitted the
  terminator, against 0 of 198 in BF16 [verify_D2 #15].
- Verifier's correction for 0.8B counting: the Qwen3.5-0.8B card (HF revision 2fc06364) reports thinking +8.4 on
  CountBench, +6.4 on HallusionBench and +3.1 on SLAKE under vendor sampling, so "thinking hurts counting at 0.8B" is not
  established; the argument that holds against thinking in our harness is greedy-loop risk, and detection (ODinW) and most
  OCR lose with thinking at every size [verify_D2, implications 1 and 8].
- [VA: HybridThinking] (arXiv 2510.12680v2): "reasoning behaviors often leak into the no-think mode" (abstract, read for
  this document).

### D.3 Unseen sources and contamination

- **[Mayilvahanan]** Mayilvahanan et al., "In Search of Forgotten Domain Generalization", arXiv 2410.08258v2
  (2025-06-06; ICLR 2025). (Q) Abstract: "a significant portion of their performance is explained by in-domain examples
  ... training on web-scale data merely creates the illusion of OOD generalization." Clean rendition accuracy: 17.81%
  for LAION-Natural vs 40.78% for LAION-Mix-13M. Correction: the equal-size comparison replaces about 23% of the data,
  not "a relatively small number" [verify_D3 E1].
- **[Udandarao]** Udandarao et al., "No 'Zero-Shot' Without Exponential Data: Pretraining Concept Frequency Determines
  Multimodal Model Performance", arXiv 2404.04125v3 (2024-10-29; NeurIPS 2024). (C) "multimodal models require
  exponentially more data to achieve linear improvements in downstream 'zero-shot' performance, following a sample
  inefficient log-linear scaling trend." Web-scale pretraining, not SFT [verify_D3 E2].
- **[Med-MAT]** Cai, Chen, Wang et al., "Exploring Compositional Generalization of Multimodal LLMs for Medical Imaging",
  arXiv 2412.20070v2 (2025-05-31; ACL 2025, doi 10.18653/v1/2025.acl-long.639). (C) "Take-away 2: Generalization arises
  in medical datasets in which at least partial MAT elements pre-exist during training." Means recomputed by the
  verifier: 25 in-distribution subsets 29.64 → 79.84; 12 test-only subsets 30.50 → 45.33 (per-subset -2 to +37). The
  test-only subsets are out-of-distribution by size, and related-data volume also helped [verify_D3 E3].
- **[Med-Agentic]** Zhou, Sheng & Shen, "Med-Agentic: Distilling Agentic Medical Reasoning with Internalized
  Meta-Capabilities", arXiv 2611.28176v1 (2026-11-20). (Q) Qwen3.5-9B with disease-level SFT on 30 datasets: 60.1
  in-distribution vs 35.8 on 519 held-out items. Correction: the held-out slices probe new modality or anatomy,
  cross-disease and label shift, not same-label unseen sources; disease-level SFT still gained +27.5 over zero-shot (8.3
  → 35.8); the "memorizes disease-to-label mappings" sentence explains the gap to the authors' full method
  [verify_D3 E4].
- **[Grohl]** Gröhl, Cotrufo, Murugan, Kalloor Joseph & Meiburger, "Multimodal large language models can match human
  raters when comparing the quality of photoacoustic images", arXiv 2612.13242v1 (2026-12-08; NEW). (Q) "Fine-tuning
  fitted the training distribution and did not generalise beyond it."; in-distribution median 0.15 → 0.95; OOD median
  "barely changed (0.01 to 0.05)". The models are MedGemma 1.5 4B and Gemma 4 E4B, and the medians average the two
  models per dataset (Sec. 2.9 and results, checked in the primary text by the second audit). Correction: not a designed
  leave-dataset-out study; QLoRA on 1,165 images; a rating task scored with Kendall tau; MedGemma's Duke PAM score was
  already negative before tuning [verify_D3 E5].
- **[WILDS]** Koh et al., "WILDS: A Benchmark of in-the-Wild Distribution Shifts", arXiv 2012.07421v3 (2021-07-16; ICML
  2021). (Q) Sec. 5.3: "we use a separate OOD validation set for early stopping and hyperparameter selection"; such sets
  "generally provide a good estimate" of OOD test performance. Correction: the many-domains explanation is offered as
  one possibility, not a finding [verify_D3 E6].
- **[Miller]** Miller et al., "Accuracy on the Line: On the Strong Correlation Between Out-of-Distribution and
  In-Distribution Generalization", arXiv 2107.04649v2 (2021-10-07; ICML 2021). (Q) On Camelyon17, "the models with 95%
  ID accuracy have OOD accuracies that range from about 50% (random chance) to 95%." Correction: Camelyon is the named
  exception to a strong linear ID-OOD correlation, and the clustering effect was tested only on synthetic CIFAR-10
  [verify_D3 E7].
- **[Salaudeen]** Salaudeen, Zhang, Alhamoud, Beery & Ghassemi, "Aggregation Hides Out-of-Distribution Generalization
  Failures from Spurious Correlations", arXiv 2510.24884v1 (2025-10-28). (C) "the OODSelect uncovers subsets, sometimes
  over half of the standard OOD set, where higher ID accuracy predicts lower OOD accuracy." Population-level
  correlations, not paired checkpoint deltas [verify_D3 E8].
- **[EditableOOD]** Zhang, Tu, Liu, Deng & Fan, "How Editable Is OOD Generalization? Exploring Beyond Trained Weights",
  arXiv 2612.18094v1 (2026-12-11; NEW). (Q) "small relative weight displacements lead to both higher and lower OOD
  accuracies while ID outputs remain approximately unchanged." Correction: the displacements come from
  "target-label-guided searches" and describe outcomes on the labelled search set; nothing on untargeted averaging
  [verify_D3 E9].
- **[Vangala]** Vangala, Guda, Peddi & Vangala, "Scores That Hold, Benchmarks That Leak: Measuring Dataset Contamination
  in Public Brain-Tumor MRI Classification", arXiv 2610.00421v1 (2026-09-30). (Q) "Running a 64-bit difference hash with
  a Hamming radius of 5, a common default, flags 93% of the chest-radiograph control's test split as leaked"; "removing
  every leaked test image changes balanced accuracy by -0.009 on average". Correction: 95.5% patient sharing applies only
  to the 12.6% of test images that could be traced; only 64-bit dHash was tested [verify_D3 E10].
- **[Kirchhoff]** Kirchhoff et al., "Dataset Collections: Challenges of Large-Scale Data Aggregation in 3D Medical Image
  Datasets", arXiv 2611.10144v1 (2026-11-06). (Q) "In total, we find at least partial overlaps for 136 of the 253
  datasets." Correction: 974 of 4,000 sampled unflagged pairs (24%) were duplicates, "many of them different
  reconstructions or contrast phases of the same scan"; recall cannot be estimated [verify_D3 E11].
- **[XuWuRyu]** Xu, Wu & Ryu, "Measuring Pretraining Contamination in Public Medical Vision-Language Benchmarks", arXiv
  2606.10066v2 (2026-10-21). (Q) SigLIP near-neighbour flags on SLAKE-En were "same-modality, same-projection matches to
  different patients rather than pixel-level duplicates"; the detectors "are unreliable as standalone
  membership-inference signals on small medical-VLM cohorts". Correction: at most one of 20 flags was a pixel duplicate,
  adjudicated by the authors [verify_D3 E12].
- **[MG2-audit]** contamination side: "likelihood and completion probes detect exposure to question text but miss
  memorized answers, which the 'None of the other answers' perturbation detects" [D3 notes E13; verify_D3 E13].

### D.4 Synthesis for evaluation

- Reference-based binary matching is close to human grading when references are unambiguous [Chandak (Q); MedQADE (Q)],
  but judges differ in leniency, under-specified answers are often accepted, and family effects exist in some studies
  [Thakur (Q); Belmadani; MedQADE (Q)], though not beyond resampling noise in another [Ruler].
- Scorer and parser choices can move measured accuracy by more than the effects we decide on [Ruler; Ranario (Q)].
- Under greedy decoding with a fixed cap, loops and truncation can dominate thinking-mode scores; how much varies by
  model and by post-training (MedGemma 2 collapsed, its base Gemma 4 did not) [LoopEscape (Q); MG2-audit; CouplingTax
  (Q); WaitWait; MEDLAYXPLAIN].
- Coverage of modality, anatomy and task elements is the best-supported route to unseen-source accuracy, and fine-tuning
  gains were mostly in-distribution [Med-MAT; Grohl (Q); Med-Agentic (Q); Udandarao; Mayilvahanan (Q)]. Coverage is not
  the only lever: soups and WiSE-FT gained under distribution shift for CLIP [ModelSoups; WiSE-FT], and the authors' own
  training method on the same data raised Med-Agentic's held-out score from 35.8 (disease-level SFT) to 56.5
  [Med-Agentic (Q), D3 notes E4; verify_D3, implication 9].

---------------------------------------------------------------------------------------------------------------------

## E. Implications for our solution

### E.1 What the literature supports

1. **Non-thinking packaging for every candidate (0.8B soup, X_P, 9B).** Our MoE base lost 13.8 points with thinking
   under greedy decoding at 1,024 tokens, on lay-caption generation scored by a 3B evaluator [MEDLAYXPLAIN]; greedy
   decoding multiplies loops [LoopEscape (Q); WaitWait] and can collapse a post-trained model [MG2-audit]; a cap shared
   with the answer cuts thinking accuracy [CouplingTax (Q)]; detection loses with thinking at every Qwen3-VL size
   [Qwen3-VL (Q)]; perception favours concise outputs [TTS-VLM;
   LookingWithoutSeeing; LookLight]. The supporting argument is loop and cap risk in our harness, not "thinking never
   helps" [verify_D2, implication 1].
2. **Gate/up-only training at LR 1e-5 with a small batch for Track 2.** Gate/up-only tuning learns almost as much as full
   tuning with far less held-out forgetting [Zhu-LMM]; lower LR and batch retain more [Joshi]; forgetting comes from
   over-optimization [Li-MLLM], though Li's "small LR" is 1e-6 [verify_C2 #8]. This matches our internal v9.2 comparison
   (proxy +3.27, MSV-ID -1.58 against full SFT) [int].
3. **Pruning, not merging, with REAP-type saliency, for X_P.** Merging trails pruning on generation from 25% to 75%
   removal: on coding, merged models (HC-SMoE, M-SMoE) "produce mean decreases in accuracy >5% at 25% compression and
   >20% at 50% compression" [REAP; B1 notes]; M-SMoE scored 1.33 against REAP's 76.07 on MATH-500 at 75% [OptEP (Q)];
   and REAP was significantly better in 16 of 20 comparisons [PruneDontMerge]; expert-merging variants reduced
   deviation by at most 1% [NoSilverBullets]. On Qwen models REAP degrades far less than frequency-type criteria at 75%
   [OptEP (Q); Jha-code], although OptEP's own reconstruction-optimized selection beat REAP there (88.40 vs 76.07)
   [OptEP (Q)]. The Qwen3.5/3.6 router renormalizes
   top-k weights, which REAP's current saliency assumes [REAP; verify_B1 #6].
4. **Biomedical in-domain calibration from our own training data.** At 75% on our base, adding general data to
   calibration lowered biomedical utility under the EASY-EP criterion, within about one SD [Yamaguchi]; generic C4
   calibration collapses coding [REAP].
5. **A heal that trains expert weights plus the shared expert and router.** Router-only repair does not restore lost
   function [RouterKD; PostCompAdj]; published heals on our base train the routers plus either LoRA adapters on
   attention, the linear-attention projections and the existing shared expert [Jha-code] or a newly added shared expert
   and the norms, with the original shared expert frozen [SlimWise (Q)]; recovery grows with trainable scope
   [PostCompAdj]. Neither published heal on our base edits the kept routed experts, which ours does
   [verify_B1 #2-#3; int].
6. **Keeping the 0.8B full-SFT soup.** Uniform soups of seed-varied runs from one initialization usually match or beat
   their best member [SMS (Q); PostTrainArith; Canvas]. In [ModelSoups], whose runs differ in hyperparameters, the
   uniform soup fell below the best member in-distribution (79.97 vs 80.38) while gaining under distribution shift, and
   the greedy soup "can be no worse than the best individual model on the held-out validation set". Data-order-only
   splits into separate basins were rare in [Juneja] (1 of 48). Our 0.8B soups passed their bars in v9.4, and the
   four-run F1 soup adopted on 2026-12-21 beat its runs' mean by 2.44 points and its best run by 1.24 [int].
7. **One exact dataset-native label string, no hedges or lists.** Hedges, padding and conflicting answers do not raise
   binary-matching scores [Khatore]; lenient acceptance of coarser, under-specified answers [Thakur (Q)] would be gaming
   to rely on [judg]. [Dan (Q)]'s finding that judges given a gold-labelled reference reject over 90% of wrong answers
   concerns wrong short answers, not hedges, so it does not bear on this item [verify_D1, implication 7].
8. **Selecting on the unseen-source proxy and reporting per source.** An OOD validation set distinct from the test
   "generally provide[s] a good estimate" [WILDS (Q)], though WILDS's caution about few domains applies to our 7-source
   proxy [verify_D3, implication 8]; pooled OOD sets hide inverse subsets [Salaudeen]; effects on unseen sources can
   differ in sign by source (after tuning, MedGemma's agreement rose from 0.00 to 0.44 on PAM3 and fell from -0.27 to
   -0.53 on Duke PAM) [Grohl (Q)]; and label-guided weight searches moved OOD accuracy in both directions while ID
   outputs stayed approximately unchanged [EditableOOD (Q)].
9. **The decontamination design (near-exact hashing with calibrated thresholds; embedding stage off).** A 64-bit
   difference hash at Hamming radius 5 flagged 93% of a clean chest-radiograph control as leaked [Vangala (Q)], which
   argues for calibrated thresholds; longer hashes were not tested, so the paper does not confirm our design [verify_D3
   E10]; embedding near-neighbours flag different patients [XuWuRyu (Q)]; hashes miss other reconstructions and phases,
   so any dedup is a lower bound [Kirchhoff (Q)].
10. **Trained pixel [x, y, w, h] boxes and direct-number count answers, as output formats.** After SFT, every audited
    detection and counting answer was a valid coordinate list or integer [Sabir], and templated fine-tuning gains
    concentrated on the grammar-constrained refer and count turns whose zero-shot output was most often unparseable
    [UAVLM]. Qwen3-VL uses a normalized [0, 1000] coordinate system and reads pixel coordinates poorly zero-shot
    [Qwen3-VL; Readout]; no source covers Qwen3.5's default convention [verify_C3, implication I8]; the Qwen3.5
    tokenizer already splits digits [Hi-Token (Q)]; point-then-count hurt the smallest tested model out of distribution
    [Alghisi (Q)]. Templated count rows cut count error sharply against the untuned
    public checkpoint [Gautam (Q)], and counting error fell after task adaptation [Sabir]. Whether more count rows raise
    counting further is a separate question (E.2 item 11).
11. **The MoE route in principle.** World knowledge scales with total parameters in MoEs trained from scratch [Parrots],
    so a small-active MoE holds more knowledge per active parameter; pruning 72% of routed experts removes much of that
    total capacity, which is why X_P must earn its place on the gate [judg]. Whether pruning removes the knowledge our
    labels need is untested; with in-domain calibration, REAP kept 96.7% of generation utility at 75% on our base
    [Yamaguchi; verify_B2, implication 7].

### E.2 What the literature contradicts or qualifies

1. **"The literature says not to soup the heal."** It does not. Seed-varied retrains of one pruned network average well
   up to 98% unstructured sparsity [SMS (Q)]; seed lineages average to gains [PostTrainArith]; seed soups of a VLM land
   near the best seed [Canvas]; no MoE seed-soup study exists [B.8, "Not found"]. Any case against a heal soup rests on
   G1 and on the pinned X6 structure [int; verify_C2, implication 1; verify_D3, implication 1].
2. **"Low cosine predicts soup failure."** Contradicted: cosine correlates 0.12 with merge damage [Linearize], cosine-0.03
   updates average well [PostTrainArith], the interpolation advantage grows with the angle between fine-tunes
   [ModelSoups], and our 0.8B and 9B runs share an MLP cosine yet diverge in outcome [int; MonoSoup (Q)].
3. **Router auxiliary loss 0.001 in run 1 and heal 42 [int].** Re-applied LBL at 1e-3 trails soft anchoring and, in one
   adaptation grid, costs 1.7 points against zero [RouterPriorBias (Q); MoE-PEFT (Q)]; against no auxiliary loss the
   evidence is mixed [RouterPriorBias (Q)]. Not actionable before 2026-12-28 without retraining [judg].
4. **Heal scope.** Our heal trains the kept experts' and the shared expert's gate/up projections and the router (6.13B
   of the 11.94B parameters the trainer counts, about 51%) and freezes attention, all down projections and norms [int:
   MoE addendum §2.3; train/trainable_args.sh on moe-route]. Recovery
   grows from router-only to full-parameter adjustment, and the gain from full adjustment suggests the damage reaches
   dense and shared components [PostCompAdj], so our scope leaves out parts of the most effective published scope. The
   two published heals on our base train far fewer parameters (0.42% and 0.86%) but include parts that ours freezes or
   lacks (the norms and a newly added shared expert [SlimWise (Q)]; LoRA on attention and the linear-attention
   projections [Jha-code]), and both recovered part of the gap. No study tests a gate/up-only heal (not found).
5. **The per-modality guard, if it reserves slots for image-heavy experts.** Vision-exclusive experts were dispensable in
   Qwen3-VL [Lit-Up]; vision-side importance is used as a pruning signal and text-side importance as a preservation
   signal [MAEP]; pooled scores dilute the smaller token population, which in a VLM is text and answer tokens [verify_B1,
   implication 5; VA: M2-Merge]. A guard that protects answer-token experts has more support than one that protects
   image-heavy experts [judg].
6. **Expected X_P strength on unseen sources and fine-grained labels.** Out-of-calibration inputs and classification
   degrade first under pruning [Yamaguchi], where "classification" means biomedical MCQA and NLP tasks and the
   general-domain shift is far larger than a move to unseen biomedical image sources [verify_B2 E5]; MedMCQA fell 13.2
   points (MedQA 3.4) at only 37.5% removal with generic calibration [RouterKD]; prune sets differ across calibration
   domains [HOPE]. The proxy purpose bar (X3, +2.0 T against R) is therefore a hard test for X_P [judg].
7. **"Thinking hurts counting at 0.8B."** Not established: the 0.8B card reports +8.4 CountBench with thinking under
   vendor sampling, and Qwen3-VL thinking wins CountBench at 4B and 8B [verify_D2; Qwen3-VL (Q)]. The non-thinking choice
   stands on loop risk [E.1 item 1].
8. **Reading Track 2's thinking-on base.** The Dec-4 review estimated that a non-thinking measurement would raise
   T_base from 0.1335 to about 0.18-0.19 [Dec-4 review, "Track 2 question"], which assumes that the items the stock 9B
   truncated are answerable [judg]. The evidence on that assumption is mixed: in [MG2-audit], 172 of 200 greedy
   thinking-mode responses hit the token limit (144 of them in a detectable loop), and the model answered 80.8% of the
   truncated items correctly under card sampling; loops concentrate on harder problems [WaitWait]; and harder problems
   have longer chains that are truncated more [CouplingTax (Q)]. Keep both readings of T_base [judg].
9. **Weight operations as a route to unseen-source accuracy.** Coverage is the better-supported lever [Med-MAT;
   Udandarao; Mayilvahanan (Q)], and fine-tuning gains were mostly in-distribution [Grohl (Q); Med-Agentic (Q)]. Weight
   operations are not ruled out: a uniform soup scored 51.45 against 47.83 for the best single model on CLIP's
   distribution-shift sets [ModelSoups], and WiSE-FT improves accuracy under distribution shift [WiSE-FT]
   [verify_D3, implication 9]. But those gains came from full CLIP fine-tunes, the soup's from hyperparameter-diverse
   runs; no study shows such a gain for seed soups or heals of generative medical VLMs (not found); and G1 showed no
   significant proxy gain [int].
10. **Norm restoration and Model Stock for gate/up soups.** Model Stock shrinks toward the base even more (0.46 of a
    run's change for two seeds) [ModelStock]; SLERP evidence is for RL policies [WARP]; extrapolation adds at most 2.5
    points on mature runs [PostTrainArith]; calibrated per-layer restoration helps in multi-task merges [DisTaC (Q),
    citing MAGIC]. None is tested for seed soups of partial SFT updates (not found).
11. **More templated count rows as a route to better counting.** Our C1 extension (1,507 counting rows replaced by
    about 13,000 from approved entries) moved the counting slice M1 by +0.58 points (CI -4.03 to +5.48), short of its
    +5 bar [int; A13]. The verified counting gains compare a fine-tuned model with the untuned public checkpoint
    [Gautam (Q)] or report error after task adaptation [Sabir]; none of the verified entries measures the effect of
    adding count rows to a mix that already contains them. Dense cell images stayed hard after SFT [Sabir]; predicting
    each category's modal training count reached 80.6% on one benchmark [SPINventory]; the evidence for upsampling
    medium and high counts comes from 4B point-then-count video models [Molmo2; verify_C3, implication I1]. The null
    C1 result is therefore not in conflict with the literature [judg].

### E.3 Cheap changes before 2026-12-28

These respect the approved plan: no new data, no change to pinned gate text, no re-run of decided gates, and no dev read
beyond the gates [int].

| # | Change | Why (entries) | Cost | Owner, constraint |
|---|---|---|---|---|
| 1 | **Keep X_P = heal 42 alone: do not train heal seed 2.** | The literature cannot certify or rule out a heal soup [SMS (Q); PostTrainArith; Canvas; Juneja]; no MoE seed-soup study exists (not found); G1, in the same recipe family, lost 6.42 points against its runs' mean [int]; under the pinned rules a soup that fails X6 drops X_P with no fallback and no retry [int]. This is a risk and cost judgment, as three verifiers note [verify_B2 §2.1; verify_C2, impl. 1; verify_D3, impl. 1]. | Saves about a day on GPUs 3-6 [int] | User (proposal pending since 2026-12-20 21:00); X's ingredients are final at K3, Tue 2026-12-22 12:00 [int] |
| 2 | If heal seed 2 is trained anyway: build the soup in FP32 from deltas against the pruned start; compare stored BF16 deltas with the nominal delta on a few tensors; log per-tensor cosine and relative update norms as description only; evaluate once through X6. | FP32 merge then BF16 storage still beat both parents [PostTrainArith]; [Canvas] averaged in fp32; cosine does not predict [Linearize; MonoSoup (Q)]; a midpoint evaluation is the real test [verify_D3, impl. 1]. X6 compares with the runs' mean (−1.0 allowed), a weaker rule than the literature's greedy rule (soup at least as good as the best member) [ModelSoups; int]. | CPU minutes plus the scoring X6 already needs | Pinned X6 decides; no alternative merges (Model Stock, SLERP, single-router hybrids), since X_P is defined as the plain soup [int; ModelStock; WARP; HARC (Q); DiLoCo-MoE] |
| 3 | **Confirm heal 42's export kept its update.** Check that the export check covers a byte-level comparison with the pruned start: trained tensors changed by plausible relative norms, frozen tensors byte-identical, and the LR-1e-5 update not rounded away in BF16. | One study twice scored an unhealed model by mistake, once through "a precision path that rounded small updates away at merge time" [Jha-code]. An export_verify.json exists [int]; its coverage was not checked here. | CPU minutes | Engineering check; no gate change |
| 4 | **Read X_P's scored slices with the pruning signature in mind (report only).** Break X_P minus R down by task type, modality and seen vs unseen source; list item churn; count repetition loops and over-length replies in stored outputs. | Pruning damage concentrates outside the calibration distribution and on classification [Yamaguchi]; means can hide churn ("only 78.0% of its categories equal the base model's") [PruneDontMerge]; pruning raises loop rates in long generation [Jha-retry]; compression can delay terminators [QuantThink]. X5 already requires zero truncation [int]. | CPU on stored predictions | Report-only |
| 5 | **Two rulers for close comparisons (report only).** For the X decision and any comparison within about two points, report strict native-string match alone and strict plus local judge, the share resolved by strict match, the judge acceptance rate on the rest, and chance-corrected agreement; re-run missing judge verdicts on both arms. | Criterion choice dominates disagreement [Ruler]; scorer choice moves accuracy 4.7-17.4 points [Ranario (Q)]; percent agreement hides 10-20-point score gaps [Thakur (Q)]; verdicts of cloud-served temperature-0 judges flip on re-runs [VA: Pinned]. | Minutes of CPU and local-judge time | Report-only; the local judge is in X's base family [int], and family effects are mixed [MedQADE (Q); Belmadani; Ruler]; never an organizer model |
| 6 | **Audit outputs on MSV (never dev).** Count hedged or multi-label final answers, rationale-answer conflicts and reasoning text leaking into non-thinking replies; target zero. | Hedges and conflicts lower binary-matching scores [Khatore]; reasoning text sways VLM judges [ReasonOverSee (Q)]; reasoning leaks into no-think mode [VA: HybridThinking]. | Minutes | Report-only |
| 7 | **Add a modal-count baseline to the counting slice M1.** Per source, the most common training count (training labels only). | A prior-only baseline reached 80.6% on a counting benchmark [SPINventory]. After C1's null result on M1 [int], the baseline shows how much of M1 a count prior alone can answer [judg]. | Minutes | Report-only, alongside X4 [int] |
| 8 | **Track 2 base reading.** Keep both T_base readings; on our own sets only, split the stock 9B's truncated replies into loops and long chains with the audit's loop rule, and report wrong / unanswered / truncated / looping. | [MG2-audit] recommends this breakdown and defines the loop rule; loop-driven and budget-driven truncation imply different readings [LoopEscape (Q); CouplingTax (Q); WaitWait]. | Under one CPU hour | Reading stored dev-run outputs needs a compliance check first [verify_D2, implication 5] |
| 9 | **No new data; record the dataset findings.** Note the verified sources, licence status, evaluation-only sets and overlap checks (MILK10k vs ISIC; Cholec80-Boxes vs Cholec80 holdouts; OCT5k vs Kermany) in the technical report and the post-challenge plan. | [A1-A13] | Writing only | An unseen-source reserve is the user's decision [A13] |
| 10 | Optional, for the record: hash MSV-ID CT and MRI items against sibling datasets' training images and recompute G1's loss on the near-duplicate and clean parts. | Public 3D collections overlap widely [Kirchhoff (Q)]; dedup barely moved scores in [Vangala (Q)], so a null result is likely. | About one CPU hour | Own training and validation data only; low priority |

### E.4 After the deadline only (not before 2026-12-28)

- Auxiliary load-balancing coefficient 0, or at most 1e-4, in any MoE training; router LR at one tenth [MoE-PEFT (Q);
  RouterPriorBias (Q); SlimWise].
- Heals with distillation from the unpruned fine-tuned model [SlimQwen; SlimWise; OPD], on-policy calibration and a
  traffic guard [Jha-code, single runs], adapt-before-prune regularization [LORE (Q)], and reconstruction-based expert
  updates [OptEP (Q)].
- Wider heal scope, including attention, norms and the down projections, since full-parameter adjustment recovered the
  most [PostCompAdj; verify_B2, implication 5].
- Coverage of new modality, anatomy and task cells from the verified datasets, after ledger review [Med-MAT; A1-A12].

---------------------------------------------------------------------------------------------------------------------

## Bibliography

Entries used as evidence (C or Q). URLs are the arXiv abstract pages unless a DOI is given.

**B. MoE pruning and recovery**
- [REAP] Mike Lasby, Ivan Lazarevich, Nish Sinnadurai, Sean Lie, Yani Ioannou, Vithursan Thangarasa. "REAP the Experts:
  Why Pruning Prevails for One-Shot MoE compression." arXiv 2510.13999v3 (v1 2025-10-15; v3 2026-05-13). ICLR 2026.
  https://arxiv.org/abs/2510.13999
- [SlimWise] Park, Jeun, Oh, Shin, Park, Rhu. "SlimWise: Decoupling Expert Pruning Across Prefill and Decode for Efficient
  MoE Serving." arXiv 2609.34117v1 (2026-09-28). https://arxiv.org/abs/2609.34117
- [Jha-code] Anik Jha. "Half the Experts, All the Code: One-Shot Domain Pruning of Mixture-of-Experts LLMs for Coding."
  arXiv 2607.16721v1 (2026-07-18). https://arxiv.org/abs/2607.16721
- [Yamaguchi] Yamaguchi, Palucha, Bijar, Villavicencio, Aletras. "On the Utility and Factual Reliability of Pruned
  Mixture-of-Experts Models in the Biomedical Domain." arXiv 2607.01444v1 (2026-07-01). https://arxiv.org/abs/2607.01444
- [MAEP] Donggeun Kim. "Modality-Aware Expert Pruning for MoE-Based Multimodal Large Language Models." arXiv
  2611.05927v1 (2026-11-04). NeurIPS 2026. https://arxiv.org/abs/2611.05927
- [Lit-Up] Ge, Li, Geng, Qiu. "Lit Up but Not Needed: Scoped Lesions Show Where Multimodal Mixture-of-Experts Depend on
  Their Experts." arXiv 2611.31576v1 (2026-11-23). https://arxiv.org/abs/2611.31576
- [HOPE] Tseng, Kaul, Zancato, Xia, Soatto. "Higher-order pruning of experts in mixture-of-experts language models."
  arXiv 2609.18916v3 (v1 2026-09-16; v3 2026-09-29). https://arxiv.org/abs/2609.18916
- [OptEP] Markovic-Voronov et al. "Reconstruction-Optimized Expert Pruning for Mixture-of-Experts Language Models." arXiv
  2610.27123v1 (2026-10-19). https://arxiv.org/abs/2610.27123
- [Jha-retry] Anik Jha. "Reasoning Again with a Quarter of the Experts: Retry First, Then Train." arXiv 2611.20419v2
  (v1 2026-11-16; v2 2026-11-27). https://arxiv.org/abs/2611.20419
- [RouterKD] Hyeon, Do. "Is Retraining-Free Enough? The Necessity of Router Calibration for Efficient MoE Compression."
  arXiv 2603.02217v1 (2026-02-10). https://arxiv.org/abs/2603.02217
- [HARC] Huang, Shi, Quan, Wang, Zhang, Wang. "When Model Merging Breaks Routing: Training-Free Calibration for MoE."
  arXiv 2606.03391v1 (2026-06-02). ICML 2026, PMLR 306 (per the paper). https://arxiv.org/abs/2606.03391
- [PruneDontMerge] Rasymas, Kvedaras. "Prune, Don't Merge: Expert Compression of Mixture-of-Experts LLMs on
  Multilingual Production Tasks." arXiv 2611.12240v1 (2026-11-09); journal version Information 17(12), published
  2026-12-07 (NEW). https://arxiv.org/abs/2611.12240 ; https://doi.org/10.3390/info17121260
- [ScoreExperts] Liu, Zhang, Ma, Chen, Yuan. "How to Score Experts for One-Shot MoE Expert Pruning: A Systematic
  Formulation and Selection Principle." arXiv 2606.15716v2 (v1 2026-06-14; v2 2026-10-30). EMNLP 2026 Findings.
  https://arxiv.org/abs/2606.15716
- [NoSilverBullets] Chen, Frieder. "No Silver Bullets for Top-Ranked ARC-AGI-2 & 3 Agents." arXiv 2612.07885v2 (v1
  2026-12-04; v2 2026-12-09, NEW version). https://arxiv.org/abs/2612.07885
- [SlimQwen] Tang et al. (Qwen team). "SlimQwen: Exploring the Pruning and Distillation in Large MoE Model Pre-training."
  arXiv 2605.08738v2 (2026-05-18). https://arxiv.org/abs/2605.08738
- [PostCompAdj] Hyeon, Do. "Beyond Retraining-Free MoE Compression: A Cost-Normalized Study of Post-Compression
  Adjustment." arXiv 2609.06076v2 (v1 2026-09-05; v2 2026-09-29). EMNLP 2026 Main. https://arxiv.org/abs/2609.06076
- [Martin] Martin, Bandarkar, Peng. "Extracting Small Translation Specialists from LLMs by Aggressively Pruning Experts."
  arXiv 2605.28042v2 (v1 2026-05-27; v2 2026-08-31). EMNLP 2026 Main. https://arxiv.org/abs/2605.28042
- [RouterPriorBias] Lee, Kim, Han, Yun, Choi, Yoo. "Router Prior Bias: Preserving Base Routing Structure in MoE
  Post-Training." arXiv 2609.08115v1 (2026-09-08). Findings of ACL: EMNLP 2026, pp. 50281-50301.
  https://arxiv.org/abs/2609.08115 ; https://doi.org/10.18653/2026.findings-emnlp.2339
- [MoE-PEFT] Li, Ye, He, Ye, Yang, Chen. "An Empirical Study of Parameter-Efficient Fine-Tuning for Mixture-of-Experts
  LLMs." arXiv 2610.26370v1 (2026-10-19). https://arxiv.org/abs/2610.26370
- [LORE] Tan, Wang, Bai, Gong, Li, Jin, Du, Li. "LORE: Learning to Omit Redundant Experts." arXiv 2612.15200v2 (v1
  2026-12-09; v2 2026-12-10; NEW). https://arxiv.org/abs/2612.15200
- [Parrots] Jelassi, Mohri, Brandfonbrener, Gu, Vyas, Anand, Alvarez-Melis, Li, Kakade, Malach. "Mixture of Parrots:
  Experts improve memorization more than reasoning." arXiv 2410.19034v2 (v1 2024-10-24; v2 2025-03-01). ICLR 2025.
  https://arxiv.org/abs/2410.19034
- [DiLoCo-MoE] Xin. "Distributed MoE Pretraining with DiLoCo: Routing Stability Under Infrequent Synchronization." arXiv
  2612.01273v1 (2026-12-01). https://arxiv.org/abs/2612.01273
- [ESFT] Wang, Chen, Dai, Xu, Li, Wu. "Let the Expert Stick to His Last: Expert-Specialized Fine-Tuning for Sparse
  Architectural Large Language Models." arXiv 2407.01906v2 (2024-07-05). EMNLP 2024, pp. 784-801.
  https://doi.org/10.18653/v1/2024.emnlp-main.46

**C. Post-training**
- [ModelSoups] Wortsman, Ilharco, Gadre, Roelofs, Gontijo-Lopes, Morcos, Namkoong, Farhadi, Carmon, Kornblith, Schmidt.
  "Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time."
  arXiv 2203.05482v3 (2022-07-01). ICML 2022. https://arxiv.org/abs/2203.05482
- [Juneja] Juneja, Bansal, Cho, Sedoc, Saphra. "Linear Connectivity Reveals Generalization Strategies." arXiv
  2205.12411v5 (2023-01-23). ICLR 2023. https://arxiv.org/abs/2205.12411
- [Qin] Qin, Qian, Yi, Chen, Lin, Han, Liu, Sun, Zhou. "Exploring Mode Connectivity for Pre-trained Language Models."
  arXiv 2210.14102v1 (2022-10-25). EMNLP 2022. https://arxiv.org/abs/2210.14102
- [DiWA] Ramé, Kirchmeyer, Rahier, Rakotomamonjy, Gallinari, Cord. "Diverse Weight Averaging for Out-of-Distribution
  Generalization." arXiv 2205.09739v2 (2023-01-27). NeurIPS 2022. https://arxiv.org/abs/2205.09739
- [WARM] Ramé, Vieillard, Hussenot, Dadashi, Cideron, Bachem, Ferret. "WARM: On the Benefits of Weight Averaged Reward
  Models." arXiv 2401.12187v1 (2024-01-22). ICML 2024. https://arxiv.org/abs/2401.12187
- [WARP] Ramé, Ferret, Vieillard, Dadashi, Hussenot, Cedoz, Sessa, Girgin, Douillard, Bachem. "WARP: On the Benefits of
  Weight Averaged Rewarded Policies." arXiv 2406.16768v1 (2024-06-24). https://arxiv.org/abs/2406.16768
- [ModelStock] Jang, Yun, Han. "Model Stock: All we need is just a few fine-tuned models." arXiv 2403.19522v2 (v1
  2024-03-28; v2 2025-08-01). ECCV 2024. https://arxiv.org/abs/2403.19522
- [SMS] Zimmer, Spiegel, Pokutta. "Sparse Model Soups: A Recipe for Improved Pruning via Model Averaging." arXiv
  2306.16788v3 (v1 2023-06-29; v3 2024-03-23). ICLR 2024. https://arxiv.org/abs/2306.16788
- [PostTrainArith] Zhou, Li. "The Arithmetic of LLM Post-Training: Merging and Distillation on a Moving Recipient." arXiv
  2612.17722v1 (2026-12-10; NEW). https://arxiv.org/abs/2612.17722
- [Linearize] Hidekel, Raviv. "Watch Where You Linearize: Predicting and Correcting Model-Merging Interference." arXiv
  2611.25000v1 (2026-11-18). https://arxiv.org/abs/2611.25000
- [DisTaC] Yoshida, Naraki, Horie, Shimizu, Mitliagkas, Naganuma. "DisTaC: Conditioning Task Vectors via Distillation for
  Robust Model Merging." arXiv 2508.01148v3 (2026-03-02). ICLR 2026. https://arxiv.org/abs/2508.01148
- [OptMerge] Wei, Cheng, Jin, Yang, Shen, Hou, Du, Yuan, Cao, Tao. "OptMerge: Unifying Multimodal LLM Capabilities and
  Modalities via Model Merging." arXiv 2505.19892v3 (2026-03-03). ICLR 2026. https://arxiv.org/abs/2505.19892
- [LAWA] Sanyal, Neerkaje, Kumar, Kaddour, Sanghavi. "Early Weight Averaging meets High Learning Rates for LLM
  Pre-training." arXiv 2306.03241v2 (2023-12-11). NeurIPS 2023 WANT workshop. https://arxiv.org/abs/2306.03241
- [Canvas] Xia, Cheng, Bao, Liu. "The Canvas Reads the Tail: Diagnosing and Fixing Stopping in Masked-Diffusion VLMs for
  Table-to-LaTeX." arXiv 2612.08794v1 (2026-12-05; NEW). https://arxiv.org/abs/2612.08794
- [Horoi] Horoi, Wolf, Belilovsky, Dziugaite. "From Memorization to Parameter Interference: How Overtraining Experts
  Harms Model Merging" (v1 title: "Less is More: Undertraining Experts Improves Model Upcycling"). arXiv 2506.14126v2 (v1
  2025-06-17; v2 2026-06-16). ICML 2026, PMLR 306. https://arxiv.org/abs/2506.14126
- [MonoSoup] Abdollahpoorrostam, Dimitriadis, Hazimeh, Frossard. "Model soups need only one ingredient." arXiv 2602.09689
  (v1 2026-02-10; v2 2026-06-18). ICML 2026, PMLR 306. https://arxiv.org/abs/2602.09689
- [Zhu-LMM] Zhu, Gong, Xiao, Liu, Hoiem. "How to Teach Large Multimodal Models New Skills." arXiv 2510.08564v3 (v1
  2025-10-09; v3 2026-10-22). ECCV 2026 Spotlight. https://arxiv.org/abs/2510.08564
- [Li-MLLM] Li, Zhang, Wang, Lyu, Yeung-Levy. "Fine-tuning MLLMs Without Forgetting Is Easier Than You Think." arXiv
  2603.14493v1 (2026-03-15). https://arxiv.org/abs/2603.14493
- [Joshi] Joshi, Srebro, Malach. "Tune for Retention, Not Just Gain: SFT Forgets Far Less than You Think." arXiv
  2611.34579v1 (2026-11-25). https://arxiv.org/abs/2611.34579
- [Biderman] Biderman et al. "LoRA Learns Less and Forgets Less." arXiv 2405.09673v2 (2024-09-20). TMLR 08/2024.
  https://arxiv.org/abs/2405.09673
- [Illusion] Zeng et al. "The Illusion of Expertise: Narrow Finetuning Induces Persistent Domain Priors in
  Vision-Language Models." arXiv 2611.39855v1 (2026-11-29). EMNLP 2026 main, pp. 37926-37947.
  https://doi.org/10.18653/2026.emnlp-main.1668
- [OPD] Adhikari, Strub, Hosking. "Recovery, Transfer and Forgetting with On-Policy Distillation." arXiv 2612.13544v2 (v1
  2026-12-08; v2 2026-12-10; NEW). https://arxiv.org/abs/2612.13544
- [Dowser] Hwang, Son, Kim. "Model-Dowser: Data-Free Importance Probing to Mitigate Catastrophic Forgetting in Multimodal
  Large Language Models." arXiv 2602.04509v7 (v1 2026-02-04; v7 2026-06-01). ICML 2026. https://arxiv.org/abs/2602.04509
- [WiSE-FT] Wortsman et al. "Robust fine-tuning of zero-shot models." arXiv 2109.01903v3 (2022-06-21). CVPR 2022.
  https://arxiv.org/abs/2109.01903
- [MG2-audit] Seda Bayat Toksöz, Gültekin Işık. "How robust are MedGemma 2's medical gains? An independent,
  contamination-aware audit against its own base model." arXiv 2612.12130v1 (2026-12-07; NEW).
  https://arxiv.org/abs/2612.12130
- [MedMO] Ankan Deria, Komal Kumar, Adinath Madhavrao Dukre, Eran Segal, Salman Khan, Imran Razzak. "MedMO: Grounding and
  Understanding Multimodal Large Language Model for Medical Images." arXiv 2602.06965v2 (v1 2026-02-06; v2 2026-03-11).
  CVPR 2026. https://arxiv.org/abs/2602.06965
- [InfiMed] Guanghao Zhu, Zhitian Hou, Zeyu Liu, Zhijie Sang, Congkai Xie, Hongxia Yang. "InfiMed-Foundation: Pioneering
  Advanced Multimodal Medical Models with Compute-Efficient Pre-Training and Multi-Stage Fine-Tuning." arXiv 2509.22261v1
  (2025-09-26). https://arxiv.org/abs/2509.22261
- [Sabir] Taha Sabir, Alberto Montero Molina, Thinh Quang Ly, Veronika Dmitrenko, Mohammad Yaqub, Tausifa Jan Saleem.
  "Multimodal Medical Image Parsing with Task-Specific Low-Rank Adapters." arXiv 2610.19901v1 (2026-10-14).
  https://arxiv.org/abs/2610.19901
- [MoLoRA] Zhanghao Chen, Yuanyuan Li, Zhenyu Lu, Shuo Gao, Guangquan Zhou, Yikun Zhang. "Two-Stage Mixture-of-LoRA for
  Multi-Task Medical Vision-Language Learning." arXiv 2609.14350v2 (v1 2026-09-13; v2 2026-11-26).
  https://arxiv.org/abs/2609.14350
- [Safwan] Itbaan Safwan, Ramail Khan, Muhammad Annas Shaikh, Muhammad Atif Tahir. "Towards Grounded GI Endoscopy VQA via
  Multi-Task Learning on Small VLMs." arXiv 2607.27122v1 (2026-07-29). EMA4MICCAI 2026. https://arxiv.org/abs/2607.27122
- [Cambrian-1] Tong et al. "Cambrian-1: A Fully Open, Vision-Centric Exploration of Multimodal LLMs." arXiv 2406.16860v2
  (v1 2024-06-24; v2 2024-12-04). NeurIPS 2024. https://arxiv.org/abs/2406.16860
- [Molmo2] Christopher Clark, Jieyu Zhang, Zixian Ma, Jae Sung Park, Mohammadreza Salehi, Rohun Tripathi, Sangho Lee,
  Zhongzheng Ren, et al. (21 authors). "Molmo2: Open Weights and Data for Vision-Language Models with Video Understanding
  and Grounding." arXiv 2601.10611v4 (v1 2026-01-15; v4 2026-04-02). https://arxiv.org/abs/2601.10611
- [BenBaruch] Ben Baruch et al. "Cross-Prompt Inference Mitigates Rare-Class Suppression in Imbalanced VLM Finetuning."
  arXiv 2610.21470v1 (2026-10-15). https://arxiv.org/abs/2610.21470
- [Gautam] Sushant Gautam, Michael A. Riegler, Pål Halvorsen. "Point, Detect, Count: Multi-Task Medical Image
  Understanding with Instruction-Tuned Vision-Language Models." arXiv 2505.16647v1 (2025-05-22). IEEE CBMS 2025,
  doi 10.1109/CBMS65348.2025.00090. https://arxiv.org/abs/2505.16647
- [Alghisi] Alghisi et al. "Getting to the Point: Pointing Improves LVLMs at Counting" (v1: "Why Pointing Improves
  LVLMs"). arXiv 2603.21746v2 (v1 2026-03-23; v2 2026-05-28). https://arxiv.org/abs/2603.21746
- [SPINventory] Zhuoheng Li, Danna Gurari. "SPINventory: A Dataset for Subpart Instance Segmentation." arXiv 2612.15866v1
  (2026-12-09; NEW). https://arxiv.org/abs/2612.15866
- [UAVLM] Ahmed Elhagry, Salwa K. Al Khatib, Abdalla Swikir. "UAVLM: A Large-Scale Rule-Augmented UAV Vision-Language
  Dataset and Edge-Deployable Model Family." arXiv 2612.09508v1 (2026-12-06; NEW). https://arxiv.org/abs/2612.09508
- [Readout] Alfredo F. Frontera Del Valle. "What Looks Like a Capability Limit in Vision-Language Models Is a Readout
  Limit." arXiv 2609.27408v1 (2026-09-23). https://arxiv.org/abs/2609.27408
- [Hi-Token] Xiuyuan Zhu, Ke Lu, Kun Dong, Siwen Jiao, Hao Wu, Zijin Du, Shun Mao, Dongming Zhang, Jian Xue. "Hi-Token:
  Hierarchical Coordinate Tokenization for Generative Visual Grounding." arXiv 2608.03471v3 (v1 2026-08-04; v3
  2026-10-25). https://arxiv.org/abs/2608.03471

**D. Evaluation**
- [Chandak] Chandak, Goel, Prabhu, Hardt, Geiping. "Answer Matching Outperforms Multiple Choice for Language Model
  Evaluation." arXiv 2507.02856v1 (2025-07-03). https://arxiv.org/abs/2507.02856
- [Thakur] Thakur, Choudhary, Ramayapally, Vaidyanathan, Hupkes. "Judging the Judges: Evaluating Alignment and
  Vulnerabilities in LLMs-as-Judges." arXiv 2406.12624v6 (v1 2024-06-18; v6 2025-08-18). GEM² 2025, pp. 404-430.
  https://arxiv.org/abs/2406.12624
- [Khatore] Khatore, Sridharan, Sulahian, Smith, Feng. "Gaming the Answer Matcher: Examining the Impact of Text
  Manipulation on Automated Judgment." arXiv 2601.08849v1 (2025-12-22). AAAI 2026 AIGOV workshop.
  https://arxiv.org/abs/2601.08849
- [Dan] Soham Dan, Yuan (Christy) Li, Daniel Yue Zhang, Yuan (Emily) Xue. "Decision Models Are Fast but Lenient Judges."
  arXiv 2612.12159v1 (2026-12-07; NEW). https://arxiv.org/abs/2612.12159
- [Rao] Rao, Callison-Burch. "Decision Models vs. LLMs as Rubric Judges: Cheaper, Faster, and Wrong in the Same Places."
  arXiv 2609.29769v3 (v1 2026-09-24; v3 2026-10-13). https://arxiv.org/abs/2609.29769
- [Ruler] Xin, Chen. "When the Gain Is in the Ruler: Criteria, Sampling, and Models: Quantifying Measurement Sensitivity
  in Post-Training and Agent Evaluation." arXiv 2612.16742v1 (2026-12-10; NEW). https://arxiv.org/abs/2612.16742
- [Ranario] Ranario, Sridhar, Smith et al. "Open-weight vision-language models remain unreliable for agricultural image
  understanding across 372 datasets." arXiv 2512.15977v4 (v1 2025-12-17; v4 2026-11-30).
  https://arxiv.org/abs/2512.15977
- [Belmadani] Belmadani, El Khettari, Constant dit Beaufils, Dufour, Favre. "Who Judges the Judge? Evaluating
  LLM-as-a-Judge for French Medical open-ended QA." arXiv 2603.04033v1 (2026-03-04). HeaLing workshop at EACL 2026, pp.
  142-157. https://arxiv.org/abs/2603.04033
- [MedQADE] Philipp, Fassbender, Fister, Langer et al. "Evaluating Large Language Model Raters for German Open-Response
  Clinical Questions: A Physician-Annotated Benchmark Study of Agreement, Evaluator Bias, and Abstention." arXiv
  2607.01103v3 (v1 2026-07-01; v3 2026-10-06). https://arxiv.org/abs/2607.01103
- [Ansari] Ansari, Natarajan, Yip et al. "The Judge Is Not Impartial: Self-Preference in Medical LLM Evaluation." arXiv
  2611.18616v1 (submitted 2026-09-09). https://arxiv.org/abs/2611.18616
- [ReasonOverSee] Chen, Yao, Xue et al. "When Reasoning Overrides Seeing: Diagnosing Conflicts Between Visual Evidence
  and Reasoning Chains in Multimodal Judges." arXiv 2612.16726v1 (2026-12-10; NEW). https://arxiv.org/abs/2612.16726
- [Singh] Singh, Alyakin, Alber, ..., Oermann. "The pitfalls of multiple-choice questions in generative AI and medical
  education." Scientific Reports 15:42096 (2025-11-26). https://doi.org/10.1038/s41598-025-26036-7
- [Aloe-Vision] Guasch-Martí, Lopez-Cuena, Suárez-Fernández, Bayarri-Planas et al. "Aloe-Vision: Robust Vision-Language
  Models for Healthcare." arXiv 2606.27500v1 (2026-06-25). MIDL 2026, PMLR 315:2404-2426. https://arxiv.org/abs/2606.27500
- [MORQA] Yim, Ben Abacha, Yu, Doerning, Xia, Yetisgen. "MORQA: Benchmarking Evaluation Metrics for Medical Open-Ended
  Question Answering." arXiv 2509.12405v1 (2025-09-15). https://arxiv.org/abs/2509.12405
- [MEDLAYXPLAIN] Han Jang, Junhyeok Lee, ..., Kyu Sung Choi. "MEDLAYXPLAIN: Benchmarking the Expert-Lay Gap in Medical
  Vision-Language Models." arXiv 2606.21194v1 (2026-06-19). https://arxiv.org/abs/2606.21194
- [LoopEscape] Seungki Hong, Taekwang Jang. "Beyond Loop Escape: Recurrent Horizon Truncation and the Limits of Feature
  Hijacking in LLM Weight-Space Editing." arXiv 2612.19633v1 (2026-12-12; NEW). https://arxiv.org/abs/2612.19633
- [CouplingTax] Wenhua Nie, Junlin Liu, ..., Jyh-Shing Roger Jang. "The Coupling Tax: How Shared Token Budgets Undermine
  Visible Chain-of-Thought Under Fixed Output Limits." arXiv 2605.07686v1 (2026-05-08). https://arxiv.org/abs/2605.07686
- [WaitWait] Pipis, Garg, Kontonis, Shrivastava, Krishnamurthy, Papailiopoulos. "Wait, Wait, Wait... Why Do Reasoning
  Models Loop?" arXiv 2512.12895v3 (v1 2025-12-15; v3 2026-10-13). ICML 2026 spotlight. https://arxiv.org/abs/2512.12895
- [Qwen3-VL] Qwen Team (Shuai Bai et al.). "Qwen3-VL Technical Report." arXiv 2511.21631v2 (2025-11-27).
  https://arxiv.org/abs/2511.21631
- [Qwen3] Qwen Team (An Yang et al.). "Qwen3 Technical Report." arXiv 2505.09388v1 (2025-05-14).
  https://arxiv.org/abs/2505.09388
- [Qwen3.6-card] Qwen Team. Model card "Qwen/Qwen3.6-35B-A3B", Hugging Face revision 345d467b (lastModified 2026-11-07).
  https://huggingface.co/Qwen/Qwen3.6-35B-A3B
- [MedThinkVQA] Zonghai Yao, Benlu Wang, ..., Hong Yu. "Medical thinking with multiple images." arXiv 2604.16506v2
  (2026-05-04). ICLR 2026. https://arxiv.org/abs/2604.16506
- [ClinThink] Jindong Hong, Tianjie Chen, ..., Jiankai Sun. "Benchmarking the Thinking Mode of Multimodal Large Language
  Models in Clinical Tasks." arXiv 2511.03328v1 (2025-11-05). https://arxiv.org/abs/2511.03328
- [LookLight] Zhuoran Jin, Kejian Zhu, Hongbang Yuan, Yupu Hao, Pengfei Cao, Yubo Chen, Kang Liu, Jun Zhao. "Look Light,
  Think Heavy: What Multimodal Chain-of-Thought Reasoning Can and Cannot Do." ACL 2026 (Long Papers), pp. 8567-8608;
  arXiv 2606.22565v1 (2026-06-21). https://doi.org/10.18653/v1/2026.acl-long.387
- [MoreThought] Xinyu Tian, Shu Zou, ..., Jing Zhang. "More Thought, Less Accuracy? On the Dual Nature of Reasoning in
  Vision-Language Models." arXiv 2509.25848v3 (2026-03-29). ICLR 2026. https://arxiv.org/abs/2509.25848
- [TTS-VLM] Fawaz Sammani, Tzoulio Chamiti, Nikos Deligiannis. "On Test-Time Scaling for Vision-Language Models." arXiv
  2606.28864v2 (2026-07-01). ECCV 2026. https://arxiv.org/abs/2606.28864
- [LookingWithoutSeeing] Mahyar Ghazanfari, Milad Heidari Sorkhehdizaj, Peng Wei. "Looking Without Seeing: Visual
  Grounding Is Frozen at the Prompt in Vision-Language Models." arXiv 2612.18988v2 (v1 2026-12-11; v2 2026-12-14; NEW).
  AAAI 2027. https://arxiv.org/abs/2612.18988
- [QuantThink] Wenwu Fan, Yizhe Yang, Sihao Wang, Juan Chen, Chengguang Zou, Liangsheng Zhu. "Quantized Models That Think
  Too Long: A Think-Budget Remedy for Speedup Dilution." arXiv 2612.12635v1 (2026-12-08; NEW).
  https://arxiv.org/abs/2612.12635
- [Mayilvahanan] Mayilvahanan, Zimmermann, Wiedemer, Rusak, Juhos, Bethge, Brendel. "In Search of Forgotten Domain
  Generalization." arXiv 2410.08258v2 (v1 2024-10-10; v2 2025-06-06). ICLR 2025. https://arxiv.org/abs/2410.08258
- [Udandarao] Udandarao, Prabhu, Ghosh, Sharma, Torr, Bibi, Albanie, Bethge. "No 'Zero-Shot' Without Exponential Data:
  Pretraining Concept Frequency Determines Multimodal Model Performance." arXiv 2404.04125v3 (2024-10-29). NeurIPS 2024.
  https://arxiv.org/abs/2404.04125
- [Med-MAT] Cai, Chen, Wang et al. "Exploring Compositional Generalization of Multimodal LLMs for Medical Imaging." arXiv
  2412.20070v2 (v1 2024-12-28; v2 2025-05-31). ACL 2025. https://doi.org/10.18653/v1/2025.acl-long.639
- [Med-Agentic] Zhou, Sheng, Shen. "Med-Agentic: Distilling Agentic Medical Reasoning with Internalized
  Meta-Capabilities." arXiv 2611.28176v1 (2026-11-20). https://arxiv.org/abs/2611.28176
- [Grohl] Gröhl, Cotrufo, Murugan, Kalloor Joseph, Meiburger. "Multimodal large language models can match human raters
  when comparing the quality of photoacoustic images." arXiv 2612.13242v1 (2026-12-08; NEW).
  https://arxiv.org/abs/2612.13242
- [WILDS] Koh, Sagawa, Marklund et al. "WILDS: A Benchmark of in-the-Wild Distribution Shifts." arXiv 2012.07421v3 (v1
  2020-12-14; v3 2021-07-16). ICML 2021. https://arxiv.org/abs/2012.07421
- [Miller] Miller, Taori, Raghunathan, Sagawa, Koh, Shankar, Liang, Carmon, Schmidt. "Accuracy on the Line: On the Strong
  Correlation Between Out-of-Distribution and In-Distribution Generalization." arXiv 2107.04649v2 (2021-10-07). ICML 2021.
  https://arxiv.org/abs/2107.04649
- [Salaudeen] Salaudeen, Zhang, Alhamoud, Beery, Ghassemi. "Aggregation Hides Out-of-Distribution Generalization Failures
  from Spurious Correlations." arXiv 2510.24884v1 (2025-10-28). https://arxiv.org/abs/2510.24884
- [EditableOOD] Zhang, Tu, Liu, Deng, Fan. "How Editable Is OOD Generalization? Exploring Beyond Trained Weights." arXiv
  2612.18094v1 (2026-12-11; NEW). https://arxiv.org/abs/2612.18094
- [Vangala] Vangala, Guda, Peddi, Vangala. "Scores That Hold, Benchmarks That Leak: Measuring Dataset Contamination in
  Public Brain-Tumor MRI Classification." arXiv 2610.00421v1 (2026-09-30). https://arxiv.org/abs/2610.00421
- [Kirchhoff] Kirchhoff, Roy, Stegmeier et al. "Dataset Collections: Challenges of Large-Scale Data Aggregation in 3D
  Medical Image Datasets." arXiv 2611.10144v1 (2026-11-06). https://arxiv.org/abs/2611.10144
- [XuWuRyu] Xu, Wu, Ryu. "Measuring Pretraining Contamination in Public Medical Vision-Language Benchmarks" (v1 PDF title
  "A Controlled Audit of Pretraining Contamination in Public Medical Vision-Language Benchmarks"). arXiv 2606.10066v2 (v1
  2026-06-08; v2 2026-10-21). https://arxiv.org/abs/2606.10066

**A. Datasets** (records as read by the dataset run on 2026-12-20)
- [A1] CellFMCount: Zenodo record v1.0.0 (2025-09-09), https://doi.org/10.5281/zenodo.17088532 ; paper: Abdurahman Ali
  Mohammed, Catherine Fonder, Ying Wei, Wallapak Tavanapong, Donald S Sakaguchi, Qi Li, Surya K. Mallapragada,
  "CellFMCount: A Fluorescence Microscopy Dataset, Benchmark, and Methods for Cell Counting", arXiv 2511.19351v1
  (2025-11-24), IEEE ICDM 2025, doi 10.1109/ICDM65498.2025.00069.
- [A2] IHC sets: CISH https://doi.org/10.18710/DIGQGQ (2025-01-21); ADEL https://zenodo.org/records/15872690
  (2025-07-13); HER2-IHC-40x https://zenodo.org/records/15179608 (2025-04-09); IGNITE
  https://doi.org/10.5281/zenodo.15674785 (2025-06-20) and https://zenodo.org/records/17735903 (2025-11-27); HER2match
  https://zenodo.org/records/15797050 (2025-07-09); PRECISE https://doi.org/10.5281/zenodo.20721779 (2026-06-16); listed
  in Sepia's Appendix A.2 (see A11).
- [A3] Patherea: Dejan Štepec, Maja Jerše, Snežana Đokić, Jera Jeruc, Nina Zidar, Danijel Skočaj, "Patherea: Cell
  Detection and Classification for the 2020s", arXiv 2412.16425v2 (2025-07-16); Medical Image Analysis 108:103868,
  https://doi.org/10.1016/j.media.2025.103868 ; https://huggingface.co/datasets/ds2268/patherea (last modified
  2025-06-14).
- [A4-A5] Cholec80-Boxes: Zenodo record (2024-09-02), https://zenodo.org/records/13170928 ; data paper, Data (MDPI)
  10(1):7 (2025-01-08), https://www.mdpi.com/2306-5729/10/1/7 (authors not recorded in the notes).
- [A6] FAR-POLYP-SEG: Zenodo record (v1 2026-05-19), https://zenodo.org/records/20284781 ; Lalinia et al., J Imaging
  Inform Med (epub 2026-09-15), https://doi.org/10.1007/s10278-026-02268-5 ; https://github.com/FAR-POLYP-SEG/Codes
- [A7] MILK10k: https://challenge.isic-archive.com/data/ ; dataset doi 10.34970/648456 and benchmark doi 10.34970/262082;
  Tschandl et al., J Invest Dermatol 2026;146(2):357-364.e7, https://doi.org/10.1016/j.jid.2025.06.1594
- [A8] FM-ULTRASOUND: Jieyun Bai, Wenli Zeng, Yitong Tang et al. (over 100 authors), "Foundation Model Challenge for
  Ultrasound Image Analysis", arXiv 2612.08724v1 (2026-12-05; NEW). https://arxiv.org/abs/2612.08724
- [A9] OCT5k: figshare v4 (2024-11-07), https://doi.org/10.5522/04/22128671.v4 ; Sci Data 12:267 (2025-02-14),
  https://doi.org/10.1038/s41597-024-04259-z
- [A10] CLARUS-700: figshare v1 (2026-10-01), https://doi.org/10.6084/m9.figshare.32712513.v1 ; Sci Data (2026-11-21),
  https://doi.org/10.1038/s41597-026-08875-9
- [A11] Sepia: Alexandre Filiot, Oskar Thaeter, Valentin Gaury et al. (13 authors), "Sepia: A Public Framework for
  Evaluating Pathology Foundation Models on Immunohistochemistry", arXiv 2612.16520v1 (2026-12-10; NEW).
  https://arxiv.org/abs/2612.16520
- [A12] TUM-HER2-TwoScans: https://huggingface.co/datasets/SchuefflerLab/TUM-HER2-TwoScans (created 2026-12-08; modified
  2026-12-16; NEW).
- [A13] Local checks: docs/overhaul_plan_2026-12-19.md, docs/compliance.md §5, docs/license_ledger.csv,
  data_engine/registry/candidates.csv (as read by the dataset run).

**Verifier-added leads cited as context [VA]**
- [VA: RoutingDrift] Yuanyi Wang, Yanggan Gu, Su Lu, Guanghao Zhu, Pengkai Wang, Yifan Yang, Congkai Xie, Zhaoyi Yan,
  Jianmin Wu, Hongxia Yang. "Routing Drift Alone Does Not Diagnose Failure in Merged MoE LLMs." arXiv 2609.32821v1
  (2026-09-26). https://arxiv.org/abs/2609.32821
- [VA: M2-Merge] Lin Li, Jiajun Yu, Yan Wang. "M²-Merge: Modality-Compatible Expert Merging for Multimodal
  Mixture-of-Experts Models." arXiv 2612.21671v1 (2026-12-14; NEW). https://arxiv.org/abs/2612.21671
- [VA: PW-Pruning] Junjie Cao, Fengping Tian, Wenjie Zhou et al. "PW-Pruning: Phase-Aware Expert Selection for
  Speech-Centric Omni-Modal Models." arXiv 2610.26891v1 (2026-10-15). https://arxiv.org/abs/2610.26891
- [VA: OverDispersed] Berkcan Kapusuzoglu, Connor Pryor, Sangwoo Cho et al. "When Load-Balancing Goes Too Far: Expert
  Pruning in Over-Dispersed Mixture-of-Experts Models." arXiv 2609.04453v1 (2026-09-03). https://arxiv.org/abs/2609.04453
- [VA: LayingOff] Chinmayee Raman, Haolin Yang, Reza Rawassizadeh. "Laying Off Experts: Domain-Conditioned Pruning of
  Mixture-of-Experts Models." arXiv 2612.01722v1 (2026-12-01). https://arxiv.org/abs/2612.01722
- [VA: WhatWeKeep] Ezza Ali, Sehrish Bibi, Momina Moetesum, Faisal Shafait. "What We Keep of What We Forget: Replacement
  Operators and Routing Semantics in Training-Free MoE Expert Pruning." arXiv 2610.41366v1 (2026-10-30).
  https://arxiv.org/abs/2610.41366
- [VA: FAPFT] Peng Ye, Yongqi Huang, Chongjun Tu, Minglei Li, Tao Chen, Tong He, Wanli Ouyang. "Partial Fine-Tuning: A
  Successor to Full Fine-Tuning for Vision Transformers." arXiv 2312.15681v1 (2023-12-25). https://arxiv.org/abs/2312.15681
- [VA: Kozodoi] Nikita Kozodoi, Zainab Afolabi, Jack Butler. "Are we Merging the Right Models? Impact of Expert Training
  Duration on Model Merging for LLMs." arXiv 2607.11997v2 (2026-07-15). ICML 2026 workshop.
  https://arxiv.org/abs/2607.11997
- [VA: FissionFusion] Santosh Sanjeev, Nuren Zhaksylyk, Ibrahim Almakky, Anees Ur Rehman Hashmi, Mohammad Areeb Qazi,
  Mohammad Yaqub. "FissionFusion: Fast Geometric Generation and Hierarchical Souping for Medical Image Analysis." arXiv
  2403.13341v2 (2024-06-03). https://arxiv.org/abs/2403.13341
- [VA: RealWorldSoups] Gaurav Iyer, Evan Shelhamer, David Rolnick. "Model Soups for the Real World: Merging Specialists
  Across Data Partitions." arXiv 2612.08664v1 (2026-12-05; NEW). https://arxiv.org/abs/2612.08664
- [VA: PMA] Yunshui Li, Yiyuan Ma, Shen Yan et al. "Model Merging in Pre-training of Large Language Models." arXiv
  2505.12082v3 (2025-05-22). https://arxiv.org/abs/2505.12082
- [VA: GRASP] Wanqi Dong, Wanyue Dong, Jingze Ge, Mehul Motani. "GRASP: Group-Adaptive Hybrid RL-SFT Post-Training for
  Medical VQA without Reasoning Annotations." arXiv 2610.34561v2 (v1 2026-10-25; v2 2026-12-09, NEW version).
  https://arxiv.org/abs/2610.34561
- [VA: Pinned] Krishna Chytanya Ayyagari. "Pinned and Still Unstable: Within-Judge Verdict Variance and the Noise Floor of
  LLM-as-Judge Leaderboards." arXiv 2609.33044v2 (2026-09-30). https://arxiv.org/abs/2609.33044
- [VA: HybridThinking] Shouren Wang, Wang Yang, Xianxuan Long et al. "Demystifying Hybrid Thinking: Can LLMs Truly Switch
  Between Think and No-Think?" arXiv 2510.12680v2 (2026-10-04). https://arxiv.org/abs/2510.12680
- Also cited through verifier corrections: the Qwen3.5-0.8B model card (Hugging Face revision 2fc06364, 2026-03-02),
  https://huggingface.co/Qwen/Qwen3.5-0.8B ; the original Molmo and PixMo paper (Deitke, Clark et al., "Molmo and
  PixMo: Open Weights and Open Data for State-of-the-Art Vision-Language Models"), arXiv 2409.17146v2 (v1 2024-09-25;
  v2 2024-12-05; appendix Table 12), https://arxiv.org/abs/2409.17146 ; MAGIC (Yayuan Li et al., "MAGIC: Achieving
  Superior Model Merging via Magnitude Calibration"), arXiv 2512.19320v1 (2025-12-22), https://arxiv.org/abs/2512.19320 .

---------------------------------------------------------------------------------------------------------------------

## Appendix A. Entries and claims not used, with reasons

No B-D entry was refuted or marked unverifiable by a verifier. The items below were either refuted in the dataset run or
received no verdict (no verifier checked them), so they are not used as evidence.

**A.1 Refuted or failed claims in the dataset run** [A: "Refuted"]
| Claim | Vote | Reason not used |
|---|---|---|
| FAR-POLYP-SEG is framed as a benchmark dataset | 0-3 | Refuted |
| OCT5k licence and access details (direct CC0 download; Rasti site status) | 1-2 | Failed verification |
| CLARUS-700 has no declared licence | 0-3 | Refuted (DataCite lists CC0 1.0; figshare field null) |
| Project Imaging-X catalogue coverage (1,000+ datasets, 2000-2025) | 1-2 | Failed verification |
| Project Imaging-X per-modality 2D counts | 0-3 | Refuted |
| Patherea Hugging Face card details (licence tags, gating, file list) | 0-3 | Refuted; re-read the card before any ledger row |
| Patherea per-class counts and scanner details | 0-3 | Refuted |

**A.2 Researcher entries without a verifier verdict**
| Topic | Item | Reason not used |
|---|---|---|
| B1 | REAM, arXiv 2604.04356 (calibration mix trade-off at 25%) | No verdict |
| B1 | Salim et al., arXiv 2610.15578 (robust calibration set, gpt-oss-20b) | No verdict |
| B1 | Merging primaries: MC-SMoE 2310.01334, HC-SMoE 2410.08589, Sub-MoE 2506.23266, DERN 2509.10377 | No verdict; head-to-head conclusions taken from verified entries (B.5) |
| B1 | EAN (2504.05586), GEAR² (2611.20616), FN-Prune (2611.31747), PRIME (2610.13982), "English Calibration Erodes Lithuanian" (2611.07654) | No verdict; mostly abstract only |
| B1 | MC# (IEEE TPAMI 2026, doi 10.1109/TPAMI.2026.3664873) | No verdict; quantization, out of scope |
| B1 | Ali et al. 2610.41366, Raman et al. 2612.01722 | No verdict as entries; quoted only as [VA] context because a verifier listed them |
| B2 | Understanding MoE beyond expert boundaries 2611.13975; Thérien et al. 2503.05029; DES-MoE 2509.16882; NSFT 2609.25655; "Myth of Expert Specialization" 2604.09780 | No verdict |
| B2 | Ludziejewski et al. 2502.05172 | No verdict; the verifier called it a weak citation (scaling law, not knowledge per active parameter) |
| B2 | "Seen but not used": MoE-Pruner 2410.12013, MoNE 2507.00390, ReCal 2610.11332, LMC of MoE 2509.11348, MoE-LPR 2408.11396 | Not read |
| C1 | Altair-Nidhogg 2611.27550; Model Zoo of ViTs 2504.10231; KnOTS 2410.19735; Project Greenhouse 2610.11922; Disentangling LMC 2312.09832; Demystifying Mergeability 2601.22285; Maron et al. 2022 (PubMed) | No verdict |
| C2 | LiNeS 2410.17146; Thinking Leakage 2609.28682; "What Predicts Forgetting in LoRA" 2612.02912; CNS-CLIP (Neurosurgery 2025); thyroid-ultrasound YOLOv8 study (2026) | No verdict |
| C3 | R6 "Data Organization Matters in Multimodal Instruction Tuning", arXiv 2603.27744 | No verdict (one author, LoRA, single runs) |
| C3 | Skimmed: 2610.27756, 2607.09544, 2612.16722, 2612.13047, SmolVLM 2504.05299; not read: 2606.28551, 2606.19053, 2604.01310, 2607.15661, 2605.27365, 2512.17495 | No verdict |
| C3 | 2611.11359 (NuJEV), 2611.20992 (MedJev) | Linked to a denylisted group; cite-only and not used |
| D1 | Lee et al. 2601.07506; Zhang et al. 2609.12002; Soumik 2604.23178; Yagubyan 2606.13685; McLaughlin et al. 2604.09841; Delaunay 2611.12521; position-bias papers (2602.23603 and others) | No verdict |
| D1 | Already in earlier notes: Ging et al. 2402.07270; Ye et al. 2607.10240; PEDANTS 2402.11161 | Not re-verified in this pass |
| D2 | When to Think and When to Look 2511.15613; Seeing is Not Necessary 2612.06700; 2611.08485; PsyPhys-Bench 2612.13820; 2610.25768; TON 2505.16854; FAST-GRPO 2504.18458; 2604.14568 (search snippet only); Horiuchi et al. (Jpn J Radiol 2026); 2612.12195 | No verdict |
| D3 | Liu & He 2403.08632; de Jong et al. 2501.18055; Tran & Huynh 2612.16298; Spiesberger et al. 2602.12413; Zaveri 2611.29846; Abhishek et al. (Sci Data 2025); MedProb 2609.04336; 2609.32876; CrossMed 2511.11034 | No verdict |

## Appendix B. Verifier-added leads not used as evidence

These were found by verifiers during their missed-work searches. Existence was checked; most were read only at abstract
level. They are listed for follow-up, not as evidence.

| Topic | Lead | Verifier's description |
|---|---|---|
| B | Sparse Model Soups 2306.16788 | Became a full entry (C.1) |
| B | MAESTRO 2607.08601v2 | Attention-only LoRA recovery; without it, average retention fell from 98.9% to 78.5% (GPT-OSS-20B at 25% compression) |
| B | Micro-batch vs global-batch load-balancing loss, 2501.11873 (ACL 2025) | A micro-batch LBL at small batch is close to sequence-level balancing, which suppresses specialization |
| B | Super Experts 2507.23279v3 (ICLR 2026) | Abstract: pruning "just three out of 6,144 causes Qwen3-30B-A3B to generate repetitive and uninformative outputs"; the distribution of such experts is "model-specific, data-agnostic, and remains unaffected by post-training processes" |
| B | DPMA 2611.27759v1 | Abstract: "At 75% expert reduction, it outperforms the strongest baseline on every model, with gains of up to 6.7 percentage points" (multiple-choice benchmarks, frozen weights) |
| B | ExpertLens 2610.02123; TB-Coverage 2607.01710; EASY-EP primary 2504.06792; Lucas et al. 2509.12464; MoEXBench 2608.21693 | Listed without detail |
| B | Haj Ahmed & Bandarkar, "Do Mixture-of-Experts Transformers Repair Routing Errors?", 2612.12529v1 (NEW, 2026-12-08) | Listed by verify_B1, verify_B2 and verify_D3: misroutes are not repaired; the shared expert cuts misroute damage to the output by 26-61%; late layers are the riskiest (abstract checked by the second audit) |
| C | Neyshabur et al. 2008.11687; Frankle et al. 1912.05671; Lubana et al. 2211.08422 | Linear mode connectivity background |
| C | Attention-only FT merging 2407.07089 (ICLR 2025); WSM 2507.17634v2; Trajectory Soup 2609.37169v1; Llama 3 2407.21783v3 | Merging and checkpoint averaging |
| C | Lin et al. 2309.06256 (EMNLP 2024); Dang et al. 2504.10478; Han et al. 2610.09835; Minitron 2407.14679; Zheng et al. 2501.13453 | WiSE-style averaging and distillation after pruning |
| C | Qwen3-VL report 2511.21631v2; Molmo 2409.17146v2; MM1.5 2409.20566v1; QwenVLConnector 2609.23139v2; HuluOPD 2611.32021 | Coordinates, counting, mixture ablations; MM1.5 found refer-and-ground data causes "slight regression in all other capability categories" |
| D | Gershon et al. 2610.28826; Buckley et al. 2609.12822 (v3 2026-12-10, NEW version); Alvarez-Arenas et al. (medRxiv doi 10.64898/2026.06.15.26355670); Krumdick et al. 2503.05061; SURE-VQA 2411.19688; CompassVerifier 2508.03686; xVerify 2504.10481; One Token to Fool 2507.08794; Med-CMR 2512.00818; Wu et al. 2503.20641 | Judge validation and robustness; Wu et al.: merging different models can shorten responses by up to 55% |
| D | Qwen3.5-9B card; Perception-R1 2504.07954; CLS-RL 2503.16188; Med-R1 2503.13939 (evaluates on OmniMedVQA; cite only); 2504.09858; Broken Chains 2602.14444; 2505.23941; To CoT or not to CoT 2409.12183; s1 2501.19393 | Thinking and reasoning RL |
| D | M³-DETECT 2612.28670 (NEW, 2026-12-17); 2312.07273; SSCD 2202.10261; Adding Error Bars to Evals 2411.00640; LP-FT 2202.10054; 2501.17161; MedVLM-R1 2502.19634; Zech 2018; DeGrave 2021; 2507.07102; 2209.00613 | Contamination audits, evaluation statistics, shortcut learning |

---------------------------------------------------------------------------------------------------------------------

## Audit log (second audit, 2026-12-21, from 09:32 CET)

Inputs: this draft as saved at 09:30, the eight verify_*.md files, scratchpad/newdata/deep_research_A.md, the arXiv
API, and primary texts. Only this file was edited (plus the auditor's own notes file).

**Checks that passed without a change**
- §0.1 verdict counts match all eight verifier files. No entry is refuted or unverifiable, every (C)/(Q) label matches
  its verifier, and no sentence relies on a refuted claim (those appear only in Appendix A). §A matches F1-F13 and the
  refuted list of deep_research_A.md.
- All 120 cited arXiv ids exist. Every cited version is the latest, and dates, first authors and venues match. There
  were no wrong ids; the two wrong titles and the two missing dates are fixed below.
- Every quote in C.1-C.4 whose source has a cached full text was found verbatim. Quotes from uncached B and D sources
  rest on the verifier files.
- Primary text was read for seven papers: 2612.19633, 2607.16721, 2609.34117, 2406.12624v6, 2612.13242, 2612.08664 and
  2610.00421. Abstracts were read for nine: 2611.31576, 2607.11997, 2505.12082, 2403.13341, 2609.33044, 2510.12680,
  2611.27759, 2507.23279 and 2612.12529. The draft's numbers and quotes from these match, except the items below.
- The [int] statements match progress.md (20:54, 21:00, 00:40 and 09:30 entries; l.3203), the MoE addendum (l.181,
  l.216, §2.3, X3/X5/X6, standing rules), the approved plan (l.590, l.214), the Dec-4 review, run_official.py and
  train/trainable_args.sh (moe-route). The exceptions are items 3 and 16.

**Changes**
1. Header: the first audit's time was given as "about 09:45", but the file was saved at 09:30. Corrected, with a pointer
   to this log.
2. §0.2: the metadata bullet now covers the first draft only. The 19-quote check is reported as the first pass's own
   claim. A bullet for this audit's checks was added.
3. §0.3: the heal trains the shared expert's gate/up, not the whole shared expert: 6,129,582,080 of 11,939,550,576
   parameters, with the down projections, attention and norms frozen. The run 1 aux-loss citation (addendum l.181) is
   now separate from the heal's (l.216).
4. §1 item 2: the paper does not say "until a byte-level tensor diff was added". Replaced with its account: the error
   happened twice, once through a "precision path", and the paper calls a diff plus a frozen-parameter check "a
   required gate".
5. §1 item 3: "REAP-type saliency holds" changed to "degrades far less than frequency-type criteria". Added the full
   model's 96.40 and OptEP's own selection at 88.40 against REAP's 76.07.
6. §1 item 6: the "later work" on route changes is a verifier-added lead, so it now cites [VA: RoutingDrift].
7. §1 item 9: "gains stay in-distribution" changed to "mostly". Med-MAT is restated in the paper's terms ("at least
   part of" the elements). EditableOOD is qualified as label-guided searches with ID outputs approximately unchanged.
8. §1.1, exact-label row: Dan's >90% rejection concerns wrong short answers, not hedges or synonyms [verify_D1, impl.
   2 and 7].
9. §A, row A3: notes that the Hugging Face card claim was refuted 0-3, so the card must be re-read before any ledger row.
10. §B.1 SlimWise: the new shared expert's down projection starts at zero; the expert is not "zero-initialized". The
    original shared expert is frozen. The label is now "(Q in verify_B1; C in verify_B2)", and the "+ Distill.†" row is
    explained (primary text).
11. §B.2 HOPE: the 50.15 and 38.10 MMLU figures are REAP's. HOPE-50% scored 29.77 [verify_B1 #7].
12. §B.10:
    - Added OptEP+EWU's 97% retention (94.67 vs 97.60) [verify_B2, impl. 6].
    - "calibration and heal data" changed to "calibration data", because none of the cited studies trains experts
      after pruning.
    - The REAP bullet is limited to the established criteria, with OptEP's 88.40.
    - The merging bullet is split by ratio (25-50% versus 75%). Added that merging works on multiple choice and that
      M2-Merge has no pruning baseline.
13. §C.1: Horoi's L73 quote is marked v1 only. Kozodoi is restated as multi-task merges of five domain experts, not
    seed soups (abstract read).
14. §C.4 Alghisi: located the 31.66/19.52/81.65 figures (v1 Table 1 and v2 Table 13), added v2's subset numbers
    (30.86/19.44/80.20), and noted that 20.56% comes from v2 Table 4 [verify_C3].
15. §C.4 Readout and §B.2 PruneDontMerge: titles corrected to the arXiv titles, also in the Bibliography.
16. §D.1 compliance note: configs/denylist.yaml lists `ryandcunha/*`. `mmbu-jev-*` appears only in that line's comment.
17. §D.3 Grohl: the models are MedGemma 1.5 4B and Gemma 4 E4B, and the medians average the two models (primary text).
18. §D.4:
    - Loops and truncation now "can dominate" scores, with the MedGemma 2 versus Gemma 4 contrast.
    - Dropped "label names" from the coverage bullet, because no source supports it.
    - Added the counterexamples from verify_D3, impl. 9: ModelSoups, WiSE-FT, and Med-Agentic 35.8 to 56.5.
19. §E.1:
    - Item 1: scoped MEDLAYXPLAIN to lay-caption generation with a 3B evaluator.
    - Item 3: replaced "merging loses badly at 50-75%" with the sources' numbers (REAP, OptEP, PruneDontMerge).
      NoSilverBullets only says merging variants reduced deviation by at most 1%. Added that OptEP's selection beat
      REAP.
    - Item 5: "always-on parts" changed to "shared expert and router". The heal scopes of Jha-code and SlimWise are
      completed.
    - Item 6: ModelSoups was removed as support for "match or beat": its uniform soup fell below the best member
      in-distribution (79.97 vs 80.38). The greedy-soup quote was added.
    - Item 7: Dan removed as support [verify_D1, impl. 7].
    - Item 8: added WILDS's few-domain caveat [verify_D3, impl. 8], Grohl's per-source numbers, and EditableOOD's
      qualification.
    - Item 9: "perceptual hashes over-flag" changed to the tested 64-bit dHash at radius 5, which does not confirm our
      design [verify_D3 E10].
    - Item 10: "Qwen3-family models default to normalized coordinates" changed to "Qwen3-VL uses [0, 1000]", because
      no source covers Qwen3.5 [verify_C3 I8].
    - Item 11: Parrots is scoped to MoEs trained from scratch. Added that knowledge loss is untested, plus Yamaguchi's
      96.7%.
20. §E.2:
    - Item 4: heal scope restated from the addendum (about 51% trained). The published heals train 0.42% and 0.86%,
      but they include parts ours freezes or lacks.
    - Item 6: Yamaguchi's "classification" means MCQA and NLP [verify_B2 E5].
    - Item 8: added MG2-audit's numbers (172 of 200 truncated, 144 looping, 80.8%). The Dec-4 assumption is now
      marked [judg].
    - Item 9: rewritten, because verify_D3 impl. 9 says the old claim "does not follow as stated".
21. §E.3 row 5: Pinned's verdict flips apply to cloud-served temperature-0 judges.
22. §E.4: the wider heal scope now names attention, norms and down projections [verify_B2, impl. 5].
23. Bibliography: added Molmo's and MAGIC's authors, titles and dates (arXiv API). NoSilverBullets v2 (2026-12-09) is
    marked as a NEW version.
24. Appendix B: added the missing NEW lead 2612.12529v1 (2026-12-08; listed by verify_B1, verify_B2 and verify_D3).
    Buckley v3 (2026-12-10) is marked as a NEW version.
25. Reflowed the lines that these edits pushed past 120 characters; the reflow itself changed no content.

Not checked: whether export_verify.json covers a byte-level diff (E.3 row 3), and the B and D quotes that have no cached
full text.
