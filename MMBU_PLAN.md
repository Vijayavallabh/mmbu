# MMBU Challenge: Winning Plan (Track 3 primary, Track 2 secondary)

## 1. Context
**Goal.** Win the MMBU Challenge (Stanford MARVL) in two tracks, each with its own checkpoint:
- **Track 3:** ≤4B active / ≤12B total parameters; score S = base·(4e9/P)^α.
- **Track 2:** domain adaptation; score S = base·(T − T_base).

Here base = 0.8·T + 0.2·C. Track 1 requires in-house pretraining, so we skip it.

**Constraints and decisions so far**
- **Deadline:** end of competition **2026-12-31** (Luma: 23:30 PST); the exact submission time still needs confirming.
- **Status:** team accepted. No harness or JSON schema has been published yet.
- **Data:** research and NC data are allowed. The model will be released under an NC license with full disclosure. Credentialed data (PhysioNet) is excluded.
- **RadImageNet:** you have **requested permission and are awaiting the reply**. We build MRI/CT substitutes in parallel and use RadImageNet only after written permission from RadImageNet LLC *and* organizer clearance (see §7 WS3, contingency).
- **Compute:** one node with 8×H100, 192 cores, 1 TB RAM.
  - The 5 busy GPUs belong to your own `perturb-id` jobs (same Unix account). That project also loads the CPUs (~230) and holds ~584 GB RAM with no swap. You expect all 8 GPUs to free up soon.
  - /home has ~2.48 TiB free, but it is shared, has quotas and is shrinking. Root is 97% full, so use uv venvs, not Docker.

## 2. What drives the design (corrected facts)
- **Hidden set:** 9,303 items, all full-context and open-ended (the "Hard subset": every original MMBU model scored <10%).
  - **Task mix:** ungrounded classification 68.4%, mask-grounded 15.2%, box-grounded 8.7%, detection 7.7%. Counting is not a separate hidden task.
  - **Modalities:** light microscopy 1,776, **MRI 1,726 (frontier best 0.136)**, endoscopy 1,656, optical 1,645, X-ray 1,226, CT 562, fluorescence 382, US 202.
  - **Domains:** oncology 2,006 (frontier 0.153), surgery 1,343.
  - **Licensing:** all NC sources are hidden-only. This "private-OOD" split is defined by license, not novelty.
- **Sampling looks per-class:** submodality totals are multiples of 30, which matches GMAI-MMBench's "30 cases per answer". That works out to ≈5 hidden items per class and ≈23 per source dataset. So covering more *classes* matters more than dataset size.
- **Leaderboard (private T):** Opus 5.5 0.336 (detection 0.205), GPT-6.1 Sol 0.298 (detection 0.284), Qwen3.8-27B 0.174 (detection 0.010).
  - The 24–29% "metadata correct" figure is Opus-5/Sonnet-5's all-fields-correct rate on a ~900-question subset. It is **not C**; no frontier C has been published.
- **Judge:** Sonnet-5 with `open_per_dataset_v3`.
  - It sees the question, the true answer, a label set (dev card: the paired closed options plus "None of the above"; the internal variant: all of a dataset's classes plus a policy block) and the **extracted answer**. It does not see the image or the rationale.
  - Gate 1: exactly one label, or an unambiguous synonym. Gate 2: the same specificity as the reference.
  - Reference strings are dataset-native, e.g. "PDR", "interphase (G2)", or MeSH-style "knee anterior cruciate ligament pathology".
- **Detection:** pixel `[x,y,w,h]` in the image as shown; correct if max IoU ≥ 0.5. Multiple boxes are allowed.
- **Format:** the PDF specifies JSON (malformed = 0); the dev card specifies rationale + `<answer>` tags.
- **Pass 2:** image only. Snake_case fields are requested per example (body_part, medical_domain, modality, specimen, stain, submodality). The metadata judge policy is unknown.
- **Organizer pipeline habits** (inferred from the paper-era code, not published as the challenge harness):
  - Generation: HF greedy decoding, `max_new_tokens` 1024/2048, batch 4–10, **right padding**, no `enable_thinking`.
  - Images: `pad_to_512` (black, right/bottom); the qwen-vl-utils resize uses factor 28, then the processor uses factor 32. Organizer images are mostly ≤512 px (measured on one organizer TSV).
  - Hardware: L40S 48 GB, 24 h jobs (inferred).

## 3. Strategy: where the points are
| Lever | Score share | Plan | Rough gain |
|---|---|---|---|
| **Coverage of MMBU-like source classes** | ~92% of T items | Systematic discovery of public datasets, generic adapters, coverage KPI = classes covered | +5–12 T points |
| **Label fidelity** (native strings and granularity) | same | Native label as the target; renderings audit; per-dataset label sets | Avoids Gate-2 losses |
| **Class-balanced sampling** | classification | Uniform per class, capped; datasets weighted by number of classes | +1–3 T |
| **Metadata (C)** | 20% of base | Per-dataset cards from the paper taxonomy; image-only Pass-2 training | +0.02–0.06 base |
| **Detection** | 7.7% of T | Pixel xywh in the harness frame; area-sorted, capped at K boxes; RL | +1–3 T |
| **MRI MSK/spine** (+ RadImageNet if permitted) | MRI 18.6% | fastMRI+, SPIDER, MRNet/SKM-TEA (if terms allow), etc. | +1–3 T |
| **Format robustness** | all | Container-following; thinking-branch training; packaging CI | Prevents zeros |

**Base family: Qwen3.5.**
- Apache-2.0, with Base checkpoints.
- Native-resolution 32-px tokens, so absolute pixel boxes are learnable.
- One tokenizer across sizes.
- Supported by ms-swift, verl and vLLM.

## 4. Model lines and decision gates
| Line | Model | P (exact) | Role | Gate |
|---|---|---|---|---|
| T3-L1 | **Qwen3.5-2B-Base** | 2,213,241,664 (no MTP) | Safe default under any counting rule | — |
| T3-L2 | **Qwen3.5-4B** → full SFT → **FFN-only prune 9216→6912** → KD from the SFT'd 4.54B model as teacher | 3,973,034,496 (tokenizer and LLLF pattern untouched) | Likely winner if α is small | Written P-count ruling (tied embeddings counted once, limit 4.0e9). Starts once GPUs allow; submitted only with the ruling. |
| T3-L3 | Qwen3.5-0.8B-Base | 852,985,920 | Hedge for large α | Only if α ≥ 0.2 |
| T2 | **Qwen3.5-9B-Base** (untied embeddings, 19.3 GB BF16) | 9.65B | Default T2 | Base lock **Oct 30**: Base if organizers accept it; with no ruling, default to the instruct model. |
| T2 upgrade | Qwen3.5-35B-A3B-Base (3.9B active, 72 GB BF16) | 35.1B | Higher ceiling (~+12% S in illustration) | By **Nov 1**: organizers accept a 72 GB BF16 / multi-GPU checkpoint, 8 GPUs free, and a pilot beats the 9B on MSV-Hard |

- **Track 3 pick:** paired bootstrap of P[S_2B > S_4B] on MSV-Hard ∪ MSV-OOD under the worst harness variant, for α ∈ {0.05, 0.1, 0.2}. Pick the 2B only if it wins with ≥80% probability at α = 0.05 and 0.1; otherwise pick L2 (P-count confirmed).
  - Once α is announced, recompute.
  - No default α is assumed; the only organizer hint is the draft "e.g., α = 0.05".
- **Track 2:** measure T_base for each candidate base on MSV-Hard under the exact harness variants (default thinking, 1024/2048 caps, format failures = 0), with **symmetric** packaging settings.
- **Avoid:**
  - medically pre-adapted bases (the earlier draft rule may still apply);
  - 27B models (27.36B is over the 27B limit);
  - gated bases;
  - template-less Gemma-4 PT, unless explicitly approved;
  - an expert-pruned MoE for T3 (explicitly dropped unless T2 adopts 35B-A3B).
- **Optional upside:** vocabulary-trimmed 2B/0.8B (64K tokens; +1.9–5% bonus). Only after α is known, P counting is confirmed, and the compatibility matrix passes.

## 5. Compliance firewall (any breach = whole-team DQ; enforced in code, not just policy)
1. **Written rulings before the final mixture.**
   - This week, email rdcunha@stanford.edu (draft in Appendix A) with needed-by dates. Confirm every verbal office-hours answer by email.
   - Ask generic versions at office hours, since clarifications are broadcast to all teams.
2. **Never train, tune, select or source labels from:**
   - `mmbu/mmbu-public` (dev); `ryandcunha/*`; `mmbu-private`; the organizer JEV models;
   - **GMAI-MMBench** VAL/TEST and mirrors; **Micro-Bench/uBench**; **MicroVQA**; **BIOMEDICA Biomedica2025EvalSet/BioMedFlickr**; **all `nirschl-lab/*` copies** (fetch PBC, Kather and HPA from their original hosts);
   - OmniMedVQA.
   - `build_shards.py` and the MSV builders enforce a denylist, a CI grep blocks `umap_points|mmbu-public|ryandcunha/mmbu`, and every hub download is logged.
3. **Dev quarantine.**
   - Dev is stored in a restricted directory that only `eval/harness_replica/sanity` may read.
   - Allowed uses:
     - aggregate design statistics (image sizes, JPEG quality, overlay style, option-count distribution) in a report with no per-item strings;
     - parse and format checks;
     - perceptual-hash decontamination;
     - one judge-scored run of the frozen final model.
   - Until a ruling: no judge scoring of our checkpoints on dev and no selection on dev. Dev access is logged.
   - Registry v1 (labels, metadata) is **committed from source documents before the dev gate is accepted**. A lint flags any registry string that matches a dev string and has no source citation.
4. **Provenance for every label, synonym and metadata value** (source paper, README or URL).
   - The metadata vocabulary comes from the **paper's text and figures** (e.g. "MRI", "Structural MRI", lowercased, plus synonyms), never from UMAP or organizer-notebook strings.
   - UMAP-derived numbers and strings from the research notes are quarantined and excluded from every decision (recorded in `docs/compliance.md`).
5. **Splits and decontamination.**
   - Train only on official train/val splits; never touch official test splits. Use patient/video/slide/case groups where there are no splits.
   - Hash (pHash/dHash + DINOv2, plus overlay-suppressed variants) every training image, **every MSV item, every judge-calibration item and every RL prompt** against dev, GMAI-MMBench VAL+TEST, uBench, the BIOMEDICA eval set and MicroVQA. On a hit, drop the image, or the whole case for 3D data.
   - Hit statistics are **never** used to weight or prioritize data.
   - Drop GMAI-heavy small datasets (MIAS, PH2, TCB, JSIEC, GAMMA, AV-nicking, Corneal Nerve, MED-NODE, HRF, ACRIMA).
   - Every sample carries an `mmbu_source_risk` tag, so a "clean" mixture is a filter, not a rebuild.
   - Offer the organizers a hashed manifest of training and MSV images for a pass/fail or aggregate check. Never ask for item-level membership.
6. **Licenses.**
   - Ledger (primary-source terms, attribution text, pinned revision, generator) as a **hard gate on downloads**, with a per-dataset URL allowlist.
   - Tiers: A (CC0/BY/MIT/Apache) use; B (NC/NC-SA) use; C (ND, no-redistribution, academic-institution-only, unclear, competition-only without research permission, credentialed) excluded unless permitted.
   - Drop Fitzpatrick17k: URL-only distribution and third-party copyright.
   - Denylisted mirrors: `tyluan/Endovis2017`, `MedOtter/brats2023-*` without our own Synapse acceptance, the Kaggle radimg mirror, `hassanzo/VinDr-Mammo`, `JasonZZ0601/PadChest-GR-Xray`, `Benxelua/vindr-*`, `ASD9987/vinbigdata-*`.
   - **No RadImageNet without written permission from RadImageNet LLC and the organizers.**
7. **Synthetic data.**
   - The team generates training text only with Apache-2.0 Qwen models.
   - Third-party datasets that contain GPT-generated text (PubMedVision, PMC-VQA, some FineVision subsets) are disclosed, with the generator named.
   - Claude is used only as an offline judge and for anchors.
   - Only Tier-A images are ever sent to external APIs.
8. **No metric or evaluator gaming.**
   - Detection: box count ≤ true instance count, capped at K, with no spraying.
   - Exactly one label for ungrounded and box-grounded rows. For mask rows, the true label set (exact-set reward) unless organizers confirm single-concept judging.
   - RL rewards are **deterministic** (native label or documented synonym; IoU; per-field match). The LLM judge is never in the RL loop.
   - Any output containing grader-directed strings (`[RESULT]`, "TRUE ANSWER", "label set", "judge") scores zero, and the same check is a release gate.
9. **Packaging honesty.**
   - The chat template is byte-identical to the base except for the `enable_thinking` default.
   - `generation_config` contains only eos, pad and bos. No injected system prompt.
   - For Track 2, send the organizers every packaging deviation from the declared base and ask that T_base be run symmetrically, or that they confirm the asymmetry is acceptable.
10. **Organizer code and credentials.**
    - Never run organizer scripts (they contain a hardcoded HF token); reimplement instead.
    - Pre-commit secret scanning; our own `HF_TOKEN` set explicitly; tell the organizers about the token.
11. **Release hygiene.**
    - Test in private repos and go public only when required (confirm the timing), with 48 h of buffer.
    - Designate repo + commit SHA and push nothing afterwards.
    - Model cards contain only the base model, parameter counts, license and data disclosure until results are out. Never share dev analysis (Rule 14).

## 6. Timeline: MVP first, then upside
| Date | Milestone / gate |
|---|---|
| Oct 3–5 | Send the organizer email (Appendix A). The RadImageNet request is already sent: follow up weekly and log replies. A human batch-submits gated-dataset access requests. Agree the GPU/CPU/RAM split with perturb-id. Set up the repo and envs. Draft registry Tier-1 from sources. |
| **Oct 6** | Go/no-go: confirm both tracks were approved. If only T3, drop all T2 work. |
| Oct 7 | Measured throughput benchmark (2B/4B/9B, packed, ≤512 px). Re-budget from real numbers. |
| **Oct 9** | **Dress rehearsal 0:** export and compatibility smoke test of stock Qwen3.5-2B → private HF repo → fresh venv → harness H and V → 100% parse rate. Commit registry v1, then request dev access. |
| Oct 6–20 | **Tier-1 data** (40 datasets, no approval wait) + MSV v0 + decontam index + local judge. |
| Oct 13–16 | **Anchor gate** on MSV v0 (§8). Fix MSV composition until anchors fit. |
| Oct 19–22 | Pilot: 2B-Base vs 2B-instruct; full vs clean (`mmbu_source_risk`-filtered) mixture. |
| **Oct 20** | Needed-by date for the ruling on training with source datasets. Without it, the clean mixture is the default for anything we submit. |
| Oct 23–Nov 1 | SFT-MVP: 2B, 0.8B, 4B-full (Tier-1 + general), packaged and reproduced. |
| **Oct 30 / Nov 1** | Lock the T2 base. Decide 9B vs 35B-A3B. |
| Nov 1–6 | SFT-MVP for T2 (1 epoch), packaged and reproduced. **Nov 3:** Tier-1b done (+40 datasets). |
| **Nov 7** | **MVP: both tracks have a scoreable, compliant, CI-green checkpoint plus a draft disclosure.** |
| Nov 8–14 | RL pilot on MVP-2B (debug rewards and infra). 4B prune + KD (if the P ruling is in). |
| **Nov 12** | Tier-2 data freeze for v2. |
| Nov 13–24 | SFT v2: a 1-epoch continuation on new and fixed data plus replay (T3 lines; T2 runs with ≥6 GPUs, else 1 epoch). |
| Nov 21–Dec 2 | RL on the T3 primary (≤5 days); RL on T2 if ≥5 GPUs. Keep ingesting data until Dec 1, then a v3 delta-SFT (Dec 1–5). |
| Dec 3–10 | Release candidates (≤6): full robustness matrix, FP16 test, compatibility matrix, final disclosure. |
| **Dec 11** | Submission mechanics settled with the organizers, before the Stanford winter closure (~Dec 19). |
| Dec 14–15 | Freeze and designate (repo + SHA). Go public as required. T3 line re-designated when α arrives (latest Dec 28). |

## 7. Workstreams
### WS0 Logistics
- Appendix A covers the email and office-hours questions.
- `docs/office_hours_log.md` records every answer, confirmed by email.
- Check whether the GXL/Anthropic credits buy GPU time; overflow T2 jobs can go there.
- **Outward-facing actions that approving this plan authorizes** (anything else, I ask first):
  - Draft the organizer email for you to send; I can send it via Gmail if you say so. RadImageNet: already requested by you; I only draft follow-ups on request.
  - Request access to `mmbu/mmbu-public` as HF user `jvv7`, after registry v1 is committed.
  - Accept the GMAI-MMBench gate (its TEST split is used only for dedup hashes).
  - Accept auto-gates on public datasets listed in the ledger.
  - Create **private** HF repos for compatibility tests.
  - Use challenge Anthropic credits for Sonnet judging (text only) and anchors (Tier-A images only).
- **Human-only steps (you or a teammate):**
  - registrations and DUAs (Synapse/BraTS, CAMMA/Cholec80, grand-challenge, Kaggle, fastMRI, Stanford AIMI);
  - the GPU allocation with perturb-id;
  - the admin quota question;
  - the batched license approvals in the ledger;
  - the final public release and designation.

### WS1 Environment and operations
- **Envs:**
  - Env A: Python 3.12, torch 2.10+cu130, vllm 0.19.1+cu130, prebuilt wheels for flash-attn 2.8.3 and causal-conv1d 1.7.0, **ms-swift 4.5.3**, transformers 5.16.x, FLA 0.5.2, liger 0.8.4, deepspeed 0.18.9.
  - Env B: verl 0.9.1.
  - Env C (compat): vLLM 0.17.1 / 0.19 / 0.26 / 0.30 × transformers 5.2 / 5.5 / 5.14 / 5.18, plus SGLang.
- **Caches and TMPDIR** live under `/home/prachh/work`. Confirm every tool honors them.
- **Resource caps:**
  - `CUDA_VISIBLE_DEVICES` + a lock file per allocation.
  - perturb-id CPU capped (taskset or cgroups); MMBU memory capped with `systemd-run -p MemoryMax`.
  - Hourly checkpoints with auto-resume.
  - Watchdog pauses workers when free RAM < 100 GB or free disk < 300 GB.
- **Disk budget:**
  - processed corpus ≤450 GB (≤512 px + pad);
  - raw staging ≤400 GB via a reservation semaphore;
  - latest resumable checkpoint only (export model-only and delete optimizer states when a run ends);
  - model cache ≤150 GB.
  - Ask the admin for our quota. Back up the registry, ledger, manifests and release-candidate weights off-node (HF private storage or PRO).
- **Correctness tests:**
  - Packed vs per-sample **per-token** losses on image+text, with a negative control (stock transformers path), checking that vision position IDs restart per sample. Run in the SFT and RL envs.
  - FP32 `A_log` survives save and load.

### WS2 Evaluation stack
- **Harness replica:**
  - H (HF): batch 10, greedy, caps 1024/2048, `pad_to_512`, double resize, shipped padding side.
  - V (vLLM): T=0, batch 4.
  - Prompts: dev-card tags, JSON variants, and the official schema once it arrives.
  - Parsers: tags with raw fallback; strict `json.loads`; boxes; integers.
  - Swap in the official harness the day it arrives.
- **Judges:**
  - Local: verbatim v3 on Qwen3.5-35B-A3B-FP8 (`enable_thinking=False`, 1 GPU).
  - Decision-grade runs: claude-sonnet-5 via the Batches API on text only.
  - Score under **both** label-set variants (row options; full class list + policy block) and select on the minimum.
  - Calibration: ≥2k items, ≥50% non-exact answers, ≥4 checkpoints including RL ones, plus a Sonnet test-retest baseline.
- **Tiered cost:**
  - Each checkpoint: V on a 3k stratified MSV-Lite, H parity on 500.
  - Release candidates only: full MSV × full robustness matrix (thinking default/off, system prompt on/off, tags/JSON, caps 1024/2048, forced-thinking branch).
- **Gates:**
  - 100% parse rate and 0% truncation (including the densest detection decile at 1024 tokens);
  - zero grader-directed strings;
  - grader-directed-string check plus a 500-output audit for RL checkpoints.

### WS3 Data engine
- **Discovery (week 1).** Build the candidate universe from the union of:
  - GMAI-VL-5.5M source prefixes, GMAI-MMBench Table 4, the 24 Micro-Bench sources, Med-MAT, OmniMedVQA's source list, MedSegBench, SA-Med2D/IMed names;
  - an agent crawl of Kaggle, Zenodo, HF, Mendeley, figshare, grand-challenge, TCIA, BBBC, EMPIAR and IDR, using MMBU's inclusion rules (public, clear license, human labels, cls/seg/det).
  - Score = #lists × #classes × weak-area weight (MRI, CT, oncology, surgery) × license tier.
- **Tiers.**
  - Tier-1: 40 datasets by Oct 20 (no approval wait; weighted to the hidden mix).
  - Tier-1b: +40 by Nov 3.
  - Tier-2: breadth through **generic adapters** (ImageFolder, CSV, COCO, YOLO, image–mask, NIfTI+seg) plus agent-written YAMLs with 10% sampled human QA, frozen Nov 12. Ingestion continues to Dec 1 for v3.
  - Gated or approval-bound sets are always Tier-2 upside.
  - **KPI:** classes covered, tracked per paper submodality and per hidden domain, with an oncology audit. Daily burndown; stop-loss: if fewer than 25 Tier-1 datasets are done by Oct 16, freeze Tier-1.
  - **Execution:** adapters and registry YAMLs are written by parallel Claude Code subagents (worktree isolation). Each agent works only from the URL allowlist and has no dev-set read access, and each adapter must pass invariant tests and a contact-sheet review. License approvals are batched for a human each day.
- **Priority content:**
  - Micro-Bench sources (train splits, uBench-deduped): PBC, BBBC048, the four real SBF-SEM EMPIAR sets (10994, 11464, 11759, 11831; *10127 is cryo-EM, not SBF-SEM*), Kather, NCT-CRC, OpenCell, GlaS, Nirschl, CellCognition and others.
  - Light microscopy and hematology: MLL bone marrow, AML-LMU, LIVECell, the BBBC family, HPA subset, PanNuke/CoNIC, cytology.
  - **MRI:** Figshare, BraTS (via Synapse), UCSF-PDGM, UPENN-GBM, ISLES, ATLAS, PI-CAI, ProstateX, ACDC/M&Ms, CHAOS, AMOS-MRI, TotalSegmentator-MRI, Duke breast, **SPIDER, fastMRI+ boxes, MRNet/SKM-TEA/OAI-ZIB/RSNA-lumbar if their terms allow**.
  - Oncology fine-grained: TCGA-UT, BreakHis, BRACS, SICAPv2, 44/17-class brain-tumour sets, BUS-BRA BI-RADS, Lung-PET-CT-Dx.
  - Endoscopy and surgery: HyperKvasir, GastroVision, Kvasir-SEG (from Simula), PolypGen, CVC, Kvasir-Capsule, EDD2020, Cholec80 family, Endoscapes, m2cai16, EndoVis (official), DSAD, Cataract-1K.
  - **RadImageNet contingency (if permission arrives):**
    - Requires written permission from RadImageNet LLC covering challenge use, VQA/overlay derivatives and public NC weights, plus organizer clearance (Appendix A, item 10).
    - Then: every team member accepts the research-use agreement; use the official data or RadImageNet-VQA; exclude its test split and benchmark images; dedup; disclose.
    - Train coarse native labels (e.g., "acl pathology", "meniscal abnormality") with matching metadata ("structural mri", body part).
    - Fold it into the next SFT continuation (v2 or v3).
    - Expected +2–3 T points on hidden MRI (low confidence).
    - Until then, MSK/spine substitutes train at their own native label granularity. RadImageNet's label names are not used without permission.
  - Optical: ISIC 2016–2020/HAM/BCN/PAD-UFES/Derm12345; DR sets (DDR, IDRiD, APTOS/EyePACS if permitted), RFMiD, ODIR, OCT2017, OCTDL, DRAC22, OCTA-500 (license permitting).
  - X-ray / CT / US: NIH CXR14 + boxes, ChestX-Det, CheXmask (NIH images only), CBIS-DDSM, CMMD, DENTEX, GRAZPEDWRI-DX, FracAtlas, DeepLesion, TotalSegmentator-CT, LIDC, KiTS, MSD, FUMPE, BUSI/BUS-UCLM, CAMUS, FETAL_PLANES, TN3K, MMOTU.
- **Registry YAML per dataset:**
  - source and revision, license tier and attribution, split units;
  - label map: **native string = primary target** (cosmetic cleanup only; never merge or split classes), plus 1–2 renderings and synonyms with provenance;
  - question spec (`options_name`, context phrase);
  - metadata card (one canonical value per field, paper taxonomy, provenance).
- **`harness_view()` transform**, shared by the data engine, MSV and the harness. It resizes to MMBU storage geometry (from dev size statistics; mostly ≤512, with a ≤5% native large-image slice), then applies:
  - `pad_to_512` (black; white for RGBA) to ~70% of **all** tasks, including Pass 2;
  - the factor-28 pre-resize to ~50%;
  - JPEG q60–95;
  - for MRI/CT, randomized intensity normalization, orientation and slice axis.
  - Box targets stay in the stored-image frame.
  - A unit test checks that the training pixel tensor equals what H and V feed the model.
- **Task generators:**
  - ungrounded classification;
  - mask-grounded (contour or fill overlay; true label set);
  - box-grounded (outline; one label);
  - detection: integer pixel `[x,y,w,h]`, **≤K=10 boxes sorted by area descending**, the K largest if there are more;
  - counting: ≤2%, folded into ungrounded;
  - Pass-2 metadata: image only, random requested-field subsets, snake_case keys, 25–30% with candidate-value lists, varied key names and orders.
  - Invariant tests (boxes inside the image; mask-derived box matches the stored box). Contact sheets are rendered from final shards.
- **Prompts:**
  - Context: **85–90% full context** (paper §3.3 rules: specimen, modality, stain/contrast, preparation, site; no disease names), 10–15% other.
  - Templates are paraphrased by Qwen3.5-35B-A3B-FP8.
  - **Containers:** 35% dev-card tags + system prompt; 45% JSON variants; 20% other. Shift to 70% official schema once it is known.
  - The **thinking branch** is rendered exactly as the stock template does (prompt ends with `<think>\n`). For 15–25% of samples the continuation is either `\n</think>\n\n` or a one-sentence think, with loss on those tokens.
  - Template rationales of 1 sentence that never name rival labels. Answer key first where the schema leaves order free (ablate).
- **Sampling:**
  - Uniform per class within a dataset (repeat caps); datasets weighted by number of classes; per-class caps.
  - Mixture ≈ 60% MMBU-shaped perception, 15% Pass-2, 10% medical VQA/captions (train splits), 15% general retention (RefCOCO/Objects365 converted to pixel xywh, FineVision subsets, text instruction data).

### WS4 Training
- **SFT (ms-swift, full fine-tune):**
  - LR: LLM 1e-5 (2B: 2e-5), ViT 2e-6, projector 1e-5; cosine; 3% warmup.
  - Packing to 16k tokens; ZeRO-2 (≤4B) / ZeRO-3 (9B).
  - `IMAGE_MIN_TOKEN_NUM=64`, `IMAGE_MAX_TOKEN_NUM=16384` (matches the shipped processor).
  - MVP: 2 epochs for the 2B/0.8B/4B, 1 epoch for T2. v2 = 1-epoch continuation.
- **4B line:**
  1. SFT the full 4.54B model.
  2. Compute FFN channel importance on MMBU-shaped calibration samples.
  3. Prune FFN-only to 6912.
  4. Logit KD on response tokens + CE, with the SFT'd 4.54B as teacher.
  - The block-drop variant is used only as a comparison if time allows.
- **RL (GRPO/DAPO; ms-swift colocated vLLM, verl as fallback):**
  - G=8, LR 1e-6, KL 0–1e-3, temperature 1.0, sequence-mask importance sampling on.
  - Prompts: 60–100k items with SFT pass rate between 1/8 and 6/8. Mix: classification 55–60%, metadata 20%, detection 20%.
  - Rewards (deterministic):
    - strict format;
    - label = native or synonym (set-F1 for mask rows);
    - Hungarian IoU-F1 with recall against min(K, |GT|), continuous IoU and an extra-box penalty;
    - per-field metadata match;
    - length penalty (detection exempt up to 20·K tokens).
  - Sonnet audit of ~300 samples every ~200 steps; roll back if agreement drops below 0.85.
- **Merging:** average checkpoints. WiSE only if it wins on both fold A and the lockbox.
- **Dropped:** distillation from the 9B into the students; the 122B paraphraser; teacher rationales.

### WS5 Packaging and submission
- **`package/export.py` reads tie flags and key sets from each base's config:**
  - T3 (2B/4B): tied embeddings, embedding stored once, no MTP.
  - **T2 9B: untied; `lm_head` must be present.**
- **Tokenizer and config files:**
  - Ship tokenizer/template JSONs copied verbatim (never via transformers 5.x `save_pretrained`), with **`eos_token` set to `<|im_end|>`** (instruct-sibling files).
  - `generation_config` eos `[248046, 248044]`; `padding_side: left`; non-thinking default written byte-identically into every template location.
  - Keep `A_log` in FP32.
- **CI:**
  - Prompt token IDs identical across processor, tokenizer, vLLM and ms-swift encoders, with `enable_thinking` undefined, true and false.
  - Compatibility matrix in Env C.
  - HF with `eos_token_id=tokenizer.eos_token_id`; HF with `generation_config` deleted; vLLM `--generation-config vllm`; SGLang; **FP16** run.
  - Pass criteria: parse rate, MSV parity within the bootstrap CI and token-agreement threshold. Bitwise equality is not required.
  - Hub `safetensors.total` < 4.0e9 for T3.
- **Model card:** base, total/active parameters, license (CC BY-NC 4.0 + Qwen Apache NOTICE; legal check on BY-SA/NC-SA interplay), data disclosure generated from the ledger.

## 8. Selection protocol (proxy validation)
- **MSV-ID:**
  - held out by group from training sources (split unit per dataset; site-held-out slices where available);
  - hash-deduped against **all** training corpora, including aggregators;
  - class-balanced (≤50–100 per dataset).
- **MSV-Hard:**
  - Items that a panel of original MMBU models fails (Qwen2.5-VL-7B, Qwen3-VL-4B/8B, InternVL3.5-8B, LLaVA-1.5-7B, OctoMed-7B), scored open-ended at full context.
  - Keep items solved by ≤1 panel model. Detection is sampled per dataset, not filtered.
- **MSV-OOD:**
  - (a) A permanent set built from datasets **first released after 2026-06-04**, which cannot be MMBU sources;
  - (b) 2-fold rotation of held-out source datasets for the 3–4 biggest decisions, folded back into the final run;
  - (c) a 10-dataset **lockbox**, scored once at freeze.
  - It must include an MSK/spine MRI block and a novel-vocabulary block.
- **Questions:**
  - 100% full context, from a held-out bank of 20–40 human-written skeletons per task.
  - Paraphrased by a different model family (Gemma-4-31B-it).
  - Never used in training.
  - Report the template gap and perturbation probes (dataset-identifying phrases stripped; coarse vs fine `options_name`).
- **Labels and judge:**
  - TRUE answer = the native rendering; T is the minimum across 1–2 alternative renderings.
  - Label set = native true label + k same-dataset distractors + "None of the above" (k from the dev option-count statistics).
  - **Label-map acceptance audit** (Sonnet, our target vs renderings; a few dollars) before SFT v1 and after every map change.
  - Gate-2 failure rate reported as a first-class metric.
- **Metadata:** scored under strict, synonym-tolerant and any-of/parent-credit rules; policies chosen to maximize the minimum. ~300 blind second-annotator cards give the convention ceiling.
- **Anchor gate:**
  - Run Opus 5.5, Sonnet 5.5, Opus 5, Sonnet 5 (Tier-A images only; ~$100–300) and Qwen3.8-27B on ~3k MSV-Hard/OOD items.
  - Require Spearman ≥0.9 against published private T, per-task ordering reproduced, and MRI/CT/oncology among the lowest cells.
  - Opus 5/Sonnet 5 Pass-2 all-fields rate should land near 29%/24%.
  - If the anchors don't fit, fix MSV, not the model.
- **Decisions:**
  - Rake weights to published task × modality × domain marginals (report paper-composition weighting too, until organizers OK the leaderboard breakdowns).
  - Counting weight 0.
  - One pre-registered metric = minimum over harness variants. Paired bootstrap; switch only if Δ > 2 SE.
  - Options must win at both 30/70 and 70/30 ID/OOD weightings.
  - Memorization probe in every report.

## 9. Risks
| Risk | Mitigation |
|---|---|
| Ruling against training on source datasets | Clean-mixture filter measured in the pilot; written query sent this week; Oct 20 needed-by date |
| P counting, Base acceptance, or hardware ruled against us | 2B and instruct fallbacks; locks on Oct 30 / Nov 1 |
| Harness or format surprises | Container-following training; thinking-branch training; full CI; MVP by Nov 7 |
| GPU, RAM or disk contention | Written allocation; cgroup caps; watchdog; measured budgets; tiered evaluation |
| Data-engine slippage | Tiers with hard freezes; generic adapters; stop-loss |
| MRI gap | MSK/spine substitutes now. RadImageNet request already sent (awaiting reply), with the contingency ready to fold into v2 or v3 within days of permission plus organizer clearance. |
| Organizers unavailable at year end | Mechanics settled by Dec 11; freeze Dec 15 |

## 10. Verification
- **Unit:** adapters (invariants, contact sheets), parsers, IoU, `harness_view` tensor equality, parameter counter.
- **Packing per-token test with negative control; FP32 `A_log` round-trip.**
- **Judge calibration** (borderline stratum within 0.02 of Sonnet test-retest) and the anchor gate.
- **Every checkpoint:** MSV-Lite (V) + H parity, parse/truncation/grader-string gates. Release candidates: full MSV × robustness matrix × both label-set variants.
- **Dev:** parse and format sanity only. One judge-scored run on the frozen final model.
- **Release candidate:** Hub param count; compatibility matrix green (including FP16); fresh-env download reproduces MSV within CI.

## 11. Strategy update 2026-10-11 (Discord insights, OctoMed, Paperclip; approved by the user)
Details, evidence levels and sources: `docs/strategy_update_2026-10-11.md`.
- **Training data is ours to curate** (organizer: participants get an MMBU subset for benchmarking, not training
  data). No change to the data engine; benchmark separation stays enforced by the dev quarantine and decontamination.
- **Benchmark-subset protocol:** any new MMBU subset is quarantined like dev, hashed into `reference_hashes/`, and all
  shards and MSV items are re-filtered before further training. It is never used for tuning.
- **Paperclip (GXL; sponsored Pro plan):** an optional, time-boxed (2 h human + 2 h agent) dataset-*discovery* aid,
  never a dependency. Pro raises quotas but Data Curation is a separate per-account flag, and the ToS forbids training
  on Paperclip Output. Use requires verified access, written clarification (email Q12), and the MCP endpoint or a
  uv-managed install. Leads enter through guard + registry + ledger like any candidate; no Paperclip output enters
  training data. Blockers go to support@mmbu.ai with reproducible details.
- **OctoMed recipe elements adopted:** rejection-sampled rationales generated by our own Qwen3.5 models and checked
  against native labels (several accepted variants per item), combined with projection sampling; short rationales or
  direct answers for perception tasks; task mixing; SFT on an instruct base before GRPO; no difficulty filtering at
  SFT. OctoMed's released data is not ingested (GPT-4o/R1 traces, uneven licences, likely benchmark-source overlap).
- **Update 2026-10-18 (approved; `docs/strategy_update_2026-10-18.md`):** office hours (Thursdays, alternating 9am/6pm,
  check each announcement's time zone) are a second channel for rulings; ask the decisive questions there
  generically and still send the email. Log answers with date and scope. Paperclip's Dataset Builder is shipping in
  the client (v0.7.122-0.7.127) but our account access is unverified: check the flag, then a 20-row pilot, before
  any escalation (draft to support@mmbu.ai prepared, unsent). All curation follows `docs/dataset_spec.md`. MSV
  grounded items are class-uniform from v1-cu on. GPU policy: co-locate in free VRAM next to the user's jobs.
- **Update 2026-10-19 (organizer clarification, Track 3; `docs/office_hours_log.md`):** training on the official
  TRAINING splits of MMBU source datasets is allowed with disclosure (the asked scenario also deduplicated against
  `mmbu-public`). Changes, kept inside that scope:
  - The "clean mixture by default" fallback (sections 5 and 6, Oct 20 needed-by) is retired. The full mixture is the
    submission default, and `mmbu_source_risk` tags are kept for the disclosure inventory.
  - Training uses official training splits only. Records whose official split is `val` (36,852 records in 58 datasets at
    v4) are excluded from training shards (`configs/mixture.yaml` train_official_splits) and stay usable for evaluation.
    Test splits are never used. For datasets without an official split, the released data minus our group holdout counts
    as the training split; this is recorded per dataset in the inventory.
  - Disclosure: `docs/training_data_inventory.md` / `.csv` (generated by `tools/training_inventory.py` from the registry,
    ledger and shard manifests) lists every dataset used with its version, split used, tasks, sample counts and dedup
    results.
  - Deduplication against `mmbu-public` (dev) and all other reference sets stays, with its method and limitations
    documented. It is our control, not an organizer-specified procedure. Example-level overlap with benchmark items is
    removed where detectable; source overlap alone is no longer a reason to exclude a dataset.
  - Candidate review: nothing in the registry was rejected only for being an MMBU source. The GMAI-heavy drops
    (`docs/compliance.md` section 4) were for benchmark-example overlap, and Kather 2016 for dedup hits, so they stay
    excluded unless the user decides otherwise.
- **Deferred by the user (2026-10-18):** the Anthropic API key (Sonnet calibration, anchor gate) and Paperclip Pro are
  available but will be used in about a month (mid-November); until then decisions rest on the local v3 judge and
  MSV-ID/Hard/unseen comparisons.
- **Pilot evidence (feat-018):** 2B-instruct beats 2B-Base (+0.013 on MSV v0, +0.028 on unseen datasets); models score
  about 4% on datasets they never trained on, so coverage and the source-dataset ruling (email Q1) dominate.

## Appendix A: organizer email (send this week; needed-by dates)
1. **(Oct 20)** May we train on official train/val splits of public datasets that may overlap MMBU sources, including NC/hidden-only sources, with full disclosure and dedup against dev, GMAI-MMBench and uBench? Would you run a hash check of our image manifest (pass/fail only)?
2. **(Oct 30)**
   - Is a vendor `-Base` checkpoint acceptable as the Track 2 base? Can the declared base change later?
   - How is T_base run (template, `enable_thinking`, stop tokens, max tokens)? Will you apply our packaging deviations symmetrically?
   - Does the "not previously medically adapted" rule still apply? Is 27.36B treated as >27B?
3. **(Oct 30)** How is P counted: safetensors total, tied embeddings once, MTP excluded, strict 4.0e9? Are FP32 `A_log` tensors OK under the BF16 rule?
4. **(ASAP)** The Pass-1 and Pass-2 prompts and JSON schema; tags vs JSON; engine and version; `max_new_tokens`; temperature; thinking; whether `chat_template`, `generation_config`, `preprocessor_config` and `padding_side` from our repo are honored; resize/pad behavior and the "image as shown" frame; GPU type and maximum BF16 checkpoint size; multi-GPU; runtime limit; FP16 vs BF16.
5. Dev-set use: decontamination? judge-scoring for reporting? validating proxy correlation? checkpoint selection? running public models on it? Aligning our metadata vocabulary to dev or notebook strings? Using the leaderboard's private breakdowns for weighting?
6. Multi-box policy (cap?); how mask rows are judged (set or single); metadata judge policy (synonyms, hierarchy, multi-valued ground truth, "none").
7. Is NC/NC-SA data acceptable for an ungated release in a challenge with cash prizes, by a for-profit-affiliated team?
8. The exact deadline and time zone; designation mechanics; when α is announced; when the model must be public.
9. FYI: the eval scripts in the public MMBU-vlm-eval repo contain a hardcoded HF token.
10. If RadImageNet LLC grants us written permission, may we train on RadImageNet, a hidden-only NC source, with disclosure? Should we exclude its test split, or specific IDs?
11. Is the "subset of MMBU for benchmarking" the existing mmbu-public dev set or a new release, and which uses are permitted?
12. Does Paperclip's ToS ban on training with its Output apply to datasets discovered with it and downloaded from their original sources?
13. Can Paperclip Data Curation be enabled for our team's accounts?
