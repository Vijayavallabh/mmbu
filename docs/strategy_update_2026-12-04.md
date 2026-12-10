# Strategy update 2026-12-04: attack the uncovered three-quarters (PROPOSAL)

Status: drafted by the assistant on 2026-12-04. **User decisions of 2026-12-04 (question dialog, ~07:00):** D1 accept
v9.1 as the baseline for both tracks, keeping the MSV half; D2 two-stage freeze Dec 15 / Dec 24; D3 all lines A1-A6
approved, each starting only when its trigger fires; D4 register all of wave 1 plus the R15 masks (stamps stay with
the user). D5 answered by the organizers on 2026-12-04 (docs/office_hours_log.md): metadata judging is lenient,
more specific is fine but not broader; Track 2 base measured with default settings; the Step-1 base is editable until
Dec 10; mask-grounded items are judged as a single label per item. D8 resolved 2026-12-04: compliance.md section 3 now admits private modality shares displayed on the website, but
the website shows only the brief, which has none, so priorities stay on dev aggregates and the paper. D6 and D7 are open. Evidence: `docs/research/moonshot_strategy_2026-12-04.md` (report) and
`docs/research/moonshot_2026-12-04_notes/` (six research notes; `internal_levers.md` holds our own measurements).
Reference model: kd_t3_08b_v91, dev base 0.2992 (T 0.1932, C 0.7232), S3 0.3602 at the trimmed P 729,738,304.

## 1. Diagnosis (our records, not opinion)
- **Coverage, not capacity.** About 22-25% of dev items behave like sources we trained on (accuracy ~0.70); the rest
  score ~0.02-0.10. That share has not moved since v7: KD, GRPO, WiSE-FT, rebalancing and +154 datasets all measured at
  or below noise. A point gained on uncovered items is worth ~0.74 S points, about 3x a covered point.
- **The noise floor is 1.5 base points.** Per-run SD of dev base 0.55; one A/B comparison needs >= 1.52 points for 95%.
  The 1.0-point bars pass a null change 7-10% of the time. Earlier "seed" replicates shared data_seed 42 (identical
  batches; fixed by `DATA_SEED` in train/sft.sh, 8c50142).
- **Mask-grounded is inverted for us.** Our worst task (0.8B 0.129 dev, but 0.678 on our own MSV renderings) is the
  frontier's best under full context (Opus-5.5 0.517 vs 0.322 ungrounded). Fine-tuning moved our 9B's mask score by
  < 2 points against +13 on ungrounded.
- **Fine-tuning forgets.** The stock 9B, truncating 40% of its answers, still beats our 9B on fluorescence (0.187 vs
  0.094) and infectious disease (0.294 vs 0.191). Stock 0.8B: 4.9% on unseen datasets vs 2.4-4.6% for our v9 SFTs.
- **Resolution mismatch.** Training and MSV images are 512 px; dev's 25th percentile is 299 px (aggregate design
  statistic). Our checkpoints lose 8-9 MSV points at 299 px and ~15 at 224 px.
- **Size is a tie on dev.** Same v9 data, both trimmed: the 0.8B leads the 2B by 1.1%, inside one run SD. If the hidden
  set is less covered than dev, the 2B (8.5% vs 3.5% on unseen datasets, one run each, 328 items) could win by 7-10%.
- **C is a convention lever.** C is 48% of the 0.8B's base and size-independent; the medical-domain field earns 0.445 at
  both sizes; strict matcher and local judge disagree by 3.5 base points, so the official metadata judge is unknown.
- **KD from the 9B adds +0.0002 on v9.1 dev** (about +1 in-distribution MSV point). It leaves the critical path.
- **Ranking by dev aggregates** (the plan's hidden-set modality counts are under review, C1): optical, light
  microscopy, endoscopy (~10 T points of ceiling each) and mask-grounded (13.5) lead; MRI falls to fifth (4.7).

## 2. Decisions for the user
| # | Decision | Recommendation |
|---|---|---|
| D1 | v9.1 missed rule T3-data's dev bars (SFT 0.2990 vs 0.3057; KD 0.2992 vs 0.3066); the v9pre references are excluded | Accept v9.1 as the data baseline for both tracks, keeping the rule's MSV half (SFT >= 0.6709, KD >= 0.6819) once msvfix merges; the four replicates (S1) give the v9.1 mean by ~13:00 |
| D2 | Two-stage freeze: safe candidate (chain starts by Dec 12 12:00, freeze Dec 15) and moonshot candidate (chain Dec 21 12:00, freeze Dec 24), which replaces the safe one only if every component passed its bar | Yes: it doubles the experiment window (804 -> 1,668 GPU-h) and admits the 5-8-day permission datasets |
| D3 | First-wave GPU lines A1-A6 below (~150 GPU-h on GPUs 0, 1, 2, 7) | Approve, with the triggers below |
| D4 | Coverage wave 1 (open sets) and wave 2 (permission/registration sets), section 5 | Approve wave 1; wave 2 item by item |
| D5 | Organizer e-mail (you send; draft follows): metadata judge policy; domain and specimen conventions; symmetric T_base (Track 2); may the Track 3 base change after Step 1; mask rows judged as a set or a single label | Send Dec 4-5 |
| D6 | 2B switch, by Dec 9, under rule A3 | Decide on the pre-registered rule |
| D7 | Step-1 form (Dec 10): parameter wording "about 0.73B total; the final count may be lower after structured pruning and vocabulary trimming"; processor sentence updated if S6 changes the processor | Yes |
| D8 | Verify the source of MMBU_PLAN.md section 2's hidden-set counts (MRI 1,726 equals a number in the quarantined umap text; check the task shares and per-class figures too) | Strike them if their only source is umap_points.js |

## 3. Started now (inside approved scope, reversible)
| # | Action | Pass bar / use |
|---|---|---|
| S1 | v9.1 0.8B replicates: _s2/_s3 (SEED only, GPU nondeterminism; GPUs 1, 2) and _d2/_d3 (DATA_SEED, true data orders; GPUs 0, 7); export + dev-only scoring (scratch/coordinator/jobs/seeds_v91*.sh) | v9.1 mean for D1; soup ingredients |
| S2 | OCTA-500 and msvfix fix 3 verification (resumed), merge on pass, then MSV for v9.1 SFT/KD | D1's MSV half |
| S3 | Soup test: uniform weight average of {v91, d2, d3} and of {v91, s2, s3}, v9.1 lineage only | Soup >= ingredient mean on MSV-ID (paired CI lower bound >= 0) and >= best ingredient - 0.3 on the proxy; Pass-1 parse >= 0.997, Pass-2 1.000; else ship the best single checkpoint |
| S4 | Round-5 builds resumed in the next usage window; extension 4 as planned | existing gates |
| S5 | Unseen-source proxy MSV-OOD v2 from approved datasets absent from v9.1 training (official training splits) | >= 30 datasets, >= 2,500 items, >= 5 modalities, all four task types, zero image-hash hits against v9.1 training, binomial SE <= 0.5 pt; used for v9.1-lineage decisions before those datasets fold into the final chain |
| S6 | Same-weights tests on MSV: processor min_pixels raised toward the 512-px training area; vocabulary margin 64k/32k with merge closure | Resolution: +3 pts at 299 px (paired CI excluding 0), native 512 px unchanged within paired noise, detection on sub-512 images within -1 pt. Vocabulary: paired 95% upper bound of loss below break-even (0.28 base for 64k, 0.44 for 32k), no rarest-decile label regression |
| S7 | Overlay style stress test: re-render MSV grounded rows in four untrained styles | Trigger for A1: any style costs >= 5 pts |
| S8 | Wave-1 registrations (pending rows only; nothing is downloaded before your stamps) and the D5 e-mail draft | your stamps / your send |

Results and rule changes since 2026-12-05 (details in progress.md):
- **S3 result (2026-12-05/06):** both v9.1 soups fail the MSV-ID half (data-order soup: Pass 1 -0.54, CI -1.19..+0.12; Pass 2
  -0.48, CI -0.66..-0.31; seed soup: Pass 1 -0.13, Pass 2 -0.26, CI -0.41..-0.11) while beating their ingredient means on
  dev cf3445eb (+2.14 / +1.14 base) and on the proxy (Pass 1 +0.69, CI -0.04..+1.47 / +1.65, CI +0.90..+2.42).
- **S3' (user decision 2026-12-06, fixed before any v9.2 replicate existed; replaces S3 for the v9.2 safe candidate):** ship
  the uniform soup (package.soup) of the three v9.2 data-order replicates (sft_t3_08b_v92, _d2, _d3) if all hold:
  (1) on the unseen-source proxy rows that v9.2 has not seen (unseen_v91 rows with v92_status 'unseen', or a successor
  set built the same way before the replicates are scored), Pass-1 soup >= ingredient mean with the paired 95% CI lower
  bound >= -1.0 point, and soup >= best replicate - 1.0 point; (2) on MSV-ID (v1cu items_f_f2) Pass 1 and Pass 2 each
  >= ingredient mean - 1.0 point; (3) parse rates Pass 1 >= 0.997 and Pass 2 = 1.000. Else the best single replicate,
  chosen on MSV-ID and the proxy. Dev (cf3445eb): one confirming look only, not below the ingredient mean by more than
  1.52 base points. Rehearsal on v9.1 (935 v9.2-unseen rows): both soups pass, the data-order soup's best-replicate
  condition by under one item (-0.963 vs -1.0); power for a data-order-soup-sized gain is 0.65 at 935 items and
  0.80 at 1,500, so the decision reads a larger successor set (unseen_v92, >= 1,500 items) frozen before scoring.
- **A4 (user go-ahead 2026-12-06):** evaluation-only WiSE-FT sweep, alpha 0.25 / 0.5 / 0.75 between stock Qwen3.5-9B and
  sft_t2_9b_v91 (package.wise); gate and choice rule fixed in scratch/coordinator/jobs/a4_wise_sweep.sh before scoring.
- **S3' applied (2026-12-06 23:05; logs/s3prime_v92_decision.txt): the Track-3 safe candidate is soup_t3_08b_v92**, the
  uniform soup of sft_t3_08b_v92, _d2 and _d3. Proxy unseen_v92 (2,053 Pass-1 items, frozen 14:59 before any scoring):
  soup - mean +1.33 points (95% CI +0.60..+2.08), soup - best +0.73; MSV-ID Pass 1 -0.35 (CI -0.99..+0.29), Pass 2 -0.21;
  parse P1 >= 0.997, P2 1.000; dev cf3445eb one look +1.11 base points over the replicate mean.
- **v9.2 vs v9.1 on dev cf3445eb (2026-12-07):** with the Pass-2 metadata judge aligned to the organizers' ruling
  (judge-align 7911282: narrower values earn credit, broader and hedged values do not; synthetic gate 0.983 vs 0.767 for
  the old prompt), replicate means are equal: v9.1 (5) base 0.3666, v9.2 (3) 0.3664; Pass 1 0.2710 vs 0.2692; metadata C
  0.749 vs 0.755. Under the old judge v9.2 looked 0.62 lower because it rejected v9.2's more specific specimen values
  (0.69 vs 0.87; 0.87 for both after alignment). Soups: v9.2 0.3787, v9.1 seed 0.3756, v9.1 data order 0.3864.
  Aggregates: logs/dev_scores/<run>@cf3445ebef35.judgev2.json (the old files are kept).
- **A5 fully triggered (2026-12-07):** the AdaOPD pre-check (eval.adaopd_check, a5-adaopd 6c506c4, verified) measured a
  teacher-student gap of 0.389 nats per fresh token (CI 0.311..0.470; tau 1 nat): plain on-policy distillation is
  advisable. The gap sits on the labels (1.05 nats) rather than the text style (0.15). For v9.2-lineage A5 the prompt pool
  must come from sources absent from v9.2 SFT and kept apart from the proxy's evaluation sources; repeat the check then.
- **A4 second half started (2026-12-07 01:18):** sft_t2_9b_v92_mlp (train/sft.sh TRAINABLE=mlp_gate_up, a4-mlp 29e0c53,
  verified) waits for the chain's 9B export, then trains on GPUs 1, 2, 7; its gate is fixed in
  scratch/coordinator/jobs/a4_mlp_9b_v92.sh (dOOD >= +2 base points on unseen_v92 with dID >= -1 on MSV-ID vs
  sft_t2_9b_v92, parse P1 >= 0.997, no truncation; else Track 2 ships sft_t2_9b_v92).
- **S6 resolution (2026-12-05): fails** all three gates (native -4.8 / -10.0, 299 px -7.0 / -7.7, detection collapses); the
  processor stays the base's own. S6 vocabulary waits for the proxy.
- **A1 fails (2026-12-08 01:41; scratch/a1/gate.json):** the two A1 replicates against their paired v9.2 replicates,
  pooled over cyanfill and yellowouter: +0.61 points (CI -0.06..+1.29) against the +5.0 bar. By style: white +1.9 and
  cyanfill +1.6 (both CI > 0), dashed -0.2, yellowouter -0.3, control -0.7. The other MSV-ID cells are within -0.5 and
  parse is full. Randomized overlay styles barely transfer to unseen ones. A1 is dropped.
- **A4 gate fails, Track 2 ships the MLP-only 9B anyway (user decision 2026-12-10):** the gate read MSV-ID -1.58 base
  points (0.7871 -> 0.7713; bar -1.0) and proxy unseen_v92 +3.27 (0.1796 -> 0.2123; Pass-1 CI +2.09..+4.82), with parse
  full and 0 truncated replies, so it FAILS on its ID bar. The one dev look reads 0.4552 vs 0.4329 (+2.23). The user
  delegated the decision ('the choice that would maximize our chances of winning'). Track 2 = sft_t2_9b_v92_mlp: it
  leads on the two signals closest to the hidden set and loses only on our own in-distribution validation. This is
  recorded as an amendment, not a pass. A5 was dropped by the user the same day.
- **S7 trips (2026-12-07 11:40; scratch/s7/report.json):** on soup_t3_08b_v92 (3,250 rows, all paired, parse 3250/3250)
  the costs against the control are white 4.21 (CI 2.99..5.45), dashed 2.61, cyanfill 5.32 (4.06..6.49), yellowouter
  5.35 (4.00..6.68) Pass-1 points; worst cells: yellowouter on boxes 8.29, cyanfill on boxes 6.82, white on masks 5.53.
  The re-render is faithful (control - original +0.34, CI -0.52..+1.14). sft_t2_9b_v92: max cost 4.92 (no trip), same
  box weaknesses. A1 is triggered (D3).
- **A1 spec (fixed 2026-12-07 12:00, before any A1 data, training or result):**
  - Data sft/a1_v92: sft/v92/full.jsonl (849,656 rows, line order kept) with K = 20,000 grounded rows (grounded_box and
    grounded_mask; a seeded sample stratified by dataset in proportion to its grounded rows) re-rendered by replaying
    data_engine.render with the row's own seed. The style sampler consumes the original draws, so the box choice, the
    transforms, the question and every later draw stay the same and only the overlay changes; a row is replaced only if
    the unchanged replay reproduces its v9.2 image byte for byte. In half of the K rows (seeded) the question's region
    phrase names the marking ('the region outlined in blue', 'the area shaded in orange', ...); answers are unchanged.
  - A1 styles exclude every element of the S7 holdout (the colours white, cyan and yellow; dashed or dotted lines;
    corner brackets; marks outside the region): colours red, green, blue (0,0,255), magenta, orange (255,128,0), black,
    purple (128,0,255), uniform; boxes outline 0.4 / translucent rectangle fill 0.3 / outline + fill 0.3, thickness
    {1,2,3,4,6,8}, alpha U(0.2,0.5); masks contour (inside the mask, as in training) 0.35 / fill 0.35 / contour + fill
    0.3, thickness {1,2,3,4,6}, alpha U(0.2,0.6).
  - Training: the v9.2 0.8B recipe, two replicates a1_t3_08b_v92 (SEED and DATA_SEED 42) and a1_t3_08b_v92_d2 (2 and 2),
    paired with sft_t3_08b_v92 and sft_t3_08b_v92_d2 (same row order and seeds; only the K rows differ).
  - Pass bar (row A1 made concrete): (1) unseen-style holdout = the S7 variants of the 3,250 MSV-ID grounded rows,
    pooled over the two styles that tripped S7 (cyanfill, yellowouter; 6,500 item-variants): the mean of the two A1
    replicates minus the mean of the two paired v9.2 replicates >= +5.0 Pass-1 points, with the paired-bootstrap 95% CI
    lower bound > 0 (items resampled with their variants); all four styles, the control and the original reported
    beside it; (2) every other MSV-ID cell (Pass 1 by task type on items_f_f2; Pass 2 C) >= -0.5 points; (3) Pass-1 parse
    >= 0.997 and Pass-2 parse 1.000. Else drop. The bar is about the size of the gap being repaired (5.3 points), so A1
    passes only if it recovers nearly all of it.
- **S6 vocabulary (2026-12-07): fails; the ASCII trim stays (P 729,738,304, x1.20371).** The powered leave-datasets-out
  test (design fixed 09:28 before any build; 10 eligible MSV-ID datasets, 7 modalities, 1,124 Pass-1 and 250 Pass-2 items,
  their SFT and MSV text left out of the trim corpus; verified): 64k rank-prefix trim delta base -4.63 points (95% CI
  -5.77..-3.56; break-even 0.28), 32k -8.16 (CI -9.70..-6.64; break-even 0.44). Items whose prompt or gold answer
  re-tokenizes lose 19 (64k) / 14 (32k) Pass-1 points each (e.g. 'posterior hippocampus' -> 'posterior hip bone' once
  the token for ' hippoc' is cut); untouched items lose nothing. The trims break even only if under about 1.8% / 3.0%
  of hidden items were exposed; 21% / 42% of unseen_v92's Pass-1 items are.
- **Track-2 v9.2 9B (2026-12-07):** sft_t2_9b_v92 on dev cf3445eb base 0.4329 (T 0.3502, C 0.7636; aligned judge) vs
  sft_t2_9b_v91 0.4300; MSV-ID strict T 0.7377, C 0.9846; unseen_v92 base 0.1796 (T 0.0804, C 0.5767; parse 2053/2053).
  It leads the Track-3 soup on unseen_v92 by +2.14 Pass-1 points (CI +0.97..+3.36), against +6.66 for the v9.1 pair on
  unseen_v91. Track 2 ships it unless the A4 MLP-only 9B passes its gate (evaluation queued after that run's export).
- **S7 started (2026-12-07; styles fixed before any result):** the 3,328 MSV-ID grounded rows (2,010 box, 1,318 mask)
  are re-rendered from their source records at the stored geometry in an in-distribution control (overlay.py's own style
  sampler) and four untrained styles: white outline or contour (colour), red dashed outline or contour (line), cyan
  translucent fill of the box or mask (fill), yellow corner brackets or a yellow band just outside the mask (partial
  marking). Cost = Pass-1 accuracy of the control minus the style's, paired; A1 triggers if any style's overall cost is
  >= 5 points for soup_t3_08b_v92 (the 9B is reported beside it).
- **A5 prompt pool (inventory 2026-12-07):** for the v9.2 lineage the pool must avoid v9.2 SFT and the proxy's sources.
  Of 456 approved entries, 427 datasets are in v9.2 SFT (all 22 of v0_unseen among them), and unseen_v92's ten sources
  are ood_v1, ood_v2 and rxrx1_cell_type. What remains approved, local and unseen: kather2016_crc_textures (5,000 H&E
  tiles; same group as nct_crc_he_100k), osteosarcoma_tumor_assessment (1,091 H&E tiles), empiar_11759 (67 EM slices)
  and cbs_colocalization (30 simulated images); cenbi_leukoplakia, cholec80_cvs_critical_view, isic2017_task1_3 and
  pcst_cell_nucleus share images or archives with v9.2 SFT datasets. The pool's modalities (H&E, EM) do not occur in the
  proxy (MRI, CT, PET/CT, SHG and fluorescence microscopy, endoscopy), so A5 as registered cannot show its OOD bar on
  the proxy, and the first trigger now sits at its bar (+2.14 vs 2.0). Decision for the user: reserve some wave-1 or
  wave-2 datasets as A5 prompts instead of SFT, or drop A5 and give its GPU time to A1 (if S7 trips) and the waves.
- **Triggers read on the proxy (2026-12-06):** A5's first condition (9B leads the 0.8B by >= 2 points) is MET: +6.66
  points (CI 5.4..8.0; recomputed by an independent verifier); its second condition, the AdaOPD pre-check (128
  student samples scored by the teacher without the image, ~15 GPU-minutes), is still to run, so A5 is half-triggered.
  A2 (stock >= fine-tune - 0.5 point in >= 3 modalities) is not met (1 modality; the stock 0.8B parses only 14.5% of
  Pass-1 replies under the official parser). KD vs SFT on the proxy -0.57 (n.s.), consistent with section 7.

## 4. Needs approval (D3), with triggers fixed now
| # | Line | Trigger | Pass bar | If it fails |
|---|---|---|---|---|
| A1 | Overlay-robust grounded training: randomized overlay styles, overlay-described prompts, 10-30k marked-region rows; 2 data-order replicates | S7 trips | +5 pts on an unseen-style grounded holdout (CI excluding 0); other MSV-ID cells >= -0.5; Pass-2 parse 1.000 | drop |
| A2 | Forgetting-resistant fine-tuning: (a) update MLP gate+up only; (b) full SFT + 10% replay of stock Qwen3.5 answers on approved training images; 2 replicates each | on the proxy, stock >= fine-tune - 0.5 pt in >= 3 modalities | 0.235·ΔID + 0.765·ΔOOD >= +1.0 pt; ΔOOD CI excluding 0; Pass-2 parse 1.000 | drop |
| A3 | 2B on v9.1, 2 data-order replicates (~23 GPU-h) | none (needed for D6) | switch only if the trimmed 2B soup's dev S >= 0.985 x the 0.8B soup's AND the 2B leads on the proxy by >= 3 pts (CI excluding 0) | stay on 0.8B |
| A4 | Track 2: evaluation-only WiSE-FT sweep (stock <-> v9.1 9B, non-thinking), then a 9B SFT updating MLP gate+up only (~33 GPU-h) | sweep or A2 shows OOD gains | ΔOOD >= +2 pts with ΔID >= -1; Pass-1 parse >= 0.997; zero truncation | ship the v9.1 9B |
| A5 | Unseen-source distillation: on-policy reverse KL, approved images of datasets absent from SFT, full-context prompts; logit-level only | 9B leads the 0.8B by >= 2 pts on the proxy; AdaOPD check passes | ΔOOD >= +1.5 with ΔID >= -0.5 | drop |
| A6 | FFN prune 3584 -> 3072 -> 2560 + KD heal (width only; no depth, no ViT); idle GPUs only | GPUs idle | paired MSV + proxy loss below break-even (+1.1% S at 2560) | keep 3584 |

## 5. Coverage waves (D4), ordered by dev aggregates and benchmark lineage
- **Wave 1, open sets (register now, stamp, build by ~Dec 11):** Micro-Bench sources Wong 2022, Tang 2019, Nirschl 2018
  (public routes only; no MMBU author contacted); Plasmodium/Trypanosoma/Babesia smears; Chula-ParasiteEgg-11 (training
  zip only; user download, Zenodo refuses the server); TBX11K; BTXRD; HBFMID; Dataset for Fetus Framework;
  OpenOrganelle and CryoET Data Portal subsets; DMID-ESD (licence text to read).
- **Wave 2, permission or registration (by ~Dec 18, moonshot chain only):** ATLAS 2023 liver MRI, M&Ms-2 (extend the
  Nov 28 M&Ms permission), MyoPS, CMRxMotion, Polat otoscopy, KiPA22, ScopeMRI; the GMAI MRI/cardiac cluster in
  `coverage_gaps.md`. Each needs dedup against reference sets; test archives are never extracted.
- **Per-dataset bar:** user-stamped row; official training split (or the registry rule); reference-hash dedup clean;
  native labels checked against the dataset's documents; MSV-ID not lower by > 0.5 after adding (widened to 1.0
  point per pass by the user on 2026-12-10, before any model trained with the new data was scored).

## 6. Schedule
| Dates | Work |
|---|---|
| Dec 4 | D1-D8; S1-S5 and S8 running; merges; MSV for v9.1 |
| Dec 5-6 | S5 proxy ready; diagnostics on the proxy (stock vs fine-tuned 0.8B/2B/9B, 9B vs 0.8B gap); S6, S7; wave-1 stamps and builds |
| Dec 6-11 | A1-A4 arms (2 replicates each), Track 2 sweep; wave-1 builds; e-mail answers |
| Dec 9-10 | D6 (2B switch) and the Step-1 form |
| Dec 12 12:00 | Safe chain: v9.1 + extension 4 + wave 1 + passed same-weights gains (no KD stage; soup of data-order replicates) |
| Dec 15 | Safe candidate packaged: P recount, offline vLLM dry run, Pass-1 parse >= 0.997, Pass-2 1.000, one dev look not below v9.1 KD by > 1.52 base |
| Dec 12-20 | Wave 2; A5/A6 if triggered; moonshot chain design |
| Dec 21 12:00 | Moonshot chain: passed arms, wave-2 data, chosen size |
| Dec 24 | Moonshot candidate replaces the safe one only if every component passed its bar and one dev look is not below the safe candidate by > 1.52 base; then private-to-public upload with >= 48 h buffer, final form before Dec 31 |

## 7. Dropped and blocked
- **Dropped:** more logit KD from the same 9B (+0.0002); thinking or recite-then-answer (hurts perception at <= 2B;
  our robustness matrix moved +-0.001); ViT and depth pruning; curricula; rebalancing to hidden shares (-1.33 measured,
  rests on unverified counts); detection RL (<= +0.45 S; only if GPUs sit idle).
- **Blocked by rules, not options:** RadImageNet (user decision 2026-11-26); any setting chosen on dev (processor,
  vocabulary, overlay style, prompts); LLM or embedding judges inside RL; contacting MMBU authors for Micro-Bench data;
  umap-derived numbers.

## 8. Open compliance items
| # | Item | Interim rule |
|---|---|---|
| C1 | Source of MMBU_PLAN.md section 2's hidden-set counts (D8) | rank and weight nothing by them |
| C2 | Is text generated by our fine-tuned 9B "Apache-2.0 Qwen synthetic text"? | logit-level distillation only |
| C3 | Metadata convention: section 3 already makes the paper the only vocabulary source; which of its conventions applies to domain and specimen is asked in D5 | never use dev metadata |
| C4 | Stock Qwen3.5 card licences (Apache-2.0) before generating A2 replay text | confirm first |
| C5 | Soup ingredients and teachers | v9.1 lineage only |
| C6 | Processor, vocabulary, overlay and soup choices | chosen on MSV and the proxy; dev only to choose among finished checkpoints |
| C7 | Dev runs beyond checkpoint or dataset choice | diagnostics go to the proxy |
| C8 | RL rewards | deterministic only |

## 9. Expected value
Central estimate +3 to +4 S points (about +10% on 0.3602): ~1.5 from the same-weights tier, ~1.5 from one of the two
large arms, ~0.8 from the coverage waves. About +9 if both arms, the full sprint and a favourable metadata answer land.
These are estimates from our own anchors, sub-additive, and the safe candidate caps the downside.
