# Moonshot chain plan (2026-12-07)

**Status (2026-12-11 00:40): Option S Track 3 DECIDED - soup_t3_08b_v93s REPLACES soup_t3_08b_v92** (gate
`scratch/coordinator/option_s/gate_v93s_t3/decision.txt`; every condition passed: S3' soup vs ingredients proxy +1.40
(CI +0.67..+2.13), MSV-ID -0.34 / -0.25, dev +1.12; replacement rule vs the v9.2 soup MSV-ID +0.49 / -0.06, proxy
+0.10 (CI -0.68..+0.93), dev 0.3820 vs 0.3782, parse 6702/6702 and 2586/2586, 16 per-dataset bars pass). Track 2 is
decided after the v9.3s 9B finishes (Dec 11).
**Track 2 DECIDED 2026-12-11 08:28 - sft_t2_9b_v93s_mlp REPLACES sft_t2_9b_v92_mlp** (gate
`scratch/coordinator/option_s/gate_v93s_t2/decision.txt`: MSV-ID -0.16 (CI -0.95..+0.63) / +0.13, parse 6702/6702 and
2586/2586, dev 0.4603 vs 0.4552 (+0.51 base); the proxy, information only, -0.24 (CI -1.75..+1.27)). Both tracks now
ship v9.3s models; the safe v9.2 packages (rc3) stay as the fallback.

**Status: the user stamped the 24 ready rows on 2026-12-07 and approved Option S the same day (answer 'yes').**
By Dec 10, items 2-6 of 'What I need from you' are settled: A5 dropped, the cholecseg8k rows closed with a near-miss
logged, the btcv_cervix_organs wording, the Step-1 form (team name Mithrl) and Option S. Still open: the held rows
(item 1), making jvv7/mmbu-user private (item 5), and the five user downloads. Until the user changes it, the rest of this plan is the
working plan.

**Dec 10 updates (user decisions in a question dialog, ~05:00).** A usage limit stopped every agent from Dec 7 16:30 to
Dec 10 00:30.
- The Option S cutoff moves to Dec 11 06:00.
- The DMID-ESD calibration bar is approved: recall >= 0.95 at >= 25% scale, <= 0.1% false matches.
- A5 is dropped.
- Track 2 ships the A4 MLP-only 9B. The user delegated the choice ('the choice that would maximize our chances of
  winning'). A4's pre-registered gate failed on its ID bar: MSV-ID -1.58 base points against the -1.0 bar. The MLP-only
  9B leads the full-SFT 9B on the unseen-source proxy (+3.27 base points; Pass-1 CI +2.09..+4.82) and on the one dev look
  (0.4552 vs 0.4329, +2.23).
- A1 failed its pre-registered bar (+0.61 points vs +5.0) and is dropped.
- Later on Dec 10 (by 06:08), before any v9.3s model existed: the MSV-ID bar of the replacement rule and the moonshot
  chain's per-dataset bar widen from 0.5 to 1.0 point per pass. The 76 cholecseg8k video24 rows are closed out of
  MSV-ID selection and logged as a near-miss. btcv_cervix_organs' card reads 'used under an approved exception (on
  file)'.
- Dec 10, question dialog opened ~08:25 and answered by ~11:50 (corrected 2026-12-11; first recorded as '~08:30'): DMID-ESD failed the approved calibration bar (recall 0.945 / 0.948 at 25% scale vs
  0.95; negatives 0.153% vs 0.1%; and 41% of its crops untraced), so it stays out of v9.3s. The user chose to redesign
  the check for the moonshot (not the recommended 'keep it out for good'). The four general tier-C texts of the card
  are reworded to cover the approved exception (heading 'Used with permission or an approved exception (tier C)'; legend
  and README 'permission or approved exception'; README reason 'the written permissions ...').
- Dec 10, ~12:40 (question dialog), before any v9.3s model was trained or scored: three gaps of the Option S rules that
  the gate's independent check found are filled (see 'Pre-registered gap rulings' under 'Option S execution details').

Drafted by the assistant. It turns decision D2 of `docs/strategy_update_2026-12-04.md` into a concrete schedule. Under
D2, the moonshot chain starts by Dec 21 12:00 and freezes on Dec 24. The moonshot candidate replaces the safe one only if
every component passed its bar and one dev look is not more than 1.52 base points below the safe candidate. Nothing here
changes a pre-registered rule.

## Where we are (Dec 7, 14:00)

- **Safe candidates are fixed.** Track 3 is soup_t3_08b_v92, the soup of three v9.2 data-order replicates (rule S3').
  Its rc2 package is rehearsed: P 729,738,304, offline vLLM 0.32.0 dry run with full parse. Track 2 is sft_t2_9b_v92
  (dev 0.4329) unless A4 passes tonight.
- **Same-weights levers are done.** S6 resolution and S6 vocabulary both failed (the ASCII trim stays). S7 tripped, and
  A1 is running, with its result expected early on Dec 8.
- **Coverage waves wait on stamps.** The ledger batch `docs/ledger_decisions/2026-12-07a.json` has 24 rows ready. Seven
  rows are held, each on a question in `docs/ledger_decisions/2026-12-07a_holds.md`. Nothing is downloaded before the
  stamp.
- **Wave 1 missed the safe chain.** D2's safe chain was meant to be v9.1 + extension 4 + wave 1. It ran early (Dec 6) on
  the frozen v9.2 data because the wave-1 rows were still pending. So wave 1 can now reach a submitted model only through
  a later chain.
- **Of the 24 ready rows, 19 are server-fetchable** right after the stamp: Tang/Wong, Tryp, DMID-ESD, Chaksu and PAPILA
  disc and cup, BTXRD, Chula-ParasiteEgg-11 (Hugging Face route), TBX11K, Fetus Framework, OpenOrganelle, CryoET and
  Nirschl. **Five need your own downloads**, because Zenodo refuses the server and ATLAS needs a login: AIR-LEISH,
  ERDES ×2, PTB thin smears and ATLAS 2023. The holds file lists them under 'Your own steps after the stamp'.
- The two post-stamp tools that were still missing (the Tryp test reference receiver and the DMID-ESD crop-check run)
  are being written now, so code does not hold up the builds.

## Option S: re-run the safe chain with wave 1 (recommended if you stamp by Dec 8)

- **Build (Dec 8-11):** agents build the 19 server-fetchable rows. Each needs a verified build, reference-hash dedup,
  MSV items and the per-dataset bar.
- **Freeze (Dec 11-12):** v9.3s = v9.2 + those rows, frozen with rows, sha256 and a GO file.
- **Chain (from Dec 12 12:00, D2's safe deadline):** the v9.2 recipe, three 0.8B data-order replicates plus the 9B.
- **Replacement rule, fixed now before any v9.3s data exists.** The v9.3s soup replaces soup_t3_08b_v92 only if all of
  these hold:
  1. MSV-ID (v1cu, common items) Pass 1 and Pass 2 are each not lower than the v9.2 soup by more than 1.0 point
     (amended by the user on 2026-12-10 by 06:08 from 0.5, before any v9.3s model existed: soup-to-soup training noise on
     MSV-ID is ~0.4-0.6 points, so 0.5 would reject a neutral wave 1 10-20% of the time; 1.0 matches S3' and A4).
  2. Every added dataset passed its per-dataset bar.
  3. On the proxy unseen_v92 (rows still unseen by v9.3s), the paired Pass-1 CI lower bound is >= -1.0.
  4. Parse: Pass 1 >= 0.997 and Pass 2 = 1.000.
  5. One dev look is not below the v9.2 soup by more than 1.52 base points.
- **Track 2:** the v9.3s 9B replaces the v9.2 one (or the A4 winner) on the same MSV-ID, parse and dev-look conditions.
- **Packaging:** on Dec 15, as already rehearsed.
- **Not in this re-run:** the five user-download rows, wave 2 and A1 go to the moonshot chain.
- **If the stamps come later than Dec 8:** wave 1 joins the moonshot chain only.

### Option S execution details (fixed 2026-12-07 15:15, before any v9.3s data and before the A4 and A1 results)

- **Rows:** the 19 server-fetchable rows of batch 2026-12-07a. A row enters v9.3s when its group passed independent
  verification, its compact cache is verified and its training_hold is lifted under the approved section 4 conditions
  (tang2019_test installed and the NA42 count for Tang and Wong; tryp_test installed for Tryp; the crop check and the
  whole-image check for DMID-ESD). The five user-download rows, wave 2, the held rows and A1 stay out of v9.3s.
- **Cutoff (moved by the user on Dec 10 to Dec 11 06:00, after the outage):** the v9.3s round (v9/EXTENSION_PROCEDURE.txt,
  steps 1-5b, then a freeze to sft/v93s with rows, sha256 and a GO file) starts when every row is ready or definitively
  held, at the latest Dec 11 06:00, with the rows ready by then.
  Rows not ready at the cutoff go to the moonshot chain. The freeze must land by Dec 12 06:00, so that the chain starts
  by Dec 12 12:00.
- **Track 3 candidate:** three 0.8B data-order replicates with the v9.2 recipe and code (SEED/DATA_SEED 42, 2, 3). The
  candidate is their soup or their best replicate, chosen by rule S3' exactly as for v9.2: proxy unseen_v92 on the rows
  still unseen by v9.3s, MSV-ID, parse. The candidate then replaces soup_t3_08b_v92 only under the replacement rule
  above.
- **Track 2 candidate:** the 9B on v9.3s with the recipe of the Track-2 candidate after tonight's A4 gate. If A4 passes,
  that is MLP gate+up only (TRAINABLE=mlp_gate_up); if it fails, full SFT. Either way, wave 1 is the only change.
  Applied on Dec 10: the Track-2 candidate is sft_t2_9b_v92_mlp (user decision above), so the v9.3s 9B trains MLP
  gate+up only (TRAINABLE=mlp_gate_up). The
  9B replaces the Track-2 candidate only under the same MSV-ID, parse and dev-look conditions.
- **Evaluation:** as for v9.2: dev cf3445eb (one look per candidate), MSV-ID strict_1205 (on the MSV-ID file as it then
  stands, the same for both sides of every comparison), and proxy unseen_v92.
  Applied on Dec 10: after the cholecseg8k close (items_f_f2 sha256 674df773, n 6,702; metadata_items_f2 n 2,586), the
  six baselines were rescored with the current scorer into `eval/<run>/strict_1210/` (soup_t3_08b_v92 P1 0.6977 / P2
  0.9775; sft_t3_08b_v92 0.7002 / 0.9790, _d2 0.6983 / 0.9802, _d3 0.7075 / 0.9797; sft_t2_9b_v92_mlp 0.7204 / 0.9808;
  sft_t2_9b_v92 0.7414 / 0.9844). The 0.8B runs' strict_1205 reports (Dec 6, 22:11-22:32) predate the Pass-2 matcher of
  the organizers' 2026-12-04 ruling (merged Dec 6, 23:24), so the strict_1210 numbers are the only valid baselines.
  Each comparison checks that both sides have the same n.
- **Pre-registered gap rulings (user, 2026-12-10 ~12:40, question dialog; before any v9.3s model was trained or
  scored).** The independent check of the Option S gate (workflow wf_7385cc1e-a3e) found three cases the rules leave open.
  The user chose the recommended fill for each:
  1. S3' fallback ('the best single replicate, chosen on MSV-ID and the proxy'): the replicate with the highest proxy
     Pass 1 (unseen_v92, rows still unseen by v9.3s) among the replicates within 1.0 point of the best replicate on both
     MSV-ID passes; if none qualifies, the highest proxy Pass 1 overall.
  2. S3' confirming dev look more than 1.52 base points below the ingredient mean: a failed S3' condition, so the soup is
     out and the best replicate (ruling 1) is the Track-3 candidate; it then still faces the replacement rule.
  3. MSV-ID or proxy items whose images the round's cross-check matches to v9.3s training images: excluded from both
     sides of every paired comparison, with the counts reported; if the cross-check gives no item ids, every item of the
     affected dataset is excluded. (Expected 0: the 16 rows share no source with MSV-ID or the proxy.)
  Also fixed by the coordinator before any v9.3s result: paired bootstrap CIs use 4,000 draws, as the S3' decision of
  2026-12-06 did; a proxy row whose source a v9.3s training entry shares counts as seen (none for the 16 rows).
  4. Tie-break for ruling 1 (user, 2026-12-10 ~15:25, question dialog; before any v9.3s replicate was scored): among
     replicates tied for the highest proxy Pass 1, the higher MSV-ID Pass 1 wins, then the higher MSV-ID Pass 2, then
     seed order 42, 2, 3 (sft_t3_08b_v93s, _d2, _d3). The dev set is never used to break a tie.
     CORRECTION (2026-12-11): the dialog for decision 4 was opened ~15:25 but answered ~23:04 (commit 9944be9 at
     23:04:59). By then the evaluation job had written the four v9.3s Track-3 dev aggregates (22:37-22:53) and was
     scoring MSV-ID; no v9.3s score had been read by the coordinator or the user, and the gate had not run. The
     decision was blind to the results, but 'before any v9.3s replicate was scored' is not accurate.

## Proposed content

| Component | Enters the moonshot chain if | Status |
|---|---|---|
| v9.3 data = v9.2 + the stamped wave-1/wave-2 datasets | stamped, built, verified; per-dataset bar (MSV-ID not lower by > 1.0 point per pass after adding; widened from 0.5 by the user on 2026-12-10, before any v9.3 model) | stamped 2026-12-07; wave 1 built (Option S) |
| A1 rows (overlay styles) | A1 passes its pre-registered bar | gate result ~Dec 8 |
| Track 2 recipe: MLP gate+up only (A4) or full SFT | A4 passes or fails tonight | gate result ~Dec 7 evening |
| A5 (unseen-source distillation) | your decision (recommended: drop; no usable unseen pool) | open |
| A6 (FFN prune) | idle GPUs only; small expected gain (+1.1% S at best) | not started |

Track 3: three data-order replicates of the 0.8B on v9.3 (seeds 42/42, 2/2, 3/3; the v9.2 recipe), soup by the same rule
as S3' (proxy unseen_v92 restricted to sources still unseen by v9.3, MSV-ID, parse), one dev look against
soup_t3_08b_v92. Track 2: the 9B on v9.3 with the recipe A4 selects, gate against sft_t2_9b_v92 on MSV-ID and the proxy,
then one dev look.

## Timeline (critical path: your stamps)

| Date | Step |
|---|---|
| Dec 8 | You run the stamp batch and answer the held rows you can. A1 result. Track-2 package (rc2_t2) of the A4 winner. |
| Dec 8-11 | Option S builds of the 19 server-fetchable rows. Your five downloads can come any time before about Dec 15. |
| Dec 10 | You submit the Step-1 form (draft: docs/step1_form_draft.md). |
| Dec 11-12 | v9.3s freeze; the safe re-run chain starts by Dec 12 12:00. |
| Dec 13-15 | Option S gates; final safe packages on Dec 15 (team name, image tag, dev examples). |
| Dec 12-18 | Wave 2, your five downloads, any held rows you answered, and the A1 rows if A1 passed. |
| Dec 18-21 | Moonshot chain on v9.3 (the latest start under D2 is Dec 21 12:00): three 0.8B replicates (~8 h, GPUs 0, 1, 2 in parallel), then the 9B (~12 h, GPUs 1, 2, 7). |
| Dec 21-24 | Gates (soup rule, MSV-ID, proxy, one dev look each), package, offline dry run in vLLM 0.32.0, identity checks, freeze; private upload, then public with >= 48 h buffer. |

Without Option S (stamps after Dec 8), wave 1 joins wave 2 and A1 in the moonshot chain, which can then start as soon as
its data is frozen (by Dec 21 12:00). If nothing new passes its bars, the safe candidates ship.

## What I need from you

1. The stamp batch (one command; read the holds file first), and answers to the held rows where you can: SPIDER gates and
   'merkel', HBFMID chain of title, ZN TB Roboflow page, Duke split lists.
2. A5: drop (recommended) or reserve some wave datasets as distillation prompts instead of training data.
3. MSV-ID hygiene: close the 76 cholecseg8k video24 rows out of selection after tonight's A4 gate (video24 is a
   Cholec80-CVS baseline test video since Nov 27); and whether to log it as a near-miss.
4. Model card wording for btcv_cervix_organs (an approved exception, not a data-owner permission): 'used under an approved
   exception (on file)' instead of 'written permission from the data owner (on file)'.
5. Team name, the Step-1 form by Dec 10, and making the HF repo jvv7/mmbu-user private.
6. Option S (a safe re-run with wave 1 if you stamp by Dec 8): yes or no.
7. Approval of this plan, or changes.

## v9.4 moonshot pre-registration

**v9.4 moonshot execution details (pre-registered 2026-12-16 01:08 CET, before the v9.4 chain started; nothing
here changes a rule).** The moonshot replaces a track's safe candidate only under D2 ('every component passed its bar
and one dev look is not below the safe candidate by more than 1.52 base points'), applied as follows. The pins block
at the end of this section is the machine-read part. The gate reads each pin there, once, as a whole line.

- **P-1 Baselines (coordinator decision 2026-12-13 ~20:00).** Track 3: soup_t3_08b_v93s. Track 2: sft_t2_9b_v93s_mlp.
  These are the safe candidates shipped since 2026-12-11 (release/FREEZE_SAFE_20261211.json); Option S replaced the
  v9.2 runs that lines 145-148 name.
  - MSV-ID: their reports on the closed MSV-ID files of 2026-12-10 (items_f_f2 674df773..., n 6,702;
    metadata_items_f2 f90ceac3..., n 2,586). The eval tag holding them is strict_1205; strict/ is empty. The files are
    `eval/soup_t3_08b_v93s/strict_1205/report.json` and `eval/sft_t2_9b_v93s_mlp/strict_1205/report.json`; their
    sha256 are pinned below.
  - Dev: their stored dev replies are rescored as v94base, with no inference, before the chain starts and so before
    any v9.4 look: `logs/dev_scores/<run>@cf3445ebef35.v94base.json`, sha256 pinned below. The v9.3s looks scored
    0.3820 and 0.4603.
- **P-2 Components [USER].** 'Every component passed its bar' covers the v9.4 data only. A1 and A4 are resolved, A5
  was dropped and A6 never ran. No other lever enters the moonshot chain: no recipe, size, vocabulary or processor
  change. The user's answer: 'yes', in the chat on 2026-12-14 at 04:37 CET ('1 A, 2 yes, 3 yes, 4 a, 5 yes and
  resume failed/stopped/unattended agents'), to question 3 of the coordinator's message of 2026-12-13 20:43 CET:
  'Moonshot bar, P-2: only the v9.4 data must pass its bar; Track 2's recipe isn't judged again'. So its pin line
  says data-only (it would say all-levers had the user disagreed). Under all-levers the gate would refuse Track 2,
  because A4 failed its own bar, and the safe 9B would stay.
- **P-3 MSV-ID bar.** Each pass is not lower than the baseline by more than 1.0 point (the user widened it on
  2026-12-10). It is read jointly for all added rows, as Option S Step B (1) did, with no per-dataset MSV ablation.
- **P-4 Track 2 and the proxy [USER].** Plan line 147 gates Track 2 'on MSV-ID and the proxy', but Option S made the
  proxy information only for Track 2. The user chose (a), answering '4 a' in the chat on 2026-12-14 at 04:37 CET
  (the message quoted in P-2) to question 4 of the coordinator's message of 2026-12-13 20:43 CET: 'Track-2
  unseen-source proxy, P-4: (a) information only, as in Option S, or (b) a hard bar of CI lower bound >= -1.0'
  (quoted here with ASCII signs). The two options as drafted:
  - (a) information only, as in Option S (pin value info);
  - (b) a bar: the paired Pass-1 CI lower bound, on the proxy rows still unseen by v9.4, is >= -1.0 against
    sft_t2_9b_v93s_mlp (4,000 paired bootstrap draws, seed 2, the computation of Step B (3)). If the proxy cannot be
    scored, Track 2 is refused and re-run after the remedy, not decided (pin value bar).

  For context: the v9.3s 9B read -0.24 (CI -1.75..+1.27) against the v9.2 9B, which would fail (b).
- **P-5 Step A for Track 3.** S3' and gap rulings 1-4 apply within v9.4 exactly as within v9.3s. The tie-break seed
  order is sft_t3_08b_v94, sft_t3_08b_v94_d2, sft_t3_08b_v94_d3 (seeds 42, 2, 3). Bootstraps use 4,000 draws.
- **P-6 Dev looks (coordinator decision 2026-12-13, confirmed reading).**
  - DEV_MODE is 'all', as in v9.3s. The eval job takes one look per run: the three replicates, the soup and the 9B.
  - The unchanged gate reads the replicates' dev aggregates mechanically where its rules need them: as the ingredient
    mean of S3' condition (4) (gap ruling 2), and as Step B (5)'s look if gap ruling 1 picks a replicate.
  - No person reads any v9.4 dev number before both track decisions.
  - Each dev look runs only after its track's MSV-ID and proxy blocks succeeded; otherwise the eval job aborts and
    takes no look. 'Succeeded' means that what the gate reads is there and complete for every run of the track:
    both MSV-ID labels with every row predicted, no prompt waiting for the judge, no failure logged in the block,
    and proxy predictions for every row.
  - The baselines' looks are the v94base rescore (P-1). eval/ stays the rescore's tree (pinned below) on registry-v1
    and in the dev checkout until the last v9.4 look. No commit may touch eval/ in that time, even one that is
    later reverted. The eval job takes no look otherwise.
- **P-7 Data.** The row list is fixed by the round at the 2026-12-16 12:00 cutoff, or earlier once every candidate
  is READY or definitively OUT. Each SPIDER organ is its own row. Nothing joins after the cutoff, and there is no
  second v9.4 round after any v9.4 result. Per-row decisions:
  - ATLAS im29/im52 are excluded (coordinator decision of 2026-12-13).
  - DMID enters only if the user lifts its hold before the cutoff.
  - ZN TB enters with the Roboflow export, or with the addendum's fallback (about 54 images left), or not at all. It is
    READY only with more than its 530 cross-version ids in training_exclude, or an 'exclusion_applied' record.
  - PTB enters only if it is verified by the cutoff.

  The READY list (scratch/v94_prep/round/ready_ids.txt, sha256 pinned below) was fixed by the round on 2026-12-15 at
  21:02 CET, before the cutoff, once every candidate was READY or definitively out: air_leish_infected_macrophages,
  erdes_rd_diagnosis, erdes_macular_status, atlas2023_liver_tumor, dmid_esd_object_class, spider_histai_thorax,
  spider_histai_breast, spider_histai_colorectal, spider_histai_skin, zn_tb_sputum_bacilli, ptb_thin_smear_parasites
  and radimagenet_vqa_ct_mri_pathology (12). Every dataset with rows in sft/v94 and none in sft/v93s is on it. Outcomes:
  the user lifted DMID's hold on 2026-12-14 at 04:37 CET; ZN TB has 748 ids in training_exclude and an
  'exclusion_applied' record; PTB was verified; radimagenet_vqa_ct_mri_pathology joined under the RadImageNet-VQA
  exception of docs/compliance.md section 5 (approved by the user on 2026-12-15); duke_breast_mri_breast_fgt_vessels_3d
  is definitively out (no split lists and no stamp by the round).
- **P-8 File drift.** If the round's close changes v1cu items_f_f2 or metadata_items_f2, both baselines' stored
  predictions are rescored on the closed files first. The gate then runs with `--expect-items-sha` values that the
  overrides pin of the pins block lists, and no others. If unseen_v92's filtered files change, option_s_gate's
  'manifest froze' remedy applies, with `--expect-proxy-sha` values from the same pin. The wrapper accepts only these
  values. The pin says none unless such a value was recorded here before the chain started.
- **P-9 Gap ruling 3's input.** The input is `v9/msv_xcheck_new_v9_ext6.json` (counts only; sha256 pinned below).
  Every item of a dataset with a count above 0 leaves both sides of the comparison.
- **P-10 Per-dataset bars.** `scratch/coordinator/moonshot_v94/per_dataset_bars_v94.json` is written from the round's
  verified evidence (`per_dataset_evidence_v94.py`) before the chain (sha256 pinned below). It holds exactly the
  datasets with rows in sft/v94 and none in sft/v93s, each 'pass'. Track 3 uses it in Step B (2). The wrapper also
  applies it to Track 2: a missing file, a missing dataset or a failed bar means no replacement.
- **P-11 Mixture.** Every v9.4 row enters at scale 1.0 by the v8 rules, except radimagenet_vqa_ct_mri_pathology at
  dataset_scale 0.5, as its entry proposes (the scale ruling at P8: coordinator ruling of 2026-12-15 20:57 CET, before
  any v9.4 build, recorded in scratch/v94_prep/evidence_v94.json; at 1.0 this one tier C source would give about as
  many rows as the four SPIDER organs together). SPIDER's rows enter under the per-class quotas without reweighting.
- **P-12 Seeds and recipe.**
  - The 0.8B runs use SEED/DATA_SEED 42/42, 2/2 and 3/3, LR 2e-5, ZeRO-2, 2 epochs and SAVE_STEPS 1000, on GPUs 0, 1
    and 2.
  - The 9B uses SEED 42 and DATA_SEED 42 (the defaults), TRAINABLE=mlp_gate_up, LR 1e-5, ZeRO-3, 2 epochs and
    SAVE_STEPS 500, on GPUs 1, 2 and 7.
  - The code is registry-v1 at make_chain time. The recipe code must equal 9573b62.
- **P-13 Failures and time limits (as drafted; coordinator decision 2026-12-13 ~20:00).**
  - A failed stage is resumed once from its last checkpoint with the same seeds and the same number of GPUs, using
    `resume_stage_v94.sh`. A stage stopped with the chain's driver by a signal is resumed the same way. After a reboot
    or SIGKILL, the manual procedure in that script's header applies.
  - If Track 3 does not have three exported replicates by Dec 22 18:00, the Track-3 moonshot is abandoned and the safe
    package ships. There are no two-ingredient soups.
  - If the 9B is not exported by Dec 23 06:00, the Track-2 moonshot is abandoned.
  - The latest chain start stays Dec 21 12:00 (D2).
  - The gate checks these limits from the marker times in the chain log, and refuses a track that missed them.
- **P-14 Packaging is mechanical.** A replacing Track-3 candidate is packaged as rc3 was: ASCII trim from the v9.4
  corpus, P recount, identity check against the untrimmed model, vLLM 0.32.0 dry run and validate --final. The card's
  licence lines are recomputed. Nothing in packaging can change the decision.
- **P-15 Independence (as drafted; coordinator decision 2026-12-13 ~20:00).** Each track is decided once, in its own
  gate call. A failed track is not retried with other data, seeds or rules after a v9.4 result exists.

Already fixed and restated here: the thresholds (MSV-ID -1.0 point per pass, proxy CI lower bound -1.0, parse 0.997
and 1.000, dev -1.52 base points), 4,000 bootstrap draws, the evaluation sets (dev cf3445eb with field judge
181d6187468b / 4682e74ec0e5; MSV-ID 674df773... / f90ceac3...; proxy unseen_v92, frozen 2026-12-06 15:02, 2,053 Pass-1
and 224 Pass-2 items), and the rule that dev never breaks a tie.

Pins (the gate reads these lines and nothing else; P-4's answer, P-2's answer, then the pinned files):

```
T2_PROXY_RULE=info
P2_COMPONENTS=data-only
PER_DATASET_BARS_SHA256=d9294fef701b98c50a452d2a4e141d34870a1ab1ec062d25b1204876c4ce772a
BASELINE_MSV_REPORT_T3_SHA256=138581d22763dc6556592ecaebc1944c389005f95f1c7124435c58b7b1818b55
BASELINE_MSV_REPORT_T2_SHA256=ccd244d36ce393d5e4d3415717c4c024b67c9a576fc1186bc404e1e116dc4e42
BASELINE_DEV_AGG_T3_SHA256=2f41af878373442757f4ace5d4a428044fc4c6219ee5bc87ffc083710f85c85b
BASELINE_DEV_AGG_T2_SHA256=1112a877b871c122ce15074264e8d7021bb1118c25f4f391c69bca630f0027c9
READY_IDS_SHA256=da13c0e7325c608c7aacd7724ce4e521399ec4a9b12907a241c073d6addf2146
PROXY_VERDICTS_SHA256=68bfba4eef64ed12b1e706cedc334c73018a5db4da1e8d0f0386e31d12bdb58e
XCHECK_SHA256=ed05f63057d4c0bc16bc5fee4ff2f8afe49effe8894b31b090bcb09139530b19
EVAL_TREE=104662d780e684562f71444668b191c5e8f4dc17
PREREG_EXPECT=none
OPTION_S_GATE_SHA256=8791e1490318476006e58080a26072cd2b91b1acf5c4a093425537950cd62ce8
```

## v9.4 outcome (appended 2026-12-17; the record above is unchanged)

This section reports results and changes no rule. The gate reads the record (lines 179-305) at e52269e, not this
file as it stands now. Numbers: each gate's decision.txt (scratch/coordinator/moonshot_v94/gate_v94_t2 and
gate_v94_t3) and feature_list.json feat-027.

- Track 2, decided 2026-12-16 20:38 (gate_v94_job.sh t2 0): sft_t2_9b_v94_mlp REPLACES sft_t2_9b_v93s_mlp. STATUS
  DECIDED: every condition computed, no open case.
- Track 3, decided 2026-12-17 16:55 (gate_v94_job.sh t3 0, parts A B): Step A picks the soup soup_t3_08b_v94, and
  Step B: soup_t3_08b_v94 REPLACES soup_t3_08b_v93s. STATUS DECIDED: every condition computed, no open case.
- Each track was decided once (P-15). P-13's limits were met: the three 0.8B replicates exported on 2026-12-16 at
  09:36-09:57 and the 9B at 19:55. P-6's restriction ended with the second decision.
- User rulings of 2026-12-17 15:12 and 16:54: an answer whose local-judge output is still unparsable after the
  192-token retry counts as not correct. Neither ruling changes a decision. The first ruling's item is an MSV-OOD
  item, not MSV-ID (corrected 18:20), so it changed no gate number. Records, under /home/prachh/work/mmbu:
  eval/sft_t3_08b_v94/strict/RULING_20261217.txt and eval/proxy_unseen_v92/RULING_v94_t3_20261217.txt.
- gate_v94_job.sh's gpu_empty3 returned 1 after three good GPU readings, so it stopped the gate job before any
  judging (Track 2 at 20:26 and 20:29, Track 3 at 15:54). For each track the job's own judge() code then ran by hand
  on GPU 0, and the job's re-run judged nothing more (P-15). The function was fixed after both decisions
  (2026-12-17), with a regression test.
- Both gate runs were re-checked independently (workflow wf_6627838e-90b): a recomputation from the stored
  predictions, verdicts and dev aggregates, and a re-run of the pinned gate code, confirm both decisions.
  --check-anchors and --check-prereg exit 0.
- Packages per P-14: release/rc4_t3_08b_v94_ascii (P 729,738,304; the v9.4 ASCII trim keeps the same 127,961 tokens)
  and release/rc4_t2_9b_v94_mlp (P 9,409,813,744). Both pass validate --final with 0 errors and the vLLM 0.32.0 dry
  runs (P1 1000/1000, P2 600/600). They are frozen read-only in release/FREEZE_FINAL_20261217.json (2026-12-17
  18:17), with the safe v9.3s packages of release/FREEZE_SAFE_20261211.json as fallbacks.
- 2026-12-18: the model cards were re-generated so that they match the corrected final-form texts (user decision 15:57).
  They now state entries against distinct datasets, the known overlap with MMBU (brief rule 6) and where the answers
  come from. The packages were re-frozen as release/rc5_t3_08b_v94_ascii and release/rc5_t2_9b_v94_mlp
  (release/FREEZE_FINAL_20261218.json). Only README.md and TRAINING_DATA.md differ from rc4. The models, the decisions
  and the record above are unchanged.
