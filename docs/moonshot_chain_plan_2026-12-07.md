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
