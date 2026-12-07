# Moonshot chain plan (PROPOSAL, 2026-12-07; for the user's approval)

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

## Proposed content

| Component | Enters the moonshot chain if | Status |
|---|---|---|
| v9.3 data = v9.2 + the stamped wave-1/wave-2 datasets | stamped, built, verified; per-dataset bar (MSV-ID not lower by > 0.5 after adding) | waits on your stamps |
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
| Dec 8-9 | You run the stamp batch (and answer the held rows you can). A1 result. Track-2 package (rc2_t2) of the A4 winner. |
| Dec 9-13 | Agents download and build the stamped datasets (one verified worktree per group), with MSV items, reference-hash dedup and the per-dataset bar. |
| Dec 10 | You submit the Step-1 form (draft: docs/step1_form_draft.md). |
| Dec 14-15 | v9.3 freeze (rows, sha256, GO file), init, merge. Final safe packages (team name, image tag, dev examples). |
| Dec 15-18 | Moonshot chain: three 0.8B replicates (~8 h, GPUs 0, 1, 2 in parallel), then the 9B (~12 h, GPUs 1, 2, 7). This is earlier than D2's latest start of Dec 21 12:00, which leaves a buffer for one retry. |
| Dec 18-20 | Gates (soup rule, MSV-ID, proxy, one dev look each); replace or keep the safe candidates. |
| Dec 20-24 | Package, offline dry run in vLLM 0.32.0, identity checks, freeze; private upload, then public with >= 48 h buffer. |

If stamps arrive after Dec 11, the chain still starts by Dec 21 12:00 with whatever is built and verified by then. If
nothing new passes, the safe candidates ship.

## What I need from you

1. The stamp batch (one command; read the holds file first), and answers to the held rows where you can: SPIDER gates and
   'merkel', HBFMID chain of title, ZN TB Roboflow page, Duke split lists.
2. A5: drop (recommended) or reserve some wave datasets as distillation prompts instead of training data.
3. MSV-ID hygiene: close the 76 cholecseg8k video24 rows out of selection after tonight's A4 gate (video24 is a
   Cholec80-CVS baseline test video since Nov 27); and whether to log it as a near-miss.
4. Model card wording for btcv_cervix_organs (an approved exception, not a data-owner permission): 'used under an approved
   exception (on file)' instead of 'written permission from the data owner (on file)'.
5. Team name, the Step-1 form by Dec 10, and making the HF repo jvv7/mmbu-user private.
6. Approval of this plan, or changes.
