# Amendments to docs/overhaul_addendum_newdata_2026-12-21.md after its approval

None of these edits the addendum's text, so its rule-sections fingerprint (sha256 of sections 5-6,
73e012fc2695cb23045aa892e4cdcbe496a62e44e67b9a101f6ae21f62344294) is unchanged. Each entry quotes the user and the
question it answered. Written by the coordinator agent.

## A1. Agent cap lifted (user, 2026-12-21 15:33:09 CET: "yes, lift the cap")
- The question it answered (coordinator, about 15:31): "Should I lift the 5-agent cap to get batch a about an hour
  sooner?" It came with a statement of the trade-off: sooner stamps, but a higher risk of a usage-limit pause of the
  agents.
- Lifted: "At most five new-data agents work at once" (NA-12) and "At most five new-data agents at once, the prep agent
  included" (section 3.8).
- Unchanged: the rest of NA-12 (F1, G5/V and X work first; the usage-limit tripwires; every GPU rule), one dataset per
  registrar, and the independent audit of every registration.

## A2. Stamp batches close as soon as they are ready (user, 2026-12-21 15:19:40 CET: "asap as possible for the stamps")
- The question it answered: NU5, "Can you run the stamps at about 20:00 and 22:30 tonight? If not, which times work
  tonight and tomorrow?" The coordinator reads the answer as: the user stamps as soon as each batch is ready.
- Batch a closes as soon as tier 1, the probe and tier 2 are registered, audited and merged, instead of at the later of
  Mon 19:30 and A + 4.5 h. Batch b closes as soon as tier 3 and the alternates (and any GMAI-sweep survivors) are
  registered, audited and merged, instead of at the later of Mon 22:00 and A + 7 h.
- Unchanged: two stamp batches; the alternates and the GMAI-lineage sweep keep their condition (tiers 1-2 audited by Mon
  19:00 or A + 4 h); sweep survivors are stamped only if registered, audited and merged when batch b closes; the READY
  cutoff of NA-14 (max(Tue 22 15:00, stamp slot 1 + 12 h), at the latest Wed 23 05:00).

## Facts recorded with the approval (not amendments)
- The probe ood_v3 is GIED alone. ASOCT-MSDC is tier C: its v1 Data Usage Agreement bars redistribution
  ("3. No Redistribution"). The ledger drafter's option (b) applies, so it is not registered and the anterior-segment
  OCT cell is blind.
- FNC v2 has an official trainval/test split (v2 paper), so it is an official-split entry, and NU3 does not apply to
  it.

## A3. GMAI-lineage licence sweep held for the user (coordinator, 2026-12-21 15:41 CET)
- Why: a side agent's note, forwarded by the user at about 15:40, pointed out three things:
  - the sweep reads the source list of the GMAI benchmark that configs/denylist.yaml names (a never-use benchmark);
  - its rationale is that such sources are more likely to be hidden-test sources;
  - the sidebar summary the user approved did not list it.
  CLAUDE.md's escalation rule says that anything which could look like test-set discovery stops and goes to the user.
- What changed: the intake workflow was stopped at 15:41 and relaunched without the sweep (newdata-intake-v3, run
  wf_877dcde4-f2f). No sweep agent had started, and that benchmark's paper was not read. Registrars are told never to
  read or use it.
- Default: the sweep does not run. It runs only if the user explicitly asks for it. Dropping it only removes optional new
  data (section 8.4 item 1).
- Unchanged: the three alternates (LungHist700, SEE-AI, APCData). They were chosen without benchmark lineage and keep
  their condition (tiers 1-2 audited by Mon 19:00).
- Confirmed by the user at 15:43:42 CET: "keep it off". The sweep is dropped from this wave.

## Record of 2026-12-22 02:06 CET (rules applied, not amended)
- Two usage-limit stops of agent work: 2026-12-21 about 15:50-19:10 (3 h 20 min), and 20:53:44-02:00 (5 h 7 min). In the
  second stop the limit itself was lifted at 00:10, but no agent worked until 02:00.
- NA-12: "A pause of agent work shorter than 4 hours only pauses the wave. A usage-limit stop of 4 hours or more before
  the first stamp drops tier 3, the alternates and the GMAI sweep". The coordinator reads the second stop as 4 hours or
  more, so **tier 3 is dropped** (BM-BronchoLC, ROP, UWF, FNC v2). The user was told and can overrule this reading. The
  registrations stay on their branches (nd-rop 5d5bf29 and nd-uwf a31d03e finished; nd-broncholc and nd-fnc unfinished).
- The alternates had already dropped by their own condition (tiers 1-2 not audited by Mon 19:00).
- Still two stamp batches. Batch a holds the entries that had passed audit at 02:00: DERM12345 and the three Kromp ids.
  Batch b holds UAAL, GastroHUN, the GIED probe, BBBC041, Arvaniti and MILK10k, as soon as they pass.
- Hook check (plan section 12 item 3): from the main ledger plus the worktrees directory, mmbu_ledger_tier.py prints "A"
  for the pending row derm12345_main_class. No image was opened.
- 02:27 CET: GIED is held out of stamp batch b (docs/ledger_decisions/newdata_v96_2026-12-21_b_notes.md, point 1): it
  probably re-releases images that were public before 2026-06-04 under a no-derivatives licence, and this cannot be checked.
  Unless the user stamps it separately, OOD_V3 = ABSENT and NA-4's zero dev margins apply.

## Clarification of 2026-12-22 (not a rule change): the word for X's pass
- The addendum writes "X's record is ADOPTED" (sections 5.1, 5.4 and 5.5; NA-3, NA-12, NA-14). The MoE gate that decides
  X never writes ADOPTED: a pass is `"status": "PASSED"` in its final record,
  /home/prachh/work/mmbu/eval_moe/gate/X/final.json (moe-route, tools/moe/moe_gate.py).
- So for X, ADOPTED in the addendum means the word PASSED in that final record: with it, no N3 run is launched and N3 is
  ABANDONED. LOOK_AUTHORIZED in X's prelook record is not a pass and not yet a decision.
- Written before X's decision; nobody had read a statistic of X. The addendum's text and its fingerprint are unchanged.
  The stage-1 pins hold the word and the record paths (X_PASS_WORD, X_PRELOOK, X_FINAL in tools/v96/PINS.txt).

## Coordinator rulings at the stage-1 merge (2026-12-22 02:30 CET; before any v9.6a row exists)
- **NS gates N2 (NS_N2_GATES=yes).** Section 5.3 makes NS a bar for N2 only if its false-veto rate for a single 9B run is
  at most 5%, and names no estimator. The estimator is item resampling within each slice over the 6 ordered pairs of the
  three v9.4 9B runs: 2.99% (scratch/v96_prep/ns_n2/ns_n2.json). The independent check got 2.97% with it, 3.38% in the
  form of the NI formula and 0.14% in NB3's normal form.
  - Contrary result: NB3's form with Student t and 2 degrees of freedom gives 5.46%, and the other t versions up to 14.8%.
  - Why yes: none of the 6 pairs actually fails, most estimators are under 5%, and "yes" is the stricter choice. It can
    block an adoption and can never help one.
- **X's outcomes.** PASSED is the addendum's ADOPTED, whatever designation follows: N3 is then abandoned unread.
  NOT_PASSED, DROPPED, NO_MOE and ABANDONED, in final.json or in a prelook.json that ends the decision, each mean that X's
  record exists and X is not adopted. LOOK_AUTHORIZED without a final record means that X is still due.
- **N3's GPUs** are 0, 1, 2 and 7 (NU7 = no). The Wed 23 17:30 rule for GPUs 3-6 has no effect.
- **Stage-1 check:** PASS (scratch/v96_prep/verify/stage1_pins.md). Its remaining items go to stage 2: pins.py refuses a
  repeated or malformed mixture scale line and ABSENT in text keys, and is itself pinned; the judge snapshot and the
  non-thinking template are pinned; the gate re-hashes rc5's two dev aggregates and copies the stage-1 block into its
  records, so that a changed filled pin is refused.
- **NA-2, "byte-identical and in order (G-ROWS)"** (2026-12-22 02:32 CET, before any v9.6a row exists). Section 4.1 rules
  out a new assembler, and the pinned one (train/prepare_data.py) shuffles all rows with seed 0, so adding rows moves every
  line. NA-2 is therefore read as its own gate checks it, as in the v9.3s and v9.4 rounds: every one of the 950,900 rows
  of sft/v94 is present once and byte-identical, matched by sample_id, and the only other rows are the new entries'. The
  line order is the pinned assembler's. This changes no bar and no decision: training draws rows in a random order.
- **Sizing and the minimum wave** (2026-12-22 03:00 CET, before any wave entry has a cache; readings of section 3.7, NA-13
  and NA-14, no value changed):
  - Kromp's three entries share one scale, the largest at which their planned rows together are at most 3,000.
  - DERM12345 and MILK10k share one scale, the largest at which all planned rows of both entries together are at most
    1,364. (Corrected on 2026-12-22 at 05:42 CET, still before any wave entry has a cache. The first wording counted only
    their dermoscopy rows. Section 3.7 says "DERM12345 + MILK10k <= 1,364 new rows", which is what plan_v96.py and
    per_dataset_evidence_v96.py count, and it is the stricter reading.)
  - NA-14's minimum wave counts datasets, not entries, so Kromp's three ids count once. An entry whose planned or final
    rows are below 300 is dropped (NA-13 (a)) and does not count.

## Coordinator rulings on the stage-2 contract (tools/v96/INTERFACES.md section 10; 2026-12-22 04:05 CET, before any v9.6a row exists)
- **The defaults in brackets are accepted** for OP1-OP8, OP10, OP12-OP15. OP1 follows section 4.2 ("the first four runs in
  seed order 42, 2, 3, 4 that exported"). OP6 and OP10 are the stricter readings.
- **OP9, the 8.8-hour launch rule on GPUs 0, 1, 2 and 7: kept as built.** An N3 run starts only if it can be exported by
  N3's decision moment (Thu 24 12:00), or by Fri 25 08:00 while fewer than four runs can. It only skips runs that could
  not count, and it does not change which exported runs count.
- **OP11:** the packaging chains are armed with DEV_EXAMPLES_OK=1, by rc6's route, only after an ADOPTED record.
- **OP16:** how many ISIC 2016 test ids remain in training is counted before the forms are filled. The sentence goes into
  Texts A and B, as NU16 says.
- **M1:** the gate's reading is accepted (valid when nothing is unreadable and there is no reference hit; items matching
  training leave both sides). A copy of verify.json in the round folder is what gets pinned.
- **pkg/hub.py** in place of package.hub_upload is accepted: private repo only, never created, stale files stop the upload.
- **Two guards added to the round by its second reader are confirmed** (2026-12-22 05:55 CET; RUNBOOK96.md sha256
  a2386a0215da): WAVE CANCEL refuses once V96A_VERIFIED.json exists, because a training may already read sft/v96a; and
  step 5b stops if any MSV file other than new_v9_ext7 would change. Both only stop more.

## Record of the stamps (2026-12-22)
- The user stamped both batches at 10:50:52 CET (9 rows, 7 datasets; commit "Stamps: batches a and b (user)"). GIED was not
  stamped: the probe ood_v3 is ABSENT unless that changes before the first N export is scored.
- NA-14: the READY cutoff is therefore 2026-12-22 22:50:52 CET (first stamp + 12 h). If every stamped entry is READY or
  finally dropped before then, the GO may be given at once, because nothing else can join.

## User rulings on two entries (2026-12-22 11:07:32 CET: "yes to both, train on BBBC041's list and continue UAAL")
- The question they answered (coordinator, 2026-12-22): "Shall I train on BBBC041's own training list, and continue with UAAL after
  fixing that check?", with the facts below and a recommendation of yes to both.
- **BBBC041, question 3a: yes.** The archive's own training.json (1,208 of its 1,328 images) counts as the release paper's
  training part. Nothing in the archive, the page or the papers says which images are the paper's time-course holdout.
  The 120 images that training.json does not list (exactly the .jpg files) and test.json are never fetched or opened. The
  basis is disclosed as this ruling.
- **UAAL, NA-10: yes, continue.** Versions 1 and 3 both define a train/val split by their folder names. Their check stopped
  before any training list was requested, because version 1 has an extra images/ folder and version 3 a stray lock file, so
  the one attempt at reading the lists is not used up. The check is changed to accept those two differences, with tests, and
  then each list is read once. If one cannot be read then, UAAL is not READY.
- **UAAL, same frames across versions: yes** (user, 2026-12-22 12:21:03 CET: "yes to both, keep UAAL and allow one improved
  MoE model"). Same-named images are the same images in versions 1, 3 and 4, although version 4 renamed three categories, so
  the earlier-version comparison's result of 0 exclusions stands. Evidence shown to the user: all 2,683 names are training
  names of both older versions with the same frame size, and 2,639 images share a box with identical coordinates.
- **X is decided: NOT_PASSED** (2026-12-22 12:18:13 CET). N3 is not launched while the user's decision about X is open.
- **X PASSED its dev look under the user-approved exception** (2026-12-22 12:58:34 CET; docs/overhaul_addendum_larger_2026-12-22.md
  section 5 on registry-v1). For this wave that is the addendum's ADOPTED: **N3 is dropped**, no N3 run is launched and none of
  its numbers is read. N2 goes on.

## A4. The dataset list closes at 15:00 (user, 2026-12-22 13:06:58 CET: "yes, go ahead with the five datasets at 15:00")
- The question it answered: "if Harvard Dataverse isn't back by 15:00, may I drop DERM12345 and Arvaniti and go ahead with the
  five finished datasets?" Harvard Dataverse had been down worldwide since about 11:00, so nothing of either could be
  downloaded.
- NA-14's READY cutoff (22:50:52) is therefore replaced by 2026-12-22 15:00:00 CET for this wave. The GO lists the entries that
  are READY then: Kromp x3, BBBC041, GastroHUN, MILK10k and UAAL. An entry that is not READY at 15:00 is dropped. This only
  removes new data. The stage-1 pins were checked before 03:00, more than 3 h before this cutoff.

## A5. All nine entries are READY before the cutoff (coordinator, 2026-12-22 14:45 CET)
- Harvard Dataverse answered again from about 14:20. Arvaniti was built at 14:33 and DERM12345 at 14:38. Both passed their
  independent check by 14:42 and are merged (3de626e, d28d520). A4 drops an entry only if it is not READY at 15:00, so both
  stay. The list is complete (7 datasets, 9 entries) and closes now (A2).
- **Arvaniti's holdout units, accepted.** The stamped line says "holdout 0.08 by TMA spot". In TMA 199 neighbouring cores very
  probably belong to one patient, so the build groups by row pair there, by grid column in TMA 204, and by spot in TMA 111. The
  wider groups can only separate training from holdout more strictly. Source, licence and use=train are unchanged. The user
  confirmed it on 2026-12-22 14:55:19 CET: "keep the larger holdout groups for Arvaniti".
- **Full test run.** The last full pass is 789c1f9 (6,713 passed, logs/init_v96_ci_go.log). The pass on the GO tree
  (logs/init_v96_ci_go2.log) runs beside the round's read-only steps 0 and P0-P7. Nothing is written under v9/, sft/ or msv/
  before it is green; if it fails, the round stops there.

## A6. N2 may have at most 5 truncated replies on our own sets (user, 2026-12-22 15:45:08 CET: "yes, approve the 27B rules and keep GPUs 3-6 until Thursday")
- The question it answered: "Do you approve these rules for the 27B, including the two looser limits, and keeping GPUs 3-6 until
  Thursday 12:00 at the latest to score it and possibly train a second one?" The rules are LA-1 to LA-8 in
  docs/overhaul_addendum_t2_27b_2026-12-22.md (registry-v1; approval recorded in 0b7610a, the gate's readings in 91b598a). LA-2 ends:
  > "The limit of 5 truncated replies also applies to N2 on the same sets."
- **What it replaces.** Section 5.3's NB5 for N2 demanded zero truncated replies on the established sets. The addendum's text and its
  fingerprint are unchanged; for N2 this entry takes the place of that one limit.
- **When.** No N2 result existed: N2 had not been trained, v9.6a was not frozen yet, and N_GATE was still TO_FILL. The limit was
  loosened after another model (X, Track 3) had failed the zero limit with one truncated reply; LA-8 discloses that.
- **Reading, the same as the 27B's gate** (tools/t2_27b/gate27.py on t2-27b, READINGS 4 and 5; the "Approval" section of that addendum):
  - The sets are MSV-ID, MSV-new (ext5 and ext6) and the proxy (unseen_v92), Pass 1 and Pass 2, and the counting slice M1: 14,204
    replies, LA-2's "about 14,200". Every reply counts, before any item leaves a comparison. 5 in all pass, 6 fail.
  - M1's replies did not count in N2's NB5 before; now they do. So N2's decision needs its complete M1 predictions (the scoring job
    makes them). M1's accuracy stays reported only.
  - The limit excuses no Pass-2 reply that does not parse. On MSV-ID any such reply fails the 1.000 bar, as before. On ext5, ext6 and the
    proxy a truncated one that does not parse fails, as before (it failed as a truncated reply).
- **Unchanged in NB5:** the parse bars (on MSV-ID, as section 5.3 has them), no grader-directed string on MSV-ID, MSV-new and the proxy,
  and the clause for ext7 and ood_v3 (no more than the comparator's own count on the same set). So two readings that the 27B's gate has for
  itself are not taken over: parse bars also over all five sets together, and M1 in the check for grader-directed text. N2's record
  reports both counts.
- **N3:** its limit stays zero. N3 is dropped in any case (X passed).
- The gate writes the rule, its source, the user's words and the count per set into N2's record (bars.NB5.truncated_limit).

## A7. MSVID_P2 is left out of the per-item cross-check (coordinator, 2026-12-22 16:31 CET)
- The round stopped at step 5c: proxy96_detail.py refuses msv/v1cu/metadata_items_f2.jsonl (MSVID_P2, sha256 f90ceac3..., unchanged),
  because one item id stands twice in it: isic2018_task1_2-cb70c42b824b060a-meta, the same image and answer with another question
  wording. The file has had this since it was built; the new data did not cause it.
- **Decision:** the tool gets three --also files, MSVID_P1, NEW5_P1 and NEW6_P1, in step 5c and in the final step 7b. OP3,
  STAGE2_FILL.md section 1 and RUNBOOK96 step 7b named four.
- **Effect on results: none.** For a file without a record in XCHECK_DETAIL_V96A, n_gate.py uses XCHECK_EXT7 (V95's rule). That
  cross-check covers MSVID_P2 and found 0 matching items in it, so no item leaves either way. No tool and no pinned file changes.
- Taken and written into the round's notes at 16:31, before the freeze and before any N2 result; written here at 16:42.

## A8. The wording of Arvaniti's holdout is corrected in the final texts, not here (coordinator, 2026-12-22 18:08 CET)
- The model card, TRAINING_DATA.md and docs/training_data_inventory.* say "holdout by patient" for arvaniti_tma_gleason, because the
  registry entry's split.group_key is patient_id. The release has no patient list; the holdout was drawn by spot, row pair or grid
  column (A5). No training row says it, so no training is affected.
- The phrase comes from trees that N2's packaging chain compares with its commit dee6583, and N2_PACKAGE_CHAIN is a filled pin. So
  nothing changes there. The wording is corrected in the text pass that every package gets before anything goes public (new branch, new
  freeze, weights unchanged), together with the other text corrections of 2026-12-22. No package with this data is made public before.

## A9. A truncated Pass-2 reply does not fail N2's parse bar by itself; the approved text corrections go into the generators; four pins are filled a second time (user, 2026-12-22 19:59:07 CET: "yes to all three, disclose ISIC 2017 and upload the texts")
- **The question it answered** (the part on this point): "May I [...] count cut-off metadata answers within the limit of five for the
  27B and N2 [...]?" Recorded on registry-v1 in 2013c30 (docs/overhaul_addendum_t2_27b_2026-12-22.md, "Approval") as:
  > a truncated Pass-2 (metadata) reply counts within the limit of 5 and does not fail the 1.000 bar by itself. The bar applies to the
  > Pass-2 replies that were not truncated.
  and: "N2 is read the same way (tools/v96/AMENDMENTS.md A9)."
- **What it replaces.** The last point of A6's reading ("The limit excuses no Pass-2 reply that does not parse ..."). On all sets of the
  limit alike, a truncated Pass-2 reply now counts as one of the 5, whether it parses or not, and has no other effect.
- **When, and what was known.** No result of N2 or of the 27B existed: N2's training had not started. This bar was loosened after X
  (Track 3) had failed the old one with one truncated metadata reply that did not parse. The model of X and its decision are not touched.
- **Unchanged:** 5 truncated replies in all, over both passes and all sets (6 fail); a Pass-1 reply that is truncated and does not parse
  still counts against 0.997; a Pass-2 reply on MSV-ID that was not truncated and does not parse still fails; grader-directed text; the
  clause for ext7 and ood_v3 (no more than the comparator's own count); every other bar; everything for N3.
- **One difference from the 27B's gate stays**, as A6 decided and because the decision changes nothing else: N2's parse bars are read on
  MSV-ID only, the 27B's also over all five sets together. N2's record reports how many whole Pass-2 replies parse on every set.
- The gate writes the user's words, the time and the commit into N2's record (bars.NB5.truncated_limit.pass2_decision).

**Texts (this replaces A8).** A8 left the wording to a later text pass. The user has since approved corrected sentences for all packages
(release/text_pass_20261222/CHANGES.md under /home/prachh/work/mmbu, branch text-pass). They are now in the code that writes N2's texts,
so N2's package is correct when it is built and needs no text pass:
- package/model_card.py: "No dataset's own official validation or test split was trained on", followed by the sentence on images that other
  datasets use for evaluation (ISIC 2017, ISIC 2016, Cholec80), each clause only if its data is in the training data; the exclusion lists
  "do not cover every overlap"; "the written permissions that we hold for tier C datasets"; Arvaniti's holdout "by tissue spot, row pair or
  grid column, depending on the microarray (the release names no patients)". The registry entry is unchanged, so no shard, cache or
  training row is affected; docs/training_data_inventory.* was generated again and differs in that row and in its method text.
- UAAL's exclusion list is empty, so the card counts 28 datasets with removed units, not 29.
- package/submission.py: the dev-set examples "also counted in the aggregate dev scores that we used to choose between finished checkpoints".
- tools/v96/pkg/disclosures.py stopped on the real data, because it did not know the wording of two reasons (DERM12345, UAAL), and it would
  have said something wrong about the Kromp entries (that an earlier version used all 5 left-out images for validation or test; 4 are copies
  of images outside the earlier training list and 1 is listed twice). It now states for each entry what its list left out and why, checks
  the numbers against the list, and stops at any other wording.
- **Further overlaps of the seven new datasets:** the round's own notes name none that the texts leave out. BBBC041's archive includes the
  paper's validation images; its split statement says so. The checks behind this compare ids, file hashes and image hashes. They cannot see
  a repeated photograph under another lesion id, or a re-release that we do not know.

**Four pins are filled a second time.** STAGE2_FILL.md says that a filled pin never changes. This is an exception, made openly: the four
pins below held the hashes of files that this amendment changes. They were filled earlier the same day, no N2 result existed, and nothing
had been scored or packaged with them (the two packaging chains were never armed). The stage-1 block, the freeze pins, N2_TRAIN_CHAIN and
all other pins keep their values, and N2's training runs from its own copy of the code, which does not change.
The check of the old pins (V96_PINS_CHECKED.txt, PINS.txt e79e3c8d...) does not cover the new ones: an independent check has to be made
again. Until its line is there, the scoring job and the packaging wait.

| Pin | Old value | New value |
|---|---|---|
| N_GATE | 19089390da5f806c3029333f865a53103694a5931520fa7024123fc70cb46353 | 10ab9b48d362dbac5a67c5b84786614158a72531a7083b3004bcd0ff2aa1cf37 |
| N_GATE_TESTS | d98786d2aa369a609f4a0416a10553fcffd64d0aec4e4d0853358dd560d1c3af | 3d10c253c19ea8df3004b9912b87ac914779efec280dd83b830dcc951f274a52 |
| N2_PACKAGE_CHAIN | 54e0cedbe1222629b7ec4f710367e8ae56f4036ea4c2581dbca467506f347d31 | 3a1fafcc9ed89c0c52b884bac7948ae5cb000d638841030370c0654ee501d2d9 |
| N3_PACKAGE_CHAIN | adf9e9a96936e481608315add7bc48634a39a9fb6caf710bf3bafc78ab8ce360 | d51cbb939aff30bdf922938e068bc8127ae29ca668c7656cd9f5fcfe378540f4 |

The new packaging chains were made by make_package_chain.sh at commit 04b3c4d (before: dee6583). They differ from the old ones in
CODE_COMMIT and in the hash of disclosures.py. The old folders are kept under /home/prachh/work/mmbu/scratch/coordinator as
package_n2.superseded_20261222_dee6583 and package_n3.superseded_20261222_dee6583.
- **Three format details stay stricter for the 27B** (this replaces "One difference from the 27B's gate stays" above; found by the
  independent check, 2026-12-22 21:02 CET). The 27B also fails, and N2 only reports: a whole (not truncated) Pass-2 reply that does not
  parse outside MSV-ID; the Pass-1 parse rate over all five sets together; grader-directed text on the counting slice M1. N2 keeps the reading
  of section 5.3 and A6, the 27B its reading of 2026-12-22 16:18. No result of either existed.
