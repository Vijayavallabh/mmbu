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

## Record of 2026-12-22 02:20 CET (rules applied, not amended)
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

## Clarification of 2026-12-22 (not a rule change): the word for X's pass
- The addendum writes "X's record is ADOPTED" (sections 5.1, 5.4 and 5.5; NA-3, NA-12, NA-14). The MoE gate that decides
  X never writes ADOPTED: a pass is `"status": "PASSED"` in its final record,
  /home/prachh/work/mmbu/eval_moe/gate/X/final.json (moe-route, tools/moe/moe_gate.py).
- So for X, ADOPTED in the addendum means the word PASSED in that final record: with it, no N3 run is launched and N3 is
  ABANDONED. LOOK_AUTHORIZED in X's prelook record is not a pass and not yet a decision.
- Written before X's decision; nobody had read a statistic of X. The addendum's text and its fingerprint are unchanged.
  The stage-1 pins hold the word and the record paths (X_PASS_WORD, X_PRELOOK, X_FINAL in tools/v96/PINS.txt).
