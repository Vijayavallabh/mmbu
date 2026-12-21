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
