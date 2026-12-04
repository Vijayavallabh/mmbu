# Draft for the user to send: organizer e-mail of 2026-12-04 (not sent by agents)

Drafted by the assistant on 2026-12-04 for decision D5 of `docs/strategy_update_2026-12-04.md`. Send by e-mail, not in
a shared channel; then log the date in docs/office_hours_log.md and forward the reply. Questions 4 and 5 repeat the two
questions of the 2026-12-03 e-mail that the reply did not cover. It contains none of our dev results or analyses
(compliance section 10, Rule 14).

---

**To:** rdcunha@stanford.edu
**Subject:** MMBU Challenge: scoring and Step-1 questions (team [TEAM NAME], Tracks 3 and 2)

Hi Ryan,

Thank you for the answer on training splits. A few short questions whose answers change what we train or declare:

**1. Metadata (Pass 2) scoring.** How is each metadata field judged: exact string, synonyms, or credit for a broader
or narrower term (for example "light microscopy" for "brightfield microscopy")? Two fields in particular:
- *Medical domain:* is it assigned per source dataset (its clinical specialty), or from what the image shows?
- *Specimen:* is it the organism (for example "human"), or the preparation (for example "human tissue", "human fluid",
  "human smear")? The paper shows a record with "Human" and also templates with the preparation forms.

**2. Track 2 base score.** Will Acc_base for Track 2 be measured with the declared base model's own default template
(Qwen3.5-9B thinks by default) or with the packaging of our submission? Our package differs from the base only in the
`enable_thinking` default; we ask that both be measured the same way, whichever you choose.

**3. Track 3 base and parameter count after Step 1.** May a team change its declared Track 3 base within the same model
family after the Step-1 form (for example Qwen3.5-0.8B to Qwen3.5-2B)? And may the final parameter count be lower than
the Step-1 estimate (structured pruning or removed vocabulary rows), as long as it is counted on the submitted
checkpoint?

**4. Mask-grounded items.** When several regions are marked, is the answer judged as the set of all marked labels, or
as a single label per item?

**5. Still open from our e-mail of Dec 3:** (a) do the FP32 tensors that stock Qwen3.5 checkpoints keep (`A_log`, some
norms) pass "Precision: BF16 or FP16", or must every tensor be cast? (b) which vLLM version or evaluation image tag
does the official runner use?

Best regards,
[NAME], team [TEAM NAME]
