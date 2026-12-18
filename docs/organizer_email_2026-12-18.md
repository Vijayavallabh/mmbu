# Draft for the user to send: organizer e-mail of 2026-12-18 (two-track approval; not sent by agents)

**Status: NOT NEEDED, not sent.** The user wrote on 2026-12-18 (by 18:18 CET): 'the approval is just the Google form
filling'. The Step-1 Google form, submitted 2026-12-10, declared both tracks, and the final form is submitted once per
track. This draft is kept only as a record.

Drafted by the assistant on 2026-12-18 at the user's request ('draft the organizer e-mail for the two-track approval').
Two independent read-only reviews followed (workflow wf_cde5782c-fb6: facts and privacy; the organizer's view), and
their edits are applied. The POC sends it from their own e-mail account, as early as possible: today (Fri Dec 18) or Mon
Dec 21, because replies are less likely during Dec 24-28.

Before sending:
- Look for an approval or refusal of the two tracks:
  - in the POC's inbox: the registration acceptance, and the Step-1 form's confirmation e-mail if one came;
  - in the organizers' announcements on the challenge Discord.
  If the organizers already answered, do not send this; log their answer in docs/office_hours_log.md instead.
- Fill in [NAME].

After sending:
- Log the date in docs/office_hours_log.md and forward the reply, so that feature_list.json feat-004 can be closed.
- If they approve only one track, we enter Track 3 only (Track 3 is the primary track; MMBU_PLAN.md). A single track
  needs no further approval.
- If no reply has come by Dec 28, follow up once that day in the same thread, and ask on the challenge Discord if that
  is where the organizers answer.
- The user decides before Dec 31 what to do if there is still no answer: submit the Track 2 form or not. The question 17
  attestation of the final form, that we followed all rules, covers the approval.

What the draft says:
- It contains none of our results, data choices or analyses (compliance section 10, Rule 14).
- Beyond the Step-1 answers (team, tracks, base models, approximate parameters), it states only facts and plans: both
  models are finished, both repos are to be public by Dec 29, and one form is to be submitted per track.

Why it matters:
- The Submission Guide (Step 1) says "Multiple tracks require approval and a separately trained, distinct checkpoint per
  track".
- Brief rule 2 allows several tracks "if registration is approved".
- No organizer answer is logged as of 2026-12-18.

---

**To:** rdcunha@stanford.edu
**Subject:** MMBU Challenge: approval of two tracks for team Mithrl (Tracks 3 and 2)

Hi Ryan,

On our Step-1 form (due December 10), our team, Mithrl, declared two tracks:
- Track 3 (efficient inference)
- Track 2 (medical domain adaptation)

The Submission Guide says that entering more than one track needs your approval and a separately trained, distinct
checkpoint for each track. We have not heard yet whether this is approved, so we would like to confirm before we submit
the final forms.

Both entries are finished, and they are separately trained, distinct checkpoints from different base models:
- Track 3: fine-tuned from Qwen/Qwen3.5-0.8B (about 0.73B parameters, dense, active = total).
- Track 2: fine-tuned from Qwen/Qwen3.5-9B, the instruct model (about 9.41B parameters, dense).

Could you confirm that our registration for both tracks is approved?

We plan to make both model repositories public by December 29 and to submit one form per track before the deadline,
so a reply by December 28 would help us a lot.

Thank you,
[NAME] (point of contact), team Mithrl
