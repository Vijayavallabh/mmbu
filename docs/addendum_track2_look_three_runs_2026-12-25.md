# Addendum, proposed 2026-12-25: three runs instead of one at Track 2's look at the dev set

**Status: APPROVED by the user on 2026-12-25 at 20:34:37 CET.** The user asked for it on 2026-12-25 at 20:20 CET ("i want several runs"), before any look of this round at the dev set for Track 2. It changes only what is written here; everything
else in docs/overhaul_addendum_lift24_2026-12-24.md stays as approved on 2026-12-25 at 09:38:54.

## 1. What changes, for Track 2 only
1. The rules said: one look at the dev set, with one run of the new model, compared with the single run of rc5 of 2026-12-16. Now the one look consists of **three runs of the chosen model and three runs of rc5**, the uploaded model. Each run
   is a new start of the engine, on the same version of the dev set (cf3445eb), with the same code, settings, GPUs and judge for both models.
2. **The means over the three runs decide.** T, base, and base without counting of the new model must each be at least the mean of rc5 (exact comparison). In every single run of the new model at most 5 replies may be malformed.
   If one of these is missed, rc5 stays.
3. The numbers of rc5's single run of 2026-12-16 (T 0.3939, base 0.4696) no longer decide. They are reported next to the new ones.

## 2. What does not change
- One model goes to the look, chosen before by the rules for our own validation sets. There is one look, and no second look, no other model and no other snapshot afterwards.
- The number of runs is fixed. Nobody looks at any number before all six runs are finished and scored. No run is left out or replaced. A run that breaks off for a technical reason is made again as a whole, and this is recorded.
  There are no further runs afterwards.
- The look begins by Sat Dec 26 19:58 CET. The package is frozen and checked by Sun Dec 27 08:00 and uploaded privately by Sun Dec 27 12:00. Otherwise rc5 stays.

## 3. Track 3 is not touched
Its look was taken on 2026-12-25 at 17:03 with one run, before the user asked for several, and it failed. Repeating it now would be a second try after a known result. Luck in a single run does not explain the result either: X3 now has the
same vocabulary list as the failed candidate, so the candidate would have to reach 0.4842 (calculated from X3's run) and had 0.4759. Between runs of one model, our combined number moves by about 0.1 points in 48.

## 4. Use of the dev set
This is more use of the dev set than planned: six scorings instead of one, of two models that were both fixed before. They decide only between these two models. Form text C names the number of runs; the model card says that the model was scored
in three runs next to three runs of the earlier model, without any score.

## Approval
- LOOK3: {"approved": true, "at": "2026-12-25T20:34:37+01:00", "words": "yes, approve the three-run rule for Track 2"}

The user answered the question: "Do you approve this rule for Track 2's dev-set look: three runs of the new model and three of the uploaded one, the averages decide, and Track 3's look is not repeated?"
