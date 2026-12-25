# Improvement round of December 24 to 26 (both tracks): proposed 2026-12-24 21:40 CET, approved 2026-12-25 09:38 CET

**Status: APPROVED by the user on 2026-12-25 09:38 CET (see Approval).**
History of the approval: the user approved the text of commit 58f5237 on 2026-12-25 09:34:08 CET ("yes, approve the rules for both tracks"). At 09:34:24, before any official scoring, the user forwarded a note that the best new
Track 3 model passes the counting bar by one question and that one unlucky run could rule it out, and wrote: "handle it different". The part "Several runs instead of one" in L-3 is the answer to that and the only change.
W = /home/prachh/work/mmbu. Own validation sets only; dev is looked at once per track, at the end.

**Why.** The user, 2026-12-24: "Proceed with drastically improving our solution" (18:10) and "continuously improvee oursolutions for both tracks by hunting on what datasets they fail, how theey
fail, on what tasks they fail, etc..." (20:12). Eight analyses of all answers of 13 models on our own sets (W/scratch/lift24/hunt) found one large and repairable cause:
- `data_engine/build_shards.py` (`class_key`) balances an image with several boxes or masks on its rarest label only. Labels that appear on almost every image were therefore almost never asked: 676 to 781
  (entry, task, label) cells, e.g. totalsegmentator_ct aorta 0 rows of 11,749 images. `msv/build_msv.py` uses the same rule, so our sets hid it.
- Measured on 1,023 held-out items about such labels (41 datasets, 189 groups): X3 31.2% of the region questions and 40.0% of the boxes, rc5 27.7% and 35.7%. Well trained labels of the same datasets: about 90%.

**What changes in our own rules** (earlier files are not edited):

| Rule | Where | Change |
|---|---|---|
| X3 is the last Track 3 candidate and took the fourth and last look | X3 addendum, X3-1 | further candidates from this round; one more look for Track 3 |
| T2c or nothing for Track 2; the two looks left are reserved for the 27B | last_days plan; LA-1, LA-5 | T2c is dropped; candidates from this round; one look, the second of Track 2's three |
| Track 2 trains only the MLP gate/up weights | plan section 4.2, A4 | the vision tower (rate 2e-6) and the merger (1e-5) may train too |
| No training data after v9.6a | newdata addendum NA-2, NA-3 | v9.7b, built from datasets that are already approved and trained; no new dataset |

## L-1. Data v9.7b (frozen before the start; sha256 f8989c085565..., 835,672 rows, W/sft/v97b)
- 676,141 rows of v9.6a: 60% of it, every (entry, task, label) cell with at most 100 rows kept whole. 7,339 metadata fields in these rows corrected to the more specific value that the entry's documents
  or the label on the slice support (rules A, B, C, D, F, S of hunt/metadata/report.md). In 232 rows the value (lung, brain) follows from a label on a slice at most 15 slices away, not on the slice itself.
- 56,551 + 29,210 rows for the labels that were almost never asked (the source's own labels, official training records that were already deduplicated).
- 73,770 rows from records of trained datasets that had not been used, for weak cells; SPIDER left out, and light microscopy, endoscopy, optical, fluorescence and dermoscopy limited to the caps of the new-data
  addendum, section 3.7.
- Two independent checks of all new rows (provenance, official training split, exclusions, 19 reference sets, holdout groups, all our validation sets, truth of every label, box and mask): PASS after
  leaving out the rows they named.
- 561 of the 56,551 rows come from patients, videos or images that a related dataset uses for its official validation or that are our holdout there; none is from an official test set. 349 of them are from cholecseg8k, which
  has no official split of its own (the training videos of the upstream Cholec80 split are used); the others are in the official training split of their own dataset. In all, v9.7b holds 2,393 such rows and v9.6a 2,257, counted in
  65 of the 464 entries (all but 821 of the 85,761 new gap rows come from these 65; the other entries were not compared). They stay in v9.7b; v9.8c leaves them out for the 65 entries. (Numbers corrected 2026-12-25 07:10.)
- No text of a proprietary model, no new dataset, no dev information used for the choice of labels or amounts.

## L-2. Candidates
- **Track 3:** x5_moe_p16 = X3 trained for one epoch on v9.7b (4 GPUs, 4,448 steps, peak rate 1e-5, half of it from the middle on; X3's trained tensors plus vision tower and merger); the plain average of the
  snapshots at 50, 62.5, 75, 87.5 and 100%. **Track 2:** f9_9b_p16 = rc5, same data, steps, schedule and average.
- **Further rounds** are allowed until Sat Dec 26 12:00: other training rows from approved datasets, another start among our own models, or an average or partial step (85%) between a model and its start. They are
  developed and compared on our own sets only. Not allowed: anything chosen by dev, new datasets, other base models, custom code.
- **One model per track goes to the look:** the one that passes every bar of L-3 with the highest mean of two numbers, (a) accuracy averaged over the datasets of msv_id, ext5, ext6, ext7 and (b) accuracy averaged
  over the datasets of the blind-spot set. Ties within 0.3: the smaller change from the uploaded model.
- **The blind-spot set (registered 2026-12-24 22:35, before any result).** `msv/covcheck_v1/items_f2.jsonl` (4,619 items, 52 datasets, 874 patient groups) went through the normal gate of our validation sets
  (all reference files, closure, leak check: 0 dropped, 0 leaks, the other 40 sets unchanged) and is read without a flag; its role "cell" counts for the choice. No exception is needed any more.
  `hunt/labels/hole_eval` (1,023 items) is only compared with the numbers measured on 2026-12-24, because 166 of its 189 patient groups are also in covcheck_v1: the two do not confirm each other.

- **Added 2026-12-25 02:10** (x5's first scores are known: it passes every bar of L-3; no score of any other candidate of this round has been read):
  1. **Fewer layers (Track 3).** A version of our own model with 4, 8 or 12 of its 40 text layers left out may be a candidate. Only windows of 4 neighbouring layers go (they keep the pattern linear, linear, linear,
     full attention); which ones is decided by the loss on rows of v9.6a that v9.7b did not use; the smaller model is then trained on approved rows like every other candidate. Reason: the size factor of S.
     8 layers fewer are 384M active parameters, + 1.6% of S at equal accuracy. Stock classes and a config with fewer layers, no custom code; P is recounted on the package.
  2. **The number that decides** among the candidates that pass every bar (instead of the mean of (a) and (b) above): E = [0.8 (0.4 a + 0.1 b + 0.5 c) + 0.2 (0.5 C_a + 0.5 C_c)] x (4.66e9 / P)^0.1, with a and b as
     above, c = accuracy on the proxy without its two chance-level datasets, C_a = Pass 2 of MSV-ID, C_c = Pass 2 of the proxy, P = active parameters with the vocabulary the package will have. The weights say: half of
     the hidden sources are known to us, half are new. Track 2: the same without the size factor. Ties within 0.3% of E: the smaller change from the uploaded model.

- **Second round (started 2026-12-25 02:58; written 03:05, no result of it exists):** x6_moe_p16 = x5 trained once on v9.8c; f10_9b_p16 = f9 trained once on v9.8c, started automatically only if f9 passes every bar. Same recipe.
  v9.8c (W/sft/v98c, 609,679 rows, sha256 0224f913...): 285,131 rows of v9.6a that v9.7b had left out, all 201,106 rows of its small cells again, 38,379 gap rows of build/cov/rows.jsonl, and the 85,063 gap rows of
  v9.7b again. Left out: 1,059 + 561 + 137 rows on patients, videos or images that a related dataset holds out or uses for validation, and 676 metadata rows without evidence on the slice (so none of the inferred values of
  rule A or B is in it). Overlap check against covcheck_v1: no shared group, record or image.
- **Measured before the second round, on our own sets (E as defined above):** X3 48.3; x5 54.0; x5 with the 67,067-row vocabulary 53.9 (a repeat run of x5 differs from x5 in as many replies: 74% identical texts); half
  a step back 51.2; 85% 53.3; 10% and 20% of the original model mixed in 54.0 and 53.6; a step of 125% beyond X3 -> x5: 55.3 (a -0.7, b +2.5, c +3.1). The gain of the 125% step on c comes from two of eight datasets
  (firat_lumbar_mri_anatomy, shiraz_petct_lung), so c alone does not decide between candidates that differ by less than 1.5 in E: then the mean of c over its eight datasets must agree in sign.
- **Steps beyond 100% (added 03:05, after x5e125 was seen):** a step of up to 125% from a model's start is also allowed as a candidate, under the same bars and the same single look.
- Not pursued after measurement: fewer text layers (each window of 4 layers costs 8 to 12 points on label questions before training), 3 or 2 experts per token (- 1.2 and - 5.8 points on trained label rows even with the
  factor, for + 0.5% and + 1.0% of S), finer vision, using the original model's answer when ours is unsure (confidence does not separate right from wrong on unseen data).

- **Clarified 2026-12-25 05:10** (after the independent check of the gate scripts; f9's scores are known, those of x6 and f10 are not):
  - If two candidates differ by less than 1.5 in E and the mean of c over its eight datasets does not agree in sign, they count as a tie: the smaller change from the uploaded model goes on.
  - The 1% rule for the smaller vocabulary (L-4, size) is read strictly: at most 1% of the ITEMS (question or answer or both) may be written with other word pieces, each source left out in turn, in the calculation that the
    candidate's file names. If 67,067 rows do not meet it, the smallest list that does is used.
  - E of an uploaded model is computed with its own size (X3: 2,890,179,952 active, E 47.8).

- **Results 2026-12-25 05:35 (own sets):** x5e125 misses three bars (MSV-ID Pass 1 -1.12, counting -3.46, neighbour labels -7.87) and is out, although its E is the highest. x6_moe_p16 passes every bar: E 54.2 (a 76.5, b 88.4, c 8.8),
  MSV-ID -0.06, ext6 -1.48, neighbour labels -4.85 (bar -5.0), gap boxes 28.6 -> 60.5. f9_9b_p16 passes every bar against rc5: E 49.7 against 43.7.
- **Third training for Track 3 (written before its start):** x5c_moe_p16 = X3 trained once on v9.8c with another data order (seed 48), a sibling of x5. Purpose: the average of siblings that start from the same trained model (half way
  between X3 and x5 the usual sets were at their best: a 77.05). Candidates from it: x5c itself and plain averages of x5, x6 and x5c. Same bars, same single look.

- **Results 2026-12-25 05:55 (own sets):** Track 3: x5 54.0, x6 54.2; their average x5x6h 54.2 misses the counting bar (-3.17), 125% from x5 to x6 misses neighbour labels (-5.93) and counting (-4.61). Track 2: f9 49.7 (best);
  125% from rc5 to f9 49.6; 15% of the original 9B mixed into f9 49.6; both pass every bar but are not better.
- **Third training for Track 2 (written before its start):** f9c_9b_p16 = rc5 trained once on v9.8c with seed 48, a sibling of f9, on GPUs 3-6 after x5c; candidates from it: f9c itself and plain averages with f9 or f10.

## L-3. Bars on our own sets (reference: X3 for Track 3, rc5 for Track 2; the same items; point estimates decide, 95% ranges are reported)
**Several runs instead of one (added 2026-12-25 09:36 at the user's wish, before any official scoring; the limits below do not change).** The same model does not answer every question the same way twice: between two runs of x5
the numbers shift by 0.9 points on the counting set, 0.8 on ext7 and 0.2 to 0.35 on the other sets (1 SD). One run must not decide a close call. Therefore:
- The official numbers are made with the package in **three runs of every set and nine runs of the counting set M1**, each a new start of the engine; in the same way for the track's reference, the uploaded package of X3 or rc5.
- Every bar and E use the **mean over the runs** of the candidate minus the mean over the runs of the reference. Bar 5 (readable, complete, not cut off) must hold in every single run.
- The number of runs is fixed. No number is looked at before all runs of the candidate and of the reference are complete; none is left out or replaced (a run that breaks off for a technical reason is made again as a whole, and
  this is recorded); there is no further run afterwards. All runs are kept and reported.
- Every model still has one try: a model that misses a bar in the mean is out, also under another name or with another vocabulary list. This holds for every candidate of both tracks. The dev look stays a single look with one run.

1. MSV-ID Pass 1 and Pass 2 each at least the reference - 1.0; MSV-new (ext5 and ext6) Pass 1 at least - 2.0; Track 3 also ext7 at least - 3.0.
2. Proxy unseen_v92 without the two chance-level datasets at least - 1.0 (Track 3) and - 1.5 (Track 2); the full proxy is reported.
3. Counting set M1 at least - 3.0. Boxes on MSV-ID at least - 2.0.
4. **Purpose:** region questions of the blind-spot set (msv/covcheck_v1, role "cell") at least + 20 points; its neighbour labels (role "neighbour") at least - 5.0. X3 and rc5 are scored on it before the new models.
5. Pass 1 parsed at least 0.997, Pass 2 complete, no grader-directed text, at most 5 cut-off replies in all sets.
6. Package dry runs with vLLM 0.32.0 on one H100, at most 10 s per question; Track 3 at most 4B active and 12B total, recounted on the package.

## L-4. The look and the decision
- Track 3: S at least X3's S (0.4799, exact comparison), S without counting items at least X3's - 0.0157, at most 5 malformed replies. Track 2: T, base, and base without counting each at least rc5's
  (0.3939, 0.4696), at most 5 malformed replies. Otherwise X3 and rc5 stay. No second look, no other snapshot.
- Cutoffs (CET): training ends Sat Dec 26 12:00; looks by Sat Dec 26 20:00; frozen and independently checked by Sun Dec 27 08:00; private upload by Sun Dec 27 12:00 with the user's yes. Any one missed: X3 and rc5 stay.
- **Size (Track 3, added 22:10):** the final package may keep fewer vocabulary rows than X3's 127,961 if a check on our own texts, with each source left out in turn, shows that at most 1% of the questions and
  answers would be written with other word pieces. The rows are chosen by biomedical and general English text, never by dev text; the number is recounted on the package and named in the model card.
- Disclosure: model card, TRAINING_DATA.md and Text C name the new rows, the sampling error they repair, the number of models scored, and that our own sets were extended after the error was found.

## Approval
- L24-GATE: {"approved": ["L-1", "L-2", "L-3", "L-4"], "tracks": [3, 2], "at": "2026-12-25T09:38:54+01:00", "words": "yes, approve the changed rules for both tracks"}

The user answered the question "Do you approve the changed rules for both tracks: three runs per test and nine for counting, the average decides, and everything else stays as you approved it at 09:34?". The first yes, to the text
before the part "Several runs instead of one", was given at 09:34:08 ("yes, approve the rules for both tracks") to the question that named the smaller vocabulary chosen with two open word lists, the 232 metadata entries taken from a
neighbouring slice in part of the training data, and one more dev-set look per track by Saturday 20:00. An upload needs a separate yes.
