# Addendum, proposed 2026-12-25: X3 with the smaller vocabulary (Track 3)

**Status: APPROVED by the user on 2026-12-25 at 20:19:52 CET.** Until every condition of section 3 is met and the package is uploaded, X3 as uploaded (commit 8860c47511535b06cfcb1d179bc0616999a67605) stays the Track 3 submission. Written before any test of this version was run.
Changed on 2026-12-25 at 19:37, after the independent check of the package, still before the yes and before anybody opened a result: sections 2 and 4 (how X3 itself was scored; no dev score in the card). Section 3, the conditions, is
unchanged.

## 1. What is proposed
- The new Track 3 candidate x5cd failed its one look at the dev set on 2026-12-25 at 17:03 (S 0.4759 against X3's 0.4799). X3 stays, and no trained model of this round gets another look. This addendum does not change that.
- It allows one change to X3 that is not training: the package keeps 67,067 instead of 127,961 rows of the vocabulary, in the input table and in the output layer. All other weights of X3 stay the same, byte for byte.
- The list of rows is the one that was fixed for this round before any look (scratch/lift24/gate/keep_67067.json, sha256 b4d9191e567e1903d188654186650bcd473ba66feb568188acf124a19ed1df4a). It was chosen from our own texts and open
  word lists, never from dev text. Every text can still be written with it. With each source left out in turn, 0.40% and 0.49% of the items (two calculations; the limit is 1%) would be written with other word pieces.
- Active parameters: 2,640,758,128 instead of 2,890,179,952. Stored: 11,197,138,288 instead of 11,446,560,112. The size factor of the Track 3 score rises by 0.91%. We expect about +0.76% of S (0.56 to 0.85), because words that are written
  with other pieces may cost a little.

## 2. Why without a dev look
Nothing is trained, tuned or chosen with this step, and the dev set is not scored again. X3 itself had its look on 2026-12-23, with its whole vocabulary of 248,320 rows; the uploaded package was then already cut to
127,961 rows, also without another look. The candidate that failed its look had this same list of 67,067 rows. Without a dev score we also cannot show the gain on the dev set; the card must say so.

## 3. Conditions: X3 is replaced only if all of them are met
1. All tensors except the two vocabulary tables are byte-identical to those of X3, and so are the rows that are kept.
2. The same tests on our own validation sets as for every candidate of this round: three runs of every set and nine of the counting set M1, compared with the 27 runs that X3 made today; the means decide. Limits against X3, in points:
   MSV-ID Pass 1 and Pass 2 each -1.0; ext5 and ext6 each -2.0; ext7 -3.0; unseen datasets without the two chance-level ones -1.0; counting set M1 -3.0; boxes on MSV-ID -2.0; blind-spot set, role "cell" and role "neighbour", each -5.0.
   The form of the replies is right in every single run. (These sets show whether the package works as X3 does. They cannot show the cost of unknown words, because the list covers all their texts.)
3. E, the number that decided among the candidates of this round, is at least X3's, each with its own size.
4. Both dry runs with vLLM 0.32.0 (memory setting 0.92 and 0.90) pass, and the parameters are counted again on the package.
5. The model card, TRAINING_DATA.md and MMBU_EVAL.md pass the text checks, and somebody who did not build the package checks it after it is frozen.

There is one try. If a condition is not met, X3 stays as uploaded, and no other list is tried. The test runs may start before the yes, to use free GPUs, but nobody opens their answers or scores before it.

## 4. Dev set
It is not scored. The new package answers the three example items of MMBU_EVAL.md once, because the Submission Guide asks for the exact outputs of the submitted model. These outputs are not used for any choice. The card prints no dev
score (docs/compliance.md, section 10). It says that X3 was scored on the dev set with its whole vocabulary, and that the package with the smaller vocabulary was not scored there.

## 5. Dates and upload
Frozen and checked by Sun Dec 27 08:00 CET, then one private upload to jvv7/mithrl-mmbu-track3 by Sun Dec 27 12:00. Otherwise X3 stays as uploaded. After the upload, the final form names the new commit and the new parameter count.

## 6. Disclosure
Model card and form text say that the later candidate failed its look, that X3 was then submitted with a smaller vocabulary and without a further look, how the list was chosen, and which share of texts is written with other word pieces.

## Approval
- X3V67: {"approved": true, "at": "2026-12-25T20:19:52+01:00", "words": "yes to both, use the smaller-vocabulary X3 and disclose the images"}

The user answered two questions. First: "Do you approve replacing X3 in Track 3 with the same model with the smaller vocabulary, under the written conditions, including one private upload to our Track 3 repo once every check passes?"
Second: "Do you agree to keep the models despite the images from the 2017 endoscopy challenge's test half, and to disclose them in both model cards and the form?" This is also the human decision that the notes in
data_engine/registry/datasets/kvasir_v2.yaml ask for.

## Note after the approval (2026-12-25, 22:25 CET): what the example step really did
Section 4 says that the new package answers the three example items of MMBU_EVAL.md once. That was my mistake in describing the step. The standard step (eval/harness_replica/sanity/dev_examples.py, the same as for every earlier package) asked
this package 64 items of the dev set at 21:17 to 21:18: the first 16 of each of four task types in a fixed order, each request once in a batch and once alone; a rule fixed in code then picked three whose replies were the same both times.
No reply was scored, no right answer was read, and nothing was chosen by it (docs/compliance.md, section 2, use (b)). Found by both independent checkers of the frozen package. The model card says it correctly before anything is uploaded, and
the user was told.
