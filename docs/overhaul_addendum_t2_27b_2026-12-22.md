# Track 2 rules for the 27B: APPROVED (proposed 2026-12-22 15:31, approved 2026-12-22 15:45:08 CET)

**Status: APPROVED by the user on 2026-12-22 15:45:08 CET, with two points of LA-6 still open (see the end of this file).** Proposed
and committed at 15:31 CET (7a9911e). No score of a fine-tuned 27B exists: sft_t2_27b_v94_mlp is at step 660 of 8,100 and has not been scored on anything.
What was known when these rules were written: the stock Qwen3.8-27B's and stock Qwen3.5-9B's scores on our own sets
(scratch/larger_models/zero_shot.md) and X's own-set results.

Source: scratch/larger_models/plan.md, version 2 after two independent reviews, section 6 (LA-1 to LA-8, copied verbatim). "Section 5"
and "section 2" in the text below mean that plan. The training itself is approved in docs/overhaul_addendum_larger_2026-12-22.md,
sections 1 and 7. No pinned or quoted text of an earlier addendum is edited.

**Two bars of Dec 20 are loosened** (docs/overhaul_addendum_bases_2026-12-20.md, section 3.4):

| Bar for a new Track 2 base | Approved on Dec 20 | Proposed |
|---|---|---|
| S2 lead over rc5 | 0.010 in both modes | 0.005 at default settings, 0 with thinking off |
| Truncated replies on our own sets | 0 | at most 5 of about 14,200 (also for N2) |
| Proxy | rc5 - 1.0 | unchanged |

**LA-1. Candidates and looks.** Replaces E6 ("Drop") and, for these runs, the plan's "We will not swap a base" (§10); extends NA-3's four candidates per track.
> "Track 2 gets two more candidates from Qwen/Qwen3.8-27B, revision 37561816. 27B-a is the export at step 8,100 of sft_t2_27b_v94_mlp, started 2026-12-22 14:05, with chain27's
> DONE marker, a passed export check and at most one resume. 27B-b is LA-4's run, under the same conditions. An export_step<N> of a stopped run is no candidate, and no other 27B run,
> seed, data set or checkpoint is. N2's comparator stays rc5. Track 2 keeps its three dev looks: one each for 27B-a, N2 and 27B-b."

**LA-2. Bars for 27B-a.** Replaces two Dec 20 bars for a new Track 2 base: no truncated reply, and S2 +0.010 in both modes. The proxy bar (-1.0) stays.
> "On our own sets, thinking off, against rc5: MSV-ID Pass 1 and Pass 2 each at least -1.0 point; MSV-new Pass 1 at least -2.0; proxy Pass 1 at least -1.0; Pass-1 parse rate at least
> 0.997 and Pass-2 1.000; no grader-directed text; at most 5 truncated replies in all. If all pass, 27B-a takes one dev look. It is adopted if its S2 is at least rc5's + 0.005 at
> default settings and at least rc5's with thinking off, and its malformed Pass-1 replies stay within B6 (c). Otherwise it is not adopted, and no other 27B is trained or scored.
> The limit of 5 truncated replies also applies to N2 on the same sets."

**LA-3. The dev look.** Extends E9 to the 27B.
> "The look scores 27B-a on both passes of dev copy cf3445eb, and the stock Qwen3.8-27B and Qwen3.5-9B on Pass 1, each at default settings and with thinking off. The gate first checks that
> the eval/ tree, the vLLM version, the judge version and the dev revision equal those of rc5's stored record; if not, the look does not start. The only allowed difference is the wrapper of section 5; both stock models and
> every 27B use the same one. S2 uses each model's own stock base in the same mode. rc5 is not scored again. The four T_base values are measured once and used for all later
> Track 2 comparisons. Nobody reads a number before the gate has written its decision."

**LA-4. 27B-b** (decision 3). Changes NA-1 and NA-2 ("used only by N3 and N2").
> "27B-b is 27B-a's recipe, unchanged, on v9.6a, trained once on the same five GPUs. It starts only if 27B-a was adopted and v9.6a is frozen and verified, at the latest Wed 2026-12-23 17:00,
> with one resume. The user allows 27B-a's dev result to decide whether 27B-b is trained. 27B-b must pass LA-2's own-set bars against 27B-a and also against rc5, so that margins cannot add up.
> In its one dev look it replaces 27B-a if its S2 is at least 27B-a's in both modes."

**LA-5. Where dev decides, and which model ships.** Amends "dev never selects, it only guards" (plan §10, NA-3) for two comparisons only: 27B-b with 27B-a, and N2 with a 27B.
> "A dev score may decide two choices between adopted or eligible models, each made once: 27B-b against 27B-a (LA-4), and N2 against a 27B. Everything else stays as approved.
> If N2 and a 27B are both adopted, the 27B ships if its S2 is at least N2's + 0.005 at default settings and at least N2's with thinking off, from the looks already taken;
> otherwise N2 ships. Decisions by Fri 2026-12-25 20:00, private upload by Sun 2026-12-27 12:00; otherwise the package in the repo stands. rc5 stays the fallback."

- You approved the same form for X2. Compliance 2 (e) allows dev for "checkpoint or data selection"; deciding whether to *train* 27B-b goes a step further, so LA-4 asks for it by name.
- Cost: if the new data does nothing, 27B-b still replaces 27B-a in 0.50 of cases. With the expected small effect, 0.19-0.23 of replacements are really worse [C on J].
  If dev only guarded (-0.5 base), the gain would be no larger and more replacements would be wrong (0.29-0.32), so I kept the comparison.

**LA-6. Size, packaging, upload.** For the 27B, replaces the plan's "We will not ... trim the vocabulary further" (§10); extends E11 and D4.
> "An adopted 27B ships with our 127,961-row trim, below 27.0e9 parameters at inference, and only after it loads in vLLM 0.32.0, answers in under 10 s per question and gives the same tokens as the
> untrimmed model on the trim's check. The trimmed model may be submitted without an organizer reply, the untrimmed one only with a written yes. If the organizers say no, or require an API
> from us, the run is stopped, GPUs 3-6 are returned and no 27B is submitted. Every packaging deviation from the declared base, including the trim and the chat-template default, is sent to the
> organizers before submission, even if no reply is awaited. The template is the base's byte for byte except one added line that sets the enable_thinking default to false; the user confirms that the
> missing 'xhigh' message is part of that default. Code changes go on a new branch, never into a pinned file or eval/. 27B-a's optimizer files may be deleted once its export is verified."

- The 13:38 message covers the base and the trim. I found no record that it covers the template default. If you do not confirm that point, we ship the stock template unchanged; our yaml already turns thinking off.

**LA-7. GPUs** (decision 3). Extends NA-12 and section 7 of the larger addendum.
> "GPUs 3-6 stay with us after 27B-a's training to score 27B-a and the stock models, then to train 27B-b with GPU 0. They go back when 27B-b has ended or is ruled out, Thu 2026-12-24 12:00 at the
> latest. X2 is scored on GPU 0. The v96 comparators job, which takes GPU 0 first, does not start before 27B-b is launched or ruled out. GPUs 1, 2 and 7 serve X2, then N2, then scoring."

**LA-8. Disclosure.** Extends D5 and NA-9.
> "Once LA-3's look is taken, whether or not a 27B is adopted, Text C item (1) on both forms no longer says that the stock 9B was scored 'on the earlier copy only' and that its score 'served only as a
> reference'. It says that on <date of the look> both stock models were scored on cf3445eb in two modes, that these scores helped decide which Track 2 model we submit, and, if so, that they decided whether a second
> 27B was trained. It also says that two internal limits were relaxed after we had seen results: the S2 lead (0.010 to 0.005 and 0), after the stock models' own-set scores, and truncated replies (0 to 5), after another
> model had failed that limit; no fine-tuned 27B had been scored. If a 27B is adopted, form and card name Qwen/Qwen3.8-27B as the base, the change of base, the trim and the parameter count."

## Approval

- **Approved.** The user, 2026-12-22 15:45:08 CET: "yes, approve the 27B rules and keep GPUs 3-6 until Thursday". The question was: "Do you
  approve these rules for the 27B, including the two looser limits, and keeping GPUs 3-6 until Thursday 12:00 at the latest to
  score it and possibly train a second one?" So LA-1 to LA-8 are in force with the two loosened bars, and LA-4 and LA-7 as written.
  No score of a fine-tuned 27B existed at that time.
- **Still open, because the question did not mention them** (both only matter if a 27B is adopted, and are asked then):
  - LA-6: submitting the trimmed 27B without an organizer reply. The organizers were asked on 2026-12-22.
  - LA-6: whether the missing "xhigh" system message counts as part of the enable_thinking default in the chat template. Without a
    yes, the stock template ships unchanged; our yaml already turns thinking off.
- Also to be solved then: the private storage on Hugging Face (100 GB) does not hold X and a trimmed 27B together.
- **How the gate reads LA-2 and LA-3** (tools/t2_27b on branch t2-27b, independent check PASS; written down before any score of the 27B):
  - The parse bars must hold on MSV-ID alone and on all five sets together. ~~A Pass-2 reply that does not parse fails the 1.000 bar, also
    if it was truncated.~~ **Changed by the user on 2026-12-22 19:59:07 CET, before any score of the 27B or N2:** a truncated Pass-2 (metadata)
    reply counts within the limit of 5 and does not fail the 1.000 bar by itself. The bar applies to the Pass-2 replies that were not
    truncated. The user's words: "yes to all three", in answer to "May I [...] count cut-off metadata answers within the limit of five
    for the 27B and N2 [...]?". N2 is read the same way (tools/v96/AMENDMENTS.md A9).
  - The replies on the counting slice count towards the 5 truncated ones and the check for grader-directed text. Its accuracy is
    reported and is no bar.
  - 27B-a is served with thinking off through the stock template plus LA-6's one line. The prompts equal those of the stock template
    with enable_thinking false, which our yaml sets, so the scores hold for either template.
- GATE27: {"approved": ["LA-1", "LA-2", "LA-3", "LA-5"], "at": "2026-12-22T15:45:08+01:00", "words": "yes, approve the 27B rules and keep GPUs 3-6 until Thursday", "s2_lead": [0.005, 0], "truncated_max": 5, "gpus_3_6": true}
