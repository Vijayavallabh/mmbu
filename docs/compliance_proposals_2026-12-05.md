# Compliance texts waiting for the user's approval (2026-12-05)

`docs/compliance.md` changes only with the user's approval of the exact text (CLAUDE.md). Each item below is ready to
apply verbatim; reply with the item numbers you approve (or edits). Nothing here is in force until it is applied.

## 1. Section 7, "Labels" bullet (organizer ruling of 2026-12-04: mask-grounded items are judged as one label)

**APPROVED by the user on 2026-12-06 ("Approve proposals 1 and 2") and applied verbatim.**

The current bullet already says to "switch to a single label if organizers confirm single-concept judging"; the code
switched (rule-mask, merged 2026-12-05). This text records it. It is the rule-mask verifier's corrected wording (the
worker's draft overstated what our scorers do).

Replace

> - **Labels:** exactly one label for ungrounded and box-grounded rows. Mask-grounded rows output the true label set; switch to a single label if organizers confirm single-concept judging.

with

> - **Labels:** exactly one label for every row: ungrounded, box-grounded and mask-grounded. The organizers confirmed on 2026-12-04 that a mask-grounded item is judged as a single label per item (`docs/office_hours_log.md`), so a mask-grounded row outlines one class and answers that class's registry target label, as a box-grounded row does. The RL reward accepts only that label or a documented synonym (a list or a hedge scores 0), and our scorers never count a list of labels as an exact match (such an answer goes to the judge). MSV mask items whose reference is a label set are kept out of selection (`eval.msv`). Shards rendered before the reply (v9, v9.1) hold label-set mask rows until they are re-rendered, and the reward refuses RL prompt files built from them.

## 2. Section 3, metadata vocabulary bullet (organizer e-mail of 2026-12-04: "more specific is ok but not broader")

**APPROVED by the user on 2026-12-06 ("Approve proposals 1 and 2") and applied verbatim.**

The rule-meta worker's draft, without Fig. 2, plus the verifier's point about body parts. Fig. 2 of the paper is an
item-level benchmark example (question, options, per-item metadata); I recommend not adding it as a vocabulary source.
The follow-up job removes the 23 provenance strings that cite it (v1 Fig. 8 alone supports 'gynecology').

Replace

> - The metadata vocabulary comes only from the MMBU paper's text and figures (arXiv 2606.06696: Figs. 3, 8, 9 and 10, §3.3), lowercased, plus documented synonyms.

with

> - The metadata vocabulary comes only from the MMBU paper's text and figures (arXiv 2606.06696, v1 figure numbering: Figs. 3, 8, 9 and 10, §3.3; later arXiv versions renumber them, e.g. v1 Fig. 8 is Fig. 9 and v1 Fig. 10 is Fig. 13), lowercased, plus documented synonyms. Following the organizers' e-mail of 2026-12-04 (metadata is judged leniently; more specific is ok but not broader), each metadata field carries the most specific value that the source's own documentation and this vocabulary support, with provenance (e.g. the §3.3 specimen types 'human tissue', 'human fluid', 'human smear'; 'breast tissue' of Fig. 3d; 'gynecology' of Fig. 8). Body parts the paper does not enumerate come from the source's own documentation. Values are never taken from the dev set or the organizers' website files.

## 3. Section 4, new reference sets and exclusions (from the 2026-12-04 rulings)

Drafted by the fix round now running (2026-12-05); added here when its verifiers pass:

- Tang 2019 hold-out tiles as a reference set; Wong 2022 slides NA6 and NA21 excluded (your ruling "Exclude 2 slides + hash"); NA42 handling.
- Tryp official test frames as a reference set (your ruling "Hash test frames").
- DMID-ESD: crop-tolerant check against GMAI-MMBench VAL and TEST, as Lizard has it (your ruling "Keep as tier B").
- Ziehl-Neelsen TB smear: earlier versions' validation and test images (new finding, decision below).

## Decided: Ziehl-Neelsen TB smear (zn_tb_sputum_bacilli)

**USER RULING 2026-12-06: option (a)** (drop every version-9 training image that was a validation or test image in any
earlier version; 619 training images remain). The section 4 text that records it is still to be approved (section 3 above).

The wave-2 verifier found that the current release (v9) reshuffled the split. All 1,149 v9 training images are byte
copies of v7 images. 294 of them were official TEST images in an earlier version (113 in v7, 216 in v1-v5), and 530
were validation or test images. Options:

- (a) Recommended, the RAM precedent (section 4, 2026-11-28): drop every v9 training image that was a validation or
  test image in any earlier version. 619 training images remain.
- (b) Drop only the earlier test images. About 855 remain.
- (c) Skip the dataset.

The fix round implements (a) by exact byte match from the archives' central directories, so no image bytes are
fetched. Your stamp line will state it.
