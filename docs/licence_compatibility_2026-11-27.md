# Licence compatibility: ShareAlike mixing (decision record, 2026-11-27)

**Decision (user, 2026-11-27): option 1.** Keep every CC BY-SA and CC BY-NC-SA dataset in training, release the models under
**CC BY-NC-SA 4.0**, and disclose the tension below. This is a record of how the licence terms interact, not a legal opinion.

## The issue
CC BY-SA 4.0 and CC BY-NC-SA 4.0 both have a ShareAlike condition (section 3(b)). If you share Adapted Material, the
licence you apply to your contributions must be:
- **BY-SA 4.0:** a CC licence with the same elements (BY-SA), this version or later, or a BY-SA Compatible License
  (GPLv3, Free Art License 1.3). All of these allow commercial use.
- **BY-NC-SA 4.0:** a CC licence with the same elements (BY-NC-SA), this version or later.

No licence meets both. So **if trained model weights count as Adapted Material** of the training images, a model trained on
both families cannot be shared under terms that satisfy both. Whether weights are Adapted Material is unsettled. Arguments
that they are not:
- weights do not reproduce the protected expression of the images;
- CC 4.0 section 2(a)(2) leaves uses covered by an exception or limitation (e.g. text-and-data-mining exceptions) outside
  the licence conditions.

The benchmark itself redistributes images from datasets under both licences.

## Scope (ledger and v7 inventory, 2026-11-27)
- **CC BY-SA 4.0, 19 ledger entries.**
  - In v7 training (17 entries, 13,538 samples, 2.3% of 581,891):
    - `msd_task01_braintumour`, `msd_task02_heart`, `msd_task04_hippocampus`, `msd_task05_prostate`, `msd_task06_lung`,
      `msd_task07_pancreas`, `msd_task08_hepaticvessel`, `msd_task09_spleen`, `msd_task10_colon`;
    - `deepdrid_artifact`, `deepdrid_clarity`, `deepdrid_dr_grading`, `deepdrid_field_definition`,
      `deepdrid_overall_quality`, `deepdrid_uwf_dr_grading`;
    - `isles2022`, `opencell`.
  - `red_lesion_endoscopy` is new in v8.
  - `shiraz_petct_lung` is evaluation-only (MSV-OOD), so it creates no Adapted Material.
- **Two entries have conflicting statements and were registered under the stricter BY-SA reading.**
  - `isles2022`: Zenodo record and Sci Data paper say CC BY 4.0; the organizers' GitHub README says CC BY-SA 4.0.
  - `red_lesion_endoscopy`: DataCite says CC BY 4.0; the publisher's record page says CC BY-SA.
- **CC BY-NC-SA, 64 entries in v7** (26.8% of samples), e.g. ACDC, AMOS22, CAMUS, CHAOS, Cholec80, DDR, EMIDEC, KiTS23,
  Lizard, MoNuSAC, MoNuSeg, PanNuke, SARAS, TotalSegmentator (NC-SA parts), ULS23.
- **Any non-commercial licence, 117 entries in v7** (47.9% of samples).

So the released models need a non-commercial licence in any case, and the BY-SA group is the minority in tension.

## What follows from the decision
1. **Model licence: CC BY-NC-SA 4.0** for both tracks.
   - It satisfies the BY-NC-SA ShareAlike clauses and the NC clauses.
   - BY and BY-NC data are compatible with it.
   - Under the strict reading it does not satisfy the BY-SA entries, and that risk is accepted.
2. **Disclosure in the model card and the final form's data disclosure**, alongside the per-dataset licence list from
   `docs/training_data_inventory.md`. Proposed text:
   > "Trained on datasets under CC BY 4.0, CC BY-NC 4.0, CC BY-NC-SA 4.0, CC BY-SA 4.0 and other research licences (full
   > list with licences and attribution in the data disclosure). The model is released under CC BY-NC-SA 4.0. Datasets
   > licensed CC BY-SA 4.0 (Medical Segmentation Decathlon tasks, DeepDRiD, ISLES 2022, OpenCell, Red Lesion Endoscopy)
   > were used for training; if model weights were considered adapted material of those datasets, their ShareAlike terms
   > would call for a CC BY-SA licence, which the non-commercial terms of other training datasets do not permit."
3. **Ledger:** each of the 19 BY-SA rows carries a note of this decision. Their tiers, approvals and terms hashes are
   unchanged.
4. **New BY-SA datasets** may still be approved under the usual ledger gate. This decision covers the mixing question for
   them as well, unless the user decides otherwise.
