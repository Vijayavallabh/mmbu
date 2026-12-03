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

## Scope (ledger and v7 inventory, 2026-11-27; ledger and v9 inventory added 2026-12-02; v9.1 added 2026-12-03)
Entries are counted by the licence URL of their ledger row, as `package/model_card.py` counts them; the sample counts come
from `docs/training_data_inventory.csv` (v7 on 2026-11-27, v9 on 2026-12-02, v9.1 on 2026-12-03). v9.1 is the v9 data
round's third extension (built 2026-12-02): its inventory, the shard manifests with samples in `v9/shards` and `sft/v9`
all hold 836,312 rows from 406 datasets.
- **CC BY-SA 4.0: 19 ledger entries on 2026-11-27, 22 since 2026-12-02** (all tier A, all approved).
  - In v7 training (17 entries, 13,538 samples, 2.3% of 581,891):
    - `msd_task01_braintumour`, `msd_task02_heart`, `msd_task04_hippocampus`, `msd_task05_prostate`, `msd_task06_lung`,
      `msd_task07_pancreas`, `msd_task08_hepaticvessel`, `msd_task09_spleen`, `msd_task10_colon`;
    - `deepdrid_artifact`, `deepdrid_clarity`, `deepdrid_dr_grading`, `deepdrid_field_definition`,
      `deepdrid_overall_quality`, `deepdrid_uwf_dr_grading`;
    - `isles2022`, `opencell`.
  - `red_lesion_endoscopy` is new in v8.
  - `shiraz_petct_lung` is evaluation-only (MSV-OOD): no model is trained on it. Its MSV renders are adapted images,
    and any render shared outside the team must carry CC BY-SA 4.0 and the attribution (its ledger needs_human, item 1;
    wording corrected 2026-12-02).
  - Approved after this record was first written (added 2026-12-02): `verse_vertebrae` and `verse_fracture_grade`
    (VerSe, approved 2026-11-27 under the batch-5 defaults) and `cystoscopy_videos_lesions` (approved 2026-11-30, built
    2026-12-01, in the training data since v9.1).
  - In v9 training (20 entries, 20,858 samples, 2.7% of 761,471): the 17 v7 entries, `red_lesion_endoscopy`,
    `verse_vertebrae` and `verse_fracture_grade`.
  - In v9.1 training (21 entries, 21,318 samples, 2.5% of 836,312): the 20 v9 entries and `cystoscopy_videos_lesions`
    (460 samples). With FLARE22 and MSD Task03 (both below), the datasets that the card of a model trained on v9.1
    names in its ShareAlike line hold 28,184 samples (3.4%).
- **Two entries have conflicting statements and were registered under the stricter BY-SA reading.**
  - `isles2022`: Zenodo record and Sci Data paper say CC BY 4.0; the organizers' GitHub README says CC BY-SA 4.0.
  - `red_lesion_endoscopy`: DataCite says CC BY 4.0; the publisher's record page says CC BY-SA.
- **Two entries hold CC BY-SA images under another licence (added 2026-12-02).** From 2026-12-02 the model card names
  both in its ShareAlike line, as datasets that contain CC BY-SA images of the Medical Segmentation Decathlon
  (`SHAREALIKE_IN_PART` in `package/model_card.py`).
  - `flare22` (tier B, research-only reading): its ledger row applies another licence, but the CT images it trains on
    are Medical Segmentation Decathlon Task07 scans (CC BY-SA 4.0); its terms say "the images stay ShareAlike whatever
    the record tag says". It is in v9 and v9.1 (5,486 samples, 0.7% of each) and in v9pre.
  - `msd_task03_liver` (tier B; its ledger row applies CC BY-NC-SA 4.0 to conflicting statements): Task03 is the LiTS
    data. MSD releases it under CC BY-SA 4.0 (medicaldecathlon.com and Task03's dataset.json). The LiTS owners state
    "The data is licensed as CC BY-NC-SA." in their benchmark paper (arXiv 1901.04056 v2, section 3.2) and CC BY-NC-ND
    4.0 under "Data license" on their CodaLab challenge page (competitions.codalab.org/competitions/17094); both were
    re-read on 2026-12-02. User decision 2026-12-02: the entry is kept, MSD's CC BY-SA 4.0 re-release is treated as the
    operative licence for these LiTS scans, and the CodaLab NoDerivatives statement is not treated as binding for the
    MSD copy. The CT-ORG rejection of 2026-10-19, made on that NoDerivatives statement, is not revisited. The ledger row
    keeps its terms (tier B, applied as CC BY-NC-SA 4.0), and the user's batch `docs/ledger_decisions/2026-12-02b.json`
    wrote the decision into its notes. It is in v9 and v9.1 (1,380 samples, 0.2% of each) and in v9pre.
- **Not counted as BY-SA (the ledger applies another licence):**
  - `ctpelvic1k_pelvic_bones` (tier B, CC BY-NC-SA 4.0): its dataset 3 re-annotates MSD Task10 scans, but the entry
    reads only its CLINIC source (`adapter_args.sources`), so it trains on its 61 CLINIC training cases and on no MSD
    image. Its shard manifest in `v9/shards` (the v9.1 build) records `cases_sliced` 61 and `unused_masks:msd_task10`
    61, and all 2,142 rows of its shard come from CLINIC volumes (2,142 in v9 and in v9.1). Its ledger texts still
    credit the MSD Task10 images (CC BY-SA 4.0). It would count as BY-SA as soon as it reads those cases.
  - `dentex_diagnosis`, `dentex_enumeration`, `dentex_quadrant`: CC BY-NC-SA 4.0 applied; only the HierarchicalDet README
    says CC BY-SA 4.0.
  - `hthb_lung_alveolus`, `hthb_prostate_acinus`, `hthb_spleen_white_pulp` (built after v9; in v9.1 with 330, 460 and
    90 samples): CC BY 4.0 applied. The Human Protein Atlas's own investigators deposited the set under CC BY 4.0, which
    is also the HPA's licence today; the evidence records that the HPA licence was CC BY-SA 3.0 when the images were
    curated (2022) and CC BY-SA 4.0 from November 2024.
  - `hushem_head_shape`: CC BY 4.0 applied (the origin's record); only a Kaggle re-upload, which is not used, shows CC
    BY-SA 4.0.
  - `word_organs`: the README licenses the data GPL-3.0, a copyleft licence that Creative Commons lists as BY-SA
    compatible; the same owner limits the data to research, and that reading (tier B) is applied.
- **GPL-3.0-or-later (added 2026-12-02).** `papila_diagnosis` (PAPILA, GPL 3.0+, tier A; registered 2026-12-02 and
  stamped by the user's batch `docs/ledger_decisions/2026-12-02b.json`): on 2026-12-02 the user chose to include it
  after the GPL/NC caveat. GPL-3.0 is copyleft like BY-SA (Creative Commons declared GPLv3 a one-way BY-SA-compatible
  licence for version 4.0 on 8 October 2015): if trained weights counted as a work based on it, GPL licensing would be
  required, which the non-commercial data does not permit. It is in no shard build yet: its download and build are
  under way (its raw files arrived on 2026-12-03), with the other three glaucoma sets of that batch (`chaksu_glaucoma`,
  `hygd_gon`, `keh_glaucoma`). The user approved its docs/compliance.md section 5 bullet word for word on 2026-12-02,
  and the bullet is in compliance.md. Once it is trained on, the model card names it as GPL-3.0-or-later next to the
  CC BY-SA datasets.
- **CC BY-NC-SA, 64 entries in v7** (26.8% of samples), e.g. ACDC, AMOS22, CAMUS, CHAOS, Cholec80, DDR, EMIDEC, KiTS23,
  Lizard, MoNuSAC, MoNuSeg, PanNuke, SARAS, TotalSegmentator (NC-SA parts), ULS23. **88 entries in v9** (25.1% of
  samples) and **92 in v9.1** (23.7%).
- **Any non-commercial licence, 117 entries in v7** (47.9% of samples). **157 entries in v9** (45.0% of samples) and
  **172 in v9.1** (43.8%). These are the entries whose licence text in the inventory names NC or non-commercial use.
  Counting every tier B and C entry instead gives 175 entries in v9 (50.3%) and 196 in v9.1 (49.6%).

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
   - Update 2026-12-02, revised 2026-12-03: the list in this text predates VerSe, the cystoscopy videos, FLARE22's MSD
     images and the user's Task03 decision. With the entries and decisions of 2026-12-02 it reads "(the ten Medical
     Segmentation Decathlon tasks, Task03 Liver included, DeepDRiD, ISLES 2022, OpenCell, Red Lesion Endoscopy, VerSe,
     Sechenov cystoscopy videos; and the Medical Segmentation Decathlon images in FLARE22)": the entries of the
     docs/compliance.md section 5 list that the user approved as written (applied on 2026-12-03). The cystoscopy videos
     are in the training data since v9.1, so the text names them for a model trained on v9.1, not for one trained on v9
     or v9pre. PAPILA is stamped; once it is trained on, the text names it as a dataset licensed GPL-3.0-or-later, and
     its last sentence names both the ShareAlike and the copyleft terms, as the card does.
   - The model card does not copy this list: `package/model_card.py` builds its ShareAlike line from the ledger for each
     model. It names every dataset in that model's training data whose ledger licence URL is CC BY-SA, the entries of
     `SHAREALIKE_IN_PART` (FLARE22 and MSD Task03, as datasets that contain CC BY-SA images of the Medical Segmentation
     Decathlon), and every dataset whose ledger licence URL is the GNU GPL 3.0 (licence family GPL-3.0 or
     GPL-3.0-or-later). The line is labelled "ShareAlike" without GPL data, "ShareAlike and copyleft" when it names
     both kinds, and "Copyleft" when it names GPL datasets only. ODC-By 1.0 (`hygd_gon`) is a licence family of its own,
     attribution-only like CC BY, and is never named in this line. For a model trained on v9.1 the line names the 21
     CC BY-SA datasets, FLARE22 and MSD Task03; v9.1 holds no GPL dataset.
   - `tests/test_model_card.py` checks this against the ledger in two scans: one of the ledger as it stands, which reads
     the approved rows, and one with every pending row treated as approved, which reads the pending rows too. A scan
     fails when a row it reads has "BY-SA" or "Attribution-ShareAlike", in any case, in its licence terms, licence URL,
     licence evidence or attribution text, unless the card names the row that way or the test lists it, with the
     licence the ledger applies and a reason, in `SA_READ_OTHERWISE` (the rows under "Not counted as BY-SA" above,
     except `word_organs`). It also fails when a row it reads names a GNU licence in its licence terms or licence URL
     ("GPL", "AGPL" or "LGPL" at the start of a word, so "GPLv3" and "GPL-3.0" count too, or "GNU General Public" with
     or without "Affero", "Lesser" or "Library"), unless its licence URL is the GNU GPL 3.0 or the test lists it in
     `GPL_READ_OTHERWISE`: `word_organs`; `deepfluoro_hip_anatomy`, whose GPLv3 covers only code that is not used; and
     `cric_cervix_cells`, whose AGPL-3.0 covers only the website code, which is not used. The card names GNU GPL 3.0
     data only, so an AGPL or LGPL data licence stops the test until the card reads it. Every entry of these lists and
     of `SHAREALIKE_IN_PART` must be an approved or pending ledger row, and a scan that reads the row fails when the row
     no longer mentions the licence or no longer matches its entry. A pending row may be listed before the user stamps
     it: the first scan does not read it, and the second requires it to be named or listed. So a new registration that
     mentions CC BY-SA or a GNU licence under another licence URL fails the second scan until someone classifies it, and
     then passes both scans, before and after the stamp; a test shows this on a scratch copy of the ledger, together
     with table entries that must fail. MSD Task03 must be in `SHAREALIKE_IN_PART`, with the user's decision recorded
     in the batch `docs/ledger_decisions/2026-12-02b.json` and in the row's notes. CTPelvic1K must be in
     `SHAREALIKE_IN_PART` exactly when its registry entry reads its MSD Task10 cases, and, where the v9 shard build is
     on the machine, its v9 shard must hold CLINIC rows only.
   - The release candidates rc1b (`rc1b_t3_08b`, `rc1b_t2_9b`) were packaged from v9pre before the line named FLARE22
     and MSD Task03. Their README ShareAlike lines name the 18 CC BY-SA datasets of v9pre and omit those two, the only
     datasets missing (v9pre has no CTPelvic1K; the test compares the README lines where they are on the machine). The
     rc1 folders have no README.
3. **Ledger:** every row the decision covers carries a note of it. The 19 BY-SA rows of 2026-11-27 got it when the
   decision was recorded (commit a0565f8). The user's batches 2026-12-03c, d and e added it to the five later rows:
   `verse_vertebrae`, `verse_fracture_grade` and `cystoscopy_videos_lesions`; `flare22`, whose CT images are CC BY-SA;
   and `msd_task03_liver`, whose LiTS scans are used under MSD's CC BY-SA 4.0 by the user's decision of 2026-12-02.
   Batch 2026-12-03f corrected the note of `shiraz_petct_lung`: the row is evaluation-only, so "kept in training" does
   not apply. The batches changed notes only; tiers, approvals and terms hashes are unchanged. Only the user writes
   ledger notes (`tools/stamp_ledger_rows.py --ratify`).
4. **New BY-SA datasets** may still be approved under the usual ledger gate. This decision covers the mixing question for
   them as well, unless the user decides otherwise.
