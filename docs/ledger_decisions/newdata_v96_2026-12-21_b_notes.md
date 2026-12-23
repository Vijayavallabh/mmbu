# Ledger batch newdata_v96_2026-12-21_b: UAAL, GastroHUN, GIED (probe), BBBC041, Arvaniti, MILK10k

Prepared by the close-2 integration agent on 2026-12-22 on branch newdata-v96 (the file name keeps the approved date).
Nothing was stamped or downloaded: ledger decisions are the user's. The wave is
docs/overhaul_addendum_newdata_2026-12-21.md, approved by the user on 2026-12-21 at 14:58 CET. Compliance text C-3 (splits,
no pre-stamp archive reads) applies to every row, and C-1 (ISIC id-level check) to MILK10k.

## Read before stamping

**1. GIED is held out of this batch (coordinator, 2026-12-22 02:27 CET).** Four of its six classes (GERD, GERD Normal,
Polyp, Polyp Normal) probably overlap GastroEndoNet, an earlier release from the same hospital with two of the same authors
(CC BY-NC-ND 4.0, public since 2024-10-07). The overlap is not verified, and it cannot be checked, because GastroEndoNet is
tier C and never fetched. Stamping GIED would have made two rulings by the way:
- licence: earlier entries whose data carried two licences took the stricter one (otitismediakpj, mhsma_*, kits23_*), which
  here is no-derivatives, so tier C;
- date: docs/msv_ood_candidates.md excludes re-releases of images public before 2026-06-04 from the probe list, because such
  images could be MMBU sources.
The default is therefore to leave it out. The probe ood_v3 is then ABSENT, endoscopy is a blind cell, and the dev margins of
N3 and N2 against their comparators become 0 (NA-4). The registrar and the close agent recommended accepting it. The user
can still do so with a separate stamp of gied_gi_endoscopy; line 3 below describes the row for that case.

**2. BBBC041 question 3a: not answered by this stamp.** If the archive has its own train and test files, but nothing shows
which images are time-course images (the paper's holdout), may its training file count as the paper's training part? The
registrar and the auditor recommend yes. Until the user answers, that case is not READY.

**3. BBBC041 question 3b: not answered by this stamp.** If the archive has no partition and the time-course images cannot be
identified, is the entry dropped, or trained under the no-split clause (NU3), possibly with the paper's holdout in training?
The default is to drop it, and the auditor recommends that.

## Run it (user only)

```
cd /home/prachh/v/mmbu/.claude/worktrees/newdata-v96
uv run python tools/stamp_ledger_rows.py --batch docs/ledger_decisions/newdata_v96_2026-12-21_b.json           # dry run
uv run python tools/stamp_ledger_rows.py --batch docs/ledger_decisions/newdata_v96_2026-12-21_b.json --write   # stamp
```

The write is all-or-nothing. To leave a row out, delete its id from the JSON and dry-run again.

## The lines

**1. uaal_clinical_landmarks** (tier A, CC BY 4.0, terms_hash d0062c16d425). Licence: DataCite gives cc-by-4.0 on the concept
DOI and all four versions of figshare 26342779; the figshare licence field is empty; the paper's data statement names the
record and no other terms. Split: the official video-level training split of version 4 only (2,683 images, 7,035 labels), and
of it only images that were training images in versions 1 and 3 too; the 1,131 validation images are never extracted. Labels:
eight paper classes become six, with left and right merged for nostrils and vocal folds. After the stamp: the member list, the
category names, the grouping of the holdout (video, else image cluster), and the comparison with versions 1 and 3. Audit: PASS.

**2. gastrohun_stations** (tier A, CC BY 4.0, terms_hash a5adef54bb5a). Licence: figshare 27308133 and DataCite both say CC BY
4.0. Split: the official patient-level Train rows only (270 patients, 6,165 images); Validation and Testing images are never
fetched. Labels: the 22 stomach stations, only where all four experts agree (3,722 Train images in the paper, NA presumably
included); NA is dropped. After the stamp: the archive layout, the NA spelling, the 3,722 count and the member list. One
version only, so there is no earlier version to compare. Audit: PASS.

**3. gied_gi_endoscopy** (tier B, terms_hash f144d15553ec): EVALUATION ONLY, role msv_ood, the probe ood_v3; never trained,
now or later. Licence: DataCite gives CC BY 4.0, the figshare licence field is empty, and the description says the images "are
released solely for research and educational purposes", so it is read as research-only, as for dmid_*. Split: the record states
none; every image is evaluation material. Labels: the record's six categories; the healthy-esophagus and healthy-stomach
meanings come from the GastroEndoNet article. The probe takes at most 40 items per class and 240 in all, one per near-duplicate
group. After the stamp, before any image is used: IRB.pdf and Forwarding Letter.pdf are read as text (the user reads them if
they have no text layer), and a condition beyond research and educational use stops the entry; then the member list and the
near-duplicate calibration. "Spot" is defined nowhere public: if the documents leave it undefined, the default is to drop it
before the probe is pinned (at most 200 items remain); the user may keep it instead. Audit: FIX, with one must-fix (M1). This
close checked it at f520ff3: the audit's text is in the entry word for word, the stamp line has the added clause, terms_hash is
unchanged and the entry's tests pass.

**4. bbbc041_malaria** (tier B, CC BY-NC-SA 3.0, nc_hidden_only, terms_hash c8ac6e69adef). Licence: the BBBC041 page names the
licence and its holder; the release has no DOI, and the paper's data statement gives only the URL. Split: the paper trains on
the ex vivo Brazil and Southeast Asia sets and holds out the time-course set, so only the first two are trained. Labels: six
cell classes with boxes; "difficult" boxes are dropped; red blood cells serve box-grounded classification only. After the
stamp: the archive's size, layout, documents and split, all established again through the guarded downloader; the facts of the
disclosed pre-stamp read of 2026-12-21 01:14 are not used. Rulings 2 and 3 above apply. The auditor accepted the inference that
the 2017 paper's "Brazil" test data are the same time-course set. Audit: PASS.

**5. arvaniti_tma_gleason** (tier A, CC0 1.0, terms_hash e5564f87feba). Licence: CC0 1.0 in Dataverse and DataCite
(doi:10.7910/DVN/OCYCMP); the depositors are the paper's authors. Split: the paper names TMAs 111, 199 and 204 as training, 76
as validation and 80 as test. Only the eight training files are fetched (1.33 GB), and any TMA 76 mask in the training mask
archive is left out at extraction. Labels: benign and Gleason pattern 3, 4 and 5 from the masks; the unlabelled value is
ignored. For information: the paper reports informed consent for TMA 199 only; for the other TMAs it cites guidelines for
archival tissue and its ethics approvals. After the stamp: member names, spot naming, mask encoding, spots per TMA against
the paper (227, 176, 105) and the number of TMA 76 masks left out. Audit: PASS.

**6. milk10k_diagnosis** (tier B, CC BY-NC 4.0, nc_hidden_only, terms_hash 4dc644da0296). Licence: DataCite, the ISIC data page,
the per-image ISIC licences and the authors' Dataverse copy agree; the paper's own data statement could not be read (the
publisher answered 403). The stamp accepts that training the challenge models is non-commercial use, as for isic2019. Split:
the official training files only (10,480 images of 5,240 lesions); the Benchmark test files are never fetched. Every lesion
linked to an earlier ISIC image or lesion is excluded with both its images. Labels: the challenge's 11 broad categories.
Compliance text C-1 applies: no reference set is added. After the stamp: the linked-lesion list, column names, counts and the
hash dedup. Audit: PASS.

## After the stamp, before the first build (audit follow-ups; none changes a hash)

- UAAL: `uaal_members --compare` only writes the exclusion list. The intake must also add the `training_exclude` block that
  points to fetch_lists/uaal_training_exclude.json, or the exclusions do not apply.
- GastroHUN: drop the view-free renderings of A3, L3 and P3, which also describe A5, L5 and P5.
- Arvaniti: the planner decides the scale (1.0 or 0.5). All 61 benign training spots are in TMA 199, so the look of a TMA can
  give the class away.
- MILK10k and DERM12345 share the dermoscopy cap (1,364 rows).
- Coordinator: the earliest registrar runs of UAAL and MILK10k left no request log, and GastroHUN's first run logged no exact
  commands. Only their transcripts can confirm that they read no data before the stamp. The audits found no sign that they did.

## What this close did and checked

- Merged nd-uaal 2eeda30, nd-gastrohun f98b0c8, nd-gied f520ff3, nd-bbbc041 850ec55, nd-arvaniti 562ed33 and nd-milk10k
  0114c73. The ledger gained these six rows; every row that was there before is unchanged.
- Added the six fetch_config blocks as handed over, in one commit (a05c756).
- Corrected registry text in one commit (1232762), with no terms_hash change: "stamp batch b" for UAAL and GastroHUN; for
  BBBC041, two DataCite dates and the audit's acceptance of the inference.
- registry.validate: 0 errors on the six; 1 error over all 537 files, in gmai_vl_5_5m_audit.yaml, which is excluded by design
  and was failing before. registry.qa on the six: 2 warnings, both MILK10k catch-all names, reviewed as benign.
- Tests of the six entries, batch a, the registry, ledger, stamp tool, downloader, guard and adapters: 356 passed, 3 skipped
  (they need post-stamp files). tools/check_forbidden.py: 0 findings. ./init.sh was not run (first post-stamp integration).

Dry run of 2026-12-22 02:22 CET (exit 0, all six rows accepted):

```
stamp  uaal_clinical_landmarks: tier A, CC BY 4.0 (Creative Commons Attribution 4.0 International), the licenc
stamp  gastrohun_stations: tier A, CC BY 4.0 (Creative Commons Attribution 4.0 International), the licenc
stamp  gied_gi_endoscopy: tier B, CC BY 4.0 in DataCite (the figshare licence field is empty), but the r
stamp  bbbc041_malaria: tier B, CC BY-NC-SA 3.0 Unported (images and ground truth, by Jane Hung), stat
stamp  arvaniti_tma_gleason: tier A, CC0 1.0 (Creative Commons Zero v1.0 Universal, public domain dedicatio
stamp  milk10k_diagnosis: tier B, CC BY-NC 4.0 (Creative Commons Attribution-NonCommercial 4.0 Internati
dry run: nothing written (add --write)
```
