# Ledger batch newdata_v96_2026-12-21_a: DERM12345 and the Kromp blastocyst set

Prepared by the coordinator agent on 2026-12-22 on branch newdata-v96. Nothing was stamped or downloaded, because ledger
decisions are the user's. The wave is docs/overhaul_addendum_newdata_2026-12-21.md, approved on 2026-12-21 at 14:58 CET.
The other six tier 1-2 entries and the probe follow in batch b.

## Run it (user only)

```
cd /home/prachh/v/mmbu/.claude/worktrees/newdata-v96
uv run python tools/stamp_ledger_rows.py --batch docs/ledger_decisions/newdata_v96_2026-12-21_a.json           # dry run
uv run python tools/stamp_ledger_rows.py --batch docs/ledger_decisions/newdata_v96_2026-12-21_a.json --write   # stamp
```

The write is all-or-nothing. To leave a row out, delete its id from the JSON and dry-run again.

## The lines

**1. derm12345_main_class.** DERM12345 (Harvard Dataverse doi:10.7910/DVN/DAXZ7P version 2.1), CC BY 4.0, tier A.
- Only the official patient-level training split is used (9,860 images per the paper), and of it only images that were
  training images in version 1.0 too (NA-10).
- The test zip and the test metadata of every version are never fetched.
- Labels are the five main classes: expert labels, partly histopathology-confirmed.
- ISIC overlap is covered by compliance text C-1; no reference set is added.
- Independent audit: PASS, no must-fix.

**2. kromp_blastocyst_expansion, kromp_blastocyst_icm, kromp_blastocyst_te.** Human blastocyst dataset, Kromp et al.
2023 (figshare 20123153 version 3), CC BY 4.0, tier A; one shared download.
- Only the official silver-standard training split is used, and of it only images that were training images in versions
  1 and 2 too (NA-10).
- The gold-standard test file and its 300 images are never opened.
- Labels are Gardner grades: expansion, inner cell mass, trophectoderm.
- The holdout is by image, because the release has no patient column.
- Independent audit: PASS, no must-fix. The combined cap over the three entries is 3,000 rows.

## After the stamp, before the first build (audit follow-ups; none changes a hash)

- DERM12345:
  - handle a version 1.0 table without a Split column;
  - stop for review if an id kept by both versions has another patient, or if the kept count falls far below the
    training count;
  - exclude the dfsp and mpd training rows by Sub Class, because the paper did not split those two by lesion (at most
    13 images in all). This is the conservative choice and is disclosed.
- Kromp:
  - also exclude training images that are byte copies of version 3's non-training images, by CRC-32 and size from the
    central directory;
  - save the first read of both central directories and both training tables before any check can raise.
