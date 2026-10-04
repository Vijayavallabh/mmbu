# Tier-1b license review (2026-10-04)

111 new registry entries from the Tier-1b workflow (MRI, endoscopy/surgery, microscopy, ultrasound/X-ray gaps):
28 tier A, 47 tier B, 36 tier C (blocked). The 75 usable entries add 358 classes (43 MRI entries, 28 endoscopy,
11 ultrasound). Full per-entry terms and evidence: `docs/license_ledger.csv` and the YAMLs.

## Recommended decisions

| Group | Entries | Classes | Recommendation |
|---|---|---|---|
| Clean (tier A/B, no open question) | 36 | 161 | Approve |
| ShareAlike (ACDC x2, CAMUS x4, Lizard, RxRx1) | 8 | 28 | Approve; release-licence check before weights go public (same BY-SA / NC-SA question as Tier-1) |
| Conflicting sources, stricter reading already applied | 24 | 139 | Approve under the stricter reading, except the three items below |
| Specific rulings | 7 | 30 | See below |

### Items needing a policy decision

- **PI-CAI (picai_case_cspca, picai_cspca_isup, picai_cspca_lesion):** 134 of 1,500 studies are ProstateX
  test-cohort cases (mapping file shipped with PI-CAI). PI-CAI releases them as training data and TCIA calls the
  ProstateX benchmark deprecated. Recommendation: **drop the 134 cases** (consistent with excluding m2caiSeg's
  Cholec80 test-video frames).
- **KiTS23 (kits23_histology, kits23_segmentation):** CC BY-NC-SA; the README waives permission only for academic
  researchers and asks others to contact the organizers. Recommendation: **hold** until the organizer email answers
  question 7 (NC data for a for-profit-affiliated team) or KiTS confirms.
- **Cholec80-CVS (4 entries):** registered with Cholec80 videos 1-40 only (41-80 are the EndoNet evaluation subset).
  Recommendation: **approve as registered**.
- **LapGyn4 instrument count:** contains unidentified Cholec80 frames (possibly test videos). Recommendation: **exclude**.
- **Duke breast MRI FGT 2D / FGT+vessels 3D:** documentation gap (2D) and an unpublished author test split (3D).
  Recommendation: **hold**.
- **CheXmask (ChestX-ray8 masks):** masks are model-generated (HybridGNet), not human labels. Recommendation:
  **approve at low sampling weight** (generator recorded).
- **CVC-ClinicDB, SAR-RARP50 (2):** licence fine (tier B); download notes only. Recommendation: **approve**.

## Blocked (tier C, 36 entries)

No usable terms without written permission: ATLAS R2.0 (USC no-redistribution), CellCognition x4 (unclear),
EndoVis 2017 x3 (competition-only), fastMRI+ (NYU internal research only), HaN-Seg (ND), HPA single-cell
(conflicting terms), LLD-MMRI x2 (no redistribution), MHIST (ND), MMOTU x2 and TN3K x2 (unclear), M&Ms x2, MRNet x3,
SKM-TEA x3 (research-use agreements), OAIZIB-CM x2 (re-hosted OAI images), RSNA 2024 lumbar x3 (no redistribution),
SUN colonoscopy x4 (no redistribution of processed data), WCEBleedGen (YouTube frames).
Most knee/spine MRI sets are among them; the MSK-MRI gap remains (RadImageNet permission is still pending).

## Label renames to note

Nearly all are documented code expansions (DENTEX FDI tooth numbers, Lung-PET-CT-Dx histology letters, PI-CAI
'csPCa', ACDC 'RV/LV cavity'). One interpretive mapping: BBBC051 marker names to cell types ('CD 45' -> 'leukocytes',
'Nestin' -> 'podocytes'); the native strings remain as renderings.
