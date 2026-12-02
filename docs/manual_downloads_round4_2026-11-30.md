# Manual downloads, round 4, 2026-11-30

zenodo.org still answers the server with HTTP 403 (checked 2026-11-30), and several sources need the user's own login or
e-mail, so these need a person. Rounds 1-3 are complete except the items carried over in section A.

**How to hand files over:** keep the original file names and do not unzip.
- scp each file into `/home/prachh/work/mmbu/raw/<folder>/_downloads/`; every folder below exists.
- Use the Hugging Face repo `jvv7/mmbu-user` only after it is made private. Several items here (EndoVis, SUN, 5K+ CT,
  Messidor-2) may not be redistributed at all.
- The server checks bytes and md5 before extracting anything and never extracts test or validation members.

**Approval:** sections A and C are batch-5 entries the user approved on 2026-11-27 (checklist "defaults") or on
2026-11-30 ("approve all"). OCTA-500 and Cataract-1K (section B) are new: downloading them is the user's approval.
Sections B and C are being re-checked (workflow mmbu-round4-vet: licence, exact files, training-only parts, overlaps with
our data); items marked *after the check* wait for its result.

**Dropped after checks on 2026-11-30:** REFUGE and iChallenge-AMD/ADAM (IEEE DataPort "Standard Dataset", paid
subscription), EyePACS 2015 (Kaggle rules: "use the Data solely for the purpose and duration of the Competition"),
HeiChole (Videos/Full about 169 GB; not a known benchmark source; labels overlap Cholec80/CholecT50), inner-ear CT
(Zenodo 8277159, 22.8 GB, low value per GB).

**Received (2026-11-30, HF revision 79003c32, sizes checked):** BiCervi (9/9 files), the nasopharyngeal carcinoma MRI set
(3/3), the bony labyrinth set (23/23), CORN-Pro (`CORN-Pro.zip`, access granted), Messidor-2 (`Messidor2.zip`) and the
EndoVis 2018 fifth file. The server's own MEGA queue had fetched `miccai_challenge_release_4.zip` at 07:24; the user's
copy is byte-identical (sha256). Intake workflow mmbu-round4-intake builds them. Still needed: SUN colonoscopy and
5K+ CT, plus the items marked *after the check*.

## A. Access only the user can unlock (start these first; replies take time)

| Dataset | What to do | Files | Folder |
|---|---|---|---|
| SUN colonoscopy (permission granted) | Agree to the terms by e-mail; Mori Lab replies with a download path and a zip password | `sundatabase_positive_part1` and `part2` (about 21 GB) plus any annotation files; skip the four negative parts (about 44 GB). If the path is a plain web link, the link and password can instead go into a private 0600 file on the server | `sun_colonoscopy` |
| 5K+ CT fractured limbs | Ask the author (Santosh KC) for the password of the SharePoint folder linked in the README | The whole folder as one zip; not the public 5 MB sample | `fractured_limbs_ct` |
| CORN-Pro (RECEIVED 2026-11-30) | Zenodo access request for record 14263883 (the request must read "Your Name - Your Organization - Your Main Works - Your Usages About This Dataset"); then wait for the grant | All files of the record | `corn_pro` |

## B. Ready now

| Dataset | Source | Files | Folder |
|---|---|---|---|
| EndoVis 2018 RSS, fifth file (RECEIVED: MEGA queue 07:24 and the user's identical copy) | The organizers' e-mail (fifth MEGA link); the server's anonymous MEGA quota has failed on it (HTTP 509) for 12+ hours | `miccai_challenge_release_4.zip`, 1,418,042,148 bytes. scp only: written permission, no redistribution | `endovis2018_rss` |
| Messidor-2 (research and education only; approved 2026-11-30; RECEIVED) | Download form at https://www.adcis.net/en/third-party/messidor2/ (link arrives by e-mail) | The image archive(s); the server fetches the public grades itself | `messidor2` |
| OCTA-500 (new; CC BY 4.0; IEEE DataPort Open Access, free IEEE account), *after the check* | https://ieee-dataport.org/open-access/octa-500 | The label files and the 2D projection maps; skip the large 3D volume archives. Exact list after the check | `octa500` |
| Cataract-1K (new; Synapse, your account), *after the check* | Synapse (see the check result for the project id) | The labelled subsets only (segmentation, phases); not the 1,000 raw videos. Paste the folder listing as for HeiChole if unsure | `cataract1k` |

## C. Zenodo records (batch 5b, approved 2026-11-27 with the checklist defaults)

Sizes and md5 from the record JSON cached on 2026-11-27, before the block.

**Tier A (about 26 GB)**

| Dataset (batch-5 rank) | Record | Files, exactly | Folder |
|---|---|---|---|
| PENGWIN 2024 Task 1, pelvic fracture CT (87), *after the check* (scan provenance vs CTPelvic1K) | 10927452 | `PENGWIN_CT_train_images_part1.zip` (3,944,991,549 B, md5 1d7cd8dc537ba12c61165f1be3e86022), `PENGWIN_CT_train_images_part2.zip` (3,635,398,992 B, md5 308a619a9c24fbcfbd197127c4cb39fb), `PENGWIN_CT_train_labels.zip` (33,326,051 B, md5 77b3a29d528c719a917e6f90eb9b20d4) | `pengwin` |
| Nasopharyngeal carcinoma MRI segmentation (78; RECEIVED) | 13131827 | `primary_data.zip` (4,899,785,110 B, md5 e149ceb587925ee66320bb6b03de32c7), `images.zip` (753,084,647 B, md5 e9461cba21be1d088d4b82a15ecd4f3b), `inner_reliability.zip` (1,262,533 B, md5 8c50459a565df4ce1f6550998f25f2cc) | `npc_mri` |
| crossMoDA 2022 (73), *after the check* (overlap with our TCIA VS-SEG) | 6504722 | `crossmoda2022_training.zip` (7,790,163,571 B, md5 8d68fcd44eaee6b0a4371ce344e775cd), `infos_source_training.csv` (11,674 B, md5 415648070c02f3b55dea2854495d85c5), `training_source_GIF.zip` (191,669,317 B, md5 2ec93ca6800d3c7c267abc6befe394f1). Never `crossmoda2022_validation.zip` | `crossmoda2022` |
| BiCervi Pap smear classification (82; RECEIVED) | 18427609 | All nine files, 3,196,017,685 B in total: `README.pdf` (127,843, cca7b2fce1b3ab67ad690351df408feb), `NILM.zip` (1,581,096,274, 97a315e8911a3f4a0f357fc14dea5c94), `ASC-US.zip` (509,576,224, 69bc00b00bbb1a85df68eec60e566941), `HSIL.zip` (461,690,650, 4bcd503d7b65ee895b11139fafe8fc4b), `LSIL.zip` (338,587,234, 3158f398d1167de8c3d74193073f44e0), `ASC-H.zip` (199,638,780, 18ca5338bfef7eac2641e361b5f8fe84), `AGC.zip` (89,358,104, aa85da37b6953b54c54796fb56f24334), `SC.zip` (11,509,376, e492e5618a19b6f3a826e3a969e4c71f), `A.zip` (4,433,200, 0dafb23df6ea68cda1e1c0d9447b6634) | `bicervi` |
| Intrapartum ultrasound video, biometry (94), *after the check* (overlap with JNU-IFM / PSFHS, same group) | 17655183 | `DatasetV3.zip` (1,084,176,447 B, md5 548cd5d52e3459521522a526d0d25b1b) | `intrapartum_us` |
| Human bony labyrinth CT and micro-CT (83; RECEIVED) | 3355272 | All 23 files (0.69 GB in total; names and md5 in the record) | `bony_labyrinth` |

**Batch-5 'tier B' list (about 52 GB), *after the check*.** Correction 2026-12-01: HtHB and BAGLS-RT turned out to be
CC BY 4.0 (tier A, section E); ACOUSLIC-AI was skipped (section F).

| Dataset (rank) | Record | Files, exactly | Folder |
|---|---|---|---|
| ACOUSLIC-AI fetal abdominal circumference (55; CC BY-NC-SA 4.0) | 12697994 | `acouslic-ai-train-set.zip` (38,034,134,378 B, md5 3e3209f8ca55e83aa74ba3753810a6bf) | `acouslic_ai` |
| HuBMAP + HPA Hacking the Human Body (45) | 7545745 | `data.zip` only (12,181,450,411 B, md5 e7f8a1131f7e5e37934fc3fb0c65fb33); not `Team_1.zip` / `Team_2.zip` (winning solutions) | `hthb` |
| BAGLS-RT (51) | 7113473 | `training.zip` (1,807,990,421 B, md5 d47d04c1fc909d31f7756403b09599fd) and `_readme.md` (1,030 B, md5 2e63aab2c79f9a26a79960ea36b32837). Never `test.zip` | `bagls_rt` |

## D. Timing

Anything on the server by about Dec 2 midday goes into the v9.1 round (retrain Dec 3-4). Later arrivals go into a
refresh before the internal freeze (about Dec 15).

## E. Check results, 2026-11-30 11:40 (workflow mmbu-round4-vet2; details in the session scratchpad hf_r4/vet2_results.json)

| Item | Verdict | What to download | Why / conditions |
|---|---|---|---|
| BAGLS-RT (Zenodo 7113473) | **GO** | `training.zip` (1,807,990,421 B, md5 d47d04c1fc909d31f7756403b09599fd) and `_readme.md`; never `test.zip` | CC BY 4.0. 18,250 new frames from 211 videos (new cameras, light sources, nasal endoscope), not re-labels of BAGLS; intake hashes them against our BAGLS frames. Masks are grey-level: the adapter thresholds |
| HtHB (Zenodo 7545745) | **GO** | `data.zip` only (12,181,450,411 B, md5 e7f8a1131f7e5e37934fc3fb0c65fb33) | CC BY 4.0 (Kaggle terms do not carry over). data.zip also holds the hidden test sets with ground truth: only the 351 public training images are extracted. 157 of them (HPA kidney 99, colon 58) were the HtK paper's test set: excluded by default under the CTPelvic1K precedent unless the user rules otherwise. New label spaces: crypt, alveolus, prostate acinus, splenic white pulp, IHC glomerulus |
| Cataract-1K (Synapse syn52540135) | **GO** (modest value) | `synapse get -r syn53395491` (segmentation frames + annotations, 2.89 GB) and `synapse get -r syn53395146` (56 phase videos + phase CSVs, 4.16 GB) with the Synapse Python client; skip the 1,000 raw videos (93 GB), the segmentation videos, Lens_irregularity and Pupil_reaction | CC BY 4.0 (the wiki's link text carries a by-nc remnant; quote both). The web cart caps at 5 GB / 100 files, hence the client. No official split: hold out by case id, one namespace for both entries |
| OCTA-500 (IEEE DataPort open access) | **GO, password needed** | `Label.zip` (158 MB), `OCTA_3mm_part3.zip` (2.39 GB), `OCTA_6mm_part7.zip` (2.16 GB), `OCTA_6mm_part8.zip` (2.34 GB); skip `OCTA_6mm_part1-6` and `OCTA_3mm_part1-2` (OCT volumes, 29 GB) | CC BY 4.0, free IEEE login, but every archive is password-protected: e-mail chen2qiang@njust.edu.cn, subject "OCTA500: <organization>: <name>", body with Organization Detail, Main Works, Usages (replies are reportedly slow). Train only on IDs that are training in both published splits (10001-10180, 10301-10440); never extract 10181-10300 or 10441-10500. Likely misses v9.1; aim for the pre-freeze refresh. Password into a private 0600 file on the server |
| ACOUSLIC-AI (Zenodo 12697994) | optional | `acouslic-ai-train-set.zip` (38,034,134,378 B, md5 3e3209f8ca55e83aa74ba3753810a6bf) | CC BY-NC-SA 4.0, no overlap, but 38 GB for about 6,500 annotated frames of one structure with interpolated masks and no benchmark evidence |
| Intrapartum US video (Zenodo 17655183) | **NO** | - | Its training split re-cuts JNU-IFM (same 78 recordings; would put JNU-IFM holdout patients back into training); the rest is official validation/test |
| Cataract-1K JHU step labels | **NO** | - | Released 2026-08-03, after the MMBU cutoff; mostly model predictions |
| PENGWIN Task 1 (Zenodo 10927452) | **HOLD (recommend skip)** | - | 17 of its 100 training CTs are CTPelvic1K CLINIC training scans and about 11-13 more are probably CLINIC validation/test; its unreleased validation/test very probably include CLINIC training scans that ctpelvic1k_pelvic_bones trains on, which cannot be identified. Options: trim ctpelvic1k's CLINIC set, ask the organizers for the case ids, or accept and disclose; licence effectively CC BY-NC-SA 4.0 |
| crossMoDA 2022 (Zenodo 6504722) | **HOLD (recommend skip)** | - | Licence is CC BY-NC-SA 4.0 (the field says CC BY). Its London half is our TCIA VS-SEG data including our official test patients (would need a hard allow-list of the 105 Tilburg cases); the Tilburg half repeats a label space we already train on (ENT stayed at 0%); registering it would raise a validation-split ruling for vestibular_schwannoma_seg |

## F. User decisions, 2026-12-01

- PENGWIN Task 1 and crossMoDA 2022: skipped (not downloaded, not registered).
- UT-EndoMRI: approved as tier B under its non-commercial scientific-research user agreement; subjects D2-000 to D2-037 are
  never used (fetch_config exclude). Stamped by the user with tools/stamp_ledger_rows.py.
- Fetal planes and organs: the plane-classification entry only; the organ-mask entry is dropped (training_hold).
- HtHB (when data.zip arrives): the 157 HPA kidney and colon images that were the HtK paper's test set are excluded
  (CTPelvic1K precedent); 194 training images remain (lung, prostate, spleen).
- OCTA-500 (when the password arrives): only IDs that are training data in both published splits, 10001-10180 and
  10301-10440; 10181-10300 and 10441-10500 are never extracted.
- CholecInstanceSeg: skipped (its frames are Cholec80 / CholecT50 frames we already train on).
- EVISAN: completeness audit of sampled frames; detection only on frames found completely annotated.
- EndoVis 2018 RSS: conservative holds kept (198 presumed 2017 test frames excluded, sequences 3-6 held).
- SAGES CVS 2024: accepted as built (overlap with Endoscapes / Cholec80 test videos judged unlikely).
- GynSurg: redistribution_ok corrected to false on all three entries; rows re-approved by the user's stamp.
- ACOUSLIC-AI: skipped (user, 2026-12-01 evening: 38 GB for about 6,500 frames of one structure; not important).
- Duke breast MRI (FGT and vessels, 3D): stays held; the user asked the authors for their 70/15/15 split lists (no reply
  yet on 2026-12-01).
- E-mails without a reply on 2026-12-01 evening: OCTA-500 password, 5K+ CT password, SUN colonoscopy (Mori Lab). A polite
  reminder is drafted if nothing arrives by 2026-12-03; anything received by about 2026-12-07 can still make the
  pre-freeze data refresh.
- Model card: tier-C datasets are described as 'written permission from the data owner (on file)'; the people and
  organisations who granted permissions are not named (package/model_card.py PUBLIC_PERMISSION).
