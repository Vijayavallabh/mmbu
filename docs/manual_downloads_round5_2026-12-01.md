# Manual downloads, rulings and permission e-mails, round 5, 2026-12-01

This answers the user's question "what other approvals/datasets/interventions do you need from me?". It comes from the
round-5 sweep, which vetted 52 candidates against primary sources for the 49 rows of `docs/mmbu_source_coverage.csv`
that are missing or blocked: 10 GO, 9 permission e-mails, 3 HOLD and 30 NO. BACH and AIDA-E moved from e-mail to NO
under your GMAI-heavy drop basis; their drafts stay in section C in case you override it. The sweep also re-checked six
blocked ledger rows (ATLAS, MMOTU x2, PolypGen, TN3K x2) and the Duke 3D breast row, which is pending (held, tier B).
Statements marked *checked 2026-12-01* were re-read at about 20:00 UTC that day; those marked *checked 2026-12-02* were
re-read for this revision. zenodo.org still answers the server with HTTP 403. figshare, EBI, EBRAINS, the Broad, GitHub
and the Synapse API answer normally.

**Revised 2026-12-02** after a review of the first version (commit 5f07815):
- PCST's data licence is CC BY-SA 4.0 (its README), not CC BY 4.0: still tier A, now a CC BY-SA entry (R5).
- No step asks you to accept terms that nobody has read: the DigestPath and AIDA-E join forms are read first, and you
  decide after. PANDA's Kaggle rules are the ones you pasted on 2026-11-27 (D1).
- BACH and AIDA-E fall under your GMAI-heavy drop basis and are not sent unless you override it.
- Benchmark item counts are no longer given as reasons to get data; they appear only as contamination notes.
- E-mail fixes: SLID (what the article and repository say), PolypGen (the for-profit sentence), SKM-TEA (training scans
  only). C9 (Duke) is now a reminder. ACOUSLIC-AI is skipped (your decision, 2026-12-01).
- B1 item 3 (BraTS-PEDs): the Synapse path, the terms text and what the set adds (masks, no diagnosis labels).

**Revised again 2026-12-02**, after verification of the second version (commit f1643ae), on the current registry
(integ-1202):
- PANDA (D1, R12) quotes the rules you pasted on 2026-11-27 and no longer asks you to paste them. If you re-decide, the
  tier reading comes first (the `hpa_scc2021` precedent).
- The EyePACS drop is attributed to the round-4 doc; the ledger has no EyePACS row.
- C4 says which terms link fails and how. C5 lists every file of the SLID repository. C9 and section A say that you
  asked "the authors", as the records do.
- New ruling R17: compliance section 5's BY-SA list lacks three approved CC BY-SA rows (VerSe x2, the cystoscopy videos),
  and FLARE22 trains on CC BY-SA MSD images under another licence. Exact text is ready for you.
- Status refreshed: lizard stamped (your batch 2026-12-01d) and built; your official-split rulings of 2026-12-01 are
  applied and in compliance section 4; vLLM do_not_track is done. The HF repo is still public, and no round-4 file has
  arrived (*checked 2026-12-02*, 04:04 UTC).
- `docs/mmbu_source_coverage.csv` was regenerated with its tool (column `checked_2026_12_02`). No status changed (34
  missing, 15 blocked); four rows got new notes (DigestPath, CoNSeP, synthetic fluorescent, specular).

**Revised a third time 2026-12-02**, after verification of the third version (commit 7f84054), on registry-v1
(b1b233b):
- CTPelvic1K is not a CC BY-SA entry and trains on no CC BY-SA images (its own licence, CC BY-NC-SA 4.0, is ShareAlike
  too). Its dataset 3 re-annotates MSD Task10 scans, but it trains on its 61 CLINIC cases only (the v9 shard records the
  61 MSD Task10 masks as unused). In that version only FLARE22 trained on CC BY-SA MSD images under another licence
  (MSD Task03 joined it in the fourth revision). R17, the model card and the licence-compatibility record now say so.
- R17 is one exact text for compliance section 5: the ShareAlike list, a GPL-3.0-or-later bullet for PAPILA (you chose
  on 2026-12-02 to include it) and, shown in place and unchanged, the ODC-By tier-A line you approved on 2026-12-02. The
  model card now names GPL datasets next to the ShareAlike ones. R17 lists four reading questions (HtHB is the fourth),
  and R5 refers to R17's single text.

**Revised a fourth time 2026-12-02**, after verification of the fourth version (commit f6dba78) and your decisions of
14:20, on round5-sweep with integ-1202c (25a8728) merged:
- Both section 5 texts you approved word for word are now in `docs/compliance.md`: the ODC-By tier-A line (07:10) and
  PAPILA's GPL-3.0-or-later bullet (14:20). R17 keeps only what remains: the ShareAlike list and the ledger notes. Of
  its four reading questions, your decision answers Task03's, DENTEX and HtHB need no action (now part of the draft's
  basis), and WORD's GPL-3.0 statement stays as one optional question.
- MSD Task03: the LiTS owners state CC BY-NC-SA in their benchmark paper and CC BY-NC-ND 4.0 on their CodaLab challenge
  page; the third and fourth versions left the CodaLab statement out. You kept Task03 with MSD's CC BY-SA 4.0
  re-release as the operative licence for its LiTS scans, the NoDerivatives statement not binding for the MSD copy, and
  the CT-ORG rejection of 2026-10-19 not revisited. So Task03 is now in R17's ShareAlike list, and the model card names
  it next to FLARE22 as a dataset that contains CC BY-SA images of the Medical Segmentation Decathlon. Its ledger row
  keeps its terms (applied as CC BY-NC-SA 4.0, tier B).
- Wording: the Shiraz correction note no longer says the row "creates no Adapted Material" (its MSV renders are adapted
  images, and any render shared outside the team must carry CC BY-SA 4.0), and ULS23's unused Parts 2-6 are described as
  re-packagings of other publishers' data, MSD Task06/07/10 among them, not as "MSD-derived".
- Model card: HYGD's ODC-By 1.0 reads as its own licence family, attribution-only like CC BY, and the tier A text names
  ODC-By and no longer calls tier A "permissive" (CC BY-SA and GPL datasets are tier A too). The licence tests also
  scan for AGPL and LGPL (`cric_cervix_cells`: its AGPL-3.0 covers only the website code), and they run with pending
  rows treated as stamped.

**Revised a fifth time 2026-12-03**, after verification of the fifth version (commit 373a236), on round5-sweep with
registry-v1 merged (a2718df, then 0c47b17): the v9.1 training data, your section 5 approval and your ledger batches.
- R17 is done. The section 5 text you approved as written replaced the first "ShareAlike mixing" sub-bullet of
  `docs/compliance.md` (8ee7eba). Your batches wrote the ShareAlike notes into the ledger (6e0802f): 2026-12-03c for
  `verse_vertebrae`, `verse_fracture_grade` and `cystoscopy_videos_lesions`, 2026-12-03d for `flare22` and
  2026-12-03e for `msd_task03_liver`; 2026-12-03f corrected the note of `shiraz_petct_lung`.
- Glaucoma: your batch 2026-12-02b stamped `chaksu_glaucoma`, `hygd_gon`, `keh_glaucoma` and `papila_diagnosis`. Their
  download and build are under way: their raw files arrived on 2026-12-03, and none of them has a compact cache or a
  shard yet.
- MSD Task03 stays in training by your decision of 2026-12-02, and batch 2026-12-02b wrote that decision into the row's
  notes.
- OCTA-500: you uploaded it to `jvv7/mmbu-user` on 2026-12-02 (16:09-16:16 UTC, revision 39cae9b4: `Label/`,
  `OCTA_3mm/` and `OCTA_6mm/`, 187,802 files), and an agent is registering it. It has no registry entry or ledger row
  yet.
- v9.1 (836,312 rows from 406 datasets) holds the cystoscopy videos (460 samples), so the card of a model trained on it
  names 21 CC BY-SA datasets, FLARE22 and MSD Task03. `docs/licence_compatibility_2026-11-27.md` has the v9.1 counts.
- Licence tests: a pending row may now be classified before your stamp. The scan of the ledger as it stands reads
  approved rows only, and the scan with pending rows treated as approved requires each pending row that mentions CC
  BY-SA or a GNU licence to be classified. The fifth version required every classified row to be approved, so a
  registration with such a row failed both scans until the stamp, which comes after the merge.

**How to hand files over**
- Keep the original file names and do not unzip.
- The Hugging Face repo `jvv7/mmbu-user` was **still public** at 04:04 UTC on 2026-12-02 (an anonymous API request got
  HTTP 200, as at 20:00 UTC the day before), and progress.md records it still public at about 02:00 on 2026-12-03,
  after your OCTA-500 upload. Make it private before you upload anything from this round. Until then use scp only.
- Data whose terms forbid redistribution go by scp only, even after the repo is private. The tables below say which.
- Order of steps:
  1. An agent registers the dataset (YAML plus a pending ledger row).
  2. You stamp the ledger row.
  3. The file is placed on the server: you scp it, or an agent copies it from the private mirror.
  4. An agent builds the dataset.
- You can download to your own machine at any time. Only the placement on the server waits for the stamp. The server
  folders are `/home/prachh/work/mmbu/raw/<folder>/_downloads/`. The registering agent creates each folder, and the
  folder names below are proposals.
- The server checks byte counts and md5 before it extracts anything. It never extracts test or validation members.

**Timing**
- The v9.1 round has closed: its training data (836,312 rows from 406 datasets) was merged on registry-v1 on 2026-12-03
  (e9b5c25).
- The pre-freeze refresh needs data on the server by about **Dec 7**. The freeze is about Dec 15.
- The earlier permission rounds are a good sign. All 12 requests sent on 2026-11-28 were granted the same day.
  They covered CellCognition, Kvasir-Capsule, SUN, GynSurg, M&Ms, HaN-Seg, BTCV-Cervix, BUSI, LC25000, Herlev, EndoVis
  and 5K+ CT; the permission texts are in the ledger rows.
- So e-mails sent on Dec 2 can still make Dec 7 when the data owner answers quickly and an agent can fetch the data.

## A. Summary

**What this round adds if everything lands**
- Four MMBU submodalities that are empty in our training data get data:
  - Differential Fluorescent Microscopy (Caco-2 VirtualStaining);
  - Multiphoton Microscopy (Bass two-photon boutons, MiniVess);
  - 3D Ultrasound (mouse-embryo HFU volumes);
  - Specular Microscopy (Freiburg).
- MMBU Fig. 3b shows about 120, 120, 180 and 60 images in these four buckets.
- The synthetic-fluorescent bucket (about 540 images) gets its probable source, PCST. Today no trainable record carries
  that submodality.
- Pediatric brain-tumour MRI comes from BraTS-PEDs, the public route to CBTN images.
- CoNSeP adds colorectal fibroblast, muscle and endothelial nuclei, which the Lizard, PanNuke and MoNuSAC label sets
  lack.
- The e-mails could add more classes:
  - histology: DigestPath (signet-ring cells; benign vs malignant colonoscopy tissue);
  - knee MRI and pediatric echo: SKM-TEA, EchoNet-Pediatric;
  - slit-lamp photographs: SLID, 14 classes;
  - ovarian ultrasound: MMOTU, 8 classes;
  - thyroid ultrasound: TN3K.
- BACH (histology) and AIDA-E (endomicroscopy) are left out under your GMAI-heavy drop basis (C3, C4).

**What I need from you, in order**
1. **Now (2 minutes):** make `jvv7/mmbu-user` private. Rotating the server's HF token is still open from
   session-handoff.md.
2. **Dec 2 morning (about 40 minutes): send e-mails C1, C2 and C5-C10 (section C).**
   - Before C2, open the DigestPath join form without submitting it (section C2). Join only if it shows no terms, or
     after its terms have been read here and found acceptable.
   - C9 is a reminder: you asked the authors for the split lists earlier and have had no reply.
     **Correction 2026-12-13:** no earlier request had been sent; see C9.
   - Not C3 (BACH) or C4 (AIDA-E): both fall under your GMAI-heavy drop basis. Send them only if you override it.
   - Before sending C10 (BBBC003), you can choose to make ruling R10 instead.
3. **Dec 2 (about 20 minutes): three downloads (section B, items 1-3).**
   - PCST and the Bass set come from Zenodo, from a network other than the server's.
   - The BraTS-PEDs training zip comes from Synapse after you accept its self-sign terms, whose text was read and is
     summarized in item 3.
   - Put all three in the private mirror.
4. **Rulings R1-R16 (section B2).** Reply "defaults" to accept every default, or name the ones you change. R17 is done:
   you approved its section 5 text as written, and your batches wrote the ledger notes (2026-12-03).
5. **Stamp the batch** once the registrations are merged. You get one ready-to-run `tools/stamp_ledger_rows.py` command.
6. **Round-4 items** (the drop folders `sun_colonoscopy`, `fractured_limbs_ct` and `octa500` were still empty at
   04:58 UTC on 2026-12-03):
   - SUN colonoscopy: Mori Lab's download path and zip password.
   - 5K+ CT: the SharePoint password from Santosh KC.
   - OCTA-500: done. You uploaded it to `jvv7/mmbu-user` on 2026-12-02 (16:09-16:16 UTC), and an agent is registering
     it from there.
   - ACOUSLIC-AI: skipped (your decision, 2026-12-01).
7. **If time allows:** e-mails C11-C13. C14-C16 are optional, and C16 (PadChest, 1.02 TB) is not worth it before the
   freeze.

**Outside this document** (session-handoff.md, 2026-12-01 16:30, minus what progress.md records as done by 2026-12-02):
- send the team note `scratch/coordinator/incident_s6/team_note_2026-12-01.md`;
- set the team name for packaging;
- fill in the Step-1 form by Dec 10 (POC account).

## B. GO items

### B1. Prioritized list (your downloads first)

Licences are quoted from the primary hosts, with tiers as in compliance section 5. "Dec 7" means the item can be on the
server by about Dec 7.

| # | Item (proposed folder) | What you do | Files, exactly | Licence (tier) | To the server | Dec 7 | Why |
|---|---|---|---|---|---|---|---|
| 1 | PCST synthetic cells, Burgess et al. (`pcst`) | From another network, open https://zenodo.org/records/7388245 and download the two files. Check the md5s. Skip `mefs.tar.gz` and `README_mefs.md`. | `README_PCST.md` (5,463 B, md5 8d7dd9fc71c55023bbd325be88cac179) and `PCST_subsets_processed.tar.gz` (2,469,499,015 B, md5 15ad15bb49c81dcfd25392bcd35376d8). Only if the intake finds no per-condition labels in the subset: `PCST.tar.gz` (21,830,490,054 B, md5 25a327c92c25b11a2a80cd26a0307f0c). *Checked 2026-12-01.* | README_PCST.md: "Synthetic data is licensed under a Creative Commons Attribution-ShareAlike 4.0 International License" (the code: "released under the MIT license"). The record's licence field says `cc-by-4.0`. It is registered under the stricter one, CC BY-SA 4.0, as were ISLES 2022 and Red Lesion Endoscopy. The README's file tree lists a DATA_LICENSE file; the intake reads it before the stamp. (A, ShareAlike: R5) | Private mirror or scp | yes | Probable source of MMBU's synthetic bucket: it comes from the same group as MMBU and Micro-Bench. It has 27 generator conditions (eccentricity x contour randomness x texture scale, 3 levels each) with cell and nucleus masks. Micro-Bench uses PCST, so the uBench hash dedup drops matching cells. The labels are generator parameters (disclosed), and the class names come from the README and paper only. The authors are MMBU authors, so no contact is needed or wanted. |
| 2 | Two-photon axonal boutons, Bass et al. 2017 (`bass_2p_boutons`) | From another network, download `Data.zip` from https://zenodo.org/records/215600 and check the md5. | `Data.zip` (584,872,065 B, md5 e15ab6244a85e8ebf744fb38c5906a51): 100 TIFFs at 512x512, split 80 train / 20 test. Only the 80 training images are used. *Checked 2026-12-01.* | CC BY 4.0 (A) | Private mirror or scp | yes | First multiphoton training data (MMBU Fig. 3b: about 120 multiphoton images, Neurology). Adds 'bouton' boxes for detection and box-grounded items. A plausible, unconfirmed source. |
| 3 | BraTS-PEDs 2023, the public route to CBTN images (`brats_ped`) | Sign in to Synapse with the account you used for Cataract-1K. Open the BraTS 2023 project (syn51156910) > Data (syn64952532) > BraTS-PED (syn51514108) > file syn51615054 (*checked 2026-12-02*). Accept the self-sign access requirement 9606684, 'BraTS 2023 Post-Challenge Data Access'. It is attached to the Data folder, so it covers all BraTS 2023 data, and it needs neither certification nor a validated profile. Its text was read on 2026-12-01: the data are CC-BY-NC (non-commercial use only); publications must cite the BraTS papers and carry the attribution statement it gives; and you consent to Sage Bionetworks sharing your download activity, Synapse username and profile information with the organizers. It does not restrict training or the release of NC weights. If the text you see differs, stop and paste it into the session. Download only this file. Never download `ASNR-MICCAI-BraTS2023-PED-Challenge-ValidationData.zip` (syn51929861, no labels). | `ASNR-MICCAI-BraTS2023-PED-Challenge-TrainingData.zip`: 99 cases with T1, T1CE, T2, FLAIR and segmentation, as NIfTI. The size shows only after you accept. It is probably about 1 GB, since the BraTS 2021 NIfTI release held about 12 GB for 1,470 cases (an estimate). | "CC-BY-NC License Restriction: The Data is subject to a CC-BY-NC license." (access requirement 9606684) (B, same terms as `brats2021`) | Private mirror or scp | yes | Pediatric brain-tumour sub-region masks in MRI, the largest hidden modality. The zip carries images and segmentations only, with no per-case diagnosis labels, so it adds masks, not diagnosis classes. Probably the origin of the 'Cbtn' and 'Asnr' discovery tokens (weak evidence). No overlap with the adult BraTS entries. The direct CBTN routes (request form and DUA, or dbGaP) stay excluded as controlled access. |
| 4 | CoNSeP (`consep`) | First send e-mail C8, because the file is offline. When a link arrives, download `consep_dataset.zip` unchanged. Then make ruling R8. | `consep_dataset.zip`, about 800 MB (third-party figure). It holds Train (27 tiles) and Test (14 tiles), at 1000x1000 and 40x, with `.mat` labels. Only Train is used. | "Released under the Apache 2.0 license" (TIA HoVer-Net page, revision of 28 Oct 2022, Wayback capture 2023-03-30) (A) | Private mirror or scp | if TIA answers | 7 nuclear classes in colorectal adenocarcinoma. Fibroblast, muscle and endothelial are absent from the Lizard, PanNuke and MoNuSAC label sets. The test tiles also settle the open CoNSeP question in lizard / pannuke_colon. |
| 5 | Caco-2 VirtualStaining, Trizna et al. 2023 | Stamp only. An agent fetches the file from figshare. | `2022-09-06 Dataset Update.zip` (505,793,307 B, md5 4231cc57b26b8bf8c4e6114fc28584ed). It holds 252 fields of view, each with a phase-contrast image and two fluorescence images. *Checked 2026-12-01.* | CC BY 4.0 (figshare 10.6084/m9.figshare.21971558.v1) (A) | Agent, direct | yes | The record itself uses the phrase "differential fluorescent microscopy", MMBU's submodality name (Fig. 3b: about 120 images, Biology). Labels: camptothecin vs control, two staining schemes, and dead vs all/viable cells per channel. Held out by field of view. |
| 6 | Specular microscopy, Daniel et al. 2019 (Freiburg) | Ruling R2, then stamp. An agent fetches the file at the pinned commit. | `images_and_labels.zip` (3,088,191 B) from GitHub `daboe01/SREP-18-33533B` at commit 1f04db3691 (*checked 2026-12-01*). It holds 385 Topcon SP-3000 images from 385 patients with cell-centroid dots; 61 images are ungradable and 36 are flagged for multiple guttae. | README: "You may freely use these data for your research. However, you are obliged to cite our article if you publish anything that is based on this dataset." No LICENSE file. (B under R2) | Agent, direct | yes | The only open specular-microscopy set from before MMBU (Fig. 3b: about 60 images, Ophthalmology). Adds gradable vs ungradable labels, guttae flags if the zip carries them, and Pass-2 metadata. |
| 7 | Mouse-embryo high-frequency ultrasound volumes, Qiu et al. (BioImage Archive S-BIAD686) | Stamp; take R4's default. An agent fetches the files from EBI. | Training files only (*checked 2026-12-01*): 192 volumes (6.04 GB), 185 BODY masks (10.44 GB) and 178 BV masks (2.27 GB), about 18.8 GB. Never the 50 test volumes (0.44 GB) or their 88 masks (3.63 GB). Alternative: the S-BSST401 zip (1,962,457,845 B) filtered by the S-BIAD686 split. | No licence attribute. The BioImage Archive FAQ says such data fall under the EMBL-EBI Terms of Use, "which places no restrictions on use or redistribution"; the IEEE DataPort copy is CC BY 4.0. (A) | Agent, direct | yes | The only identified match for the empty 3D Ultrasound bucket (Fig. 3b: about 180 images; Fig. 9 files it under Biology). Masks: 'brain ventricle' and 'body'. The embryonic-stage folders (E10 to E14) give a stage label. No human subjects. |
| 8 | MiniVess two-photon cerebrovasculature (EBRAINS) | Ruling R3, then stamp. An agent fetches the files from the public bucket, no login needed. | 211 objects, 984,676,438 B: 70 raw NIfTI volumes, 70 masks, 70 JSON files and the licence PDF (*checked 2026-12-01*) | DataCite and the bucket's `Licence (CCBY-NC-SA).pdf` say CC BY-NC-SA 4.0, while the KG page says CC BY 4.0. It is registered under the stricter one. (B) | Agent, direct | yes | A second neurology multiphoton source, with 'blood vessel' masks (U-Net output proofread by hand; disclosed). Grouped by subject: 58 subjects (40 wild-type mice, 11 in a group named 'Alzheimer-mice', 7 rats). |
| 9 | BBBC005 synthetic cells (Broad) | Stamp; take R6's default. An agent fetches the files. | `BBBC005_v1_images.zip` (1.8 GB, 19,200 TIFs) and `BBBC005_v1_ground_truth.zip` (12 MB, 1,200 masks) | "Anne Carpenter has waived all copyright and related or neighboring rights to blurred synthetic images and ground truth" (CC0) (A) | Agent, direct | yes | More synthetic-fluorescent data. Labels: stain (cell body vs nuclei), focus-blur level, foreground masks. Not a known MMBU source and not a benchmark source. |
| 10 | v7labs lung annotations on Kermany training CXRs | Stamp. An agent fetches the file from GitHub. | `annotations/all-images-coco.zip` (35,212,157 B, COCO polygons). The images are already on the server (`kermany2018_cxr`). | Annotations "CC4.0", linked to CC BY 4.0 (README); images on the same terms as `kermany2018_cxr` (B) | Agent, direct | yes | A cheap proxy for an unidentified CXR anatomical-region source: human-reviewed 'lung' masks, with boxes derived from them. Only Kermany's official training images are used, and none of the 517 third-party Cohen images. Low value. |

### B2. Rulings and stamps only you can give

Defaults are in brackets. Lines that touch `docs/compliance.md` or `configs/denylist.yaml` come back to you as exact
text before anything changes. Here a default only means "prepare it".

- **R1.** Make `jvv7/mmbu-user` private before uploading anything from this round. [required]
- **R2. Freiburg specular set (item 6).** Rule it tier B under the reading behind your Messidor-2 approval (2026-11-30,
  stamped 2026-12-01): released weights are not a copy of the data, the same reading as for Kvasir, CVC-ClinicDB and
  LLD-MMRI item 6a.
  - This reverses its rejection in registry batch 4 (`docs/registry_batch_2026-11-27.md` section 3, under the batch-4
    defaults you accepted), which read "does not cover a released model".
  - The Freiburg grant is broader than Messidor-2's and has no copy ban.
  - [recommended: yes]
- **R3. MiniVess (item 8).** Register it under CC BY-NC-SA 4.0, the stricter of the two primary statements.
  [default: yes]
- **R4. Mouse-embryo volumes (item 7).** Take the S-BSST401 zip (1.96 GB) if a member review shows that its files map
  one-to-one onto the S-BIAD686 split. Otherwise take the S-BIAD686 training files (18.8 GB). Use one copy only.
  [default]
- **R5. PCST (item 1).** Register it under CC BY-SA 4.0, the stricter of its two statements (README vs record), so it
  joins the BY-SA group of your 2026-11-27 ShareAlike decision at tier A. With the CC BY-SA licence URL in its ledger
  row, the model card's ShareAlike line names it without further change. Compliance section 5 needs no new text for it:
  its ShareAlike text (R17, applied 2026-12-03) says that later CC BY-SA approvals join the group through the ledger
  gate. Take the subset and the README now, and the 21.8 GB archive only if per-condition labels are missing. [default]
- **R6. BBBC add-ons.** The optional extras are BBBC004 (CC BY-NC-SA 3.0, tier B), BBBC024 and BBBC031 (CC BY 3.0).
  [default: BBBC005 only]
- **R7. v7labs (item 10).** Use Kermany's official training images only; the test folder is dropped by file name.
  [default: yes]
- **R8. CoNSeP test tiles.** Hash the 14 official test tiles as a reference set (hash only, never trained on). Add the
  crop-tolerant check against pannuke_colon and lizard, because PanNuke cut CoNSeP tiles into patches and lizard's 16
  consep regions are whole CoNSeP tiles.
  - This is a compliance section 4 addition, prepared only once the zip arrives.
  - It also answers lizard's open question of whether to keep its consep regions. lizard was stamped (your batch
    2026-12-01d) and built on 2026-12-02 with its dpath regions only; its consep regions stay excluded until then.
  - [recommended: yes]
- **R9. GMAI-MMBench crop-tolerant check for DigestPath training images** (the Lizard procedure), and for BACH's only if
  you override C3. It is needed only if the data arrive, because benchmark items cut from these sets are probably crops.
  This is a compliance section 4 addition. [recommended: yes]
- **R10. BBBC003.** The page's only licence sentence was copied from BBBC004 and names "The Synthetic 1 images ... by
  Pekka Ruusuvuori", so it does not name these images. Choose:
  - (a) send e-mail C10;
  - (b) accept that sentence as the operative licence (CC BY-NC-SA 3.0, tier B), as a documented exception like
    BTCV-Cervix.
  - [default: (a); decide (b) on Dec 7 if no answer has come]
- **R11. ATLAS split** (only if USC agrees, e-mail C11). R3.0 re-designates the 300 former R2.0 testing scans as
  training data. The registry excludes them for now. [default: keep them excluded]
- **R12. PANDA** (section D1). Your decision of 2026-11-27 stands: you pasted its Kaggle rules that day, recorded the
  licence blocker as cleared, and kept PANDA out under the defaults (size, 512 px grading). If you re-decide, settle
  the tier first: the ledger put `hpa_scc2021`, whose Kaggle rules have similar 7A (non-commercial use) and 7B (no
  redistribution) clauses, in tier C. [default: stays no]
- **R13. BraTS-derived positive/negative box set** (section D1). [default: hold]
- **R14. Denylist additions.**
  - SD-198 goes into `excluded_datasets`.
  - These copies go into `forbidden_mirrors`: the unlicensed Hugging Face re-hosts `resyhgerwshshgdfghsdfgh/SD-198` and
    `Agarwalmehul/SD-198`, and the unauthorised FGADR Kaggle re-uploads `kaggle:nabilhezil/yamlfgadr5` and
    `kaggle:yr809634157/ddrfgadr-2513`.
  - [recommended: yes]
- **R15. Chakshu IMAGE** (figshare 20123135, CC BY 4.0, verified by the sweep), a clean source of the optic-cup labels
  that G1020 would have given.
  - Contents: 1,345 fundus images from 3 devices, optic disc and cup masks from 5 experts, a normal / glaucomatous
    decision, and an official split of 1,009 train / 336 test (Train.zip 8.63 GB).
  - An agent can register and fetch it, with no outward step.
  - Status 2026-12-03: you chose Chákṣu in the glaucoma round of 2026-12-02. It is registered as `chaksu_glaucoma`
    (the majority glaucoma decision on the 1,009 official training photographs) and stamped by your batch 2026-12-02b,
    and its download and build are under way (its raw files arrived on 2026-12-03). Its optic disc and cup masks, the
    labels this ruling is about, are left for a later entry of the same download group: the cup lies inside the disc,
    so their encoding needs your choice (the entry's registry notes).
  - [optional: no unless you want optic-cup coverage]
- **R16. Stamp the batch.** When the registrations are merged on registry-v1, an agent writes
  `docs/ledger_decisions/<date>.json` and dry-runs it. You then run
  `uv run python tools/stamp_ledger_rows.py --batch docs/ledger_decisions/<date>.json --write`. Permission-based rows
  join later batches as replies arrive.
- **R17. Compliance section 5: the ShareAlike list and ledger notes** (found 2026-12-02; it does not depend on this
  round's data). **Done on 2026-12-03.**
  - The ODC-By tier-A line (your approval of 07:10 on 2026-12-02) and PAPILA's GPL-3.0-or-later bullet (14:20) are in
    `docs/compliance.md` word for word.
  - You approved the replacement of the first "ShareAlike mixing" sub-bullet as written, and it is in
    `docs/compliance.md` (8ee7eba). It names the BY-SA entries of 2026-12-02, VerSe and the Sechenov cystoscopy videos
    included, and FLARE22, whose CT images are MSD Task07 scans under another ledger licence. It records your Task03
    decision (MSD's CC BY-SA 4.0 re-release as the operative licence for its LiTS scans; the CodaLab NoDerivatives
    statement not binding for the MSD copy; the CT-ORG rejection not revisited; the row keeps applying CC BY-NC-SA 4.0,
    tier B), and it says that Shiraz PET/CT is evaluation-only.
  - Your batches wrote the ledger notes (6e0802f). 2026-12-03c, d and e added the 2026-11-27 ShareAlike note to
    `verse_vertebrae`, `verse_fracture_grade`, `cystoscopy_videos_lesions`, `flare22` and `msd_task03_liver`;
    2026-12-03f corrected the note of `shiraz_petct_lung`, which said "kept in training" although the row is
    evaluation-only; and 2026-12-02b wrote your Task03 decision into that row's notes.
  - `ctpelvic1k_pelvic_bones` is not a CC BY-SA entry and trains on no CC BY-SA images (its own licence, CC BY-NC-SA
    4.0, is ShareAlike too): its dataset 3 re-annotates MSD Task10 scans, but it trains on its 61 CLINIC cases only.
  - The model card's ShareAlike line names each CC BY-SA dataset that a model was trained on, FLARE22 and MSD Task03 as
    datasets that contain CC BY-SA images of the Medical Segmentation Decathlon, and every dataset whose ledger licence
    is the GNU GPL 3.0 (`package/model_card.py`; for v9.1, the 21 CC BY-SA datasets, FLARE22 and MSD Task03). The card
    reads HYGD's ODC-By 1.0 as attribution-only, like CC BY. `docs/licence_compatibility_2026-11-27.md` has the v9.1
    counts (22 CC BY-SA rows, 21 of them in v9.1) and records Task03, FLARE22 and PAPILA.
  - The draft's optional question (WORD's GPL-3.0 statement;
    `/home/prachh/work/mmbu/scratch/agents/round5-sweep/compliance_s5_final.md`) has no recorded answer, so its default
    stands: no change.

## C. Permission and access e-mails

**Rules for every draft.** These facts must stay true:
- the team has a for-profit affiliation, which each draft states;
- the use is non-commercial research for the Stanford MMBU challenge;
- the data are never redistributed;
- the challenge requires the trained weights on a public Hugging Face repository, released under CC BY-NC-SA 4.0 with
  the data cited.

Never add a question about whether a dataset is used in MMBU. Fill in the bracketed fields and send each draft from your
own account. Paste replies into the session; an agent then records them in the dataset's `license.permission` and
prepares a stamp.

None of the recipients below is an author of the MMBU paper (author list of arXiv 2606.06696 read 2026-12-01). Two
datasets in this round come from MMBU authors, and nobody should contact those authors: PCST (Burgess, Nirschl) and
SD-198 (first author Sun).

| # | Data owner | Datasets (registry ids) | To | Send | A yes unlocks |
|---|---|---|---|---|---|
| C1 | Stanford AIMI | EchoNet-Pediatric; SKM-TEA (`skm_tea_*`); MRNet (`mrnet_*`) as an optional line | aimicenter@stanford.edu, cc reddyc@stanford.edu, arjundd@stanford.edu, akshaysc@stanford.edu | Dec 2 | EchoNet-Pediatric: LV tracings on 4,424 PSAX and 3,176 A4C pediatric videos (a possible source, inferred from a Fig. 2 thumbnail). SKM-TEA: 155 knee MRIs with 6 tissue masks and 16 pathology box types. MRNet: 3 exam labels. You download from Redivis. |
| C2 | DigestPath 2019 organizers | DigestPath 2019 | support@digestpath-challenge.org, cc lijiahui@sensetime.com | Dec 2, after reading the join form (C2) | Signet-ring-cell boxes; benign vs malignant colonoscopy tissue with lesion masks. |
| C3 | BACH (ICIAR 2018) organizers | BACH | iciar2018.histochallenge@gmail.com | not sent: GMAI-heavy drop basis, unless you override | Normal / Benign / InSitu / Invasive (400 images) and WSI region masks. A 10.4 GB zip from Zenodo, which you download. |
| C4 | AIDA-E organizer (Padova) | AIDA-E celiac and Barrett CLE sets | enrico.grisan@dei.unipd.it | not sent: GMAI-heavy drop basis, unless you override | 7 confocal laser endomicroscopy classes (181 + 262 images). Fills the empty Endomicroscopy bucket. |
| C5 | Zhejiang University (Eye Center) | SLID | xpf1900@zju.edu.cn, yejuan@zju.edu.cn | Dec 2 | 2,617 slit-lamp images in 14 classes with pupil, cornea and conjunctiva masks: a new label space. An agent fetches it from GitHub (720.9 MB). |
| C6 | Beihang University / Beijing Shijitan Hospital | MMOTU (`mmotu_otu2d`, `mmotu_ceus`) | lyushuchang@buaa.edu.cn, chenlijiang@buaa.edu.cn, cc baiwp@bjsjth.cn | Dec 2 | 8 ovarian tumour categories with lesion masks on 1,000 + 70 training images. An agent fetches it (0.14 GB). |
| C7 | Sun Yat-sen University / Zhujiang Hospital | TN3K (`tn3k_nodule`, `tn3k_diagnosis`) | haifangong@outlook.com, liguanbin@mail.sysu.edu.cn, cc chenghui_123@foxmail.com, gzchenfei@126.com | Dec 2 | Thyroid nodule masks and benign / malignant labels on 2,879 trainval images. An agent fetches it (0.14 GB). |
| C8 | TIA Centre, Warwick | CoNSeP (access only, Apache 2.0) | tia@warwick.ac.uk | Dec 2 | Item 4 of section B1. |
| C9 | Duke (Lew et al.) | `duke_breast_mri_breast_fgt_vessels_3d` (split lists only) | christopher.lew@duke.edu (bounced 2026-12-13); sent 2026-12-13 to maciej.mazurowski@duke.edu and the TCIA help desk | Not sent before 2026-12-13 (correction) | Breast, FGT and blood-vessel masks on the 70 training subjects. An agent fetches them from TCIA (CC BY-NC 4.0). |
| C10 | Broad Bioimage Benchmark Collection | BBBC003 | imagingadmin@broadinstitute.org | Dec 2, or ruling R10 | 15 DIC mouse-embryo images with foreground masks (2.5 MB). The only match for a paper example. An agent fetches it. |
| C11 | USC (ATLAS team) | `atlas_stroke_lesion` | sliew@usc.edu, cc npnl@usc.edu | if time | Stroke-lesion masks on 1,153 R3.0 training T1w MRIs (1,453 under ruling R11). Each person who accesses the data must apply; 8.2 GB. May miss Dec 7. |
| C12 | VARPA, Universidade da Coruña | OCTAGON and VICAVR | joaquim.demoura@udc.es, noelia.barreira@udc.es | if time | OCTAGON: FAZ masks, healthy vs diabetic and plexus depth on 213 OCT-A images. VICAVR: artery vs vein on 58 fundus images. |
| C13 | EndoCV / University of Leeds | `polypgen` | s.s.ali@leeds.ac.uk, cc ali.sharib2002@gmail.com, plus the company form | if time | Polyp masks and boxes from 5 more centres. The class is already trained, so the value is low. |
| C14 | Rotterdam Eye Hospital / Universiteit van Amsterdam | AIROGS train set; the 50-image Rotterdam specular set | research@coendevente.com, cc j.p.viguerasguillen@tudelft.nl | optional | AIROGS: RG / NRG on 101,442 images (55 GB, which you download). Specular: 50 images with cell-edge masks. |
| C15 | Universidad Tecnológica de Bolívar | Specular images of OSF project 75kmu | agmarrugo@utb.edu.co | optional | 90 images with cell and guttae masks (healthy 42, FECD 48). |
| C16 | BIMCV (Valencia) | PadChest | bimcv@gva.es | not before the freeze | 174 radiographic findings, but 1.02 TB. |

### C1. Stanford AIMI: EchoNet-Pediatric and SKM-TEA (and optionally MRNet)

**Why:**
- EchoNet-Pediatric is a possible MMBU source (inferred, medium-weak evidence): a Fig. 2 Cardiology segmentation
  thumbnail shows a 112x112 PSAX frame with an LV mask.
- We train no knee MRI at all: every registered knee-MRI entry (SKM-TEA, MRNet, fastMRI+, OAIZIB-CM) is blocked, and
  MRI is the largest hidden modality. SKM-TEA has 6 tissue masks and 16 pathology box types.
- MRNet (registered, blocked) has the same owner and the same agreement, so it costs one optional line.
- All three agreements allow only "personal, non-commercial research purposes" and forbid derivative works.
- AIMI also sells commercial licences, so a yes is uncertain.

**Addresses:**
- To: aimicenter@stanford.edu
- Cc: reddyc@stanford.edu (EchoNet-Pediatric); arjundd@stanford.edu and akshaysc@stanford.edu (SKM-TEA authors)

Subject: Permission request: EchoNet-Pediatric and SKM-TEA for a non-commercial research model

> Dear Stanford AIMI team, Dr Reddy, Dr Desai and Dr Chaudhari,
>
> I am [name], [role] at [affiliation, including the company]. Our team is building a research vision-language model for
> the Stanford MMBU biomedical benchmark challenge, which requires the trained weights to be published on Hugging Face.
> We would like to train it on two Stanford AIMI datasets:
> - EchoNet-Pediatric: the A4C and PSAX videos with their left-ventricle tracings;
> - SKM-TEA: the training scans with their tissue segmentations and pathology boxes; the validation scans only to
>   evaluate the model, and never the test scans.
> [Optional, delete if not wanted: - MRNet: the training exams with their abnormal / ACL tear / meniscal tear labels.]
>
> The research use agreements allow personal, non-commercial research and do not allow derivative works, so we are
> asking for written permission for:
> - training the model on these data, for non-commercial research only;
> - releasing the trained weights under CC BY-NC-SA 4.0, for non-commercial use, without ever redistributing the data
>   themselves;
> - citing the datasets and their papers, and listing them in our public data disclosure.
>
> Our team has a for-profit affiliation, which is why we ask explicitly. If this use would need a commercial licence,
> please tell us and we will not use the data.
>
> Thank you very much,
> [name]
> [affiliation, e-mail]

Only if permission is granted: register on Redivis and accept the agreements (if one says more than the terms quoted
above, paste it into the session first). Download the EchoNet-Pediatric A4C and PSAX folders with their CSVs and the
SKM-TEA training data (its validation data only for evaluation). Hand them over by scp only; the agreements forbid
redistribution.

### C2. DigestPath 2019: data use agreement and permission

**Why:**
- It adds new label spaces: signet ring cells, and benign vs malignant colonoscopy tissue with lesion masks.
- MMBU evidence is context only (coverage CSV): the paper's Fig. 1 names it among about 20 datasets commonly used in
  existing VLM evaluation sets and does not say MMBU uses it.
- No licence is published. The organizers' own page says "please contact ... and signature the agreement".

**Before sending:**
1. Sign in with the team grand-challenge account and open
   https://digestpath2019.grand-challenge.org/participants/registration/create/. Joining can itself accept terms. If the
   form shows terms or a consent checkbox, do not submit it: paste the text into the session and stop there. Never
   accept terms that restrict use to the challenge or forbid training or releasing models.
2. If the form shows no terms, request to join. Once you are in, paste any terms on the Download page into the session.
   Do not download yet.
3. The e-mail can go out either way: it asks for the agreement itself.

**Addresses:**
- To: support@digestpath-challenge.org. The organizers' own site is offline, so this address may bounce.
- Cc: lijiahui@sensetime.com (the challenge page's "Email organizers" address)

Subject: DigestPath 2019 training data: data use agreement and permission for a research model

> Dear DigestPath organizers,
>
> I am [name], [role] at [affiliation, including the company]. Our team is building a research vision-language model for
> the Stanford MMBU biomedical benchmark challenge, which requires the trained weights to be published on Hugging Face.
> We would like to use the DigestPath 2019 training data (signet ring cell detection and colonoscopy tissue
> segmentation).
>
> Your dataset page asks users to contact you and sign the agreement. Could you send us the data use agreement and
> access to the training set? We would use it for:
> - training the model on the training images and their annotations only (we would never seek the test data);
> - releasing the trained weights under CC BY-NC-SA 4.0, for non-commercial use, without ever redistributing the
>   images themselves;
> - citing the challenge papers and listing the dataset in our public data disclosure.
>
> Our team has a for-profit affiliation; the use is non-commercial research. If you would prefer that we not use the
> data this way, we will not use it.
>
> Thank you very much,
> [name]
> [affiliation, e-mail]

Paste the agreement into the session before signing it, so the tier can be set. If you sign, ruling R9 applies. Hand the
data over by scp only until the terms are known.

### C3. BACH (ICIAR 2018): not sent unless you override the GMAI-heavy drop basis

**Why not by default:**
- BACH is small and benchmark-heavy, your GMAI-heavy drop basis: 266 GMAI-MMBench items come from it (ICIAR 2018:
  Cls 28, Seg 238), against 400 images and 30 WSIs, and OmniMedVQA uses it too. On 2026-10-31 you rejected
  `biomeditech_rpe` on this basis ("small and benchmark-heavy", `docs/registry_batch_2026-10-31.md`), the basis of the
  compliance section 4 drops.
- MMBU evidence is weak: one discovery-pool token, 'Bach' (coverage CSV).
- Its labels are distinct breast-histology classes, but the Zenodo record says: "YOU CANNOT CHANGE THEM IN ANY WAY OR
  USE THEM COMMERCIALLY" (CC BY-NC-ND 4.0), so training would need written consent.
- Send the draft below only if you override the drop basis; ruling R9 then applies too.

**Addresses:**
- To: iciar2018.histochallenge@gmail.com
- Cc: the data owners named on Zenodo record 3632035, Antonio Polónia, Catarina Eloy and Paulo Aguiar (i3S / Ipatimup /
  INEB). Use the addresses on their institutional pages; they were not verified here.

Subject: Permission to train a research model on the BACH (ICIAR 2018) training data

> Dear BACH organizers, Dr Polónia, Dr Eloy and Dr Aguiar,
>
> I am [name], [role] at [affiliation, including the company]. Our team is building a research vision-language model for
> the Stanford MMBU biomedical benchmark challenge, which requires the trained weights to be published on Hugging Face.
> We would like to train it on the BACH training data (ICIAR2018_BACH_Challenge.zip: the labelled microscopy images and
> the annotated whole-slide images).
>
> The dataset is licensed CC BY-NC-ND 4.0, and training a model is an adaptation that the licence does not allow without
> your consent. We are therefore asking for written permission for:
> - training the model on the training images and labels only (never the test set);
> - releasing the trained weights under CC BY-NC-SA 4.0, for non-commercial use, without ever redistributing the
>   images themselves;
> - citing your publications and listing the dataset in our public data disclosure.
>
> Our team has a for-profit affiliation; the use is non-commercial research. If you would prefer that we not use the
> data this way, we will not use it.
>
> Thank you very much,
> [name]
> [affiliation, e-mail]

If permission is granted:
1. From another network (Zenodo blocks the server), download only `ICIAR2018_BACH_Challenge.zip` (10.4 GB, md5
   8ae1801334aa943c44627c1eef3631b2). Never download the test archive.
2. Hand it over by scp only.
3. Ruling R9 applies.

### C4. AIDA-E (ISBI 2016) CLE sets: not sent unless you override the GMAI-heavy drop basis

**Why not by default:**
- AIDA-E is small and benchmark-heavy, the same basis as C3: GMAI-MMBench lists 187 AIDA-E classification items,
  against 181 + 262 images in the two CLE sets.
- It is the only labelled CLE set found and would fill the empty Endomicroscopy bucket. The celiac set has NR, VA, CH
  and VACH; the Barrett set has GMP, BAR and NPL.
- Its terms are referenced but unread. Both home pages say "Please read first the challenge terms and conditions", but
  neither link reaches them. On the celiac page the link leads back to the home page. On the Barrett page it points to
  the misspelled host aidasub-clecbarrett.grand-challenge.org, which answers 404, while the challenge itself is at
  aidasub-clebarrett. Both Data pages answer 403 to anonymous requests (*checked 2026-12-02*).

**Only if you override:** with the team grand-challenge account, open
https://aidasub-cleceliachy.grand-challenge.org/participants/registration/create/ and
https://aidasub-clebarrett.grand-challenge.org/participants/registration/create/. If a form shows terms or a consent
checkbox, do not submit it: paste the text into the session and stop there. Never accept terms that restrict use to the
challenge or forbid training or releasing models. Otherwise request to join, paste the Data-page terms into the session
once you are in, and do not download yet. The e-mail below asks for the terms in any case.

**Address:** To: enrico.grisan@dei.unipd.it. This is the address on the organizers page; it may be stale.

Subject: AIDA-E (ISBI 2016) celiac and Barrett CLE training sets: access and terms of use

> Dear Dr Grisan,
>
> I am [name], [role] at [affiliation, including the company]. Our team is building a research vision-language model for
> the Stanford MMBU biomedical benchmark challenge, which requires the trained weights to be published on Hugging Face.
> We would like to use the training sets of the AIDA-E sub-challenges on celiac disease and Barrett's oesophagus
> (confocal laser endomicroscopy).
>
> Both challenge pages ask participants to read the challenge terms and conditions first, but on the celiac page the
> link leads back to the home page, and on the Barrett page it points to an address that does not exist
> (aidasub-clecbarrett.grand-challenge.org). Could you send us the terms, and tell us how to obtain the two training
> sets? We would use them for:
> - training the model on the official training images and their class labels only (never the test sets);
> - releasing the trained weights under CC BY-NC-SA 4.0, for non-commercial use, without ever redistributing the
>   images themselves;
> - citing the challenge and its papers, and listing the data in our public data disclosure.
>
> Our team has a for-profit affiliation; the use is non-commercial research. If you would prefer that we not use the
> data this way, we will not use it.
>
> Thank you very much,
> [name]
> [affiliation, e-mail]

If you get the data, hand it over by scp only until the terms are known. Without AIDA-E, the only endomicroscopy option
is the Edinburgh FLIM set in section D1, a weak match.

### C5. SLID slit-lamp images (Zhejiang University): permission

**Why:**
- SLID has a cataract class and an anterior-segment label space that we lack: 13 lesion classes plus normal, and pupil,
  cornea and conjunctiva masks.
- The article (Data description) says the dataset is publicly accessible on GitHub but names no licence for the data;
  its CC BY covers the article. The repository holds Annotations.csv, the image zip (720.9 MB, Git LFS) and two git
  configuration files (.gitattributes, .gitignore), with no README or LICENSE (*checked 2026-12-02*).
- The addresses are the article's correspondence addresses (Europe PMC full text, PMC12832839).

**Addresses:** To: xpf1900@zju.edu.cn, yejuan@zju.edu.cn

Subject: Permission to use the SLID slit-lamp image dataset for training a research model

> Dear Dr Xu and Prof. Ye,
>
> I am [name], [role] at [affiliation, including the company]. Our team is building a research vision-language model for
> the Stanford MMBU biomedical benchmark challenge, which requires the trained weights to be published on Hugging Face.
> We would like to train it on your SLID slit-lamp image dataset (Frontiers in Digital Health, 2026).
>
> Your article says the dataset is publicly accessible on GitHub, but neither the article nor the repository names a
> licence for the data, so we would like to confirm that this use is acceptable:
> - training the model on the images, the lesion classes and the region masks in Annotations.csv;
> - releasing the trained weights under CC BY-NC-SA 4.0, for non-commercial use, without ever redistributing the
>   images themselves;
> - citing your article and listing the dataset in our public data disclosure.
>
> Our team has a for-profit affiliation; the use is non-commercial research. If you would prefer that we not use the
> data this way, we will not use it.
>
> Thank you very much,
> [name]
> [affiliation, e-mail]

### C6. MMOTU ovarian tumour ultrasound (Beihang University): licence and permission

**Why:**
- The blocked rows `mmotu_otu2d` and `mmotu_ceus` hold 8 ovarian categories with lesion masks, a label space no other
  entry has.
- No primary source states a data licence. The repository's Apache-2.0 LICENSE is MMSegmentation's code licence.
- GitHub issue #8, which asks the same question, is still unanswered: only another user's reminder of 2026-11-14, and
  the repository is unchanged since 2025-08-18 (*checked 2026-12-01*).
- The addresses come from the arXiv v4 author block and the README contact.

**Addresses:**
- To: lyushuchang@buaa.edu.cn, chenlijiang@buaa.edu.cn
- Cc: baiwp@bjsjth.cn (Department of Gynecology and Obstetrics, Beijing Shijitan Hospital, where the images come from)

Subject: MMOTU dataset: licence and permission to train a research model

> Dear Dr Lyu, Prof. Chen and Prof. Bai,
>
> I am [name], [role] at [affiliation, including the company]. Our team is building a research vision-language model for
> the Stanford MMBU biomedical benchmark challenge, which requires the trained weights to be published on Hugging Face.
> We would like to train it on the MMOTU dataset (OTU_2d and OTU_CEUS).
>
> We could not find a licence for the images and annotations: the repository's LICENSE file is the MMSegmentation code
> licence, and GitHub issue #8 asks the same question. Could you confirm that the following use is acceptable?
> - training the model on the official training lists only (train.txt / train_cls.txt of OTU_2d and OTU_3d), never the
>   test lists;
> - releasing the trained weights under CC BY-NC-SA 4.0, for non-commercial use, without ever redistributing the
>   images themselves;
> - citing your arXiv paper and its Pattern Recognition version, and listing the dataset in our public data disclosure.
>
> Our team has a for-profit affiliation; the use is non-commercial research. If you would prefer that we not use the
> data this way, we will not use it.
>
> Thank you very much,
> [name]
> [affiliation, e-mail]

### C7. TN3K thyroid ultrasound (Sun Yat-sen University): licence and permission

**Why:**
- The blocked rows `tn3k_nodule` and `tn3k_diagnosis` are possible sources. TN5000 already covers benign / malignant
  thyroid nodules, so the value is moderate, but the data are small and an agent can fetch them right after a yes.
- Both repositories state MIT for the code only and are unchanged (*checked 2026-12-01*).
- Addresses:
  - Gong and Cheng: the ACL README's contact section.
  - Li and Chen: the affiliations of the PubMed record 36812810.

**Addresses:**
- To: haifangong@outlook.com, liguanbin@mail.sysu.edu.cn
- Cc: chenghui_123@foxmail.com, gzchenfei@126.com

Subject: TN3K thyroid ultrasound dataset: licence and permission to train a research model

> Dear Dr Gong, Prof. Li, Dr Cheng and Dr Chen,
>
> I am [name], [role] at [affiliation, including the company]. Our team is building a research vision-language model for
> the Stanford MMBU biomedical benchmark challenge, which requires the trained weights to be published on Hugging Face.
> We would like to train it on TN3K: the trainval images and nodule masks from the TRFE-Net repository and the benign /
> malignant labels from the ACL repository.
>
> Both READMEs release the code under the MIT License but state no licence for the images, masks or labels. Could you
> confirm that this use is acceptable?
> - training the model on the trainval images, masks and labels only (never the 614 test images);
> - releasing the trained weights under CC BY-NC-SA 4.0, for non-commercial use, without ever redistributing the
>   images themselves;
> - citing your papers and listing the dataset in our public data disclosure.
>
> Two short questions, if you have a moment: how were the benign / malignant labels confirmed (pathology or cytology),
> and is the TNCD set in the ACL README the same image set as TN3K?
>
> Our team has a for-profit affiliation; the use is non-commercial research. If you would prefer that we not use the
> data this way, we will not use it.
>
> Thank you very much,
> [name]
> [affiliation, e-mail]

### C8. CoNSeP (TIA Centre, Warwick): download link

**Why:** CoNSeP is item 4 of section B1. No permission is needed (Apache 2.0). However, the HoVer-Net page now needs a
Warwick login, and the TIA data index lists CoNSeP as "Temporarily not available".

**Address:** To: tia@warwick.ac.uk (TIA Centre; the page's contact is Simon Graham)

Subject: CoNSeP dataset: current download link

> Dear TIA Centre team,
>
> I am [name], [role] at [affiliation, including the company]. We would like to use the CoNSeP dataset (Graham et al.,
> HoVer-Net, Medical Image Analysis 2019), which your page released under the Apache 2.0 license. The HoVer-Net data
> page now asks for a Warwick login, and the TIA data index lists CoNSeP as temporarily not available.
>
> Could you send us a current download link for consep_dataset.zip? We would train a research vision-language model for
> the Stanford MMBU biomedical benchmark challenge on the Train folder only, release the weights under CC BY-NC-SA 4.0
> without redistributing the data, and cite the HoVer-Net paper. Our team has a for-profit affiliation; the use is
> non-commercial research.
>
> Thank you very much,
> [name]
> [affiliation, e-mail]

### C9. Duke 3D breast / FGT / vessel segmentations: split lists (reminder)

**Correction 2026-12-13:** no earlier request had been sent (the 'reminder' framing was wrong). On 2026-12-13 the user's first request, to christopher.lew@duke.edu, bounced (address not found); the same day the user sent the request to the senior author, maciej.mazurowski@duke.edu, and to the TCIA help desk. Reply wanted by 2026-12-18; the row stays held until the lists arrive.

**Why:**
- You asked the authors for the subject lists earlier and have had no reply, so this is a short reminder. The records
  (round-4 doc; progress.md, 2026-12-02) say only that the authors were asked, not to whom or when the e-mail went, so
  the draft below leaves both to you.
- The licence is fine: TCIA, CC BY-NC 4.0, tier B. The ledger row `duke_breast_mri_breast_fgt_vessels_3d` is pending
  (held) only because Lew et al. 2024 state "The 100 patients were randomly split into training, validation, and test
  sets with a 70%/15%/15% split" but published no subject lists.
- The code repository is unchanged since 2024-04-02 (*checked 2026-12-01*).
- The notes of the low-weight 2D FGT entry already prefer this 3D set once it is usable, and it adds the breast and
  blood-vessel labels. When the lists arrive, the 15 test subjects are also dropped from every other Duke entry (ledger
  note).
- The article gives only this address (Europe PMC full text of PMC10915139, *checked 2026-12-02*).

**Address:** To: christopher.lew@duke.edu, the only address in the article. If your first e-mail went to him, reply in
its thread. If it went to another author, keep that author in cc.

Subject: Reminder: subject lists of the 70/15/15 split in your breast, FGT and vessel segmentation paper (Sci Rep 2024)

> Dear Dr Lew,
>
> I am writing again about our earlier request for the patient lists of your paper's data split ([date of your first
> e-mail; if it went to a co-author, add: "sent to Dr [name]"]). I am [name], [role] at [affiliation, including the
> company]. We would like to use the "3D Breast and FGT MRI Segmentations" supplemental data of the Duke Breast Cancer
> MRI collection on TCIA (CC BY-NC 4.0) to train a research vision-language model for the Stanford MMBU biomedical
> benchmark challenge. The weights will be released under CC BY-NC-SA 4.0, without redistributing the data, and your
> paper and the dataset will be cited.
>
> Your paper splits the 100 annotated patients randomly 70/15/15 into training, validation and test sets. To make sure
> we never train on your test patients, could you share the patient IDs of the three sets? A plain list of the IDs would
> be enough.
>
> Our team has a for-profit affiliation; the use is non-commercial research.
>
> Thank you very much,
> [name]
> [affiliation, e-mail]

### C10. BBBC003 (Broad Institute): which licence applies

**Why:** BBBC003 is the only public DIC mouse-embryo set and the likely source of a paper example, but its page carries
a licence sentence copied from BBBC004 (*checked 2026-12-01*). This e-mail is option (a) of ruling R10.

**Address:** To: imagingadmin@broadinstitute.org (the address on bbbc.broadinstitute.org/contribute)

Subject: Licence of BBBC003 (mouse embryos, DIC)

> Dear BBBC team,
>
> The BBBC003 page (mouse embryos, DIC) says: "The Synthetic 1 images are licensed under a Creative Commons
> Attribution-NonCommercial-ShareAlike 3.0 Unported License by Pekka Ruusuvuori." The same sentence appears on the
> BBBC004 page, and it does not seem to describe the BBBC003 images, which the page credits to the W.M. Keck 3D Fusion
> Microscope Facility at Northeastern University.
>
> Could you tell us which licence covers the BBBC003 images, foreground masks and counts? I am [name], [role] at
> [affiliation, including the company]. We would train a research vision-language model for the Stanford MMBU
> biomedical benchmark challenge on them, release the weights under CC BY-NC-SA 4.0 without redistributing the images,
> and cite BBBC003 as you recommend. Our team has a for-profit affiliation; the use is non-commercial research.
>
> Thank you very much,
> [name]
> [affiliation, e-mail]

### C11. ATLAS v3.0 (USC): terms questions before applying

**Why:**
- ATLAS (blocked row `atlas_stroke_lesion`) gives manually traced stroke lesions on T1w MRI: 1,453 R3.0 training scans,
  of which the registry uses 1,153 by default. ISLES 2022 covers only DWI, ADC and FLAIR.
- The Terms of Use are unchanged (*checked 2026-12-01*). They say "You agree not to redistribute data or other
  materials without the written agreement of USC" and define an authorized user as "A faculty member, staff member, or
  student at a member institution".
- Each person who accesses the data must fill in the Google form on the ATLAS page and gets a personal encryption code.
- The addresses are the corresponding author from the ATLAS page and the terms' contact address.

**Addresses:**
- To: sliew@usc.edu
- Cc: npnl@usc.edu

Subject: ATLAS v3.0 Terms of Use: trained model weights and company-affiliated users

> Dear Dr Liew and the ATLAS team,
>
> I am [name], [role] at [affiliation, including the company]. Before we apply for access, we would like to check two
> points of the ATLAS Terms of Use. We would use the ATLAS v3.0 training dataset to train a research vision-language
> model for the Stanford MMBU biomedical benchmark challenge, which requires the trained weights to be published on
> Hugging Face.
>
> 1. The terms ask users not to redistribute "data or other materials" without USC's written agreement. Would releasing
>    the trained weights under CC BY-NC-SA 4.0, for non-commercial use, be acceptable? We would never redistribute the
>    images or masks, would cite the ATLAS papers, and would send you the citation of any publication.
> 2. The terms define an authorized user as a faculty member, staff member or student at a member institution. Our team
>    has a for-profit affiliation. May its members apply, each with their own form?
>
> We would use only the v3.0 training dataset, never the hidden generalizability data. If you would prefer that we not
> use the data this way, we will not use it.
>
> Thank you very much,
> [name]
> [affiliation, e-mail]

If USC agrees: each person who will access the data fills in the form. Put your own encryption code in a private 0600
file on the server; only jobs under your account read it. An agent then fetches `atlas3_training_raw.tar.gz` (8.24 GB).
Then make ruling R11.

### C12. OCTAGON and VICAVR (VARPA, Universidade da Coruña): passwords and permission

**Why:**
- Access to both sets needs an e-mail anyway, and neither page states a licence: the pages ask only for a citation.
- OCTAGON: 213 OCT-A images (144 healthy, 69 diabetic) with FAZ masks, which adds an OCT-A label space.
- VICAVR: 58 images with artery / vein vessel labels. On its own its value is low.

**Addresses:** To: joaquim.demoura@udc.es (OCTAGON), noelia.barreira@udc.es (VICAVR)

Subject: OCTAGON and VICAVR: access and permission to train a research model

> Dear Dr de Moura and Dr Barreira,
>
> I am [name], [role] at [affiliation, including the company]. We would like to use the OCTAGON and VICAVR databases
> from your group's ophthalmology page, and would be grateful for the access passwords.
>
> The page asks for a citation but states no licence, so we would also like to confirm that this use is acceptable:
> - training a research vision-language model for the Stanford MMBU biomedical benchmark challenge on the images and
>   their labels (FAZ masks, healthy / diabetic and plexus labels; artery / vein labels);
> - releasing the trained weights under CC BY-NC-SA 4.0, for non-commercial use, without ever redistributing the
>   images themselves;
> - citing OCTAGON and VICAVR as you request, and listing them in our public data disclosure.
>
> Our team has a for-profit affiliation; the use is non-commercial research. If you would prefer that we not use the
> data this way, we will not use it.
>
> Thank you very much,
> [name]
> [affiliation, e-mail]

Put the passwords in a private 0600 file on the server.

### C13. PolypGen (EndoCV, Leeds): company form and permission

**Why:**
- The blocked row `polypgen` is low value: polyp is already trained from Kvasir-SEG, CVC-ClinicDB, HyperKvasir and SUN.
- The Synapse page's rules are unchanged (*checked 2026-12-01*). Rule [2]: "We do not allow new dataset creation or
  redistribution of the dataset". Rule [5]: "If you are company/industry or any profit organisation then you are
  required to fill this form for any usage", linking https://forms.gle/6vjcZvh8BpJhUJ2i6.
- Both addresses are on the same page (corresponding author; lead contact).

**Before sending:** fill in that form truthfully: a company affiliation and non-commercial research. The form was read
on 2026-12-01 and contains no terms. It asks for the company, a main contact, the purpose, whether and how the data
serve model development, and the citation, and asks that the answers be kept up to date as models are trained.

**Addresses:**
- To: s.s.ali@leeds.ac.uk
- Cc: ali.sharib2002@gmail.com

Subject: PolypGen: permission to train a research model and release non-commercial weights

> Dear Dr Ali,
>
> I am [name], [role] at [affiliation, including the company]. Our team is building a research vision-language model for
> the Stanford MMBU biomedical benchmark challenge, which requires the trained weights to be published on Hugging Face.
> We would like to train it on PolypGen, and we filled in your company usage form on [date].
>
> Your data usage rules do not allow new dataset creation or redistribution, so we are asking for written permission
> for:
> - training the model on the single frames of centres C1-C5 only (never C6 or the sequence data);
> - releasing the trained weights under CC BY-NC-SA 4.0, for non-commercial use, without ever redistributing the
>   images or any derived dataset;
> - citing all three papers, as your page requires, and listing the dataset in our public data disclosure.
>
> Our team has a for-profit affiliation; the use is non-commercial research. If you would prefer that we not use the
> data this way, we will not use it.
>
> Thank you very much,
> [name]
> [affiliation, e-mail]

If permission is granted, download `PolypGen2021_MultiCenterData_v3.zip` from Synapse (syn45200214) and hand it over by
scp only; the rules forbid redistribution.

### C14. AIROGS train set and the Rotterdam specular set (optional)

**Why:**
- AIROGS (Zenodo 5793241) is CC BY-NC-ND 4.0, so training needs written consent. It has only two classes (RG, NRG) on
  55 GB, which you would have to download because Zenodo blocks the server.
- The same institute published a 50-image specular set with manual cell-edge masks, formerly on rod-rep.com, which no
  longer resolves. That set would improve item 6 of section B1.
- Addresses:
  - AIROGS: its paper (arXiv 2302.01738) names Coen de Vente as corresponding author, with research@coendevente.com.
  - Specular set: J.P. Vigueras-Guillen, its first author. The sweep found j.p.viguerasguillen@tudelft.nl, and
    J.P.ViguerasGuillen@gmail.com in his 2022 paper.
- The data owners, K.A. Vermeer and H.G. Lemij (Rotterdam Eye Hospital), have no verified addresses, so the draft asks
  the recipients to forward it.

**Addresses:**
- To: research@coendevente.com
- Cc: j.p.viguerasguillen@tudelft.nl (alternative: J.P.ViguerasGuillen@gmail.com)

Subject: AIROGS training set and the Rotterdam specular microscopy images: permission for a research model

> Dear Dr de Vente and Dr Vigueras-Guillen,
>
> I am [name], [role] at [affiliation, including the company]. Our team is building a research vision-language model for
> the Stanford MMBU biomedical benchmark challenge, which requires the trained weights to be published on Hugging Face.
> We have two requests. If the decision rests with Dr Vermeer and Dr Lemij at the Rotterdam Eye Hospital, we would be
> grateful if you could forward this message to them.
>
> 1. The Rotterdam EyePACS AIROGS training set (Zenodo 5793241) is licensed CC BY-NC-ND 4.0. May we train the model on
>    the training set and its labels? The weights would be released under CC BY-NC-SA 4.0, for non-commercial use,
>    without ever redistributing the images, and the AIROGS paper would be cited.
> 2. The 50 specular microscopy images with manual cell segmentations described in BMC Biomedical Engineering (2019)
>    were available at rod-rep.com, which no longer resolves. Are they still available, and under which terms?
>
> Our team has a for-profit affiliation; the use is non-commercial research. If you would prefer that we not use the
> data this way, we will not use them.
>
> Thank you very much,
> [name]
> [affiliation, e-mail]

If AIROGS is granted, download `train_labels.csv` and the zips you want from another network. The record does not say
how the images are spread across the six zips, so all six are needed for every RG image. Hand them over by scp only.

### C15. UTB specular microscopy images (optional)

**Why:**
- The group's PLOS ONE 2024 and PLOS Digital Health 2026 papers say the anonymized images are on OSF project 75kmu
  (CC BY 4.0), but only CSVs, code and a consent form are posted.
- The images would be 90 specular images with manual cell and guttae masks (healthy 42, FECD 48).

**Address:** To: agmarrugo@utb.edu.co

Subject: Specular microscopy images for OSF project 75kmu

> Dear Prof. Marrugo,
>
> I am [name], [role] at [affiliation, including the company]. Your papers on corneal endothelium segmentation state
> that the anonymized specular microscopy images are available on OSF (project 75kmu, CC BY 4.0), but we could only find
> the CSV files, code and consent form there. Could the images (and their cell and guttae annotations) be posted, or
> shared with us under the same licence?
>
> We would train a research vision-language model for the Stanford MMBU biomedical benchmark challenge on them, release
> the weights under CC BY-NC-SA 4.0 without redistributing the images, and cite your papers. Our team has a for-profit
> affiliation; the use is non-commercial research.
>
> Thank you very much,
> [name]
> [affiliation, e-mail]

### C16. PadChest (BIMCV): clause-1 approval (not before the freeze)

**Why:**
- PadChest stays in `excluded_datasets` ("revisit only with explicit permission").
- Clause 1 of its agreement says "Any non-academic research use need to be evaluated case by case by BIMCV-PadChest"; a
  team with a for-profit affiliation counts as non-academic.
- The physician-labelled share is large (174 findings), but the full set is 1.02 TB and would have to be streamed zip by
  zip against the 300 GB floor.
- MMBU evidence is only the 'Padchest' discovery token.
- Send this only for work after the challenge.

**Address:** To: bimcv@gva.es

Subject: PadChest: approval of a non-academic research use under clause 1

> Dear BIMCV team,
>
> I am [name], [role] at [affiliation, including the company]. Our team has a for-profit affiliation, so under clause 1
> of the PadChest research use agreement we are asking for your approval before requesting access. We would train a
> research vision-language model (Stanford MMBU biomedical benchmark challenge) on the physician-labelled studies,
> release the weights under CC BY-NC-SA 4.0 for non-commercial use as clauses 2 and 7 anticipate, never redistribute the
> images, and cite PadChest.
>
> Would this use be acceptable?
>
> Thank you very much,
> [name]
> [affiliation, e-mail]

## D. HOLD and NO

### D1. HOLD

| Source | Why it is held | What would unblock it |
|---|---|---|
| BraTS-derived positive / negative box set (probably the Kaggle "Brain Tumor Object Detection Datasets": MGMT-labelled boxes on RSNA-MICCAI T1wCE slices; RF100 'axial-mri' re-host) | The original's own licence is unread, and the CC BY claim comes from a re-host. The images are the BraTS 2021 MGMT patients that `brats2021` / `brats2021_mgmt` already train on, and 'positive' / 'negative' is the MGMT label we train as methylated / unmethylated. | You paste the Kaggle page (owner, licence field, files), then choose: (a) register it at tier B, train on its train folder only, and rule on excluding its test patients from the BraTS entries (a compliance section 4 addition that works only if the file names carry BraTS IDs; it would use the same case-id `training_exclude` as your 2026-12-01 ruling that excludes the BraTS 2021 validation-cohort cases from UCSF-PDGM and UPENN-GBM), or (b) only add 'positive' / 'negative' as documented synonyms in `brats2021_mgmt`, citing the original page. [R13: hold] |
| PANDA prostate grading (Kaggle competition data) | You declined it in batch 5 (2026-11-27). The same day you pasted its Kaggle rules: "DATA ACCESS AND USE: Competition Use, Academic Use, and Non-commercial Use - CC BY-SA-NC 4.0 license"; section 7A non-commercial use only; 7B no redistribution (progress.md, '2026-11-27 10:40 USER decisions'). You recorded the licence blocker as cleared and kept PANDA out under the defaults (size, 512 px grading). The official page agrees: "please take the license (CC BY-SA-NC 4.0) into account" (as does Nature Medicine 2022), and the dataset is "currently available from the Kaggle website", the only route. MMBU evidence is one discovery-pool token, 'Panda' (weak). The full set is about 347 GB; a stratified 1,000-1,500-slide subset with masks is 35-55 GB. Slide-level grades are hard to see at 512 px, your reason for rejecting PAR. | Only if you re-decide: (1) settle the tier first. Your 2026-11-27 reading (licence blocker cleared) means tier B, as for other CC BY-NC-SA data. But the ledger put `hpa_scc2021` in tier C for similar Kaggle clauses (7.A "Competition Use and Non-Commercial & Academic Research"; 7.B no passing the data to non-participants), reading 7.B as the no-redistribution class of compliance section 5. Say whether PANDA's 7B is read the same way or, as for Messidor-2's redistribution ban (tier B), as not covering released weights. EyePACS differs: it was dropped on 2026-11-30 (`docs/manual_downloads_round4_2026-11-30.md`) because its rules allow use "solely for the purpose and duration of the Competition". (2) An agent registers the subset with a pending ledger row; you accept the rules with the team Kaggle account and stamp the row; the agent then fetches the subset through the Kaggle API. [R12: stays no] |
| Edinburgh FLIM lung endomicroscopy (DataShare 10283/4199) | CC BY 4.0, 2.08 GB, and an agent can fetch it. But the data are per-patient lifetime arrays in CSV, not CLE images, and they match MMBU's endomicroscopy items only weakly. | AIDA-E is not pursued by default (C4). If you want this weak match anyway and time remains, an agent registers it and you stamp the row. |
| `duke_breast_mri_breast_fgt_vessels_3d` (ledger: pending, held; tier B) | The authors' 70/15/15 split lists are unpublished, so the set cannot be used without risking training on its test subjects. | The lists from the authors: C9 (first sent 2026-12-13, to the senior author and the TCIA help desk; reply wanted by 2026-12-18). |

### D2. NO

| Source | Why not |
|---|---|
| [unidentified] in-vitro taxol-stabilised microtubule fluorescence set (probably TIRF) | Public only inside the denylisted Micro-Bench / uBench release ('New Data' in its Table 3). |
| [unidentified] transvaginal early-pregnancy ultrasound | No public dataset matches; this stays a known coverage gap. |
| CheXpert | No-derivatives, personal-use RUA; labels mostly from a report labeller; no MMBU evidence. |
| ADNI | Controlled-access DUA with publication review, effectively credentialed; context-only evidence. |
| ImageCLEF VQA-Med 2019 | Teaching-file (MedPix) images; MMBU's criteria exclude them; low value. |
| MedPix | Offline, with no readable terms; teaching file. |
| SLAKE | A legacy VQA benchmark; its images (MSD, ChestX-ray8, CHAOS) are already trained. |
| RETOUCH | Rules: "may not be used to train or develop other algorithms". |
| BrixIA | No-derivatives RUA; ordinal severity scores; only the discovery token as evidence. |
| MIMBCD-UI | Tens of patients with almost no per-class items; AGPLv3 plus CC BY-SA. |
| Indiana University CXR (Open-i) | CC BY-NC-ND; a report benchmark; low value. |
| Mpox sets (MSLD, MSLD v2.0, MSID, MCSI) | Web-scraped third-party photographs; no valid licence chain. |
| ROCO / ROCOv2 | Literature-derived figure captions; outside MMBU's source criteria. |
| MIMIC-CXR, MS-CXR, VinDr-CXR | Credentialed (PhysioNet); excluded by policy. |
| BTCV abdomen | Unclear terms would need a new exception; no organ class we lack. |
| MosMedData | CC BY-NC-ND 3.0; no live primary host. |
| MicroVQA | A denylisted benchmark. |
| EyePACS (Kaggle DR 2015) | Competition-only data use; dropped on 2026-11-30 (`docs/manual_downloads_round4_2026-11-30.md`; no ledger row). |
| MIAS / mini-MIAS | On the GMAI-heavy drop list. |
| G1020 | No primary host and no licence; rejected in registry batch 4. For its optic-cup labels see R15 (Chakshu, CC BY 4.0). |
| FGADR | Agreement forbids derivative works and allows personal use only; IIAI legal would have to waive it, unlikely before the freeze. Its Kaggle re-uploads go to R14. |
| HRF | On the GMAI-heavy drop list; 45 images whose classes we already train. |
| PEIR digital library | "Insubstantial portions" only, no derivatives; no labels; teaching-derived. |
| PathVQA | Copyrighted textbook and PEIR images; the official repository is gone. |
| SD-198 | Every image is DermQuest content under Galderma's all-rights-reserved copyright. The first author is an MMBU author: do not contact her. Its denylist entries go to R14. |
| BACH (ICIAR 2018) | Your GMAI-heavy drop basis (small and benchmark-heavy); also CC BY-NC-ND. Draft C3 is kept in case you override. |
| AIDA-E (ISBI 2016) CLE sets | Your GMAI-heavy drop basis (small and benchmark-heavy); challenge terms unread. Draft C4 is kept in case you override. |
| GMAI-MMBench image subset | Denylisted (compliance section 1). Its images are already removed from training by the gmai_val / gmai_test dedup. |

### D3. Other blocked ledger rows (no e-mail drafted this round)

| Rows | Blocker (ledger) | What would unblock them |
|---|---|---|
| `mrnet_abnormal`, `mrnet_acl_tear`, `mrnet_meniscal_tear` | Stanford AIMI RUA: personal non-commercial use, no derivatives | The optional line in C1 |
| `rsna2024_lumbar_neural_foraminal`, `_spinal_canal`, `_subarticular` | The RSNA licence forbids sharing or redistributing "any portion ... in any form" | Written permission from RSNA; a draft on request (MRI spine) |
| `fastmri_plus_knee` | NYU fastMRI sharing agreement: internal research only, no transfer of derived data | Written permission from NYU; a draft on request |
| `oaizib_cm_kl_grade`, `oaizib_cm_tissues` | Re-hosted OAI images whose upstream DUA forbids redistribution | Not pursued |
| `hpa_scc2021` | Kaggle competition rules conflict with HPA's own terms | Stays blocked |
| `mhist` | Dartmouth RUA: no derivatives, no redistribution | Written permission; a draft on request |
| `bccd`, `blood_cell_images_mooney` | Chain of title unclear (unlicensed upstream images) | Stays blocked |
