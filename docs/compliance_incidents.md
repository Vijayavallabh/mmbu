# Compliance incidents

Each entry records what happened, its scale, the cause, what was fixed and what is still open. New entries go on top.

## 2026-12-03: directory names under dev_quarantine traversed by a find (near miss, compliance §2)

**What happened.** The msvfix fix-3 worker (workflow wf_e8e33315-b93, 2026-12-03 evening) ran a `find` from
`/home/prachh/work/mmbu` with `-not -path` filters instead of `-prune`. The traversal walked directory entries inside
`dev_quarantine/` (and v9, sft, ckpt). The filters kept those entries out of the output: no file content was read and
no quarantined name was printed or reached the model. The same worker once ran system `python3` with an empty program
(uv-only rule). Both were found and disclosed by the independent verifier (verify:msvfix3).

**Scale.** Directory listing by the find process only; zero quarantined strings in any transcript, file or log.

**Cause.** The brief forbade reading the quarantine but not recursive listings from a parent directory, and
`data_engine.guard` checks file reads, not traversals.

**Fixed.** From the fix-4 brief on (2026-12-04), briefs forbid find or any recursive listing from
`/home/prachh/work/mmbu` or any parent of the quarantine, and require exact paths instead.

**Open.** None required; a Bash hook that refuses recursive listings over `/home/prachh/work/mmbu` is possible if the
user wants a mechanical guard.

## 2026-12-01: tier-B/C dataset images sent to the model API (compliance §6)

**Rule.** `docs/compliance.md` §6: "Only Tier-A images may be sent to external APIs." A Claude Code session is an
external API. When the Read tool opens an image file (a contact sheet, overlay, crop or thumbnail), the image goes to
the model.

**What happened.** From the first registry builds (2026-10-02) until the morning of 2026-12-01, build and verification
briefs written by the coordinating Claude session told agents to look at contact sheets themselves, with no tier
condition. Agents and the main session opened rendered images of datasets of every tier.

Verifiers raised it on 2026-12-01 after seeing APTOS contact sheets. A transcript scan the same day confirmed the scale
below.

**Scale.** The scan covered this account's 1,112 Claude Code transcript files on 2026-12-01. It counted paths only and
decoded no image (`/home/prachh/work/mmbu/scratch/coordinator/incident_s6/`).

- 5,147 Read calls on image files. 5,144 returned an image to the model.
- The first was on 2026-10-02 and the last tier-B one on 2026-12-01 at 07:11 UTC (an RxRx1 verification).
- 2,062 reads map to a dataset by their path, across 398 dataset ids:
  - tier A: 215 datasets, 1,101 reads;
  - tier B: 159 datasets, 676 reads;
  - tier C: 24 datasets, 285 reads.
  - The appendix lists the tier-B and tier-C datasets.
- 3,082 reads could not be mapped automatically. 2,663 of them sit in the old session scratchpad, mostly in folders
  named after agents rather than datasets. They include contact sheets of datasets of all tiers, plus page images and
  figures of published papers.
- Sessions of other Claude Code accounts on this machine were not scanned.

**Cause.** The coordinator's briefs, not individual agents: the QA instructions never carried the §6 tier condition.
Reading a sheet felt like local QA, but it is a transfer to an external API.

**Fixes (2026-12-01).**

1. **Briefs.** Every brief now says agents never open an image derived from a tier-B or tier-C dataset, and QA for those
   datasets is numeric: label and class counts, mask areas and centroids, box statistics, overlap tables. Tier-A sheets
   may still be viewed.
2. **Technical guard.** A `PreToolUse` hook on the Read tool, in the user settings of the Claude Code account used for
   MMBU (`.claude-account/settings.json`; script `.claude-account/hooks/mmbu_image_read_guard.sh` and
   `mmbu_ledger_tier.py`). It applies to the main session and to every subagent and workflow agent.
   - It denies every image read except files under `/home/prachh/work/mmbu/scratch/qa/<dataset_id>/` (the output of
     `data_engine.adapters.check --sheet`) and `/home/prachh/work/mmbu/scratch/qa_tier_a/<dataset_id>/`, and only when
     the ledger gives `<dataset_id>` tier A (status approved or pending).
   - It follows symlinks and resolves `..`, and recognises an image by its extension or by its first bytes.
   - A dataset registered on an unmerged branch passes only if every worktree ledger that lists it agrees on tier A.
   - Every doubtful case is denied.
   - Tested with 18 cases and one live denial.
3. **Agent memory rule.** Claude's stored instructions for this project now carry the same rule: check the ledger tier
   before viewing anything, and use numeric QA for tier B and C.
4. **APTOS.** The `fix:fundus_cls` job deletes APTOS-derived image files that sit outside `/home/prachh/work/mmbu/`. Its
   result is checked when that job reports.

**What cannot be undone.** Images already sent were processed by the API under the account's terms. Copies remain in
the transcripts on this machine: 440 transcript files (2.8 GiB) under the account's `projects/` folder hold the images
that were read, base64-encoded. They stay on team storage but sit outside `/home/prachh/work/mmbu/`.

**User decisions and follow-up (2026-12-01).**

- **Transcripts:** purge the images and keep the text. The base64 image payloads in every finished transcript were
  replaced by a placeholder: 5,319 payloads in 453 files, 3.02 GB down to 1.04 GB.
  - Lines without an image were left byte-identical. Each file was swapped in atomically after a check that it had not
    changed meanwhile.
  - A full re-scan found no payload left.
  - Transcripts still being written (this coordinating session, its two running workflows, and one other open
    session) are purged when they end, with the same script:
    `scratch/coordinator/incident_s6/purge_transcript_images.py`.
  - PDF document blocks (papers, rules, READMEs) were kept.
- **Repo guard:** the guard is committed as a project hook (`.claude/settings.json` and `.claude/hooks/`, c558973;
  `tests/test_image_read_guard.py`). It covers every Claude session opened in the repository or its worktrees. Its
  command falls back to the main checkout's script in worktrees made before the commit.
- **Disclosure:** a short note for the team, drafted for the user to send
  (`scratch/coordinator/incident_s6/team_note_2026-12-01.md`). No external disclosure.
- **Old scratchpad renders** (user decision: delete the image files). The 106,483 regular image files (5.47 GB) under
  the old session scratchpad (`/home/prachh/work/tmp/claude-1004/.../9ed99de2-.../scratchpad`) were deleted. They were
  contact sheets, crops and overlays of MMBU datasets outside `/home/prachh/work/mmbu/`.
  - The list of deleted paths is in `scratch/coordinator/incident_s6/old_scratchpad_images_deleted_2026-12-01.txt`.
  - Symlinks, scripts, JSON, logs and papers were kept.
  - Closed 2026-12-01 evening: on the user's yes, the whole old session scratchpad (24 GB, including the 9,132 array,
    volume and video files) was deleted by the user (the permission system refused the agent's rm). Its four registered
    throwaway git worktrees (abandoned trial merges of branches already on registry-v1) were aborted and removed first.
- **More clean-up the same evening.** 21 QA renders of the SARS-CoV-2 CT release from the 2026-11-30 build (likely
  including test-list slices) were deleted from two agents' scratch folders
  (`scratch/coordinator/incident_s6/sars_renders_deleted_2026-12-01.txt`); the rejected CholecInstanceSeg download was
  deleted by the user (log and a REJECTED_DELETED marker kept); `~/.config/vllm/do_not_track` now stops vLLM usage
  statistics for every new vLLM process of this account (the user's long-running server keeps sending until restarted).

### Appendix: tier-B and tier-C datasets whose images were sent (reads mapped by path)

| Dataset id(s) | Tier | Image reads |
|---|---|---|
| `lc25000_colon`, `lc25000_lung` | C | 65 |
| `endovis2018_rss` | C | 35 |
| `hanseg_ct` | C | 34 |
| `mnms_pathology`, `mnms_structures` | C | 17 |
| `herlev_pap_smear` | C | 13 |
| `busi` | C | 10 |
| `mmotu_ceus`, `mmotu_otu2d` | C | 9 |
| `cellcognition_h2b` | C | 8 |
| `cellcognition_pcna` | C | 8 |
| `cellcognition_tubulin` | C | 8 |
| `endovis2017_ris_types` | C | 8 |
| `lc25000_colon` | C | 8 |
| `lc25000_lung` | C | 8 |
| `endovis2017_ris_parts` | C | 7 |
| `gynsurg_anatomy`, `gynsurg_instruments` | C | 7 |
| `cellcognition_golgi` | C | 6 |
| `endovis2017_kbd` | C | 6 |
| `endovis2017_ris_binary` | C | 6 |
| `mnms_structures` | C | 5 |
| `btcv_cervix_organs` | C | 4 |
| `kvasir_capsule` | C | 4 |
| `mnms_pathology` | C | 4 |
| `gynsurg_instruments` | C | 3 |
| `gynsurg_anatomy` | C | 2 |
| `cataracts_step`, `cataracts_tool` | B | 37 |
| `rxrx1_cell_type` | B | 31 |
| `mhsma_acrosome`, `mhsma_head`, `mhsma_tail`, `mhsma_vacuole` | B | 25 |
| `tiger_lymphocytes`, `tiger_tissue` | B | 21 |
| `emidec_structures` | B | 19 |
| `sics155_phase` | B | 15 |
| `bagls_glottis` | B | 13 |
| `hntsmrg2024_gtv` | B | 13 |
| `imagetaad` | B | 13 |
| `ribfrac_fracture_type` | B | 11 |
| `sar_rarp50_instrumentation` | B | 11 |
| `riva_pap_smear_cells` | B | 10 |
| `cholect50_target` | B | 9 |
| `tcga_ut` | B | 9 |
| `bagls_vf` | B | 8 |
| `brats2021` | B | 8 |
| `monuseg_nuclei` | B | 8 |
| `nbi_inframes_ibsu` | B | 8 |
| `ribfrac_fracture`, `ribfrac_fracture_type` | B | 8 |
| `svia_sperm_impurity` | B | 8 |
| `cholect50_verb` | B | 7 |
| `nsclc_radiomics_structures` | B | 7 |
| `rsna_bone_age_2017` | B | 7 |
| `uls23_bone_lesion`, `uls23_deeplesion3d_lesion`, `uls23_pancreas_lesion` | B | 7 |
| `cataracts_step` | B | 6 |
| `corn_pro_ccm_cells` | B | 6 |
| `edd2020` | B | 6 |
| `fehling_glottis` | B | 6 |
| `insegcat_2_cadis` | B | 6 |
| `lld_mmri_lesion_type` | B | 6 |
| `moccia_nbi` | B | 6 |
| `monusac2020_breast` | B | 6 |
| `monusac2020_lung` | B | 6 |
| `open_kidney_us_anatomy` | B | 6 |
| `open_kidney_us_view` | B | 6 |
| `ribfrac_fracture` | B | 6 |
| `bracs_roi_subtype` | B | 5 |
| `brats2021_mgmt` | B | 5 |
| `cataracts_tool` | B | 5 |
| `chaoyang_colon` | B | 5 |
| `deepfluoro_hip_anatomy` | B | 5 |
| `isic2020_malignancy` | B | 5 |
| `lizard` | B | 5 |
| `messidor2_dr_grading` | B | 5 |
| `mhsma_acrosome` | B | 5 |
| `monusac2020_prostate` | B | 5 |
| `sar_rarp50_actions` | B | 5 |
| `dsad` | B | 4 |
| `isic2020_diagnosis` | B | 4 |
| `kvasir_seg` | B | 4 |
| `lld_mmri_phase` | B | 4 |
| `lysto_lymphocyte_count` | B | 4 |
| `ram_w600_erosion_score` | B | 4 |
| `ram_w600_wrist_bones` | B | 4 |
| `ut_endomri_pelvic_organs` | B | 4 |
| `word_organs` | B | 4 |
| `acdc_structures` | B | 3 |
| `amos22_ct` | B | 3 |
| `amos22_mri` | B | 3 |
| `bbbc048_brightfield` | B | 3 |
| `bbbc048_darkfield` | B | 3 |
| `bbbc048_fluorescence` | B | 3 |
| `bracs_roi_lesion_type` | B | 3 |
| `breakhis` | B | 3 |
| `chaos_ct` | B | 3 |
| `cholec80_cvs_critical_view`, `cholec80_cvs_cystic_plate`, `cholec80_cvs_hepatocystic_triangle`, `cholec80_cvs_two_structures`, `cholec80_phase`, `cholec80_tool` | B | 3 |
| `cholec80_phase` | B | 3 |
| `ddr_grading`, `ddr_lesions` | B | 3 |
| `ddr_lesions` | B | 3 |
| `duke_breast_mri_breast_fgt_2d` | B | 3 |
| `ead2020_artefacts` | B | 3 |
| `flare22` | B | 3 |
| `imagetbad` | B | 3 |
| `isic2019` | B | 3 |
| `kermany2018_cxr` | B | 3 |
| `kermany2018_oct` | B | 3 |
| `kits23_segmentation` | B | 3 |
| `kpis2024_glomeruli` | B | 3 |
| `kpis2024_mouse_model` | B | 3 |
| `lapgyn4_actions_on_anatomy` | B | 3 |
| `mhsma_tail` | B | 3 |
| `monusac2020_kidney` | B | 3 |
| `multibypass140_adverse_event` | B | 3 |
| `nsclc_radiomics_histology` | B | 3 |
| `segsperm_parts` | B | 3 |
| `tiger_lymphocytes` | B | 3 |
| `acdc_diagnosis` | B | 2 |
| `acdc_diagnosis`, `acdc_structures` | B | 2 |
| `camus_cardiac_phase`, `camus_image_quality`, `camus_structures`, `camus_view` | B | 2 |
| `camus_view` | B | 2 |
| `chaos_mri` | B | 2 |
| `cholec80_cvs_critical_view` | B | 2 |
| `cholec80_cvs_cystic_plate` | B | 2 |
| `cholec80_cvs_two_structures` | B | 2 |
| `cholec80_tool` | B | 2 |
| `cholecseg8k` | B | 2 |
| `cvc_clinicdb` | B | 2 |
| `dentex_diagnosis` | B | 2 |
| `dentex_enumeration` | B | 2 |
| `dentex_quadrant` | B | 2 |
| `dmid_abnormality`, `dmid_density`, `dmid_pathology` | B | 2 |
| `glenda_endometriosis` | B | 2 |
| `imagechd_structures` | B | 2 |
| `isic2018_task3` | B | 2 |
| `lapgyn4_anatomical_structures` | B | 2 |
| `lapgyn4_surgical_actions` | B | 2 |
| `leon_ncct_stroke` | B | 2 |
| `livecell_human_cells` | B | 2 |
| `mhsma_head` | B | 2 |
| `mhsma_vacuole` | B | 2 |
| `multibypass140_phase` | B | 2 |
| `multibypass140_step` | B | 2 |
| `pannuke_breast` | B | 2 |
| `picai_cspca_isup` | B | 2 |
| `picai_cspca_lesion` | B | 2 |
| `promise12` | B | 2 |
| `ram_h1200_erosion_score` | B | 2 |
| `ram_h1200_jsn_score` | B | 2 |
| `surgicalactions160` | B | 2 |
| `tiger_tissue` | B | 2 |
| `tiger_tumor_bulk` | B | 2 |
| `topcow_cta_vessels`, `topcow_mra_vessels` | B | 2 |
| `totalsegmentator_mri` | B | 2 |
| `camus_cardiac_phase` | B | 1 |
| `camus_image_quality` | B | 1 |
| `camus_structures` | B | 1 |
| `chaos_ct`, `chaos_mri` | B | 1 |
| `cholec80_cvs_hepatocystic_triangle` | B | 1 |
| `ctpelvic1k_pelvic_bones` | B | 1 |
| `ddr_grading` | B | 1 |
| `dentex_diagnosis`, `dentex_enumeration`, `dentex_quadrant` | B | 1 |
| `dmid_abnormality` | B | 1 |
| `dmid_density` | B | 1 |
| `dmid_pathology` | B | 1 |
| `duke_breast_mri_molecular_subtype` | B | 1 |
| `duke_breast_mri_tumor` | B | 1 |
| `endoscapes_anatomy` | B | 1 |
| `endoscapes_cvs_cystic_plate` | B | 1 |
| `endoscapes_cvs_hepatocystic_triangle` | B | 1 |
| `endoscapes_cvs_two_structures` | B | 1 |
| `endoscapes_tool` | B | 1 |
| `insegcat_1` | B | 1 |
| `kits23_histology` | B | 1 |
| `kvasir_instrument` | B | 1 |
| `kvasir_v2` | B | 1 |
| `livecell_cell_line` | B | 1 |
| `livecell_cell_line`, `livecell_human_cells`, `livecell_mouse_cells` | B | 1 |
| `livecell_mouse_cells` | B | 1 |
| `msd_task03_liver` | B | 1 |
| `ocelot_cell_bladder`, `ocelot_cell_endometrium`, `ocelot_cell_headneck`, `ocelot_cell_kidney`, `ocelot_cell_prostate`, `ocelot_cell_stomach`, `ocelot_tissue_bladder`, `ocelot_tissue_endometrium`, `ocelot_tissue_headneck`, `ocelot_tissue_kidney`, `ocelot_tissue_prostate`, `ocelot_tissue_stomach` | B | 1 |
| `ocelot_cell_kidney` | B | 1 |
| `ocelot_tissue_kidney` | B | 1 |
| `otitismediakpj_diagnosis` | B | 1 |
| `picai_case_cspca` | B | 1 |
| `ram_h1200_hand_bones` | B | 1 |
| `saras_mesad_real` | B | 1 |
| `uls23_bone_lesion` | B | 1 |
| `uls23_deeplesion3d_lesion` | B | 1 |
| `uls23_pancreas_lesion` | B | 1 |
