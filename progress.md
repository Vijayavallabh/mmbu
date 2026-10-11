# Session Progress Log

## Current State

**Last Updated:** 2026-10-03 10:10 (CEST)
**Session ID:** initialization + Phase-0 critical path
**Active Feature:** feat-010 (Tier-1 registry workflow wf_8f3db760-d09: 8/11 batches returned, 85 YAMLs on disk; batches 2/5/8/10/11 were restarted at 09:41 after a usage-limit interruption)

## Status

### What's Done

- [x] feat-001 Project setup + compliance tooling (uv project, harness-creator harness 100/100, guard + forbidden/secret scanner + pre-commit, tests).
- [x] feat-005 Env A (`envs/train`, ms-swift 4.5.3 / torch 2.10+cu130 / vLLM 0.19.1). GPU tests: no packed-sample state leakage, M-RoPE positions match, FP32 A_log round-trip, GDN backward correct (TileLang path).
- [x] feat-006 Throughput: 2B 44.6, 4B 27.2, 9B 17.6 samples/s/GPU (16k packing, gc on).
- [x] feat-007 Harness replica (H/V), parsers, IoU, verbatim v3 judge prompt, metadata scoring, scorer.
- [x] feat-008 Dress rehearsal 0: stock 2B-Base export loads + generates in all 7 compat configs (parse 1.0; hf 5.2 0.967).
- [x] feat-009 Candidate universe: `data_engine/registry/candidates.csv` (795 unique datasets).
- [x] feat-013 Data engine core (2026-10-03): adapters (imagefolder/csv/coco/yolo/image_mask/nifti_seg), renderer, task generators, harness_view (JPEG at storage geometry, then pad/pre-resize), contact sheets. Env A: training views vs harness tensors (mean 0.7 levels, identical grids); ms-swift encoding == shipped template prompts (thinking and non-thinking).

### What's In Progress

- [ ] feat-010: registry workflow running; then QA review (`uv run python -m data_engine.registry.qa`), fixes, ledger regeneration (`uv run python -m data_engine.registry.ledger`), human license batch approval, commit registry v1 (needs user OK).
- [ ] feat-012: dedup library done (`data_engine/decontam/`); reference hashes pending (GMAI-MMBench gate acceptance = human web action; dev after feat-011). Embedding stage disabled until calibrated on real known duplicates.
- [ ] feat-015: local judge done; Sonnet Batches runner + calibration report done and tested offline; blocked on ANTHROPIC_API_KEY.

### What's Next

1. When the registry workflow finishes: validate + QA all YAMLs, fix label merges/renames (e.g. brain_tumor_mri_44c collapses T1/T1C+/T2 classes; gynsurg 'Rest'; cholecseg8k 'L-hook Electrocautery'), fix contexts that say 'lesion', regenerate the ledger, present the license batch to the user.
2. After user approval + commit of registry v1: request dev access (jvv7) -> feat-011 (aggregate design stats) -> dev reference hashes.
3. feat-014 shard builder: ledger-gated downloads of approved Tier-1 datasets, adapters, dedup, render, class-uniform sampling, contact sheets.

## Blockers / Risks

- [ ] Human actions pending: send organizer email (feat-002), compute allocation with perturb-id (feat-003), confirm both tracks approved (feat-004), license batch approval, gated dataset registrations, GMAI-MMBench gate acceptance (web UI).
- [ ] No ANTHROPIC_API_KEY in this environment (Sonnet judge calibration / anchors).
- [ ] docs/compliance.md says "pHash/dHash + DINOv2"; DINOv2 measured non-discriminative for copies (same-family negatives 0.964 vs copies 0.846). Proposed wording change needs user approval.
- [ ] Findings to remember: (1) Triton 3.6 + Hopper miscomputes FLA gated chunk_bwd_dqkwg -> TileLang required. (2) vLLM 0.19.1 'auto' GDN prefill crashes -> triton backend. (3) Stock transformers GDN bf16 fallback differs ~0.05 nats/token from FLA. (4) Qwen3.5-2B-Base already follows the <answer> format. (5) Stock models copy format examples -> anti-copy data. (6) ms-swift Qwen3.5 template defaults: norm_bbox=norm1000 (does not touch our plain-text boxes; set --norm_bbox none anyway), image_min_token_num=4. (7) DeepSpeed bf16 checkpoints store linear_attn.A_log/norm.weight in BF16: run package/fp32_from_zero.py before export (train/sft.sh does it automatically). (8) Pipeline smoke test passed end to end (synthetic data; classification 19/19, detection needs real data/steps).
- [ ] /home free space shrinking (2.1 TB on Oct 3).

## Decisions Made

- **uv-only envs; harness-creator initialization** (user instruction 2026-10-03).
- **TileLang + pinned CUDA 13.0.x toolchain in Env A** instead of torch 2.13.
- **vLLM runner defaults to gdn_prefill_backend=triton**.
- **JPEG at storage geometry, before pad/pre-resize** (MMBU stores JPEGs; the harness pads/resizes after loading). Written views: exact stored bytes when nothing follows, else q97 4:4:4 JPEG / PNG.
- **Dedup decisions on the 1023-bit long DCT hash** (+ near-exact pHash/dHash, inverted copies); 64-bit hashes alone collide on 0.6-5% of same-family pairs.
- **Tier C datasets are registered but blocked**; the ledger is the download gate (human approval, terms hash, host allowlist).
- **No claude.ai Artifacts** (user instruction 2026-10-03); reports go to the terminal or repo files. `docs/license_review.html` is kept as a static snapshot of the license review.

## Files Modified This Session (since 08:30)

- Data engine: `data_engine/adapters/{core,generic,masks}.py`, `data_engine/render.py`, `data_engine/contact_sheet.py`, `data_engine/harness_view.py`, `data_engine/tasks/{templates,build}.py`, `data_engine/decontam/{hashing,index,embed,build_reference_hashes}.py`, `data_engine/registry/{ledger,qa,validate}.py`
- Eval: `eval/judge/{run_sonnet_judge,calibrate}.py`
- Tools: `tools/check_forbidden.py` (registry YAMLs scanned on actionable fields only)
- Tests: `tests/test_{adapters,render,tasks,ledger,registry_qa,dedup,judges}.py`, `tests/gpu/test_{view_tensors,sample_encoding,dedup_embed}.py`, updates to `tests/test_{registry,check_forbidden}.py`
- Deps: main project + scipy, nibabel, anthropic, pyarrow (`pyproject.toml`, `uv.lock`)

## Evidence of Completion

- [x] `./init.sh`: 0 compliance findings; harness full score (test count grows with this session's additions; see latest run).
- [x] Env A (CPU): `tests/gpu/test_view_tensors.py` 2 passed, `tests/gpu/test_sample_encoding.py` 1 passed; GPU 7: `tests/gpu/test_dedup_embed.py` 2 passed.

## Notes for Next Session

- Registry workflow results land in the workflow journal; YAMLs in `data_engine/registry/datasets/`.
- SSCD weights: `/home/prachh/work/mmbu/cache/models/sscd_disc_mixup.torchscript.pt` (sha256 pinned in embed.py).
- Smoke-test checkpoint `/home/prachh/work/mmbu/ckpt/smoke_0p8b` (14 GB incl. optimizer states) is kept at the user's request; do not delete it.
- Benchmarks and caches live under /home/prachh/work/mmbu/{logs,cache,ckpt}.

## Stopped at usage limit (2026-10-03 ~20:45)

- Tier-1b registry workflow wf_2479c64f-829 and adapter-config workflow wf_3b23293a-f49 were STOPPED mid-run; resume with
  Workflow({scriptPath: <script>, resumeFromRunId: <run id>}) (completed agents replay from cache). Re-validate all YAMLs and
  re-run `data_engine.adapters.check` for the adapter groups before trusting partial edits.
- Still running as plain shells (no model usage): ledger-gated downloads (logs/download_tier1.log), MicroVQA/uBench
  reference-hash rebuild (logs/refhash_build2.log), T2 format probe on GPU 7 (scratch/t2probe/probe_summary.txt).
- After downloads finish: rerun failed groups (kvasir_seg TLS, bbbc048 zip root, empiar_11759/11831 index crawl) and the
  fetcher groups (hyperkvasir osf, opencell s3, ddr gdrive; CBIS/LIDC via TCIA manifests once raw budget allows).
- New today: train/rewards.py + grpo_plugin.py + grpo.sh (GRPO smoke passed), data_engine/fetchers.py, adapters/custom/
  {pannuke,cbis_ddsm}.py, adapters/check.py, msv/{question_bank.yaml (draft for user review), check_bank.py, build_msv.py},
  eval/panel/run_panel.py, tasks/paraphrase.py + stems_paraphrased.json. Not yet committed (branch registry-v1).

## 2026-10-04 update

- Dev set accessed via eval/harness_replica/sanity/dev_access.py; aggregate design stats applied (feat-011 done); dev hashes built.
  Incident (disclosed to user): one ad-hoc snippet read dev metadata field names/types outside the sanity module.
- Reference hashes: biomedica_eval, microvqa (3,955), ubench (17,315), mmbu_dev (3,147). GMAI-MMBench gate still NOT accepted:
  shard builds are refused until gmai_val/gmai_test hashes exist (build_shards.required_reference_sets()).
- Tier-1b registry done (111 entries) and approved by the user as recommended: ledger 173 approved / 4 held (KiTS23 x2,
  Duke FGT x2) / 47 blocked / 3 rejected. BUS-BRA split into 3 label-space entries (approval carried over). RFMiD CME added
  as its own class. Holdout hashing now keyed by download_group (consistent across label spaces).
- Committed bd1e7ca on registry-v1. Uncommitted since: counting-object fallback, bus_bra split, rfmid CME, holdout keying,
  downloader deferral/crawl naming, adapter batch-1 custom modules (msd_task04/05/02, rfmid_v2, bbbc038/039, tn5000, fracatlas,
  isic2016 x2, nlm_malaria_thin, figshare, chaos, bus_bra, insegcat ...).
- Downloads: raw ~365 GB (budget 400). CBIS-DDSM 3/4 manifests (Calc ROI deferred for budget). NOT downloaded for budget:
  NIH CXR14 (45 GB), TotalSegmentator CT (37 GB), LIDC (133 GB), the 70 new Tier-1b datasets. Needs shard builds (after the
  GMAI gate) to free raw space. Human-only: IDRiD (IEEE login), CholecSeg8k (Kaggle), Aspera client (BMC, AML, C-NMC).
- Adapter batch 1 (18 groups) verified with contact sheets; batch 2 (34 groups) running as workflow wf_ec948ae7-8a0.
- STOPPED at usage limit: adapter batch-2 workflow wf_ec948ae7-8a0 (resume with Workflow({scriptPath:
  .../workflows/scripts/mmbu-adapter-config-b2.js, resumeFromRunId: "wf_ec948ae7-8a0"}); re-run data_engine.adapters.check on
  its groups before trusting partial edits). Still running as plain shells: CBIS-DDSM real-data check
  (logs/check_cbis_pathology.log), EMPIAR 10994 re-fetch, HyperKvasir/OpenCell verification (logs/download_retry3.log).
