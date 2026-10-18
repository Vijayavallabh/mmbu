# Session Handoff

## Current Objective

- Goal: Win MMBU Challenge Track 3 (primary) and Track 2 (MMBU_PLAN.md).
- Immediate goal (2026-10-11): GMAI reference hashes -> Tier-1 shards (feat-014) -> MSV v0 + MSV-Hard panel (feat-016)
  -> pilot SFT (feat-018) on the 8 GPUs allocated to MMBU this week.
- Branch / commit: `registry-v1`, last commit `8ebdb8c` (commit only when the user asks; never on main).

## Completed Recently

- [x] Registry v1 + Tier-1b (227 YAMLs; ledger 173 approved / 4 held / 47 blocked / 3 rejected); dev design stats
  (feat-011); reference hashes for biomedica_eval, microvqa, ubench, mmbu_dev.
- [x] Adapter batch 1 (18 groups) and batch 2 (13 of 34 groups verified; 21 re-running in workflow wf_ec948ae7-8a0).
- [x] Compact record cache `data_engine/compact.py` (build / `--report` / `--verify` / `--release-raw`).
- [x] Dedup robustness (unreadable images dropped and counted; per-dataset stats); prepare_data decontamination gate;
  MSV builder refuses partial reference sets; question bank locked as v0 (user, 2026-10-11).
- [x] MSV-Hard driver `eval/panel/msv_hard.py` (one panel model per GPU, local v3 judge, panel aggregation); five
  panel models cached (Qwen2.5-VL-7B, Qwen3-VL-4B/8B, InternVL3.5-8B, LLaVA-1.5-7B).

## Verification Evidence

| Check | Command | Result | Notes |
|---|---|---|---|
| Full verification | `./init.sh` | pass | 171 passed, 6 skipped; 0 scanner findings; harness full score |
| Registry | `uv run python -m data_engine.registry.validate` | 227 files, 0 errors | |
| Compact caches | `uv run python -m data_engine.compact --report` / `--verify` | see logs/compact_verify_*.log | |

## Decisions Made

- 2026-10-11 (user): standing OK to release raw of download groups whose caches verify (memory
  mmbu-raw-release-authorized); commit approved; bank v0; GMAI gate accepted.
- See `progress.md` -> Decisions Made for earlier decisions.

## Blockers / Risks

- Human-only downloads: IDRiD (IEEE login), CholecSeg8k (Kaggle token), Aspera client (Bone-Marrow MLL, AML-LMU,
  C-NMC), registration-gated sets (BRACS, Lizard, CAMUS, ...).
- No ANTHROPIC_API_KEY (Sonnet calibration, anchor gate).
- /home free space falling (1.1 TB on 2026-10-11; floor 300 GB).
- empiar_10994.yaml holds three label spaces (specimen / condition / organelle): split it (split_spaces.py) before
  writing its adapter.

## Next Session Startup

1. Read `CLAUDE.md` and `docs/compliance.md`.
2. Read `feature_list.json` and `progress.md`.
3. Review this handoff.
4. Run `./init.sh` before editing.

## Recommended Next Step

- If `reference_hashes/gmai_{val,test}.npz` exist: build Tier-1 shards for all adapter-verified entries
  (`uv run python -m data_engine.build_shards --datasets ...`), spot-check contact sheets, build MSV v0
  (`uv run python -m data_engine.msv.build_msv --datasets ...`), run `eval.panel.msv_hard`, then the pilot SFT.
- Release raw of verified groups (`uv run python -m data_engine.compact --release-raw --dry-run`, then without
  `--dry-run`), then stream the deferred downloads (CBIS Calc ROI first).
