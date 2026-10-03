# Session Handoff

## Current Objective

- Goal: Win MMBU Challenge Track 3 (primary) and Track 2 (MMBU_PLAN.md).
- Immediate goal: registry v1 (feat-010) reviewed, license batch approved by the user, committed; then dev access (feat-011) and the Tier-1 build (feat-014).
- Branch / commit: `main`, no commits yet (commit only when the user asks; branch first).

## Completed This Session

- [x] Plan approved (`MMBU_PLAN.md`); harness via harness-creator; compliance firewall in docs + code
- [x] Env A + correctness tests; throughput; harness replica; dress rehearsal 0 (feat-001/005/006/007/008)
- [x] Candidate universe (feat-009)
- [x] Data engine core (feat-013): adapters, renderer, task generators, harness_view, contact sheets
- [x] Ledger download gate, registry QA tool, dedup library, Sonnet judge runner + calibration (offline-tested)

## Verification Evidence

| Check | Command | Result | Notes |
|---|---|---|---|
| Full verification | `./init.sh` | pass | 0 findings; harness full score |
| Data engine | `uv run pytest -q tests/test_{adapters,render,tasks,harness_view,dedup,ledger,registry_qa,judges}.py` | pass | |
| Env A (CPU) | `source envs/train/env.sh && CUDA_VISIBLE_DEVICES='' uv run --project envs/train --no-sync pytest -q tests/gpu/test_view_tensors.py tests/gpu/test_sample_encoding.py` | 3 passed | |
| Env A (GPU) | `... CUDA_VISIBLE_DEVICES=<free> ... pytest -q tests/gpu` | pass | pick a free GPU (perturb-id/scgpt jobs use some) |

## Decisions Made

- See `progress.md` -> Decisions Made (JPEG at storage geometry; long-hash dedup; tier C registered but blocked).

## Blockers / Risks

- Human: organizer email (feat-002), compute allocation (feat-003), track approval (feat-004), license batch approval, gated registrations, GMAI-MMBench gate.
- No ANTHROPIC_API_KEY (Sonnet calibration).
- Compliance-doc wording for dedup (DINOv2 -> long DCT hash + calibrated copy-detection embedding) awaits user approval.

## Next Session Startup

1. Read `CLAUDE.md` and `docs/compliance.md`.
2. Read `feature_list.json` and `progress.md`.
3. Review this handoff.
4. Run `./init.sh` before editing.

## Recommended Next Step

- Finish the feat-010 review: `uv run python -m data_engine.registry.validate`, `uv run python -m data_engine.registry.qa`, fix flagged YAMLs, `uv run python -m data_engine.registry.ledger`, then present the license batch (`--pending`) to the user and ask for approval + permission to commit registry v1.
