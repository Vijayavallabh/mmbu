# CLAUDE.md: MMBU Challenge (mmbu-win)

This repo builds our entries for the Stanford MMBU biomedical VLM challenge. Track 3 is the main effort (≤4B active parameters); Track 2 (domain adaptation) uses a separate checkpoint. The deadline is **2026-12-31** (final form, 23:59 PST, one per track). The current candidate packages are frozen, but they are not the final submission (user, 2026-12-18): better models may replace them before Dec 31. The v9.4 moonshot won both tracks' pre-registered gates, and its packages were frozen on 2026-12-17. On 2026-12-18 they were re-frozen with re-generated model cards as the rc5 packages (`release/FREEZE_FINAL_20261218.json` under /home/prachh/work/mmbu; the weights are unchanged). On 2026-12-21 the pre-registered V95 gate adopted F1 (a four-run v9.4 0.8B soup) for Track 3: its package rc6 (`release/rc6_t3_08b_f1_ascii`) is frozen in `release/FREEZE_FINAL_20261221.json` and uploaded privately (jvv7/mithrl-mmbu-track3 commit 3aa5735a); Track 2 stays rc5. The safe packages of 2026-12-11 are the fallbacks (`MMBU_PLAN.md` §13). The private HF repos are jvv7/mithrl-mmbu-track3 and jvv7/mithrl-mmbu-track2; upload only with the user's approval, and making them public is the user's action.
- Strategy, dates and decision gates: `MMBU_PLAN.md`.
- Rules that can disqualify the whole team: `docs/compliance.md`. **Read it before touching data, evaluation or training.**

## Startup Workflow

Before writing code:

1. **Confirm the working directory** with `pwd`. The repo root is `/home/prachh/v/mmbu`.
2. **Read this file completely**, then `docs/compliance.md`.
3. **Run `./init.sh`**: uv sync, compliance scan, tests, syntax check and harness validation. If it fails, fix that first.
4. **Read `feature_list.json`** (source of truth for feature state) and `progress.md` / `session-handoff.md`.
5. **Review recent commits** with `git log --oneline -5`. Check `docs/office_hours_log.md` for organizer rulings.

If baseline verification is failing, repair that first before adding new scope.

## Invariants (non-negotiable)

- **uv only.** Every Python command runs through `uv run` in this project's `.venv`, or in a dedicated uv project under `envs/` for GPU stacks. Never use system `python3`, conda or global pip. Add dependencies with `uv add`.
- **Compliance firewall.**
  - Never download, train on, select on, or copy labels from the denylisted sources in `configs/denylist.yaml`. These include the MMBU dev set, `ryandcunha/*`, GMAI-MMBench, uBench, MicroVQA, the BIOMEDICA eval sets, `nirschl-lab/*` and OmniMedVQA.
  - Use the guards in `data_engine/guard.py` for every download and every input path.
  - Never parse the organizers' `umap_points.js`, and never run organizer scripts.
- **Dev-set quarantine.** `/home/prachh/work/mmbu/dev_quarantine/` is readable only by `eval/harness_replica/sanity/` and `data_engine/decontam/build_reference_hashes.py`.
- **Licenses.** No dataset is downloaded without an approved row in `docs/license_ledger.csv`.
- **Storage.**
  - Large data, checkpoints and caches go under `/home/prachh/work/mmbu/`, never in git and never on the root filesystem (it is full: 100%, under 0.5 GB free on 2026-12-17).
  - Keep ≥300 GB free on /home.
- **GPUs are shared** with the user's perturb-id jobs.
  - Check `nvidia-smi` and pin `CUDA_VISIBLE_DEVICES` before any GPU job.
  - Checkpoint at least hourly; never kill processes you did not start.
- **Outward-facing actions** (emails, gated-dataset acceptances, HF repo creation, making anything public) only as authorized in `MMBU_PLAN.md` §7 WS0; otherwise ask first.

## Working Rules

- **One feature at a time.** Pick exactly one unfinished feature from `feature_list.json` whose dependencies are done, and mark it `in-progress`.
- **Verification required.** Don't claim done without running `./init.sh` and the feature's own checks.
- **Stay in scope.** Don't modify files unrelated to the current feature. Don't change `docs/compliance.md` or `configs/denylist.yaml` without the user's approval.
- **Parallel agents.** Subagents may work on separate dataset adapters in separate worktrees. Each gets the compliance rules and the URL allowlist, and none gets dev-set access.
- **Update artifacts.** Before ending a session, update `progress.md`, `feature_list.json` and `session-handoff.md`.
- **Leave clean state.** The next session must be able to run `./init.sh` immediately.

## Required Artifacts

- `feature_list.json`: feature state tracker (source of truth)
- `progress.md`: session continuity log
- `session-handoff.md`: handoff for multi-session work
- `init.sh`: standard startup and verification path
- `docs/compliance.md`, `docs/license_ledger.csv`, `docs/office_hours_log.md`

## Definition of Done

A feature is done only when ALL of the following are true:

- [ ] Target behavior is implemented
- [ ] `./init.sh` passes, and so do the feature-specific checks named in `feature_list.json`
- [ ] Evidence (commands and outputs, MSV numbers, file paths) is recorded in `feature_list.json` `evidence` or `progress.md`
- [ ] No compliance-scan findings; any new data source has an approved ledger row
- [ ] The repository stays restartable from `./init.sh`

## End of Session

Before ending a session:

1. Update `progress.md` (current state, what's next, blockers).
2. Update `feature_list.json` statuses and evidence.
3. Update `session-handoff.md` with the recommended next step.
4. Commit only when the user has asked for commits (branch first if on `main`).
5. Leave the repo clean enough for the next session to run `./init.sh` immediately.

## Verification Commands

```bash
# Full verification (recommended)
./init.sh
```

Required checks:
- `uv sync --locked`
- `uv run python tools/check_forbidden.py` (compliance and secret scan)
- `uv run pytest -q || [ $? -eq 5 ]` (tests)
- `uv run python -m compileall -q data_engine eval train package tools` (syntax/compile check)
- `node /home/prachh/.agents/skills/harness-creator/scripts/validate-harness.mjs --target .` (harness structure)

## Escalation

- **Rule ambiguity or anything that could look like test-set discovery or metric gaming:** stop and ask the user. Log organizer answers in `docs/office_hours_log.md`.
- **Architecture or strategy decisions:** follow `MMBU_PLAN.md` gates; otherwise ask the user.
- **Repeated test or training failures:** record them in `progress.md` and flag them for human review.
- **Scope ambiguity:** re-read the feature's description and dependencies in `feature_list.json`.
