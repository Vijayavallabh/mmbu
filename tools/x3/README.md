# X3's gate and scoring job

Rules: `docs/overhaul_addendum_x3_2026-12-23.md`, X3-1 to X3-4. How the code reads them: `READING` in `x3_gate.py`.

| File | What it is |
|---|---|
| `x3_gate.py` | decides whether X3, or else U, replaces X2. CPU only |
| `score_x3.sh` | predictions, judge, dry runs and the one dev look, on one GPU |
| `PINS.txt` | every file and commit that counts. Read only as committed on `x3-gate` |
| `rehearse.py` | the gate on stored own-set predictions; X2 against itself must give zero differences |
| `test_x3.py`, `test_score_x3.py` | tests on fakes |

Run the gate like this (written `GATE` below):

    cd /home/prachh/v/mmbu/.claude/worktrees/x3-gate
    env -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= TMPDIR=/home/prachh/work/tmp \
      uv run --project /home/prachh/v/mmbu-moe --no-sync python tools/x3/x3_gate.py ...

## The approval line

One line in the addendum's section `## Approval`, committed on `registry-v1` before the launch. Without it nothing is scored or decided.

    - X3-GATE: {"approved": ["X3-1", "X3-2", "X3-3", "X3-4", "X3-5"], "at": "2026-12-23T10:05:00+01:00", "words": "the user's own words"}

- Exactly these three keys, exactly one such line in the file, valid JSON on one line. `GATE approval-line` prints the form.
- `approved`: only the parts that the user approved. X3 needs X3-1 to X3-4. U needs X3-1 and X3-4.
- `at`: when the user said it, with the time zone. After the proposal (2026-12-23 09:20) and before the commit.
- `words`: copied from the user's message. Nobody but the user can approve; no agent writes this line on its own.
- The line never changes afterwards.

Put the recipe line in the same section. The text from "What changes in our own rules" to the end of X3-4 must stay as it is at 2a52fe1:
if it changes, the gate refuses everything.

## Who fills what, and when (all steps: the coordinator)

| When | Pin | Value |
|---|---|---|
| after Test A and `decide_k.py` | `K_CHOSEN` | `sha256sum` line of `scratch/xp_t3/x3/K_CHOSEN` (three lines: `K=`, `FORM=`, `RULE_OUTPUT_SHA256=`; if no K qualifies `K=none` and `FORM=none`) |
| after the user's yes | `APPROVAL_COMMIT` | full commit on `registry-v1` that holds the approval line |
| same commit or a later one, before the launch | `X3_RECIPE_COMMIT` | full commit on `registry-v1` that holds the line printed by `GATE recipe-line`; the same as in the chain's `GO` |
| once the chain is prepared | `X3_CHAIN_SCRIPT`, `_ENV`, `_FILES`, `_COMMIT` | `sha256sum` lines of `chain_x3.sh`, `x3.env`, `PINS.files`, `CODE_COMMIT` in the chain's folder |
| before any scoring | `INDEPENDENT_CHECK` | who checked this gate and job, when, and both sha256 that were checked |
| the chain says DONE | `X3_TRAIN_LOG`, `X3_EXPORT_VERIFY` | `sha256sum` lines of `logs/sft_<run>.log` and `ckpt/<run>/export_verify.json` |
| the chain says DONE | `X3_EXPORT_DIGEST` | `GATE digest ckpt/<run>/export` |
| after `GATE make-u` | `U_EXPORT_DIGEST` | `GATE digest ckpt/u_t3_q36moe72_x2_k6/export` |
| when a package is built | `X3_PACKAGE_DIR`, `U_PACKAGE_DIR` | the folder of the trimmed package |

Commit `PINS.txt` on `x3-gate` after each change. A value that a record holds never changes.

## Before the training

1. `K_CHOSEN` is written (the gate checks its form only: somebody else compares it with `decide_k.py`'s output and that output's sha256), the approval line and the recipe line are committed on `registry-v1`.
2. `GATE prelaunch <chain folder>` says OK. It compares every tensor of the start folder with X2 (a few minutes).
3. Start the chain. After the launch nobody edits, copies over or touches `chain_x3.sh`, `x3.env`, `PINS.files`, `CODE_COMMIT`, `GO` or `K_CHOSEN`.
4. No snapshot and no checkpoint is scored. Any trace of it refuses X3.
5. No other training of this kind of model (qwen3_5_moe) with more than 200 steps, whatever its start folder, until X3 is decided: its log
   `logs/sft_*.log` refuses X3 for good. The three finished ones are known. Technical tests: always set at most 200 steps.
6. Until the final record, keep `SNAPSHOT.json`, `trainer_state.json`, all `*_verify.json`, `args.json` and `logging.jsonl` of the run, and the start folder until
   the gate's `begin` has passed. The other weights of snapshots and checkpoints can go after DONE.

## Scoring X3

    GPUS=0 DEADLINE=<time> nohup setsid bash tools/x3/score_x3.sh sets --cand X3 > /home/prachh/work/mmbu/logs/score_x3_sets_X3.outer.log 2>&1 < /dev/null &

then `dryrun`, then `decide`, each after the one before says `end`. `decide` needs a DEADLINE at least 4 hours away, and the look must begin by
Sat 26 Dec 12:00. Results: `eval_x3/gate/X3/{prelook,final}.json`. The job prints no score.

## U, the fallback

`GATE make-u` once, then pin, `sets --cand U` and `dryrun --cand U`: allowed at any time after the approval, best before X3 is decided, because
they take about 45 minutes. `decide --cand U` works only when X3 is out without a look:

- X3's prelook says NOT_PASSED, or
- `GATE --cand X3 decide --phase prelook` records DROPPED (no K qualifies; not launched by Thu 24 Dec 20:00; not all steps by Fri 25 Dec 12:00) or
  ABANDONED (no verified export by Sat 26 Dec 00:00; no look by Sat 26 Dec 12:00). The clock decides, so it cannot be recorded earlier.

After any look of X3, also a broken one, U is refused for good.

## When it refuses

Exit code 2 and a file `eval_x3/gate/<X3 or U>/refused_*.json` with the reason; nothing is decided. Fix the cause or ask. Never work around it.
