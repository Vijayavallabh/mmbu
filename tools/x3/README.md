# X3's gate and scoring job

Rules: `docs/overhaul_addendum_x3_2026-12-23.md`, X3-1 to X3-4, as approved (commit 7076587). How the code reads them: `READING` in `x3_gate.py`.

- **X3**: X2 trained once more with 4 experts per token. K = 4 with the factor is fixed by rule X3-2.
- **U**, the fallback: X3's start model as it is, nothing trained. Besides X3's bars it may lose at most 0.73 base points on MSV-ID.

| File | What it is |
|---|---|
| `x3_gate.py` | decides whether X3, or else U, replaces X2. CPU only |
| `score_x3.sh` | predictions, judge, dry runs and the one dev look, on one GPU |
| `PINS.txt` | every file and commit that counts. Read only as committed on `x3-gate` |
| `rehearse.py` | the gate on stored own-set predictions: `x2` (X2 against itself must give zero differences), `standin` (the start model as scored for rule X3-2, in U's place) |
| `test_x3.py`, `test_score_x3.py` | tests on fakes |

Run the gate like this (written `GATE` below):

    cd /home/prachh/v/mmbu/.claude/worktrees/x3-gate
    env -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= TMPDIR=/home/prachh/work/tmp \
      uv run --project /home/prachh/v/mmbu-moe --no-sync python tools/x3/x3_gate.py ...

## The approval line

One line in the addendum's section `## Approval`, committed on `registry-v1` before the launch. Without it nothing is scored or decided. It is there
since 7076587:

    - X3-GATE: {"approved": ["X3-1", "X3-2", "X3-3", "X3-4", "X3-5"], "at": "2026-12-23T11:38:10+01:00", "words": "yes to both, upload the improved MoE model and train tonight"}

- Exactly these three keys, exactly one such line in the file, valid JSON on one line. `GATE approval-line` prints the form.
- `approved`: only the parts that the user approved. X3 needs X3-1 to X3-4. U needs X3-1, X3-2 and X3-4.
- `at`: when the user said it, with the time zone. After the last change of the rules (e836d6e, 2026-12-23 10:22:16) and before the commit.
- `words`: copied from the user's message. Nobody but the user can approve; no agent writes this line on its own.
- The line never changes afterwards.

The recipe line stands at the end of the same section. The text from "What changes in our own rules" to the end of X3-4 must stay byte for byte as
it is at 7076587: if it changes, the gate refuses everything.

## Who fills what, and when (all steps: the coordinator)

| When | Pin | Value |
|---|---|---|
| done | `K_CHOSEN` | `sha256sum` line of `scratch/xp_t3/x3/K_CHOSEN` (three lines: `K=4`, `FORM=factor`, `RULE_OUTPUT_SHA256=`) |
| done | `APPROVAL_COMMIT` | full commit on `registry-v1` that holds the approval line: 7076587 |
| done | `X3_RECIPE_COMMIT` | full commit on `registry-v1` that holds the line printed by `GATE recipe-line`: 09cc1cf (GPUs 3 to 6; the first version, in 7076587, named 0, 1, 2 and 7). The chain's `GO` must name the same commit |
| once the chain is prepared | `X3_CHAIN_SCRIPT`, `_ENV`, `_FILES`, `_COMMIT` | `sha256sum` lines of `chain_x3.sh`, `x3.env`, `PINS.files`, `CODE_COMMIT` in the chain's folder |
| before any scoring | `INDEPENDENT_CHECK` | who checked this gate and job, when, and both sha256 that were checked |
| the chain says DONE | `X3_TRAIN_LOG`, `X3_EXPORT_VERIFY` | `sha256sum` lines of `logs/sft_<run>.log` and `ckpt/<run>/export_verify.json` |
| the chain says DONE | `X3_EXPORT_DIGEST` | `GATE digest ckpt/<run>/export` |
| after `GATE make-u` | `U_EXPORT_DIGEST` | `GATE digest ckpt/u_t3_q36moe72_x2_k4s/export` (the same as of `ckpt/x3_start_k4`) |
| when a package is built | `X3_PACKAGE_DIR`, `U_PACKAGE_DIR` | the folder of the trimmed package |

Commit `PINS.txt` on `x3-gate` after each change. A value that a record holds never changes, whichever the candidate: once U's scoring has begun, the
gate, the job and `INDEPENDENT_CHECK` are fixed for X3 too.

## Before the training

1. `K_CHOSEN` says K = 4 with the factor, as the approved text; the approval line and the recipe line are committed on `registry-v1` (all done).
2. `GATE prelaunch <chain folder>` says OK. It compares every tensor of the start folder with X2 (a minute or two).
3. Start the chain. After the launch nobody edits, copies over or touches `chain_x3.sh`, `x3.env`, `PINS.files`, `CODE_COMMIT`, `GO` or `K_CHOSEN`.
4. No snapshot and no checkpoint is scored. Any trace of it refuses X3.
5. No other training of this kind of model (qwen3_5_moe) with more than 200 steps, whatever its start folder, until X3 is decided: its log
   `logs/sft_*.log` refuses X3 for good. The three finished ones are known. Technical tests: always set at most 200 steps.
   `GATE check-command FILE` compares a test's log or `args.json` with the recipe and shows what differs because it is a test.
6. Until the final record, keep `SNAPSHOT.json`, `trainer_state.json`, all `*_verify.json`, `args.json` and `logging.jsonl` of the run, and the start folder until
   the gate's `begin` has passed for X3 and for U. The other weights of snapshots and checkpoints can go after DONE.

## Scoring X3

    GPUS=0 DEADLINE=<time> nohup setsid bash tools/x3/score_x3.sh sets --cand X3 > /home/prachh/work/mmbu/logs/score_x3_sets_X3.outer.log 2>&1 < /dev/null &

then `dryrun`, then `decide`, each after the one before says `end`. `decide` needs a DEADLINE at least 4 hours away, and the look must begin by
Sat 26 Dec 12:00. Results: `eval_x3/gate/X3/{prelook,final}.json`. The job prints no score.

## U, the fallback

`GATE make-u` once (hard links to the start folder, a second), then pin, `sets --cand U` and `dryrun --cand U`: allowed at any time after the approval,
best before X3 is decided, because they take about 45 minutes. The gate refuses U if one file differs from the start folder. The predictions
stored for rule X3-2 (`design/eval/x2_k4s`) never count for U: it is scored again. `decide --cand U` works only when X3 is out without a look:

- X3's prelook says NOT_PASSED, or
- `GATE --cand X3 decide --phase prelook` records DROPPED (not launched by Thu 24 Dec 20:00; not all steps by Fri 25 Dec 12:00) or
  ABANDONED (no verified export by Sat 26 Dec 00:00; no look by Sat 26 Dec 12:00). The clock decides, so it cannot be recorded earlier.

After any look of X3, also a broken one, U is refused for good.

## Without anybody present

`/home/prachh/work/mmbu/scratch/xp_t3/x3/score/run_u_scoring.sh` (U: `sets`, `dryrun`; Wed 23 Dec, ends by 15:45) and `run_x3_scoring.sh` (X3: `sets`,
`dryrun`, `decide`; the night after) run the steps above on GPU 0, each only after the one before. Their headers say when to start them and which
pins they wait for. They write status words only (`run_U.log`, `run_X3.log`). While one of them runs, edit and commit `PINS.txt` in one go.

## When it refuses

Exit code 2 and a file `eval_x3/gate/<X3 or U>/refused_*.json` with the reason; nothing is decided. Fix the cause or ask. Never work around it.
