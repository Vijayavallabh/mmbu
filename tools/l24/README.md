# Gate and scoring job of the improvement round "lift24", both tracks

Rules: `docs/overhaul_addendum_lift24_2026-12-24.md` on `registry-v1`, parts L-1 to L-4. How the code reads them where they leave a choice:
`READING` in `l24_gate.py`. Every record quotes both.

- **Track 3**: a new model against X3 (`release/x3_t3_q36moe72_k4_v96a_ascii`). **Track 2**: a new model against rc5 (`release/rc5_t2_9b_v94_mlp`).
- One look at the dev set per track, only after the user's yes, and never a second one.
- Everything is measured with the package that would be uploaded, never with the export.

| File | What it is |
|---|---|
| `l24_gate.py` | the candidate file, all bars, the number E, the lock of the look, the records. CPU only |
| `score_l24.sh` | predictions, judge, dry runs and the one look, on one GPU at a time |
| `PINS.txt` | every file and commit that counts. Read only as committed on branch `l24-gate` |
| `rehearse.py` | the gate on stored data, compared with `scratch/lift24/own.py` and `est.py`; reads no dev number |
| `test_l24.py`, `test_score_l24.py` | tests on made-up data |

Run the gate like this (written `GATE` below):

    cd /home/prachh/v/mmbu/.claude/worktrees/l24-gate
    env -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= TMPDIR=/home/prachh/work/tmp \
      uv run --project /home/prachh/v/mmbu-moe --no-sync python tools/l24/l24_gate.py --track 3 ...

Exit codes: 0 yes, 10 decided no, 2 refused (nothing is decided; the message says why), 1 an error (nothing is decided).

## The steps

Steps 1 to 4 never touch the dev set. They may run before the user's yes, with `--before-approval`. X3 took 35 minutes for the sets, 12 for the
dry runs and 10 for the decision on GPU 0; here one more set is asked, so plan an hour per candidate.

**1. Finish the package.** Only `README.md`, `MMBU_EVAL.md`, `TRAINING_DATA.md`, `LICENSE` and `LICENSE.base-model` may change after this step.
The gate compares it with the uploaded package: the same settings, tensors, types and template, the same `mmbu_eval.yaml`, no file that the uploaded
package does not have. Track 3 may have fewer vocabulary rows and 40, 36, 32 or 28 text layers. `scratch/lift24/trim/x5_v67` is not finished yet: it
lacks `mmbu_eval.yaml`, and `export_base.json`, `export_report.json`, `trim_report.json` and `vocab_remap.json` must not be in it.

**2. Write the candidate file.** It holds every sha256, the counted layers, rows and parameters, and is written once. An example for x5:

    GATE make-candidate --run l24_t3_x5v67 --what "X3 trained once on v9.7b, 67,067 vocabulary rows" --choice "highest E of ..." \
      --start X3=/home/prachh/work/mmbu/ckpt/sft_t3_q36moe72_v96a_k4_x3/export --data /home/prachh/work/mmbu/sft/v97b/full.jsonl \
      --log /home/prachh/work/mmbu/scratch/lift24/run97/x5_moe_p16/log --export /home/prachh/work/mmbu/scratch/lift24/run97/x5_moe_p16/export \
      --package /home/prachh/work/mmbu/release/<package> --out /home/prachh/work/mmbu/scratch/lift24/gate/l24_t3_x5v67.json

- `--run` begins with `l24_t3_` or `l24_t2_`. Another candidate gets another name.
- `--choice` says why this one, against which others, also those that only the helper scripts scored. In a tie it says why this is the smaller change.
- `--data` once per training file, `--log` once per training log; the log must hold the line `<time> swift exit 0`.
- The export, the start models, the data files and the log must stay in place, unchanged, until the scoring has begun; the package until the upload.
- A model made from models (a partial step, a step of 125%, a mix) needs `--kind blend` and each model with its weight, for example
  `--start X3:-0.25=/... --start x5:1.25=/...`. The weights add up to 1 and lie between -0.25 and 1.25. Such a model must itself be written by Sat
  Dec 26 12:00. The plain average of one training's snapshots is `--kind training` (the default) with the one start model.

**3. Pin it.** Put the printed line `T3_CANDIDATE=...` into `PINS.txt` and commit it on `l24-gate`. Never change `PINS.txt` while a job of that track runs.

**4. Score it.** GPUs 0 to 7 may be named; the job uses one at a time and waits until it is free. The other track may run at the same time.
On GPUs 3 to 6 our placeholder leaves too little memory for Track 3 and for all dry runs (X3 took 79,995 of 81,559 MiB at 0.92): while it is there, the
job uses these GPUs only for Track 2's predictions, judge and look. Name 0, 1, 2 or 7 for the rest.

    cd /home/prachh/v/mmbu/.claude/worktrees/l24-gate
    GPUS="0" DEADLINE=2026-12-26T18:00 nohup setsid bash tools/l24/score_l24.sh prepare --track 3 --before-approval \
      > /home/prachh/work/mmbu/logs/score_l24_prepare_T3.outer.log 2>&1 < /dev/null &

`prepare` is `sets` (seven sets, the judge, the table of all bars) and then `dryrun` (both memory settings). Without `--before-approval` once the user
has said yes. The table is in `logs/score_l24_prepare_T3.log`. After a stop, start the same line again: finished parts are kept.

Repeat steps 1 to 4 for every candidate that could go to the look. `GATE report` prints the table again.

**5. The user's yes** (see below), and the check by somebody who did not write this gate: `INDEPENDENT_CHECK`.

**6. The look and the decision.** `PINS.txt` names the chosen candidate again. The GPU must be free for 4 more hours, and the look must begin by Sat Dec 26 20:00:

    GPUS="0" DEADLINE=2026-12-27T00:30 nohup setsid bash tools/l24/score_l24.sh decide --track 3 \
      > /home/prachh/work/mmbu/logs/score_l24_decide_T3.outer.log 2>&1 < /dev/null &

The job asks the gate for every bar (`prelook`), then the gate makes the lock file `eval_l24/gate/T3/LOOK`, the job takes the one look, and the gate decides
(`final`). The log says only PASS or FAIL. The numbers are in `eval_l24/gate/T3/<run>/final.txt` (one page) and `final.json` (everything).
Nobody opens `logs/eval_dev_<run>*` or `logs/dev_scores/<run>*` before that. The final record is due by Sun Dec 27 08:00.

Between `prelook` and `final` nothing may change: gate, job, pins, candidate file, package. `PASSED` still needs the frozen package, its independent
check, and the user's yes to the upload by Sun Dec 27 12:00.

## The user's yes

Only the user can approve. No agent writes this on its own. On `registry-v1`, in one commit:

- The status line of the rules begins `**Status: APPROVED` and no longer holds the word PROPOSED.
- A section `## Approval` at the end holds exactly one line like this (`GATE approval-line` prints the form):

      - L24-GATE: {"approved": ["L-1", "L-2", "L-3", "L-4"], "tracks": [3, 2], "at": "2026-12-25T09:00:00+01:00", "words": "the user's own words"}

`tracks` names only the tracks that the user meant. `at` is when the user said it: after the last change of the rules, before the commit. The full number
of that commit goes into `RULES_COMMIT`. The line never changes afterwards.

**The rules must not change after the yes.** The gate compares every word from "What changes in our own rules" to the end of L-4. If the text changes before
the yes, also if only a result is added there: read the change against `TRACKS`, the constants and `READING` in `l24_gate.py`, correct them if needed, run
the tests, and take the new `RULES_TEXT_SHA256` from `GATE print-pins`. Results belong into `progress.md`.

## Who fills what, and when (all steps: the main session)

| When | Pin | Value |
|---|---|---|
| done | everything else in `PINS.txt` | `GATE print-pins` prints every value that can be computed |
| before `sets` of a candidate | `T3_CANDIDATE`, `T2_CANDIDATE` | the line that `make-candidate` prints |
| after the user's yes | `RULES_COMMIT` | the full commit on `registry-v1` that holds the approval line |
| before `decide` | `INDEPENDENT_CHECK` | who checked, when, the result, and the values of `GATE_SHA256`, `SCORE_JOB_SHA256` and `RULES_TEXT_SHA256` that were checked |

If the gate or the job must be corrected: only before a track's `prelook`, with new `GATE_SHA256` or `SCORE_JOB_SHA256`, new tests and a new check. The
record then names both versions. Look at the pins with `GATE check-pins --for now`, `--for score` or `--for decide`.

## Which candidate goes to the look

The one with the highest E among those that pass every bar on our own sets. The gate refuses a candidate if another one that it has scored has a higher E.
Ties, where the candidate file must say why this one is the smaller change from the uploaded model:

- within 0.3% of E;
- less than 1.5 points of E apart, if the higher E comes with a higher accuracy on the proxy (c) that does not hold as the mean over its eight datasets.

`GATE withdraw --run l24_t3_... --why "..."` takes a scored candidate out for another reason, for example an error in its data. It cannot be undone, and
the record of the look names it. E of X3 is 47.8 here, with X3's own size; the 48.3 in the rules counts X3 with the smaller vocabulary.

## When it refuses

- The message is on the screen or in the job's log, and in `eval_l24/gate/T<track>/<run>/refused_*.json`. Refused means that nothing was decided.
- `need a judge verdict`: start `sets` again; it judges what is missing.
- `changed since the scoring began`: the candidate or a pinned file is another one now. A new candidate needs a new run name.
- A look that broke off is never repeated. Its lock and its line in `logs/dev_access.log` stay. Stop and ask the user. The uploaded model stays.
- Never delete a lock, a record or a line of the log to make the gate go on.

## Tests

    cd /home/prachh/v/mmbu/.claude/worktrees/l24-gate
    env -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= TMPDIR=/home/prachh/work/tmp \
      uv run --project /home/prachh/v/mmbu-moe --no-sync python -m pytest -q -p no:cacheprovider tools/l24

The rehearsals take one to three minutes each: `rehearse.py own x5v67`, `same 3`, `same 2`, `chain`, `chain rc5`.
