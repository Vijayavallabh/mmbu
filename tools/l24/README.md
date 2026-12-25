# Gate and scoring job of the improvement round "lift24", both tracks

Rules: `docs/overhaul_addendum_lift24_2026-12-24.md` on `registry-v1`, parts L-1 to L-4. How the code reads them where they leave a choice:
`READING` in `l24_gate.py`. Every record quotes both.

- **Track 3**: a new model against X3 (`release/x3_t3_q36moe72_k4_v96a_ascii`). **Track 2**: a new model against rc5 (`release/rc5_t2_9b_v94_mlp`).
- **Several runs instead of one.** Both models answer each of our six sets in 3 runs and the counting set M1 in 9, every run with a new start of the engine. The
  means over the runs decide every bar and E. The form of the replies (bar 5) must be right in every single run. The runs of X3 and of rc5 are made once per
  track and count for every candidate. Their older stored answers no longer count.
- No number about results exists before all runs of both models are finished and judged. The number of runs is fixed: none more, none left out.
- One look at the dev set per track, only after the user's yes, and never a second one. Track 3's look was one run (Dec 25, 17:03). **Track 2's look has three runs of
  each model** (addendum of 2026-12-25, 20:34) and its own job: see "Track 2's look" below. Never start `score_l24.sh decide --track 2`.
- Everything is measured with the package that would be uploaded, never with the export.

| File | What it is |
|---|---|
| `l24_gate.py` | the candidate file, the records of the runs, all bars, the number E, the lock of the look, the records of the decision. CPU only |
| `score_l24.sh` | the runs on several GPUs side by side, the judge, the dry runs and the one look |
| `PINS.txt` | every file and commit that counts. Read only as committed on branch `l24-gate` |
| `rehearse.py` | the gate on stored answers of real models, compared with `scratch/lift24/own.py` and `est.py` |
| `test_l24.py`, `test_score_l24.py` | tests on made-up data |
| `look3.py`, `look3.sh`, `LOOK3_PINS.txt` | Track 2's look with three runs of each model: records and decision, the job, its pins (branch `l24-look3`) |
| `test_look3.py`, `test_look3_job.py`, `rehearse_look3.py` | their tests on made-up data; the whole job with the real models on a stand-in set |

Dev numbers: no script here opens a dev score file, except the gate in the last step for the one look. The stored dev numbers of X3 and rc5, which the look
is compared with, are read from the final records of their own gates: by `decide`, and also by the tests and by `rehearse.py chain`.

Run the gate like this (written `GATE` below):

    cd /home/prachh/v/mmbu/.claude/worktrees/l24-gate
    env -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= TMPDIR=/home/prachh/work/tmp \
      uv run --project /home/prachh/v/mmbu-moe --no-sync python tools/l24/l24_gate.py --track 3 ...

Exit codes: 0 yes, 10 decided no (for a run: it broke off), 2 refused (nothing is decided; the message says why), 1 an error (nothing is decided).

## The steps

Steps 0 to 4 never touch the dev set. They may run before the user's yes, or before `RULES_COMMIT` is filled in, with `--before-approval`.

**0. The runs of the uploaded model**, once per track, at any time, also before a candidate exists:

    cd /home/prachh/v/mmbu/.claude/worktrees/l24-gate
    GPUS="0 1 2 3 4 5 6 7" DEADLINE=2026-12-26T18:00 nohup setsid bash tools/l24/score_l24.sh reference --track 3 --before-approval \
      > /home/prachh/work/mmbu/logs/score_l24_reference_T3.outer.log 2>&1 < /dev/null &

For Track 2 the same with `--track 2` and `_T2` in the log's name; both may run at the same time with the same GPUS. The job takes the package and its sha256
from the newest freeze that names it (`release/FREEZE_FINAL_20261223_x3.json`, pin `REFERENCE_FREEZE`). It makes 27 runs, about 65 GPU minutes per track: 10 to
15 minutes on 8 free GPUs. If this step was left out, step 4 does it.

**1. Finish the package.** Only `README.md`, `MMBU_EVAL.md`, `TRAINING_DATA.md`, `LICENSE` and `LICENSE.base-model` may change after this step.
The gate compares it with the uploaded package: the same settings, tensors, types and template, the same `mmbu_eval.yaml`, no folder, and no file that the
uploaded package does not have. `tokenizer_config.json` may differ in `added_tokens_decoder` only. Track 3 may have fewer vocabulary rows (see below) and
40, 36, 32 or 28 text layers.

**2. Write the candidate file.** It holds every sha256, the counted layers, rows and parameters, and is written once. The call for x5x5c with 67,067 rows:

    L=/home/prachh/work/mmbu/scratch/lift24
    GATE make-candidate --run l24_t3_x5x5c --kind blend --what "the plain average of x5 and x5c, 67,067 vocabulary rows" --choice "highest E of ..." \
      --start x5c_moe_p16:0.5=$L/run97/x5c_moe_p16/export --start x5_moe_p16:0.5=$L/run97/x5_moe_p16/export \
      --data /home/prachh/work/mmbu/sft/v97b/full.jsonl --data /home/prachh/work/mmbu/sft/v98c/full.jsonl \
      --log $L/run97/x5_moe_p16/log --log $L/run97/x5c_moe_p16/log --export $L/models/x5x5c \
      --package /home/prachh/work/mmbu/release/x5x5c_t3_q36moe72_k4_v98c_v67 \
      --vocab-check /home/prachh/work/mmbu/scratch/lift24/gate/vocab_check_67067.json --out $L/gate/l24_t3_x5x5c.json

The call for f10 in Track 2 (`GATE` with `--track 2`; no `--vocab-check`; the package has rc5's 248,320 rows):

    GATE make-candidate --run l24_t2_f10 --what "f10: f9 trained once more, on v9.8c" --choice "highest E of ..." --start f9_9b_p16=$L/run97/f9_9b_p16/export \
      --data /home/prachh/work/mmbu/sft/v97b/full.jsonl --data /home/prachh/work/mmbu/sft/v98c/full.jsonl \
      --log $L/run97/f9_9b_p16/log --log $L/run97/f10_9b_p16/log --export $L/run97/f10_9b_p16/export \
      --package /home/prachh/work/mmbu/release/<the package's folder> --out $L/gate/l24_t2_f10.json

- `--run` begins with `l24_t3_` or `l24_t2_`. Another candidate gets another name.
- `--choice` says why this one, against which others, also those that only the helper scripts scored. In a tie it says why this is the smaller change.
- `--out` must lie below `scratch/lift24`: the job reads a candidate file only from there.
- The export, the start models, the data files, the logs and the records of every training behind the model must stay in place, unchanged, until the scoring has
  begun; the package until the upload. The snapshots may be deleted.
- The judge's answers of all rounds (the folders `judge/S_*` of the earlier rounds and of `scratch/lift24`) must stay until the last look is decided: their list is
  fixed when the reference's runs begin, and the gate refuses if one of them is gone or changed.
- The file of `--vocab-check` and the list that it names are read again at every step until `final`. So the commands here name copies that no script writes
  again: `scratch/lift24/gate/vocab_check_67067.json` and `keep_67067.json` (read-only, 67,067 rows, 0.49% of the items).

A candidate may be:

- the plain average of the five snapshots of one training: `--kind training` (the default), one `--start NAME=FOLDER`. The start may itself be a model of
  this round, for example x5's average for x6;
- a mix (`--kind blend`, both models with their weights, which add up to 1), and only one of these three, worked out to the trained models:
  - **a model and one that it was trained from**, with 0 to 1.25 of the trained one, for example `--start X3:-0.25=/... --start x5_moe_p16:1.25=/...`;
  - **siblings**, two to four trainings from the same start, **in equal parts**: x5 and x5c; x6 and x5c; x5, x5c and x5d; f9 and f9c; f10 and f9c; f9, f9c
    and f9d. Never with other weights;
  - one trained model of ours with **at most 0.25 of the original model**.

  Everything else is refused, also as the start of a training or on the way to another mix. So an average of siblings is not mixed any further, except with one
  more sibling. A mix must itself be written by Sat Dec 26 12:00.
- The average of three takes two calls: `mixg.py x5x5c <x5> <x5c> 0.5`, then `mixg.py x5cd <x5d> <x5x5c> 0.3333333333333333`. The statement is
  `--start x5x5c:0.6666666666666667=/... --start x5d_moe_p16:0.3333333333333333=/...`, with the data and logs of all three trainings. Give `mixg.py` a mix only
  as its second model: if it is the first, `mixg.py` writes over the `MIX.txt` of that mix, and the gate refuses.

**The statements must be those of the records.** The gate reads `env.first`, `log`, `ckpt/v*/args.json` and `export/average_report.json` of a training, and the first
line of a mix's `MIX.txt`, and follows them back to models under `ckpt/` or to the original model. Start folders, weights, data files and logs must be the
ones it finds there; it refuses if a record is missing. It believes these records: the packaging calculates the tensors again.

- `--data` and `--log`: those of every training of this round behind the model. For a model that is one training, its own alone are enough.
- The original model is the folder that the mix was made with: for Track 3 the snapshot of Qwen3.6-35B-A3B in `cache/huggingface`, for Track 2 the
  folder that `MIX.txt` names (`eval_v95/m8_models/stock_qwen35_9b_nothink` or the snapshot of Qwen3.5-9B).
- A training log ends with `<time> swift exit 0` as its last `swift exit` line. The gate takes this line itself; no other line counts.

**`--vocab-check FILE`** (Track 3, if the package has fewer rows than X3's 127,961): the calculation of how many items would be written with other word pieces,
each source left out in turn. One JSON file; shares from 0 to 1, not percent; more keys are allowed:

    {"rows": 67067, "share_questions": 0.0015, "share_answers": 0.0049, "share_items": 0.0049, "list_file": "/...json", "list_sha256": "..."}

An item counts in `share_items` if its question, its answer or both would be. Only `share_items` decides (at most 0.01); the record names all three.
`list_file` is the JSON list of the kept rows (numbers of the export, as `trim_vocab.py --keep-list` takes it) that the calculation is about; the package must
hold all of them. The names without `share_` are read as well. Track 2 keeps its 248,320 rows.

**3. Pin it.** Put the printed line `T3_CANDIDATE=...` into `PINS.txt` and commit it on `l24-gate`. Never change the candidate of a track while a job of that
track runs. A line for the other track may change at any time: a run that meets `PINS.txt` in that minute asks the gate again.

**4. Score it.**

    GPUS="0 1 2 3 4 5 6 7" DEADLINE=2026-12-26T18:00 nohup setsid bash tools/l24/score_l24.sh prepare --track 3 --before-approval \
      > /home/prachh/work/mmbu/logs/score_l24_prepare_T3.outer.log 2>&1 < /dev/null &

`prepare` is `sets` (what is missing of the reference's runs, the candidate's 27 runs, one judge stage for all, the table of all bars) and then `dryrun` (both memory
settings, about 12 minutes; not if a bar is missed). Without `--before-approval` once `RULES_COMMIT` is filled in. The table is in `logs/score_l24_prepare_T3.log`, with every
single run of both models. After a stop, start the same line again: finished runs are kept.

- Runs, judge and Track 2's look fit on every GPU, also beside our placeholder on GPUs 3 to 6 (memory setting 0.85). The dry runs and Track 3's look need a
  whole GPU (0.92): `GPUS` must then also name 0, 1, 2 or 7.
- A GPU is taken only when its lock is free and it was empty on 3 checks a minute apart. The job waits for busy ones and works on with the others.
- As long as trainings are queued, name in `GPUS` only GPUs that none of them needs (on Dec 25: 0): the job would take a GPU between two trainings and keep it until
  its runs are made.

Repeat steps 1 to 4 for every candidate that could go to the look. `GATE report` prints the table again.

**5. The user's yes** (see below), and the check by somebody who did not write this gate: `INDEPENDENT_CHECK`, in exactly this form, on one line:

    INDEPENDENT_CHECK=PASS; <who and when>; GATE_SHA256=<64 hex> SCORE_JOB_SHA256=<64 hex> RULES_TEXT_SHA256=<64 hex>

The three sums are those of `PINS.txt` that were checked. `<who and when>` is at most four words, a comma and the time, for example `independent check 4, 2026-12-25 12:30`,
and nothing more. For any other result the pin stays `TO_FILL`, and there is no look.

**6. The look and the decision.** `PINS.txt` names the chosen candidate again. The GPU must be free for 4 more hours, and the look must begin by Sat Dec 26 20:00:

    GPUS="0" DEADLINE=2026-12-27T00:30 nohup setsid bash tools/l24/score_l24.sh decide --track 3 \
      > /home/prachh/work/mmbu/logs/score_l24_decide_T3.outer.log 2>&1 < /dev/null &

The job asks the gate for every bar (`prelook`), then the gate makes the lock file `eval_l24/gate/T3/LOOK`, the job takes the one look, and the gate decides
(`final`). The log says only PASS or FAIL. The numbers are in `eval_l24/gate/T3/<run>/final.txt` (one page) and `final.json` (everything).
The job asks for the lock with its own run name (`take-look --run ...`): if `PINS.txt` names another candidate by then, there is no look. The lock is
given until Sat Dec 26 19:58, because the look's first line must be written by 20:00.
Nobody opens `logs/eval_dev_<run>*` or `logs/dev_scores/<run>*` before that. The final record is due by Sun Dec 27 08:00. Never stop this job.

Between `prelook` and `final` nothing may change: gate, job, pins, candidate file, package. `PASSED` still needs the frozen package, its independent
check, and the user's yes to the upload by Sun Dec 27 12:00.

## The runs and their records

    eval_l24/reference_t3_x3/        the uploaded model of Track 3; reference_t2_rc5 for Track 2
    eval_l24/l24_t3_x5x5c/           a candidate
        r1/ r2/ r3/                  one folder per run of the six sets
            official_v1cu_f/preds.jsonl, official_v1cu_meta/preds.jsonl, ...      the answers
            msv_id.json              the record of run r1 of the set msv_id: package and its sha256, GPU, start, end, exit code, sha256 of answers and log
            msv_id.log               the engine's log
        m1/ ... m9/                  the same for the nine runs of the counting set
        broken/<run>_<set>_<start>/  everything that a run left that broke off, with its record and the reason
        runs.log                     every start and end, only ever added to
    eval_l24/gate/T3/reference.json  when the reference's runs were opened, its package, the list of judge pairs that counts for the whole track

- **A run broke off** if its exit code is not 0, if its answers do not hold every question once, if the job ended before it, or if the package changed. It
  is put aside and made again as a whole. The report names it.
- **A finished run is never made again.** The gate refuses it, also if the record was taken away. After a report other answers are refused as well.
- The report refuses (`asked too early`) until all 54 runs are finished. It also refuses if a run was made with another package, was copied, has changed since, or
  if there are more runs than the rules name.
- `GATE status` says how many runs are finished. It shows no result.
- **To stop the job** (not in `decide`): `kill <pid>`; the number stands in the log's start line. Runs that are going end at once, with a record; a judge
  stage or a dry run finishes first.
- An engine that hangs is ended after 45 minutes; the longest run takes about 7.
- Two runs in a row that broke off stop the work on that GPU. If runs are left after two rounds, the job ends and says so. Look at the log in
  `broken/`, then start the same line again.

## The user's yes

Only the user can approve. No agent writes this on its own. On `registry-v1`, in one commit:

- The status line of the rules is exactly this, with the time of the yes and nothing more on the line: `**Status: APPROVED by the user on 2026-12-25 09:38 CET (see Approval).**`
- A section `## Approval` at the end holds exactly one line like this (`GATE approval-line` prints both forms):

      - L24-GATE: {"approved": ["L-1", "L-2", "L-3", "L-4"], "tracks": [3, 2], "at": "2026-12-25T09:00:00+01:00", "words": "the user's own words"}

`tracks` names only the tracks that the user meant. `at` is when the user said it: after the last change of the rules, before the commit. The full number
of that commit goes into `RULES_COMMIT`. The line never changes afterwards.

**The rules must not change after the yes.** The gate compares every word from "What changes in our own rules" to the end of L-4. If the text changes before
the yes, also if only a result is added there: read the change against `TRACKS`, the constants and `READING` in `l24_gate.py`, and correct them if needed.
Results belong into `progress.md`.

To renew `RULES_TEXT_SHA256` after the last change of the rules on `registry-v1`: `GATE print-pins | grep RULES_TEXT_SHA256`, put that line into `PINS.txt`, run the tests, commit on `l24-gate`.

## Who fills what, and when (all steps: the main session)

| When | Pin | Value |
|---|---|---|
| done | everything else in `PINS.txt` | `GATE print-pins` prints every value that can be computed |
| after the user's yes | `RULES_COMMIT` | the full commit on `registry-v1` that holds the approval line |
| before `sets` of a candidate | `T3_CANDIDATE`, `T2_CANDIDATE` | the line that `make-candidate` prints |
| before `decide` | `INDEPENDENT_CHECK` | `PASS; <who and when>; GATE_SHA256=... SCORE_JOB_SHA256=... RULES_TEXT_SHA256=...` (step 5) |

If the gate or the job must be corrected: only before a track's `prelook`, with new `GATE_SHA256` or `SCORE_JOB_SHA256`, new tests and a new check. The
record then names both versions. Runs that are finished stay. Look at the pins with `GATE check-pins --for now`, `--for reference`, `--for score` or `--for decide`.

## Which candidate goes to the look

The one with the highest E among those that pass every bar on our own sets, all in the mean over the runs. The gate refuses a candidate if another one that it
has scored has a higher E. Ties, where the candidate file must say why this one is the smaller change from the uploaded model:

- within 0.3% of E;
- less than 1.5 points of E apart, if the mean of c over the proxy's eight datasets does not point the same way as E.

It also refuses as long as another candidate was begun and has no report (`GATE report`) and no withdrawal: its E is not known. Candidates that only the
helper scripts scored are unknown to the gate: name them, with the reason, in `--choice`.

**One try per model.** A model is scored once. The gate refuses the same trained weights under another run name, with another package or with another vocabulary list,
whether they missed a bar or not: there is no further run afterwards. It also knows the same average if it was calculated another way, and a mix whose parts are all
less than 5 points of weight away from it. A candidate that was withdrawn before its report may be scored under a new name only if none of its runs was finished, or if
some but not all were and its package was another one. After a report the gate starts no run of the model any more. Otherwise stop and ask the user.

`GATE withdraw --run l24_t3_... --why "..."` takes a scored candidate out for another reason, for example an error in its data. It cannot be undone, and
the record of the look names it, with the number of its finished runs if it had no report yet. E of X3 was 47.8 in its old single run, with X3's own size.

## Track 2's look: three runs of each model (branch l24-look3)

Rule: `docs/addendum_track2_look_three_runs_2026-12-25.md` on `registry-v1`, sections 1 to 3, approved by the user on 2026-12-25 at 20:34:37. How the code reads it
where it leaves a choice: `READING` in `look3.py`. The gate, its job and `PINS.txt` are unchanged and do everything else.

- Three runs of the pinned Track 2 candidate and three of rc5, each with a new start of the engine, on the snapshot cf3445eb, with the same four commands as at the
  earlier looks. The means decide: T, base and base without counting each at least rc5's mean, exactly; at most 5 malformed replies in every run of the new model.
- Still one look: the first run makes the gate's lock file `eval_l24/gate/T2/LOOK`. After the decision nothing runs any more.
- Run k of both models is made on the same GPU, one after the other, and the starts alternate between the models.

**Never start `score_l24.sh decide --track 2`.** It would take the one look by the old rule, with a single run.

Everything runs in the checkout `/home/prachh/v/mmbu/.claude/worktrees/l24-look3`. `LOOK3` below stands for:

    env -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= TMPDIR=/home/prachh/work/tmp \
      uv run --project /home/prachh/v/mmbu-moe --no-sync python tools/l24/look3.py

1. The chosen candidate is pinned: `T2_CANDIDATE=...` in `PINS.txt`, committed on `l24-gate`. Then bring that commit here, so that both files are the same:

       git -C /home/prachh/v/mmbu/.claude/worktrees/l24-look3 merge --no-edit l24-gate

2. Somebody who did not write these files checks `look3.py`, `look3.sh` and the text of the rule. If all is well, the line goes into `LOOK3_PINS.txt`, in exactly this
   form (`LOOK3 print-pins` prints the sums), and is committed on `l24-look3`:

       INDEPENDENT_CHECK=PASS; <who and when>; LOOK3_PY_SHA256=<64 hex> LOOK3_SH_SHA256=<64 hex> TEXT_SHA256=<64 hex>

3. What is still missing? This names every open point at once, writes nothing and never touches dev (half a minute):

       bash tools/l24/look3.sh check

4. The look. It must begin by Sat Dec 26 19:58, so start it by 19:45 at the latest:

       cd /home/prachh/v/mmbu/.claude/worktrees/l24-look3
       GPUS="0 1 2" DEADLINE=2026-12-27T07:30 nohup setsid bash tools/l24/look3.sh go \
         > /home/prachh/work/mmbu/logs/look3_T2.outer.log 2>&1 < /dev/null &

   It asks for the gate's own `prelook` (every bar of L-3), makes the six runs and decides. `GPUS`: one to four of 0, 1, 2 and 7. Time: about 25 minutes with three
   GPUs, 45 with two, 65 with one (one run of a 9B model takes 9 to 10 minutes; a run that breaks off adds up to 10). A fourth GPU is only a spare for a busy one.

- **Log:** `logs/look3_T2.log`. It says which runs were made and at the end only `Track 2 DECIDED for <run>: PASSED` or `NOT_PASSED`. The numbers are in
  `eval_l24/gate/T2/<run>/final.txt` (one page) and `final.json`, not before all six runs are finished. Nobody opens `logs/eval_dev_*_look3_*` or
  `logs/dev_scores/*_look3_*` before that.
- **From the first run to the decision nothing may change:** no commit that changes `PINS.txt` on `l24-gate` or `look3.py`, `look3.sh`, `LOOK3_PINS.txt` here, no change of a
  package, of `eval/` or of the addendum. Commits of `progress.md` on `registry-v1` are fine.
- **Names:** `<run>_look3_run<k>`, so `l24_t2_..._look3_run1` to `3`, and for rc5 `reference_t2_rc5_look3_run1` to `3`. Each has one START and one END line in
  `logs/dev_access.log` (caller `tools/l24/look3.sh`), a log `logs/eval_dev_<name>@cf3445ebef35.log` and a score file `logs/dev_scores/<name>@cf3445ebef35.json`.
- **A run that breaks off** (exit code, 45 minutes without an end, a crash) is recorded in `eval_l24/gate/T2/<run>/look3/broken/` and made again as a whole under a new name
  (`..._try2`). A run whose score file is there and complete counts and is never made again. What a dead engine leaves on the GPU (its worker process) is ended by the
  job: only processes whose output is the log of that run. Two broken runs in a row on one GPU stop the work on it. The log of the run is not opened
  for that: it shows how many answers went to the judge, which gives away most of T. Read only its error lines:
  `tr '\r' '\n' < <log> | grep -aE 'Error|Traceback|out of memory|refused' | grep -avE 'judged|hedged|Processed prompts|it/s' | tail -n 20 | cut -c1-200`.
  Then start the same line again. If a GPU is broken, leave it out of `GPUS`: a half-finished pair then goes to another one.
- **To go on after a crash or a reboot:** the same line again. Finished runs stay. **To stop it:** `kill <pid>` (in the log's start line); the runs that are going are finished
  first, then nothing new begins.
- `LOOK3 status` says how far it is, without a number.
- If the look has not begun by Sat 19:58, or is not decided by Sun Dec 27 08:00, the same line records `ABANDONED` without reading a number, and rc5 stays. No run begins
  after Sun 07:40.

What the scripts of the packaging (`scratch/lift24/pkg2`) read, and where it is in `final.json`:

| Field | What it holds here |
|---|---|
| `status`, `X`, `track`, `written_at`, `prelook_sha256`, `candidate.package.dir`, `.files` | as in the gate's own record |
| `look.start`, `look.end` | time and line of the first run's START and of the last run's END (with `prelook_sha256=`, ` rc=0 `, `aggregate_sha256=`) |
| `look.runs` | the six runs in the order of their starts: name, model (`new` or `rc5`), run, attempt, GPU, start, end, minutes, exit code, package, numbers with the sha256 of the score file |
| `look.broke_off_and_made_again` | the attempts that broke off, with the reason |
| `bars` | T, BASE, BASE_WITHOUT_COUNTING: the two means, also as exact fractions, and their difference; MALFORMED: each run of the new model |
| `dev.candidate`, `dev.rc5` | the means under the names that the gate uses for one run; `malformed` is the highest of the three runs |
| `spread_between_runs`, `single_run_of_2026_12_16` | standard deviation between the runs; rc5's old single run. Reported only |
| `approval_of_three_runs`, `rule_of_three_runs`, `reading_of_three_runs` | the user's yes, the text of the rule, the reading |

To count the models that were scored on dev from `logs/dev_access.log`, take `_look3_run<k>` and `_try<n>` off the names: `re.sub(r"_look3_run\d(_try\d+)?$", "", name)`.
The look then adds one model, the new one; `reference_t2_rc5` is rc5, which was counted before as `sft_t2_9b_v94_mlp`.

Tests: `test_look3.py` (6 minutes), `test_look3_job.py` (4 minutes). `rehearse_look3.py` makes the whole job with the real packages, engine, judge and scorer on 32 of our own
questions, in a stand-in tree on two of GPUs 3 to 6; it never touches the dev set. Done on 2026-12-25, 21:17 to 21:34, on GPUs 3 and 4 with f10cb's package, with one engine
killed in the middle of a run and the job stopped and started again: every check OK. Since then only `check`, the end of a look that comes too late, and texts have changed.

## When it refuses

- The message is on the screen or in the job's log, and for the steps of a decision in `eval_l24/gate/T<track>/<run>/refused_*.json`. Refused means that
  nothing was decided.
- `need a judge verdict`: start `sets` again; it judges what is missing.
- `asked too early`: start `sets` (or `reference`) again; it makes the runs that are missing.
- `the runs are not those of the rules`: a run was copied, changed, made with another package or made twice. Stop and ask; never correct a record.
- `changed since the scoring began`: the candidate or a pinned file is another one now. A new candidate needs a new run name.
- `was begun already as ...: every model has one try`: this model had its try, or it is being scored under another name.
- `none of the mixes of reading 11`: such an average is not allowed (see step 2).
- `the records of ... do not fit`, `no record says how ...`: the statement about the model or the record beside it is wrong. Correct the call; never a record.
- `names another dev look of this round`: since Dec 24 18:10 somebody looked at dev under a name that no track's lock file (`LOOK`) holds. That stops both
  tracks. Stop and ask.
- A look that broke off is never repeated. Its lock and its line in `logs/dev_access.log` stay. Stop and ask the user. The uploaded model stays. (Track 3. In Track 2's look a
  run that broke off is made again as a whole: start the same line again.)
- Never delete a lock, a record or a line of a log to make the gate go on. One exception, in Track 2's look only: if it is refused with `broken/<name>.json exists: written once`,
  check that this file names the same run and that no process of that run lives, delete only that run's `look3/<unit>.running.json`, and start the same line again.

## Tests

    cd /home/prachh/v/mmbu/.claude/worktrees/l24-gate
    env -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= TMPDIR=/home/prachh/work/tmp \
      uv run --project /home/prachh/v/mmbu-moe --no-sync python -m pytest -q -p no:cacheprovider tools/l24

That takes about 20 minutes in one process. `test_l24.py` also reads the records of the real models of this round (x5, x6, x5c, x5d, f9, f10, f9c, f9d and their
mixes), as far as they exist; it needs no weights of them.
The rehearsals take one to three minutes each: `rehearse.py own x5x5c`, `own x5`, `own f9`, `same 3`, `same 2`, `chain 3`, `chain 2`. Their runs are made up from
the stored single runs of the models, in `chain` with small random changes.
