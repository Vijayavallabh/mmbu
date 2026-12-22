# Scoring and gate of the Track-2 27B

Rules: LA-1, LA-2, LA-3 and LA-5 of `docs/overhaul_addendum_t2_27b_2026-12-22.md` (registry-v1). Nothing here scores or decides before the
user's approval is recorded. Written 2026-12-22, before any score of a fine-tuned 27B.

| File | What it does |
|---|---|
| `engine27.py` | the wrapper: run_official and dev_score of `eval/`, with three vLLM settings changed (256 requests, 0.89, capture size 256) |
| `gate27.py` | the rules as code; its docstring lists the readings; records in `judge27/gate`, each written once |
| `score27.py` | the job: own sets, judge, prelook, the one dev look, final |
| `rehearse27.py` | the same path on training rows, one GPU, about 20 minutes |
| `PINS.txt` | sha256 of every input; `RULES_COMMIT`: the commit with the approval (2026-12-22, filled) |

`judge27` is `/home/prachh/work/mmbu/scratch/larger_models/judge27`. Everything runs from `judge27/code`, an archive of one commit.

## Recording the approval (coordinator, only after the user's own words)

One line under `## Approval` in the addendum, committed on registry-v1. The values are the proposed ones; the older ones are
`"s2_lead": [0.010, 0.010]` and `"truncated_max": 0`. `approved` lists only what the user approved.

    - GATE27: {"approved": ["LA-1", "LA-2", "LA-3", "LA-5"], "at": "<ISO time>", "words": "<the user's words>", "s2_lead": [0.005, 0], "truncated_max": 5, "gpus_3_6": true}

Then put that commit's full hash into `RULES_COMMIT` in `PINS.txt`, commit on t2-27b, deploy again. If a rule's text changed on the way, the
gate refuses: change the gate (and `RULE_SHA`) first.

## Commands

    cd /home/prachh/v/mmbu/.claude/worktrees/t2-27b
    PY="env -u VIRTUAL_ENV CUDA_VISIBLE_DEVICES= TMPDIR=/home/prachh/work/tmp uv run --project /home/prachh/v/mmbu --no-sync python"
    $PY tools/t2_27b/score27.py deploy --commit t2-27b
    cd /home/prachh/work/mmbu/scratch/larger_models/judge27/code
    $PY tools/t2_27b/gate27.py check-pins
    $PY tools/t2_27b/gate27.py check-record      # LA-3's equalities now, not first at the look; prints no number
    $PY tools/t2_27b/gate27.py rules
    $PY tools/t2_27b/score27.py plan --gpus 3,4,5,6
    nohup setsid $PY tools/t2_27b/score27.py run --phase all --gpus 3,4,5,6 --wait > ../job.out 2>&1 < /dev/null &

- `--gpus 0` where GPUs 3-6 are not given to us. `--hold` only if no other job holds chain27's `TRAINING.lock`.
- Stop: `touch judge27/STOP` (remove it before a restart). The same command goes on where it stopped.
- `judge27/logs/score27.log` has status words only. Do not open `logs/dev_scores` or `logs/eval_dev_*` before `gate/final.json` exists.
- 27B-a is served from `judge27/models/sft_t2_27b_v94_mlp_nothink`, not from its `export/`: the export's template adds the stock "xhigh"
  reasoning message when nothing is passed. The packaged model must use the same one-line template (LA-6).
- `gate27.py compare-n2 --b none` (or 27B-b's final record) once N2 and the 27B are both decided. 27B-b's own gate (LA-4) is not built here.
