# tools/moe: running the Track-3 MoE route on GPUs 3-6 (coordinator)

The MoE route of `docs/overhaul_addendum_moe_2026-12-20.md`, approved by the user on 2026-12-20 at 09:35 CET
("approve all the decisions in the addendum"): E1-E11 of `docs/overhaul_addendum_bases_2026-12-20.md` and U1-U7.
This file covers task B3: the GPU 3-6 handling (E7 with U3), the MoE training chains (one stage at a time, E10) and the
export and D-1 steps after each stage. **Everything here is run by the coordinator, never by an agent.** The scripts
start nothing on their own; `make_chain_moe.sh` only writes a chain.

| Script | What it does |
|---|---|
| `gpus36.sh take [why]` / `release` / `status` / `release-at <time>` | takes GPUs 3-6 from the user's qwen3-235b server and gives them back; the release-at watcher gives them back at U3's latest |
| `gpu_reserve.py` | the reservation process `take` starts (about 1.55 GB on each of GPUs 3-6) |
| `make_chain_moe.sh` | writes the 0400 chain of one MoE training stage (a heal of X_P, or an extra X_U seed) |
| `export_run.sh` (task B1) | export + verification of an MoE run; the chains call it after training |
| `d1_delete_checkpoint.sh` | rule D-1: deletes a run's checkpoint once its export is verified |
| `moe_checks.py` | header/byte checks: `check-dir` (the X_P base) and `verify-export` (D-1's independent re-check) |

## 1. GPUs 3-6 (E7 with U3)

The user lent GPUs 3-6 on Dec 20 with "yes, stop the vLLM server on GPUs 3-6 and restart it once our job finished".
E7: take them about 3 hours before the first MoE GPU job, release them whenever no MoE GPU job is due within 3 hours,
and give them back by Wed 2026-12-23 18:00 CET at the latest (U3).

```
cd /home/prachh/v/mmbu-moe && tools/moe/gpus36.sh status
cd /home/prachh/v/mmbu-moe && tools/moe/gpus36.sh take 'heal seed 42 due at about 02:00'
cd /home/prachh/v/mmbu-moe && nohup setsid tools/moe/gpus36.sh release \
    > /home/prachh/work/mmbu/logs/gpus36_release.log 2>&1 < /dev/null &      # up to about 70 min
```

- **take**
  1. Refuses if anything on GPUs 3-6 is neither the user's `gpu_model.sh` server (its pid file and that pid's
     descendants) nor ours. It stops nothing else.
  2. Records the server spec (`server_spec_<time>.txt`).
  3. Stops the server with the user's own tool: `cd /home/prachh/chipwork && tools/gpu_model.sh stop`.
  4. Waits up to 10 min (`TAKE_WAIT_MIN`) until GPUs 3-6 have no process and less than 1024 MiB used.
  5. Starts the reservation detached: `CUDA_VISIBLE_DEVICES=3,4,5,6 uv run --project envs/train --no-sync python
     tools/moe/gpu_reserve.py --mmbu-moe-reservation ...`, 1 GiB plus the CUDA context on each GPU.
  6. Checks that the reservation holds all four GPUs. With them at 1.5 GB used, the user's harvest loop sees them busy
     ("GPUs busy; retry in 30 min").
  7. If the harvest loop restarted the server in the moment before the reservation held the GPUs, it stops it once
     more.
  8. Records what it stopped in `taken.env` (whether the user's server ran, its model, its API pid), so `release`
     restarts only that.
  9. Starts the **release-at watcher** (detached, from a private copy `release_at_gpus36.sh`, so later edits of the
     worktree cannot change it; `release_at.pid`, log `release_at.log`) unless one is running: at
     Wed 2026-12-23 18:00 CET (U3's latest release) it runs `release` every 5 min until it succeeds, if our
     reservation still runs then. It needs no agent (outages of 20-56 h are on record); `release`'s refusals still
     apply (an MoE stage holds the lock, another process on GPUs 3-6). A manual `release` stops it.
  10. Exit codes: 0 done (also "already held"); 2 refused; 3 the GPUs did not empty (nothing of ours is left running:
     in the race branch our reservation is stopped before the exit; see below); 4 the reservation failed.
- **release**
  1. Refuses while an MoE training chain holds `scratch/coordinator/moe/MOE_TRAINING.lock` (training, exporting or
     waiting to launch) or any process other than the reservation is on GPUs 3-6.
  2. Stops the reservation. It signals the pid only after checking that its command line carries
     `--mmbu-moe-reservation`.
  3. Stops the release-at watcher (a manual release supersedes it).
  4. Only if `take` stopped the user's server (`taken.env`): waits for the harvest loop to restart it. If
     `tools/gpu_model.sh status` still says "stopped" after 40 min (`RELEASE_WAIT_MIN`), it runs
     `tools/gpu_model.sh start <the model take stopped>` itself and waits up to 30 more min for "ready". If `take`
     found no server running, none is started. A take-time API process still alive (it keeps port 8011) is reported
     as a WARNING and never killed (the user's call).
  5. Exit 6 means the user's server did not come back and needs a look.
- **Records** are in `/home/prachh/work/mmbu/scratch/coordinator/moe/user_vllm/`, where `README.txt` describes the
  first lending:
  - `gpus36.log`: every take and release;
  - `reservation.pid`: the pid that nvidia-smi lists, written by `gpu_reserve.py` itself;
  - `reservation.log`;
  - `server_spec_<time>.txt`.
- **Manual fallbacks**
  - On Dec 20, 00:31-00:35, the server's API process hung on the harvest client's open connections after
    `gpu_model.sh stop`. Its workers had exited and the GPUs were free. It was force-quit (SIGINT, SIGTERM, then
    SIGKILL of that one pid). `take` reports such a leftover API pid as a WARNING and does not kill it. Deciding to
    force-quit it is the coordinator's call, because it keeps port 8011 and a later restart needs that port.
  - If `take` exits 3, look at `gpus36.sh status` and the spec file before doing anything else.
- **Who checks the reservation:** the MoE chains and B2's `ms1.sh` and `calibrate.sh` accept GPUs 3-6 only when they
  carry our reservation and nothing else (and, for the chains, less than 2,048 MiB used on each). `calibrate.sh` and
  `ms1.sh` also hold `eval_moe/locks/gpu<g>.lock` of their GPUs (as `score_moe.sh` does), refuse after Wed 23 18:00,
  and write only under `eval_moe/`; `ms1.sh` holds the MoE training lock for the whole run (its smoke is a training
  run) and refuses (exit 2, nothing written) while a chain holds it.

## 2. One MoE training stage per chain (`make_chain_moe.sh`)

Stages and their rules (addendum 2.2-2.3, 3 and 4):

| KIND, SEED | Run | Model, recipe | Latest start |
|---|---|---|---|
| heal 42 | `sft_t3_q36moe72_v94_heal` | `PRUNED_DIR` (run 1 pruned to 72 experts per layer, untrimmed), `MODEL_TYPE=qwen3_5_moe`, `TRAINABLE=moe_heal`, LR 1e-5 | K2, Mon 21 12:00 |
| heal 2 / 3 | `..._heal_d2` / `_d3` | the same `PRUNED_DIR` as heal 42 (one keep-set) | K3 - 10 h, Tue 22 02:00 |
| xu 2, `XU_BASIS=gapfill` | `sft_t3_q36moe_v94_nr_d2` | `Qwen/Qwen3.6-35B-A3B` @345d467b, `TRAINABLE=moe_nonrouted` (run 1's set), LR 2e-5 | the earlier of K2 - 11 h and K1 - 14 h (X_P must still be built and pass MS1 by K1): Sun 20 16:00 |
| xu 2 / 3, `XU_BASIS=written` | `..._nr_d2` / `_d3` | the same; Q1-Q3 answered yes in writing and filed in `docs/office_hours_log.md`; `tools/moe/RULE_STATUS.txt` at `COMMIT` says Q1=Q2=Q3=yes | K3 - 10 h |
| `RESUME=1` (same KIND, SEED) | the failed stage's run | the stage's own code snapshot, model and recipe, `--resume_from_checkpoint <its last checkpoint>`; once | K3 - (steps left x measured s/step + measured export + 1 h); heal 42 also K2 unless its first attempt ran at K2 (below) |

- **Common to all stages:**
  - `train/sft.sh <model> 3,4,5,6 sft/v94 <run> 2 <LR> zero3 -1 --router_aux_loss_coef 0.001`;
  - SEED = DATA_SEED, `SAVE_STEPS` 1000 (about hourly), `HF_HUB_OFFLINE=1`;
  - v9.4 data, pinned by row count and sha256.
- **X_U seed:** the swift arguments equal run 1's `args.json` except the seeds and the output directory
  (`tests/test_trainable_args.py`).
- **Before generating a heal chain:** MS1 has passed (B2's `ms1_report.json`, ok true and every check true, written by
  K1, Mon 21 06:00). Run 1's X_U export is verified and its checkpoint deleted (D-1), so the heal can launch.
- **Before generating an X_U seed chain:** the basis is recorded, a gap-filler or the written answers.

```
cd /home/prachh/v/mmbu-moe
KIND=heal SEED=42 COMMIT=$(git rev-parse moe-route) \
  PRUNED_DIR=/home/prachh/work/mmbu/ckpt/<x_p base> MS1_RECORD=<work>/ms1/ms1_report.json \
  MS1_OK='MS1 passed at <time>: <report path>' bash tools/moe/make_chain_moe.sh
# it prints the start line, e.g.:
nohup setsid bash /home/prachh/work/mmbu/scratch/coordinator/moe/chain_moe_heal42/chain_moe_heal42.sh \
  > /home/prachh/work/mmbu/logs/chain_moe_heal42.outer.log 2>&1 < /dev/null &
```

- **The generator refuses unless:**
  - the stage's run, chain and markers do not exist yet;
  - the v9.4 data match their pins;
  - `COMMIT` is on branch moe-route;
  - its `train/trainable_args.sh` gives the reviewed arguments for the mode;
  - its `train/sft.sh` and `envs/train/` equal run 1's code c7671c0, or `RECIPE_DIFF_OK='<reviewed reason>'` is set;
  - its `tools/moe/export_run.sh` has the interface the chain relies on;
  - for a heal, `PRUNED_DIR` passes `moe_checks check-dir` (72 experts, 11,939,550,576 parameters, tokenizer files);
  - for X_U, the HF cache's `refs/main` is 345d467b;
  - the latest start is still ahead.
- **Its output:** `scratch/coordinator/moe/chain_moe_<tag>/` with the chain (0400), `code/` (git archive of `COMMIT`),
  `CODE_COMMIT`, `PINS` and `state/`.
- **The chain waits** (every 2 min, logging every 30 min) until all of these hold on 3 checks a minute apart, and gives
  up at the latest start:
  - **E10(i):** the MoE lock `scratch/coordinator/moe/MOE_TRAINING.lock` is its own. One MoE training job at a time;
    the training processes inherit the lock.
  - GPUs 3-6 hold our reservation and nothing else, so `gpus36.sh take` must have run.
  - **D-1:** no other Track-3 MoE checkpoint (`ckpt/sft_t3_*q36moe*/v*/checkpoint-*`, the stage's own excluded: a
    resume starts from it; the Track-2 X is guarded by the MoE lock and D-2) and no other MoE training process.
  - **D-2:** /home free in GB minus the save peak (218 for a heal, 339 for an X_U seed) minus the plan reserve is at
    least 300. The plan reserve is 450 before Sun 20 14:00, 380 to Mon 00:00, 280 to Mon 12:00, 185 to Tue 00:00, 95
    to Tue 08:00, then 40. D-2's deletions of exported plan optimizer folders are the coordinator's, before the launch.
  - **E10(ii):** at least 640 GiB free (`df -BG`).
- **When it launches:** it logs `<time> <tag>: launching <run> on GPUs 3,4,5,6`, and when training ends
  `<time> <tag>: train/sft.sh exit <rc>`, then `<tag>: trained:` or `FAIL: <tag>: ...`. The MoE gate reads these lines
  for K2: heal 42 counts as running at Mon 21 12:00 only if an attempt (first or resume) launched by K2 had no end line
  by K2, or ended by K2 with `trained:`. It deletes nothing.
- **After training:**
  - The run counts as complete when its `logging.jsonl` ends at `global_step == max_steps`, the last checkpoint is at
    that step and every loss is finite. `sft.sh` may exit 1 from its `fp32_from_zero` epilogue on Qwen3.6's BF16 GDN
    tensors; the chain logs that exit code and does not use it.
  - It then runs B1's `export_run.sh <last checkpoint> ckpt/<run>/export Qwen/Qwen3.6-35B-A3B` with the stage's
    `EXPECT_EXPERTS` / `EXPECT_TOPK` / `EXPECT_TOTAL` / `EXPECT_ACTIVE`, logging to `logs/export_<run>.log`.
  - `ckpt/<run>/export_verify.json` must say ok. An export verified after K3 (Tue 22 12:00) does not count
    (`state/exported_after_K3`).
  - Markers: `ckpt/chain_moe_<tag>.DONE` or `.FAILED`, `state/{launched,trained,exported}`.
- **One resume per failed stage** (addendum 4, standing rule): `RESUME=1 KIND=<kind> SEED=<seed> [MS1_RECORD,
  PRUNED_DIR, MS1_OK or XU_BASIS, XU_OK as for the stage] bash tools/moe/make_chain_moe.sh` writes
  `chain_moe_<tag>_resume.sh` (0400) and `PINS_resume` next to the failed chain. Only for a stage that launched and
  left a checkpoint, with `ckpt/chain_moe_<tag>.FAILED` present, no training process of the run left and no earlier
  resume. Same guards, lock, recipe and export as the chain; it copies `logs/sft_<run>.log` and the outer log to
  `*.before_resume.log` (sft.sh rewrites its log), moves the FAILED marker to `.FAILED.before_resume` and touches
  `state/resumed`. A code fix is not a resume: stop and ask.
  - **Its latest start** is K3 minus: the steps left after the last checkpoint x the stage's own step time (the slowest
    of the last 200 logged intervals of its `logging.jsonl`), plus the slowest measured MoE export (`export_run start`
    to `EXPORT-VERIFIED` in `logs/export_sft_t3_*q36moe*.log`), plus 1 h. A resume that cannot export by K3 is not
    generated; without these measurements there is no resume.
  - **Heal 42:** the resume may launch after K2 only if the first attempt was still running at K2 and failed after it
    (its launch and end lines in `logs/chain_moe_heal42.log`). Otherwise it must launch before K2.
  - **X_U seed 2 as the gap-filler:** also early enough that X_P can be built and pass MS1 by K1, and the heal can start
    by K2, after the resumed seed's export.

## 3. After each stage: D-1, then the next stage

```
cd /home/prachh/v/mmbu-moe && tools/moe/d1_delete_checkpoint.sh <run> --confirm <run>
```

1. **It refuses unless:**
   - the export is complete and verified: the export's `export_report.json` and `ckpt/<run>/export_verify.json` both
     say ok, and no `export.partial` is left;
   - no process trains or exports the run;
   - `moe_checks verify-export` passes again on the last checkpoint: an independent byte-for-byte check, with 72 or
     256 experts from the export's config. Its record is `ckpt/<run>/d1_verify.json`.
2. **It keeps** `args.json`, `config.json`, `trainer_state.json` and `latest` in `ckpt/<run>/d1_kept/`.
3. **It deletes** every `ckpt/<run>/v*/checkpoint-*` and logs the deletion to
   `scratch/coordinator/moe/d1_deletions.log` and `ckpt/<run>/D1_DELETED`.
4. **It also serves run 1:** `d1_delete_checkpoint.sh sft_t3_q36moe_v94_nr --confirm sft_t3_q36moe_v94_nr` once B1's
   X_U export of run 1 has been verified.
5. **Then the next stage's chain can launch.** Generate it after D-1; a chain started earlier simply waits.

**Order on GPUs 3-6 (addendum 3, U3):**
1. take;
2. X_U export of run 1 (CPU, B1), then D-1 of run 1;
3. calibration and selection (B2, GPUs 3-6), slicing (CPU) and MS1 by K1;
4. heal 42 by K2;
5. after its export, D-1, then slot 2 (heal 2, or X_U seed 2 if Q1-Q3 are in writing), only if it can be exported by
   K3 and passes D-2;
6. scoring;
7. release.

X_U seed 2 may fill a gap only if the calibration, slicing or MS1 code is not ready when the GPUs are free, X_P can still
pass MS1 by K1 after it and the heal can still start by K2 (latest start Sun 20 16:00). Nothing runs next to a
training run on GPUs 3-6.

## Tests

```
cd /home/prachh/v/mmbu-moe && uv run pytest -q tests/test_moe_tools.py tests/test_trainable_args.py
source envs/train/env.sh && CUDA_VISIBLE_DEVICES="" uv run --project envs/train --no-sync pytest -q tests/test_trainable_args.py
```

The tests use stubs only: fake nvidia-smi, df, `gpu_model.sh`, server and reservation, and a throw-away git repository
with stub `train/sft.sh`, `package/export.py` and `export_run.sh`. They run on tiny synthetic models, with no GPU and
nothing real touched. The second line runs ms-swift's freeze logic on the real Qwen3.6 config on the meta device.
