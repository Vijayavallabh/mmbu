# Interfaces of the v9.6a stage-2 components (N2 and N3)

For the four agents who build, in parallel, the gate, the scoring job, the training chains and the packaging chains.
The rules stay in docs/overhaul_addendum_newdata_2026-12-21.md (§4, §5, NA-3 to NA-15), tools/v96/AMENDMENTS.md and
tools/v96/PINS.txt. If this file disagrees with them, they win: report it. "(OPn)" marks a choice the rules leave open
(section 10). Written 2026-12-22, before any v9.6a row, model or statistic existed. Nothing here is armed.
Updated the same day, when the four components were merged on branch v96-stage2, to what the code does. The whole path is
tested on fake data by tests/test_v96_end_to_end.py; how to fill the stage-2 pins is in tools/v96/STAGE2_FILL.md.
Here and in STAGE2_FILL.md `$W` is the data folder. In RUNBOOK96.md `$W` is the round checkout and `$D` the data folder: never
share a shell between them.

    W=/home/prachh/work/mmbu              L=$W/logs           E=$W/eval_v96        P=$W/scratch/v96_prep
    MAIN=/home/prachh/v/mmbu              (branch registry-v1; the dev look runs here)
    ND=$MAIN/.claude/worktrees/newdata-v96   (branch newdata-v96; gate, predictions, judge, soups, packaging run here)
    C=$W/scratch/coordinator              ENVT=$MAIN/envs/train    (ND has no GPU venvs: always use MAIN's envs/)

## 1. Names

| What | Name |
|---|---|
| N2 run (= the N2 candidate) | `sft_t2_9b_v96a_mlp` (seed 42, GPUs 1,2,7 together) |
| N3 runs, in launch and seed order 42 2 3 4 5 6 7 | `sft_t3_08b_v96a`, `sft_t3_08b_v96a_d2` ... `sft_t3_08b_v96a_d7` (one GPU each) |
| N3 shipped soup ("ship") | `soup_t3_08b_n3`: every run exported at the decision, 4 to 7 |
| N3 sub-soup ("sub") | `soup_t3_08b_n3s4`: the first four of N3_RUNS that exported (OP1). With exactly 4 runs it is not built: ship is also sub |
| Comparators | F1 `soup_t3_08b_f1`; rc5 T3 `soup_t3_08b_v94`; R2 = rc5 T2 `sft_t2_9b_v94_mlp` |
| Packages (OP12) | `$W/release/rc7_t2_9b_v96a_mlp`, `$W/release/rc7_t3_08b_n3_ascii`; work folders: the same name + `_work`; trim `$W/release/trim/soup_t3_08b_n3_ascii` |
| Freeze records | `$W/release/FREEZE_FINAL_<yyyymmdd>_n2.json` / `_n3.json` |

**Sets.** Run names are read from PINS.txt, not typed again. The folder is `$E/<run>/<folder>/preds.jsonl`; items come from the pin.

| Set | Pass-1 / Pass-2 folder | Item pins | Read by |
|---|---|---|---|
| msv_id | official_v1cu_f / official_v1cu_meta | MSVID_P1 / P2 | NB1, NS, NB4, NB5 |
| new_v9_ext5 | official_new_v9_ext5 / .._meta | NEW5_P1 / P2 | NB2 (Pass 1), NB5 |
| new_v9_ext6 | official_new_v9_ext6 / .._meta | NEW6_P1 / P2 | NB2 (Pass 1), NB5 |
| unseen_v92 | official_unseen_v92 / .._meta | PROXY_P1 / P2, cut to PROXY96 | NB3, NB4, NB5 |
| new_v9_ext7 | official_new_v9_ext7 / .._meta | NEW7_P1 / P2 | NP, NB5 |
| m1 | official_counting_m1_v1 / none | M1_ITEMS | NM1 (N3); N2: NB5's count of truncated replies (AMENDMENTS.md A6, A9), otherwise reported |
| ood_v3 | official_ood_v3 / none | OOD_V3 = $W/msv/ood_v3/items_f2.jsonl, Pass 1 only (OP4) | NI, NB5; skipped if ABSENT |

**Who is predicted on what.** All new predictions go to `$E`; nothing under eval/, eval_v95/ or eval_moe/ is written.

| Run | New predictions | Existing sides (read only, never re-scored) |
|---|---|---|
| F1 | ext7, m1 (OP5), ood_v3 | msv_id, ext5, ext6, unseen_v92: files and pairs named in F1_PRELOOK |
| rc5 T3 | ext7, ood_v3 (OP6) | RC5T3_* pins; ext5/ext6 pairs named in F1_PRELOOK |
| rc5 T2 (R2) | ext7, m1 (reported), ood_v3 | RC5T2_* pins; ext5/ext6 pairs named in G5_PRELOOK |
| N2 run | all seven sets | |
| N3 ship | all seven sets | |
| N3 sub | msv_id, ext5, ext6, unseen_v92, ood_v3 | |
| each N3 run | msv_id, unseen_v92 | |

Track 2 (N2, rc5 T2) is served non-thinking with NONTHINK_TEMPLATE. Prediction settings are chain_v95_eval.sh's
(run_official on the raw items file; complete = one row per filtered row; an incomplete file is moved aside).

## 2. Files

| File | Written by | Content |
|---|---|---|
| $W/sft/v96a/{full.jsonl, full.meta.jsonl, FREEZE_MANIFEST.json} | round freeze (not ours) | the data |
| $W/sft/v96a/V96A_TRAIN_GO | round freeze | "frozen", NOT "verified" (OP2) |
| $P/round/V96A_VERIFIED.json | coordinator, after the independent verifier's PASS | `{verdict:"PASS", verified_at, manifest_sha256, rows, d_sha, ready_ids:[], new_rows, minimum_wave_ok:true, report, report_sha256}` (OP2) |
| $P/round/WAVE_CANCELLED | coordinator | one line with the reason; both candidates become ABANDONED |
| $P/round/V96_PINS_CHECKED.txt | coordinator, after each independent stage-2 check | lines `<sha256 of PINS.txt>  PASS  <report path>`; the last line of a sha256 counts (gate, scoring job, packaging), so an appended `FAIL` withdraws a check |
| $P/round/proxy96_ids1.txt, proxy96_ids2.txt | round agent, from proxy96.json (RUNBOOK96 step 7b), once; read-only | sorted ids, one per line, final newline; the file sha256 = PROXY96_IDS*_SHA256 |
| $P/round/proxy96.json | round agent (RUNBOOK96 step 7b), once; read-only: round tool proxy96_detail.py, final run with `--manifest` and `--also` | the pin XCHECK_DETAIL_V96A: per items file the cross-check's counts and `items_matching_training_ids` (OP3) |
| $P/round/m1_verify_v96a.json | round agent (RUNBOOK96 step 7b), once; read-only: copy of build_counting's verify.json after `verify --frozen sft/v96a` | the pin M1_VALIDITY_V96A; needs unreadable, reference_hits, training_hit_items, training_indexes with `v94_training` and `frozen_v96a` |
| $W/ckpt/<run>/export/, $L/{sft,export}_<run>.log | training chains; soups: scoring job | an export counts if the log holds `"ok": true` and export/config.json exists |
| $C/chain_n2/, $C/chain_n3/ | generators | `chain_n{2,3}.sh` (0400), `code/` (git archive), `CODE_COMMIT`, `state/` (section 7); logs $L/chain_n2.log, $L/chain_n3.log |
| $C/jobs/chain_v96_eval.sh | coordinator copies tools/v96/chain_v96_eval.sh | deployed scoring job |
| $L/chain_v96_eval.log | scoring job, all modes | whole lines `<iso time> [<mode>] <text>` |
| $E/judge/S_<yyyymmddThhmmss>_<tag>/{pending,verdicts}.jsonl | scoring job | one judge stage; never appended to; it is `T_...` while the judge works, and a failed one is renamed `X_...`. Tags: `cmp_t3`, `cmp_t2`, `cmp_ood`, `n2`, `n3_<run>`, `n3_soups` |
| $E/state/ | scoring job | `COMPARATORS_DONE`, `COMPARATORS_OOD_DONE`, `N2_SCORED`, `N3_SCORED`, `<stage>_started`, `<stage>_done`, `<stage>_resumed`, `STOP` (coordinator) |
| $L/chain_v96_eval_<mode>_{gate,pins}.out | scoring job | the gate's printed output; not in the job's log. People read it only once the decision has ended |
| $E/gate/{N2,N3}/ | gate only (its `plan` writes $E/gate/export_times.json) | `prelook.json`, `final.json`, `prelook.txt`, `decision.txt`, `refused_<phase>_<time>_<pid>.json` |
| $E/locks/gpu{0,1,2,7}.lock | every GPU user | section 4 |
| $L/dev_scores/<run>@cf3445ebef35.json | dev_snapshot_eval.sh | the dev aggregate; the look's lines are in $L/dev_access.log |
| $C/package_n2/, $C/package_n3/ | make_package_chain.sh | `package_n{2,3}.sh`, helpers, `chain_state/`; logs $L/package_n2.log, $L/package_n3.log |

## 3. Order of events (CET; cutoffs are read from PINS.txt)

1. The round freezes sft/v96a and writes V96A_TRAIN_GO. The independent verification (about 1.7 h) passes, and the
   coordinator writes V96A_VERIFIED.json. **Hard freeze is judged on `verified_at`**: ≤ Wed 23 18:00 for N2 and N3;
   ≤ Thu 24 06:00 for N2 alone; later, or with WAVE_CANCELLED, both ABANDONED.
2. The coordinator generates and arms the two training chains. Both wait for V96A_VERIFIED.json.
3. **N2** starts when the V95 jobs on GPUs 1, 2 and 7 have ended (locks and empty GPUs), at the latest Thu 24 08:00.
   About 10.2 h to export.
4. **Comparators** (ext7, m1): once every stage-2 pin except OOD_V3 is filled and checked. GPU 0 as soon as it is open
   (section 4), else GPU 1 after N2's training. Their ood_v3 part runs once OOD_V3 is filled; with ABSENT it only
   writes COMPARATORS_OOD_DONE.
5. **N3 runs**: GPU 0 once X is decided and not PASSED and COMPARATORS_DONE exists (wait at most 2 h after GPU 0
   opened, OP9); GPUs 2 and 7 after N2's training ends (exported, failed twice, or never started and past its
   cutoff); GPU 1 after N2's decision. Each free GPU takes the next run of N3_RUNS.
6. **Stage-2 pins complete** (OOD_V3 included) and in V96_PINS_CHECKED.txt. Before that no N export is scored. Then
   exports are predicted and judged as they come.
7. **N2 decision** at its export after scoring, ≤ Fri 25 20:00: prelook, the dev look if authorized, final.
8. **N3 decision**, never before X's record: at the 7th export or Thu 24 12:00 with ≥ 4 exports, whichever is first;
   with fewer than 4 at Thu 12:00, at the 4th export, ≤ Fri 25 08:00; else ABANDONED. The gate's `plan` fixes the
   list of runs; exports after that moment are ignored. Then the soups are built, scored and decided (OP8).
9. **ADOPTED** starts that candidate's packaging chain: package, checks, freeze, private upload, verify. Target Sat 26
   12:00; no upload starts so late that it cannot end by Sun 27 12:00. The independent check of the package follows.
   Designation and publication are the user's.

**If X becomes PASSED at any time:** N3 is ABANDONED. The N3 chain launches nothing more and stops only the process
groups it started; the scoring job makes no further N3 prediction, judgement or gate read; the gate records ABANDONED
from X's status alone. N2 is not affected.

**X's state.** Read only `.status` of X_FINAL, else of X_PRELOOK; print and store nothing else of those files.

| Status | State |
|---|---|
| PASSED in final.json | PASSED |
| NOT_PASSED, DROPPED, NO_MOE, ABANDONED, in either file | DECIDED |
| LOOK_AUTHORIZED without a final, no file, unreadable, any other word | DUE: GPU 0 stays closed and N3 is not decided (OP7) |

**One resume per failed stage.** Training: `train/sft.sh ... -1 --resume_from_checkpoint <last ck>` with the same seed and
GPU count (attempt-1 logs become `*.attempt1`; a stage with no checkpoint restarts from zero, and that is its resume).
Prediction, judge, soup and packaging steps: run again once. The marker `state/<stage>_resumed` is written before the
second attempt; if it exists, the stage is FAILED. A dev look and an upload commit are never repeated automatically.

## 4. GPUs and locks

- Allowed: 0, 1, 2, 7. GPUs 3-6 are refused by every script. GPU 0 only through `v96_gpu0_open`.
- Every GPU user, **the training chains included**, holds all locks of its GPUs for the whole stage, through the child
  process (inherited descriptors). All or nothing: N2 takes 1, 2 and 7 together or none.
- Copy the functions of **tools/v96/v96_gpu.sh** (tested on fake locks and a fake nvidia-smi) unchanged into each script that uses a GPU: `v96_x_state`,
  `v96_x_running`, `v96_gpu0_open`, `v96_gpu_empty`, `v96_gpus_take g...`, `v96_gpus_drop`. Lock order per GPU: eval_moe,
  eval_v95 (both read-only, if the file exists), eval_v96; then < 1000 MiB and no process, three times a minute apart.
- Never call `v96_gpus_take` in `$( )` or a subshell (it opens the locks in its caller). Retry every 5 minutes, and
  re-check cutoffs, X's state and STOP after every wait.
- The older training chains and fillers take no lock (OP13); only the empty checks guard against them.
- Scoring tries GPUs 1, 2, 7, 0 in that order; the comparators try 0 then 1. Packaging uses 2, 7, 1, 0.
- N3 launch rule (OP9): launch if now + 8.8 h ≤ Thu 24 12:00; or if fewer than four runs are exported or can export by
  then and now + 8.8 h ≤ Fri 25 08:00. Never after Thu 24 08:00, a resume included (OP10).

## 5. Gate: tools/v96/n_gate.py (pins N_GATE, N_GATE_TESTS = tests/test_v96_gate.py)

Run from ND: `uv run --no-sync python tools/v96/n_gate.py <command>` (TMPDIR=/home/prachh/work/tmp).

| Command | Effect | Exit |
|---|---|---|
| `check-pins --for comparators\|N2\|N3 [--loaders]` | pins.py at stage 2, the PASS line of V96_PINS_CHECKED.txt, and the round's records; `comparators` allows OOD_V3=TO_FILL and nothing else; `--loaders` also recomputes the comparators' existing sides (prints no number) | 0 ok, 2 refused |
| `plan --candidate N2\|N3` | records export times; prints the plan JSON; no statistic | 0 GO, 3 NOT_YET, 10 ABANDONED or RECORDED, 2 refused |
| `format --run R` | parse, truncation and grader-string counts only; the one check allowed before the decision | 0, 2 |
| `decide --candidate N2\|N3 --phase prelook` | own-set bars, writes prelook.json | 0 LOOK_AUTHORIZED, 10 decided no, 2 refused |
| `decide --candidate N2\|N3 --phase final` | adds NB6, writes final.json | 0 ADOPTED, 10 decided no, 2 refused |

The judge's requests are made by the scoring job's own step (the gate has no `pending` command). Any other failure is 1.
`check-pins --for N2` covers every stage-2 pin, the N3 chains' too. Status words: plan `GO NOT_YET ABANDONED RECORDED`; prelook `LOOK_AUTHORIZED NOT_ADOPTED
ABANDONED`; final `ADOPTED NOT_ADOPTED ABANDONED`. A prelook that is not LOOK_AUTHORIZED ends the decision without a
final. A record is written once (O_EXCL, 0444) and never replaced.

- **plan JSON:** candidate, status, why, now, decision_time, x_state (N3), verified_at, runs[] (name, exported_at), ship,
  sub, sub_ingredients[], R.
- **prelook.json:** candidate, phase, track, written_at, plan, status, why, test, R (`{primary, rc5}`), ship, sub,
  weights (run -> safetensors sha256, soup ingredients), training_chain, proxy_rows, exclusions (per set: ids removed by
  the cross-check), bars, probe (`{pin, blind, blind_cells[], per_set}`), judged_null_scored_0, cache_conflicts,
  verdict_files, inputs (file -> sha256), reported (section 5.2's and 5.3's "reported only" rows), gate, pins,
  stage1_block (verbatim) and stage1_sha256, rules, reading.
- **bars:** one object per bar id (NB1 NB2 NB3 NS NB4 NB5 NP NI NM1; NB6 in final): `{applies, pass, side: "ship"|"sub"|"run",
  rows: [{set, pass_no, against, n, value, ref, diff_points, ci95_points, need_points, pass}], why}`. `applies:false` has a
  reason and does not count against the candidate. N2's NB5 also holds `truncated_limit` (AMENDMENTS.md A6): at most 5 truncated replies
  over msv_id, ext5, ext6, unseen_v92 and m1 (14,204 replies), with the rule, its source and the count per set. A truncated Pass-2 reply
  counts there and does not fail the Pass-2 parse bar by itself (A9: pass2_decision, pass2_truncated, pass2_truncated_unparsed,
  pass2_not_truncated_parsed). N3's limit is zero, and its bars are unchanged.
- **final.json:** candidate, phase, track, written_at, status, why, test, R, prelook_sha256, dev (per side: base, base
  without counting, malformed, aggregate, sha256), dev_look (start, end, aggregate), dev_code, probe, margins, bars, gate,
  pins, stage1_sha256, rules, reading.

Rules for its code:
- Uses v95_gate's statistics only (paired, score_pass1/2, diff_cell, b1, b2, b5, b6 helpers, dev_numbers, Cache).
  Never its check_pins, items()/SETS, proxy_ids, export_time, GateLock, record_out, prelook or final: they use V95's
  paths and pins or write to eval_v95. NB4 at N = 3-7 is n_gate's own, with a test at 6 and 7.
- Judge pairs: a comparator's existing sides use exactly the pairs of their own record (section 1); its new sets and the
  candidates use $E/judge/S_*; a later stage wins; an unparsable verdict after the retry counts as wrong.
- Items that match v9.6a's images leave both sides (OP3). A record of XCHECK_DETAIL_V96A without its id list, with ids
  that the file does not hold or with another count than XCHECK_EXT7 refuses.
- ABSENT, or no applicable NI set: NB6 margins against F1 or R2 are 0 and `probe.blind_cells` names the cells. Against
  rc5 it stays -1.52. A filled OOD_V3 must work as well.
- ABANDONED for X PASSED, a missed freeze, a cancelled wave or a passed decision time is written with the stage-1 pins
  alone, and opens no prediction, verdict or aggregate. N2's final after CUTOFF_N2 is ABANDONED.
- **Refuses** if: any needed pin is TO_FILL or fails; PINS.txt is not in V96_PINS_CHECKED.txt; the stage-1 block differs
  from commit 63c709c's; X is DUE (N3); a prediction file is incomplete or a verdict missing; the dev look lines are not
  exactly one START and one END with rc=0 and this prelook's sha256; an aggregate differs from its hash; eval/ is not
  EVAL_TREE in ND and MAIN. rc5's two dev aggregates are re-hashed at the final phase, not before.

## 6. Scoring job: tools/v96/chain_v96_eval.sh (pins EVAL_JOB, EVAL_JOB_LOG; tests/test_v96_chain_eval.py)

`nohup setsid bash $C/jobs/chain_v96_eval.sh comparators|n2|n3 > $L/chain_v96_eval_<mode>.outer.log 2>&1 < /dev/null &`

One instance per mode (flock on `$L/chain_v96_eval_<mode>.lock`). It waits for its pins, then checks that its own sha256
is EVAL_JOB and, before every stage, that eval/, the CODE_* pins and dev_snapshot_eval.sh are unchanged.

| Mode | Does |
|---|---|
| comparators | step 4 of section 3, judge pairs, the COMPARATORS_* markers |
| n2 | waits for the export and all pins; predicts, judges, writes N2_SCORED; prelook; dev look; final |
| n3 | waits for exports; predicts and judges each run; at `plan` GO builds ship and sub with package.soup, scores them, writes N3_SCORED; prelook; dev look; final |

A prediction or judge run that takes more than an hour, or still runs once CUTOFF_N2 (mode n2) or UPLOAD_LATEST has passed,
is ended by the job (its own process group only). After an hour it is a failed attempt; after a cutoff the mode ends: N2 is
recorded ABANDONED, the other modes exit 1. V95's longest took 14 minutes, its non-thinking 9B stages up to 7. The dev look has no limit (OP15).
A FAIL line for PINS.txt stops the job before its next stage and before the look; it goes on after a new PASS line.

Dev look: only on LOOK_AUTHORIZED, with `REPO=$MAIN DEV_SNAPSHOT_EVAL <snapshot> <gpu> <run>`, logged as
`V96-DEV-LOOK-START cand=N2 run=<run> prelook_sha256=<sha>` and `V96-DEV-LOOK-END cand=N2 run=<run> rc=<n>
aggregate_sha256=<sha>` (caller tools/v96/chain_v96_eval.sh). A START without an END, or an aggregate that exists
before the START, stops the job: never a second look. N2 takes no look after CUTOFF_N2.
Exit: 0 decided (or comparators done), 1 failed, 2 refused, 3 candidate ABANDONED without scoring, 4 STOP file.

## 7. Training chains: tools/v96/make_chain_n2.sh, make_chain_n3.sh (tests/test_v96_train_chains.py)

Both are wrappers of make_chain_v96.sh. It needs a clean ND and reads only stage-1 pins, as committed at HEAD.

Pins N2_TRAIN_CHAIN / N3_TRAIN_CHAIN are the **generated** scripts; N2_TRAIN_LOG / N3_TRAIN_LOG the logs of section 2.

- `bash tools/v96/make_chain_n2.sh` (run in ND after V96A_VERIFIED.json): writes the folder of section 2. Exit 0; 2
  refused (no or failing marker, manifest or data mismatch, uncommitted code, recipe blob differs from RECIPE_*, folder
  exists).
- Each generated script holds exactly one line each: `D=$W/sft/v96a/full.jsonl` (path written out), `D_SHA=<64 hex>`
  (= the manifest's verify["frozen_full.jsonl_sha256"]) and `D_ROWS=<n>`, and logs `<time> v96a data ok: <rows> rows,
  sha256 <sha>` after hashing the file. The gate's chain check reads both.
- Recipes are N2_RECIPE and N3_RECIPE. sft_stage arguments: `Qwen/Qwen3.5-9B 1,2,7 2 1e-5 zero3 500 Qwen/Qwen3.5-9B 2 180`
  with TRAINABLE=mlp_gate_up; `Qwen/Qwen3.5-0.8B <gpu> 2 2e-5 zero2 1000 Qwen/Qwen3.5-0.8B 3 40` with TRAINABLE=all.
  SEED = DATA_SEED.
- Arm: `nohup setsid bash $C/chain_n2/chain_n2.sh > $L/chain_n2.outer.log 2>&1 < /dev/null &` (same for n3).
- Refuses to start a stage if: the marker is missing, its verdict is not PASS or minimum_wave_ok is not true;
  verified_at is past the candidate's freeze cutoff; WAVE_CANCELLED exists; it is past Thu 24 08:00; the data hash
  differs; less than 300 GB is free; the run's ckpt folder exists without its own state; N3: X PASSED, or the MoE
  training lock is held for GPU 0.
- Markers in state/: `<run>.started`, `.exported`, `.failed`, `<run>_resumed`, `N2_TRAIN_ENDED`, `N3_TRAIN_ENDED`, `STOP`;
  for the chain's own use `<run>.stage`, `.ended`, `.failed1`, `gpu0_open_since`, `driver.lock`. After exit 2 or 4 there is
  no `*_TRAIN_ENDED`.
- Exit: 0 all launched stages exported, 1 a stage failed twice, 2 refused, 3 abandoned (X, wave, cutoff), 4 STOP.
- **A hung training is not ended by the chain**, and N2's keeps GPUs 1, 2 and 7 and so keeps N3 off them. The coordinator
  checks every hour, and 15 minutes after each launch, that `$L/sft_<run>.log` of every running stage still grows
  (`stat -c '%y %n' $L/sft_*v96a*.log`). If it has not grown for 30 minutes, look at the log's end and nvidia-smi. Only the
  coordinator ends a stage, and only the processes that carry its id in V96_STAGE (first word of `state/<run>.stage`);
  the chain then resumes it once. In an agent outage nobody checks.
- After every arming (all three kinds of chain) check that the log has a new start line. A driver killed with SIGKILL while
  it waits frees its lock at once (within a minute if it was testing GPUs); a running scoring stage keeps its mode's lock.

## 8. Packaging: tools/v96/package_n2.sh, package_n3.sh and tools/v96/pkg/ (tests/test_v96_package_chains.py)

Deployed by `bash tools/v96/make_package_chain.sh n2|n3` (run in ND, clean commit), which prints the pin lines.
Pins N2_PACKAGE_CHAIN / N3_PACKAGE_CHAIN and their logs. The sha256 of every helper is written inside the chain. Adapt
the fixed x_after_decide.sh (after its re-review), scratch/rc6_t3 (N3), scratch/rc4_t2, rc4_t2_final and rc5 (N2).

`DEV_EXAMPLES_OK=1 nohup setsid bash $C/package_n2/package_n2.sh > $L/package_n2.outer.log 2>&1 < /dev/null &`

| Step | N3 | N2 |
|---|---|---|
| 0_wait | final.json `.status`: ADOPTED goes on; NOT_ADOPTED / ABANDONED (or a deciding prelook) = SKIPPED | same |
| 1_preflight | code, pins, helpers, disk, private repo exists, head files listed | same |
| 2_trim | ASCII trim on sft/v96a/full.jsonl; ood_v3 is added to rc6's `--msv-exclude` list | none |
| 3_build | package.submission, P recount, card from full.meta.jsonl and ND's ledger and inventory | same, no trim |
| 4_gpu | vLLM 0.32.0 dry run (MAIN's compat-vllm032), identity against the untrimmed soup, large images | dry run (default and 0.85 memory), large images |
| 5_dev_examples | the packaged-prompt examples (needs DEV_EXAMPLES_OK=1, OP11) | same |
| 6_checks | validate_submission --final, 0 errors; then read-only | same |
| 7_freeze | the export's weights are the ones in prelook.json's `.weights`; freeze record under $W/release/.freeze.lock | same |
| 8_upload | tools/v96/pkg/hub.py (in place of package.hub_upload) to jvv7/mithrl-mmbu-track3 | jvv7/mithrl-mmbu-track2 |
| 9_verify | remote file list and hashes = the freeze; repo still private | same |

- Code runs from ND at a clean newdata-v96 commit, written as CODE_COMMIT in the deployed chain.
- Freeze: re-list FREEZE_FINAL_*.json just before the O_EXCL write; carry the other track's entry over from the newest;
  0444; state that designation is the user's.
- Upload: pins, helpers and package hashes are checked again first. It stops if the repo is missing or public, or if the
  head holds a file the package lacks. It never creates, publishes or deletes anything. Hub calls have time limits.
- `chain_state/` holds one marker per step and DONE, SKIPPED, STOPPED or FAILED. SKIPPED only for a real decision.
  Exit: 0 done or skipped, 1 failed, 2 stopped, 4 STOP file, 5 STOP_BEFORE=<step>. RESUME=1 re-arms a failed step once.

## 9. Reading, TEST mode, pins

**Who may read what.**

| Data | Reader | When |
|---|---|---|
| N predictions and verdicts | scoring job: completeness; gate `format`: parse, truncation, grader strings | any time |
| Any accuracy or difference of an N model | gate, `decide` only | at the decision |
| N's dev aggregate; F1's and rc5's | gate, final phase only | after the look |
| logs/eval_dev_*, the quarantined dev data | nobody here; the compliance scan refuses the quarantine folder's name in our files | never |
| X's records | `.status` only | any time |
| prelook.json / final.json | chains: `.status` only. People: the whole file | once the decision has ended |

Logs, ABORT messages and tests never print an accuracy. An agent that debugs a failed stage never opens the dev files.

**TEST mode**, the same for all: `V96_TEST=1 V96_TEST_ROOT=<folder under /home/prachh/work/tmp/>` moves W, L, C, P, E and
the pins to that root, replaces nvidia-smi, sleep, the clock (V96_TEST_NOW), training, vLLM, judge and Hub by stubs, and
puts `"test": true` in every record. Refused if the root lies elsewhere or any resolved output path leaves it; without
V96_TEST=1 any V96_TEST_* variable is refused, and so is a record with `"test": true`. Tests take about a minute, use fake
data only, and cover: X PASSED mid-run, every cutoff, a second failure, ABSENT and a filled probe, 4 and 7 runs.

One layout for all: W = the root itself, MAIN = `main/`, ND = `nd/` (pins `nd/tools/v96/PINS.txt`; make_chain_v96.sh uses
its own checkout), stub commands `bin/`, Hub cache `hub/`. **The clock differs:** V96_TEST_NOW is a time string for the gate,
the scoring job (unless the file `NOW` exists in the root) and packaging, but the path of a file with epoch seconds for the
training chains, whose sleep stub advances it. The training generator also needs V96_TEST_RECIPE_BASE.

**Pins.** Only the coordinator edits PINS.txt, stage-2 block only. The KINDS entries
of all keys below are in pins.py. Order and commands: tools/v96/STAGE2_FILL.md.

| Stage-2 pin | Filled from | Known |
|---|---|---|
| N_GATE, N_GATE_TESTS, EVAL_JOB, EVAL_JOB_LOG, *_TRAIN_LOG, *_PACKAGE_LOG | sections 5-8; EVAL_JOB = the deployed copy | before the freeze |
| N2_PACKAGE_CHAIN, N3_PACKAGE_CHAIN | deployed copies (hold CODE_COMMIT) | after the round commit is merged |
| N2_TRAIN_CHAIN, N3_TRAIN_CHAIN | generated scripts (hold D_SHA, D_ROWS) | after the freeze |
| V96A_FREEZE_MANIFEST, V96A_ROWS, READY_LIST, MIXTURE_POST, NEW7_P1/P2, XCHECK_EXT7, PROXY96_IDS1/2_SHA256, M1_VALIDITY_V96A | the round | after the freeze |
| OOD_V3 | file or ABSENT, filled once with its own check | before the first N export is scored |

Seven more stage-2 keys (in PINS.txt as TO_FILL since e96a16b): PINS_PY and V95_GATE_LIB (blob); V96A_VERIFIED and XCHECK_DETAIL_V96A (file); and, with
V95's values (tools/v95/PINS.txt), NONTHINK_TEMPLATE and DEV_SNAPSHOT_EVAL (file) and JUDGE_SNAPSHOT (path).

## 10. Open points (for the coordinator; the default in brackets is what the builders use until ruled)

- **OP1 Sub-soup if seed 42, 2, 3 or 4 has no export.** §5.2 says seeds 42/2/3/4; PINS.txt's comment says "the first four of
  these runs in the seed order 42, 2, 3, 4 that exported". [The next exported seed fills the place.]
- **OP2 Verified marker.** The freeze writes V96A_TRAIN_GO before the independent verification, but NA-14 and §4.2 need
  it verified. [V96A_VERIFIED.json and V96_PINS_CHECKED.txt, written by the coordinator.]
- **OP3 Per-item cross-check.** The xcheck JSON gives counts per dataset, no item ids; V95's code (option_s_gate
  xc_file_exclusion) then drops every item of a hit dataset. PROXY96 is per item. [XCHECK_DETAIL_V96A is proxy96_detail.py's own output, run
  with `--also` on the Pass-1 files of msv_id, ext5 and ext6 and the Pass-2 file of msv_id; a file it does not hold falls
  back to V95's rule. The cross-check does not cover ext7 and ood_v3: they keep every item. M1's verify.json has ids.]
- **OP4 OOD_V3 is one pin.** [Pass-1 file only.] **OP5 F1 on M1.** eval_moe may hold it, but is closed to us. [A new run.]
- **OP6 rc5 on ext7 and ood_v3 for NB5.** §5.1 lists rc5 on NB5; §5.2 says "the comparator's own count". [Both F1's and rc5's
  counts must hold; for N2 they are the same run.]
- **OP7 X without a record after Wed 23 18:00.** The pin says X is then no longer due; §5.1 forbids deciding N3 before the
  record. The helper keeps GPU 0 closed until a record exists. [Closed; the coordinator may rule otherwise.]
- **OP8 End of N3's decision.** The rules give decision moments, not a deadline for the final. [`plan` freezes the runs at
  the moment; scoring may end later, bounded by the upload cutoff.]
- **OP9 The 8.8 h launch rule and the 2 h wait for the comparators** are this file's choices for GPUs 0, 1, 2 and 7; the
  addendum states 8.8 h only for GPUs 3-6. It can only reduce the number of N3 runs. [Kept, as built. NOT RULED: the
  coordinator rules before make_chain_n3.sh runs, because the generated chain holds the rule and is pinned. Without it
  only Thu 24 08:00 would limit a launch.] **OP10 Is a resume a "training stage start" for Thu 24 08:00?** [Yes: strict.]
- **OP11 Dev examples in packaging** are a dev access outside the one look (rc6 did it). [The chain stops at step 5 without
  DEV_EXAMPLES_OK=1; the coordinator decides at arming.]
- **OP12 Package names** rc7_* are proposals. **OP13 Fillers without locks** on GPUs 0, 1, 2 and 7 must end, or be ended
  by whoever started them, before the freeze.
- **OP14 Main checkout.** MAIN must stay on registry-v1 with a clean eval/ = EVAL_TREE from the look's START to its END.
- **OP15 A hung dev look** is not ended: a look is never repeated, so ending it can only free the GPU. [The job waits; the
  coordinator ends it by hand. The look is then lost: the job exits 1, and N2 is ABANDONED once CUTOFF_N2 has passed.]
- **OP16 Images that other datasets use for evaluation (NU16 (a); AMENDMENTS.md A9).** form_numbers.md, the model card and
  TRAINING_DATA.md carry the same approved sentence on ISIC 2016, ISIC 2017 and Cholec80. It takes the place of the earlier sentence
  on ISIC 2016 only (353 and 339 ids in the releases, 305 and 292 left out).
