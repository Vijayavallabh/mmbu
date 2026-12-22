# Packaging X2, if it passes

X2 has X's shape, so its package has X's file names, tensor shapes, counts and dry-run setup. The package must exist **before**
the gate's prelook: X7's dry runs load it, and `X2_PACKAGE_DIR` pins it. Build it once the average is verified (CPU only).
The scored model is `ckpt/sft_t3_q36moe72_v94_heal_x2/export`: the average, under the training's name. The snapshots are never packaged.

## Order

1. Average verified (the chain's DONE): `x2_gate.py digest <export>`, fill the pins, `score_x2.sh sets`.
2. At the same time, on the CPU: trim, build, validate, texts. Then pin `X2_PACKAGE_DIR`.
3. `score_x2.sh dryrun`, then `score_x2.sh decide`.
4. PASSED: dev-examples texts, checks, freeze, private upload, verification, all by **Sun Dec 27 12:00**.
   NOT_PASSED or ABANDONED: nothing is uploaded; X stays as it is in the private repository.

## Reused

| Part | Use | Change |
|---|---|---|
| `scratch/xp_t3/xp_t3.sh`, `xp_t3_all.sh`, `trim_xp.sh` | trim, build, validate | copies with X2's run, `eval_x2`, the new names and code commit; the averaging setting |
| `weights_check_xp.py`, `token_set_diff.py`, `pkg_diff_v93s.py` | package equals export; vocabulary | paths |
| `xp_t3_checks.sh` | package checks | paths |
| `chain/x_after_decide.sh`, steps 1-9 | from the decision to the verified upload | reads `eval_x2/gate/X2/final.json` (PASSED) |
| `make_freeze_x.py`, `hf_upload_x.py`, `hf_verify_x.py` | freeze, upload, verification | see "Freeze and upload" |
| `dev_rule_check_xp.py`, `dev_md_check_xp.py`, `reply_scan_xp.py`, `test_fixtures.py`, `derive_test_copy.py` | text checks, chain test mode | paths and names |
| `tools/moe/xp_package_draft.py` | planned census, render and check functions, before the export exists | run name, seed, averaging, wording |

`exception_check.py` is **not** reused: X2 has no exception. Its truncation bar (at most X's 1) was fixed before its results.

Copies go to `scratch/xp_t3/x2/packaging/`. `chain/` and `chain_exc/` stay untouched, as X's records.

## What must change

1. **The package code, on its own branch from 92072ab, with tests.** For an average, `package/model_card.py` `_stage_soup` writes "the uniform
   average of N such healing runs, which share the kept experts of step 2 and differ only in seed and data order". For X2 that is
   **false**: it averages X with six snapshots of one further training that started from X. Needed: a third case with the text of item 2,
   chosen by an explicit option and checked against soup_report.json (seven parts, X first). X's texts must stay byte-identical (test).
   `soup_checks` compares each part with the pruned model; X and the snapshots should pass it, but nobody has run it on them yet.
   The files whose hashes the MoE gate pins (soup, export, safetensors_io, dry_run, validate_submission, param_count) do not change.
2. **The training-data text names the averaging, and no teacher.** The model card and MMBU_EVAL.md say in substance: "The previous
   candidate (X) was trained for one more epoch on the same v9.4 training rows, at a constant learning rate of 4.33e-6 after a 3% warm-up,
   seed 43, 6,750 steps on three GPUs, with the same trainable parameters. The released weights are the uniform average of X and six
   snapshots of that training, taken every 1,125 steps (weight 1/7 each). No snapshot was scored or chosen." No teacher, no distillation, no
   new data and no outside text: do not reuse a sentence that mentions a teacher. Take the values from the committed recipe line and the
   gate's record (`run` in prelook.json), not from memory. If the training was resumed after a crash, the record says so; the texts too.
3. **Do not claim a router auxiliary loss.** The recipe study found that the flag had no effect in X's training
   (`scratch/xp_t3/x2/recipe/recipe.md`, section 3). Check X's texts for the same claim.
4. **Names**: a new release folder, for example `release/xp2_t3_q36moe72_avg_ascii`, never X's folder. The seed, steps, GPU count
   and training time come from X2's log. The averaging needs no GPU and adds no training time.
5. **Model-choice text**: X2 replaced X after its own-set bars and one dev look. X's waived format rule stays disclosed for X, as
   section 4 of the addendum requires; X2 used no waiver.

## Freeze and upload

- The new freeze names X (its folder, file hashes and private commit) as the previous Track-3 package. Not rc6: that is X's fallback.
- X must be uploaded and verified first. The upload's `parent_commit` is X's verified commit; if the head is another one, stop.
- X2's file names equal X's, so one commit replaces the weights at the repository's head and all texts, with no deletion. If the
  file lists differ, stop: a leftover shard would break the package.
- Verify every remote file against the freeze, by LFS sha256 for the weights. X's hashes must not remain at the head.
- X and rc6 stay in the repository's history. With X2 the private storage is about 83 GB [estimate]; check the account's limit first.
- The upload is outward-facing: it needs the user's approval for X2. Making the repository public stays the user's action.

## Needs a decision

- The dev-examples step reads X2's dev replies; as for X, it runs only after PASSED and with the coordinator's written go-ahead.
- Time: X2 passes at the latest on Sunday morning. Trim, build and texts before the decision leave only steps 4-9 of the chain.
