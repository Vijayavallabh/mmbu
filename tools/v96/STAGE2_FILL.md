# Filling the stage-2 pins of v9.6a

Who: the coordinator, in ND, stage-2 block of tools/v96/PINS.txt only. Rules: addendum §5.6, NA-15; tools/v96/INTERFACES.md.
A filled pin never changes. Each value goes in once, as one whole line. `sha256  /absolute/path` has two spaces.
Nothing here has been run on the real round. The generators and the jq commands ran only on fake data (tests/test_v96_end_to_end.py).

**Start a new shell for this file.** Here `$W` is the data folder /home/prachh/work/mmbu. In RUNBOOK96.md and its shell setup
`$W` is the round checkout and the data folder is `$D`. A command of one text in a shell set up for the other uses wrong paths.

    W=/home/prachh/work/mmbu; L=$W/logs; P=$W/scratch/v96_prep; C=$W/scratch/coordinator; MAIN=/home/prachh/v/mmbu
    ND=$MAIN/.claude/worktrees/newdata-v96; export TMPDIR=/home/prachh/work/tmp; cd $ND
    pinf() { printf '%s=%s  %s\n' "$1" "$(sha256sum "$2" | cut -d' ' -f1)" "$2"; }            # a file pin
    pinb() { printf '%s=%s  %s\n' "$1" "$(git rev-parse "HEAD:$2")" "$2"; }                    # a blob pin

## 0. Before the freeze

**All of this section is done (2026-12-22): step 1 in 7fa9f0b, step 2 in e96a16b, the five values of step 3 in the commit that adds this
line. Sections 2 and 3 are done by one script: `bash $P/n2_start/fill_stage2.sh check`, then `... run` (it arms nothing).**

1. Merge v96-stage2 into newdata-v96. From here on n_gate.py, pins.py, chain_v96_eval.sh, pkg/ and package_n*.sh stay as they
   are: the pins below hold their hashes. (Changed once more on 2026-12-22, before any of these pins was filled: n_gate.py and its
   tests, for AMENDMENTS.md A6. And once after they were filled, before any N2 result: N_GATE, N_GATE_TESTS and the two packaging
   chain pins were filled a second time for A9, which names the old and the new values.)
2. Add seven keys, each `=TO_FILL`, to the stage-2 block (pins.py knows them only after step 1): `PINS_PY`, `V95_GATE_LIB`,
   `JUDGE_SNAPSHOT`, `NONTHINK_TEMPLATE`, `DEV_SNAPSHOT_EVAL`, `V96A_VERIFIED`, `XCHECK_DETAIL_V96A`. Commit.
   `uv run --no-sync python tools/v96/pins.py check-pins --stage 1` must still pass.
3. Filled before the freeze, each compared with its source:

| # | Key | Value |
|---|---|---|
| 1 | V95_GATE_LIB | `pinb V95_GATE_LIB tools/v95/v95_gate.py` (2d4009d826a51c1a18a17d4a83dbeaf43a3b6df0 on 2026-12-22) |
| 2 | NONTHINK_TEMPLATE | `273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80  /home/prachh/work/mmbu/ckpt/sft_t2_9b_v94_mlp/export/chat_template.jinja` (V95's value) |
| 3 | DEV_SNAPSHOT_EVAL | `32f9d4c3b99c9ff40e70da8db01edafb54291ea80efaa7eb34a0ba3ae1a6e321  /home/prachh/work/mmbu/scratch/coordinator/dev_snapshot_eval.sh` (V95's value) |
| 4 | JUDGE_SNAPSHOT | `/home/prachh/work/cache/huggingface/hub/models--Qwen--Qwen3.5-35B-A3B-FP8/snapshots/9d1823d2dee688a6b25e77009dc727688c44936e` (V95's value) |
| 5 | EVAL_JOB_LOG | `/home/prachh/work/mmbu/logs/chain_v96_eval.log` |

## 1. After the freeze: the records that the pins name

**The round agent has done items 1 and 2 already (RUNBOOK96.md, step 7b). Do not run their commands again:** a second M1 verify
rewrites the build's verify.json. Run only the check, step 7b (3), in a shell set up for the runbook. The commands stay here as
the record of how the files are made. If a file is missing or the check fails, stop: do not repair it from here.

1. The final proxy and cross-check detail. Without `--also` it covers only the proxy, and every item of a hit dataset would
   leave MSV-ID, ext5 and ext6. `--also` takes only files that v9/msv_xcheck_new_v9_ext7.json covers:

       item() { grep "^$1=" tools/v96/PINS.txt | sed 's/.*  //'; }
       uv run --no-sync python -I -B $P/bin/proxy96_detail.py --repo $ND --manifest $W/sft/v96a/FREEZE_MANIFEST.json \
         --out $P/round/proxy96.json --also $(item MSVID_P1) $(item NEW5_P1) $(item NEW6_P1)   # not MSVID_P2: AMENDMENTS.md A7
       for n in 1 2; do jq -r ".proxy96.ids$n[]" $P/round/proxy96.json > $P/round/proxy96_ids$n.txt; done
       sha256sum $P/round/proxy96_ids?.txt        # must equal the two hashes that proxy96.json holds

2. M1 against the frozen data (RUNBOOK96 step 5c, last bullet of M1): `build_counting verify --frozen $W/sft/v96a`, then
   `cp $W/scratch/m1_counting_v1/build/verify.json $P/round/m1_verify_v96a.json`. The build's own file is rewritten by the
   next run, so never pin it. `unreadable` and `reference_hits` must be 0, and `training_indexes` must name `v94_training`
   and `frozen_v96a`.
3. The independent verification passes. Write `$P/round/V96A_VERIFIED.json` (fields: INTERFACES.md section 2; `d_sha` =
   the manifest's `verify["frozen_full.jsonl_sha256"]`; `ready_ids` = `$P/round/ready_ids.txt`). It must be right the first
   time: the hard freeze is judged on its `verified_at`, and the training chains start on it.
4. Merge the round branch, with the regenerated docs/training_data_inventory.*, into newdata-v96. ND must be clean.

## 2. Generate and deploy (each prints its own pin lines)

All four chains, even if N3 is already abandoned: `check-pins --for N2` covers every stage-2 pin. No tool replaces an
existing folder.

    bash tools/v96/make_chain_n2.sh        # N2_TRAIN_CHAIN, N2_TRAIN_LOG   (lines "pin: ...": drop "pin: ")
    bash tools/v96/make_chain_n3.sh        # N3_TRAIN_CHAIN, N3_TRAIN_LOG
    bash tools/v96/make_package_chain.sh n2    # N2_PACKAGE_CHAIN, N2_PACKAGE_LOG
    bash tools/v96/make_package_chain.sh n3    # N3_PACKAGE_CHAIN, N3_PACKAGE_LOG
    cp tools/v96/chain_v96_eval.sh $C/jobs/chain_v96_eval.sh && chmod 0500 $C/jobs/chain_v96_eval.sh

The training chains read no stage-2 pin, so they may be armed (their last printed line) before section 3 ends. Commits that
change only tools/ or PINS.txt do not disturb a deployed packaging chain.

## 3. Fill in this order, in one commit

| # | Key | Value |
|---|---|---|
| 6 | V96A_FREEZE_MANIFEST | `pinf V96A_FREEZE_MANIFEST $W/sft/v96a/FREEZE_MANIFEST.json` |
| 7 | V96A_ROWS | `jq .rows $W/sft/v96a/FREEZE_MANIFEST.json` |
| 8 | V96A_VERIFIED | `pinf V96A_VERIFIED $P/round/V96A_VERIFIED.json` |
| 9 | READY_LIST | `pinf READY_LIST $P/round/ready_ids.txt` (after any entry drop) |
| 10 | MIXTURE_POST | `pinf MIXTURE_POST $W/v9/mixture_v9.yaml` |
| 11, 12 | NEW7_P1, NEW7_P2 | `pinf NEW7_P1 $W/msv/new_v9_ext7/items_f2.jsonl`; `pinf NEW7_P2 $W/msv/new_v9_ext7/metadata_items_f2.jsonl` |
| 13 | XCHECK_EXT7 | `pinf XCHECK_EXT7 $W/v9/msv_xcheck_new_v9_ext7.json` |
| 14 | XCHECK_DETAIL_V96A | `pinf XCHECK_DETAIL_V96A $P/round/proxy96.json` |
| 15, 16 | PROXY96_IDS1_SHA256, PROXY96_IDS2_SHA256 | the two sha256 of section 1.1, no path |
| 17 | M1_VALIDITY_V96A | `pinf M1_VALIDITY_V96A $P/round/m1_verify_v96a.json` |
| 18-21 | N2_TRAIN_CHAIN, N2_TRAIN_LOG, N3_TRAIN_CHAIN, N3_TRAIN_LOG | printed in section 2 |
| 22-25 | N2_PACKAGE_CHAIN, N2_PACKAGE_LOG, N3_PACKAGE_CHAIN, N3_PACKAGE_LOG | printed in section 2 |
| 26 | EVAL_JOB | `pinf EVAL_JOB $C/jobs/chain_v96_eval.sh` |
| 27 | PINS_PY | `pinb PINS_PY tools/v96/pins.py` |
| 28 | N_GATE | `pinf N_GATE $ND/tools/v96/n_gate.py` |
| 29 | N_GATE_TESTS | `pinf N_GATE_TESTS $ND/tests/test_v96_gate.py` |
| - | OOD_V3 | stays TO_FILL (section 5) |

## 4. Check, then let the comparators start

1. The independent checker compares every value with its source, then hashes all of them. (`pins.py check-pins --stage 2`
   stops at OOD_V3=TO_FILL before it hashes a file, so call its check with that one key open.)

       uv run --no-sync python -c 'import sys; sys.path.insert(0, "tools/v96"); import pins
       print(pins.check(2, may_be_open=("OOD_V3",))[1] or "PINS OK")'

2. PASS line, bound to the committed bytes: `echo "$(sha256sum tools/v96/PINS.txt | cut -d' ' -f1)  PASS  <report path>" >>
   $P/round/V96_PINS_CHECKED.txt`. **Every later change of PINS.txt needs a new check and a new line.**
3. The gate needs that line, so it comes second: `uv run --no-sync python tools/v96/n_gate.py check-pins --for comparators
   --loaders`. If it refuses, append the same sha with `FAIL` (the last line counts) and do not arm the scoring job.
4. Only now arm `chain_v96_eval.sh comparators` (INTERFACES.md section 6).

## 5. Last: OOD_V3, once, before any N export is scored

- No GIED stamp: `OOD_V3=ABSENT`.
- Stamped, built and checked: `pinf OOD_V3 $W/msv/ood_v3/items_f2.jsonl` (Pass 1 only; the raw items.jsonl lies next to it).

Commit, check and add a new PASS line as in section 4. Then `pins.py check-pins --stage 2` and `n_gate.py check-pins --for N2`
and `--for N3` must pass. The n2 and n3 modes and the packaging chains wait for or need this.
MAIN must be on registry-v1 with a clean eval/ for every one of these checks.
