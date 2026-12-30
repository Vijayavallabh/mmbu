# Session Handoff

## CURRENT STATE (2026-12-30 08:12 CET): BOTH FINAL MODELS ARE PUBLIC, THE USER SENDS THE NEW FORMS ONCE BY THU DEC 31, 12:00

- **Final models and commits:** Track 3 r31_t3_k12, jvv7/mithrl-mmbu-track3 at 961e2d5304ff71a8b8525b0fec52bb86f94cc6f4; Track 2 r31_t2_k10m, jvv7/mithrl-mmbu-track2 at f8474fbe24a2c39ee6437239765b077a34b0151d. Both repositories are public and hold two commits: that of 08:11 and, on top, the rewritten model cards of 09:31 (same model files). Records: release/FREEZE_FINAL_20261230c_*.json, UPLOAD_20261230c_*.json. Any further change of a file gives a new commit number, which the forms would then have to name.
- **Public cards were rewritten at the user's word (08:46) and are short on purpose** (scratch/round31/cards_plain: readme2.py, data2.py, make2.py, check2.py) (docs/compliance.md, section 10; challenge rule 14): nothing on dev results, on how the models were chosen, or on our own rules. The user keeps the promise in the cards to publish the complete ones after the results (09:44). Drafts in the new style, both known faults repaired: scratch/round31/cards_complete/<model>/README.md with SOURCES.md. **Before they are published:** the user's yes, and by name for two paragraphs that are approved for the forms only (numbers about the hidden test set; the organizers' advice of December 3); one more independent check, because the last repairs added sentences that nobody else has read.
- **Older versions:** kept in release/HISTORY_20261230 (texts, lists of files) and in the older release folders (weights). Hugging Face still opens an old version for anybody who has its exact commit number.
- **Forms:** docs/forms_to_send_2026-12-30.md, approved by the user on December 30 at 11:51 (shorter texts, one per track for question 16; built by scratch/round31/forms_plain/make_form.py from texts3.py). The user tests the length of Track 3's question 16 (14,291 characters) in the form, then sends each form once by Thu Dec 31, 12:00, and says so in the chat. docs/final_form_2026-12-30.md is the detailed record only (its texts are replaced).
- **Training data:** two private dataset repositories, jvv7/mithrl-mmbu-track3-data and jvv7/mithrl-mmbu-track2-data.
- **No training, gate or dev look is left.** Work folder /home/prachh/work/mmbu/scratch/round31, NOTES.md first.
- **For the user after sending:** a new Hugging Face token (the old one was printed into local transcripts), PRO before jvv7/mmbu-user is made private, a restart of the server only after the deadline (Fri Jan 1, 08:59:59 CET).

## OLDER STATE (2026-12-29 16:27 CET): TODAY'S MODELS ARE UPLOADED, THE USER SENDS THE FORMS BY 20:00; BETTER MODELS MAY FOLLOW UNTIL WED DEC 30, 22:00

- **Uploaded (private until the user makes them public today):** Track 3 r31_t3_k8, commit 88cd32ca4c53c59b44268cb47bf8818bad1ecfd1; Track 2 r31_t2_m80, commit 4e94529f231849ad4181f63462cb08525a4a0175. Form texts approved: docs/final_form_2026-12-29.md.
- **Rules:** docs/addendum_round_until_dec31_2026-12-26.md to its end (changes 1 to 17). Work folder /home/prachh/work/mmbu/scratch/round31, NOTES.md first (last lines: what runs).
- **Running:** changes 15 (Track 2, attempts A and B) and 16, 17 (Track 3, candidates r31_t3_k12 and r31_t3_k13). Chains: run/chain16.sh, chain17.sh, chain15b.sh, evening17.sh, evening15.sh, day_a.sh B; logs with the same names in .txt.
- **Never without the user:** uploads, making repos public, forms, ledger stamps. No look before the user has said that both forms are sent (run/FORMS_SENT).
- **Second candidate r31_t3_k13:** one training from the uploaded model on data/r18 (change 17 as amended at 16:39), running since 16:50.
- **Next:** stop check of k13a (about 18:50), gates and own tests of both candidates, choice, looks (last start Wed 07:00), upload of a better model only with the user's yes (by Wed 22:00), then new forms for the user (by Thu Dec 31, 12:00). Afterwards the user replaces the Hugging Face token and may restart the server.

## OLDER STATE (2026-12-26 17:55 CET): A NEW ROUND UNTIL DEC 31 RUNS; THE UPLOADED MODELS STAY THE SUBMISSION UNTIL SOMETHING BETTER HAS PASSED EVERYTHING

- **Rules, approved by the user:** docs/addendum_round_until_dec31_2026-12-26.md with change 1 (second and last trial per track, 17:26) and change 2 (near miss, 17:44). Dates in its section 5: Tue Dec 29, 20:00 repos public and both forms sent with
  the present commits (the user) and last training ends; Wed Dec 30, 08:00 last dev look, 16:00 frozen and checked, 22:00 uploaded and reproduced; Thu Dec 31, 12:00 forms changed (the user); organizers' deadline Fri Jan 1, 08:59:59.
- **Idea:** our models lack the class names of new sources. Class lists of about 3,830 public datasets are taught as text; the model writes 'Candidates: a; b; c.' into its think block and then answers.
- **Work folder:** /home/prachh/work/mmbu/scratch/round31, NOTES.md first (what runs, which result files may not be opened before both tracks are decided, all commands). Runs: run/*/log; tests: ev/; tools of the round: gate/, pkg/, look/.
- **New datasets:** 30 ledger entries stamped by the user at 16:20; branch round31-data (worktree scratch/round31/wt); rows sft/r31a, test sets msv/unseen_r31 and msv/new_r31. Twelve Mendeley records wait for a hand download
  (docs/manual_downloads_round31_2026-12-26.md): that host refuses file downloads from this server; never work around it.
- **Form:** docs/final_form_for_approval_2026-12-26.md is approved for the two commits below. The code link stays empty. If a better model is uploaded, the forms are changed by the user on Dec 31.
- **Never without the user:** making repos public, sending forms, ledger stamps, more than two dev looks per track.

## STATE BEFORE THIS ROUND (2026-12-26 04:50 CET): BOTH FINAL MODELS ARE UPLOADED PRIVATELY

- **Track 3:** jvv7/mithrl-mmbu-track3, commit 3cc986b9291ee7ca657cf4b36211f5e248a8c246 = X3 with the smaller vocabulary (2,640,758,128 active, 11,197,138,288 stored parameters). Weights: package release/x3v67_t3_q36moe72_k4_v96a_v67, freeze
  release/FREEZE_FINAL_20261226_x3v67.json, first uploaded as 63bda4b8; the texts of the head: release/text_pass_20261226.
- **Track 2:** jvv7/mithrl-mmbu-track2, commit 59907b20b5cef7f8a89bad70d45c40e50aa26edb = f10cb, the plain average of three further trainings of the 9B (9,409,813,744 parameters). Package release/l24_t2_9b_f10cb, freeze
  release/FREEZE_FINAL_20261226_t2_f10cb.json.
- **How it came to this:** progress.md, entries from 2026-12-24 20:23 on (round lift24). No dev look is left for either track; no further training is planned.
- **Form:** docs/final_form_for_approval_2026-12-26.md holds both forms with both commits, texts A, B and C and the user's list of steps. Built by /home/prachh/work/tmp/form1_make.py from form1_texts.py, checked by
  form1_check.py and form5_check.py (copies in /home/prachh/work/mmbu/scratch/lift24/form). Approved by the user on 2026-12-26 at 05:35.
- **Dates (CET):** no message to the organizers (user, Dec 26 05:29); everything final Mon Dec 28 12:00 (no upload after that); repos public Tue Dec 29 (the user; limit Wed Dec 30 08:59); forms Wed Dec 30 (the user; limit Fri Jan 1 08:59). After that the user
  replaces the Hugging Face token (it was printed into local transcripts).
- **Next step for a new session:** answer the user's points on the form; Mon Dec 28: ./init.sh, compare both heads with the freezes once more; Tue Dec 29 after the repos are public: download both without a login and compare. Work branches (local
  only): l24-gate, l24-look3, l24-pkg2, l24-pkg3.
- **GPUs (Dec 30, 11:18):** the user ended the loan of GPUs 3 to 6 and does not want their qwen3-235b server started again. Placeholder and watcher are stopped, and the user's harvest loop in /home/prachh/chipwork, which starts that server, was stopped with its own command (on again: `tools/harvest.sh start`).
  The user reloaded the NVIDIA driver at 11:37 (580.196.11, 500 W per GPU, automatic updates of the driver on hold). GPUs 0 to 3 and 5 to 7 passed a load test; GPU 4 stays unused until the reboot (a memory repair waits for a reset), GPU 7 should be checked for replacement by Dell. Check program and load test: /home/prachh/work/mmbu/server_check (check.sh, gpu_test.py). On December 30 at 11:57 the user decided to reboot at once. After it: the user sets the power limit (`sudo nvidia-smi -pm 1 && sudo nvidia-smi -pl 500`) and runs check.sh; then the load test of all eight GPUs (gpu_test.py, train venv; GPU 4 for the first time). Nothing of this project was running, no job has to be started again. Nothing for the submission needs a GPU.

Everything below is older.

## Current Objective

- Goal: win MMBU Track 3 (primary, <=4B active) and Track 2 (MMBU_PLAN.md). Deadline 2026-12-31 23:59 PST: the final
  form, one per track; the repos go public at least 48 h before (compliance section 10). The final packages are frozen:
  the v9.4 moonshot won both tracks' pre-registered gates (D2, MMBU_PLAN.md section 13).
  - Its packages were frozen on 2026-12-17 (release/FREEZE_FINAL_20261217.json).
  - On 2026-12-18 they were re-frozen with re-generated model cards (release/FREEZE_FINAL_20261218.json: the rc5
    packages). Only README.md and TRAINING_DATA.md differ.
  - The safe packages of 2026-12-11 (FREEZE_SAFE_20261211.json) stay as fallbacks.
- NOT THE FINAL SUBMISSION. The user wrote on 2026-12-18: 'use the same hf account and you create the repo and I am the
  only person in the team and most importantly this is not our final submission'.
  - The frozen rc5 packages are the current candidates, not the final submission. Better models may replace them
    before Dec 31.
  - Nothing is designated, made public or submitted until the user says so.
  - The team is one person: the user, who is the POC.
- HF repos (created 2026-12-18 by the assistant on the user's account jvv7; PRIVATE). The current rc5 candidates were
  uploaded on 2026-12-18 (user: 'yes, upload them privately'):
  - Track 3: https://huggingface.co/jvv7/mithrl-mmbu-track3, candidate commit 0c2ba535383cb2c4454a285393f0819a7c762128
  - Track 2: https://huggingface.co/jvv7/mithrl-mmbu-track2, candidate commit 1c2a021365f70c36261ef349b574bfc9bf6c4ac2
  - Checks:
    - scratch/rc5/hf_verify.py: each repo holds exactly the frozen files plus .gitattributes; every LFS sha256 and git
      blob matches FREEZE_FINAL_20261218.json; both repos are private.
    - The Track-3 snapshot downloaded at its commit re-hashes to the freeze, and validate --final gives 0 errors.
  - These commits are candidates, not designated. Later models go in as new commits, only with the user's approval
    (package/hub_upload.py keeps repos private).
  - The final SHA is designated at submission time. Making the repos public is the user's action, at least 48 h before
    the deadline (compliance section 10).
- The user delegated decisions on 2026-10-18 ("choose ... so that we can dominate"), within compliance.
- Branch / commit: `registry-v1` (pushed as Vijayavallabh; never on main).

## State on 2026-12-25 03:10 (READ THIS FIRST; it replaces every older section)

W = /home/prachh/work/mmbu, L = W/scratch/lift24.

**Uploaded candidates (private, not designated):** Track 3 = X3 (jvv7/mithrl-mmbu-track3 at 8860c47511535b06cfcb1d179bc0616999a67605; it was f42ed0f5 until
2026-12-25 09:48, when the weights of X2 and of the two 0.8B versions were deleted with the user's approval: the history was rewritten, the files are the same; X2 exists only locally now). Track 2 = rc5 (jvv7/mithrl-mmbu-track2 at 7c56f18f04c947d0d48874e74f9708802791078b). Both were reproduced from fresh downloads.

**Running round "lift24":** rules docs/overhaul_addendum_lift24_2026-12-24.md (PROPOSED: ask the user for the yes; no dev look, no upload before it). Results so far: progress.md, entry of 2026-12-25 02:40.
- Trainings (restartable, go on from the last checkpoint): `cd L/run97; nohup setsid ./run97.sh $PWD/<RUN>.run.env > <RUN>.outer.log 2>&1 < /dev/null &` with RUN = f9_9b_p16 (GPUs 0,1,2,7, ends about 05:55 on Dec 25), x6_moe_p16
  (GPUs 3-6, ends about 06:05). State: L/run97/<RUN>/log. Finished: x5_moe_p16 (export in L/run97/x5_moe_p16/export, sha256 in export.sha256).
- Scoring on our own sets by itself: `L/after_run2.sh RUN NAME "g g g g" > L/logs/after_run_NAME.log` (started for f9, x6). `L/follow_f10b.sh` (log L/logs/follow_f10.log) starts f10_9b_p16 on W/sft/v98c when f9 passes every bar;
  `touch L/run97/f10.NO` forbids it, `touch L/run97/f10.GO` starts it anyway.
- Numbers: `L/own.py TAG NEW REF` (bars of L-3), `L/est.py NAME:P_MILLION ...` (deciding number E), `L/cmp.py`, `L/cmac.py` (unseen proxy per dataset); all run from the repo root with uv.
- Vocabulary trim: `L/vocab/trim67.sh SRC OUT` (CPU, 20 min); tested on x5 (L/trim/x5_v67): same accuracy, P 2,640,758,128.
- Agents (wf_8640b601-958) write the gate scripts (.claude/worktrees/l24-gate) and the packaging (l24-pkg3 with L/pkg3, l24-pkg2 with L/pkg2), each with an independent check.
- GPUs 3-6 are lent until 2027-01-01 09:00 (L/loan; a watcher restarts the user's server then; after a reboot by hand).

**Next steps:** read the results of x6 and f9; choose one model per track (addendum L-2, L-3); the user's yes; one dev look per track by Sat Dec 26 20:00; package, freeze by Sun Dec 27 08:00; upload by 12:00 with the user's yes
(private storage: about 82.7 of 100 GB used, a new Track 3 model adds about 22 GB: PRO or deleting an old version first). Dec 29 repos public (user), Dec 30 forms (user), after the last upload the user replaces the HF token.

## State on 2026-12-23 11:42 (older)

**Candidates (private, not designated):** Track 3 = X2, the averaged MoE model (jvv7/mithrl-mmbu-track3 at 0bba6d00, package release/xp2_t3_q36moe72_x2_ascii,
freeze release/FREEZE_FINAL_20261223_x2.json); before it X (f4d7caf1) and rc6 (3aa5735a). Track 2 = rc5 (jvv7/mithrl-mmbu-track2 at 7c56f18f). Upload cutoff for
a new Track 3 model Sun Dec 27 12:00, our own for everything Mon Dec 28 12:00 CET; repos public by Dec 29 (user), forms Dec 31 (user). W = /home/prachh/work/mmbu.

**Decided today:** the 27B is NOT ADOPTED (own sets, proxy bar; no dev look; LA-2: no other 27B). GPUs 3-6 and the user's server are back since 08:19. X2 PASSED.

**X3, approved by the user at 11:38:10** (docs/overhaul_addendum_x3_2026-12-23.md: rules, recipe line, approval line): X2 with 4 instead of 8 experts per token and a
factor per layer, trained two more epochs on v9.6a, average of five snapshots; fallback U = its untrained start model; one dev look in all.

| Job | GPUs | Where | When |
|---|---|---|---|
| N2 training (Track 2, chain_n2; power control n2_power2.sh, gives way to X3) | 1, 2, 7 | W/logs/chain_n2.log | ends Wed evening |
| X3 technical test C, then the chain's independent check (wf_095b0006-abd) | 0 | W/scratch/xp_t3/x3/{chain_dev,chain_tests.md} | about 12:30 |
| X3 gate update, packaging for X3 and U (wf_d3de0360-b9e) | - | worktrees x3-gate, x3-pkg; W/scratch/xp_t3/x3/{score,packaging} | afternoon |
| X3 training, RUNNING since 12:18:37 (GPUs lent by the user at 11:44) | 3-6 | W/scratch/xp_t3/x3/chain36 (chain.log, DONE or FAILED), loan36 | about 20:00; after a reboot see progress.md 12:20 |

**What comes next**
- **Launch X3:** chain check PASS, gate pins of the chain filled, `x3_gate.py prelaunch` OK, GO written (RECIPE_COMMIT 7076587708e6..., APPROVED, LATEST_START), then
  `chain_x3.sh start`; it waits for N2's end and the locks. Do not arm N2's scoring before X3 has the GPUs, or it takes GPU 1 first.
- **U's own sets and dry runs** (45 min on GPU 0) can run this afternoon, to end by 15:45.
- **After X3's DONE (about 00:30):** pins, trim and package, own sets, dry runs, one dev look on GPU 0. PASSED = dev examples, freeze, the user's OK, upload.
- **N2:** comparators done (10:45). After X3's training: chain_v96_eval.sh n2 (decision by Fri Dec 25 20:00), then W/scratch/coordinator/package_n2. Its packager reads
  the newest FREEZE_FINAL: Track 2's entry there is still rc5's original folder.
- **Private storage:** 67.5 GB of 100 used. X3 fits, X3 and N2 together do not (PRO or removing old versions; ask the user).
- **Then:** final form texts (Text A for the MoE model, Text C with the waived rule for X, the rule changes for X3, the 27B that was tried), designation by the user.
  After the last upload on Dec 31: remind the user to replace the HF token.

**Power:** three of the server's six power supplies have no input. n2_power2.sh keeps all GPUs together under 4,300 W; the X3 chain has its own copy. After a reboot every
chain, watcher and controller must be started again by hand.

**Rules that bind here:** nobody reads W/logs/dev_scores or W/logs/eval_dev_* before a gate's final record; no other MoE training with more than 200 steps until X3 is
decided; no edits to running scripts, eval/, pinned files or the approval sections; no upload without the user's approval.

## State on 2026-12-22 21:15 (older)

**Candidates (private, not designated):** Track 3 = X, the MoE model (jvv7/mithrl-mmbu-track3 at f4d7caf1, corrected texts); fallback rc6
(earlier commit 3aa5735a). Track 2 = rc5 (jvv7/mithrl-mmbu-track2 at 7c56f18f, corrected texts). Upload cutoff Mon Dec 28 12:00 CET, repos public by
Dec 29 (user), forms Dec 31 (user). W = /home/prachh/work/mmbu.

**Running tonight without an agent**

| Job | GPUs | Log | Ends |
|---|---|---|---|
| 27B-a training (Track 2, chain27) | 0, 3-6 | W/scratch/larger_models/chain27/logs/chain27.log | Wed about 06:20 |
| Hold on GPUs 3-6, then the 27B scoring (LA-2, LA-3) | 3-6 | W/scratch/larger_models/judge27/job.out; result gate/final.txt | Wed late morning |
| X2 scoring (Track 3) after the 27B frees GPU 0 | 0 | W/scratch/xp_t3/x2/score/run.log; records W/eval_x2/gate/ | Wed about 07:30 |
| N2 training (Track 2, chain_n2) | 1, 2, 7 | W/logs/chain_n2.log | Wed about 06:30 |
| Loan watcher: GPUs 3-6 and the user's server back | - | chain27/loan/release_at.log | Thu Dec 24 12:00 at the latest |

**What each result leads to**
- **X2** (docs/overhaul_addendum_larger_2026-12-22.md sections 6 and 9): PASSED = it replaces X: dev examples, final texts (branch x2-pkg), freeze and
  upload scripts (not written yet), private upload with the user's approval by Sun Dec 27 12:00. NOT_PASSED = X stays.
- **27B-a** (docs/overhaul_addendum_t2_27b_2026-12-22.md): ADOPTED = ask the user the two open points of LA-6 and about Hugging Face PRO (storage), fill the
  open values of judge27/chain27b/chain27.env and launch 27B-b on GPUs 0, 3-6 by Wed 17:00 (LA-4; its own gate is not built yet), start the
  27B packaging (plan.md section 5). NOT_ADOPTED = write the reason into judge27/chain27b/RULED_OUT; the watcher then returns GPUs 3-6.
- **N2**: after 27B-b is launched or ruled out, arm W/scratch/coordinator/jobs/chain_v96_eval.sh comparators, then n2 (tools/v96/INTERFACES.md
  section 6; pins checked, AMENDMENTS A1-A9). Decision by Fri Dec 25 20:00; package chain W/scratch/coordinator/package_n2. Never arm the n3 chains.
- **Track 2 winner** if both N2 and a 27B are adopted: LA-5 (gate27.py compare-n2).
- **Then:** new FREEZE_FINAL for the final candidates, final form texts (docs/final_form_draft.md: Text A for the MoE model, Text C with the waived rule, the
  relaxed limits and the stock models' dev scores), ask the user to designate. After the last upload on Dec 31: remind them to replace the HF token.

**Rules that bind here:** nobody reads W/logs/dev_scores or W/logs/eval_dev_* before a gate's final record; no edits to running scripts, eval/, pinned
files or the approval sections while a gate is open; no upload without the user's approval; organizers' answer about the 27B: relayed by the user on
Dec 22 at 22:43 ("ryan is fine"); file Ryan's exact words in docs/office_hours_log.md before a 27B is submitted.

## State on 2026-12-20 17:10 (older): addenda approved; MoE route building (heal 42 training); plan running

- User approved every addendum decision (2026-12-20 09:35 CET; E1-E11 incl. U3). The organizer e-mail was sent by the
  user at 10:16 (docs/organizer_email_2026-12-20_moe.md); awaiting written answers. Shipping rule: an MoE is designated
  only with the organizers' written answers (X_U: Q1, Q2, Q3; X_P: Q1, Q3), filed verbatim in docs/office_hours_log.md
  and tools/moe/RULE_STATUS.txt on moe-route. Relayed 10:13: "You can edit all aspects of the form until the deadline".
- MoE route on branch moe-route (worktree /home/prachh/v/mmbu-moe; never merge into registry-v1 before the V95 decisions:
  the V95 pins cover package/export.py, param_count.py etc.). MoE pins committed (tools/moe/PINS.txt). MS1 PASSED 16:53.
  Heal 42 training on GPUs 3-6 since 16:57 (logs/chain_moe_heal42.log). GPUs 3-6 are held by our reservation
  (gpus36.sh take, 14:36); the release-at watcher returns them at Wed Dec 23 18:00 at the latest; release earlier with
  tools/moe/gpus36.sh release when no MoE GPU job is due within 3 h (E7).
- Scheduled: probe_t2 instances (GPU 0 Sun 18:38-19:35, Mon 04:00-08:00; GPU 2 Mon 04:40-08:15), score_moe.sh e5 (GPU 0,
  before Mon 03:55), E5 decide at Mon 08:30. Next by hand: score_moe.sh runs (X_U) after e5; G1 decision and Track-2
  packaging tonight, then touch chain_v95b/state/T2_PACKAGING_DONE; the G5 chain (seeds 4, 5) and its V95 pins after E5;
  the MoE packaging text (submission.py/model_card.py) before K4 (Tue Dec 22 ~20:00).
- Plan (V95): eval job modes t3/m8/t2/g5/v running; chain_v95b: v9.5 R1 on GPU 0 ends ~18:58; R2/R3 on GPUs 2/7 after
  chain_v95a's T2D3 (~19:45); R4 on GPU 1 after T2_PACKAGING_DONE. M8 recorded the D6 trigger: V will be built.

## State on 2026-12-20 08:35: pins committed, scoring and the v9.5 chain running, MoE route pending decisions

- Approved plan running (docs/overhaul_plan_2026-12-19.md): pins f886885 (tools/v95/PINS.txt; check-pins OK). Detached:
  eval job modes t3, m8, t2, g5, v (scratch/coordinator/jobs/chain_v95_eval.sh; logs/chain_v95_eval_<mode>.log) and
  chain_v95b (v9.5 0.8B runs; logs/chain_v95b.log). chain_v95a: _d4 exported 07:55; _d2 ends ~09:35, then _d3 ~19:45.
  - Coordinator markers still to create by hand: chain_v95b/state/T2_PACKAGING_DONE after the Track-2 packaging
    (releases GPU 1 for R4); G5's chain and its pins (G5_CHAIN_SCRIPT/LOG) after the C1 runs, or G5_CHAIN_SCRIPT=none.
  - v9.5 = 959,495 rows (D-a: 1,180 defective counting rows dropped; sft/v95_defect_20261220 must never be trained on).
- Track-3 MoE route (user, 2026-12-20 00:05-00:31): Qwen3.6-35B-A3B run 1 (routed experts frozen, v9.4) on GPUs 3-6
  (chain scratch/coordinator/moe/chain_moe1), ends ~09:20; no export or scoring code yet (Qwen3.6 BF16 GDN and template).
  The user's vLLM server on GPUs 3-6 is stopped; our reservation pid 2050067 holds them; release by killing it
  (scratch/coordinator/moe/user_vllm/README.txt). Default: release when run 1 ends unless the user keeps them (U3).
- Awaiting the user: docs/overhaul_addendum_bases_2026-12-20.md section 5 (E1-E11) and the MoE section's U-decisions:
  E1 the organizer e-mail (draft in the MoE addendum section 5) and the rule that an MoE ships only with written answers;
  U3 GPUs 3-6; E2/E10/E11 MoE pre-registration, disk rules, code branch; E4/E5 Track-2 probe; E8 HF storage check.

## State on 2026-12-19 23:55: overhaul plan approved, first runs running, base choices re-opened

- 23:38 CET the user approved every recommendation of docs/overhaul_plan_2026-12-19.md (D1-D7; D8 stays the user's):
  "approve all your recommendations and start the runs asap".
- chain_v95a runs detached since 23:41 (scratch/coordinator/chain_v95a/chain_v95a.sh, read-only; never edit it while
  it runs): sft_t3_08b_v94_d4 on GPU 0 (about 8.4 h), sft_t2_9b_v94_mlp_d2 then _d3 on GPUs 1, 2 and 7 (about 9.9 h each).
  Exports are automatic; scoring waits for the V95 gate code and pins (plan section 4.3).
- 23:47 the user wrote: "understand that I can basically change all the options that I have submitted in the earlier
  forms". The Step-1 base lock is gone (office_hours_log 2026-12-19 row); the brief's and guide's limits stay. Base choices
  for both tracks are being re-evaluated; any download, GPU change or new run needs the user's approval.
- Next (plan 4.3): V95 gate code and pins with an independent check (by about Dec 20 11:40), the M1 counting slice (D3),
  the v9.5 build (D2), then scoring on GPU 0 after the T3 run ends.

## State on 2026-12-19 13:00: overhaul plan awaiting the user's approval

- The user asked on 2026-12-19 (via /ambition-lift) for a complete, objective overhaul of model selection,
  compression/inference, fine-tuning and the data recipe for both tracks.
- Answer: docs/overhaul_plan_2026-12-19.md, drafted by the assistant and verified in three adversarial rounds.
  NOTHING RUNS until the user answers its decisions D1-D8 (deadline Sun Dec 20 12:00 CET). With no answer, rc5 stays.
- Gist:
  - Most requested candidates are blocked by the rules (Step-1 base lock, the 4B-base rule, BF16/FP16 only, no
    auxiliary models, no custom code) or cannot raise S.
  - Proposed Track 3: v9.5 = v9.4 with its 1,507 counting rows replaced by about 13,000 (the 2% WS3 cap lifted;
    needs the user's ruling under compliance §2(e)), four data-order runs souped (C1). Fallback F1 = rc5's three
    v9.4 runs + a fourth.
  - Proposed Track 2: the first 9B soup, G1 = three MLP-only v9.4 runs; optional G5 (five runs) and a conditional
    WiSE candidate V.
  - Decision rules: §5 of the plan (v9.4 bars plus listed changes).
- Working files (scratch, not durable): /home/prachh/work/tmp/claude-1004/s/144304640479/scratchpad/overhaul/.
- GPUs 0, 1, 2 and 7 were idle at 08:00; 3-6 hold the user's jobs.

## State on 2026-12-17 18:40

- BOTH v9.4 MOONSHOTS REPLACE THE SAFE CANDIDATES. Each was decided once by its pre-registered gate (record e52269e;
  wrapper 955fb681).
  - Track 2 (2026-12-16 20:38): sft_t2_9b_v94_mlp replaces sft_t2_9b_v93s_mlp.
  - Track 3 (2026-12-17 16:55): soup_t3_08b_v94 replaces soup_t3_08b_v93s.
  - An independent re-check (workflow wf_6627838e-90b) confirmed both. Gate outputs:
    scratch/coordinator/moonshot_v94/gate_v94_t2 and gate_v94_t3.
- Final packages, read-only, validate --final 0 errors. Since 2026-12-18 they are frozen in
  release/FREEZE_FINAL_20261218.json (sha256 a5d6b352):
  - Track 3: release/rc5_t3_08b_v94_ascii (P 729,738,304, multiplier 1.20371);
  - Track 2: release/rc5_t2_9b_v94_mlp (P 9,409,813,744).
  - rc5 = rc4 with re-generated model cards (user decision 2026-12-18 15:57; card code f44aa25). The weights are hard
    links to rc4's, and every other file is byte-identical. Independently verified (workflow wf_3f6e1e2b-853).
  - The previous final freeze, release/FREEZE_FINAL_20261217.json (sha256 4521a967; the rc4 packages), is unchanged.
  - The safe v9.3s packages stay as fallbacks; FREEZE_SAFE_20261211.json is unchanged.
- User rulings (2026-12-17 15:12 and 16:54): an answer whose local-judge output stays unparsable after the 192-token
  retry counts as not correct.
  - Records: eval/sft_t3_08b_v94/strict/RULING_20261217.txt and eval/proxy_unseen_v92/RULING_v94_t3_20261217.txt.
  - Neither ruling changes a decision. The first concerned an MSV-OOD item, not MSV-ID (corrected 18:20).
- Keep for audits and re-checks:
  - the anchors line (progress.md:2815, 685dcc0), unchanged;
  - no commit that touches eval/;
  - the pinned files, the gate outputs and the ruling files unchanged;
  - eval/sft_t2_9b_v94_mlp read-only.
  - Never run gate_v94_job.sh t2/t3 again (P-15).
- gate_v94_job.sh gpu_empty3 is fixed (it returned 1 after three good readings). The fix is in the draft and the
  adopted copy, with a regression test (mutation-checked); the pre-fix copies are kept as *.pre_fix_20261217.
- USER, still open:
  - (2026-12-18: account jvv7; the repos jvv7/mithrl-mmbu-track3 and jvv7/mithrl-mmbu-track2 are created, private.)
    Still open: the upload (I upload only with approval), then making
    them public by Dec 29;
  - making jvv7/mmbu-user private;
  - the final form: the POC e-mail, the code-repo decision and the attestations (docs/final_form_draft.md).
  - (Resolved 2026-12-18: the user wrote 'the approval is just the Google form filling'. The Step-1 form of
    2026-12-10 declared both tracks, and the final form is submitted once per track. No e-mail is needed;
    docs/organizer_email_2026-12-18.md was not sent. feat-004 is done.)
- 2026-12-18: the form texts were corrected against the files.
  - Text C item (1) was fixed at 08:33.
  - All 12 confirmed fixes from the form-wide check (workflow wf_f69d8094-4f1) were applied at 15:33, with the user's
    approval. The main one is the known-overlap-with-MMBU statement that brief rule 6 requires.
  - The user reviews the final wording before submitting.
- Open questions (2026-12-18):
  - Where did the "organizer TSV" come from? MMBU_PLAN.md line 40 says image sizes were measured on it before our first
    dev access.
  - (Answered 2026-12-18: the §6 Read hook now blocks PDF reads, in both copies, with tests.)
  - (Answered 2026-12-18 15:57: yes. The cards were updated and the packages re-frozen as rc5,
    FREEZE_FINAL_20261218.json.)

## State on 2026-12-16 09:30 (older: the chain and the gates are finished, see above)

- The v9.4 moonshot chain is RUNNING. It started 2026-12-16 01:28:31 (driver pid 4131190;
  scratch/coordinator/chain_v94/chain_v94.sh, read-only).
  - The three 0.8B replicates (stages B, B2, B3; seeds 42, 2, 3) have trained on GPUs 0, 1, 2 since 01:30:38, at 1.2-1.5
    steps/s over 40,500 steps each. At 09:30 they were at 99%, 95% and 95%, so their exports come at about
    09:40-10:15.
  - The 9B MLP gate+up (stage A) follows on GPUs 1, 2, 7 (about 11 h), ending about 22:00-23:00 today.
  - The eval job scratch/coordinator/jobs/chain_v94_eval.sh (GPU 0, pid 4133989) waits for the three 0.8B exports.
    Then it runs Track 3 (soup, MSV-ID, proxy, dev looks), and later Track 2 after the 9B export.
  - One watcher in the coordinator's session reports exports, FAIL/ABORT lines and stalled training logs.
- Harness reconciled on 2026-12-16 (workflow wf_ecdd22ed-f54, three reconcilers and three adversarial verifiers):
  every feature in feature_list.json now carries its 2026-12-16 status and evidence.
- docs/final_form_draft.md Text C (dev-set use): the user decided on 2026-12-16 at 10:14 CET to keep the wording and
  disclose in full that the dev set's aggregate statistics set our rendering defaults.
- Data: sft/v94 is frozen (950,900 rows: the v9.3s rows unchanged plus 12 new datasets).
- Pre-registration: docs/moonshot_chain_plan_2026-12-07.md, lines 179-305 at e52269e.
- Pinned wrapper: scratch/coordinator/moonshot_gate_v94.py (sha256 955fb681). Its anchors line is committed once in
  progress.md (685dcc0).
- Until both track decisions, NEVER:
  - touch that progress.md line, or write its token anywhere else;
  - commit anything that touches eval/;
  - edit the wrapper, the chain, the eval job, jobs/resume_stage_v94.sh, the bars file, round/ready_ids.txt, the
    cross-check, or the baseline files the record pins.
- Run moonshot_gate_v94.py --check-anchors before every push.
- P-6: before both decisions, no person and no agent opens logs/eval_dev_*v94*, logs/dev_scores/*v94*@cf3445ebef35.json
  or the gate runs' .stdout, decision.txt and gate.json. Safe to read: logs/chain_v94.log, logs/chain_v94_eval.log,
  logs/dev_snapshot_cf3445ebef35.log.
- If a stage fails or is stopped: resume it ONCE with scratch/coordinator/jobs/resume_stage_v94.sh (P-13; RUNBOOK
  appendix D).
- Limits: the three 0.8B exports by Dec 22 18:00 and the 9B export by Dec 23 06:00. A track that misses its limit is
  abandoned and its safe package ships.
- Gates:
  - scratch/coordinator/gate_v94_job.sh t3 0 after the whole line '<time> CHAIN-V94-EVAL-T3-PREDS-DONE' in
    logs/chain_v94_eval.log;
  - t2 0 after '<time> CHAIN-V94-EVAL-PREDS-DONE'.
  - Each track is decided once (P-15). A replacing candidate is packaged mechanically (P-14).
- USER, still open:
  - the HF account and repo names for the two submissions;
  - making jvv7/mmbu-user private;
  - the final form (one per track, by Dec 31 23:59 PST; models public at least 48 h before; draft answers and the
    USER fields: docs/final_form_draft.md).
- The safe packages are unchanged (release/FREEZE_SAFE_20261211.json); they ship unless a v9.4 gate replaces them.

## State on 2026-12-13 17:20 (older; the 2026-12-11 section below still holds for the packages)

- Packages: unchanged since the safe freeze (release/FREEZE_SAFE_20261211.json; the four package dirs read-only).
- Moonshot data (latest chain start Dec 21 12:00, freeze Dec 24), see progress.md 2026-12-13:
  - Taken in, caches verified: AIR-LEISH, ERDES x2, ATLAS 2023 (im29/im52 to be excluded before shards).
  - USER: stamp batch 2026-12-13a (SPIDER x4, ZN TB; HBFMID reject) with tools/stamp_ledger_rows.py; then the four
    SPIDER organs stream one at a time and ZN TB waits for the user's Roboflow export (training_hold).
  - USER: make HF jvv7/mmbu-user private (it now holds the ATLAS training archive). ATLAS sign-up terms confirmed
    by the user (15:44: nothing beyond CC BY-NC-SA 4.0).
  - USER: PTB's five parts (44.4 GB) by hand, uploaded to the HF repo (the user's plan, 15:44), then
    `ptb_rtdetr_zenodo place-hf --revision <sha>`; zenodo.org refuses the server's standard path; never sidestep it
    with another user agent (breach disclosed 2026-12-13).
  - DMID-ESD: v3 approved by the user; apply running (wf_3f29b123-ff8); the hold stays until the user lifts it.
  - Waiting on replies: Duke split lists (sent 2026-12-13, wanted by Dec 18), MyoPS exception, M&Ms-2 approval.
- NEXT: the v9.4 data round (all newly approved rows, tier-A sheet reviews, reference-hash dedup), then the moonshot
  chain and gates (docs/moonshot_chain_plan_2026-12-07.md).

## State on 2026-12-11 10:00

- OPTION S DONE: Track 3 soup_t3_08b_v93s and Track 2 sft_t2_9b_v93s_mlp replace the v9.2 candidates (gates in
  scratch/coordinator/option_s/gate_v93s_t3 and gate_v93s_t2, both independently re-checked). Final packages
  release/rc3_t3_08b_v93s_ascii and release/rc3_t2_9b_v93s_mlp are verified (validate --final ok, team Mithrl,
  max_model_len 32768). Fallback: release/rc3_t3_08b_ascii, release/rc3_t2_9b_mlp (v9.2).
- NEXT: freeze the v9.3s packages by Dec 15; user wording answers (OCELOT share-alike line; 13 tier-B rows labelled
  CC BY 4.0) -> text-only rerun (scratch/rc3_v93s/rc3_t3_v93s.sh, rc3_t2_v93s_all.sh cpu2); HF private upload test
  needs the user; moonshot (latest start Dec 21 12:00): user downloads, held rows, wave 2, DMID-ESD redesign
  (workflow wf_eb8ba902-a4d, then the user approves the changed calibration).

## State on 2026-12-10 14:15 (older)

- sft/v93s FROZEN 13:52 (875,716 rows, sha256 74d1e30b; 16 wave-1 datasets). Chain v9.3s RUNNING since 14:13
  (logs/chain_v93s.log; 0.8B x3 on GPUs 0/1/2 ~8 h, then the MLP-only 9B on 1/2/7 ~12 h).
- NEXT: start jobs/chain_v93s_eval.sh 0 once the gate update (workflow wf_e217c127-454) passes its verifier (never edit
  the job while it runs); after the exports: proxy judge pass and option_s_gate.py (commands in the job header; per-dataset
  bars from scratch/v93s_prep/per_dataset_evidence.json). Pre-registered gap rulings are in the plan doc.
- Final safe packages: workflow wf_e915fbd8-faf (rc3, team Mithrl, tier-C rewording, max_model_len 32768, dev examples).
- USER items unchanged (see 08:00): moonshot downloads and held rows; jvv7/mmbu-user private; HF repos later. DMID-ESD:
  redesign for the moonshot (task #271).

## State on 2026-12-10 08:00 (older)

- registry-v1 = integ-1210b after its init: Dec 10 branches merged (Step-1 notes, MSV-ID close of cholecseg8k video24,
  btcv card wording, DMID notes, tang2019_test / tryp_test reference sets, Track-2 packaging code).
- OPTION S: all 19 wave-1 rows ready or definitively held -> the v9.3s round starts today (runbook
  scratch/v93s_prep/RUNBOOK.txt). In: the 14 + tang2019 + tryp phase. Out: wong2022 and tryp DIC (0 rows after dedup),
  dmid_esd (hold stays: the approved calibration bar fails). Freeze by Dec 12 06:00 at the latest; then
  make_chain_v93s.sh, the chain, and jobs/chain_v93s_eval.sh + option_s_gate.py (being written and verified in workflow
  wf_7385cc1e-a3e). MSV-ID baselines: eval/<run>/strict_1210 only (closed file, current scorer); dev baselines: current
  judge version only (the 0.8B v9.2 looks are being rescored from stored replies).
- PACKAGES: rc2_t3_08b_ascii and rc2_t2_9b_mlp are verified; both need the text-only rebuild (btcv line, team name
  Mithrl), the image-tag line ("eval image tag, or transformers version" per the Guide: vLLM 0.32.0 / transformers
  5.19.0), the dev examples from the sanity module, request files re-derived from the current _f2 files, and
  validate --final (task #265). If Option S replaces a candidate, its package is rebuilt the same way.
- USER: DMID-ESD (recommend dropping it); the four general tier-C 'permission' texts in the card (wording); the 5 own
  downloads and the held rows for the moonshot; making jvv7/mmbu-user private; HF repos later.

## State on 2026-12-10 06:30 (older; see 08:00 above)

- Outage Dec 7 16:30 - Dec 10 00:30 (usage limit); everything resumed. Decisions of Dec 10 in
  docs/moonshot_chain_plan_2026-12-07.md (status block) and docs/strategy_update_2026-12-04.md.
- SAFE CANDIDATES: Track 3 soup_t3_08b_v92 (rc2 rehearsed: release/rc2_t3_08b_ascii, ASCII trim final);
  Track 2 sft_t2_9b_v92_mlp (user, Dec 10). Track-2 package (rc2_t2) still to build.
- OPTION S: 14 wave-1 rows ready; Tang/Wong/Tryp wait for the reference-set install (wf_8971bce0-125, which also runs the
  DMID-ESD crop check). Then the v9.3s round (scratch/v93s_prep/RUNBOOK.txt; code_equiv pair on v93s-prep; restore the 21
  edited cards on the round branch; chaksu_glaucoma repaired) starts when every row is ready or definitively held, at the
  latest Dec 11 06:00. Freeze sft/v93s by Dec 12 06:00, then the chain by Dec 12 12:00: three 0.8B seeds 42/2/3 plus the
  9B with TRAINABLE=mlp_gate_up. Rules are in the plan doc.
- integ-1210a (four groups + tools + prep) is under init; merge it after a clean init.
- Step-1 form SUBMITTED 2026-12-10: team name Mithrl (no team ID, no HF repo names asked) -> team_name in both packages.
- USER: the 5 own downloads (AIR-LEISH, ERDES x2, PTB, ATLAS) for the moonshot chain; the 7 held rows;
  cholecseg8k video24 MSV-ID closure; btcv_cervix_organs card wording; team name.

## State on 2026-12-07 13:00 (read this first; the 10:00 section below still holds)

- registry-v1 at ea0d091 (pushed; init 4,891 passed): stamp batch 2026-12-07a for the user; S6 decided (ASCII trim);
  eval.overlay_stress (S7); package.identity_check --remap; train.trim_vocab --exclude-datasets.
- S7 TRIPPED (cyanfill 5.32, yellowouter 5.35 points on the Track-3 soup) -> A1 running: scratch/coordinator/jobs/
  a1_train.sh (log logs/a1_train.log): a1_t3_08b_v92 on GPU 0 since 12:51 (~7.5 h), a1_t3_08b_v92_d2 on GPU 2 after
  PROXY-BLOCK-DONE in logs/a4_mlp_eval.log; evaluation and the gate run inside the job (A1-GATE-DONE ->
  scratch/a1/gate.json; pass rule in docs/strategy_update_2026-12-04.md 'A1 spec'). Do not move sft/v92 or sft/a1_v92.
- A4: export ~17:45 -> logs/a4_mlp_eval.log blocks on GPUs 1 (MSV), 2 (proxy), 7 (dev); then the proxy judge pass and
  the gate by hand (proxy_score.py, --pair sft_t2_9b_v92 sft_t2_9b_v92_mlp).
- After the A4 gate: Track-2 package (rc2_t2) of the winner; close the 76 cholecseg8k video24 rows out of MSV-ID selection
  (user to classify as near-miss or not).

## State on 2026-12-07 10:00 (read this first; older sections below)

- registry-v1 at c5b37ec (pushed; init 4,838 passed, 0 findings).
- SAFE CANDIDATES: Track 3 soup_t3_08b_v92 (rule S3'); Track 2 sft_t2_9b_v92 (dev 0.4329, unseen_v92 base 0.1796,
  MSV-ID T 0.7377 / C 0.9846) unless the A4 MLP-only 9B passes its gate.
- RUNNING: sft_t2_9b_v92_mlp training (GPUs 1, 2, 7; logs/a4_mlp_9b_v92.log; export about 17:30), then
  scratch/coordinator/jobs/a4_mlp_eval.sh (queued; logs/a4_mlp_eval.log). After A4-MLP-EVAL-PREDS-DONE: proxy_score.py
  pending/judge/report on unseen_v92 with --pair sft_t2_9b_v92 sft_t2_9b_v92_mlp; MSV-ID strict reports in
  eval/<run>/strict_1205; gate in the a4_mlp_9b_v92.sh header (dOOD >= +2.0, dID >= -1.0 base points, parse >= 0.997,
  zero truncated replies).
- S7 workflow wf_4174af9e-8d1 (build + independent verify; branch s7-overlay; outputs scratch/s7). Then Pass-1
  predictions per variant (run_official into eval/<run>/official_s7_<variant>) for soup_t3_08b_v92 and sft_t2_9b_v92,
  one judge pass (eval.overlay_stress pending), report (eval.overlay_stress report); A1 triggers if any style costs
  >= 5 points.
- S6 DECIDED 11:30: the ASCII trim stays (both rank trims fail the powered leave-out test by 4.6 / 8.2 base points).
- rc2 Track-3 rehearsal (wf_891d03eb-fa9: release/rc2_t3_08b_ascii from release/trim/soup_t3_08b_v92_ascii, offline
  dry run in envs/compat-vllm032, identity check, verifier) is on the final trim.
- NEXT: Track-2 packaging after the A4 gate (package.submission, validate_submission, dry run in
  envs/compat-vllm032); A5 decision (strategy doc: the approved unseen pool shares no modality with the proxy).
- USER: A5 decision; the stamp batch docs/ledger_decisions/2026-12-07a.json (24 ready rows; read
  docs/ledger_decisions/2026-12-07a_holds.md first, then `uv run python tools/stamp_ledger_rows.py --batch
  docs/ledger_decisions/2026-12-07a.json` as a dry run and again with --write); the 7 held rows' questions in that file
  (SPIDER HF gates and 'merkel'; HBFMID chain of title; ZN TB Roboflow origin: check the page before stamping; Duke
  split lists); Step-1 form by Dec 10 (docs/step1_form_draft.md); MRI e-mails; HF repo
  jvv7/mmbu-user private; optionally hold NVIDIA packages.

## State on 2026-12-06 16:00 (read this first; older sections below)

- registry-v1 at ed7688f (pushed; init 4,671 passed, 0 findings): organizer rulings (single-concept masks, most specific
  metadata), data round v9.2, wave-1/wave-2 fix rounds, rulings follow-ups, dev_score --snapshot, package.soup, all
  compliance texts approved on 2026-12-06 (sections 3, 7 and section 4 texts 3a-3d), strategy rule S3' and the A4 result.
- SAFE CHAIN RUNNING (scratch/coordinator/chain_v92/chain_v92.sh, log logs/chain_v92.log, code 0fc0b82): three 0.8B
  data-order replicates sft_t3_08b_v92 (SEED/DATA_SEED 42), _d2, _d3 on GPUs 0/1/2 since 14:12 (~22:15 done), then the 9B
  sft_t2_9b_v92 on GPUs 1,2,7 (~11 h). No KD stage (strategy section 7). Data sft/v92 (849,656 rows, sha256 7c5bdee5).
- QUEUED: scratch/coordinator/jobs/chain_v92_eval.sh on GPU 0 (task bzn7yne19): soup of the three replicates
  (soup_t3_08b_v92), then dev cf3445eb, MSV-ID (strict_1205), proxy unseen_v91 and, once frozen, unseen_v92. Then score
  with scratch/coordinator/proxy_score.py (one judge pass) and apply rule S3' (docs/strategy_update_2026-12-04.md):
  soup if proxy (v9.2-unseen) soup >= mean (paired CI lower >= -1.0) and >= best - 1.0, MSV-ID P1/P2 >= mean - 1.0,
  parse P1 >= 0.997 / P2 1.000; else the best single replicate; dev one look only.
- RUNNING WORKFLOWS: wf_8b38227d-e58 (SPIDER fixes; wave-1 needs_human/wording), wf_74ea4798-ec7 (proxy fix + successor
  unseen_v92 frozen before the replicates are scored; metadata matcher 'more specific is ok' per the organizers).
- DECISIONS 2026-12-05/06: D6 stay on 0.8B; S3 failed on MSV-ID, S3' adopted (user); S6 resolution failed (processor
  unchanged); A4 sweep failed its gate (Track 2 ships the fine-tuned 9B), its OOD gains trigger A4's MLP gate+up-only
  9B SFT (next: implement, run after the chain's 9B); A5 half-triggered (9B +6.66 on the proxy; AdaOPD pre-check next,
  ~15 GPU-min); A2 not triggered.
- NEXT (coordinator): tasks #251 (Tang case->WSI map into w1-micro: case 42 = NA5002_2AB, scratch/coordinator/
  tang_case_map/), #253 (tool polish from the tools verifier: dev_score reverse guard + October-tie agreement check;
  soup/wise robustness), #254 (AdaOPD pre-check), #255 (A4 MLP-only arm), S6 vocabulary (64k/32k, needs the proxy).
- USER: stamps (wave-1/wave-2 rows; SPIDER HF gates and 'merkel'; HBFMID chain of title; ZN TB Roboflow origin: check the
  page before stamping); Step-1 form by Dec 10 (docs/step1_form_draft.md: Track 3 Qwen3.5-0.8B, P 729,738,304); MRI
  e-mails (docs/permission_emails_2026-12-04.md); HF repo jvv7/mmbu-user private; optionally hold NVIDIA packages.

## State on 2026-12-04 04:00

- Strategy proposal awaiting the user: `docs/strategy_update_2026-12-04.md` (decisions D1-D8; report
  `docs/research/moonshot_strategy_2026-12-04.md`, notes `docs/research/moonshot_2026-12-04_notes/`). Core finding: only
  22-25% of dev items behave like trained sources; levers since v7 sat below a 1.5-base-point noise floor; next moves aim
  at unseen sources (unseen-source proxy MSV-OOD v2, forgetting-resistant fine-tuning, overlay-robust grounded training,
  2B re-test) plus same-weights gains (soup, resolution, vocabulary). Do not start the "needs approval" lines (A1-A6)
  or new datasets before the user approves.
- v9.1 chain DONE (02:23). Dev: sft_t3_08b_v91 0.2990, kd_t3_08b_v91 0.2992, sft_t2_9b_v91 0.3468; rule T3-data dev bars
  missed inside noise -> user decision D1 (recommend accept, with the MSV half once msvfix merges).
- Running (GPUs 0, 1, 2, 7): sft_t3_08b_v91_s2/_s3 (SEED only = GPU-nondeterminism replicates, GPUs 1, 2) and
  _d2/_d3 (DATA_SEED = true data-order replicates, GPUs 0, 7); each exports and dev-scores itself; log
  logs/seeds_v91.log. ms-swift orders batches by --data_seed only; train/sft.sh now takes DATA_SEED (8c50142).
- Workflows: OCTA-500 + msvfix fix 3 verifiers resumed (w7xtpehte; work tips octa-build 2eabfad, msvfix 808b943) ->
  merge on pass, then MSV for v9.1. Round-5 builds (wf_1864dde8-286) were cut off by the usage limit; the script now
  carries a RESUMED note; relaunch with resumeFromRunId in the next window.
- User actions: decisions D1-D8; send docs/organizer_email_2026-12-04.md (and the still-open Dec 3 questions inside it);
  verify the source of MMBU_PLAN.md section 2's hidden-set counts (equal to a quarantined umap number); HF repo
  jvv7/mmbu-user still public; Step-1 form Dec 10.

## State on 2026-12-03 05:45

- registry-v1 at 8df0fa3 (pushed). Training data v9.1 merged (8ee7eba; init 3,790 passed): V9_READY = V9_TRAIN_GO =
  836,312 rows from 406 datasets (v9 extension 3). The gate below is resolved: the user's split rulings are applied
  (compliance.md section 4 paragraph, approved verbatim), the GMAI reference sets were rebuilt, and coverage for
  corn_pro_test, sars_cov2_ct_test and the rebuilt GMAI sets ran on every shard.
- Both tracks must be retrained on v9.1: the v9pre checkpoints (kd_t3_08b_v9pre, its replicate, sft_t2_9b_v9pre, the
  rc1/rc1b packages) trained on 554 rows of excluded BraTS 2021 validation-cohort cases. sft/v9pre is also broken now
  (1,030 otitismediakpj rows without images): do not train on it.
- Running workflows (merge each by its VERIFIED commit through an integration worktree + ./init.sh; ledger conflicts
  with scratch/coordinator/ledger_merge3.py):
  - mmbu-1203b-train-msv-octa-glaucoma (wf_31425329-5d5, 05:39; relaunch after the previous account's weekly limit):
    train = frozen copy sft/v91, then sft_t2_9b_v91 and sft_t3_08b_v91 in parallel, then kd_t3_08b_v91 with the new 9B
    teacher, GPUs 0,1,2,7, driver writes ckpt/v91_chain.DONE or .FAILED; msvfix = the 14 GMAI-matching items of
    msv/v1cu/metadata_items.jsonl filtered, scorers read filtered files only; octa = OCTA-500 registration from the
    user's HF upload (rev 39cae9b4), pending stamp; glaucoma = download and build of chaksu_glaucoma, hygd_gon,
    keh_glaucoma, papila_diagnosis (stamped 2026-12-03). Worktrees v91-train, msvfix, octa, glaucoma-build.
  - mmbu-round5-r4 (wf_d74b6bff-c18): round-5 doc and model-card test fixes (worktree round5-sweep).
- Next: (1) merge verified branches; (2) OCTA-500 stamp by the user, then placement from the pinned HF revision and
  build; (3) extension 4 per v9/EXTENSION_PROCEDURE.txt: glaucoma x4 (+ OCTA-500 if built), fives_diagnosis and
  palm_pathologic_myopia at scale 0.5 (v8 shortcut rule), while training reads only the frozen sft/v91 copy; (4) final
  chain on the extension-4 data; eval (dev via the sanctioned harness path, MSV filtered files only); rule T3-data bars
  KD dev > 0.3066 and MSV >= 0.6819, SFT dev > 0.3057 and MSV >= 0.6709 (the v9pre models are out: if v9.1 misses a bar,
  decide with the user); (5) packaging with cards generated per shard build; Step-1 form Dec 10; freeze ~Dec 15.
- User actions open: make HF repo jvv7/mmbu-user private (still public 2026-12-03 02:00, now with OCTA-500) and rotate
  the server token; send the organizer e-mail (split questions, FP32, eval image, Track 2; draft
  scratch/agents/split_ruling/organizer_question.md) and log it in docs/office_hours_log.md; Step-1 form fields and team
  name; GPUs 3-6 for Dec 3-8; reminders for 5K+ CT and SUN if no reply; OCTA-500 stamp once registered; optional: ISIC
  2016 test-overlap check for isic2017_task1_3, OCELOT 'same license' confirmation before any public release, WORD GPL
  reading (default no change).

## (Resolved 2026-12-02) GATE before any v9.1 shard or SFT build (2026-12-01 21:00)

- OFFICIAL-SPLIT QUESTION OPEN: some datasets with a published official split also train images the split does not cover
  (FracAtlas about 3,300 non-fractured images, about 85% of its training records; GastroVision 70; the audit workflow
  mmbu-official-split-audit, wf_e3ff3008-a8f, finds all such entries). The 2026-10-19 rule (docs/compliance.md) says
  'official TRAINING split only'. Do NOT build v9.1 until the user decides (strict exclusion, keep with disclosure and ask
  the organizers, or exclude pending the answer) and the decision is applied to the registry.
- Also before v9.1: rebuild the whole-image reference sets gmai_val / gmai_test with the raised Pillow limit (each lacks
  one image today; lizard-run verifier), then the passX coverage round for corn_pro_test, sars_cov2_ct_test and the
  rebuilt GMAI sets.
- KD replicate done (19:40): kd_t3_08b_v9pre_s2 dev 0.2926, MSV 0.6966. Rule T3-data bars for a v9.1 0.8B: KD dev > 0.3066
  and MSV >= 0.6819; SFT dev > 0.3057 and MSV >= 0.6709.

## State on 2026-12-01 16:30 (read this first; older sections below)

- registry-v1 at c5bc1a7 (init 3,329 passed). Ledger: 426 approved, 2 pending (lizard: crop check running;
  duke_breast_mri_breast_fgt_vessels_3d: held), 22 blocked, 13 rejected; every approved row carries a human stamp or
  ratification. Raw staging 123 GiB after releasing 60 verified groups.
- Running workflows (merge each by its VERIFIED commit, through an integration worktree + ./init.sh):
  - mmbu-runs-1201c (wf_6255bc09-210): Lizard crop check (user-approved section 4 line), sars_cov2_ct_test build +
    rebuild (stamped), EndoVis 2017 edge cleanup. Worktrees lizard-run, sars-run, evis17-cleanup.
  - mmbu-intake-r5 (wf_074153e0-f8a): BAGLS-RT, HtHB, Cataract-1K registrations (rows pending -> next user batch).
  - mmbu-pkg-tools-fix2 (wf_4041cc4a-941): packaging tools (model card, licence files, telemetry, disclosure from
    holdout_frac, tier-C exceptions). It edits eval/*.sh: do NOT merge it while the KD replicate's eval runs
    (~19:35-20:05), because bash reads running scripts incrementally.
  - mmbu-fix-1201 (wf_0f3d2153-02e): fundus_cls (APTOS download under the Kaggle limit, then build).
  - KD replicate X5 (GPU 0; chain_extra.log; dev score ~20:00) for the amended rule T3-data.
- After the merges: give the user one batch (stamps for BAGLS-RT / HtHB / Cataract-1K / lizard; reject nothing new),
  then the v9.1 extension round with passX coverage for corn_pro_test and sars_cov2_ct_test (progress.md 13:30 entry).
- User: make jvv7/mmbu-user private (still public at 14:45) and rotate the server's HF token; send the team note
  (scratch/coordinator/incident_s6/team_note_2026-12-01.md); decide ~/.config/vllm/do_not_track (the user's own
  Qwen3-235B server, running since Nov 25, still sends vLLM usage heartbeats); set the team name for packaging.

## State on 2026-12-01 10:30 (read this first; the 05:00 section below is older)

- Track 3 stays on Qwen3.5-0.8B: the pre-registered size check failed (sft_t3_2b_v9 dev base 0.3138; x1.077 = 0.338 <
  0.3010 x 1.185 = 0.357). Candidate kd_t3_08b_v9pre (0.3006, MSV 0.6872); the v9pre seed-2 SFT runs on GPU 0 (log
  chain_extra.log X3) finished at 0.2904: v9pre SFT mean 0.2957 (seed 1 was a high draw); T3-data bars for a v9.1 0.8B:
  SFT > 0.3057; KD: rule amended 11:38 (before any v9.1 result) to the mean of kd_t3_08b_v9pre and the replicate
  kd_t3_08b_v9pre_s2 (SFT-s2 student, KD SEED=2; job scratch/coordinator/jobs/kd_seed2_v9pre.sh, chain_extra.log X5,
  GPU 0 or 2, ~8 h incl. eval) + 1.0 point; if it has no dev score before the first v9.1 KD result, 0.3106 applies.
- Post-stamp builds (user batch 30ffc2e): 9 caches verified and their raw released (12.6 GB); Messidor-2 built and
  verified (1,740 records); its raw release is refused by the guard (last download line lists the manual ref as a human
  action), left for the broad release round after the workflows.
- Merged on registry-v1 today: 8 verified intake branches (integ-1201b, init 3,100 passed), BiCervi hold lifted (user),
  NC source-risk tags (eb1e11f), the incident record docs/compliance_incidents.md (992d9fd).
- USER ACTION: run the decision batch (10 stamps, 397 ratifications, 1 rejection; dry run validated after eb1e11f):
  cd /home/prachh/v/mmbu && uv run python tools/stamp_ledger_rows.py --batch docs/ledger_decisions/2026-12-01.json --write
- Section 6 guard: a PreToolUse hook on Read in the account's settings (.claude-account/hooks/mmbu_image_read_guard.sh)
  denies image reads except scratch/qa/<id>/ and scratch/qa_tier_a/<id>/ with ledger tier A. Agents render tier-A QA
  images there; tier-B/C QA is numeric only. Edit the hook only via temp file + mv.
- Running workflows:
  - mmbu-fix-1201 (wf_0f3d2153-02e): fixers and re-verifiers for the 7 failed branches (sars_cov2_ct split leak,
    EndoVis 2018 frame 059 / calibration groups, PlaTiF labels + NasalSeg context + EVISAN audit, SAGES offset-copy
    leak + CIS reject, EndoVis 2017 seq-8 label gaps, Lizard DigestPath source tag, APTOS download/build).
  - mmbu-corn-pro-test-ref (wf_950a8844-a09): reference set corn_pro_test (224 official test images hashed, then
    deleted), CORN-Pro hold lifted, raw released; worktree .claude/worktrees/corn_pro_test_ref (branch corn-pro-test-ref).
  - mmbu-release-rc1 (wf_749513b1-71a): release candidate rc1 of both candidates (release/rc1_t3_08b on GPU 7,
    release/rc1_t2_9b on GPU 1; worktrees rc1-t3 / rc1-t2 for any tooling fix), offline vLLM dry runs, verification.
- Section 6 follow-up done (user decisions): transcript images purged (finished sessions; purge this session and the
  running workflows when they end with scratch/coordinator/incident_s6/purge_transcript_images.py --min-age-min 0 and
  a skip list for live sessions), guard committed as a project hook (c558973), team note drafted
  (scratch/coordinator/incident_s6/team_note_2026-12-01.md), old scratchpad images deleted.
- 13:30-14:00: CORN-Pro reference set and five fix branches merged (638f7bd, acbab65); user batch
  docs/ledger_decisions/2026-12-01b.json waiting (4 stamps, 5 ratifications, 1 rejection). Running: mmbu-fix-1201b
  (wf_94d56c83-b2c: EndoVis 2018 r3, misc completion, Lizard crop check, sars_cov2_ct_test prep, EndoVis 2017 nits),
  fundus_cls in mmbu-fix-1201, mmbu-pkg-tools-rc1b (wf_7ac51464-dfd; rc1 packages built: release/rc1_t3_08b, rc1_t2_9b).
- Next: merge passing branches through an integration worktree (init.sh), one more user batch for rows those merges add
  (lizard, rimone_dl when downloaded, cholecinstanceseg reject), raw release of verified groups, then v9.1 (extension 3,
  MSV round, V9_READY / V9_TRAIN_GO) and retrain under rule T3-data.
- Open user decisions: section 6 follow-ups (disclosure, purging base64 images from transcripts, a repo-level copy of
  the guard); CORN-Pro grant e-mail (condition 3b). User downloads and e-mails pending as in the 05:00 section.

## State on 2026-12-01 05:00 (read this first)

- Candidates (dev = public-dev aggregate, compliance 2 (e); MSV = our own validation):
  - Track 3: kd_t3_08b_v9pre (dev 0.3006, MSV v1cu_f 0.6872) ~ sft_t3_08b_v9pre (0.3010, 0.6750); v9-data 0.8B runs
    are ~1.4 points lower on dev (sft v9 0.2862, seed 2 0.2884, kd v9 0.2847) though better on MSV. A v9pre seed-2 SFT
    (sft_t3_08b_v9pre_s2, GPU 0, scratch/coordinator/jobs/seed2_v9pre.sh) checks whether 0.301 was a high draw.
  - Track 2: sft_t2_9b_v9pre (dev 0.3486) ~ sft_t2_9b_v9 (0.3437; much better orthopedics and pathology).
- LEDGER STAMPS ARE HUMAN-ONLY (permission system, 2026-11-30): agents never write approvals; the user runs
  tools/stamp_ledger_rows.py (dry run by default; --write; --ratify for rows agents stamped earlier on the user's chat
  approvals). Plan every intake as: register (rows pending) -> merge on registry-v1 -> user stamps -> build.
  User-stamped so far: microsegnet_prostate, pfus1_pelvic_floor, cystoscopy_videos_lesions, african_fetal_planes,
  focus_fetal_heart, fetal_head_biometry (2259915).
- Scratch moved (the old session scratchpad must not be used): reference copies in /home/prachh/work/mmbu/scratch/refcache
  (cached Zenodo JSON, Kaggle rules, HF listings, chain scripts, v6jobs/common.sh), agents' scratch in
  /home/prachh/work/mmbu/scratch/agents, coordinator jobs in /home/prachh/work/mmbu/scratch/coordinator/jobs.
- Running: workflow mmbu-resume-1201 (wf_2995cd11-ffd): resumes the intake builders the usage limits stopped (APTOS /
  RIM-ONE, FIVES / PALM / OCTID / OCT5k, CORN-Pro / Messidor-2, EndoVis 2017, Lizard, HPA / EMPIAR, RxRx1, BiCervi / NPC /
  bony labyrinth, BUSI + 4 ENT) in their existing worktrees, builds the six user-stamped round-3 entries, and verifies
  every built branch (misc, SARS-CoV-2 CT, SAGES CVS, EndoVis 2018 included).
- Next: merge verified branches through integration worktrees (init.sh each), collect pending and agent-stamped rows,
  give the user ONE stamp/ratify command, build what the stamps unblock, then v9.1 = extension 3 (KEEP_OLD_IMAGES=1
  rules, MSV round, V9_READY / V9_TRAIN_GO) and retrain; decide the v9.1 base mixture (v9pre vs v9) from the seed check.
- Open user decisions: UT-EndoMRI (custom NC user agreement; D2-000..037 guard), fetal_planes_organs x2 (expert-mask
  condition unverified), GynSurg redistribution_ok -> false, EVISAN (drop / merged class / audit), CholecInstanceSeg
  scope and exclusion, EndoVis KBD test reference set or keep conservative holds, PENGWIN / crossMoDA (recommend skip).
  User downloads pending: SUN colonoscopy, 5K+ CT password, BAGLS-RT, HtHB data.zip, Cataract-1K (Synapse client),
  OCTA-500 (password e-mail), optional ACOUSLIC-AI (docs/manual_downloads_round4_2026-11-30.md section E).
  jvv7/mmbu-user is still PUBLIC and holds no-redistribution data: the user must make it private.

## State on 2026-10-18 (afternoon)

- Evaluation sets: MSV v1-cu (7,539 items, primary ID set); MSV-Hard v1-cu = `msv/v1cu/items_hard.jsonl` (4,588 label
  items solved by <=1 of 6 panel models + 1,569 detection items; panel acc 0.073-0.148). Extra item sets:
  msv/v1cu_cholec80 (CVS), msv/v1cu_cholec80_pt (phase/tool), msv/v1cu_tsct (when built).
- Scores (v1-cu / Hard): MVP-2B full 0.703 / 0.693, MVP-2B clean 0.310 / 0.281; Track 2 T_base 9B: Base packaged
  0.153 / 0.079, instruct packaged 0.157 / 0.082, Base stock 0.153 / 0.085, instruct stock (thinking) 0.131 / 0.069.
  -> Track 2 base = Qwen3.5-9B instruct.
- Running jobs (detached; logs under /home/prachh/work/mmbu/logs):
  - `sft_sft_t3_4b_v2b.log`: Qwen3.5-4B instruct SFT on sft/v2b/full.jsonl (274,467 samples), GPUs 1,2,7, 2 epochs.
  - `sft_sft_t2_9b_v2b.log`: Qwen3.5-9B instruct SFT (ZeRO-3), GPUs 0,5,6, 2 epochs, checkpoints every 500 steps.
  - `grpo_grpo_t3_2b_v1.log` (outer: grpo_pilot_v1b.outer.log): GRPO pilot on the 2B MVP, GPUs 3,4, 300 steps,
    rl/rl_v1.jsonl (4,292 prompts, pass band 1..6/8). First attempt crashed at step 58 (vLLM mm cache assert) ->
    train/grpo.sh now passes --vllm_mm_processor_cache_gb 0.
  - `download_lidc.log` (LIDC-IDRI, 133 GB, TCIA); `tsct_pipeline.log` (TotalSegmentator CT with +1,139 cases);
    `check_b2rest.log` (MSD Task01 / Task03 adapter checks).
- Data held: NIH CXR14 + CheXmask caches verified but OUT of training (and NIH raw held) pending the user's decision
  on reference-only hashing of ChestX-Det test + NIH official test images. Duke breast MRI allowlist ready (149.8 GB)
  -> download after TS-CT / MSD raw releases (400 GB raw cap).
- Ledger: 14 pending rows: 10 MSV-OOD entries (recommend approve 8; reject par_prostate_wsi_* x2), KiTS23 x2
  (academic waiver vs for-profit affiliation: user), Duke 2D/3D FGT (documentation / split holds).

## Decisions Made (2026-10-18)

- cholec80_phase / cholec80_tool approved (26-video Cholec80 policy); cholecseg8k keeps the CAMMA split.
- Kather 2016 stays excluded; whole-group dedup kept everywhere (hit statistics never drive data decisions).
- TS-CT v2.0.1 test ids confirmed from the v2.0.1 meta.csv (range read, logged).
- León NCCT registered tier B (stricter research-only reading); PAR prostate WSIs not worth MSV-OOD.
- Metadata reward fixed: multi-valued medical_domain compared as a set (Jaccard); it caused 1,367 of 1,372
  "never perfect" metadata prompts.

## Blockers / Risks (2026-10-18; historical: the open items now are in the 2026-12-16 state at the top)

- Organizer Q1 (training on datasets that overlap MMBU sources) decides full vs clean (0.70 vs 0.31 on MSV v1-cu);
  the email is unsent; office hours Thursdays.
- Human-only downloads: UCSF-PDGM, UPENN-GBM (Aspera), BraTS 2021 (Synapse), IDRiD, BRACS, Lizard.
- No ANTHROPIC_API_KEY use until ~mid-November (anchor gate, Sonnet calibration, Paperclip deferred).

## Next Session Startup

1. Read `CLAUDE.md` and `docs/compliance.md`.
2. Read `feature_list.json` and `progress.md`.
3. Review this handoff, starting with the state of 2026-12-17 at the top. No MMBU job runs (checked 2026-12-17 19:20):
   the v9.4 chain, its evaluation and both gates are finished, and P-6 ended with the second decision (2026-12-17
   16:55). Follow that state's 'Keep for audits and re-checks' list.
4. Run `./init.sh` before editing.

## Update 2026-10-19 01:30
- Running: sft_t3_4b_v4 (GPUs 2,3, ~03:45), sft_t2_9b_v4 (4,5,6, ~04:15); 2B v4 eval chain (logs/chain_eval_2b_v4.log);
  registry workflows mmbu-register-batch1 / -batch1b; agents: KiTS23 adapter, Lung-PET-CT-Dx adapter, 4B prune + KD.
- Next: compare sft_t3_2b_v4 vs sft_t3_2b_v3a / MVP on msv/v1cu/items_f.jsonl, items_hard_f.jsonl, msv/new_v2 and
  Pass-2 metadata (fields + rationale instructions); evaluate 4B v4 and 9B v4 the same way; regenerate the ledger
  for the new registry batch and ask the user to approve it; KiTS23 / Lung-PET-CT-Dx / SAR-RARP50 compaction +
  shards -> v5; GRPO (v1 recipe) on the best 2B SFT.

## Update 2026-10-19 (organizer clarification)
- Source datasets allowed with disclosure (official TRAINING splits). Submission data = shards v5 built with
  train_official_splits [train] (excludes official-val records) after workflow mmbu-data-batch6 finishes; regenerate
  docs/training_data_inventory.{csv,md} from the v5 manifests with tools/training_inventory.py; retrain 2B / 4B
  (+ prune/KD) / 9B on v5; v4 checkpoints are research only.

## Recommended Next Step (2026-10-18; historical: the current next step is the immediate goal under Current Objective)

- GRPO pilot done -> `package.fp32_from_zero` ran in the pilot script -> export + `eval/eval_checkpoint.sh
  grpo_t3_2b_v1 <gpu> /home/prachh/work/mmbu/msv/v1cu/items.jsonl Qwen/Qwen3.5-2B v1cu` and the Hard subset; compare
  with mvp_t3_2b_full via `eval.pilot_report` (paired bootstrap).
- Rollouts for rl/parts_b (pool remainder, 16,052 prompts; pass_rate.py now stores completions and the fixed
  metadata reward) -> GRPO v2 on the full pool.
- 4B SFT done -> export WITHOUT --track (4.54B > Track 3 limit) and evaluate as the KD teacher / T3-L2 reference.
- Shards v3 = v2 + TS-CT (expanded) + MSD01/03 + LIDC + Duke (+ NIH/CheXmask if approved) -> SFT v2 2B.

## Update 2026-10-31 (after the weekly usage limit, 2026-10-25 -> 10-31)
- Data: shards v6 = 206 datasets (official TRAINING splits only; /home/prachh/work/mmbu/v6, SFT rows
  /home/prachh/work/mmbu/sft/v6/full.jsonl, inventory docs/training_data_inventory.*). Shard rounds now select datasets
  with data_engine.compact.usable_cache() (not 'verified': stale-code caches of released groups are what every round
  reads). New since v5: deepdrid x6, prostate_aec, puma x3, olives x8 (diagnosis entries at 0.5), ribfrac x2, migs x3,
  bcss, nucls, tcga_ut, pediatric_ct_seg, msd_task03_liver, deeplesion_lesion.
- Models on v6 (MSV v1-cu_f / Hard_f): 2B SFT 0.716 / 0.703; 9B 0.733 / 0.720 (Track 2 candidate); 0.8B SFT 0.690 /
  0.673. KD with the 9B v5 teacher hurt datasets new in v6 by 23-27 points -> re-running KD for 4B (pruned), 0.8B and
  2B with the 9B v6 teacher (scratchpad v6jobs/chain_kd96.sh, logs/chain_kd96.log), then MSV-OOD v1 evals of all
  candidates + stock bases (v6jobs/chain_ood.sh -> logs/chain_ood.log OOD-DONE; items msv/ood_v1, 328 + 200 meta).
- Track 3 decision depends on alpha AND on MSV-OOD: on MSV the 0.8B wins for alpha > ~0.037, the 2B for 0.026-0.037, the
  pruned 4B below. Compare kd96_t3_{08b,2b,4b_6912}_v6 on ood_v1 + v1cu_f + new_v5 (paired bootstrap).
- Running workflows: mmbu-data-aspera (MLL, RHUH-GBM, BraTS 2021 + crosswalk, UCSF-PDGM, UPENN-GBM; downloads for the
  first three done), mmbu-register-verify3 (8 registry groups). Then: regenerate the ledger
  (uv run python -m data_engine.registry.ledger) and ask the user to approve registry batch 3 (~40 entries; recommend
  rejecting bcn20000 and luna16_lungs) + download-route re-approvals (AML-LMU / Osteosarcoma via TCIA PathDB, CATCH via
  IDC/PathDB) + optional DeepDRiD fundus dedup calibration.
- Known: init.sh fails on tests/test_bone_marrow_cytomorphology_mll_adapter.py until the aspera workflow finishes the
  MLL adapter (partial work from the interrupted run).
- Tools: IBM aspera-cli 4.28.0 at /home/prachh/work/tools/aspera-cli (sha256 checked); data_engine.fetchers.aspera_fetch
  (TCIA Faspex host only, approved refs only; 'tcia'-labelled Faspex refs are routed to it).

## Update 2026-11-27 02:10 (v8 data built; training on hold for the team's manual datasets)
- Data: v8 = v7 + 26 batch-4 entries + extension 1 (ARCADE x2, Duke 2D FGT at scale 0.5, Red Lesion):
  282 datasets, 632,249 samples (/home/prachh/work/mmbu/v8, sft/v8/full.jsonl, V8_READY = 632249; mixture
  v8/mixture_v8.yaml: official Pass-2 format only, size line 0, dihedral 0.3, pad 0.1, pre-resize 0.1). 10 reference
  sets (arcade_test installed 2026-11-27, commit b5424e8). Inventory docs/training_data_inventory.* is current.
- Extension 2 (after the team's drops): `v8/extend_v8.sh <extra2.txt> [new_ref.npz]`, then
  `msv_v8.py id <extra2.txt> datasets_v8x.txt <out> v8x`, `msv_filter.py`, `msv_xcheck_v8.py`, gates, V8_READY
  (data agent af690d6312d44d12f knows the scripts). Candidates: the manual-drop datasets (watcher on 11 folders,
  scratchpad watch_drops.sh; ingest = `data_engine.download --local <entry>` -> review <archive>.members.txt -> set
  fetch_config extract.manual_reviewed true -> extract -> adapter -> check -> compact --verify), LLD-MMRI (split .txt
  files from the team), HPA (only after the user's dedup decision).
- Training: chain scratchpad v8jobs/chain_v8b.sh (NOT started) waits for a hand-written v8/V8_TRAIN_GO holding the
  final sample count: 9B v8 on >= 3 free GPUs, 0.8B v8 on GPU 0, then KD kd98 <- 9B v8. Write V8_TRAIN_GO only after
  extension 2 passes its gates (user: v8 training waits for the manual datasets).
- Running: KD kd97_t3_08b_v7 on GPU 0 (ends ~03:00) -> chain_v7 stage C export + official eval -> rotation probe
  (rotation_kd97_wait.sh; gate: canonical within ~1 point of kd96 0.6707). Results: logs/chain_v7.log.
- Latest official dev bases (0.8T + 0.2C): v7 0.8B SFT 0.2822; 9B v7 0.3366.
- Open for the user: HPA composite-render dedup (widen the approved image scope, accept, or drop HPA); Kather 2016
  (6e); permission e-mails 1-6; Step-1 form (due 2026-12-10); organizer Q1/Q2. Whole-group dedup stays (decision
  2026-10-18). Model licence CC BY-NC-SA 4.0 (2026-11-27).
