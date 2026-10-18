# Strategy update: MMBU Discord insights, OctoMed and Paperclip (2026-10-11)

Status: **approved by the user on 2026-10-11** and folded into MMBU_PLAN.md section 12.

Evidence levels used below:
- **[O] Organizer statement**, as relayed in the Discord summary the user supplied (not independently verified).
- **[P] Participant report** from the same discussion (unverified).
- **[V] Verified by us** on 2026-10-11 from primary sources (URLs at the end). WebSearch quota was exhausted, so
  Discord, YouTube and social media were not searched.
- **[C] Our conclusion.**

## 1. Organizer statements [O]
1. Participants will receive a subset of MMBU for benchmarking, not training datasets.
2. GXL's Paperclip was recommended for dataset curation. Its Dataset Builder was demonstrated on Oct 9 but was not live
   on Oct 10 (about two weeks estimated); the workflow "should still be possible through the CLI".
3. Each team member may have their own Paperclip account.
4. "OctoMed by Microsoft" was recommended for learning about training-data recipes.
5. A recording of the Oct 9 demo was promised.
6. Escalation address: support@mmbu.ai.

## 2. Participant reports [P] (unverified)
1. Paperclip CLI v0.7.106: `paperclip extraction list` returned "Not Found"; the account showed `dataCuration: false`.
2. Another participant found no Dataset Builder in the CLI or the documentation.
3. Redeeming the challenge code gave one participant an "Unlimited" subscription instead of "Pro"; another lacked
   curation access despite redeeming the Pro code.
4. A participant proposed a 20-row test before larger-scale processing.
5. One team described its own cancer-segmentation / domain-adaptation plan (their project, not a requirement).

## 3. What we verified [V]
**Paperclip** (GXL = Generative Expert Labs, Inc., a Stanford spin-out):
- A literature tool: an agent-native filesystem over full-text papers (PMC, arXiv, bioRxiv/medRxiv, OpenAlex,
  FDA, ClinicalTrials.gov, patents, UniProt, PDB, ChEMBL). It can browse PMC figures and answer questions about
  them. It does not index dataset repositories (Zenodo, Kaggle, Hugging Face, TCIA).
- The changelog calls the curation feature **"Data Curation"** (`paperclip extraction start/read/write/estimate/
  checkpoint`), gated **per user** by a feature flag. Outputs are a grid with per-row sources, versioned CSV
  checkpoints and figure ZIPs with manifests; the default cap is 100 rows. No `extraction list` subcommand exists, and
  the docs (v0.7.106) do not mention the feature. This is consistent with participant reports 1-2.
- Invite codes grant a "free unlimited plan" (changelog 0.7.35), consistent with report 3; plan level and the
  curation flag are separate.
- **Terms of Service (updated 2026-03-09):** users may not use "the Services…, documentation, Input or Output to train,
  improve or have trained or improved an AI model"; no research exception was found. GXL may train on user content
  unless the user opts out.
- The installer uses `pip3` (conflicts with our uv-only rule); an MCP endpoint needs no install.
- No public record of the Oct 9 demo was found. mmbu.ai has no website (DNS lookup failed); the email may still work.

**OctoMed** ("OctoMed: Data Recipes for State-of-the-Art Multimodal Medical Reasoning", UW-Madison + Microsoft
Research, arXiv:2511.23269, Nov 2025; weights OctoMed-7B on Qwen2.5-VL-7B, 4B/8B/32B on Qwen3-VL, tagged Apache-2.0):
- 8.1M instances (3.7M vision-language, 494k images) from multiple-choice QA, classification datasets (MedMNIST
  subsets, PAD-UFES-20, APTOS, Messidor-2, BCSS, Kaggle Brain Tumor, ...) and free-form data.
- Reasoning traces distilled from **GPT-4o** (all multimodal data) and **DeepSeek-R1** (text): 16 samples per question,
  only correct answers kept (rejection sampling). Difficulty filtering only sped up early training, so they trained
  unfiltered. Class-balanced sampling; exact-byte image dedup and 16-gram text dedup against test sets; SFT only.
- Ablations: mixing all sources is best (+17.7 average) while classification-only data makes the model forget;
  more accepted traces per question help (MedQA 75.2 → 85.0); **direct answers beat reasoning traces on
  classification** (65.5 vs 63.3; Messidor-2 66.3 vs 53.7); SFT is more effective before RL; existing synthetic sets
  (PubMedVision, LLaVA-Med) lowered text and reasoning scores below the base model.
- Released data: 36 per-source repos with GPT-4o traces, uneven licence tags, and test splits plus "zero-shot
  benchmark" collections in the same organization.

## 4. Our conclusions [C]
### Assumptions confirmed (no change needed)
- Training data is ours to source and curate. The data engine (registry, ledger, adapters, compact cache, dedup,
  shards) already does this; nothing waits on organizer data.
- The benchmark stays separate from training. The dev quarantine, the decontamination firewall and the
  prepare_data/MSV reference-set gates already enforce this.
- Small pilots before scaling are already our practice (smoke tests, dry-run builds, 50-sample projection test).
- Our task spec is unchanged (MMBU's classification, box/mask-grounded classification, detection, metadata); another
  team's segmentation plan does not change it.

### Assumptions invalidated or weakened
1. **"An organizer-recommended tool can supply curated training data."** Paperclip is literature-centric, its curation
   feature is gated and capped at 100 rows by default, and its ToS forbids training on its Output. At most it can
   help *discover* datasets (papers that release data), which we then download from the original source under that
   source's licence, and only after written clarification that this use is allowed.
2. **"The MMBU subset for benchmarking is the public dev set we already hold."** Unverified. "Will receive" may mean a
   new release. Any new MMBU subset must be quarantined like dev, hashed into the reference sets, and every shard and
   MSV item re-filtered before further training.
3. **"Longer reasoning traces help everywhere."** OctoMed's own ablation shows direct answers win on
   classification. This supports our short one-sentence rationale for perception tasks and argues against long
   distilled traces there.
4. **"The MSV-Hard panel lacks OctoMed."** Plan section 8 lists OctoMed as a panel model; public weights exist
   (OctoMed-7B), so it can be added.

### Proposed changes
1. **Paperclip: optional, time-boxed discovery aid, not a dependency.**
   - Prerequisites: (a) one team member's account with Data Curation actually enabled, verified rather than inferred
     from the plan name; (b) written confirmation from GXL/organizers that discovering datasets with Paperclip and
     training on the original sources is allowed; (c) use through the MCP endpoint or a uv-managed install, never the
     pip3 installer.
   - Usage: a 20-row pilot whose schema asks only for dataset name, URL, licence, modality, task, label space and
     citation. Every lead enters through `data_engine/guard.py`, the registry and the ledger like any other candidate.
     No Paperclip output (labels, extracted values, figures) ever enters training data. Upload nothing internal (GXL
     may train on queries; opt out).
   - Time-box: at most 2 hours of human time and 2 hours of agent time once access exists. If blocked, email
     support@mmbu.ai with CLI version, exact command, error text, account flags, code type and timestamps.
2. **Adopt OctoMed recipe elements that fit our constraints.**
   - Rejection-sampled self-generated rationales: sample k candidates per item with our own Qwen3.5 models
     (Apache-2.0), keep those whose answer matches the native label (deterministic check), and keep several accepted
     variants per item. This combines with projection sampling (A′) as the rationale generator.
   - Keep short rationales and direct answers for perception tasks; add a no-rationale ablation for classification
     items only where the harness container allows it.
   - Always mix task types (already done); SFT on an instruct base before GRPO (pilot: instruct beat base by +0.013
     in-distribution and +0.028 on unseen datasets); no difficulty filtering at SFT; pass-rate filtering only for
     GRPO prompt selection (already planned: 1/8 to 6/8).
   - **Do not ingest OctoMed's released data**: GPT-4o/DeepSeek-R1 traces conflict with our Qwen-only generation
     rule, licences are uneven, and benchmark-source overlap is likely. Use its source list only as discovery leads:
     APTOS, Messidor-2, BCSS and CoronaHack are already candidates and get normal licence review; MedMNIST is a
     derived, downsampled aggregate, so we prefer its original sources.
3. **Add OctoMed-7B to the MSV-Hard panel** (evaluation only; it is tuned for multiple choice, which is acceptable for a
   "hard item" filter).
4. **Benchmark-subset protocol:** if a new MMBU subset is released, fetch it only through the quarantined dev module
   after confirming the permitted uses, add its hashes to `reference_hashes/`, re-run dedup on shards and MSV, and
   never tune on it.
5. **Organizer email additions** (the user sends the email on 2026-10-12):
   - Q11: Is "a subset of MMBU for benchmarking" the existing mmbu-public dev set or a new release, and which uses
     are permitted?
   - Q12: Does the Paperclip ToS restriction on training with Output apply to datasets discovered with Paperclip and
     downloaded from their original sources, or is there a challenge waiver?
   - Q13: Can Data Curation be enabled for our team's accounts?

### Work that proceeds immediately (no dependency on Paperclip or new rulings)
- Batch-3 compaction, verification and raw release (running); NIH CXR14, TotalSegmentator CT and CheXmask adapters.
- A′: projection retry pass (running), then training and evaluation against A and B on MSV v0 and the unseen set.
- MSV-Hard panel (5 cached models plus OctoMed-7B) on the free GPUs.
- Shards v2 from all verified entries (about 140 so far), then SFT-MVP on the 2B instruct base per the pilot.
- Design of rejection-sampled rationale generation with Qwen3.5 (feeds SFT v2).

## 5. Latest Paperclip check (2026-10-11 evening) [V]
The user notes that the competition sponsors the Paperclip **Pro** plan.
- Newest release is still **0.7.106 (Oct 5)**; nothing has shipped since the Oct 9 demo.
- Data Curation is under active development: editable proposed columns (0.7.103), image and figure columns in dataset
  maps (0.7.104), per-row numbers (0.7.106), and a row limit of **1,000 rows per curation by default** (0.7.102;
  "for more rows, contact cristy@gxl.ai"). An earlier note of a 100-row default was a misreading.
- **Pro ($200/month)** = 10,000 `map` documents/day, 50 corpus-wide `grep`/min, 50 `search`/min and a priority queue.
  No tier lists Data Curation; "data generation" and "commercial use authorization" are Enterprise-only.
- [C] The sponsored Pro plan raises quotas but does not by itself enable Data Curation (a per-account flag) and does
  not lift the ToS restriction on training with Output. Next steps: once a team member redeems the sponsored code,
  check the account's flags (`dataCuration`), ask support@mmbu.ai to enable Data Curation if needed (with the
  reproducible details from section 4), and get Q12 answered in writing before any Paperclip-discovered dataset is used.

## Sources
- Paperclip: https://gxl.ai/blog/gxl-generative-expert-labs/ · https://paperclip.gxl.ai · https://gxl.ai/paperclip ·
  https://paperclip.gxl.ai/docs · https://paperclip.gxl.ai/changelog · https://paperclip.gxl.ai/install.sh ·
  https://github.com/GXL-ai/paperclip · https://gxl.ai/terms-of-service · https://gxl.ai/privacy-notice
- OctoMed: https://arxiv.org/abs/2511.23269 · https://arxiv.org/html/2511.23269v1 · https://huggingface.co/OctoMed ·
  https://huggingface.co/OctoMed/OctoMed-7B · https://huggingface.co/OctoMed/OctoMed-4B
