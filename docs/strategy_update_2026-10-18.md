# Strategy update: MMBU Discord insights through Oct 16 (2026-10-18)

Status: **approved by the user on 2026-10-18** (folded into MMBU_PLAN.md section 11). It supplements `docs/strategy_update_2026-10-11.md` (approved, folded into
MMBU_PLAN.md section 11); nothing below abandons existing work.

Evidence levels:
- **[O] Organizer statement**: relayed by the user from the Discord transcript through Oct 16; not independently
  verified and not a complete statement of the rules.
- **[P] Participant report**: unverified.
- **[V] Verified by us**: checked on 2026-10-18 from primary sources (URLs at the end).
- **[C] Our conclusion or interpretation.**
- **Not located**: items we looked for but could not find. We have no Discord access from this environment.

## 1. What is new since the Oct 11 update
**[O] Organizer statements**
1. Participants receive an MMBU subset for benchmarking, not training datasets (unchanged).
2. Paperclip is recommended for curation and OctoMed (Microsoft) for data recipes (unchanged).
   - On Oct 10 the Dataset Builder was "not live", estimated about two weeks; the CLI "should" work. This was an estimate,
     not a launch date.
3. Each team member may have their own Paperclip account (unchanged).
4. **Office hours (new):** Thursdays, alternating 9am and 6pm, labelled "PST". The Oct 15 announcement said 6pm. A
   recurring Google Meet link was shared.
   - Purpose as described: questions and clarifications, collaboration, sharing ideas, and possibly presenting
     approaches for feedback in the future.
5. **Notes and recordings (new):**
   - The Oct 9 Paperclip demo was to be recorded and shared.
   - On Oct 16 the organizer said important main points and clarifications from office hours would be shared, with
     transcripts or notes planned later.
6. Access problems go to support@mmbu.ai.

**[P] Participant reports (unchanged):**
- `paperclip extraction list` returned "Not Found" on v0.7.106, and the account showed `dataCuration: false`.
- Participants could not find Dataset Builder in the CLI or docs.
- A redeemed code showed "Unlimited" rather than "Pro".
- One participant proposed a 20-row pilot.
- One team described its own segmentation / domain-adaptation project.

**[V] Verified on 2026-10-18 (Paperclip changelog)**
- Development continued after the Oct 9 demo, from 0.7.107 (Oct 6) to 0.7.127 (Oct 15). Additions:
  - CSV export of datasets (0.7.112);
  - `paperclip extraction add-column / delete-column` (0.7.117-0.7.118);
  - a "Comprehensive Dataset Builder" that runs a staged plan with user approval between stages (0.7.123-0.7.124);
  - pilot results with search precision/recall and coverage checks (0.7.122);
  - a methodology paragraph recording search terms, counts and filters (0.7.125-0.7.127).
- No entry mentions general availability, rollout, or the per-account Data Curation flag. No `extraction list`
  subcommand appears in any entry.
- **Not located:** the Oct 9 demo recording, and any published office-hours clarifications, notes or transcripts.
  We treat them as not yet available to us.

## 2. Assumptions in our plan that need correcting [C]
1. **"Rulings arrive by email with needed-by dates."** The organizer email is still unsent (as of Oct 18), and Q1's
   needed-by date (Oct 20) is now. Office hours are a second, faster channel. Bring the decisive questions to the next
   session, phrased generically because answers are shared with all teams, and still send the email for a written
   record. Log every answer with its date and scope in `docs/office_hours_log.md`.
2. **"Paperclip curation is unavailable."** That is no longer certain. The Dataset Builder is shipping in the client,
   but our account access is unverified. When the user starts using Paperclip (deferred to about mid-November):
   - first check the account's `dataCuration` flag and plan;
   - then run a 20-row discovery pilot.

   An unreleased feature and a missing account flag are different failures; tell them apart before escalating.
   Paperclip remains off the critical path, and the ToS restriction on training with Output still needs written
   clarification (email Q12).
3. **"The MSV grounded items match the hidden-set distribution."** This is our own correction, found on Oct 18.
   - MSV v0/v1 picked a random box (or the alphabetically first detection target) per multi-label record. That makes
     the grounded items common-class heavy, whereas the hidden set appears to sample per answer class (about 30 cases
     per answer).
   - The rebalanced training shards render the rarest class, so the SFT-MVP looked 0.057 worse than the pilot on
     v0 items, all of it in box-grounded, mask-grounded and detection items.
   - The MSV builder is now class-uniform; `msv/v1cu` is rebuilding and both models will be re-scored.
   - Comparisons on v0 items stay valid as relative comparisons of the pilots (A/B/C/A′), which shared training data.
4. **"Curation is one person's job."** Individual accounts are allowed, so any distributed curation, whether in
   Paperclip or manual, must produce the same artefacts:
   - a registry YAML (schema plus `data_engine/registry/validate.py`);
   - a ledger row with primary-source licence terms and a terms hash;
   - provenance for every label;
   - the guard checks (denylist, quarantine);
   - a verified adapter, compact cache and dedup.

   Spreadsheets or Paperclip CSVs are only lead lists until they pass that path. `docs/dataset_spec.md` summarizes this
   shared specification.
5. **"Office hours are only for questions."** They may later host approach presentations. Do not assume that is a
   formal or guaranteed part of office hours. Share only generic descriptions: competitive specifics stay internal,
   and dev-set analysis is never shared.

## 3. What proceeds now without Paperclip [C]
- **Coverage:**
  - adapters for NIH ChestX-ray14, TotalSegmentator CT and CheXmask (batch 4, running);
  - the Cholec80-CVS download (videos 1-40 only; videos 41-80 never written to disk), then adapters;
  - compaction, verification and raw release for each batch;
  - streaming the remaining automatable large sets under the 400 GB raw cap (LIDC 133 GB, Lung-PET-CT-Dx 127 GB,
    DeepLesion 238 GB, UCSF-PDGM 142 GB, Duke breast MRI 368 GB);
  - shards v3.
- **Evaluation:**
  - MSV v1-cu (class-uniform) becomes the primary in-distribution set;
  - re-score the pilot and both SFT-MVPs on it;
  - re-derive MSV-Hard on v1-cu items;
  - build MSV-OOD part (a) from datasets released after 2026-06-04 (planned, not yet built), since the "unseen" slice is
    no longer unseen for the MVP.
- **Training:**
  - Track 3 base = Qwen3.5-2B instruct (pilot evidence);
  - SFT v2 ablations: partial mix of projected rationales (about 25%), and OctoMed-style rejection-sampled rationales
    generated by our own Qwen3.5 models;
  - GRPO pilot on the MVP with deterministic rewards;
  - Track 2: measure T_base for the 9B Base and instruct on MSV-Hard under symmetric packaging, then SFT-MVP 9B
    (base lock Oct 30; instruct by default without a ruling).
- **Unchanged and still deferred:**
  - the anchor gate and Sonnet calibration (the user will use the API key in about a month);
  - Paperclip (same timing);
  - the human-only downloads (Aspera: UPENN-GBM, Bone-Marrow MLL, AML-LMU, C-NMC; IEEE login: IDRiD; registrations:
    BRACS, Lizard).

## 4. Highest-impact questions for office hours [C]
Ask them generically, since answers are broadcast to all teams. Ranked by how much the answer changes our work:
1. **Training on public datasets that overlap MMBU sources**, including non-commercial / hidden-only ones (official
   train/val splits, dedup against the public benchmark subset, full disclosure). Is that permitted? Our pilots make
   this decisive for any team.
2. **The benchmarking subset:**
   - Is it the existing public dev set or a new release, and when?
   - Which uses are permitted: decontamination hashing, aggregate statistics, judge-scored reporting, checkpoint
     selection?
3. **Evaluation harness specifics:**
   - Pass-1/Pass-2 prompts and output schema (tags or JSON).
   - Inference engine, `max_new_tokens`, thinking mode.
   - Whether our repo's chat template and generation config are honoured.
   - The image frame for pixel boxes, and how mask-grounded multi-label answers are judged.
4. **Parameter counting and Track 2 base:**
   - How P is counted (tied embeddings, MTP heads, strict 4.0e9).
   - Whether a vendor `-Base` checkpoint is an acceptable Track 2 base.
   - How T_base is run.
5. **Paperclip:**
   - Is the Dataset Builder rolled out to challenge accounts, and how is Data Curation enabled?
   - Does the ToS ban on training with Output apply to datasets merely discovered with it and downloaded from their
     original sources?
6. **Logistics:** submission deadline and time zone, designation mechanics, when the model must be public, when α is
   announced.

Before each session:
- check the latest announcement for the date, time and calendar time zone ("PST" vs PDT in October);
- bring the two-minute brief (section 6);
- afterwards, log answers with their date and scope, and mark verbal answers "not confirmed in writing" until they
  are.

## 5. Updated data and experimentation plan (next two weeks) [C]
| Priority | Work | Depends on |
|---|---|---|
| 1 | Re-score the pilot and SFT-MVPs on MSV v1-cu; decide whether the rebalanced planner stays | MSV v1-cu build (running) |
| 2 | Coverage batch 4 (NIH, TotalSegmentator CT, CheXmask) and Cholec80-CVS → shards v3 | adapters (running), download (running) |
| 3 | Office-hours questions Q1-Q3 (next Thursday session) and the organizer email | user |
| 4 | Track 2 T_base measurement (9B Base vs instruct, MSV-Hard, symmetric packaging) | GPU time |
| 5 | GRPO pilot on the 2B MVP (deterministic rewards, pass-rate-filtered prompts) | GPU time |
| 6 | SFT v2 ablations: 25% projected rationales; rejection-sampled Qwen rationales | GPU time |
| 7 | MSV-OOD (a): datasets released after 2026-06-04; licence review → registry → MSV only | user licence approvals |
| 8 | Large-set streaming (LIDC, Lung-PET-CT-Dx, DeepLesion, UCSF-PDGM) under the raw cap | disk, raw releases |

**GPU time is the binding constraint for items 4-6.** The node's GPUs currently carry the user's other jobs at about
94% compute; heavy training needs an allocation decision.

## 6. Two-minute office-hours brief (generic, safe to say aloud)
- **Task:** open-ended biomedical image understanding (classification, region-grounded classification, detection,
  image-only metadata) with small open models (Track 3) and domain adaptation (Track 2).
- **Data approach:**
  - We curate public biomedical datasets ourselves, using official train/val splits only.
  - Licences are reviewed per dataset in a ledger, and every label has provenance.
  - Benchmarks, including the public MMBU subset, are kept out of training.
  - Training images are perceptual-hash deduplicated against all public benchmarks.
- **Training approach:** supervised fine-tuning on task-shaped data built from native dataset labels, then
  reinforcement learning with deterministic rewards; nothing benchmark-derived in training.
- **What we need from the organizers:** the questions in section 4.
- **Do not share:**
  - pilot numbers;
  - coverage counts or dataset lists;
  - dev-set statistics;
  - the class-uniform finding;
  - any detail of the MSV construction.

## Appendix: draft escalation to support@mmbu.ai (NOT SENT; fill in after our own test)
Subject: Paperclip Data Curation access for MMBU team [TEAM NAME]

Hi, we are team [TEAM NAME]. We redeemed the challenge code on [DATE]; the account shows plan "[PLAN]". With Paperclip
CLI [VERSION] (installed via [METHOD]), `paperclip [COMMAND]` returns "[EXACT OUTPUT]" at [TIMESTAMP, TZ], and the
account reports `dataCuration: [VALUE]`. Could you enable Data Curation / the Dataset Builder for our team's accounts
([ACCOUNT EMAILS]), or tell us when it will be available? Thank you.

## Sources
- https://paperclip.gxl.ai/changelog (entries 0.7.107-0.7.127, Oct 6-15, 2026)
- `docs/strategy_update_2026-10-11.md` (earlier verified facts and sources)
