# Dataset specification for curation (shared by all team members and tools)

Any curation effort, whether by hand, with a coding agent, or with Paperclip on an individual account, produces the
same artefacts. Spreadsheets, Paperclip CSVs and paper lists are **lead lists** until they pass the path below; nothing
reaches training any other way. Binding rules: `docs/compliance.md`.

## 1. Lead record (anything a curator proposes)
Dataset name, primary URL (the publisher's own page, never a re-host or mirror), paper DOI, modality, task types
(classification / mask / box / detection), label space, licence text as published, official splits, and who found it
with which tool.

Leads are checked against `configs/denylist.yaml` before any further work. Denied sources (MMBU dev, GMAI-MMBench,
Micro-Bench/uBench, MicroVQA, BIOMEDICA eval sets, OmniMedVQA, `nirschl-lab/*`, `ryandcunha/*`, listed mirrors) are
dropped immediately.

## 2. Registry entry (`data_engine/registry/datasets/<id>.yaml`)
- **One YAML = one label space** (one `options_name`). Split multi-attribute datasets with
  `data_engine/registry/split_spaces.py`.
- **Required fields:** `id, name, source (url, paper, download refs, download_group), license (tier A/B/C, terms, url,
  redistribution/derivatives/commercial flags, generator), split (official, use, group_key), tasks, labels, question
  (options_name, context), metadata, adapter, mmbu_source_risk`.
- **Labels:** `native` is the verbatim string in the dataset's files, with cosmetic cleanup only; never merge or split
  classes. Also give `target`, optional `renderings`/`synonyms`, and `provenance` (file or URL) for every label.
- **Metadata card:** values come from the paper taxonomy (`data_engine/registry/taxonomy.yaml`), each with provenance.
  Pass 2 is judged leniently, but a broader value does not count (organizer e-mail of 2026-12-04), so each field takes
  the most specific value that the source documents and the paper's vocabulary supports:
  - **Specimen:** human sections, tissue microarrays and ex vivo specimens are `human tissue`; blood, bone marrow,
    cervical and semen smears are `human smear`; wet semen preparations and urine are `human fluid` (paper section 3.3).
    In vivo imaging and cultured human cells keep `homo sapiens`, and other organisms keep the organism name.
  - **Body part:** use the organ when every image shows one documented organ (`lung` for lung CT, not `chest`), and
    `breast tissue` for breast histopathology (paper Fig. 3d).
  - **Medical domain:** use `gynecology` for gynecologic sources; `obstetrics & gynecology` is kept for obstetric ones.
  - When a card's value is narrowed later, the reason goes in `metadata.specificity_provenance`.
    `tests/test_metadata_specificity.py` checks these rules.
- **Context sentence:** follows MMBU rules (specimen, modality, stain or contrast, preparation, site) and never names
  a disease.
- **Validate** with `uv run python -m data_engine.registry.validate` and `uv run python -m data_engine.registry.qa`.

## 3. Licence ledger row (`docs/license_ledger.csv`)
Generated with `uv run python -m data_engine.registry.ledger`.
- **Approval:** a human approves each row (status, approver, date). The terms hash locks the licence fields, so any
  change clears the approval.
- **Tiers:** A = CC0/BY/MIT/Apache, usable. B = NC/NC-SA, usable. C = ND, no redistribution, unclear, competition-only
  or credentialed: blocked without written permission.
- **Generated text:** text produced by GPT or other closed models is recorded in `generator` and disclosed.

## 4. Download, adapter and verification
1. `uv run python -m data_engine.download <id>` downloads only from an approved row, the allowlisted hosts and the
   registry refs.
   - Official test material is never extracted (`fetch_config.yaml` → `<group>.extract.exclude`) or opened.
   - Raw files stay under `/home/prachh/work/mmbu/raw/`.
2. Write the adapter: set `adapter_args`, or write a custom module (`data_engine/adapters/custom/<group>.py`).
   - Official splits map to train/val/test, and test items are skipped before any read.
   - Groups are patients, videos or slides.
   - Patients shared with another entry use `holdout_namespace`.
3. Check with `uv run python -m data_engine.adapters.check <id> --sheet` (records per split and class, unknown labels)
   and view the contact sheet.
4. Cache and verify with `uv run python -m data_engine.compact <id>` then `--verify`. Raw is released only for fully
   verified groups (standing user OK).

## 5. Use
- **Shards:** `data_engine.build_shards` dedups every training image against all reference sets (whole group dropped
  on a hit) and samples class-uniformly.
- **MSV items:** come from the group-hash holdout only.
- **Provenance:** every sample keeps `dataset_id`, `relpath`, `group` and `mmbu_source_risk`.

## 6. Quality criteria (an entry is usable when)
- Every registry class is present in the adapter output or its absence is explained.
- There are no unknown labels and no test material.
- The contact sheet shows correct labels, boxes and masks.
- Holdout groups never overlap training groups, within the entry and across entries that share patients.
- The compact cache verifies against raw.
- `./init.sh` passes.

## 7. Small pilot first
Before curating at volume (any tool), run a pilot of about 20 rows or one dataset end to end through sections 1-6:
access, output structure, label fidelity, licence evidence and task relevance. Scale only after the pilot passes.
