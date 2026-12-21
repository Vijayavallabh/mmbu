"""DRAFTS of the planned X_P package texts (README.md, MMBU_EVAL.md, TRAINING_DATA.md, mmbu_eval.yaml) for review before
packaging (the user, 2026-12-20: "write the MoE model card and MMBU_EVAL.md now"). CPU only, no dev data, no GPU.

Rendered by the package code's MoE path (package.model_card.moe_card_head, package.submission._render_md_moe), from what
exists before the final weights do:
- the pruned model the heals start from (run 1 cut to 72 routed experts per layer by tools/moe/prune_experts.py slice):
  its config.json, tensor names and census give the expert geometry, the heal's trainable count and the pruned total;
  its census with the planned ASCII vocabulary reduction (127,961 rows, as rc5's trim) gives the planned counts,
  marked as planned;
- the base snapshot (Qwen/Qwen3.6-35B-A3B @345d467b): run 1's trainable count, the base's expert count, the chat
  template and processor comparison, the base licence;
- the keep-set and the selection report (eval_moe/prune_k72) and the template check (eval_moe/packaging);
- the check of the pruned model's experts against the base (package.submission.routed_vs_base with the keep-set), run
  here, or read from --start-check;
- the v9.4 training data (the data of run 1 and of every heal; the pruning's calibration rows come from it too) for the
  data disclosure, with rc5's inputs.
Every value that only the final package can give reads '<<FILL IN AT PACKAGING: ...>>': the recount, the number of heals
averaged, the check of the final weights against the pruned model, the config and tokenizer comparison, the dry runs
and their MoE kernel, the three dev-set examples. Each file starts with a DRAFT line. The texts (without that line) are
checked with package.validate_submission's text checks (yaml, model card, private references, MMBU_EVAL.md sections;
the markers are reported as placeholders). Never a package: package.submission writes the real files from the final
export, and validate_submission --final refuses any marker left.

  uv run --no-sync python -m tools.moe.xp_package_draft --out docs/moe_xp_package_draft --work <scratch dir> \\
      [--start-check <routed_vs_base json>]
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from package import model_card as M
from package import submission as S
from package.param_count import census

WORK = Path("/home/prachh/work/mmbu")
HUB = Path("/home/prachh/work/cache/huggingface/hub")
BASE_ID = "Qwen/Qwen3.6-35B-A3B"
BASE = HUB / "models--Qwen--Qwen3.6-35B-A3B/snapshots/345d467b117d1fd5eda9b879a5988de9ae5f47a7"
PRUNED = WORK / "ckpt" / "q36moe72_v94_xp_base"
PRUNE_WORK = WORK / "eval_moe" / "prune_k72"
TEMPLATE_CHECK = WORK / "eval_moe" / "packaging" / "template_check_v94_200.json"
META = WORK / "sft" / "v94" / "full.meta.jsonl"           # rc5's data inputs (scratch/rc5/rc5_build.sh)
SHARDS = WORK / "v9" / "shards"
TEAM = "Mithrl"
TEXT_GEN = ("part of the question wording comes from paraphrases of our question templates generated with "
            "Qwen/Qwen3.5-35B-A3B-FP8 (Apache-2.0)")
KEPT_ROWS = 127_961                                        # rc5's ASCII trim; addendum 2.3 step 5
MARGIN_RANGES = ["U+0009-U+000D ASCII whitespace", "U+0020-U+007E printable ASCII"]
UNCHANGED_BY_TRIM = ("chat_template.jinja", "preprocessor_config.json")
PLANNED = M.fill(f"these counts and the tokenization statement are planned: the pruned model's census with the planned "
                 f"vocabulary reduction to {KEPT_ROWS:,} rows and rc5's ASCII trim ranges; the final weights' census "
                 "and trim_report.json give them at packaging")
HEADER = ("> **DRAFT, not a package file** (2026-12-20; rendered by `tools/moe/xp_package_draft.py` with the package "
          "code's MoE text): the planned text of the Track-3 MoE package X_P, for review. {what} `package.submission` "
          "writes the real file from the final export, and `validate_submission --final` refuses any marker left.")


def planned_census(c: dict, hidden: int, rows: int) -> dict:
    """The census after the planned vocabulary reduction: the untied input embedding and output projection lose the
    same rows; the routed experts are untouched, so the active count drops as much as the total."""
    out = json.loads(json.dumps(c))
    for comp in ("embedding", "lm_head"):
        old = out["by_component"][comp]
        cut = old - rows * hidden
        if cut < 0 or old % hidden:
            raise SystemExit(f"{comp}: {old} parameters are not rows of {hidden}")
        out["by_component"][comp] -= cut
        out["total"] -= cut
        out["active"] -= cut
    return out


def render(work: Path, start_check: dict | None) -> dict:
    """The four texts, rendered into `work` (with the licence files, so that the card checks run); returns them and
    the check results."""
    import yaml

    from package.validate_submission import MD_SECTIONS, PLACEHOLDER, check_card, check_private, check_yaml

    cfg = json.loads((PRUNED / "config.json").read_text())
    tc = cfg["text_config"]
    c = census(PRUNED)
    if c["moe"]["problems"]:
        raise SystemExit(f"census of {PRUNED}: {c['moe']['problems']}")
    planned = planned_census(c, tc["hidden_size"], KEPT_ROWS)
    keep_doc = S.check_keep(json.loads((PRUNE_WORK / "keep_experts.json").read_text()))
    select = S.select_info(json.loads((PRUNE_WORK / "select_report.json").read_text()), keep_doc)
    template = S.template_check_record(json.loads(TEMPLATE_CHECK.read_text()), PRUNED)
    if start_check is None:
        start_check = S.routed_vs_base(PRUNED, BASE, keep_doc["keep"])
    if start_check["problems"] or start_check["different"] or start_check["identical"] != start_check["compared"]:
        raise SystemExit(f"the pruned model's experts are not the base's: {start_check}")
    moe = S.moe_context(PRUNED, cfg, planned, BASE_ID, BASE, "moe_heal", keep=keep_doc, select=select,
                        heal_start=PRUNED, template_check=template, checks={"start": start_check}, planned=PLANNED)
    trim = {"source_rows": tc["vocab_size"], "kept": KEPT_ROWS, "source_tokens": S.tokenizer_id_count(PRUNED),
            "margin": "ascii", "margin_ranges": MARGIN_RANGES,
            "sliced_tensors": ["model.language_model.embed_tokens.weight", "lm_head.weight"]}
    disc = M.disclosure(M.dataset_rows([META]), M.DEFAULT_INVENTORY, M.DEFAULT_LEDGER, None, SHARDS)
    disc["rows_per_task"] = dict(M.task_rows([META]))
    base_licence = (BASE / "LICENSE").read_bytes()
    ycfg = dict(S.YAML_DEFAULTS, team_name=TEAM)
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    texts = {"TRAINING_DATA.md": M.render_dataset_list(disc, "the MMBU Challenge Track 3 model"),
             "mmbu_eval.yaml": S.render_yaml(ycfg)}
    texts["README.md"] = M.render_card(base=BASE_ID, track=3, team_name=TEAM, params=planned, tied=False, trim=trim,
                                       disc=disc, teacher=None, generators=[TEXT_GEN],
                                       base_license=base_licence.decode("utf-8", errors="replace"),
                                       tokenizer_ids=KEPT_ROWS, moe=moe)
    for name, text in texts.items():
        (work / name).write_text(text)
    S.write_licences(work, base_licence)
    same = {k: v for k, v in (S.compare_with_base(PRUNED, BASE) or {}).items() if k in UNCHANGED_BY_TRIM}
    n_fp32 = sum(1 for _, dt, *_ in S.iter_tensors_of(PRUNED) if dt == "F32")
    texts["MMBU_EVAL.md"] = S.render_md(
        cfg, ycfg, planned, BASE_ID, trim, None, False, n_fp32, same, cfg_dev=None, extra_runs=None,
        image_issue=S.image_limit_issue(S.image_limit(PRUNED, ycfg), None), repo=PRUNED,
        licence=S.licence_line(work, True), trained=None, dev_examples=None, moe=moe)
    (work / "MMBU_EVAL.md").write_text(texts["MMBU_EVAL.md"])
    card_errors, card_warnings, front = check_card(work)
    yaml_errors, yaml_warnings = check_yaml(yaml.safe_load(texts["mmbu_eval.yaml"]), work)
    md = texts["MMBU_EVAL.md"]
    checks = {"yaml": {"errors": yaml_errors, "warnings": yaml_warnings},
              "card": {"errors": card_errors, "warnings": card_warnings, "front_matter": front},
              "private_references": check_private(work),
              "mmbu_eval_sections_missing": [k for k, rx in MD_SECTIONS.items() if not rx.search(md)],
              "markers": {n: sorted({m.group(0).upper() for m in PLACEHOLDER.finditer(t)}) for n, t in texts.items()},
              "fill_markers": {n: t.count("<<FILL IN AT PACKAGING:") for n, t in texts.items()},
              "counts": {"planned_total": planned["total"], "planned_active": planned["active"],
                         "pruned_total": c["total"], "pruned_active": c["active"],
                         "multiplier_active": round((4.66e9 / planned["active"]) ** 0.1, 5)},
              "start_check": {k: v for k, v in start_check.items() if k != "problems"}}
    return {"texts": texts, "checks": checks}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Render DRAFTS of the planned X_P package texts")
    ap.add_argument("--out", type=Path, required=True, help="where the drafts go (e.g. docs/moe_xp_package_draft)")
    ap.add_argument("--work", type=Path, required=True, help="scratch dir for the checked texts (emptied)")
    ap.add_argument("--start-check", type=Path, default=None,
                    help="an earlier package.submission.routed_vs_base result of the pruned model (else run now)")
    a = ap.parse_args(argv)
    r = render(a.work, json.loads(a.start_check.read_text()) if a.start_check else None)
    a.out.mkdir(parents=True, exist_ok=True)
    whats = {"README.md": "Every `<<FILL IN AT PACKAGING: ...>>` marker is a value that only the final weights can "
                          "give.",
             "MMBU_EVAL.md": "Every `<<FILL IN AT PACKAGING: ...>>` marker is a value that only the final weights, "
                             "their dry runs or the dev-set sanity module can give.",
             "TRAINING_DATA.md": "Run 1 and every heal trained on the v9.4 data, so this list is rc5's (the pruning's "
                                 "calibration and selection rows are v9.4 training rows too)."}
    for name, text in r["texts"].items():
        if name == "mmbu_eval.yaml":
            head = ("# DRAFT, not a package file (2026-12-20, tools/moe/xp_package_draft.py): the planned mmbu_eval.yaml "
                    "of X_P, the same settings as rc5's.\n")
        else:
            head = HEADER.format(what=whats[name]) + "\n\n"
        (a.out / name).write_text(head + text)
    print(json.dumps(r["checks"], indent=1, default=str))
    bad = (r["checks"]["yaml"]["errors"] or r["checks"]["card"]["errors"] or r["checks"]["private_references"]
           or r["checks"]["mmbu_eval_sections_missing"])
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
