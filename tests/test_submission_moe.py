"""Mixture-of-experts texts of package.submission and package.model_card: the Track-3 MoE route (Qwen3.6-35B-A3B; run 1
with the routed experts frozen, expert pruning, heal, average of the heals; docs/overhaul_addendum_moe_2026-12-20.md
2.2-2.5 and U5 with its amendment approved on 2026-12-20 20:15 CET: the active count first, as P, the stored total next
to it). Synthetic toy models (two layers, four routed experts of which three are kept), CPU only, no dev data.
- README.md and MMBU_EVAL.md of a pruned, healed, averaged MoE: the expert geometry, the stages with their checks, the
  parameter lines, the MoE known issues; validate --final passes when every packaging input is given and fails on the
  fill markers while one is missing;
- the tensor-by-tensor checks behind the stages (the checkpoint's per-expert tensors against the base's fused ones; the
  final weights against the pruned model, the vocabulary rows through the trim's remap) and the refusals;
- the recipe regexes equal train/trainable_args.sh's; the MoE kernel record from the dry run's vLLM log.
Dense packages keep their texts (tests/test_submission.py, tests/test_model_card.py)."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from package import model_card as M
from package import submission as S
from package.param_count import census
from package.validate_submission import PLACEHOLDER, validate
from tests.test_submission import TEMPLATE, _dry, _export, _write_st
from tests.test_submission_final import V32, _card, _doc

H, I, E0, TOP, V0, V = 4, 2, 4, 2, 16, 12          # hidden, expert width, base experts, top-k, rows before / after trim
KEEP = [[0, 2, 3], [1, 2, 3]]                       # the kept experts of layers 0 and 1 (increasing ids)
REMAP = [0, 1, 2, 3, 4, 5, 6, 7, 8, 13, 14, 15]      # the source row of each of the 12 kept vocabulary rows
L = "model.language_model.layers.{}."
EMB, HEAD = "model.language_model.embed_tokens.weight", "lm_head.weight"
BASE_ID = "Qwen/Qwen3.6-35B-A3B"
KERNEL = {"backend": "TRITON", "experts_class": "TritonExperts",
          "candidates": ["TRITON", "BATCHED_TRITON", "FlashInfer TRTLLM", "FlashInfer CUTLASS"], "vllm": "0.32.0",
          "gpu": "NVIDIA H100 80GB HBM3"}
THINKING_BASE = TEMPLATE.replace("is true %}{{- '<think>\\n' }}{%- else %}{{- '<think>\\n\\n</think>\\n\\n' }}",
                                 "is false %}{{- '<think>\\n\\n</think>\\n\\n' }}{%- else %}{{- '<think>\\n' }}")
assert THINKING_BASE != TEMPLATE


def _f16(rng, *shape) -> np.ndarray:
    return rng.standard_normal(shape).astype(np.float16)


def _base_tensors() -> dict:
    """The base checkpoint as on the Hub: fused routed experts, routers, a shared expert per layer, attention and GDN
    stand-ins, untied embeddings, vision, and an MTP head with experts of its own."""
    rng = np.random.default_rng(0)
    t = {}
    for i in (0, 1):
        p = L.format(i)
        t[p + "mlp.experts.gate_up_proj"] = _f16(rng, E0, 2 * I, H)
        t[p + "mlp.experts.down_proj"] = _f16(rng, E0, H, I)
        t[p + "mlp.gate.weight"] = _f16(rng, E0, H)
        t[p + "mlp.shared_expert.gate_proj.weight"] = _f16(rng, I, H)
        t[p + "mlp.shared_expert.up_proj.weight"] = _f16(rng, I, H)
        t[p + "mlp.shared_expert.down_proj.weight"] = _f16(rng, H, I)
        t[p + "mlp.shared_expert_gate.weight"] = _f16(rng, 1, H)
        t[p + "input_layernorm.weight"] = _f16(rng, H)
    t[L.format(0) + "linear_attn.A_log"] = _f16(rng, 2)
    t[L.format(1) + "self_attn.q_proj.weight"] = _f16(rng, H, H)
    t[EMB] = _f16(rng, V0, H)
    t[HEAD] = _f16(rng, V0, H)
    t["model.visual.patch_embed.proj.weight"] = _f16(rng, 2, 2)
    t["mtp.fc.weight"] = _f16(rng, 2, 2)
    t["mtp.layers.0.mlp.experts.gate_up_proj"] = _f16(rng, E0, 2 * I, H)
    t["mtp.layers.0.mlp.gate.weight"] = _f16(rng, E0, H)
    return t


def _per_expert(t: dict, keep=None) -> dict:
    """What ms-swift's save writes: one tensor per routed expert (gate rows first in the fused gate_up_proj), the MTP
    head dropped; with keep, only the kept experts, renumbered 0..K-1, and the routers' kept rows (the pruning)."""
    out = {}
    for n, a in t.items():
        if n.startswith("mtp."):
            continue
        m = re.match(r"(.*\.mlp\.)experts\.(gate_up_proj|down_proj)$", n)
        li = int(n.split(".")[3]) if n.startswith("model.language_model.layers.") else None
        if m:
            for j, e in enumerate(keep[li] if keep else range(a.shape[0])):
                if m.group(2) == "gate_up_proj":
                    out[f"{m.group(1)}experts.{j}.gate_proj.weight"] = a[e, :I].copy()
                    out[f"{m.group(1)}experts.{j}.up_proj.weight"] = a[e, I:].copy()
                else:
                    out[f"{m.group(1)}experts.{j}.down_proj.weight"] = a[e].copy()
        elif keep and n.endswith(".mlp.gate.weight"):
            out[n] = a[keep[li]].copy()
        else:
            out[n] = a
    return out


def _run1(base: dict) -> dict:
    """Run 1 (TRAINABLE=moe_nonrouted): every weight but the routed experts changed."""
    return {n: (a if ".mlp.experts." in n or n.startswith("mtp.") else (a + 1).astype(np.float16))
            for n, a in base.items()}


def _heal(start: dict) -> dict:
    """The heal (TRAINABLE=moe_heal): the kept experts' gate/up, the routers and the shared experts' gate/up changed."""
    pattern = M.MOE_SCOPES["moe_heal"]["pattern"]
    return {n: ((a + 1).astype(np.float16) if pattern.match(n) else a) for n, a in start.items()}


def _cfg(n_experts: int, vocab: int) -> dict:
    return {"architectures": ["Qwen3_5MoeForConditionalGeneration"], "model_type": "qwen3_5_moe", "dtype": "bfloat16",
            "eos_token_id": 10, "pad_token_id": 9, "image_token_id": 11, "tie_word_embeddings": False,
            "text_config": {"vocab_size": vocab, "num_hidden_layers": 2, "hidden_size": H, "num_experts": n_experts,
                            "num_experts_per_tok": TOP, "moe_intermediate_size": I, "shared_expert_intermediate_size": I,
                            "max_position_embeddings": 262144, "tie_word_embeddings": False, "eos_token_id": 9,
                            "layer_types": ["linear_attention", "full_attention"]},
            "vision_config": {"depth": 1, "hidden_size": 2, "patch_size": 16, "spatial_merge_size": 2}}


def _folder(d: Path, tensors: dict, cfg: dict) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    _write_st(d / "model.safetensors", tensors)
    (d / "config.json").write_text(json.dumps(cfg))
    return d


def _case(tmp_path: Path, *, final=None, trim: bool = True, start=None) -> dict:
    """base (fused, 4 experts), the pruned model the heals started from (3 kept per layer, per expert), and the export
    of the averaged, vocabulary-trimmed heals (the package's source), with every MoE input of the packaging."""
    base_t = _base_tensors()
    base = _folder(tmp_path / "base", base_t, _cfg(E0, V0))
    (base / "LICENSE").write_text("Apache License 2.0\nCopyright 2026 Alibaba Cloud\n")
    (base / "chat_template.jinja").write_text(THINKING_BASE)
    start_t = start or _per_expert(_run1(base_t), KEEP)
    heal_start = _folder(tmp_path / "pruned", start_t, _cfg(3, V0))
    final_t = dict(final or _heal(start_t))
    exp = _export(tmp_path / "export", vocab=V)
    tc = json.loads((exp / "tokenizer_config.json").read_text())
    tc.pop("chat_template")                            # Qwen3.6's tokenizer_config.json embeds no template
    (exp / "tokenizer_config.json").write_text(json.dumps(tc))
    (base / "preprocessor_config.json").write_bytes((exp / "preprocessor_config.json").read_bytes())
    if trim:
        final_t[EMB], final_t[HEAD] = final_t[EMB][REMAP], final_t[HEAD][REMAP]
        (exp / "trim_report.json").write_text(json.dumps({
            "source_rows": V0, "kept": V, "source_tokens": 15, "margin": "ascii",
            "margin_ranges": ["U+0009-U+000D ASCII whitespace", "U+0020-U+007E printable ASCII"],
            "sliced_tensors": [EMB, HEAD], "tied": False}))
        (exp / "vocab_remap.json").write_text(json.dumps({"source_rows": V0, "new_vocab_size": V, "keep": REMAP}))
    (exp / "model.safetensors").unlink()
    _folder(exp, final_t, _cfg(3, V if trim else V0))
    sha = hashlib.sha256((exp / "chat_template.jinja").read_bytes()).hexdigest()
    ok = {"prompt_ok": 200, "full_ok": 200, "token_full_ok": 200, "token_prompt_ok": 200}
    moe = {"keep": {"k": 3, "num_experts": E0, "num_layers": 2, "criterion": "reap_modality", "n_cal": 4096,
                    "keep": KEEP},
           "select": {"k": 3, "n_sel": 512, "guard": 1, "decision": {"chosen": "reap_modality"},
                      "results": {"ref": {}, "reap": {}, "frequency": {}, "ean": {}, "reap_modality": {}}},
           "heal_start": heal_start, "soup_n": 2, "kernel": dict(KERNEL),
           "template_check": {"n": 200, "strata_sampled": {f"s{i}": 10 for i in range(19)},
                              "templates_sha": {"b_qwen36_shipped": sha},
                              "results": {"b_qwen36_shipped|enable_thinking=false": ok,
                                          "b_qwen36_shipped|enable_thinking=unset": ok}}}
    return {"base": base, "base_t": base_t, "start": heal_start, "start_t": start_t, "exp": exp, "moe": moe}


def _build(tmp_path, case, *, full: bool = True, out=None, **kw):
    """The package of the case, with every packaging input (full) or only the required MoE inputs."""
    exp = case["exp"]
    moe = case["moe"] if full else {k: case["moe"][k] for k in ("keep", "heal_start")}
    args = {"base": BASE_ID, "team_name": "Mithrl", "base_dir": case["base"], "trainable": "moe_heal", "moe": moe,
            "card": _card(tmp_path)}
    if full:
        ycfg = dict(S.YAML_DEFAULTS, team_name="Mithrl")
        args.update(runtime=_dry(versions=dict(V32)), dev_examples=_doc(S.weights_sha256(exp), ycfg))
    args.update(kw)
    out = out or tmp_path / "pkg"
    return out, S.build(exp, out, **args)


def _numbers(case) -> dict:
    base_t = case["base_t"]
    non_mtp = {n: a for n, a in base_t.items() if not n.startswith("mtp.")}
    routed = sum(a.size for n, a in non_mtp.items() if ".mlp.experts." in n)
    return {"s1": sum(a.size for a in non_mtp.values()) - routed, "base_total": sum(a.size for a in non_mtp.values())}


# ------------------------------------------------------------------------------------------------- the texts
def test_pruned_healed_moe_texts_state_the_stages_the_checks_and_the_active_count_first(tmp_path):
    case = _case(tmp_path)
    out, rep = _build(tmp_path, case)
    assert rep["ok"], rep["errors"]
    c = census(out)
    total, active = c["total"], c["active"]
    routed = 2 * 3 * (2 * I * H + H * I)                 # 144: three kept experts per layer
    assert (c["moe"]["routed"], c["moe"]["routed_inactive"]) == (routed, routed // 3)
    nums = _numbers(case)
    heal_params = 2 * (3 * 2 * I * H + 3 * H + 2 * I * H)    # kept gate/up, router rows, shared gate/up
    start_total = census(case["start"])["total"]
    card = (out / "README.md").read_text()
    assert "base_model:\n- Qwen/Qwen3.6-35B-A3B\n" in card
    assert (f"fine-tuned from [{BASE_ID}](https://huggingface.co/{BASE_ID}), keeping 3 of its 4 routed experts per "
            "layer, for the MMBU Challenge, Track 3.") in card
    assert (f"- Base: `{BASE_ID}` (Apache-2.0), a mixture-of-experts model; same architecture, except that every layer "
            "keeps 3 of the base's 4 routed experts.\n- Changes, in order:\n  1. Supervised fine-tuning of every weight "
            "except the routed experts (attention and Gated DeltaNet layers, norms, routers, shared experts, "
            f"embeddings, output projection, vision encoder and projector: {nums['s1']:,} of the base's "
            f"{nums['base_total']:,} parameters without its multi-token-prediction head); the routed experts stayed the "
            "base model's.\n  2. Expert pruning: in every layer, 3 of the 4 routed experts were kept and the other 1 "
            "removed together with their router rows; the router still sends each token to 2 experts, and its weights "
            "were not rescaled. The kept experts were chosen per layer from routing statistics of 4,096 rows of our own "
            "training data passed through the model of step 1: the 1 experts with the highest REAP score on answer "
            "tokens and the 1 highest on image tokens, filled up to 3 by the REAP score over all tokens (REAP: the "
            "mean, over the tokens routed to an expert, of its router weight times the norm of its output; arXiv "
            "2510.13999); this criterion was chosen among 4 (REAP, routing frequency, expert activation norm (EAN) and "
            "modality-guarded REAP) by the lowest answer-token loss on 512 other training rows. No evaluation data was "
            "used. After this step the kept experts are still the base model's (checked: in the pruned model, all 18 "
            "gate, up and down projections of its 6 kept experts equal the base model's experts they were kept from, "
            "byte for byte).\n"
            "  3. Healing: supervised fine-tuning of only the kept experts' gate and up projections, the routers and "
            f"the shared experts' gate and up projections ({heal_params:,} of the pruned model's {start_total:,} "
            "parameters); every other weight stayed as after step 2 (checked tensor by tensor against the pruned "
            "model: exactly the 18 healed tensors differ, and the other ") in card
    n_t = len(case["start_t"])
    assert (f"and the other {n_t - 18:,} tensors are byte-identical to it, the input embedding and the output "
            "projection compared on the rows that the vocabulary reduction kept).\n  4. The released weights are the "
            "uniform average of 2 such healing runs, which share the kept experts of step 2 and differ only in seed "
            "and data order.\n  5. The multi-token-prediction head of the base checkpoint is not included; the "
            "vocabulary was reduced from 15 to 12 token ids and the input embedding and the output projection were "
            "each reduced from 16 to 12 rows (tokens the model does not use were removed and the tokenizer was "
            "rebuilt).\n") in card
    params = card.split("## Parameters\n\n", 1)[1].split("\n\n", 1)[0].splitlines()
    assert params == [
        f"- {active:,} active parameters, the count P of the Track 3 efficiency term (the brief: \"P is the submitted "
        "model's active parameter count\"; confirmed in writing by the organizers on 2026-12-20): each token passes "
        f"through 2 of the 3 routed experts of every layer ({routed - routed // 3:,} of the {routed:,} routed-expert "
        "parameters), the shared expert and every other weight.",
        f"- {total:,} parameters stored in total (untied: input embedding and output projection each counted): "
        f"language {c['by_component']['language']:,} (routed experts {routed:,}, routers {2 * 3 * H:,}, shared experts "
        f"{2 * (3 * I * H + H):,}, attention, Gated DeltaNet layers and norms "
        f"{c['by_component']['language'] - routed - 2 * 3 * H - 2 * (3 * I * H + H):,}), embedding {V * H:,}, "
        f"output projection (`lm_head`) {V * H:,}, vision 4."]
    assert "dense" not in card and "<<" not in card and "Ryan" not in card and "Discord" not in card
    assert "## Licence" in card and "## Training data" in card


def test_pruned_healed_moe_eval_notes(tmp_path):
    case = _case(tmp_path)
    out, rep = _build(tmp_path, case)
    md = (out / "MMBU_EVAL.md").read_text()
    c = census(out)
    for s in ("Architecture summary", "Runner and versions", "processor and chat template", "Known issues",
              "GPU memory and seconds per question", "Dev-set examples"):
        assert s in md
    assert (f"- Base model: `{BASE_ID}` (Apache-2.0), a mixture-of-experts model. Same architecture, "
            "`Qwen3_5MoeForConditionalGeneration` (`model_type: qwen3_5_moe`), except that every layer keeps 3 of the "
            "base's 4 routed experts (`text_config.num_experts`: 3; 4 in the base); vLLM and transformers run it "
            "natively, no custom code (`trust_remote_code: false`).") in md
    assert ("- Language model: 2 layers (1 Gated DeltaNet linear-attention, 1 gated full-attention), hidden size 4. "
            "Every layer's MLP is a mixture of experts: a router scores the 3 routed experts (width 2) and sends each "
            "token to 2 of them (`num_experts_per_tok: 2`, as in the base), and 1 shared expert (width 2) processes "
            "every token. Vision encoder: 1-layer ViT (hidden 2, patch 16, spatial merge 2). The input embedding and "
            "the output projection (`lm_head`) are separate matrices (`tie_word_embeddings: false`).") in md
    weights = next(x for x in md.splitlines() if x.startswith("- Weights:"))
    assert weights.startswith("- Weights: (1) fine-tuned from the base with its routed experts frozen (")
    assert ("(2) pruned to 3 of the 4 routed experts per layer, chosen per layer from routing statistics on 4,096 of "
            "our training rows (modality-guarded REAP; see `README.md`), the removed experts' router rows dropped, "
            "top-2 routing kept, no rescaling; the kept experts are numbered 0..2 in the order of their ids in the "
            "base; (3) healed:") in weights
    assert "(4) the released weights are the uniform average of 2 such healing runs" in weights
    assert "Checked: in the pruned model, all 18 gate, up and down projections" in weights
    assert "exactly the 18 healed tensors differ" in weights and weights.endswith("(the harness never uses it).")
    p = next(x for x in md.splitlines() if x.startswith("- Parameters:"))
    assert p.startswith(f"- Parameters: {c['active']:,} active, the count P of the Track 3 efficiency term (the brief: "
                        "\"P is the submitted model's active parameter count\"; confirmed in writing by the organizers "
                        f"on 2026-12-20); {c['total']:,} stored in total. Active = stored total - routed x (1 - 2/3): ")
    assert p.index(f"{c['active']:,} active") < p.index(f"{c['total']:,} stored")
    vocab = next(x for x in md.splitlines() if x.startswith("- Vocabulary:"))
    assert ("reduced from 16 to 12 rows of the input embedding and of the output projection" in vocab
            and "the chat template is unchanged by this step." in vocab)
    assert "`text_config.num_experts` `4` -> `3`" in md
    template = next(x for x in md.splitlines() if x.startswith("- Chat template:"))
    assert template.startswith("- Chat template: `chat_template.jinja` is the base model's Qwen3.6 template with one "
                               "change, the default used when `enable_thinking` is not passed (non-thinking here, "
                               "thinking in the base)")
    assert ("We rendered 200 of our training rows (stratified over all 19 combinations of answer format, thinking "
            "branch and system prompt) with this template") in template
    issues = md.split("## Known issues and workarounds", 1)[1].split("\n## ", 1)[0]
    assert ("- Mixture-of-experts kernel: in our dry run of this folder on 1x NVIDIA H100 80GB HBM3 (vLLM 0.32.0, BF16 "
            "weights, unquantized), vLLM selected its TRITON fused-MoE kernel (`TritonExperts`) out of TRITON, "
            "BATCHED_TRITON, FlashInfer TRTLLM, FlashInfer CUTLASS. On Blackwell GPUs (for example B200), vLLM 0.32.0 "
            "tries FlashInfer's TRTLLM BF16 MoE kernel first") in issues
    assert "`moe_backend=\"triton\"`" in issues
    assert ("- Expert storage: the routed experts are stored one tensor per expert (`mlp.experts.<j>.gate_proj.weight`, "
            "`up_proj` and `down_proj`, j = 0..2)") in issues
    assert "dense" not in md and "<<" not in md and "TODO" not in md
    final = validate(out, final=True)
    assert final["ok"], final["errors"]
    assert any("designate it only with the organizers' written answers" in w for w in final["warnings"])
    assert rep["moe"]["checks"]["heal"]["changed"] == 18 and rep["moe"]["checks"]["start"]["identical"] == 18


def test_missing_packaging_inputs_read_fill_markers_that_validate_final_refuses(tmp_path):
    case = _case(tmp_path)
    out, rep = _build(tmp_path, case, full=False)
    assert rep["ok"], rep["errors"]
    card, md = (out / "README.md").read_text(), (out / "MMBU_EVAL.md").read_text()
    assert "  4. <<FILL IN AT PACKAGING: N, the number of healing runs averaged:" in card
    assert "this criterion was chosen" not in card and "how the criterion was chosen" in card
    assert "- Runner: <<FILL IN AT PACKAGING: the runner line of package.dry_run" in md
    assert "- Mixture-of-experts kernel: <<FILL IN AT PACKAGING: the MoE kernel" in md
    assert "## Expected GPU memory and seconds per question\n\n- <<FILL IN AT PACKAGING: package.dry_run" in md
    assert "## Dev-set examples with exact expected outputs\n\n<<FILL IN AT PACKAGING: three dev-set examples" in md
    assert "We rendered" not in md                                         # no template check given
    assert any(w.startswith("PLACEHOLDER: MMBU_EVAL.md") and "FILL IN" in w for w in rep["warnings"])
    final = validate(out, final=True)
    assert not final["ok"] and any("README.md still has placeholders (FILL IN)" in e for e in final["errors"])
    assert PLACEHOLDER.search(M.fill("x"))


# ------------------------------------------------------------------------------------- the checks and refusals
def test_a_frozen_tensor_changed_by_the_heal_stops_the_build(tmp_path):
    case = _case(tmp_path)
    final = _heal(case["start_t"])
    n = L.format(1) + "mlp.experts.2.down_proj.weight"
    final[n] = (final[n] + 1).astype(np.float16)
    case = _case(tmp_path / "b", final=final)
    with pytest.raises(SystemExit, match=r"1 tensor\(s\) that the heal does not train differ .*experts\.2\.down_proj"):
        _build(tmp_path, case)
    assert not (tmp_path / "pkg" / "README.md").exists()


def test_routed_experts_changed_before_the_heal_stop_the_build(tmp_path):
    """The pruned model's experts must be the base's: run 1 left them frozen and the pruning copied them."""
    base_t = _base_tensors()
    run1 = _run1(base_t)
    run1[L.format(0) + "mlp.experts.gate_up_proj"] = (run1[L.format(0) + "mlp.experts.gate_up_proj"] + 1).astype(
        np.float16)
    case = _case(tmp_path, start=_per_expert(run1, KEEP))
    with pytest.raises(SystemExit, match=r"pruned model: kept-expert projections differ from the base's experts: "
                                         r"\{'gate_proj': 3, 'up_proj': 3\}"):
        _build(tmp_path, case)


def test_a_wrong_keep_set_stops_the_build(tmp_path):
    case = _case(tmp_path)
    case["moe"]["keep"] = dict(case["moe"]["keep"], keep=[[0, 1, 3], [1, 2, 3]])
    with pytest.raises(SystemExit, match="kept-expert projections differ"):
        _build(tmp_path, case)


def test_a_trimmed_vocabulary_needs_the_trims_remap(tmp_path):
    case = _case(tmp_path)
    (case["exp"] / "vocab_remap.json").unlink()
    with pytest.raises(SystemExit, match=r"lm_head\.weight: shape \[12, 4\], the pruned model's \[16, 4\]"):
        _build(tmp_path, case)
    case = _case(tmp_path / "u", trim=False)                       # an untrimmed export compares every row
    out, rep = _build(tmp_path / "u", case)
    assert rep["ok"] and not rep["moe"]["checks"]["heal"]["rows"]
    assert "compared on the rows" not in (out / "README.md").read_text()


@pytest.mark.parametrize("trainable,moe,needle", [
    ("all", None, "a mixture-of-experts folder needs --trainable moe_nonrouted"),
    ("mlp_gate_up", None, "a mixture-of-experts folder needs --trainable moe_nonrouted"),
    ("moe_heal", {}, "--trainable moe_heal needs --moe-keep"),
    ("moe_nonrouted", "keep", "describe a pruned model"),
    ("moe_heal", "soup", "--moe-soup-n must be a whole number"),
    ("moe_heal", "unknown", "unknown MoE inputs"),
])
def test_moe_inputs_are_checked_before_anything_is_written(tmp_path, trainable, moe, needle):
    case = _case(tmp_path)
    full = case["moe"]
    if isinstance(moe, str):
        moe = {"keep": {"keep": full["keep"]}, "soup": dict(full, soup_n=0), "unknown": dict(full, seeds=[1])}[moe]
    with pytest.raises(SystemExit, match=needle):
        S.build(case["exp"], tmp_path / "pkg", BASE_ID, base_dir=case["base"], trainable=trainable, moe=moe)
    assert not (tmp_path / "pkg").exists()


def test_inputs_that_do_not_fit_the_model_are_refused(tmp_path):
    case = _case(tmp_path)
    for key, bad, needle in (("select", dict(case["moe"]["select"], decision={"chosen": "reap"}), "it chose 'reap'"),
                             ("kernel", {"backend": "TRITON"}, "--moe-kernel-json: expected"),
                             ("template_check", dict(case["moe"]["template_check"], templates_sha={}),
                              "not this folder's chat_template.jinja"),
                             ("keep", dict(case["moe"]["keep"], keep=[[2, 0, 3], [1, 2, 3]]), "not a keep-set")):
        with pytest.raises(SystemExit, match=needle):
            _build(tmp_path, case, moe=dict(case["moe"], **{key: bad}))
    with pytest.raises(SystemExit, match="holds a dense model"):
        S.build(_export(tmp_path / "dense"), tmp_path / "d", "b", moe={"soup_n": 2})


def test_unpruned_run1_texts_and_check(tmp_path):
    """moe_nonrouted (run 1 alone, as X_U): every routed expert checked equal to the base's; no pruning text."""
    case = _case(tmp_path)
    run1 = _per_expert(_run1(case["base_t"]))
    exp = case["exp"]
    (exp / "model.safetensors").unlink()
    for n in ("trim_report.json", "vocab_remap.json"):
        (exp / n).unlink()
    _folder(exp, run1, _cfg(E0, V0))
    out, rep = _build(tmp_path, case, trainable="moe_nonrouted", moe={"soup_n": 1}, card=None)
    assert rep["ok"], rep["errors"]
    card = (out / "README.md").read_text()
    assert f"fine-tuned from [{BASE_ID}](https://huggingface.co/{BASE_ID}) for the MMBU Challenge, Track 3." in card
    assert "a mixture-of-experts model; same architecture.\n" in card
    assert ("the routed experts stayed the base model's (checked: all 24 routed-expert projections equal the base "
            "model's, byte for byte).\n  2. The released weights are those of one run of step 1.\n  3. The multi-token-"
            "prediction head of the base checkpoint is not included.\n") in card
    assert "pruning" not in card.lower() and "keeps" not in card
    md = (out / "MMBU_EVAL.md").read_text()
    assert "Same architecture, `Qwen3_5MoeForConditionalGeneration` (`model_type: qwen3_5_moe`); vLLM" in md
    run1[L.format(1) + "mlp.experts.3.down_proj.weight"] = (run1[L.format(1) + "mlp.experts.3.down_proj.weight"]
                                                            + 1).astype(np.float16)
    (exp / "model.safetensors").unlink()
    _folder(exp, run1, _cfg(E0, V0))
    with pytest.raises(SystemExit, match=r"routed expert projections differ from the base: \{'down_proj': 1\}"):
        _build(tmp_path, case, trainable="moe_nonrouted", moe={"soup_n": 1}, card=None, out=tmp_path / "pkg2")


# ---------------------------------------------------------------------------------- layouts, regexes, markers
def test_expert_blocks_map_fused_and_per_expert_layouts(tmp_path):
    base_t = _base_tensors()
    fused = _folder(tmp_path / "fused", {n: a for n, a in base_t.items()}, _cfg(E0, V0))
    split = _folder(tmp_path / "split", _per_expert(base_t), _cfg(E0, V0))
    a, b = S.expert_blocks(fused), S.expert_blocks(split)
    assert set(a) == set(b) and len(a) == 2 * E0 * 3                  # the MTP head's experts are left out
    with S._Reader() as r:
        for key in a:
            assert a[key][:2] == b[key][:2] and r.read(*a[key][2:]) == r.read(*b[key][2:]), key
    g = a[(1, 2, "up_proj")]
    assert np.array_equal(np.frombuffer(open(g[2], "rb").read()[g[3]:g[4]], np.float16).reshape(I, H),
                          base_t[L.format(1) + "mlp.experts.gate_up_proj"][2, I:])
    rep = S.routed_vs_base(split, fused)
    assert (rep["identical"], rep["different"], rep["experts"], rep["problems"]) == (24, {}, 8, [])


def test_moe_scopes_are_the_training_recipes_regexes():
    repo = Path(__file__).resolve().parents[1]
    res = subprocess.run(["bash", "-c", 'source train/trainable_args.sh; printf "%s\\n%s" "$MOE_HEAL_REGEX" '
                                        '"$MOE_ROUTED_EXPERTS_REGEX"'],
                         cwd=repo, capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"})
    assert res.returncode == 0, res.stderr
    heal, frozen = res.stdout.split("\n")
    assert M.MOE_SCOPES["moe_heal"]["train_regex"] == heal
    assert M.MOE_SCOPES["moe_nonrouted"]["frozen_regex"] == frozen == M.MOE_SCOPES["moe_nonrouted"]["frozen"].pattern
    p = "model.language_model.layers.7.mlp."
    trains = ["experts.gate_up_proj", "gate.weight", "shared_expert.gate_proj.weight", "shared_expert.up_proj.weight"]
    frozen_names = ["experts.down_proj", "shared_expert.down_proj.weight", "shared_expert_gate.weight"]
    assert all(re.search(heal, p + n) for n in trains) and not any(re.search(heal, p + n) for n in frozen_names)
    pattern = M.MOE_SCOPES["moe_heal"]["pattern"]           # the same weights under the checkpoint's names
    assert all(pattern.match(p + n) for n in trains + ["experts.71.gate_proj.weight", "experts.0.up_proj.weight"])
    assert not any(pattern.match(p + n) for n in frozen_names + ["experts.3.down_proj.weight"])
    assert set(S.TRAINABLE_CHOICES) == {"all"} | set(M.TRAINABLE_SCOPES) | set(M.MOE_SCOPES)
    assert set(S.MOE_TRAINABLE) == set(M.MOE_SCOPES)


def test_the_kernel_record_comes_from_the_dry_runs_vllm_log(tmp_path):
    log = ("INFO [oracle] Using TRITON Unquantized MoE backend out of potential backends: ['TRITON', 'BATCHED_TRITON', "
           "'FlashInfer TRTLLM', 'FlashInfer CUTLASS'].\nINFO [layer] Using TritonExperts MoE backend\n") * 2
    run = _dry(versions=dict(V32))
    rec = S.kernel_record_from_log(log, run)
    assert rec == dict(KERNEL)
    assert S.kernel_record_from_log(log.replace("Using TritonExperts MoE backend", ""), run)["experts_class"] is None
    with pytest.raises(SystemExit, match="2 different"):
        S.kernel_record_from_log(log + log.replace("Using TRITON Unquantized", "Using FlashInfer TRTLLM Unquantized"),
                                 run)
    with pytest.raises(SystemExit, match="0 different"):
        S.kernel_record_from_log("no kernel line", run)
    case = _case(tmp_path)
    (tmp_path / "dry_run.json").write_text(json.dumps(run))
    (tmp_path / "dry_run.log").write_text(log)
    (tmp_path / "keep.json").write_text(json.dumps(case["moe"]["keep"]))
    args = ["--export", str(case["exp"]), "--out", str(tmp_path / "pkg"), "--base", BASE_ID, "--base-dir",
            str(case["base"]), "--trainable", "moe_heal", "--moe-keep", str(tmp_path / "keep.json"), "--moe-heal-start",
            str(case["start"]), "--moe-soup-n", "1", "--dry-run-json", str(tmp_path / "dry_run.json"),
            "--moe-kernel-log", str(tmp_path / "dry_run.log")]
    assert S.main(args) == 0
    md = (tmp_path / "pkg" / "MMBU_EVAL.md").read_text()
    assert "vLLM selected its TRITON fused-MoE kernel (`TritonExperts`) out of TRITON, BATCHED_TRITON" in md
    assert "the released weights are those of one healing run" in md
    with pytest.raises(SystemExit):
        S.main(args[:-6] + ["--moe-kernel-log", str(tmp_path / "dry_run.log")])       # without its dry run


def test_a_pruned_model_is_not_described_as_run_1_alone(tmp_path):
    case = _case(tmp_path)
    with pytest.raises(SystemExit, match=r"holds 6 routed experts, the base 8 .*checked with its keep-set"):
        S.build(case["exp"], tmp_path / "pkg", BASE_ID, base_dir=case["base"], trainable="moe_nonrouted")
