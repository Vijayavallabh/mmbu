"""TRAINABLE in train/sft.sh (train/trainable_args.sh): mlp_gate_up trains exactly the language model's MLP gate_proj
and up_proj weights (strategy update 2026-12-04, rows A2(a) and A4); the default keeps the full-SFT recipe.
Track-3 MoE route (docs/overhaul_addendum_moe_2026-12-20.md): moe_nonrouted is MoE run 1's set (every routed expert
frozen, the rest of the 'all' recipe), moe_heal the X_P heal's set (addendum 2.3 step 4: kept experts' gate_up_proj,
router, shared expert gate/up).

Main env: the argument lists sft.sh passes, and the regex applied (re.search, as ms-swift's activate_parameters does)
to the tensor names of the real Qwen3.5-9B / 0.8B / Qwen3.6-35B-A3B safetensors indexes in the HF cache.
Env A (torch + transformers + ms-swift; meta device, no GPU, no weights read): Qwen3_5ForConditionalGeneration built
from the real Qwen3.5-9B config, and Qwen3_5MoeForConditionalGeneration from the real Qwen3.6-35B-A3B config (256
experts, and 72 as after the X_P slice); ms-swift's own TunerArguments._init_multimodal_full, freeze_parameters and
activate_parameters are applied to it as swift/pipelines/train/tuner.py does for tuner_type full.
  uv run pytest -q tests/test_trainable_args.py
  source envs/train/env.sh && CUDA_VISIBLE_DEVICES="" uv run --project envs/train --no-sync pytest -q tests/test_trainable_args.py
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
HUB = Path(os.environ.get("HF_HOME", "/home/prachh/work/cache/huggingface")) / "hub"
# (layers, hidden, intermediate) from each model's config.json
MODELS = {"Qwen3.5-9B": (32, 4096, 12288), "Qwen3.5-0.8B": (24, 1024, 3584)}
RECIPE = ["--freeze_vit", "false", "--freeze_aligner", "false", "--vit_lr", "2e-6", "--aligner_lr", "1e-5"]
# Track-3 MoE route: Qwen/Qwen3.6-35B-A3B (40 layers, hidden 2048, routed experts of intermediate 512, shared 512)
MOE = "Qwen3.6-35B-A3B"
MOE_LAYERS = 40
RUN1_FREEZE = r"\.mlp\.experts\."             # chain_moe1.sh: --freeze_parameters_regex '\.mlp\.experts\.'
MOE_HEAL_REGEX = (r"^model\.language_model\.layers\.[0-9]+\.mlp\.(experts\.gate_up_proj|gate\.weight|"
                  r"shared_expert\.(gate_proj|up_proj)\.weight)$")
HEAL_PARTS = ("experts.gate_up_proj", "gate.weight", "shared_expert.gate_proj.weight", "shared_expert.up_proj.weight")
RUN1_ARGS = Path("/home/prachh/work/mmbu/ckpt/sft_t3_q36moe_v94_nr/v0-20261220-004646/args.json")


def trainable_args(mode: str | None) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k != "TRAINABLE"}
    if mode is not None:
        env["TRAINABLE"] = mode
    return subprocess.run(["bash", "-c", 'set -e; source train/trainable_args.sh; printf "%s\\n" "${TRAINABLE_ARGS[@]}"'],
                          cwd=REPO, env=env, capture_output=True, text=True)


def args_of(mode: str | None) -> list[str]:
    res = trainable_args(mode)
    assert res.returncode == 0, res.stderr
    return res.stdout.splitlines()


def expected_names(layers: int) -> set[str]:
    return {f"model.language_model.layers.{i}.mlp.{p}.weight" for i in range(layers) for p in ("gate_proj", "up_proj")}


def snapshot(model: str) -> Path:
    snaps = sorted((HUB / f"models--Qwen--{model}" / "snapshots").glob("*/model.safetensors.index.json"))
    if not snaps:
        pytest.skip(f"{model} is not in the HF cache")
    return snaps[0].parent


def test_default_keeps_the_full_sft_recipe():
    assert args_of(None) == RECIPE
    assert args_of("all") == RECIPE


def test_mlp_gate_up_arguments():
    a = args_of("mlp_gate_up")
    assert a == ["--freeze_vit", "true", "--freeze_aligner", "true", "--freeze_parameters_ratio", "1",
                 "--trainable_parameters_regex",
                 r"^model\.language_model\.layers\.[0-9]+\.mlp\.(gate_proj|up_proj)\.weight$"]
    assert not any(x in a for x in ("--vit_lr", "--aligner_lr", "--freeze_llm"))


def test_unknown_mode_is_refused():
    for bad in ("mlp", "moe", "moe_heal ", "MOE_HEAL"):
        res = trainable_args(bad)
        assert res.returncode == 2 and "TRAINABLE must be" in res.stderr and res.stdout == "", bad


def test_moe_nonrouted_is_run1s_recipe():
    """X_U seeds: the 'all' recipe plus run 1's routed-expert freeze, nothing else."""
    assert args_of("moe_nonrouted") == RECIPE + ["--freeze_parameters_regex", RUN1_FREEZE]


def test_moe_nonrouted_matches_run1s_recorded_arguments():
    """run 1's args.json (ms-swift's record of the launched run) holds the same freezing and learning-rate values."""
    if not RUN1_ARGS.exists():
        pytest.skip("run 1's args.json is not on this machine")
    a = json.loads(RUN1_ARGS.read_text())
    it = iter(args_of("moe_nonrouted"))
    want = {flag.removeprefix("--"): next(it) for flag in it}
    assert a["freeze_parameters_regex"] == want["freeze_parameters_regex"] == RUN1_FREEZE
    assert (a["freeze_vit"], a["freeze_aligner"]) == (False, False) and (want["freeze_vit"], want["freeze_aligner"]) \
        == ("false", "false")
    assert (a["vit_lr"], a["aligner_lr"]) == (float(want["vit_lr"]), float(want["aligner_lr"])) == (2e-6, 1e-5)
    assert a["freeze_parameters_ratio"] == 0.0 and a["trainable_parameters_regex"] is None
    assert a["trainable_parameters"] == ["model.visual.merger"] and a["router_aux_loss_coef"] == 0.001


def test_moe_heal_arguments():
    a = args_of("moe_heal")
    assert a == ["--freeze_vit", "true", "--freeze_aligner", "true", "--freeze_parameters_ratio", "1",
                 "--trainable_parameters_regex", MOE_HEAL_REGEX]
    assert not any(x in a for x in ("--vit_lr", "--aligner_lr", "--freeze_llm", "--freeze_parameters_regex"))


def test_moe_heal_regex_is_the_addendums():
    """The regex is addendum 2.3 step 4's, character for character."""
    text = (REPO / "docs" / "overhaul_addendum_moe_2026-12-20.md").read_text()
    assert "`" + args_of("moe_heal")[-1] + "`" in text


def test_sft_sh_uses_the_arguments():
    sft = (REPO / "train" / "sft.sh").read_text()
    assert subprocess.run(["bash", "-n", str(REPO / "train" / "sft.sh")]).returncode == 0
    assert sft.count("source train/trainable_args.sh") == 1
    assert sft.count('"${TRAINABLE_ARGS[@]}" --learning_rate "$LR"') == 1
    for flag in ("--freeze_vit", "--freeze_aligner", "--vit_lr", "--aligner_lr", "--freeze_parameters",
                 "--trainable_parameters"):
        assert flag + " " not in sft, f"{flag} is set outside train/trainable_args.sh"


@pytest.mark.parametrize("model", sorted(MODELS))
def test_regex_selects_exactly_gate_up_in_the_real_checkpoint(model):
    layers = MODELS[model][0]
    names = json.loads((snapshot(model) / "model.safetensors.index.json").read_text())["weight_map"]
    pat = re.compile(args_of("mlp_gate_up")[-1])
    picked = {n for n in names if pat.search(n)}
    assert picked == expected_names(layers)
    # the near misses exist and stay frozen: down_proj, the MTP head's own MLP, the ViT MLP and the merger
    for near in (f"model.language_model.layers.0.mlp.down_proj.weight", "mtp.layers.0.mlp.gate_proj.weight",
                 "model.visual.blocks.0.mlp.linear_fc1.weight", "model.visual.merger.linear_fc1.weight"):
        assert near in names and near not in picked


def heal_names(layers: int = MOE_LAYERS) -> set[str]:
    return {f"model.language_model.layers.{i}.mlp.{p}" for i in range(layers) for p in HEAL_PARTS}


def test_moe_regexes_on_the_real_qwen36_index():
    names = json.loads((snapshot(MOE) / "model.safetensors.index.json").read_text())["weight_map"]
    heal = re.compile(args_of("moe_heal")[-1])
    picked = {n for n in names if heal.search(n)}
    assert picked == heal_names() and len(picked) == 4 * MOE_LAYERS
    # near misses stay frozen: the routed down_proj, the shared expert's down_proj and sigmoid gate, the MTP head's
    # own MoE (not loaded by transformers anyway), the ViT MLP and the merger
    for near in ("model.language_model.layers.0.mlp.experts.down_proj",
                 "model.language_model.layers.0.mlp.shared_expert.down_proj.weight",
                 "model.language_model.layers.0.mlp.shared_expert_gate.weight",
                 "mtp.layers.0.mlp.experts.gate_up_proj", "mtp.layers.0.mlp.gate.weight",
                 "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
                 "model.visual.blocks.0.mlp.linear_fc1.weight", "model.visual.merger.linear_fc1.weight"):
        assert near in names and near not in picked
    # moe_nonrouted freezes exactly the routed experts (the MTP head's two are dropped on load)
    frz = re.compile(args_of("moe_nonrouted")[-1])
    frozen = {n for n in names if frz.search(n)}
    assert frozen == {f"model.language_model.layers.{i}.mlp.experts.{p}" for i in range(MOE_LAYERS)
                      for p in ("gate_up_proj", "down_proj")} | {"mtp.layers.0.mlp.experts.gate_up_proj",
                                                                 "mtp.layers.0.mlp.experts.down_proj"}


# ---------------------------------------------------------------------------------------------------- Env A (ms-swift)

def _swift_trainable(model, mode: str, model_id: str = "Qwen/Qwen3.5-9B", extra: tuple = ()) -> set[str]:
    """Apply ms-swift's full-tuning freeze logic with the arguments sft.sh passes (plus `extra` flag/value pairs, as a
    chain passes them after sft.sh's positional arguments); return the trainable names."""
    import dataclasses
    from types import SimpleNamespace

    from transformers.utils import strtobool
    from swift.arguments.tuner_args import TunerArguments
    from swift.model import get_matched_model_meta
    from swift.utils import activate_parameters, freeze_parameters

    fields = {f.name: f for f in dataclasses.fields(TunerArguments)}
    vals = {}
    it = iter(args_of(mode) + list(extra))
    for flag in it:
        name, val = flag.removeprefix("--"), next(it)
        if name in ("vit_lr", "aligner_lr"):           # optimizer learning rates, not freezing arguments
            continue
        assert name in fields, f"{flag} is not an ms-swift TunerArguments field"
        typ = str(fields[name].type)
        vals[name] = bool(strtobool(val)) if "bool" in typ else float(val) if "float" in typ else val
    a = SimpleNamespace(**{n: (f.default_factory() if f.default_factory is not dataclasses.MISSING else f.default)
                           for n, f in fields.items()})
    a.__dict__.update(vals, tuner_type="full", model_meta=get_matched_model_meta(model_id))
    assert a.model_meta.is_multimodal and a.model_meta.model_arch.aligner == ["model.visual.merger"]
    TunerArguments._init_multimodal_full(a)               # what SftArguments.__post_init__ runs
    model.requires_grad_(True)                            # swift/pipelines/train/tuner.py, tuner_type == 'full'
    freeze_parameters(model, a.freeze_parameters_ratio, a.freeze_parameters, a.freeze_parameters_regex)
    if a.trainable_parameters or a.trainable_parameters_regex:
        activate_parameters(model, a.trainable_parameters, a.trainable_parameters_regex)
    return {n for n, p in model.named_parameters() if p.requires_grad}


def test_swift_trains_exactly_gate_up_on_the_real_9b_config():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("swift")
    from transformers import AutoConfig, Qwen3_5ForConditionalGeneration

    layers, hidden, inter = MODELS["Qwen3.5-9B"]
    cfg = AutoConfig.from_pretrained(snapshot("Qwen3.5-9B"))
    assert (cfg.text_config.num_hidden_layers, cfg.text_config.hidden_size, cfg.text_config.intermediate_size) == \
        (layers, hidden, inter)
    with torch.device("meta"):
        model = Qwen3_5ForConditionalGeneration(cfg)
    params = dict(model.named_parameters())
    assert _swift_trainable(model, "all") == set(params)
    got = _swift_trainable(model, "mlp_gate_up")
    assert got == expected_names(layers)
    assert len(got) == 64 and sum(params[n].numel() for n in got) == 2 * layers * hidden * inter == 3_221_225_472
    assert all(params[n].shape == ((inter, hidden)) for n in got)
    # everything else is frozen: attention, linear attention, norms, embeddings, lm_head, ViT, merger, down_proj
    frozen = set(params) - got
    for part in ("self_attn.", "linear_attn.", "layernorm", "embed_tokens", "lm_head", "model.visual.blocks",
                 "model.visual.merger", "mlp.down_proj"):
        assert any(part in n for n in frozen), part


def _qwen36_on_meta(experts: int):
    """Qwen3_5MoeForConditionalGeneration from the real Qwen3.6-35B-A3B config with `experts` routed experts per layer
    (256 = the base and run 1; 72 = X_P after the slice, addendum 2.3 step 3), on the meta device."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("swift")
    from transformers import AutoConfig, Qwen3_5MoeForConditionalGeneration

    cfg = AutoConfig.from_pretrained(snapshot(MOE))
    t = cfg.text_config
    assert (t.num_hidden_layers, t.hidden_size, t.moe_intermediate_size, t.shared_expert_intermediate_size,
            t.num_experts, t.num_experts_per_tok) == (MOE_LAYERS, 2048, 512, 512, 256, 8)
    t.num_experts = experts
    with torch.device("meta"):
        return Qwen3_5MoeForConditionalGeneration(cfg)


def test_swift_trains_run1s_set_under_moe_nonrouted():
    model = _qwen36_on_meta(256)
    params = dict(model.named_parameters())
    assert sum(p.numel() for p in params.values()) == 35_107_181_936
    got = _swift_trainable(model, "moe_nonrouted", "Qwen/Qwen3.6-35B-A3B")
    # run 1's own command: TRAINABLE=all plus --freeze_parameters_regex '\.mlp\.experts\.' after the positional args
    run1 = _swift_trainable(model, "all", "Qwen/Qwen3.6-35B-A3B", ("--freeze_parameters_regex", RUN1_FREEZE))
    assert got == run1 == {n for n in params if ".mlp.experts." not in n}
    # run 1's log: "Qwen3_5MoeForConditionalGeneration: 35107.1819M Params (2894.9272M Trainable [8.2460%])"
    assert sum(params[n].numel() for n in got) == 2_894_927_216
    for part in ("self_attn.", "linear_attn.", "mlp.gate.weight", "mlp.shared_expert.", "mlp.shared_expert_gate.",
                 "embed_tokens", "lm_head", "model.visual.blocks", "model.visual.merger", "layernorm"):
        assert any(part in n for n in got), part


def test_swift_trains_exactly_the_heal_set_on_the_72_expert_config():
    model = _qwen36_on_meta(72)
    params = dict(model.named_parameters())
    assert sum(p.numel() for p in params.values()) == 11_939_550_576      # addendum 2.3 step 3, untrimmed
    got = _swift_trainable(model, "moe_heal", "Qwen/Qwen3.6-35B-A3B")
    assert got == heal_names()
    assert sum(params[n].numel() for n in got) == 6_129_582_080          # addendum 2.3 step 4
    shapes = {n.split(".mlp.")[1]: tuple(params[n].shape) for n in got}
    assert shapes == {"experts.gate_up_proj": (72, 1024, 2048), "gate.weight": (72, 2048),
                      "shared_expert.gate_proj.weight": (512, 2048), "shared_expert.up_proj.weight": (512, 2048)}
    # everything else is frozen, including the routed down_proj, the shared expert's down_proj and gate, the ViT and
    # the merger (freeze_vit / freeze_aligner true)
    frozen = set(params) - got
    for part in ("self_attn.", "linear_attn.", "layernorm", "embed_tokens", "lm_head", "model.visual.blocks",
                 "model.visual.merger", "mlp.experts.down_proj", "mlp.shared_expert.down_proj",
                 "mlp.shared_expert_gate."):
        assert any(part in n for n in frozen), part
