"""TRAINABLE in train/sft.sh (train/trainable_args.sh): mlp_gate_up trains exactly the language model's MLP gate_proj
and up_proj weights (strategy update 2026-12-04, rows A2(a) and A4); the default keeps the full-SFT recipe.

Main env: the argument lists sft.sh passes, and the regex applied (re.search, as ms-swift's activate_parameters does)
to the tensor names of the real Qwen3.5-9B / 0.8B safetensors indexes in the HF cache.
Env A (torch + transformers + ms-swift; meta device, no GPU, no weights read): Qwen3_5ForConditionalGeneration built
from the real Qwen3.5-9B config; ms-swift's own TunerArguments._init_multimodal_full, freeze_parameters and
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
    res = trainable_args("mlp")
    assert res.returncode == 2 and "TRAINABLE must be" in res.stderr and res.stdout == ""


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


# ---------------------------------------------------------------------------------------------------- Env A (ms-swift)

def _swift_trainable(model, mode: str) -> set[str]:
    """Apply ms-swift's full-tuning freeze logic with the arguments sft.sh passes; return the trainable names."""
    import dataclasses
    from types import SimpleNamespace

    from transformers.utils import strtobool
    from swift.arguments.tuner_args import TunerArguments
    from swift.model import get_matched_model_meta
    from swift.utils import activate_parameters, freeze_parameters

    fields = {f.name: f for f in dataclasses.fields(TunerArguments)}
    vals = {}
    it = iter(args_of(mode))
    for flag in it:
        name, val = flag.removeprefix("--"), next(it)
        if name in ("vit_lr", "aligner_lr"):           # optimizer learning rates, not freezing arguments
            continue
        assert name in fields, f"{flag} is not an ms-swift TunerArguments field"
        typ = str(fields[name].type)
        vals[name] = bool(strtobool(val)) if "bool" in typ else float(val) if "float" in typ else val
    a = SimpleNamespace(**{n: (f.default_factory() if f.default_factory is not dataclasses.MISSING else f.default)
                           for n, f in fields.items()})
    a.__dict__.update(vals, tuner_type="full", model_meta=get_matched_model_meta("Qwen/Qwen3.5-9B"))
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
