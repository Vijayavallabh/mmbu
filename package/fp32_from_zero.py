"""Recover FP32 master values of FP32-required tensors from a DeepSpeed ZeRO checkpoint (Env A).

DeepSpeed bf16 training casts the whole module to BF16, so the trainer's model.safetensors stores
linear_attn.A_log / linear_attn.norm.weight in BF16, while the base checkpoint keeps them in FP32 (found by the
pipeline smoke test, 2026-10-03). The FP32 masters live in the ZeRO optimizer state. This writes them to
<checkpoint>/fp32_overrides.safetensors, which package.export applies with precedence over model.safetensors.

Frozen tensors (TRAINABLE=mlp_gate_up in train/sft.sh) have no optimizer state, hence no FP32 master: DeepSpeed's
zero_to_fp32 would return their BF16 module copy. Those listed as frozen in the ZeRO checkpoint (frozen_param_shapes)
take the FP32 value of the base model the run started from (args.json model_dir) instead, so they stay bit-identical
to the base.

Consistency check: every override must round to exactly the BF16 tensor the trainer saved (same step, same
names); otherwise nothing is written.

  source envs/train/env.sh && uv run --project envs/train --no-sync python -m package.fp32_from_zero <checkpoint>
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

FP32_SUFFIXES = ("linear_attn.A_log", "linear_attn.norm.weight")
_LAYER_KEY = re.compile(r"layers\.(\d+)\.(linear_attn\.(?:A_log|norm\.weight))$")


def _layer_key(name: str) -> tuple[int, str] | None:
    m = _LAYER_KEY.search(name)
    return (int(m.group(1)), m.group(2)) if m else None


def _frozen_keys(step: Path) -> set:
    """Layer keys of the parameters DeepSpeed saved as frozen in this ZeRO checkpoint (every rank file lists them all)."""
    import torch
    files = sorted(step.glob("*model_states.pt"))
    if not files:
        raise RuntimeError(f"no ZeRO model states in {step}")
    s = torch.load(str(files[0]), map_location="cpu", weights_only=False, mmap=True)
    return {lk for n in (s.get("frozen_param_shapes") or {}) if (lk := _layer_key(n)) is not None}


def _base_tensors(ckpt: Path, names: list[str]) -> tuple[Path, dict]:
    """The given tensors of the base model the run started from (ms-swift's args.json records its model_dir)."""
    import json

    from safetensors import safe_open
    base = Path(json.loads((ckpt / "args.json").read_text())["model_dir"])
    idx = base / "model.safetensors.index.json"
    shard = json.loads(idx.read_text())["weight_map"] if idx.exists() else dict.fromkeys(names, "model.safetensors")
    got = {}
    for n in names:
        if n in shard:
            with safe_open(str(base / shard[n]), "pt") as h:
                if n in h.keys():
                    got[n] = h.get_tensor(n)
    return base, got


def extract(ckpt: Path, out: Path | None = None) -> Path:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    saved = {}
    for f in sorted(ckpt.glob("*.safetensors")):
        if f.name == "fp32_overrides.safetensors":
            continue
        with safe_open(str(f), "pt") as h:
            for k in h.keys():
                if k.endswith(FP32_SUFFIXES):
                    saved[k] = h.get_tensor(k)
    if not saved:
        raise RuntimeError(f"no FP32-required tensors found in {ckpt}")
    tag = (ckpt / "latest").read_text().strip() if (ckpt / "latest").exists() else None
    frozen = _frozen_keys(ckpt / tag) if tag else set()
    from_base = [n for n in saved if _layer_key(n) in frozen]
    base, base_t = _base_tensors(ckpt, from_base) if from_base else (None, {})
    by_layer = {}
    if len(from_base) < len(saved):
        from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint
        masters = get_fp32_state_dict_from_zero_checkpoint(str(ckpt), tag=tag, lazy_mode=True)
        for k, v in masters.items():
            lk = _layer_key(k) if k.endswith(FP32_SUFFIXES) else None
            if lk is not None:
                by_layer[lk] = v
    overrides = {}
    for name, bf16 in saved.items():
        lk = _layer_key(name)
        if lk in frozen:                      # frozen: no FP32 master; it is still the base's value
            v = base_t.get(name)
            if v is None or v.dtype != torch.float32:
                raise RuntimeError(f"{name} was frozen, but the base {base} has no FP32 tensor of that name")
            if tuple(v.shape) != tuple(bf16.shape) or not torch.equal(v.to(bf16.dtype), bf16):
                raise RuntimeError(f"frozen {name} does not round to the saved weights (not the base's value?)")
            overrides[name] = v.clone()
            continue
        if lk not in by_layer:
            raise RuntimeError(f"no FP32 master for {name}")
        v = by_layer[lk]
        v = v.contiguous().float()            # lazy_mode tensors materialize on contiguous()
        if tuple(v.shape) != tuple(bf16.shape) or not torch.equal(v.to(bf16.dtype), bf16):
            raise RuntimeError(f"FP32 master for {name} does not round to the saved weights (different step?)")
        overrides[name] = v.clone()
    out = out or ckpt / "fp32_overrides.safetensors"
    src = f"deepspeed fp32 masters ({tag})" + (f"; {len(from_base)} frozen tensors from the base {base}" if from_base else "")
    save_file(overrides, str(out), metadata={"format": "pt", "source": src})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    p = extract(a.checkpoint, a.out)
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
