"""Recover FP32 master values of FP32-required tensors from a DeepSpeed ZeRO checkpoint (Env A).

DeepSpeed bf16 training casts the whole module to BF16, so the trainer's model.safetensors stores
linear_attn.A_log / linear_attn.norm.weight in BF16, while the base checkpoint keeps them in FP32 (found by the
pipeline smoke test, 2026-10-03). The FP32 masters live in the ZeRO optimizer state. This writes them to
<checkpoint>/fp32_overrides.safetensors, which package.export applies with precedence over model.safetensors.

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


def extract(ckpt: Path, out: Path | None = None) -> Path:
    import torch
    from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint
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
    masters = get_fp32_state_dict_from_zero_checkpoint(str(ckpt), tag=tag, lazy_mode=True)
    by_layer = {}
    for k, v in masters.items():
        lk = _layer_key(k) if k.endswith(FP32_SUFFIXES) else None
        if lk is not None:
            by_layer[lk] = v
    overrides = {}
    for name, bf16 in saved.items():
        lk = _layer_key(name)
        if lk not in by_layer:
            raise RuntimeError(f"no FP32 master for {name}")
        v = by_layer[lk]
        v = v.contiguous().float()            # lazy_mode tensors materialize on contiguous()
        if tuple(v.shape) != tuple(bf16.shape) or not torch.equal(v.to(bf16.dtype), bf16):
            raise RuntimeError(f"FP32 master for {name} does not round to the saved weights (different step?)")
        overrides[name] = v.clone()
    out = out or ckpt / "fp32_overrides.safetensors"
    save_file(overrides, str(out), metadata={"format": "pt", "source": f"deepspeed fp32 masters ({tag})"})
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
