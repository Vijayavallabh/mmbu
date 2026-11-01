"""WiSE-FT weight-space interpolation between the stock base and a fine-tuned export (MMBU_PLAN.md WS4 "Merging").

  CUDA_VISIBLE_DEVICES="" uv run --project envs/train --no-sync python -m train.merge_wise \
      --base <stock HF snapshot dir> --ft /home/prachh/work/mmbu/ckpt/<run>/export --alpha 0.5 \
      --out /home/prachh/work/mmbu/ckpt/<merged run>/export

theta = theta_base + alpha * (theta_ft - theta_base), computed in fp32 and cast back to the fine-tuned tensor's dtype
(the FP32 linear-attention masters stay FP32). Tensors that exist only in the fine-tuned export are copied unchanged;
base-only tensors (the MTP head, which package.export drops) are not written. Every non-weight file (config,
tokenizer, chat template, processor configs) is copied from the fine-tuned export, so the merged model is packaged
exactly like the fine-tuned one. alpha = 1 reproduces the fine-tuned weights, alpha = 0 the base weights.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def _index(d: Path) -> dict[str, Path]:
    from safetensors import safe_open
    out = {}
    for f in sorted(d.glob("*.safetensors")):
        with safe_open(str(f), "pt") as s:
            for k in s.keys():
                out[k] = f
    return out


def merge(base: Path, ft: Path, out: Path, alpha: float) -> dict:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    if not 0.0 <= alpha <= 1.0:
        raise SystemExit(f"alpha must be in [0, 1], got {alpha}")
    base_idx = _index(base)
    out.mkdir(parents=True, exist_ok=True)
    stats = {"merged": 0, "copied_ft_only": 0, "base_only_dropped": 0}
    weight_map = {}
    for f in sorted(ft.glob("*.safetensors")):
        tensors = {}
        with safe_open(str(f), "pt") as s:
            meta = s.metadata()
            for k in s.keys():
                t = s.get_tensor(k)
                if k in base_idx:
                    with safe_open(str(base_idx[k]), "pt") as b:
                        tb = b.get_tensor(k)
                    if tb.shape != t.shape:
                        raise SystemExit(f"{k}: shape {tuple(t.shape)} vs base {tuple(tb.shape)}")
                    t = (tb.float() + alpha * (t.float() - tb.float())).to(t.dtype)
                    stats["merged"] += 1
                else:
                    stats["copied_ft_only"] += 1
                tensors[k] = t.contiguous()
                weight_map[k] = f.name
        save_file(tensors, str(out / f.name), metadata=meta)
    stats["base_only_dropped"] = len(set(base_idx) - set(weight_map))
    for p in ft.iterdir():
        if p.suffix != ".safetensors" and p.is_file():
            shutil.copy2(p, out / p.name)
    (out / "merge_wise.json").write_text(json.dumps({"base": str(base), "ft": str(ft), "alpha": alpha, **stats}, indent=1))
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, type=Path)
    ap.add_argument("--ft", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--alpha", required=True, type=float)
    a = ap.parse_args(argv)
    print(json.dumps(merge(a.base, a.ft, a.out, a.alpha)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
