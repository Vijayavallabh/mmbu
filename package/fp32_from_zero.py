"""Recover FP32 master values of FP32-required tensors from a DeepSpeed ZeRO checkpoint (Env A).

DeepSpeed bf16 training casts the whole module to BF16, so the trainer's model.safetensors stores
linear_attn.A_log / linear_attn.norm.weight in BF16, while the Qwen3.5 base checkpoints keep them in FP32 (found by the
pipeline smoke test, 2026-10-03). The FP32 masters live in the ZeRO optimizer state. This writes them to
<checkpoint>/fp32_overrides.safetensors, which package.export applies with precedence over model.safetensors.

Dtype-aware (2026-12-20, MoE route): an override is written only where the BASE model the run started from (args.json
model_dir) stores the tensor in F32. Qwen/Qwen3.6-35B-A3B stores these tensors in BF16 like the rest of its weights,
so its runs ship the trainer's BF16 values (the ones its forward pass used: ms-swift keeps the modules in FP32 only when
the checkpoint does) and get no override; package.export keeps the base's dtype. A frozen tensor the base stores in 16
bits must still equal the base's value bit for bit. When nothing needs an override, no file is written (an existing
one is left untouched; package.export does not apply entries for tensors the base keeps in 16 bits) and the run's
epilogue (train/sft.sh) still succeeds. Without args.json every tensor is treated as F32 in the base (the Qwen3.5 rule).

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
OVERRIDES = "fp32_overrides.safetensors"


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


def _base_dir(ckpt: Path) -> Path | None:
    """The base model the run started from (ms-swift's args.json records its model_dir), or None without args.json."""
    import json
    args = ckpt / "args.json"
    return Path(json.loads(args.read_text())["model_dir"]) if args.exists() else None


def _base_shards(base: Path, names: list[str]) -> dict:
    import json
    idx = base / "model.safetensors.index.json"
    return json.loads(idx.read_text())["weight_map"] if idx.exists() else dict.fromkeys(names, "model.safetensors")


def _base_dtypes(base: Path, names: list[str]) -> dict:
    """{name: safetensors dtype} of the given tensors in the base, from the headers (no tensor data is read)."""
    from package.safetensors_io import read_header
    shard = _base_shards(base, names)
    got, headers = {}, {}
    for n in names:
        if n in shard and (base / shard[n]).exists():
            if shard[n] not in headers:
                headers[shard[n]] = read_header(base / shard[n])[0]
            if n in headers[shard[n]]:
                got[n] = headers[shard[n]][n]["dtype"]
    return got


def _base_tensors(ckpt: Path, names: list[str]) -> tuple[Path, dict]:
    """The given tensors of the base model the run started from (ms-swift's args.json records its model_dir)."""
    from safetensors import safe_open
    base = _base_dir(ckpt)
    if base is None:
        raise RuntimeError(f"{ckpt} has no args.json: the base model of its frozen tensors is unknown")
    shard = _base_shards(base, names)
    got = {}
    for n in names:
        if n in shard:
            with safe_open(str(base / shard[n]), "pt") as h:
                if n in h.keys():
                    got[n] = h.get_tensor(n)
    return base, got


def extract(ckpt: Path, out: Path | None = None) -> Path | None:
    """Write the overrides and return their path; None when the base keeps every such tensor in 16 bits (nothing to
    override, no file written)."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    saved = {}
    for f in sorted(ckpt.glob("*.safetensors")):
        if f.name == OVERRIDES:
            continue
        with safe_open(str(f), "pt") as h:
            for k in h.keys():
                if k.endswith(FP32_SUFFIXES):
                    saved[k] = h.get_tensor(k)
    if not saved:
        raise RuntimeError(f"no FP32-required tensors found in {ckpt}")
    base_dir = _base_dir(ckpt)
    base_dt = _base_dtypes(base_dir, sorted(saved)) if base_dir is not None else {}
    keep16 = {n for n in saved if base_dt.get(n, "F32") != "F32"}       # the base stores them in 16 bits
    tag = (ckpt / "latest").read_text().strip() if (ckpt / "latest").exists() else None
    frozen = _frozen_keys(ckpt / tag) if tag else set()
    frozen16 = sorted(n for n in keep16 if _layer_key(n) in frozen)
    if frozen16:                              # never trained: must still be the base's value, bit for bit
        base, base_t = _base_tensors(ckpt, frozen16)
        for n in frozen16:
            v = base_t.get(n)
            if v is None or v.dtype != saved[n].dtype or not torch.equal(v, saved[n]):
                raise RuntimeError(f"frozen {n} is not the base's {base_dt[n]} value (base {base})")
    todo = {n: t for n, t in saved.items() if n not in keep16}
    if not todo:
        return None
    from_base = [n for n in todo if _layer_key(n) in frozen]
    base, base_t = _base_tensors(ckpt, from_base) if from_base else (None, {})
    by_layer = {}
    if len(from_base) < len(todo):
        from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint
        masters = get_fp32_state_dict_from_zero_checkpoint(str(ckpt), tag=tag, lazy_mode=True)
        for k, v in masters.items():
            lk = _layer_key(k) if k.endswith(FP32_SUFFIXES) else None
            if lk is not None:
                by_layer[lk] = v
    overrides = {}
    for name, bf16 in todo.items():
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
    out = out or ckpt / OVERRIDES
    src = f"deepspeed fp32 masters ({tag})" + (f"; {len(from_base)} frozen tensors from the base {base}" if from_base else "")
    if keep16:
        src += f"; {len(keep16)} tensors the base stores in 16 bits not overridden"
    save_file(overrides, str(out), metadata={"format": "pt", "source": src})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    p = extract(a.checkpoint, a.out)
    if p is None:
        stale = a.checkpoint / OVERRIDES
        print(f"nothing to override: the base stores every FP32-required tensor of {a.checkpoint} in 16 bits; no file "
              "written" + (f" ({stale} exists from an earlier run and is left as it is; package.export does not apply "
                           "its entries for tensors the base keeps in 16 bits)" if stale.exists() else ""))
    else:
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
