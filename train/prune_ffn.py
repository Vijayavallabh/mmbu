"""FFN-only structured pruning of the Qwen3.5 text decoder (feat-023, Track 3 line T3-L2).

MMBU_PLAN.md section 4 (T3-L2) and WS4 "4B line": SFT the full Qwen3.5-4B (4.54B parameters), estimate the
importance of every channel of each text-decoder MLP's intermediate dimension on MMBU-shaped calibration samples,
keep the top-k channels in every layer (the same k everywhere), then recover with logit KD from the unpruned SFT'd
model as teacher (train/kd.sh).

What is pruned
- Only the text-decoder SwiGLU MLPs `model.language_model.layers.<i>.mlp`, y = down(act_fn(gate x) * up x): the
  kept rows of gate_proj / up_proj and the matching columns of down_proj are sliced out, and config
  `text_config.intermediate_size` becomes k (top-level `intermediate_size` too, if a config has one).
- Untouched, copied byte-exact: embeddings (tied lm_head), attention and Gated DeltaNet (linear-attention) blocks,
  including the FP32 `linear_attn.A_log` / `linear_attn.norm.weight` tensors (no tensor is ever re-cast; BF16 is
  sliced as its raw 16-bit pattern), all norms, the whole vision tower and merger. Tokenizer, processor, chat
  template, generation config and LICENSE files are copied verbatim (package.export.SIBLING_FILES plus
  generation_config.json etc.); nothing is written by a transformers save_pretrained.
- MTP heads (`mtp.*`) are dropped: they are outside the Track 3 count, package.export drops them anyway, and their
  MLPs would no longer match the new intermediate_size. A `fp32_overrides.safetensors` (DeepSpeed FP32 masters,
  package.fp32_from_zero) takes precedence over the trainer's BF16 copies, exactly as in package.export.

Parameter arithmetic (Qwen3.5-4B: 32 layers, hidden 2560, tied embeddings, no MTP in the export): each MLP channel
holds 3 x 2560 weights, so 9216 -> 6912 removes 32 x 3 x 2560 x 2304 = 566,231,040 parameters:
4,539,265,536 -> 3,973,034,496 (< 4.0e9; matches the plan). The largest k under the 4.0e9 limit is 7021 (6912 is
the largest multiple of 128). The CLI prints the census of the written checkpoint (package.param_count), checks it
equals source - removed - dropped, and with --limit / --track 3 fails at or above the limit.

Importance criteria (--importance)
- activation (default; Env A, one GPU): mean |act_fn(gate x) * up x| per channel, i.e. the mean absolute input of
  down_proj (Minitron-style activation importance, arXiv:2407.14679), pooled over tokens of N samples drawn with a
  fixed seed from an SFT jsonl (e.g. /home/prachh/work/mmbu/sft/v3a/full.jsonl). Samples are encoded with ms-swift's
  qwen3_5 template exactly as in train/sft.sh (non-thinking prefix, norm_bbox none, IMAGE_MIN/MAX_TOKEN_NUM
  64/16384, max_length 16384) and run in padding-free batches (FLA / flash-attn varlen kernels see sample
  boundaries). --calib-tokens response (default) pools over the response-predicting positions, i.e. positions whose
  next-token label is a response token (where the SFT and KD losses act); --calib-tokens all pools over every token
  (image and prompt tokens included). Samples that fail to encode (too long, unreadable image) are skipped and
  counted; every input path goes through data_engine.guard.
- weight (fallback; CPU only, no torch): ||gate_j||_2 * ||up_j||_2 * ||down_:,j||_2, the product of the norms of the
  channel's three weight vectors, read directly from the safetensors bytes (works in the main env).
- --scale-by-down-norm multiplies the activation score by ||down_:,j||_2, the expected size of the channel's
  contribution to the residual stream (Wanda-like). Off by default.
- --load-importance reuses a saved importance.npy (e.g. to re-prune at another k without a GPU).
Ties are broken by channel index (stable); kept channels stay in their original order.

Outputs in --out: sharded safetensors + model.safetensors.index.json, config.json, verbatim tokenizer/processor
files, importance.npy ([layers, intermediate] float64 scores) and prune_report.json (criterion, calibration
statistics, per-layer fraction of importance retained, census before/after, package.export.verify result when the
source is an exported checkpoint). After KD, package the student with
`package.export --checkpoint <kd checkpoint> --out <dir> --sibling Qwen/Qwen3.5-4B --track 3`.

Usage
  # activation importance on one free GPU (Env A):
  source envs/train/env.sh && CUDA_VISIBLE_DEVICES=<gpu> uv run --project envs/train --no-sync \
      python -m train.prune_ffn --model /home/prachh/work/mmbu/ckpt/sft_t3_4b_v2b/export \
      --out /home/prachh/work/mmbu/ckpt/prune_t3_4b_v2b_6912 --keep 6912 \
      --calib /home/prachh/work/mmbu/sft/v3a/full.jsonl --n-calib 256 --track 3
  # weight-magnitude fallback (main env, CPU only):
  uv run python -m train.prune_ffn --model <hf_dir> --out <dir> --keep 6912 --importance weight --track 3
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import random
import re
import shutil
import struct
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable

import numpy as np

from data_engine.guard import assert_not_quarantined
from package.export import FP32_SUFFIXES, OVERRIDES, SIBLING_FILES, TRACK3_LIMIT, verify
from package.param_count import census
from package.safetensors_io import DTYPE_BYTES, iter_tensors, numel, read_header

# text-decoder MLP weights only: vision blocks (`model.visual.blocks.N.mlp.linear_fc*`) and MTP never match
MLP_RE = re.compile(r"^(?:model\.language_model\.|model\.|language_model\.model\.|language_model\.)?"
                    r"layers\.(?P<layer>\d+)\.mlp\.(?P<proj>gate_proj|up_proj|down_proj)\.weight$")
DOWN_MODULE_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.down_proj$")
PROJ_AXIS = {"gate_proj": 0, "up_proj": 0, "down_proj": 1}   # axis holding the intermediate dimension
COPY_FILES = list(dict.fromkeys(SIBLING_FILES + ["generation_config.json", "special_tokens_map.json",
                                                 "added_tokens.json", "processor_config.json"]))
NP_DTYPES = {"F64": "<f8", "F32": "<f4", "F16": "<f2", "BF16": "<u2", "I64": "<i8", "I32": "<i4", "I16": "<i2",
             "I8": "i1", "U8": "u1", "BOOL": "?"}
MAX_SHARD_BYTES = 5 << 30
PLAN_4B_PARAMS = (4_539_265_536, 9216, 6912, 3_973_034_496)     # MMBU_PLAN.md section 4, T3-L2


# ---------------------------------------------------------------- safetensors tensors as numpy (no torch needed)

def _sources(model_dir: Path) -> list[Path]:
    files = sorted(p for p in Path(model_dir).glob("*.safetensors") if p.name != OVERRIDES)
    if not files:
        raise FileNotFoundError(f"no safetensors in {model_dir}")
    if (Path(model_dir) / OVERRIDES).exists():
        files.insert(0, Path(model_dir) / OVERRIDES)   # FP32 masters win (first occurrence), as in package.export
    return files


def _load(fp: Path, start: int, end: int, dtype: str, shape) -> np.ndarray:
    """Raw tensor bytes as a numpy array; BF16 comes back as its uint16 bit pattern (slicing never re-casts)."""
    with open(fp, "rb") as f:
        f.seek(start)
        buf = f.read(end - start)
    return np.frombuffer(buf, dtype=np.dtype(NP_DTYPES[dtype])).reshape([int(s) for s in shape])


def to_float32(arr: np.ndarray, dtype: str) -> np.ndarray:
    if dtype == "BF16":
        return (arr.astype(np.uint32) << 16).view(np.float32)
    return arr.astype(np.float32)


def read_tensors(model_dir: str | Path) -> dict[str, tuple[str, np.ndarray]]:
    """name -> (dtype, raw array) for every tensor of a checkpoint directory (small models / tests)."""
    return {n: (dt, _load(fp, s, e, dt, shape)) for n, dt, shape, fp, s, e in iter_tensors(_sources(Path(model_dir)))}


def _text_cfg(cfg: dict) -> dict:
    return cfg["text_config"] if isinstance(cfg.get("text_config"), dict) else cfg


def mlp_index(model_dir: str | Path) -> dict[int, dict[str, tuple]]:
    """layer -> proj -> (name, dtype, shape, file, start, end) for the text-decoder MLP weights."""
    out: dict[int, dict[str, tuple]] = defaultdict(dict)
    for t in iter_tensors(_sources(Path(model_dir))):
        m = MLP_RE.match(t[0])
        if m and not t[0].startswith("mtp."):
            out[int(m["layer"])][m["proj"]] = t
    return dict(out)


def _mlp_f32(t: tuple) -> np.ndarray:
    name, dtype, shape, fp, s, e = t
    return to_float32(_load(fp, s, e, dtype, shape), dtype)


# ---------------------------------------------------------------- importance and channel selection

def weight_importance(model_dir: str | Path) -> np.ndarray:
    """[layers, intermediate] = ||gate_j|| * ||up_j|| * ||down_:,j|| (float64)."""
    idx = mlp_index(model_dir)
    rows = []
    for li in sorted(idx):
        g, u, d = (_mlp_f32(idx[li][p]) for p in ("gate_proj", "up_proj", "down_proj"))
        rows.append(np.linalg.norm(g.astype(np.float64), axis=1) * np.linalg.norm(u.astype(np.float64), axis=1)
                    * np.linalg.norm(d.astype(np.float64), axis=0))
    return np.stack(rows)


def down_norms(model_dir: str | Path) -> np.ndarray:
    """[layers, intermediate] = ||down_:,j|| (float64)."""
    idx = mlp_index(model_dir)
    return np.stack([np.linalg.norm(_mlp_f32(idx[li]["down_proj"]).astype(np.float64), axis=0) for li in sorted(idx)])


def select_channels(scores: np.ndarray, k: int) -> np.ndarray:
    """Top-k channels per layer by score -> [layers, k] int64 indices in increasing (original) order.
    Ties go to the lower channel index."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2:
        raise ValueError(f"scores must be [layers, intermediate], got shape {scores.shape}")
    if not 0 < k <= scores.shape[1]:
        raise ValueError(f"k={k} must be in [1, {scores.shape[1]}]")
    if not np.isfinite(scores).all():
        raise ValueError("importance scores contain NaN/inf")
    top = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    return np.sort(top, axis=1).astype(np.int64)


class ChannelStats:
    """Sum of |input| per channel of every text-decoder down_proj, i.e. |act_fn(gate x) * up x|, over the tokens
    selected by `mask` (bool, one entry per token of the current forward; None = all tokens). Works for any HF
    Qwen3.5-style model (forward pre-hooks); call `remove()` when done."""

    def __init__(self, model):
        mods = []
        for name, mod in model.named_modules():
            if "visual" in name or name.startswith("mtp") or ".mtp." in name:
                continue
            m = DOWN_MODULE_RE.search(name)
            if m:
                mods.append((int(m.group(1)), name, mod))
        mods.sort(key=lambda t: t[0])
        if not mods or [i for i, *_ in mods] != list(range(len(mods))):
            raise RuntimeError(f"text-decoder down_proj modules not found or not contiguous: {[n for _, n, _ in mods][:4]}")
        self.names = [n for _, n, _ in mods]
        self.sums: list = [None] * len(mods)
        self.tokens = 0
        self.mask = None
        self._handles = [mod.register_forward_pre_hook(self._hook(i)) for i, (_, _, mod) in enumerate(mods)]

    def _hook(self, i: int) -> Callable:
        def fn(module, args):
            import torch

            x = args[0].reshape(-1, args[0].shape[-1])
            if self.mask is not None:
                m = self.mask.reshape(-1).to(x.device)
                if m.numel() != x.shape[0]:
                    raise RuntimeError(f"mask has {m.numel()} entries for {x.shape[0]} tokens")
                x = x[m]
            s = x.abs().sum(0, dtype=torch.float64)
            self.sums[i] = s if self.sums[i] is None else self.sums[i] + s
        return fn

    def mean_abs(self) -> np.ndarray:
        if not self.tokens or any(s is None for s in self.sums):
            raise RuntimeError("no calibration tokens were seen")
        return np.stack([s.cpu().numpy() for s in self.sums]) / self.tokens

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []


def activation_importance(model_dir: str | Path, calib: str | Path, n_samples: int, *, seed: int = 0,
                          calib_tokens: str = "response", batch_tokens: int = 16384,
                          max_length: int = 16384) -> tuple[np.ndarray, dict]:
    """Mean |act_fn(gate x) * up x| per channel over `n_samples` SFT samples (Env A, CUDA). Returns (scores, info)."""
    import torch

    os.environ.setdefault("IMAGE_MIN_TOKEN_NUM", "64")       # as train/sft.sh (the shipped processor's range)
    os.environ.setdefault("IMAGE_MAX_TOKEN_NUM", "16384")
    from swift import get_model_processor, get_template
    from swift.utils import to_device

    assert_not_quarantined(model_dir)
    assert_not_quarantined(calib)
    model, processor = get_model_processor(str(model_dir), torch_dtype=torch.bfloat16, attn_impl="flash_attn",
                                           use_hf=True, device_map="cuda", model_type="qwen3_5")
    model.eval()
    for c in (model.config, getattr(model.config, "text_config", None)):
        if c is not None:
            c.use_cache = False          # the template's pre-forward hook drops per-call use_cache
    template = get_template(processor, max_length=max_length, template_type="qwen3_5", norm_bbox="none",
                            padding_free=True, add_non_thinking_prefix=True)
    template.set_mode("train")
    template.model = model               # as ms-swift's SFT pipeline does (the packed rope index needs the model)

    lines = Path(calib).read_text().splitlines()
    order = list(range(len(lines)))
    random.Random(seed).shuffle(order)
    stats = ChannelStats(model)
    batch: list[dict] = []
    info = {"calib": str(calib), "seed": seed, "calib_tokens": calib_tokens, "n_requested": n_samples,
            "n_samples": 0, "n_skipped": 0, "n_tokens_total": 0, "n_tokens_pooled": 0, "batches": 0}
    datasets: Counter = Counter()

    def flush():
        inputs = template.data_collator(batch)
        labels = inputs.pop("labels")
        if calib_tokens == "response":
            mask = torch.zeros_like(labels, dtype=torch.bool)
            mask[:, :-1] = labels[:, 1:] != -100          # positions whose next token is a response token
        else:
            mask = torch.ones_like(labels, dtype=torch.bool)
        stats.mask = mask
        stats.tokens += int(mask.sum())
        info["n_tokens_total"] += int(labels.numel())
        info["batches"] += 1
        with torch.no_grad():
            model(**to_device(inputs, model.device), logits_to_keep=1)
        batch.clear()

    template.register_post_encode_hook([model])
    try:
        n_batch_tokens = 0
        for j in order:
            if info["n_samples"] >= n_samples:
                break
            row = json.loads(lines[j])
            for img in row.get("images") or []:
                assert_not_quarantined(img)              # never inside the try: a ComplianceError must propagate
            try:
                enc = template.encode(dict(row), return_length=True)
            except Exception:                            # too long for max_length / unreadable image
                info["n_skipped"] += 1
                continue
            length = int(enc["length"])
            if batch and n_batch_tokens + length > batch_tokens:
                flush()
                n_batch_tokens = 0
            batch.append(enc)
            n_batch_tokens += length
            info["n_samples"] += 1
            imgs = row.get("images") or []
            datasets[Path(imgs[0]).parent.name if imgs else "text"] += 1
        if batch:
            flush()
    finally:
        template.remove_post_encode_hook()
        stats.remove()
    info["n_tokens_pooled"] = stats.tokens
    info["n_datasets"] = len(datasets)
    info["top_datasets"] = dict(datasets.most_common(10))
    scores = stats.mean_abs()
    del model
    torch.cuda.empty_cache()
    return scores, info


# ---------------------------------------------------------------- writing the pruned checkpoint

Emitter = Callable[[object], int]


def _copy_emitter(fp: Path, start: int, end: int) -> Emitter:
    def emit(out) -> int:
        n = 0
        with open(fp, "rb") as f:
            f.seek(start)
            remaining = end - start
            while remaining:
                chunk = f.read(min(remaining, 64 << 20))
                if not chunk:
                    raise EOFError(f"{fp} truncated")
                out.write(chunk)
                n += len(chunk)
                remaining -= len(chunk)
        return n
    return emit


def _slice_emitter(fp: Path, start: int, end: int, dtype: str, shape, idx: np.ndarray, axis: int) -> Emitter:
    def emit(out) -> int:
        b = np.ascontiguousarray(np.take(_load(fp, start, end, dtype, shape), idx, axis=axis)).tobytes()
        out.write(b)
        return len(b)
    return emit


def _array_emitter(arr: np.ndarray) -> Emitter:
    def emit(out) -> int:
        b = np.ascontiguousarray(arr).tobytes()
        out.write(b)
        return len(b)
    return emit


def _nbytes(dtype: str, shape) -> int:
    return numel(shape) * DTYPE_BYTES[dtype]


def _write_shard(path: Path, entries: list[tuple[str, str, list, Emitter]]) -> None:
    header, off = {}, 0
    for name, dtype, shape, _ in entries:
        size = _nbytes(dtype, shape)
        header[name] = {"dtype": dtype, "shape": [int(s) for s in shape], "data_offsets": [off, off + size]}
        off += size
    header["__metadata__"] = {"format": "pt"}
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * ((8 - len(raw) % 8) % 8)               # 8-byte alignment like the reference implementation
    with open(path, "wb") as out:
        out.write(struct.pack("<Q", len(raw)))
        out.write(raw)
        for name, dtype, shape, emit in entries:
            n = emit(out)
            if n != _nbytes(dtype, shape):
                raise RuntimeError(f"{name}: wrote {n} bytes, expected {_nbytes(dtype, shape)}")


def _write_sharded(out_dir: Path, entries: list, max_shard_bytes: int = MAX_SHARD_BYTES) -> list[Path]:
    entries = sorted(entries, key=lambda t: t[0])
    shards, cur, cur_bytes = [], [], 0
    for t in entries:
        size = _nbytes(t[1], t[2])
        if cur and cur_bytes + size > max_shard_bytes:
            shards.append(cur)
            cur, cur_bytes = [], 0
        cur.append(t)
        cur_bytes += size
    if cur:
        shards.append(cur)
    if len(shards) == 1:
        p = out_dir / "model.safetensors"
        _write_shard(p, shards[0])
        return [p]
    written, weight_map, total = [], {}, 0
    for i, shard in enumerate(shards, 1):
        fname = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
        _write_shard(out_dir / fname, shard)
        for t in shard:
            weight_map[t[0]] = fname
            total += _nbytes(t[1], t[2])
        written.append(out_dir / fname)
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=2))
    return written


def save_tensors(path: str | Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    """Write {name: (safetensors dtype, raw array)} as one safetensors file (BF16 given as uint16 bits)."""
    _write_shard(Path(path), [(n, dt, list(a.shape), _array_emitter(a.astype(np.dtype(NP_DTYPES[dt]), copy=False)))
                              for n, (dt, a) in sorted(tensors.items())])


def prune_checkpoint(model_dir: str | Path, out_dir: str | Path, keep: np.ndarray,
                     max_shard_bytes: int = MAX_SHARD_BYTES) -> dict:
    """Keep channels `keep` ([layers, k], increasing) of every text-decoder MLP; copy everything else byte-exact;
    drop MTP; rewrite intermediate_size; copy tokenizer/processor files verbatim."""
    model_dir, out_dir = Path(model_dir), Path(out_dir)
    if out_dir.resolve() == model_dir.resolve():
        raise ValueError("output directory must differ from the source checkpoint")
    cfg = json.loads((model_dir / "config.json").read_text())
    tcfg = _text_cfg(cfg)
    n_layers, inter = int(tcfg["num_hidden_layers"]), int(tcfg["intermediate_size"])
    keep = np.asarray(keep, dtype=np.int64)
    if keep.ndim != 2 or keep.shape[0] != n_layers or keep.shape[1] < 1:
        raise ValueError(f"keep must be [num_hidden_layers={n_layers}, k>=1], got shape {keep.shape}")
    k = int(keep.shape[1])
    for li, row in enumerate(keep):
        if row[0] < 0 or row[-1] >= inter or np.any(np.diff(row) <= 0):
            raise ValueError(f"layer {li}: kept channel indices must be strictly increasing within [0, {inter})")

    entries, done = [], defaultdict(set)
    removed = dropped = 0
    for name, dtype, shape, fp, s, e in iter_tensors(_sources(model_dir)):
        if name.startswith("mtp."):
            dropped += numel(shape)
            continue
        m = MLP_RE.match(name)
        if m is None:
            entries.append((name, dtype, list(shape), _copy_emitter(fp, s, e)))
            continue
        li, proj = int(m["layer"]), m["proj"]
        axis = PROJ_AXIS[proj]
        if li >= n_layers or len(shape) != 2 or int(shape[axis]) != inter:
            raise ValueError(f"{name} {shape}: does not match num_hidden_layers={n_layers}, intermediate_size={inter}")
        new_shape = list(shape)
        new_shape[axis] = k
        entries.append((name, dtype, new_shape, _slice_emitter(fp, s, e, dtype, shape, keep[li], axis)))
        removed += numel(shape) - numel(new_shape)
        done[li].add(proj)
    missing = [li for li in range(n_layers) if done.get(li) != set(PROJ_AXIS)]
    if missing:
        raise ValueError(f"gate/up/down_proj weights missing for layers {missing}")

    out_dir.mkdir(parents=True, exist_ok=True)
    for old in list(out_dir.glob("*.safetensors")) + list(out_dir.glob("model.safetensors.index.json")):
        old.unlink()
    shards = _write_sharded(out_dir, entries, max_shard_bytes)

    tcfg["intermediate_size"] = k                   # tcfg aliases cfg["text_config"] (or cfg for text-only models)
    if tcfg is not cfg and "intermediate_size" in cfg:
        cfg["intermediate_size"] = k
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    copied = []
    for f in COPY_FILES:
        if (model_dir / f).is_file():
            shutil.copyfile(model_dir / f, out_dir / f)
            copied.append(f)
    return {"num_layers": n_layers, "intermediate_size_before": inter, "intermediate_size_after": k,
            "params_removed": removed, "params_dropped_mtp": dropped, "shards": [p.name for p in shards],
            "copied_files": copied}


def fp32_report(model_dir: str | Path) -> dict:
    dtypes = {}
    for fp in _sources(Path(model_dir)):
        header, _ = read_header(fp)
        for n, meta in header.items():
            if n.endswith(FP32_SUFFIXES) and n not in dtypes:
                dtypes[n] = meta["dtype"]
    return {"n": len(dtypes), "not_f32": sorted(n for n, d in dtypes.items() if d != "F32")}


def max_k_under(limit: int, total: int, n_layers: int, hidden: int, inter: int) -> int:
    """Largest k with total - 3*hidden*(inter-k)*n_layers < limit."""
    base = total - 3 * hidden * inter * n_layers
    return int((limit - 1 - base) // (3 * hidden * n_layers))


# ---------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description="FFN-only structured pruning of the Qwen3.5 text decoder (feat-023)")
    ap.add_argument("--model", required=True, type=Path, help="HF checkpoint dir (e.g. an export of the SFT'd 4B)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--keep", required=True, type=int, help="channels kept per layer (same k in every layer)")
    ap.add_argument("--importance", choices=["activation", "weight"], default="activation")
    ap.add_argument("--calib", type=Path, help="SFT jsonl for activation importance")
    ap.add_argument("--n-calib", type=int, default=256)
    ap.add_argument("--calib-tokens", choices=["response", "all"], default="response")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-tokens", type=int, default=16384, help="padding-free calibration batch size in tokens")
    ap.add_argument("--max-length", type=int, default=16384)
    ap.add_argument("--scale-by-down-norm", action="store_true")
    ap.add_argument("--load-importance", type=Path, default=None, help="reuse a saved importance.npy")
    ap.add_argument("--limit", type=int, default=None, help="fail if the pruned total >= limit")
    ap.add_argument("--track", type=int, choices=[2, 3], default=None, help="3 = also enforce the 4.0e9 limit")
    a = ap.parse_args(argv)

    assert_not_quarantined(a.model)
    cfg = json.loads((a.model / "config.json").read_text())
    tcfg = _text_cfg(cfg)
    n_layers, inter = int(tcfg["num_hidden_layers"]), int(tcfg["intermediate_size"])
    calib_info = None
    if a.load_importance:
        scores, criterion = np.load(a.load_importance), f"loaded:{a.load_importance}"
    elif a.importance == "weight":
        scores, criterion = weight_importance(a.model), "weight: ||gate_j||*||up_j||*||down_:,j||"
    else:
        if a.calib is None:
            ap.error("--importance activation needs --calib <sft.jsonl>")
        scores, calib_info = activation_importance(a.model, a.calib, a.n_calib, seed=a.seed,
                                                   calib_tokens=a.calib_tokens, batch_tokens=a.batch_tokens,
                                                   max_length=a.max_length)
        criterion = f"activation: mean |act_fn(gate x)*up x| over {a.calib_tokens} tokens"
    if a.scale_by_down_norm:
        scores = scores * down_norms(a.model)
        criterion += " x ||down_:,j||"
    if scores.shape != (n_layers, inter):
        raise ValueError(f"importance shape {scores.shape} != ({n_layers}, {inter})")
    keep = select_channels(scores, a.keep)

    before = census(a.model)
    summary = prune_checkpoint(a.model, a.out, keep)
    np.save(a.out / "importance.npy", scores)
    after = census(a.out)
    expected = before["total"] - summary["params_removed"] - summary["params_dropped_mtp"]
    hidden = int(tcfg["hidden_size"])
    retained = np.take_along_axis(scores, keep, axis=1).sum(1) / scores.sum(1)
    limit = TRACK3_LIMIT if a.track == 3 and a.limit is None else a.limit
    report = {
        "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "source": str(a.model), "keep": a.keep, "criterion": criterion, "calibration": calib_info,
        **summary,
        "total_before": before["total"], "total_after": after["total"], "census_after": after,
        "census_consistent": after["total"] == expected,
        "matches_plan_4b": (before["total"], inter, a.keep) == PLAN_4B_PARAMS[:3] and after["total"] == PLAN_4B_PARAMS[3],
        "max_k_under_4e9": max_k_under(TRACK3_LIMIT, before["total"] - summary["params_dropped_mtp"], n_layers,
                                       hidden, inter),
        "retained_importance_fraction": {"min": float(retained.min()), "mean": float(retained.mean()),
                                         "max": float(retained.max()), "per_layer": [round(float(r), 4) for r in retained]},
        "fp32_tensors": fp32_report(a.out),
    }
    if all((a.out / f).exists() for f in ("tokenizer_config.json", "chat_template.jinja", "generation_config.json")):
        report["export_verify"] = verify(a.out, a.track)
    problems = []
    if not report["census_consistent"]:
        problems.append(f"census {after['total']:,} != source - removed - dropped = {expected:,}")
    if report["fp32_tensors"]["not_f32"]:
        problems.append(f"FP32-required tensors not F32: {report['fp32_tensors']['not_f32'][:2]}")
    if limit is not None and after["total"] >= limit:
        problems.append(f"total {after['total']:,} >= limit {limit:,}")
    if report.get("export_verify") and not report["export_verify"]["ok"]:
        problems.extend(report["export_verify"]["problems"])
    report["problems"] = problems
    report["ok"] = not problems
    (a.out / "prune_report.json").write_text(json.dumps(report, indent=2) + "\n")
    brief = {k: report[k] for k in ("total_before", "total_after", "params_removed", "intermediate_size_after",
                                    "census_consistent", "matches_plan_4b", "max_k_under_4e9", "problems", "ok")}
    brief["retained_importance_mean"] = report["retained_importance_fraction"]["mean"]
    print(json.dumps(brief, indent=2))
    if problems:
        raise SystemExit("prune verification FAILED: " + "; ".join(problems))
    return report


if __name__ == "__main__":
    main()
