"""Structural and byte-level checks for the Track-3 MoE route (Qwen/Qwen3.6-35B-A3B; docs/overhaul_addendum_moe_2026-12-20.md,
approved by the user on 2026-12-20 09:35 CET), from safetensors headers and raw bytes only: no torch, no GPU, main env.

  check-dir      A model directory (the X_P pruned base before its heal, or an export) is a Qwen3_5Moe model with E routed
                 experts per layer: config.json (architecture, E, top-8, 40 layers, hidden 2048, expert widths 512),
                 every layer's router mlp.gate.weight [E, 2048] and its E experts, either fused as on the Hub
                 (experts.gate_up_proj [E, 1024, 2048], experts.down_proj [E, 2048, 512]) or per expert as ms-swift's
                 save under transformers 5.16.1 writes them (MoE run 1's checkpoint-10124: experts.<e>.gate_proj /
                 up_proj [512, 2048] and down_proj [2048, 512], e = 0..E-1), no mtp.* tensor, the safetensors files
                 exactly those of the index, and the parameter total (default: the untrimmed total for E,
                 11,939,550,576 for 72 and 35,107,181,936 for 256).
  verify-export  D-1 (addendum 1.5): an MoE run's export holds every tensor of the checkpoint it was made from, byte for
                 byte, so the checkpoint can be deleted (tools/moe/d1_delete_checkpoint.sh) without losing its weights.
                 A tensor may differ in dtype only as F32 in the export against BF16 in the checkpoint, when the F32
                 bytes are the checkpoint's fp32_overrides.safetensors entry or the exact widening of the BF16 value, and
                 they round (bfloat16, nearest even) to the checkpoint's bytes. Plus check-dir on the export and the
                 export's config against the checkpoint's. Writes a JSON record (--out), exit 1 on any problem.

  uv run --no-sync python -m tools.moe.moe_checks check-dir <dir> --experts 72 [--total N] [--require-tokenizer]
  uv run --no-sync python -m tools.moe.moe_checks verify-export --checkpoint <ckpt dir> --export <dir> --experts 72 \\
      [--total N] [--out <json>] [--workers 8]
--geometry L,H,I,K,S,E0,T0 (layers, hidden, expert width, top-k, shared-expert width, base experts, base total) replaces
the Qwen3.6-35B-A3B geometry; only tests use it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from array import array
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from package.safetensors_io import iter_tensors, numel, read_header

OVERRIDES = "fp32_overrides.safetensors"      # package.fp32_from_zero's FP32 masters inside a checkpoint
ARCH = "Qwen3_5MoeForConditionalGeneration"
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "preprocessor_config.json", "chat_template.jinja")
CHUNK = 16 << 20


@dataclass(frozen=True)
class Geometry:
    layers: int = 40
    hidden: int = 2048
    moe_inter: int = 512
    top_k: int = 8
    shared_inter: int = 512
    base_experts: int = 256
    base_total: int = 35_107_181_936          # Qwen3.6-35B-A3B without its MTP head [M headers; c_training 2.1]

    @property
    def per_expert_layer(self) -> int:        # one expert's gate_up + down in one layer: 3,145,728
        return 2 * self.moe_inter * self.hidden + self.hidden * self.moe_inter

    def total(self, experts: int) -> int:
        """Untrimmed parameter total with `experts` routed experts per layer (router rows included)."""
        return self.base_total - self.layers * (self.base_experts - experts) * (self.per_expert_layer + self.hidden)

    def active(self, total: int, experts: int) -> int:
        """Active parameters: total - routed x (1 - k/E), the addendum 2.5 formula."""
        return total - self.layers * (experts - self.top_k) * self.per_expert_layer


QWEN36 = Geometry()


def parse_geometry(s: str | None) -> Geometry:
    if not s:
        return QWEN36
    v = [int(x) for x in s.split(",")]
    if len(v) != 7:
        raise ValueError("--geometry takes 7 integers: layers,hidden,moe_inter,top_k,shared_inter,base_experts,base_total")
    return Geometry(*v)


def model_files(d: Path) -> tuple[list[Path], list[str]]:
    """The safetensors files a loader reads (the index's files, or the single model.safetensors) and problems: a file
    of the index missing, or a stray *.safetensors in the directory that the index does not name."""
    d = Path(d)
    present = sorted(p.name for p in d.iterdir() if p.is_file() and p.name.endswith(".safetensors")) if d.is_dir() else []
    problems = []
    idx = d / "model.safetensors.index.json"
    if idx.is_file():
        named = sorted(set(json.loads(idx.read_text())["weight_map"].values()))
    elif "model.safetensors" in present:
        named = ["model.safetensors"]
    else:
        named = [n for n in present if n != OVERRIDES]
        if not named:
            return [], [f"no safetensors files in {d}"]
        problems.append(f"no model.safetensors.index.json in {d}")
    missing = [n for n in named if n not in present]
    if missing:
        problems.append(f"files named by the index are missing: {missing[:3]}")
    stray = [n for n in present if n not in named and n != OVERRIDES]
    if stray:
        problems.append(f"safetensors files outside the index: {stray[:3]}")
    return [d / n for n in named if n in present], problems


def tensors(files: list[Path]) -> tuple[dict, list[str]]:
    """({name: (dtype, shape, file, abs_start, abs_end)}, names stored in more than one file). The first occurrence
    wins, as in package.safetensors_io.iter_tensors."""
    out = {}
    for n, dt, sh, fp, s, e in iter_tensors(files):
        out[n] = (dt, [int(x) for x in sh], fp, s, e)
    seen = Counter()
    for fp in files:
        seen.update(read_header(fp)[0].keys())
    return out, sorted(n for n, c in seen.items() if c > 1)


def _layer_experts(t: dict, layer: int, experts: int, geo: Geometry) -> tuple[str, list[str]]:
    """One layer's router and routed experts, in either on-disk layout: 'fused' (the Hub checkpoint's
    mlp.experts.gate_up_proj [E, 2I, H] and mlp.experts.down_proj [E, H, I]) or 'per_expert' (what ms-swift's save
    under transformers 5.16.1 writes, e.g. MoE run 1's checkpoint: mlp.experts.<e>.{gate_proj,up_proj}.weight [I, H]
    and mlp.experts.<e>.down_proj.weight [H, I] for e = 0..E-1). The router mlp.gate.weight is [E, H] in both."""
    pre = f"model.language_model.layers.{layer}.mlp."
    problems = []
    g = t.get(pre + "gate.weight")
    if g is None:
        problems.append(f"missing {pre}gate.weight")
    elif g[1] != [experts, geo.hidden]:
        problems.append(f"{pre}gate.weight has shape {g[1]}, expected {[experts, geo.hidden]}")
    if pre + "experts.gate_up_proj" in t or pre + "experts.down_proj" in t:
        for suf, shape in (("experts.gate_up_proj", [experts, 2 * geo.moe_inter, geo.hidden]),
                           ("experts.down_proj", [experts, geo.hidden, geo.moe_inter])):
            v = t.get(pre + suf)
            if v is None:
                problems.append(f"missing {pre}{suf}")
            elif v[1] != shape:
                problems.append(f"{pre}{suf} has shape {v[1]}, expected {shape}")
        return "fused", problems
    want = {"gate_proj": [geo.moe_inter, geo.hidden], "up_proj": [geo.moe_inter, geo.hidden],
            "down_proj": [geo.hidden, geo.moe_inter]}
    ids = set()
    for n in t:
        if n.startswith(pre + "experts."):
            head = n[len(pre + "experts."):].split(".", 1)[0]
            if head.isdigit():
                ids.add(int(head))
    if ids != set(range(experts)):
        problems.append(f"{pre}experts.* holds expert ids {min(ids, default=None)}..{max(ids, default=None)} "
                        f"({len(ids)} of them), expected 0..{experts - 1}")
    for e in sorted(ids & set(range(experts))):
        for p, shape in want.items():
            v = t.get(f"{pre}experts.{e}.{p}.weight")
            if v is None:
                problems.append(f"missing {pre}experts.{e}.{p}.weight")
            elif v[1] != shape:
                problems.append(f"{pre}experts.{e}.{p}.weight has shape {v[1]}, expected {shape}")
    return "per_expert", problems[:20]


def check_dir(d: str | Path, experts: int, total: int | None = None, require_tokenizer: bool = False,
              geo: Geometry = QWEN36) -> dict:
    d = Path(d)
    problems: list[str] = []
    cfg = {}
    if (d / "config.json").is_file():
        cfg = json.loads((d / "config.json").read_text())
    else:
        problems.append("no config.json")
    tc = cfg.get("text_config") or {}
    if cfg and cfg.get("architectures") != [ARCH]:
        problems.append(f"config architectures {cfg.get('architectures')} != [{ARCH!r}]")
    if cfg and cfg.get("model_type") != "qwen3_5_moe":
        problems.append(f"config model_type {cfg.get('model_type')!r} != 'qwen3_5_moe'")
    want_cfg = {"num_experts": experts, "num_experts_per_tok": geo.top_k, "num_hidden_layers": geo.layers,
                "hidden_size": geo.hidden, "moe_intermediate_size": geo.moe_inter,
                "shared_expert_intermediate_size": geo.shared_inter}
    for k, v in want_cfg.items():
        if cfg and tc.get(k) != v:
            problems.append(f"config text_config.{k} = {tc.get(k)!r}, expected {v}")
    files, fproblems = model_files(d)
    problems += fproblems
    t, dup = tensors(files) if files else ({}, [])
    if dup:
        problems.append(f"tensors stored twice: {dup[:3]}")
    mtp = sorted(n for n in t if n.startswith("mtp."))
    if mtp:
        problems.append(f"{len(mtp)} mtp.* tensors (the MTP head must be dropped), e.g. {mtp[:2]}")
    layouts = Counter()
    for layer in range(geo.layers):
        lay, lp = _layer_experts(t, layer, experts, geo)
        layouts[lay] += 1
        problems += lp
    if len(layouts) > 1:
        problems.append(f"expert layouts differ between layers: {dict(layouts)}")
    routed = [n for n in t if ".mlp.experts." in n]
    want_routed = sum((2 if lay == "fused" else 3 * experts) * c for lay, c in layouts.items())
    if len(routed) != want_routed:
        problems.append(f"{len(routed)} routed-expert tensors, expected {want_routed}")
    tot = sum(numel(v[1]) for v in t.values())
    want_total = geo.total(experts) if total is None else int(total)
    if t and tot != want_total:
        problems.append(f"parameter total {tot:,} != expected {want_total:,}")
    by_dtype = Counter()
    for v in t.values():
        by_dtype[v[0]] += numel(v[1])
    odd = sorted(set(by_dtype) - {"BF16", "F32"})
    if odd:
        problems.append(f"unexpected dtypes {odd}")
    if require_tokenizer:
        problems += [f"missing {f}" for f in TOKENIZER_FILES if not (d / f).is_file()]
    return {"dir": str(d), "experts": experts, "expert_layout": dict(layouts), "tensors": len(t), "total": tot,
            "expected_total": want_total, "active": geo.active(tot, experts) if t else None,
            "by_dtype": dict(by_dtype), "problems": problems, "ok": not problems}


def _read(fp: Path, s: int, e: int) -> bytes:
    with open(fp, "rb") as f:
        f.seek(s)
        b = f.read(e - s)
    if len(b) != e - s:
        raise IOError(f"short read in {fp}")
    return b


def _compare(a: tuple, b: tuple) -> tuple[bool, str]:
    """Byte-compare two ranges (file, start, end); returns (equal, sha256 of the second)."""
    (fa, sa, ea), (fb, sb, eb) = a, b
    h = hashlib.sha256()
    if ea - sa != eb - sb:
        return False, ""
    equal = True
    with open(fa, "rb") as x, open(fb, "rb") as y:
        x.seek(sa)
        y.seek(sb)
        left = ea - sa
        while left:
            n = min(CHUNK, left)
            ba, bb = x.read(n), y.read(n)
            if len(ba) != n or len(bb) != n:
                raise IOError(f"short read in {fa} or {fb}")
            if equal and ba != bb:
                equal = False
            h.update(bb)
            left -= n
    return equal, h.hexdigest()


def rounds_to_bf16(f32: bytes, bf16: bytes) -> bool:
    """Each little-endian F32 value rounds (nearest even) to the BF16 value; a NaN must map to a NaN."""
    a, b = array("I"), array("H")
    a.frombytes(f32)
    b.frombytes(bf16)
    if sys.byteorder != "little":
        a.byteswap()
        b.byteswap()
    if len(a) != len(b):
        return False
    for u, v in zip(a, b):
        if (u & 0x7F800000) == 0x7F800000 and (u & 0x7FFFFF):
            if (v & 0x7F80) != 0x7F80 or not (v & 0x7F):
                return False
        elif ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF != v:
            return False
    return True


def _widened(f32: bytes, bf16: bytes) -> bool:
    """The F32 bytes are the exact widening of the BF16 bytes (low half zero)."""
    if len(f32) != 2 * len(bf16):
        return False
    return all(f32[4 * i:4 * i + 2] == b"\0\0" and f32[4 * i + 2:4 * i + 4] == bf16[2 * i:2 * i + 2]
               for i in range(len(bf16) // 2))


def verify_export(checkpoint: str | Path, export: str | Path, experts: int, total: int | None = None,
                  workers: int = 8, geo: Geometry = QWEN36) -> dict:
    t0 = time.time()
    ck_dir, ex_dir = Path(checkpoint), Path(export)
    problems: list[str] = []
    ck_files, p1 = model_files(ck_dir)
    problems += [f"checkpoint: {p}" for p in p1 if "outside the index" not in p]
    ex_files, p2 = model_files(ex_dir)
    problems += [f"export: {p}" for p in p2]
    ck, ck_dup = tensors(ck_files) if ck_files else ({}, [])
    ex, ex_dup = tensors(ex_files) if ex_files else ({}, [])
    if ck_dup:
        problems.append(f"checkpoint stores tensors twice: {ck_dup[:3]}")
    ck = {n: v for n, v in ck.items() if not n.startswith("mtp.")}
    ov_path = ck_dir / OVERRIDES
    ov = tensors([ov_path])[0] if ov_path.is_file() else {}
    missing, extra = sorted(set(ck) - set(ex)), sorted(set(ex) - set(ck))
    if missing:
        problems.append(f"{len(missing)} checkpoint tensors missing from the export, e.g. {missing[:3]}")
    if extra:
        problems.append(f"{len(extra)} export tensors not in the checkpoint, e.g. {extra[:3]}")
    same, widened = [], {}
    for n in sorted(set(ck) & set(ex)):
        cdt, csh, cf, cs, ce = ck[n]
        edt, esh, ef, es, ee = ex[n]
        if csh != esh:
            problems.append(f"{n}: shape {esh} in the export, {csh} in the checkpoint")
        elif cdt == edt:
            same.append(n)
        elif (edt, cdt) == ("F32", "BF16") and numel(esh) <= 1 << 20:
            fe, bc = _read(ef, es, ee), _read(cf, cs, ce)
            src = None
            if n in ov and ov[n][0] == "F32" and _read(*ov[n][2:]) == fe:
                src = "fp32_overrides"
            elif _widened(fe, bc):
                src = "widened"
            if src is None or not rounds_to_bf16(fe, bc):
                problems.append(f"{n}: F32 in the export is neither the checkpoint's FP32 master nor its BF16 value")
            else:
                widened[n] = {"source": src, "sha256": hashlib.sha256(fe).hexdigest()}
        else:
            problems.append(f"{n}: dtype {edt} in the export, {cdt} in the checkpoint")
    digests, differ, nbytes = {}, [], 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {n: pool.submit(_compare, ck[n][2:], ex[n][2:]) for n in same}
        for n, f in futs.items():
            eq, dg = f.result()
            digests[n] = dg
            nbytes += ex[n][4] - ex[n][3]
            if not eq:
                differ.append(n)
    if differ:
        problems.append(f"{len(differ)} tensors differ in bytes from the checkpoint, e.g. {differ[:3]}")
    # the export's config against the checkpoint's: the architecture and expert configuration
    cfg = {}
    for side, d in (("checkpoint", ck_dir), ("export", ex_dir)):
        p = d / "config.json"
        cfg[side] = json.loads(p.read_text()) if p.is_file() else {}
    for k in ("num_experts", "num_experts_per_tok", "num_hidden_layers", "hidden_size", "moe_intermediate_size",
              "shared_expert_intermediate_size", "vocab_size"):
        a = (cfg["checkpoint"].get("text_config") or {}).get(k)
        b = (cfg["export"].get("text_config") or {}).get(k)
        if a != b:
            problems.append(f"config text_config.{k}: {b!r} in the export, {a!r} in the checkpoint")
    if cfg["checkpoint"].get("architectures") != cfg["export"].get("architectures"):
        problems.append("config architectures differ between the export and the checkpoint")
    struct = check_dir(ex_dir, experts, total, geo=geo)
    problems += [f"export structure: {p}" for p in struct["problems"]]
    return {"checkpoint": str(ck_dir), "export": str(ex_dir), "experts": experts, "tensors": len(ck),
            "byte_identical": len(same) - len(differ), "f32_in_export": widened, "bytes_compared": nbytes,
            "fp32_overrides_entries": len(ov), "structure": {k: v for k, v in struct.items() if k != "problems"},
            "export_files": [{"name": p.name, "size": p.stat().st_size} for p in ex_files],
            "tensor_sha256": digests, "seconds": round(time.time() - t0, 1), "problems": problems,
            "ok": not problems and bool(ck)}


def _write(path: str | None, rec: dict) -> None:
    if not path:
        return
    p = Path(path)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(rec, indent=2) + "\n")
    os.replace(tmp, p)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("check-dir")
    a1.add_argument("dir")
    a2 = sub.add_parser("verify-export")
    a2.add_argument("--checkpoint", required=True)
    a2.add_argument("--export", required=True)
    a2.add_argument("--workers", type=int, default=8)
    for a in (a1, a2):
        a.add_argument("--experts", type=int, required=True)
        a.add_argument("--total", type=int, default=None)
        a.add_argument("--out", default=None)
        a.add_argument("--geometry", default=None)
    a1.add_argument("--require-tokenizer", action="store_true")
    a = ap.parse_args(argv)
    geo = parse_geometry(a.geometry)
    if a.cmd == "check-dir":
        rec = check_dir(a.dir, a.experts, a.total, a.require_tokenizer, geo)
    else:
        rec = verify_export(a.checkpoint, a.export, a.experts, a.total, a.workers, geo)
    _write(a.out, rec)
    show = {k: v for k, v in rec.items() if k != "tensor_sha256"}
    print(json.dumps(show, indent=2))
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
