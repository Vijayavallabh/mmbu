"""WiSE-FT weight-space interpolation between a base checkpoint and a fine-tuned export.

Strategy update 2026-12-04, row A4 (Track 2): an evaluation-only sweep between the stock Qwen3.5-9B and our fine-tuned
sft_t2_9b_v91 (user go-ahead 2026-12-06, after the unseen-source proxy showed the fine-tuned 9B 4.5 Pass-1 points below
the stock model on unseen sources while far better on metadata).

  theta(alpha) = (1 - alpha) * theta_base + alpha * theta_ft

per tensor in float64, written back in the fine-tuned export's dtype (BF16 rounded to nearest even straight from the
float64 value, soup.f64_to_bf16, since 2026-12-07; the stock FP32 tensors such as linear_attn.A_log stay FP32). The
output keeps the fine-tuned export's file layout, tensor set and non-tensor files (tokenizer, chat template, processor
and generation configs, index), so it is served exactly like the export; tensors that only the base has (the stock
checkpoint's MTP head, never loaded for generation) are ignored and listed in wise_report.json. Every export tensor
must exist in the base with the same shape and dtype; integer tensors must be identical.

Added 2026-12-07: a tensor name in two safetensors files of either input, and a base and fine-tuned checkpoint that are
one directory or hold byte-identical safetensors files, are refused; every source file is opened once for the whole
job (soup.Sources; before, a handle was opened per chunk); the output is written to a staging folder beside --out that
becomes --out only when complete (soup.staged_output), so a refusal mid-write leaves no partial output; and
wise_report.json records every input file's sha256 (for a file of a Hugging Face snapshot, a symlink to
blobs/<sha256>, the LFS blob id, which is the sha256 of its content, without reading it again). numpy only (no torch in
the root env).

  uv run python -m package.wise --base <stock snapshot dir> --ft <export dir> --alpha 0.5 --out <dir> [--track 2]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import sys
from pathlib import Path

from package.safetensors_io import DTYPE_BYTES, numel
from package.soup import CHUNK, FLOAT, INT, Sources, _decode, _encode, _sha256, refuse_busy, staged_output

SKIP = {"export_report.json", "soup_report.json", "wise_report.json"}
_BLOB = re.compile(r"[0-9a-f]{64}")


def index(d: Path, src: Sources) -> dict[str, tuple[Path, str, list, int]]:
    """name -> (file, dtype, shape, absolute data start) over every safetensors file of a directory (symlinks
    followed); a name in two files is refused."""
    out: dict[str, tuple[Path, str, list, int]] = {}
    where: dict[str, str] = {}
    for f in sorted(Path(d).glob("*.safetensors")):
        h, base = src.header(f)
        for n, m in h.items():
            if n in out:
                raise ValueError(f"{d}: tensor {n} is in both {where[n]} and {f.name}")
            out[n] = (f.resolve(), m["dtype"], list(m["shape"]), base + m["data_offsets"][0])
            where[n] = f.name
    if not out:
        raise ValueError(f"{d}: no safetensors files")
    return out


def check(base: dict, ft: dict) -> list[str]:
    """Refuse anything but a same-architecture pair; return the base-only tensor names."""
    missing = sorted(set(ft) - set(base))
    if missing:
        raise ValueError(f"{len(missing)} fine-tuned tensors are missing from the base, e.g. {missing[:3]}")
    for n, (_, dt, sh, _) in ft.items():
        bdt, bsh = base[n][1], base[n][2]
        if (dt, sh) != (bdt, bsh):
            raise ValueError(f"{n}: base {bdt} {bsh} vs fine-tuned {dt} {sh}")
        if dt not in FLOAT | INT:
            raise ValueError(f"{n}: unsupported dtype {dt}")
    return sorted(set(base) - set(ft))


def input_digest(p: Path, src: Sources) -> dict:
    """The sha256 of an input file: for a file of a Hugging Face snapshot (a symlink to blobs/<64 hex>) the LFS blob
    id, which is the sha256 of the content, else computed through the file's one handle."""
    p = Path(p)
    if p.is_symlink():
        target = p.resolve()
        if target.parent.name == "blobs" and _BLOB.fullmatch(target.name):
            return {"sha256": target.name, "from": "hf_blob_id"}
    return {"sha256": src.sha256(p), "from": "computed"}


def _write(ft_file: Path, base: dict, ft: dict, alpha: float, out: Path, src: Sources) -> None:
    h, _ = src.header(ft_file)
    names = sorted(h)
    header, offset = {}, 0
    for t in names:
        size = numel(ft[t][2]) * DTYPE_BYTES[ft[t][1]]
        header[t] = {"dtype": ft[t][1], "shape": ft[t][2], "data_offsets": [offset, offset + size]}
        offset += size
    raw = json.dumps({**header, "__metadata__": {"format": "pt"}}, separators=(",", ":")).encode()
    raw += b" " * ((8 - len(raw) % 8) % 8)
    with open(out, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        for t in names:
            dt, n = ft[t][1], numel(ft[t][2])
            eb = DTYPE_BYTES[dt]
            for i in range(0, n, CHUNK):
                k = min(CHUNK, n - i)
                pb = src.read(base[t][0], base[t][3] + i * eb, k * eb)
                pf = src.read(ft[t][0], ft[t][3] + i * eb, k * eb)
                if dt in INT:
                    if pb != pf:
                        raise ValueError(f"integer tensor {t} differs between base and fine-tuned")
                    f.write(pf)
                    continue
                x = (1.0 - alpha) * _decode(pb, dt) + alpha * _decode(pf, dt)
                f.write(_encode(x, dt))


def wise(base_dir: Path, ft_dir: Path, alpha: float, out: Path, track: int | None = None, verify=None) -> dict:
    base_dir, ft_dir, out = Path(base_dir), Path(ft_dir), Path(out)
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be strictly between 0 and 1 (0 is the base, 1 the fine-tuned model)")
    refuse_busy(out)
    if base_dir.resolve() == ft_dir.resolve():
        raise ValueError("base and fine-tuned are one directory")
    if verify is None:
        from package.export import verify
    with Sources() as src:
        base, ft = index(base_dir, src), index(ft_dir, src)
        base_only = check(base, ft)
        base_files, ft_files = sorted(base_dir.glob("*.safetensors")), sorted(ft_dir.glob("*.safetensors"))
        inputs = {"base": {p.name: input_digest(p, src) for p in base_files},
                  "fine_tuned": {p.name: input_digest(p, src) for p in ft_files}}
        if sorted(d["sha256"] for d in inputs["base"].values()) == \
                sorted(d["sha256"] for d in inputs["fine_tuned"].values()):
            raise ValueError("base and fine-tuned hold byte-identical safetensors files: one checkpoint under two paths")
        with staged_output(out) as tmp:
            for p in ft_files:
                _write(p, base, ft, alpha, tmp / p.name, src)
            copied = {}
            for p in sorted(ft_dir.iterdir()):
                if p.is_file() and not p.name.endswith(".safetensors") and p.name not in SKIP:
                    data = p.read_bytes()
                    (tmp / p.name).write_bytes(data)
                    copied[p.name] = hashlib.sha256(data).hexdigest()
            report = verify(tmp, track)
            (tmp / "export_report.json").write_text(json.dumps(report, indent=2) + "\n")
            meta = {"kind": "WiSE-FT interpolation (1 - alpha) * base + alpha * fine-tuned", "alpha": alpha,
                    "base": str(base_dir), "fine_tuned": str(ft_dir), "base_only_tensors_ignored": base_only,
                    "inputs_safetensors_sha256": inputs, "fine_tuned_files_copied_sha256": copied,
                    "bf16_rounding": "nearest even, straight from the float64 value (soup.f64_to_bf16)",
                    "output_safetensors_sha256": {p.name: _sha256(tmp / p.name) for p in ft_files},
                    "verify_ok": report["ok"]}
            (tmp / "wise_report.json").write_text(json.dumps(meta, indent=2) + "\n")
    return {"ok": report["ok"], "problems": report["problems"], "alpha": alpha, "base_only_ignored": len(base_only),
            "out": str(out)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", required=True, type=Path)
    ap.add_argument("--ft", required=True, type=Path)
    ap.add_argument("--alpha", required=True, type=float)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--track", type=int, default=None)
    a = ap.parse_args(argv)
    res = wise(a.base, a.ft, a.alpha, a.out, a.track)
    print(json.dumps(res, indent=1))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
