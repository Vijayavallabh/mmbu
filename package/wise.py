"""WiSE-FT weight-space interpolation between a base checkpoint and a fine-tuned export.

Strategy update 2026-12-04, row A4 (Track 2): an evaluation-only sweep between the stock Qwen3.5-9B and our fine-tuned
sft_t2_9b_v91 (user go-ahead 2026-12-06, after the unseen-source proxy showed the fine-tuned 9B 4.5 Pass-1 points below
the stock model on unseen sources while far better on metadata).

  theta(alpha) = (1 - alpha) * theta_base + alpha * theta_ft

per tensor in float64, written back in the fine-tuned export's dtype (BF16 rounded to nearest even, the stock FP32
tensors such as linear_attn.A_log stay FP32). The output keeps the fine-tuned export's file layout, tensor set and
non-tensor files (tokenizer, chat template, processor and generation configs, index), so it is served exactly like the
export; tensors that only the base has (the stock checkpoint's MTP head, never loaded for generation) are ignored and
listed in wise_report.json. Every export tensor must exist in the base with the same shape and dtype; integer tensors
must be identical. numpy only (no torch in the root env).

  uv run python -m package.wise --base <stock snapshot dir> --ft <export dir> --alpha 0.5 --out <dir> [--track 2]
"""
from __future__ import annotations

import argparse
import json
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

from package.safetensors_io import DTYPE_BYTES, numel, read_header
from package.soup import CHUNK, FLOAT, INT, _decode, _encode, _sha256

SKIP = {"export_report.json", "soup_report.json", "wise_report.json"}


def index(d: Path) -> dict[str, tuple[Path, str, list, int]]:
    """name -> (file, dtype, shape, absolute data start) over every safetensors file of a directory (symlinks followed;
    the first file in sorted order wins if a name repeats)."""
    out: dict[str, tuple[Path, str, list, int]] = {}
    for f in sorted(Path(d).glob("*.safetensors")):
        f = f.resolve()
        h, base = read_header(f)
        for n, m in h.items():
            out.setdefault(n, (f, m["dtype"], list(m["shape"]), base + m["data_offsets"][0]))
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


def _write(ft_file: Path, base: dict, ft: dict, alpha: float, out: Path) -> None:
    h, _ = read_header(ft_file)
    names = sorted(h)
    header, offset = {}, 0
    for t in names:
        size = numel(ft[t][2]) * DTYPE_BYTES[ft[t][1]]
        header[t] = {"dtype": ft[t][1], "shape": ft[t][2], "data_offsets": [offset, offset + size]}
        offset += size
    raw = json.dumps({**header, "__metadata__": {"format": "pt"}}, separators=(",", ":")).encode()
    raw += b" " * ((8 - len(raw) % 8) % 8)
    handles: dict[Path, object] = {}
    try:
        with open(out, "wb") as f:
            f.write(struct.pack("<Q", len(raw)))
            f.write(raw)
            for t in names:
                dt, n = ft[t][1], numel(ft[t][2])
                eb = DTYPE_BYTES[dt]
                srcs = [(base[t][0], base[t][3]), (ft[t][0], ft[t][3])]
                for i in range(0, n, CHUNK):
                    k = min(CHUNK, n - i)
                    parts = []
                    for p, s in srcs:
                        fh = handles.setdefault(p, open(p, "rb"))
                        fh.seek(s + i * eb)
                        b = fh.read(k * eb)
                        if len(b) != k * eb:
                            raise ValueError(f"short read in {t}")
                        parts.append(b)
                    if dt in INT:
                        if parts[0] != parts[1]:
                            raise ValueError(f"integer tensor {t} differs between base and fine-tuned")
                        f.write(parts[1])
                        continue
                    x = (1.0 - alpha) * _decode(parts[0], dt) + alpha * _decode(parts[1], dt)
                    f.write(_encode(x, dt))
    finally:
        for fh in handles.values():
            fh.close()


def wise(base_dir: Path, ft_dir: Path, alpha: float, out: Path, track: int | None = None, verify=None) -> dict:
    base_dir, ft_dir, out = Path(base_dir), Path(ft_dir), Path(out)
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be strictly between 0 and 1 (0 is the base, 1 the fine-tuned model)")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    base, ft = index(base_dir), index(ft_dir)
    base_only = check(base, ft)
    out.mkdir(parents=True, exist_ok=True)
    ft_files = sorted(p for p in ft_dir.glob("*.safetensors"))
    for p in ft_files:
        _write(p.resolve(), base, ft, alpha, out / p.name)
    for p in sorted(ft_dir.iterdir()):
        if p.is_file() and not p.name.endswith(".safetensors") and p.name not in SKIP:
            shutil.copy2(p, out / p.name)
    if verify is None:
        from package.export import verify
    report = verify(out, track)
    (out / "export_report.json").write_text(json.dumps(report, indent=2) + "\n")
    meta = {"kind": "WiSE-FT interpolation (1 - alpha) * base + alpha * fine-tuned", "alpha": alpha,
            "base": str(base_dir), "fine_tuned": str(ft_dir), "base_only_tensors_ignored": base_only,
            "output_safetensors_sha256": {p.name: _sha256(out / p.name) for p in ft_files}, "verify_ok": report["ok"]}
    (out / "wise_report.json").write_text(json.dumps(meta, indent=2) + "\n")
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
