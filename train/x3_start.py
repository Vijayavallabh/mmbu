"""X3's start folder (docs/overhaul_addendum_x3_2026-12-23.md, X3-2 and X3-3): X2's untrimmed export with K experts per token. CPU only, no torch.

  make    write <out>: X2's files, config.json with num_experts_per_tok = K; form "factor" also multiplies every routed expert's down_proj by its
          layer's factor for this K (train/x3_alpha.json; the same arithmetic as design/bake.py, which made the models of Test A); then check it
  check   check an existing <out> again

The check reads X2 and <out> back from disk, tensor by tensor: X2 is what its own verification recorded; config.json differs in the one number;
every tensor is byte for byte X2's except, in form "factor", the routed experts' down_proj, and each of their values is within half a BF16 step of
factor x X2's value. The record <out>_verify.json has the form of X2's export_verify.json (tensors.sha256 holds every file's hash, census, ok).

  python -m train.x3_start make --x2 <export> --x2-verify <export_verify.json> --k 5 --form factor --out <ckpt>/x3_start_k5 [--same-as <folder of Test A>]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from package.safetensors_io import numel, read_header
from package.soup import _sha256
from train.x2_avg import bf16, tensors_of, weight_files

ALPHA = Path(__file__).with_name("x3_alpha.json")
DOWN = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(?:\d+\.down_proj\.weight|down_proj)$")     # not the shared expert's
KEY = '"num_experts_per_tok": '
LEFT_OUT = {"export_report.json", "soup_report.json"}        # they describe X2's own file; the first is computed anew, the second left out
CHUNK = 1 << 24


def scaled(raw: bytes, f: float) -> bytes:
    """BF16 x factor as torch does it: product in float32, then to BF16, nearest even."""
    u = (bf16(raw) * np.float32(f)).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2").tobytes()


def config_with_k(text: str, was: int, k: int) -> str:
    if text.count(f"{KEY}{was},") != 1 or text.count(KEY) != 1:
        raise ValueError(f"config.json does not hold {KEY}{was} exactly once")
    return text.replace(f"{KEY}{was},", f"{KEY}{k},")


def factors(alpha: Path, k: int, form: str, layers: int) -> list[float] | None:
    if form == "plain":
        return None
    f = json.loads(alpha.read_text())[str(k)]
    if len(f) != layers or not all(0 < v < 1 for v in f):
        raise ValueError(f"{alpha}: no {layers} factors between 0 and 1 for K={k}")
    return f


def n_layers(x2: Path) -> int:
    return 1 + max(int(q.group(1)) for n in tensors_of(x2) if (q := DOWN.match(n)))


def write_shard(src: Path, dst: Path, fac: list[float] | None) -> None:
    h, start = read_header(src)
    with open(src, "rb") as a, open(dst, "xb") as b:
        b.write(a.read(start))
        for n, m in sorted(h.items(), key=lambda q: q[1]["data_offsets"][0]):
            q, left = DOWN.match(n), m["data_offsets"][1] - m["data_offsets"][0]
            if start + m["data_offsets"][0] != a.tell() or (q and m["dtype"] != "BF16"):
                raise ValueError(f"{src.name}: {n} is not where or what it should be")
            while left:
                r = a.read(min(CHUNK, left))
                if not r:
                    raise OSError(f"{src} is cut")
                b.write(scaled(r, fac[int(q.group(1))]) if q and fac else r)
                left -= len(r)
        if a.read(1):
            raise ValueError(f"{src} has data after its last tensor")


def compare(x2: Path, out: Path, fac: list[float] | None) -> dict:
    a, b, bad = tensors_of(x2), tensors_of(out), []
    if {n: (*t[:2], t[2].name, *t[3:]) for n, t in a.items()} != {n: (*t[:2], t[2].name, *t[3:]) for n, t in b.items()}:
        return {"problems": ["names, dtypes, shapes or places of the tensors differ from X2's"]}

    def one(n):
        same = within = True
        q = DOWN.match(n)
        with open(a[n][2], "rb") as fa, open(b[n][2], "rb") as fb:
            fa.seek(a[n][3]), fb.seek(b[n][3])
            left = a[n][4] - a[n][3]
            while left:
                p, r = fa.read(min(CHUNK, left)), fb.read(min(CHUNK, left))
                if not p or len(p) != len(r):
                    raise OSError(f"{n}: short read")
                left -= len(p)
                same &= p == r
                if q and fac:       # apart from scaled(): float64, half a BF16 step (and the float32 product's own rounding)
                    v = bf16(r)
                    err = np.abs(v.astype(np.float64) - bf16(p).astype(np.float64) * fac[int(q.group(1))])
                    within &= bool(np.isfinite(v).all() and (err <= np.spacing(np.abs(v)).astype(np.float64) * 32768 * (1 + 1e-4)).all())
        return n, bool(q), same, within
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(one, sorted(a)))
    wrong = [n for n, d, same, within in res if (not within or same if d and fac else not same)]
    if wrong:
        bad.append(f"{len(wrong)} tensors are not X2's{' or not X2 x factor' if fac else ''}, e.g. {wrong[:3]}")
    return {"identical": sum(r[2] for r in res), "scaled": sum(r[1] and bool(fac) for r in res), "tensors": len(res), "problems": bad}


def check(x2: Path, x2_verify: Path, out: Path, k: int, form: str, alpha: Path, was: int, same_as: Path | None) -> dict:
    from package.param_count import census
    rec = json.loads(x2_verify.read_text())
    want, bad = rec["tensors"]["sha256"], []
    cfg = json.loads((x2 / "config.json").read_text())["text_config"]
    fac = factors(alpha, k, form, n_layers(x2))

    def shas(d):
        files = sorted(p for p in d.iterdir() if p.is_file())
        with ThreadPoolExecutor(8) as ex:
            return dict(zip([p.name for p in files], ex.map(_sha256, files)))
    src, got = shas(x2), shas(out)
    if rec["ok"] is not True or src != want:
        bad.append("X2's export is not the one its own verification recorded")
    if set(got) != (set(src) - LEFT_OUT) | {"export_report.json"}:
        bad.append(f"the files are not X2's: {sorted(set(got) ^ (set(src) - {'soup_report.json'}))}")
    if (out / "config.json").read_text() != config_with_k((x2 / "config.json").read_text(), was, k):
        bad.append("config.json differs from X2's in more than the number of experts per token")
    weights = {p.name for p in weight_files(x2)}
    other = [n for n in set(got) & set(src) - LEFT_OUT - {"config.json"} - (weights if fac else set()) if got[n] != src[n]]
    if other:
        bad.append(f"files differ from X2's: {sorted(other)}")
    cmp = compare(x2, out, fac)
    c, c0 = census(out), rec["census"]["census"]
    m = c["moe"]
    if (c["total"], m["num_experts"], m["top_k"], c["active"]) != (c0["total"], cfg["num_experts"], k, c0["active"] - m["routed"] * (was - k) // cfg["num_experts"]) or m["problems"]:
        bad.append(f"the census is wrong: total {c['total']:,}, active {c['active']:,}, K {m['top_k']}")
    er = json.loads((out / "export_report.json").read_text())
    if er.get("ok") is not True or er.get("census") != c:
        bad.append("export_report.json is not ok or its census differs")
    if fac and cmp.get("scaled"):
        rows = sum(cfg["num_experts"] if n.endswith("experts.down_proj") else 1 for n in tensors_of(out) if DOWN.match(n))
        if rows != cfg["num_experts"] * n_layers(x2):
            bad.append(f"{rows} routed experts scaled, not {cfg['num_experts'] * n_layers(x2)}")
    if same_as:         # the folder whose answers decided K
        diff = [n for n in sorted(weights) if _sha256(same_as / n) != got.get(n)]
        ks = json.loads((same_as / "config.json").read_text())["text_config"]["num_experts_per_tok"]
        if diff or ks != k:
            bad.append(f"not the model that Test A scored ({same_as}): K {ks}, files {diff}")
    problems = bad + cmp["problems"]
    return {"kind": f"X3's start: X2's untrimmed export with {k} experts per token, form {form}", "k": k, "form": form, "export": str(out), "export_final": str(out),
            "x2": str(x2), "x2_verify": str(x2_verify), "x2_verify_sha256": _sha256(x2_verify), "factors": fac, "alpha_sha256": _sha256(alpha) if fac else None,
            "same_as": str(same_as) if same_as else None, "time": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "against_x2": cmp,
            "scaled_params": sum(numel(t[1]) for n, t in tensors_of(out).items() if DOWN.match(n)) if fac else 0,
            "census": {"census": c, "problems": m["problems"]}, "tensors": {"sha256": got}, "problems": problems, "ok": not problems}


def make(x2: Path, out: Path, k: int, form: str, alpha: Path, was: int) -> Path:
    from package.export import verify
    tmp = out.with_name(out.name + ".partial")
    if out.exists() or out.with_name(out.name + "_verify.json").exists():
        raise FileExistsError(f"{out} or its record exists")
    if not 4 <= k <= 6 and was == 8:
        raise ValueError("K must be 4, 5 or 6")
    fac = factors(alpha, k, form, n_layers(x2))
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    shards = weight_files(x2)
    with ThreadPoolExecutor(5) as ex:
        list(ex.map(lambda f: write_shard(f, tmp / f.name, fac), shards))
    for f in x2.iterdir():
        if f not in shards and f.name not in LEFT_OUT and f.name != "config.json":
            (tmp / f.name).write_bytes(f.read_bytes())
    (tmp / "config.json").write_text(config_with_k((x2 / "config.json").read_text(), was, k))
    (tmp / "export_report.json").write_text(json.dumps(verify(tmp), indent=2) + "\n")
    return tmp


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("make", "check"))
    ap.add_argument("--x2", type=Path, required=True)
    ap.add_argument("--x2-verify", type=Path, required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--form", choices=("plain", "factor"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--alpha", type=Path, default=ALPHA)
    ap.add_argument("--from-k", type=int, default=8)
    ap.add_argument("--same-as", type=Path, default=None)
    a = ap.parse_args(argv)
    d = make(a.x2, a.out, a.k, a.form, a.alpha, a.from_k) if a.cmd == "make" else a.out
    rep = check(a.x2, a.x2_verify, d, a.k, a.form, a.alpha, a.from_k, a.same_as)
    rep["export"] = rep["export_final"] = str(a.out)
    if rep["ok"] and a.cmd == "make":
        os.rename(d, a.out)
    if a.cmd == "make":
        a.out.with_name(a.out.name + "_verify.json").write_text(json.dumps(rep, indent=2) + "\n")
    c = rep["census"]["census"]
    print(json.dumps({"start": str(a.out), "ok": rep["ok"], "problems": rep["problems"], "k": a.k, "form": a.form, "total": c["total"], "active": c["active"],
                      **{q: rep["against_x2"].get(q) for q in ("tensors", "identical", "scaled")}}))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
