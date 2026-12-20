"""Verify an MoE export against the checkpoint it came from and against its sibling/base (CPU only, read-only on both;
docs/overhaul_addendum_moe_2026-12-20.md section 2.5 and rule D-1: an MoE checkpoint may be deleted only after its
export is verified).

Checks, each recorded in the JSON report; ok only if all pass:
 1. files: the export holds exactly the expected files (shards + index, config.json, generation_config.json, the
    sibling's tokenizer/processor/template/LICENSE files, export_report.json, and export_base.json when the base keeps
    the FP32-required tensors in 16 bits), and the index matches the shard headers;
 2. tensors: the same names, dtypes and shapes as the checkpoint's weights (fp32_overrides.safetensors left out, MTP
    dropped, lm_head kept for an untied model) and the same bytes, compared tensor by tensor while every export file is
    hashed (sha256, recorded for the pins); every shard's data is contiguous and fills the file;
 3. dtypes: every FP32-required tensor (linear_attn.A_log, linear_attn.norm.weight) in the base's dtype, which
    export_base.json and the base's own headers state alike;
 4. MoE census (package.param_count): expert counts consistent with config.json and the tensors; optionally the
    expected num_experts, top_k, total and active;
 5. config.json: the checkpoint's, with the tie flag explicit at both levels;
 6. tokenizer, processor and template files: byte-identical to the sibling's, except tokenizer_config.json (the
    sibling's plus padding_side left, an embedded template replaced) and chat_template.jinja =
    package.export.non_thinking_default of the sibling's template (package.submission.template_relation:
    thinking_default_only);
 7. generation_config.json: bos/eos/pad only, ids from the sibling's tokenizer;
 8. export_report.json: ok, and its census equals this census.

  uv run python -m tools.moe.verify_export --checkpoint <dir> --export <dir> --sibling-dir <dir> [--base <dir>] \\
      [--expect-experts 256 --expect-top-k 8 --expect-total N --expect-active N] --json <report.json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from package.export import (BASE_DTYPES, FP32_SUFFIXES, OVERRIDES, SIBLING_FILES, fp32_suffix_dtypes,
                            non_thinking_default)
from package.param_count import census
from package.safetensors_io import iter_tensors, read_header

CHUNK = 64 << 20


def _log(msg: str):
    print(f"{time.strftime('%H:%M:%S')} {msg}", file=sys.stderr, flush=True)


def check_files(export: Path, sibling: Path, expect_base_dtypes: bool) -> dict:
    names = {p.name for p in export.iterdir()}
    shards = sorted(n for n in names if n.endswith(".safetensors"))
    want = {"config.json", "generation_config.json", "export_report.json"} | set(shards)
    want |= {f for f in SIBLING_FILES if (sibling / f).exists()}
    if len(shards) > 1:
        want.add("model.safetensors.index.json")
    if expect_base_dtypes:
        want.add(BASE_DTYPES)
    problems = []
    if not shards:
        problems.append("no safetensors shards")
    if names - want:
        problems.append(f"unexpected files {sorted(names - want)}")
    if want - names:
        problems.append(f"missing files {sorted(want - names)}")
    if len(shards) > 1 and "model.safetensors.index.json" in names:
        wm = json.loads((export / "model.safetensors.index.json").read_text())["weight_map"]
        where = {n: s for s in shards for n in read_header(export / s)[0]}
        if wm != where:
            problems.append(f"index weight_map differs from the shard headers ({len(wm)} vs {len(where)} entries)")
    return {"files": sorted(names), "shards": len(shards), "problems": problems}


def check_tensors(checkpoint: Path, export: Path, tied: bool) -> dict:
    """Names, dtypes, shapes and bytes of every tensor against the checkpoint; sha256 of every export file."""
    src_files = sorted(p for p in checkpoint.glob("*.safetensors") if p.name != OVERRIDES)
    src = {n: (dt, list(sh), fp, s, e) for n, dt, sh, fp, s, e in iter_tensors(src_files)}
    expected = {n for n in src if not n.startswith("mtp.") and not (tied and n.startswith("lm_head."))}
    problems, seen, n_bytes, file_sha = [], set(), 0, {}
    handles: dict = {}
    t0 = time.time()
    try:
        for shard in sorted(export.glob("*.safetensors")):
            header, data_start = read_header(shard)
            entries = sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0])
            off = 0
            for n, meta in entries:
                if meta["data_offsets"][0] != off:
                    problems.append(f"{shard.name}: data of {n} does not follow the previous tensor")
                off = meta["data_offsets"][1]
            if data_start + off != shard.stat().st_size:
                problems.append(f"{shard.name}: data ends at {data_start + off}, file has {shard.stat().st_size} bytes")
            h = hashlib.sha256()
            with open(shard, "rb") as f:
                h.update(f.read(data_start))
                for n, meta in entries:
                    if n in seen:
                        problems.append(f"{n} in two shards")
                    seen.add(n)
                    s, e = meta["data_offsets"]
                    size = e - s
                    ref = src.get(n)
                    same_meta = ref is not None and ref[0] == meta["dtype"] and ref[1] == list(meta["shape"]) \
                        and ref[4] - ref[3] == size
                    if not same_meta:
                        problems.append(f"{n}: {meta['dtype']} {meta['shape']} not in the checkpoint as such"
                                        + (f" (checkpoint {ref[0]} {ref[1]})" if ref else ""))
                    g = None
                    if same_meta:
                        g = handles.get(ref[2])
                        if g is None:
                            g = handles[ref[2]] = open(ref[2], "rb")
                        g.seek(ref[3])
                    pos, equal = 0, same_meta
                    while pos < size:
                        k = min(CHUNK, size - pos)
                        buf = f.read(k)
                        if len(buf) != k:
                            raise OSError(f"short read in {shard}")
                        h.update(buf)
                        if g is not None and equal and g.read(k) != buf:
                            equal = False
                        pos += k
                    if same_meta and not equal:
                        problems.append(f"{n}: bytes differ from the checkpoint")
                    n_bytes += size
                rest = f.read()
                h.update(rest)
            file_sha[shard.name] = h.hexdigest()
            _log(f"{shard.name}: {len(entries)} tensors compared, {n_bytes / 1e9:.1f} GB so far "
                 f"({time.time() - t0:.0f}s)")
    finally:
        for g in handles.values():
            g.close()
    missing, extra = sorted(expected - seen), sorted(seen - expected)
    if missing:
        problems.append(f"{len(missing)} checkpoint tensors missing from the export, e.g. {missing[:3]}")
    if extra:
        problems.append(f"{len(extra)} export tensors not expected from the checkpoint, e.g. {extra[:3]}")
    for name in sorted(export.iterdir()):
        if name.is_file() and not name.name.endswith(".safetensors"):
            file_sha[name.name] = hashlib.sha256(name.read_bytes()).hexdigest()
    return {"tensors": len(seen), "checkpoint_tensors": len(src), "dropped": sorted(set(src) - expected)[:10],
            "n_dropped": len(set(src) - expected), "bytes_compared": n_bytes, "seconds": round(time.time() - t0),
            "sha256": file_sha, "problems": problems}


def check_dtypes(export: Path, base: Path | None) -> dict:
    side = json.loads((export / BASE_DTYPES).read_text())["fp32_suffix_dtypes"] if (export / BASE_DTYPES).exists() else None
    base_dt = fp32_suffix_dtypes(base) if base is not None else None
    want = side or dict.fromkeys(FP32_SUFFIXES, "F32")
    got = {}
    for n, dt, *_ in iter_tensors(sorted(export.glob("*.safetensors"))):
        if n.endswith(FP32_SUFFIXES):
            got.setdefault(next(s for s in FP32_SUFFIXES if n.endswith(s)), set()).add(dt)
    problems = []
    if base_dt is not None and side is not None and side != {s: base_dt[s] for s in side}:
        problems.append(f"{BASE_DTYPES} {side} disagrees with the base's headers {base_dt}")
    if base_dt is not None and side is None and any(v != "F32" for v in base_dt.values()):
        problems.append(f"no {BASE_DTYPES}, but the base stores FP32-required tensors in {base_dt}")
    for s, dts in got.items():
        if dts != {want[s]}:
            problems.append(f"{s}: export dtypes {sorted(dts)}, base dtype {want[s]}")
    return {"export": {s: sorted(d) for s, d in got.items()}, "export_base_json": side, "base_headers": base_dt,
            "problems": problems}


def check_census(export: Path, expect: dict) -> dict:
    c = census(export)
    moe = c["moe"] or {}
    problems = [f"MoE census: {p}" for p in moe.get("problems", [])]
    if not moe:
        problems.append("no mixture-of-experts layers found")
    got = {"experts": moe.get("num_experts"), "top_k": moe.get("top_k"), "total": c["total"], "active": c["active"]}
    for k, v in expect.items():
        if v is not None and got[k] != v:
            problems.append(f"{k}: {got[k]:,} expected {v:,}" if isinstance(v, int) else f"{k}: {got[k]} != {v}")
    return {"census": c, "problems": problems}


def check_config(checkpoint: Path, export: Path) -> dict:
    a, b = json.loads((checkpoint / "config.json").read_text()), json.loads((export / "config.json").read_text())
    tied = b.get("tie_word_embeddings")
    a = dict(a, tie_word_embeddings=tied)
    if "text_config" in a:
        a["text_config"] = dict(a["text_config"], tie_word_embeddings=tied)
    problems = [] if a == b else [f"config.json differs from the checkpoint's beyond the tie flags: keys "
                                  f"{sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))}"]
    if b.get("text_config", {}).get("tie_word_embeddings") != tied:
        problems.append("tie flags differ between the top level and text_config")
    return {"tie_word_embeddings": tied, "problems": problems}


def check_sibling_files(export: Path, sibling: Path) -> dict:
    from package.submission import template_relation, thinking_default
    problems, status = [], {}
    for f in SIBLING_FILES:
        if not (sibling / f).exists() or f in ("tokenizer_config.json", "chat_template.jinja"):
            continue
        same = (export / f).exists() and (export / f).read_bytes() == (sibling / f).read_bytes()
        status[f] = "identical" if same else "different"
        if not same:
            problems.append(f"{f} differs from the sibling's")
    sib_t = (sibling / "chat_template.jinja").read_text()
    ours = (export / "chat_template.jinja").read_text()
    status["chat_template.jinja"] = {"relation": template_relation(ours, sib_t), "default": thinking_default(ours),
                                     "sibling_default": thinking_default(sib_t),
                                     "sha256": hashlib.sha256(ours.encode()).hexdigest()}
    if ours != non_thinking_default(sib_t):
        problems.append("chat_template.jinja is not the sibling's template with the non-thinking default")
    tc_s = json.loads((sibling / "tokenizer_config.json").read_text())
    tc_e = json.loads((export / "tokenizer_config.json").read_text())
    want = dict(tc_s, padding_side="left")
    if "chat_template" in tc_s:
        want["chat_template"] = ours
    status["tokenizer_config.json"] = "sibling's + padding_side left" if tc_e == want else "different"
    if tc_e != want:
        problems.append(f"tokenizer_config.json: keys {sorted(k for k in set(want) | set(tc_e) if want.get(k) != tc_e.get(k))} "
                        "differ from the sibling's + padding_side left")
    tok = json.loads((export / "tokenizer.json").read_text())
    added = {t["content"]: t["id"] for t in tok.get("added_tokens", [])}
    gen_want = {"bos_token_id": added["<|endoftext|>"], "eos_token_id": [added["<|im_end|>"], added["<|endoftext|>"]],
                "pad_token_id": added["<|endoftext|>"]}
    gen = json.loads((export / "generation_config.json").read_text())
    status["generation_config.json"] = gen
    if gen != gen_want:
        problems.append(f"generation_config.json {gen} != {gen_want}")
    return {"status": status, "problems": problems}


def verify_export(checkpoint: Path, export: Path, sibling: Path, base: Path | None, expect: dict) -> dict:
    checkpoint, export, sibling = Path(checkpoint), Path(export), Path(sibling)
    base_dt = fp32_suffix_dtypes(base) if base is not None else None
    expect_side = base_dt is not None and any(v != "F32" for v in base_dt.values())
    cfg = json.loads((export / "config.json").read_text())
    rep = {"checkpoint": str(checkpoint), "export": str(export), "sibling": str(sibling),
           "base": str(base) if base else None, "time": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    _log("files")
    rep["files"] = check_files(export, sibling, expect_side)
    _log("config, dtypes, census, sibling files")
    rep["config"] = check_config(checkpoint, export)
    rep["dtypes"] = check_dtypes(export, base)
    rep["census"] = check_census(export, expect)
    rep["sibling_files"] = check_sibling_files(export, sibling)
    er = json.loads((export / "export_report.json").read_text())
    rep["export_report"] = {"ok": er.get("ok"), "problems": er.get("problems"),
                            "census_matches": er.get("census") == rep["census"]["census"]}
    rep["export_report"]["problems_here"] = ([] if er.get("ok") else ["export_report.json is not ok"]) + \
        ([] if rep["export_report"]["census_matches"] else ["export_report.json's census differs"])
    _log("tensors against the checkpoint (bytes)")
    rep["tensors"] = check_tensors(checkpoint, export, bool(cfg.get("tie_word_embeddings")))
    problems = [p for k in ("files", "config", "dtypes", "census", "sibling_files", "tensors")
                for p in rep[k]["problems"]] + rep["export_report"]["problems_here"]
    rep["problems"], rep["ok"] = problems, not problems
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--export", required=True, type=Path)
    ap.add_argument("--sibling-dir", required=True, type=Path, help="local snapshot of the export's sibling")
    ap.add_argument("--base", type=Path, default=None, help="base model dir (default: the checkpoint's args.json "
                    "model_dir)")
    ap.add_argument("--expect-experts", type=int, default=None)
    ap.add_argument("--expect-top-k", type=int, default=None)
    ap.add_argument("--expect-total", type=int, default=None)
    ap.add_argument("--expect-active", type=int, default=None)
    ap.add_argument("--json", type=Path, required=True)
    a = ap.parse_args(argv)
    from data_engine.guard import assert_not_quarantined
    for p in (a.checkpoint, a.export, a.sibling_dir, a.base):
        if p is not None:
            assert_not_quarantined(p)
    base = a.base
    if base is None and (a.checkpoint / "args.json").is_file():
        md = json.loads((a.checkpoint / "args.json").read_text()).get("model_dir")
        base = Path(md) if md and Path(md).is_dir() else None
    rep = verify_export(a.checkpoint, a.export, a.sibling_dir, base,
                        {"experts": a.expect_experts, "top_k": a.expect_top_k, "total": a.expect_total,
                         "active": a.expect_active})
    a.json.write_text(json.dumps(rep, indent=2) + "\n")
    c = rep["census"]["census"]
    print(json.dumps({"ok": rep["ok"], "problems": rep["problems"][:20], "total": c["total"], "active": c["active"],
                      "experts": (c["moe"] or {}).get("num_experts"), "tensors": rep["tensors"]["tensors"],
                      "bytes_compared": rep["tensors"]["bytes_compared"], "report": str(a.json)}, indent=1))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
