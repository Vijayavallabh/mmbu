"""Build a submission folder (the content of the public HF repo at the submitted SHA) from an HF export.

The folder holds exactly what the MMBU Submission Guide asks for and nothing else:
- weights as .safetensors only (+ index when sharded), byte-copied (optionally FP32 -> BF16 cast, see --cast-fp32);
- config.json, generation_config.json (bos/eos/pad only), tokenizer files, processor configs, chat template, LICENSE;
- mmbu_eval.yaml with only the Guide's keys, and MMBU_EVAL.md with the Guide's sections.
Export-side reports (export_report.json, trim_report.json, vocab_remap.json) stay in the export directory.
The folder is validated (package.validate_submission) at the end. Nothing is uploaded: creating or pushing a Hugging
Face repo needs the user's approval (docs/compliance.md section 10; package/hub_upload.py keeps repos private).

  uv run python -m package.submission --export <export_dir> --out /home/prachh/work/mmbu/release/rc0_t3_08b \\
      --base Qwen/Qwen3.5-0.8B [--team-name T042] [--dry-run-json <dry_run.json>] [--cast-fp32]
  # Track 2 (instruct base, untied lm_head, no vocabulary trimming)
  uv run python -m package.submission --export <export_dir> --out /home/prachh/work/mmbu/release/rc1_t2_9b \\
      --base Qwen/Qwen3.5-9B --track 2 --base-dir <local snapshot of Qwen/Qwen3.5-9B>
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import struct
from pathlib import Path

TEAM_PLACEHOLDER = "TODO_TEAM_NAME"
# Guide order; values are our defaults for the Track 3 0.8B model
YAML_DEFAULTS = {
    "team_name": TEAM_PLACEHOLDER,
    "track": 3,
    "dtype": "bfloat16",
    "runner": "vllm",
    "transformers_version": None,
    "max_model_len": 16384,
    "trust_remote_code": False,
    "model_impl": "auto",
    "chat_template": "tokenizer",
    "enable_thinking": False,     # trained on the template's non-thinking prefix (<think>\n\n</think>\n\n)
    "max_new_tokens": 4096,
    "mm_processor_kwargs": {},
    "limit_mm_per_prompt": {"image": 1},
    "tensor_parallel_size": 1,
}
REPO_FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
              "merges.txt", "special_tokens_map.json", "added_tokens.json", "chat_template.jinja", "chat_template.json",
              "preprocessor_config.json", "video_preprocessor_config.json", "processor_config.json", "LICENSE")
STOCK_FP32_SUFFIXES = ("linear_attn.A_log", "linear_attn.norm.weight")


def _yaml_scalar(v) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}: {_yaml_scalar(x)}" for k, x in v.items()) + "}"
    s = str(v)
    plain = s and all(c.isalnum() or c in "_-./:" for c in s) and s.lower() not in ("null", "true", "false", "yes", "no",
                                                                                   "on", "off", "~")
    return s if plain and not s[0].isdigit() else json.dumps(s)


def render_yaml(cfg: dict) -> str:
    """mmbu_eval.yaml in the Guide's key order, one key per line, no comments."""
    unknown = sorted(set(cfg) - set(YAML_DEFAULTS))
    if unknown:
        raise ValueError(f"keys not accepted by the Guide: {unknown}")
    return "".join(f"{k}: {_yaml_scalar(cfg[k])}\n" for k in YAML_DEFAULTS if k in cfg)


# ------------------------------------------------------------------------------------------------- precision cast
def f32_to_bf16_bytes(buf: bytes) -> bytes:
    """IEEE float32 -> bfloat16, round to nearest even (as torch's .to(torch.bfloat16)); NaNs stay (quiet) NaNs."""
    import numpy as np
    u = np.frombuffer(buf, dtype="<u4").astype(np.uint64)
    out = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    nan = (u & 0x7FFFFFFF) > 0x7F800000
    out[nan] = ((u[nan] >> 16) | 0x40).astype(np.uint16)
    return out.astype("<u2").tobytes()


def rewrite_cast_fp32(src: Path, dst: Path, cast: callable) -> list[str]:
    """Copy one safetensors file, casting the F32 tensors for which cast(name) is true to BF16. Returns cast names."""
    from package.safetensors_io import read_header
    header, base = read_header(src)
    names = sorted(header, key=lambda n: header[n]["data_offsets"][0])
    new_header, off, done = {}, 0, []
    for n in names:
        meta = header[n]
        s, e = meta["data_offsets"]
        size = e - s
        dt = meta["dtype"]
        if dt == "F32" and cast(n):
            dt, size = "BF16", size // 2
            done.append(n)
        new_header[n] = {"dtype": dt, "shape": meta["shape"], "data_offsets": [off, off + size]}
        off += size
    new_header["__metadata__"] = {"format": "pt"}
    raw = json.dumps(new_header, separators=(",", ":")).encode()
    raw += b" " * ((8 - len(raw) % 8) % 8)
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        fo.write(struct.pack("<Q", len(raw)))
        fo.write(raw)
        for n in names:
            s, e = header[n]["data_offsets"]
            fi.seek(base + s)
            buf = fi.read(e - s)
            fo.write(f32_to_bf16_bytes(buf) if n in done else buf)
    return done


# ---------------------------------------------------------------------------------------------------- MMBU_EVAL.md
def _arch_summary(cfg: dict) -> dict:
    tc = cfg.get("text_config", cfg)
    vc = cfg.get("vision_config", {})
    lt = tc.get("layer_types") or []
    return {"architecture": (cfg.get("architectures") or ["?"])[0], "model_type": cfg.get("model_type"),
            "layers": tc.get("num_hidden_layers"), "linear_attention_layers": lt.count("linear_attention"),
            "full_attention_layers": lt.count("full_attention"), "hidden_size": tc.get("hidden_size"),
            "intermediate_size": tc.get("intermediate_size"), "vocab_size": tc.get("vocab_size"),
            "tied": cfg.get("tie_word_embeddings", tc.get("tie_word_embeddings")),
            "vision_depth": vc.get("depth"), "vision_hidden": vc.get("hidden_size"), "patch": vc.get("patch_size"),
            "merge": vc.get("spatial_merge_size")}


BASE_COMPARE_FILES = ("chat_template.jinja", "preprocessor_config.json", "video_preprocessor_config.json",
                      "tokenizer.json", "vocab.json", "merges.txt", "tokenizer_config.json")
_THINK_IF = re.compile(r"\{%-?\s*if\s+enable_thinking\s+is\s+defined\s+and\s+enable_thinking\s+is\s+(true|false)\s*-?%\}"
                       r"(.*?)\{%-?\s*else\s*-?%\}(.*?)\{%-?\s*endif\s*-?%\}", re.DOTALL)


def _thinking_blocks(template: str) -> tuple[str, list[dict]]:
    """The template with every `if enable_thinking is defined and enable_thinking is true|false ... else ... endif`
    block replaced by a marker, and per block what it emits for enable_thinking true, false and not passed ("unset")."""
    blocks = []

    def repl(m):
        a, b = m.group(2).strip(), m.group(3).strip()
        blocks.append({"true": a, "false": b, "unset": b} if m.group(1) == "true" else
                      {"true": b, "false": a, "unset": b})
        return "\x00enable_thinking\x00"
    return _THINK_IF.sub(repl, template), blocks


def thinking_default(template: str) -> str | None:
    """'thinking' or 'non-thinking': what the template renders when enable_thinking is not passed (None: no toggle)."""
    _, blocks = _thinking_blocks(template)
    if not blocks:
        return None
    return "thinking" if blocks[-1]["unset"] == blocks[-1]["true"] else "non-thinking"


def template_relation(ours: str, base: str) -> str:
    """'identical' (byte-identical); 'thinking_default_only': the same template except what its enable_thinking
    block(s) emit when enable_thinking is not passed (with enable_thinking true or false both render the same text);
    otherwise 'different'."""
    if ours == base:
        return "identical"
    rest_o, bo = _thinking_blocks(ours)
    rest_b, bb = _thinking_blocks(base)
    if rest_o != rest_b or not bo or len(bo) != len(bb):
        return "different"
    if any(o["true"] != b["true"] or o["false"] != b["false"] for o, b in zip(bo, bb)):
        return "different"
    return "thinking_default_only" if any(o["unset"] != b["unset"] for o, b in zip(bo, bb)) else "different"


def _json_key_diff(a: Path, b: Path) -> list[str] | None:
    try:
        x, y = json.loads(a.read_text()), json.loads(b.read_text())
    except (ValueError, OSError):
        return None
    if not (isinstance(x, dict) and isinstance(y, dict)):
        return None
    missing = object()
    return sorted(k for k in set(x) | set(y) if x.get(k, missing) != y.get(k, missing))


def compare_with_base(repo: Path, base_dir: Path | None) -> dict | None:
    """Tokenizer, processor and template files against a local snapshot of the base model: per file a dict with
    "status" 'identical' (byte-identical), 'thinking_default_only' (chat template, see template_relation), 'different'
    or 'absent' (missing on either side); differing JSON files also list the top-level "keys" that differ, and the
    template entry records both thinking defaults."""
    if base_dir is None:
        return None
    out = {}
    for name in BASE_COMPARE_FILES:
        a, b = Path(repo) / name, Path(base_dir) / name
        if not (a.exists() and b.exists()):
            out[name] = {"status": "absent"}
        elif name == "chat_template.jinja":
            ours, base = a.read_text(), b.read_text()
            out[name] = {"status": template_relation(ours, base), "default": thinking_default(ours),
                         "base_default": thinking_default(base)}
        elif a.read_bytes() == b.read_bytes():
            out[name] = {"status": "identical"}
        else:
            out[name] = {"status": "different"}
            keys = _json_key_diff(a, b) if name.endswith(".json") else None
            if keys is not None:
                out[name]["keys"] = keys
    return out


def vocab_line(trim: dict) -> str:
    """The MMBU_EVAL.md vocabulary bullet. Its exact-tokenization promise follows the safety margin train.trim_vocab
    actually used (trim_report.json `margin_ranges`, entries like "U+0020-U+007E printable ASCII"): text made only of
    characters in those ranges tokenizes as with the base tokenizer, and so does every corpus string (proof 1). A report
    without margin information promises only the corpus."""
    names = [f"{r.split(' ', 1)[1]} ({r.split(' ', 1)[0]})" if " " in r else r for r in (trim.get("margin_ranges") or [])]
    line = (f"- Vocabulary: reduced from {trim['source_rows']:,} to {trim['kept']:,} embedding rows by removing tokens "
            "the model does not use; the tokenizer (vocab, merges, added tokens), `config.json` and "
            "`generation_config.json` were rebuilt with contiguous ids in the base order, and the chat template is "
            "byte-identical. All special tokens and the 256 byte-level tokens are kept, so any text still tokenizes. ")
    if names:
        line += (f"Text made only of characters from these Unicode ranges tokenizes exactly as with the base tokenizer: "
                 f"{', '.join(names)}; so does every string of our training and evaluation text. ")
    else:
        line += "Every string of our training and evaluation text tokenizes exactly as with the base tokenizer. "
    return line + ("Other text may be split into different (smaller) tokens than the base tokenizer would use, "
                   "down to byte-level tokens.")


def render_md(cfg: dict, yaml_cfg: dict, params: dict, base: str, trim: dict | None, runtime: dict | None,
              fp32_cast: bool, n_fp32: int, same: dict | None = None) -> str:
    a = _arch_summary(cfg)
    total = params["total"]
    comp = params["by_component"]
    tied = bool(a["tied"])
    embeddings = ("Input and output embeddings are tied (`tie_word_embeddings: true`)." if tied else
                  "The input embedding and the output projection (`lm_head`) are separate matrices "
                  "(`tie_word_embeddings: false`).")
    mtp = ("The multi-token-prediction (MTP) head of the base checkpoint is not included (the harness never uses it)."
           if not comp.get("mtp") else
           f"The multi-token-prediction (MTP) head ({comp['mtp']:,} parameters) is included but never used.")
    lines = ["# MMBU_EVAL", "",
             "Evaluation notes for the MMBU organizers (read when debugging). Settings live in `mmbu_eval.yaml`.", "",
             "## Architecture summary and relation to the base model", "",
             f"- Base model: `{base}` (Apache-2.0). Same architecture, `{a['architecture']}` (`model_type: "
             f"{a['model_type']}`); vLLM and transformers run it natively, no custom code (`trust_remote_code: false`).",
             f"- Language model: {a['layers']} layers ({a['linear_attention_layers']} Gated DeltaNet linear-attention, "
             f"{a['full_attention_layers']} gated full-attention), hidden size {a['hidden_size']}, MLP "
             f"{a['intermediate_size']}; vision encoder: {a['vision_depth']}-layer ViT (hidden {a['vision_hidden']}, "
             f"patch {a['patch']}, spatial merge {a['merge']}). {embeddings}",
             f"- Weights: fine-tuned from the base. {mtp}"]
    if trim:
        lines.append(vocab_line(trim))
    parts = [f"language {comp.get('language', 0):,}", f"embedding {comp.get('embedding', 0):,}"]
    if comp.get("lm_head"):
        parts.append(f"output projection (`lm_head`) {comp['lm_head']:,}")
    parts.append(f"vision {comp.get('vision', 0):,}")
    if comp.get("mtp"):
        parts.append(f"MTP {comp['mtp']:,}")
    counted = ("tied embedding counted once" if tied else
               "untied: input embedding and output projection each counted")
    lines += [f"- Parameters: {total:,} total, {total:,} active (dense; {counted}): {', '.join(parts)}.", "",
              "## Runner and versions tested", ""]
    if runtime and runtime.get("versions"):
        v = runtime["versions"]
        lines.append(f"- Runner: vLLM {v.get('vllm', '?')} (transformers {v.get('transformers', '?')}, torch "
                     f"{v.get('torch', '?')}) on 1x {runtime.get('gpu', '?')}, fully offline (`HF_HUB_OFFLINE=1`, "
                     "`TRANSFORMERS_OFFLINE=1`), with exactly the settings in `mmbu_eval.yaml`.")
    else:
        lines.append(f"- Runner: `{yaml_cfg['runner']}` with the settings in `mmbu_eval.yaml`. TODO: versions tested.")
    lines += [f"- {x}" for x in (runtime or {}).get("runner_notes", [])]

    def status(name: str) -> str | None:
        return None if same is None or name not in same else same[name]["status"]

    def ident(name: str) -> str:
        return {"identical": "byte-identical to the base model's", "different": "different from the base model's",
                "thinking_default_only": "identical to the base model's"}.get(status(name),
                                                                              "TODO: confirm against the base files")

    think = ("`enable_thinking: false` renders the generation prompt with the template's empty "
             "`<think>\\n\\n</think>\\n\\n` block (non-thinking)" if not yaml_cfg["enable_thinking"] else
             "`enable_thinking: true` opens a `<think>` block in the generation prompt")
    if status("chat_template.jinja") == "thinking_default_only":
        t = same["chat_template.jinja"]
        template = ("- Chat template: `chat_template.jinja` (also in `tokenizer_config.json`) is the base model's Qwen3.5 "
                    "template with one change, the default used when `enable_thinking` is not passed "
                    f"({t['default']} here, {t['base_default']} in the base); with `enable_thinking` set to true or "
                    f"false it renders exactly what the base template renders. {think}. No system prompt is injected.")
    else:
        template = (f"- Chat template: `chat_template.jinja` (also in `tokenizer_config.json`) is "
                    f"{ident('chat_template.jinja')} Qwen3.5 template; {think}. No system prompt is injected.")
    lines += ["- Official evaluation image: TODO (record the image tag once it has been tested).", "",
              "## Custom processor and chat template", "",
              "- Processor: stock `Qwen3VLProcessor`, no custom code; `preprocessor_config.json` is "
              f"{ident('preprocessor_config.json')}. The original image size is not added to the prompt.",
              template]
    if same:
        others = [n for n in BASE_COMPARE_FILES if n not in ("chat_template.jinja", "preprocessor_config.json")]
        bits = []
        identical = [f"`{n}`" for n in others if status(n) == "identical"]
        if identical:
            bits.append("byte-identical to the base model's: " + ", ".join(identical))
        for n in others:
            if status(n) == "different":
                keys = same[n].get("keys")
                bits.append(f"`{n}` differs" + (" in " + ", ".join(f"`{k}`" for k in keys) if keys else ""))
        if bits:
            lines.append("- Other tokenizer and processor files: " + "; ".join(bits) + ".")
    lines += ["", "## Known issues and workarounds", ""]
    issues = list((runtime or {}).get("known_issues", []))
    if n_fp32 and not fp32_cast:
        issues.append(f"{n_fp32} small tensors (`linear_attn.A_log`, `linear_attn.norm.weight`) are stored in FP32, "
                      "exactly as in the base checkpoint; everything else is BF16. vLLM keeps `A_log` in FP32 and "
                      "casts the norm weights to the model dtype.")
    if not issues:
        issues.append("None known.")
    lines += [f"- {x}" for x in issues] + ["", "## Expected GPU memory and seconds per question", ""]
    if runtime and runtime.get("resources"):
        r = runtime["resources"]
        lines += [f"- Weights: {r.get('weights_gib', '?')} GiB of safetensors; peak GPU memory in our run "
                  f"{r.get('peak_gib', '?')} GiB at `gpu_memory_utilization={r.get('gpu_memory_utilization', '?')}` "
                  "(vLLM pre-allocates KV and Mamba-state cache up to that fraction).",
                  f"- Seconds per question on 1x {runtime.get('gpu', '?')}: {r.get('s_per_q_batched', '?')} s batched "
                  f"(Pass 1 + Pass 2 throughput over {r.get('n_questions', '?')} questions), "
                  f"{r.get('s_per_q_sequential', '?')} s one request at a time."]
        lines += [f"- {x}" for x in runtime.get("resource_notes", [])]
    else:
        lines.append("- TODO: measure with package/dry_run.py.")
    lines += ["", "## Dev-set examples with exact expected outputs", "",
              "TODO(dev-sanity): three dev-set examples with this model's exact expected outputs (Pass 1 and Pass 2), "
              "generated on the frozen model by the dev-quarantine sanity module (`eval/harness_replica/sanity/`) "
              "only. Do not write them by hand.", ""]
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------------------- build
def build(export: Path, out: Path, base: str, team_name: str = TEAM_PLACEHOLDER, overrides: dict | None = None,
          runtime: dict | None = None, cast_fp32: bool = False, force: bool = False,
          base_dir: Path | None = None, known_issues: list[str] | None = None,
          resource_notes: list[str] | None = None, runner_notes: list[str] | None = None) -> dict:
    from package.param_count import census
    from package.safetensors_io import iter_tensors
    from package.validate_submission import validate

    export, out = Path(export), Path(out)
    if out.exists() and any(out.iterdir()):
        if not force or not (out / "mmbu_eval.yaml").exists():
            raise SystemExit(f"{out} is not empty (use --force to rebuild a previous submission folder)")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    weights = sorted(export.glob("*.safetensors"))
    if not weights:
        raise SystemExit(f"no safetensors in {export}")
    cast_names: list[str] = []
    for fp in weights:
        if cast_fp32:
            cast_names += rewrite_cast_fp32(fp, out / fp.name, lambda n: n.endswith(STOCK_FP32_SUFFIXES))
        else:
            shutil.copyfile(fp, out / fp.name)
    if (export / "model.safetensors.index.json").exists():
        idx = json.loads((export / "model.safetensors.index.json").read_text())
        if cast_fp32:
            idx.setdefault("metadata", {})["total_size"] = sum(
                e - s for n, dt, sh, f, s, e in iter_tensors(sorted(out.glob("*.safetensors"))))
        (out / "model.safetensors.index.json").write_text(json.dumps(idx, indent=2) + "\n")
    for name in REPO_FILES:
        if (export / name).exists():
            shutil.copyfile(export / name, out / name)
    gen = out / "generation_config.json"
    if gen.exists():   # docs/compliance.md section 8
        g = json.loads(gen.read_text())
        gen.write_text(json.dumps({k: g[k] for k in ("bos_token_id", "eos_token_id", "pad_token_id") if k in g},
                                  indent=2) + "\n")
    ycfg = dict(YAML_DEFAULTS, team_name=team_name, **(overrides or {}))
    (out / "mmbu_eval.yaml").write_text(render_yaml(ycfg))
    cfg = json.loads((out / "config.json").read_text())
    c = census(out)
    trim = json.loads((export / "trim_report.json").read_text()) if (export / "trim_report.json").exists() else None
    n_fp32 = sum(1 for n, dt, *_ in iter_tensors(sorted(out.glob("*.safetensors"))) if dt == "F32")
    same = compare_with_base(out, base_dir)
    if known_issues:
        runtime = dict(runtime or {}, known_issues=list((runtime or {}).get("known_issues", [])) + list(known_issues))
    if resource_notes:
        runtime = dict(runtime or {}, resource_notes=list(resource_notes))
    if runner_notes:
        runtime = dict(runtime or {}, runner_notes=list(runner_notes))
    (out / "MMBU_EVAL.md").write_text(render_md(cfg, ycfg, c, base, trim, runtime, cast_fp32, n_fp32, same))
    report = validate(out)
    report["cast_fp32_tensors"] = len(cast_names)
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build an MMBU submission folder from an HF export")
    ap.add_argument("--export", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--base", required=True, help="declared base model, e.g. Qwen/Qwen3.5-0.8B")
    ap.add_argument("--team-name", default=TEAM_PLACEHOLDER)
    ap.add_argument("--track", type=int, choices=[1, 2, 3], default=3)
    ap.add_argument("--enable-thinking", choices=["true", "false"], default="false")
    ap.add_argument("--dry-run-json", type=Path, default=None, help="package.dry_run output (fills MMBU_EVAL.md)")
    ap.add_argument("--cast-fp32", action="store_true", help="cast the FP32 linear-attention tensors to BF16")
    ap.add_argument("--force", action="store_true", help="replace a previous submission folder at --out")
    ap.add_argument("--known-issue", action="append", default=[], help="extra MMBU_EVAL.md known issue (repeatable)")
    ap.add_argument("--resource-note", action="append", default=[], help="extra measured resource fact (repeatable)")
    ap.add_argument("--runner-note", action="append", default=[],
                    help="extra line under 'Runner and versions tested', e.g. a second vLLM version (repeatable)")
    ap.add_argument("--base-dir", type=Path, default=None,
                    help="local snapshot of the base model, to state which processor/template files are identical")
    a = ap.parse_args(argv)
    runtime = json.loads(a.dry_run_json.read_text()) if a.dry_run_json else None
    r = build(a.export, a.out, a.base, a.team_name, {"track": a.track, "enable_thinking": a.enable_thinking == "true"},
              runtime, a.cast_fp32, a.force, a.base_dir, a.known_issue, a.resource_note, a.runner_note)
    print(json.dumps(r, indent=2, default=str))
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
