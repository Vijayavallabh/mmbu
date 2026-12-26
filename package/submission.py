"""Build a submission folder (the content of the public HF repo at the submitted SHA) from an HF export.

The folder holds exactly what the MMBU Submission Guide asks for and nothing else:
- weights as .safetensors only (+ index when sharded), byte-copied (optionally FP32 -> BF16 cast, see --cast-fp32);
- config.json, generation_config.json (bos/eos/pad only), tokenizer files, processor configs, chat template;
- the licence and model card (package/model_card.py; MMBU_PLAN.md 12.4b item 8, docs/compliance.md sections 5 and 10):
  LICENSE = the CC BY-NC-SA 4.0 legal code, LICENSE.base-model = the base model's Apache-2.0 LICENSE (the base
  snapshot's with --base-dir, else the export's), README.md = model card (front matter, base, parameter counts,
  licence, data disclosure) and, with --training-meta, TRAINING_DATA.md = every training dataset with its licence
  (--shards: the shard build the training JSONL came from, so that each evaluation-overlap exclusion list is stated as
  applied or not applied by that build; needed when a trained dataset has one);
- mmbu_eval.yaml with only the Guide's keys (YAML_DEFAULTS; max_model_len 32,768 in both tracks, so that the stock
  processor's largest image, 16,384 visual tokens, the Guide's 4,096 new tokens and a 1,024-token prompt margin fit:
  package.validate_submission checks this from the folder's own preprocessor_config.json), and MMBU_EVAL.md with the
  Guide's sections. Its numbers come only from package.dry_run results (--dry-run-json, plus --extra-dry-run-json for
  e.g. a lower gpu_memory_utilization, each with its own one-at-a-time latency and the memory fraction the engine
  resolved), each recorded under this package's mmbu_eval.yaml settings (check_runs, GENERATION_KEYS: a dry run under
  other settings, e.g. another max_model_len, is refused before anything is written); with --base-dir it lists every
  key of config.json and generation_config.json that differs from the base snapshot (docs/compliance.md section 8); it
  always carries the standard known issues (greedy decoding is not bit-reproducible, so compare parsed answers and
  metadata values; the vLLM 0.19.1 GDN prefill crash and its triton workaround; very large images: the largest image's
  visual tokens against max_model_len, computed from the processor settings, image_limit_issue). The
  Guide's "eval image tag" line states that the official evaluation image and its tag were not available to us, so
  nothing was tested in it, and names the runner versions the dry runs (and the dev-set examples) were run with
  (official_image_line); it never claims a test in the official image.
- MMBU_EVAL.md's "Three dev-set examples with your model's exact expected outputs" come only from --dev-examples, the
  JSON that eval/harness_replica/sanity/dev_examples.py writes for this package (each example's request texts, image
  file name and exact Pass-1 and Pass-2 replies, in code blocks). It is refused (before anything is written) when it is
  malformed, when its weights' sha256 differ from this package's (weights_sha256 of every .safetensors file: the
  folder's with --text-only, else the export's, which the build copies byte for byte; with --cast-fp32 give it to the
  --text-only rewrite) or when it was generated under other mmbu_eval.yaml settings (GENERATION_KEYS). Without it the
  section keeps its TODO(dev-sanity) placeholder, so validate_submission --final fails.
Export-side reports (export_report.json, trim_report.json, vocab_remap.json) stay in the export directory.
The folder is validated (package.validate_submission) at the end. Nothing is uploaded: creating or pushing a Hugging
Face repo needs the user's approval (docs/compliance.md section 10; package/hub_upload.py keeps repos private).
--text-only rewrites only the generated texts (README.md, TRAINING_DATA.md, MMBU_EVAL.md) of an existing folder, e.g.
after a fix of the card tooling or for the final team name: weights and every other file stay untouched, and the
folder's yaml and licence files must be exactly what a full build with the same arguments writes.
--trainable names the weights the training recipe trained (train/sft.sh TRAINABLE). For a recipe that trains only some
weights (mlp_gate_up: the language model's MLP gate_proj and up_proj) README.md and MMBU_EVAL.md say so, after the
folder's weights have been compared tensor by tensor with the --base-dir snapshot (required): the build stops unless
every tensor that differs from the base is one the recipe trains (trained_scope).
A mixture-of-experts folder (Track-3 MoE route, docs/overhaul_addendum_moe_2026-12-20.md) needs an MoE recipe:
--trainable moe_nonrouted (run 1 alone) or moe_heal (run 1, expert pruning, heal; with --moe-keep and --moe-heal-start),
plus --base-dir. Its texts (model_card.moe_card_head, _render_md_moe) state the expert geometry, the stages and their
tensor-by-tensor checks (moe_trained_scope: the checkpoint's per-expert tensors against the base's fused ones), the
active parameter count first, as P, with the stored total next to it (U5 amendment, approved 2026-12-20), and the MoE
known issues (kernel, expert storage). The packaging-time inputs --moe-soup-n (1; an average of 2 or more runs only
through the soup's --moe-soup-report, whose ingredients give N and are checked as runs of the recipe),
--moe-select-report, --moe-kernel-json, --moe-template-check, --dry-run-json and --dev-examples fill the rest; whatever
is missing reads a visible '<<FILL IN AT PACKAGING: ...>>' marker, which validate_submission --final refuses. A dense
folder's texts are unchanged.
  # X_P (pruned, healed, vocabulary-trimmed export; one heal, or a soup of heals: --moe-soup-report instead of N 1):
  uv run python -m package.submission --export <trimmed export> --out <dir> --base Qwen/Qwen3.6-35B-A3B \\
      --base-dir <Qwen3.6-35B-A3B snapshot> --trainable moe_heal --moe-keep <keep_experts.json> \\
      --moe-select-report <select_report.json> --moe-heal-start <pruned model> --moe-soup-n 1 \\
      --moe-template-check <template_check report> [--moe-kernel-json <kernel.json> --dry-run-json ... \\
      --extra-dry-run-json ... --dev-examples ...] --training-meta ... --shards ... --text-generator ... --team-name ...

  uv run python -m package.submission --export <export_dir> --out /home/prachh/work/mmbu/release/rc0_t3_08b \\
      --base Qwen/Qwen3.5-0.8B [--team-name T042] [--dry-run-json <dry_run.json>] [--cast-fp32] \\
      [--training-meta <sft jsonl>.meta.jsonl --shards <its shard build> --kd-teacher "<teacher>" \\
       --text-generator "<generator and use>"]
  # Track 2 (instruct base, untied lm_head, no vocabulary trimming)
  uv run python -m package.submission --export <export_dir> --out /home/prachh/work/mmbu/release/rc1_t2_9b \\
      --base Qwen/Qwen3.5-9B --track 2 --base-dir <local snapshot of Qwen/Qwen3.5-9B> --training-meta ...
  # ... of a model trained with train/sft.sh TRAINABLE=mlp_gate_up: add --trainable mlp_gate_up
  # final texts: the build's arguments (with --team-name <name>, as the yaml was built) plus --text-only \\
  #     --dry-run-json <dry_run.json> --dev-examples <package>_work/dev_examples.json; then validate_submission --final
"""
from __future__ import annotations

import argparse
import hashlib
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
    # Both tracks (coordinator decision 2026-12-10, on a reviewer's note the user relayed): the stock processor turns
    # an image into up to 16,384 visual tokens (size.longest_edge 16,777,216 px / (16 x 2)^2), so the Guide's example
    # 16,384 leaves no room for the question and the 4,096 new tokens once an image reaches about 12 MP; 32,768 >=
    # 16,384 + 4,096 + the 1,024-token prompt margin that package.validate_submission checks (image_budget).
    "max_model_len": 32768,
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
              "preprocessor_config.json", "video_preprocessor_config.json", "processor_config.json")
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
            # vocab.json's top-level keys are the tokens themselves: no key list for it
            keys = _json_key_diff(a, b) if name.endswith(".json") and name != "vocab.json" else None
            if keys is not None:
                out[name]["keys"] = keys
    return out


VOCAB_FILES = ("tokenizer.json", "vocab.json", "merges.txt")
MAX_LISTED_KEYS = 12


def _differs(name: str, entry: dict, trimmed: bool) -> str:
    """'`file` differs ...' for the other-files bullet: the differing top-level keys when there are few, their count
    otherwise; the vocabulary files of a trimmed model are rebuilt by design."""
    if trimmed and name in VOCAB_FILES:
        return f"`{name}` rebuilt for the reduced vocabulary"
    keys = entry.get("keys")
    if not keys:
        return f"`{name}` differs"
    if len(keys) > MAX_LISTED_KEYS:
        return f"`{name}` differs in {len(keys)} top-level keys"
    return f"`{name}` differs in " + ", ".join(f"`{k}`" for k in keys)


def vocab_line(trim: dict, template: str = "is byte-identical", rows: str = "embedding rows") -> str:
    """The MMBU_EVAL.md vocabulary bullet. Its exact-tokenization promise follows the safety margin train.trim_vocab
    actually used (trim_report.json `margin_ranges`, entries like "U+0020-U+007E printable ASCII"): text made only of
    characters in those ranges tokenizes as with the base tokenizer, and so does every corpus string (proof 1). A report
    without margin information promises only the corpus. template / rows: how the bullet names what the reduction did
    to the chat template and which rows it removed (a mixture-of-experts model's template is the base's with another
    default, and it loses input embedding and output projection rows: _render_md_moe)."""
    names = [f"{r.split(' ', 1)[1]} ({r.split(' ', 1)[0]})" if " " in r else r for r in (trim.get("margin_ranges") or [])]
    line = (f"- Vocabulary: reduced from {trim['source_rows']:,} to {trim['kept']:,} {rows} by removing tokens "
            "the model does not use; the tokenizer (vocab, merges, added tokens), `config.json` and "
            "`generation_config.json` were rebuilt with contiguous ids in the base order, and the chat template "
            f"{template}. All special tokens and the 256 byte-level tokens are kept, so any text still tokenizes. ")
    if names:
        line += (f"Text made only of characters from these Unicode ranges tokenizes exactly as with the base tokenizer: "
                 f"{', '.join(names)}; so does every string of our training and evaluation text. ")
    else:
        line += "Every string of our training and evaluation text tokenizes exactly as with the base tokenizer. "
    return line + ("Other text may be split into different (smaller) tokens than the base tokenizer would use, "
                   "down to byte-level tokens.")


# Configuration files against the base model (docs/compliance.md section 8: every packaging deviation from the declared
# base goes to the organizers, so MMBU_EVAL.md lists every differing key of config.json and generation_config.json).
ABSENT = "<absent>"


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict) and v:
            out.update(_flatten(v, key))
        else:
            out[key] = v
    return out


def json_deviations(ours: Path, base: Path) -> dict:
    """Key-by-key comparison of one of our JSON files with the base model's (nested keys dotted): {"status":
    'identical' | 'different' | 'added' (the base has no such file) | 'missing' (we have none) | 'absent' (neither),
    "changes": [{"key", "base", "ours"}] (ABSENT for a key that one side lacks), "content" for an added file}."""
    if not ours.exists():
        return {"status": "missing" if base.exists() else "absent"}
    if not base.exists():
        return {"status": "added", "content": json.loads(ours.read_text())}
    a, b = _flatten(json.loads(base.read_text())), _flatten(json.loads(ours.read_text()))
    changes = [{"key": k, "base": a.get(k, ABSENT), "ours": b.get(k, ABSENT)} for k in sorted(set(a) | set(b))
               if a.get(k, ABSENT) != b.get(k, ABSENT)]
    return {"status": "different" if changes else "identical", "changes": changes}


def config_deviations(repo: Path, base_dir: Path | None) -> dict | None:
    """config.json and generation_config.json against a local snapshot of the base model (None without one)."""
    if base_dir is None:
        return None
    return {n: json_deviations(Path(repo) / n, Path(base_dir) / n) for n in ("config.json", "generation_config.json")}


def _val(v) -> str:
    s = json.dumps(v)
    return f"`{s}`" if len(s) <= 48 else f"`{s[:45]}...`"


def _change(c: dict) -> str:
    if c["base"] == ABSENT:
        return f"`{c['key']}` added ({_val(c['ours'])})"
    if c["ours"] == ABSENT:
        return f"`{c['key']}` removed (base {_val(c['base'])})"
    return f"`{c['key']}` {_val(c['base'])} -> {_val(c['ours'])}"


def _token_names(repo: Path) -> dict:
    try:
        tj = json.loads((Path(repo) / "tokenizer.json").read_text())
    except (OSError, ValueError):
        return {}
    return {t["id"]: t["content"] for t in tj.get("added_tokens", []) if "id" in t and "content" in t}


def config_lines(dev: dict | None, repo: Path, trimmed: bool) -> list[str]:
    """MMBU_EVAL.md bullets for config.json and generation_config.json against the base model."""
    if dev is None:
        return ["- `config.json` and `generation_config.json`: TODO: compare them with the base model's (--base-dir)."]
    out = []
    c = dev["config.json"]
    if c["status"] == "different":
        out.append(f"- `config.json` differs from the base model's in {len(c['changes'])} keys (all listed; nested keys "
                   "dotted): " + "; ".join(_change(x) for x in c["changes"]) + "." +
                   (" The token ids and `vocab_size` follow the reduced vocabulary." if trimmed else ""))
    elif c["status"] == "identical":
        out.append("- `config.json` is identical to the base model's, key by key.")
    else:
        out.append(f"- `config.json`: {c['status']} in the comparison with the base model's files.")
    g = dev["generation_config.json"]
    names = _token_names(repo)
    if g["status"] == "added":
        content = g["content"]
        ids = sorted({i for k in ("bos_token_id", "eos_token_id", "pad_token_id")
                      for i in (content.get(k) if isinstance(content.get(k), list) else [content.get(k)])
                      if isinstance(i, int) and i in names})
        named = ", ".join(f"{i} = `{names[i]}`" for i in ids)
        out.append("- `generation_config.json` is added (the base repository has none). It holds only "
                   f"`{json.dumps(content)}`" + (f" ({named})" if named else "") +
                   "; vLLM and transformers stop generation at its `eos_token_id` tokens.")
    elif g["status"] == "different":
        out.append(f"- `generation_config.json` differs from the base model's in {len(g['changes'])} keys: "
                   + "; ".join(_change(x) for x in g["changes"]) + ".")
    elif g["status"] == "identical":
        out.append("- `generation_config.json` is identical to the base model's, key by key.")
    elif g["status"] == "missing":
        out.append("- The base model's `generation_config.json` is not included.")
    return out


# Known issues every vLLM package of ours carries (MMBU_EVAL.md "Known issues and workarounds").
REPRO_ISSUE = ("Greedy decoding in vLLM is not bit-reproducible: two batched runs with identical settings can return "
               "different replies, and so can batched vs one-request-at-a-time decoding, a different model path (vLLM "
               "keys its torch.compile cache by the path) or another vLLM version, because near-tied logits flip under "
               "small numerical differences. When checking the dev-set examples below, compare the parsed answers and "
               "metadata values, not the raw text.")
GDN_PREFILL_ISSUE = ("With vLLM 0.19.1 (FlashInfer 0.6.6) in one of our environments, the default Gated DeltaNet prefill "
                     "backend (FlashInfer's JIT-compiled kernel on Hopper) failed at the first prefill with "
                     "'RuntimeError: run failed' from FlashInfer's gdn_prefill; its JIT build had linked an older system "
                     "CUDA runtime.{ok} Workaround if the engine dies there: `gdn_prefill_backend='triton'` (verified on "
                     "vLLM 0.19.1).")
ENV_NOTES = {"VLLM_USE_FLASHINFER_SAMPLER": "greedy decoding does not use that sampler",
             "VLLM_NO_USAGE_STATS": "no usage statistics", "DO_NOT_TRACK": "no usage statistics"}


def image_limit(repo: Path, yaml_cfg: dict) -> dict | None:
    """The processor's largest image in visual tokens (max_pixels // (patch x merge)^2) next to max_model_len, from the
    folder's preprocessor_config.json and the yaml (package.validate_submission.image_budget, which validate checks)."""
    from package.validate_submission import image_budget
    return image_budget(repo, yaml_cfg)


_PIXEL_SOURCE = {"mm_processor_kwargs max_pixels": "`max_pixels` in `mm_processor_kwargs`",
                 "mm_processor_kwargs size.longest_edge": "`size.longest_edge` in `mm_processor_kwargs`",
                 "preprocessor_config.json size.longest_edge": "`size.longest_edge` in `preprocessor_config.json`",
                 "preprocessor_config.json max_pixels": "`max_pixels` in `preprocessor_config.json`"}


def image_limit_issue(lim: dict | None, runtime: dict | None = None) -> str | None:
    """MMBU_EVAL.md's known issue on very large images: the processor's largest image in visual tokens against
    max_model_len, computed from the processor settings and the yaml (image_limit), never measured. When the context
    holds that image, the Guide's 4,096 new tokens and the prompt margin (what validate_submission requires), the line
    states how many tokens remain for the chat template and the question text; otherwise from which image size on a
    request no longer fits. A dry run (runtime) adds only that it ran with this max_model_len, when it recorded so."""
    if not lim or lim.get("room") is None:
        return None
    side, mml, reply = lim["side"], lim["max_model_len"], lim["reply_tokens"]
    text = (f"Very large images: the processor resizes an image to at most {lim['max_pixels']:,} pixels "
            f"({_PIXEL_SOURCE.get(lim['source'], lim['source'])}), that is at most {lim['max_tokens']:,} visual tokens "
            f"({side}x{side} pixels per token), and `max_model_len` is {mml:,}.")
    if lim["room"] >= lim["prompt_margin"]:
        text += (f" With an image of that size and the full {reply:,} new tokens, {lim['room']:,} tokens of the context "
                 "remain for the chat template and the question text (computed from these settings): no image size "
                 "alone makes a request exceed `max_model_len`.")
    else:
        fit = max(mml - reply, 0)            # visual tokens that fill the context next to a full reply
        text += (f" From an image of about {fit * side ** 2 / 1e6:.1f} megapixels ({fit:,} visual tokens) on, the image "
                 f"and a full {reply:,}-token reply leave no room for the question, so the request no longer fits "
                 "`max_model_len` (vLLM rejects a prompt longer than `max_model_len` and stops a reply that reaches "
                 f"it). A `max_model_len` of at least {lim['needed']:,}, or a lower `max_pixels` in "
                 "`mm_processor_kwargs`, would avoid this.")
    if ((runtime or {}).get("engine_args") or {}).get("max_model_len") == mml:
        text += " The dry run below ran with this `max_model_len`."
    return text


VLLM_DEFAULT_UTIL = {"0.32.0": 0.92}      # vllm/config/cache.py of that release (envs/compat-vllm032)


def _util(run: dict) -> str:
    """gpu_memory_utilization of a dry run as the engine resolved it; never a guessed default."""
    explicit = (run.get("engine_args") or {}).get("gpu_memory_utilization")
    em = run.get("engine_memory") or {}
    ext = " (extensible KV cache)" if em.get("extensible_kv_cache") else ""
    if explicit is not None:
        return f"`gpu_memory_utilization={explicit}` (set by us){ext}"
    if em.get("gpu_memory_utilization") is not None:
        return f"vLLM's default `gpu_memory_utilization`, which resolved to {em['gpu_memory_utilization']}{ext}"
    return "vLLM's default `gpu_memory_utilization` (this dry run did not record the value it resolved to)"


def _requests(run: dict) -> str:
    n1, n2 = run.get("n_pass1"), run.get("n_pass2")
    return f"{n1:,} Pass-1 + {n2:,} Pass-2 requests" if isinstance(n1, int) and isinstance(n2, int) else "requests"


def _peak(run: dict) -> str:
    r, m = run.get("resources") or {}, run.get("memory_mib") or {}
    s = f"{r.get('peak_gib', '?')} GiB on the device"
    if "own_processes_peak" in m:
        s += f" ({r.get('own_processes_peak_gib', '?')} GiB in our vLLM processes"
        s += "; no other process on that GPU)" if m.get("other_processes_peak") == 0 else ")"
    return s


def _one_at_a_time(run: dict, detail: bool = True) -> str:
    r, t, q = run.get("resources") or {}, run.get("timing") or {}, run.get("sequential") or {}
    s = f"{r.get('s_per_q_sequential', '?')} s one request at a time"
    if detail and isinstance(q.get("n_pass1"), int):
        s += f" (mean over the first {q['n_pass1']} Pass-1 and {q['n_pass2']} Pass-2 requests"
        if "pass1_s_per_request_sequential_max" in t:
            s += (f"; slowest Pass-1 request {t['pass1_s_per_request_sequential_max']} s, slowest Pass-2 request "
                  f"{t['pass2_s_per_request_sequential_max']} s")
        s += ")"
    return s


def _agreement_counts(run: dict) -> tuple[str, str, str, str] | None:
    q = run.get("sequential") or {}
    a1, a2 = q.get("batched_equals_one_at_a_time_pass1"), q.get("batched_equals_one_at_a_time_pass2")
    if not (isinstance(a1, str) and isinstance(a2, str) and "/" in a1 and "/" in a2):
        return None
    return (*a1.split("/"), *a2.split("/"))


def _agreement_of_all(runs: list[dict]) -> str | None:
    """_agreement for every dry run that MMBU_EVAL.md describes, so that no run with a difference is left out."""
    runs = [r for r in runs if _agreement_counts(r)]
    if len(runs) < 2:
        return _agreement(runs[0]) if runs else None

    def at(r: dict) -> str:
        u = (r.get("engine_args") or {}).get("gpu_memory_utilization")
        u = u if u is not None else (r.get("engine_memory") or {}).get("gpu_memory_utilization", "an unrecorded value")
        return f"{u}" + ("" if _vllm(r) == _vllm(runs[0]) else f" ({_vllm(r)})")

    k1, n1, k2, n2 = _agreement_counts(runs[0])
    rest = [f"for {a} of {b} and {c} of {d} at {at(r)}" for r in runs[1:] for a, b, c, d in [_agreement_counts(r)]]
    return (f" In the dry runs below ({_vllm(runs[0])}), batched and one-at-a-time replies were identical for {k1} of {n1} "
            f"Pass-1 and {k2} of {n2} Pass-2 requests at `gpu_memory_utilization={at(runs[0])}`, and "
            f"{', and '.join(rest)}.")


def _agreement(run: dict) -> str | None:
    counts = _agreement_counts(run)
    if not counts:
        return None
    k1, n1, k2, n2 = counts
    return (f" In the dry run below ({_vllm(run)}), batched and one-at-a-time replies were identical for {k1} of {n1} "
            f"Pass-1 and {k2} of {n2} Pass-2 requests.")


def _vllm(run: dict) -> str:
    return f"vLLM {(run.get('versions') or {}).get('vllm', '?')}"


def resource_lines(runtime: dict | None, extra_runs: list[dict]) -> list[str]:
    """'Expected GPU memory and seconds per question' from dry_run.json files: the main run, then each extra run (e.g. a
    lower gpu_memory_utilization) with its own one-at-a-time latency next to the main run's."""
    if not (runtime and runtime.get("resources")):
        return ["- TODO: measure with package/dry_run.py."]
    r = runtime["resources"]
    lines = [f"- Weights: {r.get('weights_gib', '?')} GiB of safetensors. Peak GPU memory in our dry run "
             f"({_vllm(runtime)}, {_requests(runtime)}): {_peak(runtime)}, at {_util(runtime)} (vLLM pre-allocates the "
             "KV and Mamba-state cache up to that fraction of GPU memory).",
             f"- Seconds per question (one Pass-1 plus one Pass-2 request) on 1x {runtime.get('gpu', '?')}: "
             f"{r.get('s_per_q_batched', '?')} s batched (each pass sent as one batch), {_one_at_a_time(runtime)}."]
    for x in extra_runs:
        xr = x.get("resources") or {}
        lines.append(f"- With {_util(x)}: {_vllm(x)}, {_requests(x)}; peak {_peak(x)}; {xr.get('s_per_q_batched', '?')} s "
                     f"per question batched; {_one_at_a_time(x)}, versus {_one_at_a_time(runtime, detail=False)} in the "
                     "run above.")
    return lines


def weights_line(trained: dict | None, mtp: str, further: dict | None = None) -> str:
    """MMBU_EVAL.md's Weights bullet. For a recipe that trains only some weights (trained: trained_scope) it names them
    and states what the tensor-by-tensor comparison with the base checkpoint found. further: package.further_training's."""
    if further:
        from package import further_training as F
        return F.weights_line(trained, mtp, further)
    if not trained:
        return f"- Weights: fine-tuned from the base. {mtp}"
    from package import model_card as M
    s = M.TRAINABLE_SCOPES[trained["trainable"]]
    found = ("exactly these tensors differ from it" if trained["changed"] == trained["scope_tensors"] else
             f"{trained['changed']:,} of these {trained['scope_tensors']:,} tensors differ from it")
    return (f"- Weights: fine-tuned from the base, training only {s['what']} ({s['tensors']} "
            f"{M.scope_layers(trained)}: {trained['scope_tensors']:,} tensors, {trained['scope_params']:,} parameters); "
            f"every other weight stayed frozen. Checked tensor by tensor against the base checkpoint: {found}, and the "
            f"other {trained['identical']:,} tensors are byte-identical to it. {mtp}")


# ---------------------------------------------------- MMBU_EVAL.md: runner versions and the official evaluation image
STACK_PACKAGES = ("transformers", "torch", "tokenizers", "flashinfer-python")     # as package.dry_run records them


def runner_stack(versions: dict | None) -> str | None:
    """'vLLM 0.32.0 (transformers 5.19.0, torch 2.13.0, ...)' from the versions a run recorded (package.dry_run, or the
    dev-set examples' runner); None when no vLLM version was recorded."""
    v = versions or {}
    if not v.get("vllm"):
        return None
    rest = [f"{p} {v[p]}" for p in STACK_PACKAGES if v.get(p)]
    return f"vLLM {v['vllm']}" + (f" ({', '.join(rest)})" if rest else "")


def official_image_line(runs: list[dict | None]) -> str:
    """The Guide's 'Runner and versions you tested with (eval image tag, or transformers version)': the official
    evaluation image and its tag were not available to us, so nothing in MMBU_EVAL.md was tested in it; the runner
    stacks of the given runs (dry runs, dev-set examples) are named as what we tested with. Never claims a test in the
    official image."""
    stacks = list(dict.fromkeys(s for s in (runner_stack((r or {}).get("versions")) for r in runs) if s))
    line = "- Official evaluation image: not tested. The image and its tag were not available to us"
    if not stacks:
        return line + "."
    return line + "; we tested with " + " and with ".join(stacks) + " in our own offline environment instead."


# ------------------------------------------------------------------------- MMBU_EVAL.md: the three dev-set examples
DEV_EXAMPLES_SCHEMA = "mmbu-dev-examples/1"    # eval/harness_replica/sanity/dev_examples.py SCHEMA
DEV_EXAMPLES_N = 3
GENERATION_KEYS = tuple(k for k in YAML_DEFAULTS if k not in ("team_name", "track"))   # yaml keys a reply depends on
DEV_TODO = ("TODO(dev-sanity): three dev-set examples with this model's exact expected outputs (Pass 1 and Pass 2), "
            "generated on the frozen model by the dev-quarantine sanity module (`eval/harness_replica/sanity/`) "
            "only. Do not write them by hand.")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_HEX40 = re.compile(r"[0-9a-f]{40}")


def weights_sha256(folder: Path) -> dict[str, str]:
    """{file name: sha256} of every .safetensors file at the folder's root: the weights a package publishes."""
    out = {}
    for p in sorted(Path(folder).glob("*.safetensors")):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for block in iter(lambda: f.read(64 << 20), b""):
                h.update(block)
        out[p.name] = h.hexdigest()
    return out


def _chat_messages(msgs) -> bool:
    return (isinstance(msgs, list) and bool(msgs)
            and all(isinstance(m, dict) and isinstance(m.get("role"), str) and isinstance(m.get("content"), (str, list))
                    for m in msgs))


def dev_examples_problems(doc) -> list[str]:
    """Why a dev-examples document (eval/harness_replica/sanity/dev_examples.py) cannot fill MMBU_EVAL.md; [] when it
    can."""
    if not isinstance(doc, dict):
        return ["not a JSON object"]
    p = []
    if doc.get("schema") != DEV_EXAMPLES_SCHEMA:
        p.append(f"schema {doc.get('schema')!r}, expected {DEV_EXAMPLES_SCHEMA!r}")
    w = doc.get("weights_sha256")
    if not (isinstance(w, dict) and w and all(isinstance(k, str) and k.endswith(".safetensors") and isinstance(x, str)
                                               and _HEX64.fullmatch(x) for k, x in w.items())):
        p.append("weights_sha256 must map every .safetensors file to its sha256")
    if not _HEX40.fullmatch(str((doc.get("dev_snapshot") or {}).get("commit"))):
        p.append("dev_snapshot.commit must be the full 40-hex commit of the dev snapshot")
    if not isinstance(doc.get("yaml"), dict):
        p.append("yaml (the settings the replies were generated under) is missing")
    if not runner_stack((doc.get("runner") or {}).get("versions")):
        p.append("runner.versions has no vLLM version")
    if not str((doc.get("selection") or {}).get("summary") or "").strip():
        p.append("selection.summary is missing")
    ex = doc.get("examples")
    if not (isinstance(ex, list) and len(ex) == DEV_EXAMPLES_N):
        return p + [f"examples: exactly {DEV_EXAMPLES_N} expected"]
    ids = []
    for i, e in enumerate(ex, 1):
        if not isinstance(e, dict):
            p.append(f"example {i} is not an object")
            continue
        ids.append(e.get("dev_item_id"))
        for k in ("dev_item_id", "task_type", "image_file_name"):
            if not (isinstance(e.get(k), str) and e[k].strip()):
                p.append(f"example {i}: {k} is missing")
        name = e.get("image_file_name")
        if isinstance(name, str) and (name != Path(name).name or "\\" in name or name in (".", "..")):
            p.append(f"example {i}: image_file_name must be a bare file name, not a path")
        for key in ("pass1", "pass2"):
            q = e.get(key)
            if not isinstance(q, dict):
                p.append(f"example {i}: {key} is missing")
                continue
            if not _chat_messages(q.get("messages")):
                p.append(f"example {i}: {key}.messages must be the request's chat messages")
            if not isinstance(q.get("reply"), str):
                p.append(f"example {i}: {key}.reply is missing")
            if not (isinstance(q.get("n_tokens"), int) and not isinstance(q.get("n_tokens"), bool)):
                p.append(f"example {i}: {key}.n_tokens is missing")
            if q.get("finish_reason") != "stop":
                p.append(f"example {i}: the {key} reply did not end on the model's stop "
                         f"(finish_reason {q.get('finish_reason')!r})")
    if len(set(map(str, ids))) != len(ids):
        p.append("the examples repeat a dev item")
    return p


def check_dev_examples(doc, weights: dict[str, str], ycfg: dict) -> None:
    """Refuse (SystemExit) a dev-examples document that cannot fill this package's MMBU_EVAL.md: malformed, generated on
    other weights (weights: weights_sha256 of the package's weights) or under other generation settings than the
    package's yaml (GENERATION_KEYS; the team name and the track do not change a reply)."""
    problems = dev_examples_problems(doc)
    if problems:
        raise SystemExit("--dev-examples: " + "; ".join(problems))
    if doc["weights_sha256"] != weights:
        raise SystemExit(f"--dev-examples were generated on other weights (sha256 {doc['weights_sha256']}; this "
                         f"package's weights: {weights}): generate them on this package")
    diff = [k for k in GENERATION_KEYS if doc["yaml"].get(k) != ycfg.get(k)]
    if diff:
        raise SystemExit("--dev-examples were generated under other mmbu_eval.yaml settings: " + "; ".join(
            f"{k} {doc['yaml'].get(k)!r} there, {ycfg.get(k)!r} here" for k in diff))


def check_runs(runs: list[tuple[str, dict | None]], ycfg: dict) -> None:
    """Refuse (SystemExit) a dry run (--dry-run-json, --extra-dry-run-json: (option, package.dry_run result) pairs) that
    was recorded under other mmbu_eval.yaml settings than this package's (its 'yaml'; GENERATION_KEYS, as for the dev
    examples): MMBU_EVAL.md states a run's memory, speed and reply agreement as this package's, so they must have been
    measured under its settings; a dry run at max_model_len 16,384 does not describe a package at 32,768. A result that
    records no yaml (none of package.dry_run's) is not checked."""
    for option, run in runs:
        y = (run or {}).get("yaml")
        if not isinstance(y, dict):
            continue
        diff = [k for k in GENERATION_KEYS if y.get(k) != ycfg.get(k)]
        if diff:
            raise SystemExit(f"{option} was run under other mmbu_eval.yaml settings: " + "; ".join(
                f"{k} {y.get(k)!r} there, {ycfg.get(k)!r} here" for k in diff) + ": run package.dry_run again on this "
                "package")


def request_json(messages: list[dict]) -> str:
    """A request's chat messages as MMBU_EVAL.md shows them (dev_examples checks this very text for publication)."""
    return json.dumps(messages, indent=2, ensure_ascii=False)


def reply_json(reply: str) -> str:
    """A reply as a JSON string, shown besides the reply when a code block cannot show it exactly (exact_note)."""
    return json.dumps(reply, ensure_ascii=False)


def exact_note(reply: str) -> bool:
    """Whether a code block cannot show the reply exactly (leading or trailing whitespace, a carriage return)."""
    return reply != reply.strip() or "\r" in reply


def _fence(text: str, info: str = "") -> list[str]:
    """A fenced code block holding text verbatim; the fence is longer than any run of backticks inside it."""
    run = max((len(m.group(0)) for m in re.finditer(r"`+", text)), default=0)
    f = "`" * max(3, run + 1)
    return [f + info, text, f]


def _code(text: str) -> str:
    """An inline code span holding text verbatim."""
    run = max((len(m.group(0)) for m in re.finditer(r"`+", text)), default=0)
    pad = " " if text.startswith("`") or text.endswith("`") else ""
    return "`" * (run + 1) + pad + text + pad + "`" * (run + 1)


def dev_example_lines(doc: dict | None, yaml_cfg: dict) -> list[str]:
    """The section 'Dev-set examples with exact expected outputs': the TODO placeholder without a document (checked by
    check_dev_examples), else the three examples with their requests (chat messages, the image part naming the image
    file) and exact replies in code blocks."""
    if not doc:
        return [DEV_TODO, ""]
    commit = doc["dev_snapshot"]["commit"]
    weights = ", ".join(f"`{n}` sha256 `{h}`" for n, h in sorted(doc["weights_sha256"].items()))
    runner = doc.get("runner") or {}
    lines = [f"Three items of the public dev set (revision `{commit}`) with the exact replies of the weights in this "
             f"repository ({weights}), as a load check.", "",
             f"- Selection, by a rule fixed in code before any run: {doc['selection']['summary'].strip().rstrip('.')}. "
             "The examples are a load check only. As items of the public dev set they also counted in the aggregate dev "
             "scores that we used to choose between finished checkpoints; they were not used individually.",
             f"- Settings: those in `mmbu_eval.yaml` (at most {yaml_cfg['max_new_tokens']:,} new tokens, "
             f"`enable_thinking: {_yaml_scalar(yaml_cfg['enable_thinking'])}`, `chat_template: "
             f"{yaml_cfg['chat_template']}`) with greedy decoding (temperature 0, seed 0, one generation); "
             f"{runner_stack(runner.get('versions'))} on 1x {runner.get('gpu') or 'GPU'}, fully offline, each request "
             "sent on its own.",
             "- Requests: Pass 1 and Pass 2 are separate requests with no shared context, built by our replica of the "
             "evaluation protocol (Pass 1: the item's question with our instruction to answer in JSON; Pass 2: the "
             "published Pass-2 prompt naming the item's annotated metadata fields). Each sends the original image (the "
             "dev-set image file named in the example, converted to RGB only; the model's processor does any resizing) "
             "before the text of the user turn; below, the image part names that file. If the official harness words a "
             "request differently, its replies can differ; the replies below answer exactly the requests shown.",
             "- Replies: exactly as generated, between the fences. Greedy decoding is not bit-reproducible across batch "
             "composition, model path or vLLM version (see Known issues): if a raw reply differs, compare the parsed "
             "answer and metadata values.", ""]
    for i, e in enumerate(doc["examples"], 1):
        lines += [f"### Example {i}: {e['task_type']}, dev item {_code(e['dev_item_id'])}", "",
                  f"- Image: {_code(e['image_file_name'])} (the dev-set image file; not included here)", ""]
        for key, name in (("pass1", "Pass 1"), ("pass2", "Pass 2")):
            q = e[key]
            lines += [f"{name} request (chat messages):", ""] + _fence(request_json(q["messages"]), "json") + [""]
            lines += [f"Expected {name} reply ({q['n_tokens']:,} generated tokens):", ""] + _fence(q["reply"]) + [""]
            if exact_note(q["reply"]):
                lines += ["The same reply as a JSON string (it has leading or trailing whitespace or a carriage return, "
                          "which the block above cannot show exactly):", ""]
                lines += _fence(reply_json(q["reply"]), "json") + [""]
    return lines


def render_md(cfg: dict, yaml_cfg: dict, params: dict, base: str, trim: dict | None, runtime: dict | None,
              fp32_cast: bool, n_fp32: int, same: dict | None = None, *, cfg_dev: dict | None = None,
              extra_runs: list[dict] | None = None, image_issue: str | None = None, repo: Path | None = None,
              licence: str | None = None, trained: dict | None = None, dev_examples: dict | None = None,
              moe: dict | None = None, further: dict | None = None) -> str:
    """moe: moe_context of a mixture-of-experts model, whose notes are _render_md_moe's; None for a dense model, whose
    notes are unchanged. further: package.further_training's context (weights_line)."""
    if moe is not None:
        return _render_md_moe(cfg, yaml_cfg, params, base, trim, runtime, fp32_cast, n_fp32, same, cfg_dev=cfg_dev,
                              extra_runs=extra_runs, image_issue=image_issue, repo=repo, licence=licence,
                              dev_examples=dev_examples, moe=moe)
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
    trial = []
    if further:
        from package import further_training as F
        trial = F.trial_line(further)
    lines = ["# MMBU_EVAL", "", *trial,
             "Evaluation notes for the MMBU organizers (read when debugging). Settings live in `mmbu_eval.yaml`.", "",
             "## Architecture summary and relation to the base model", "",
             f"- Base model: `{base}` (Apache-2.0). Same architecture, `{a['architecture']}` (`model_type: "
             f"{a['model_type']}`); vLLM and transformers run it natively, no custom code (`trust_remote_code: false`).",
             f"- Language model: {a['layers']} layers ({a['linear_attention_layers']} Gated DeltaNet linear-attention, "
             f"{a['full_attention_layers']} gated full-attention), hidden size {a['hidden_size']}, MLP "
             f"{a['intermediate_size']}; vision encoder: {a['vision_depth']}-layer ViT (hidden {a['vision_hidden']}, "
             f"patch {a['patch']}, spatial merge {a['merge']}). {embeddings}",
             weights_line(trained, mtp, further)]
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
    lines.append(f"- Parameters: {total:,} total, {total:,} active (dense; {counted}): {', '.join(parts)}.")
    lines += config_lines(cfg_dev, Path(repo) if repo else Path("."), bool(trim))
    if licence:
        lines.append(licence)
    lines += ["", "## Runner and versions tested", ""]
    if runtime and runtime.get("versions"):
        v = runtime["versions"]
        env = runtime.get("env") or {}
        env_text = ("; environment variables set: " + ", ".join(
            f"`{k}={x}`" + (f" ({ENV_NOTES[k]})" if k in ENV_NOTES else "") for k, x in env.items())) if env else ""
        dev_text = ("; deviations from the yaml settings: " + "; ".join(runtime["deviations"])
                    if runtime.get("deviations") else "")
        mem = (runtime.get("engine_args") or {}).get("gpu_memory_utilization")
        mem_text = f" except `gpu_memory_utilization={mem}`" if mem is not None else ""
        lines.append(f"- Runner: vLLM {v.get('vllm', '?')} (transformers {v.get('transformers', '?')}, torch "
                     f"{v.get('torch', '?')}) on 1x {runtime.get('gpu', '?')}, fully offline (`HF_HUB_OFFLINE=1`, "
                     "`TRANSFORMERS_OFFLINE=1`), with exactly the settings in `mmbu_eval.yaml` and vLLM's default engine "
                     f"arguments otherwise{mem_text}{dev_text}{env_text}.")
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
    tested = [runtime, *(extra_runs or []), *([dev_examples.get("runner")] if dev_examples else [])]
    lines += [official_image_line(tested), "",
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
                bits.append(_differs(n, same[n], bool(trim)))
        if bits:
            lines.append("- Other tokenizer and processor files: " + "; ".join(bits) + ".")
    lines += ["", "## Known issues and workarounds", ""]
    issues = []
    if yaml_cfg.get("runner") == "vllm":
        issues.append(REPRO_ISSUE + ((_agreement(runtime) or "") if runtime else ""))
    issues += list((runtime or {}).get("known_issues", []))
    if a["linear_attention_layers"]:
        ok = (f" {_vllm(runtime)} with default settings ran correctly in the dry run below."
              if runtime and runtime.get("versions") else "")
        issues.append(GDN_PREFILL_ISSUE.format(ok=ok))
    if image_issue:
        issues.append(image_issue)
    if n_fp32 and not fp32_cast:
        issues.append(f"{n_fp32} small tensors (`linear_attn.A_log`, `linear_attn.norm.weight`) are stored in FP32, "
                      "exactly as in the base checkpoint; everything else is BF16. vLLM keeps `A_log` in FP32 and "
                      "casts the norm weights to the model dtype.")
    if not issues:
        issues.append("None known.")
    lines += [f"- {x}" for x in issues] + ["", "## Expected GPU memory and seconds per question", ""]
    lines += resource_lines(runtime, list(extra_runs or []))
    lines += [f"- {x}" for x in (runtime or {}).get("resource_notes", [])]
    lines += ["", "## Dev-set examples with exact expected outputs", ""] + dev_example_lines(dev_examples, yaml_cfg)
    return "\n".join(lines)


# ------------------------------------------------------------------------- MMBU_EVAL.md of a mixture-of-experts model
def moe_weights_line(moe: dict, mtp: str) -> str:
    """MMBU_EVAL.md's Weights bullet of an MoE model: the stages (model_card.moe_changes words them in full in README.md)
    and the tensor-by-tensor checks (moe_trained_scope), or fill markers while they cannot be stated."""
    from package import model_card as M
    s = moe["stage1"]
    run1 = f"fine-tuned from the base with its routed experts frozen ({s['trainable']:,} trainable parameters)"
    if moe.get("low"):
        run1 += ": " + M.run_words(moe["low"]["first"]["stage1"])
    if moe["recipe"] == "moe_nonrouted":
        soup = M._stage_soup(moe)
        check = M.moe_check_text(moe, "routed", M.routed_check_words, "the tensor-by-tensor check of the routed "
                                 "experts against the base checkpoint (--trainable moe_nonrouted --base-dir)")
        return f"- Weights: {run1}; {soup}. {M._cap(check)}. {mtp}"
    p, h = moe["prune"], moe["heal"]
    k, e0 = moe["experts"], moe["base_experts"]
    stages = [run1,
              f"pruned to {k:,} of the {e0:,} routed experts per layer, chosen per layer from routing statistics on "
              f"{p['n_cal']:,} of our training rows ({M.MOE_CRITERIA[p['criterion']]}; see `README.md`), the removed "
              "experts' router rows dropped and the kept router rows copied unchanged (no rescaling), top-"
              f"{moe['base_top_k'] if moe.get('low') else moe['top_k']} routing kept; the kept experts are numbered 0..{k - 1} in the order of their ids in the "
              "base",
              "healed: only the kept experts' gate and up projections, the routers and the shared experts' gate and "
              f"up projections trained ({h['trainable']:,} parameters)" +
              (": " + M.run_words(moe["low"]["first"]["heal"]) if moe.get("low") else ""),
              *M.moe_final_stages(moe)]
    checks = [M.moe_check_text(moe, "start", M.start_check_words, "the tensor-by-tensor check of the pruned model's "
                               "experts against the base checkpoint (--moe-heal-start, --moe-keep, --base-dir)"),
              M.moe_heal_check(moe, "the tensor-by-tensor check of the final weights against the pruned model "
                               "(--moe-heal-start)")]
    return ("- Weights: " + "; ".join(f"({i}) {x}" for i, x in enumerate(stages, 1)) + ". " +
            M._cap("; ".join(checks)) + f". {mtp}")


def moe_params_line(params: dict, moe: dict) -> str:
    """MMBU_EVAL.md's Parameters bullet of an MoE model: the active count first, as P, the stored total next to it."""
    from package import model_card as M
    counted, parts = M.moe_parts(params, moe)
    k, e = moe["top_k"], moe["experts"]
    return (f"- Parameters: {params['active']:,} active, the count P of the Track 3 efficiency term ({M.p_source(moe)}); "
            f"{params['total']:,} stored in total. Active = stored total - routed x (1 - {k}/{e}): "
            f"{M.moe_active(moe)}. Stored total ({counted}): {parts}.{M.moe_planned(moe)}")


def moe_kernel_issue(moe: dict) -> str:
    """The known issue on the MoE kernels: what our runs used (moe['kernel'], recorded from the dry run's vLLM log), and
    the untested Blackwell path (vLLM 0.32.0's unquantized MoE oracle: FlashInfer TRTLLM, FlashInfer CUTLASS, Triton,
    batched Triton, with both FlashInfer kernels moved to the back on Hopper, SM90; fused_moe/oracle/unquantized.py)."""
    from package import model_card as M
    kr = moe.get("kernel")
    if kr:
        cls = f" (`{kr['experts_class']}`)" if kr.get("experts_class") else ""
        tested = (f"in our dry run of this folder on 1x {kr['gpu']} (vLLM {kr['vllm']}, BF16 weights, unquantized), "
                  f"vLLM selected its {kr['backend']} fused-MoE kernel{cls} out of {', '.join(kr['candidates'])}")
    else:
        tested = M.fill("the MoE kernel that vLLM selected in the dry run of this folder (--moe-kernel-log: that "
                        "run's vLLM log, with its --dry-run-json): TRITON, TritonExperts on H100 in our load check of "
                        "the pruned model")
    return (f"Mixture-of-experts kernel: {tested}. On Blackwell GPUs (for example B200), vLLM 0.32.0 tries FlashInfer's "
            "TRTLLM BF16 MoE kernel first, then FlashInfer CUTLASS, then Triton. We have no Blackwell GPU, so that path "
            f"is untested with this model, whose {moe['experts']:,} routed experts per layer are an unusual count. If "
            "the engine fails in the MoE layers there, vLLM's engine argument `moe_backend=\"triton\"` (vLLM 0.32.0) "
            "selects the kernel we tested; `mmbu_eval.yaml` cannot set it.")


def moe_storage_issue(moe: dict, ran: bool) -> str | None:
    """The known issue on the per-expert layout (None for fused experts, the Hub's own layout). Only a pruned, healed
    model (moe_heal) states the transformers load: our load check (MS1) loaded the pruned model the heals started from,
    never run 1 alone."""
    if moe["layout"] != "per_expert":
        return None
    dry = " (the dry run below)" if ran else ""
    hf = ("; transformers 5.16.1 loaded it too, with no missing or unexpected keys, in our load check of the pruned "
          "model before healing" if moe["recipe"] == "moe_heal" else "")
    return ("Expert storage: the routed experts are stored one tensor per expert (`mlp.experts.<j>.gate_proj.weight`, "
            f"`up_proj` and `down_proj`, j = 0..{moe['experts'] - 1}), the layout that ms-swift's save under "
            "transformers 5.16.1 writes; the base checkpoint stores them fused (`mlp.experts.gate_up_proj`, "
            f"`mlp.experts.down_proj`). vLLM 0.32.0 loads this layout natively{dry}{hf}.")


def moe_length_issue(moe: dict) -> str | None:
    """The known issue on replies that reached the token limit on our own validation sets, for a model whose training
    was continued (moe['continued']); None for any other model, whose text does not change. It is stated only from this
    model's own gate record (length_record): nothing when the record counts no such reply, else the given note; a fill
    marker without the record, so validate --final refuses a package that leaves the question open."""
    from package import model_card as M
    if not (moe.get("continued") or moe.get("low")):
        return None
    rec = moe.get("length")
    if rec is None:
        return M.fill("replies of this model that reached the token limit on our own validation sets "
                      "(--moe-gate-record: this model's own prelook.json, never final.json; the line goes away if it "
                      "counts none, else --moe-length-note describes them)")
    return rec["note"]


def _moe_template_line(same: dict | None, yaml_cfg: dict, repo: Path | None, moe: dict) -> str:
    """The chat-template bullet of an MoE model: the relation to the base template (compare_with_base), where the
    template lives (Qwen3.6's tokenizer_config.json embeds none), and our check that it renders our training rows as
    training did (moe['template_check'], tools/moe/template_check.py), or a fill marker without that check: the
    addendum (2.5) ships the template only 'tested to render our rows byte-identically', so validate --final refuses a
    package that does not state the test."""
    from package import model_card as M
    think = ("`enable_thinking: false` renders the generation prompt with the template's empty "
             "`<think>\\n\\n</think>\\n\\n` block (non-thinking)" if not yaml_cfg["enable_thinking"] else
             "`enable_thinking: true` opens a `<think>` block in the generation prompt")
    t = (same or {}).get("chat_template.jinja")
    if not t or t["status"] == "absent":
        return "- Chat template: " + M.fill("the chat template against the base model's (package.submission --base-dir)")
    embedded = False
    try:
        embedded = isinstance(json.loads((Path(repo) / "tokenizer_config.json").read_text()).get("chat_template"), str)
    except (OSError, ValueError, TypeError):
        pass
    where = "`chat_template.jinja`" + (" (also in `tokenizer_config.json`)" if embedded else "")
    fam = moe["family"]
    if t["status"] == "thinking_default_only":
        line = (f"- Chat template: {where} is the base model's {fam} template with one change, the default used when "
                f"`enable_thinking` is not passed ({t['default']} here, {t['base_default']} in the base); with "
                f"`enable_thinking` set to true or false it renders exactly what the base template renders. {think}. "
                "No system prompt is injected.")
    else:
        word = "byte-identical to" if t["status"] == "identical" else "different from"
        line = f"- Chat template: {where} is {word} the base model's {fam} template; {think}. No system prompt is injected."
    tc = moe.get("template_check")
    if tc:
        line += (f" We rendered {tc['n']:,} of our training rows (stratified over all {tc['strata']:,} combinations of "
                 "answer format, thinking branch and system prompt) with this template: with `enable_thinking` false "
                 "or not passed, every prompt and every full conversation equals what our training template (ms-swift's "
                 "`qwen3_5`) rendered, byte for byte and token for token.")
    else:
        line += " " + M.fill("our check that this template renders our training rows exactly as training did "
                             "(tools/moe/template_check.py's report on this folder's chat_template.jinja: "
                             "package.submission --moe-template-check)")
    return line


def _render_md_moe(cfg: dict, yaml_cfg: dict, params: dict, base: str, trim: dict | None, runtime: dict | None,
                   fp32_cast: bool, n_fp32: int, same: dict | None, *, cfg_dev: dict | None, extra_runs,
                   image_issue: str | None, repo: Path | None, licence: str | None, dev_examples: dict | None,
                   moe: dict) -> str:
    """MMBU_EVAL.md of a mixture-of-experts model: the Guide's sections, with the expert geometry, the stages and
    their checks, the active count first, the MoE known issues (kernel, expert storage) and fill markers for every
    packaging-time value not given (config comparison, dry runs, dev-set examples)."""
    from package import model_card as M
    comp = params["by_component"]
    tied = bool(moe.get("tied"))
    embeddings = ("Input and output embeddings are tied (`tie_word_embeddings: true`)." if tied else
                  "The input embedding and the output projection (`lm_head`) are separate matrices "
                  "(`tie_word_embeddings: false`).")
    mtp = ("The multi-token-prediction (MTP) head of the base checkpoint is not included (the harness never uses it)."
           if not comp.get("mtp") else
           f"The multi-token-prediction (MTP) head ({comp['mtp']:,} parameters) is included but never used.")
    n_exp, top, n_base = moe["experts"], moe["top_k"], moe["base_experts"]
    kept = (f", except that every layer keeps {n_exp:,} of the base's {n_base:,} routed experts "
            f"(`text_config.num_experts`: {n_exp:,}; {n_base:,} in the base)" if M.moe_pruned(moe) else "")
    if moe.get("low"):
        kept += (f", and that each token goes to {top:,} experts instead of {moe['base_top_k']:,} "
                 f"(`text_config.num_experts_per_tok`: {top:,}; {moe['base_top_k']:,} in the base)")
    as_base = f"{moe['base_top_k']:,} in the base; see step 6 below" if moe.get("low") else "as in the base"
    v = moe["vision"]
    lines = ["# MMBU_EVAL", "",
             "Evaluation notes for the MMBU organizers (read when debugging). Settings live in `mmbu_eval.yaml`.", "",
             "## Architecture summary and relation to the base model", "",
             f"- Base model: `{base}` (Apache-2.0), a mixture-of-experts model. Same architecture, "
             f"`{moe['architecture']}` (`model_type: {moe['model_type']}`){kept}; vLLM and transformers run it "
             "natively, no custom code (`trust_remote_code: false`).",
             f"- Language model: {moe['layers']} layers ({moe['linear']} Gated DeltaNet linear-attention, {moe['full']} "
             f"gated full-attention), hidden size {moe['hidden']}. Every layer's MLP is a mixture of experts: a router "
             f"scores the {n_exp:,} routed experts (width {moe['expert_width']}) and sends each token to {top} of "
             f"them (`num_experts_per_tok: {top}`, {as_base}), and {moe['shared']} shared expert (width "
             f"{moe['shared_width']}) processes every token. Vision encoder: {v['depth']}-layer ViT (hidden "
             f"{v['hidden']}, patch {v['patch']}, spatial merge {v['merge']}). {embeddings}",
             moe_weights_line(moe, mtp)]
    if trim:
        lines.append(vocab_line(trim, template="is unchanged by this step",
                                rows="embedding rows" if tied else "rows of the input embedding and of the output "
                                                                    "projection")
                     + M.moe_planned(moe))
    lines.append(moe_params_line(params, moe))
    if cfg_dev is None:
        lines.append("- `config.json` and `generation_config.json`: " + M.fill(
            "both against the base model's, every differing key listed (package.submission --base-dir on the final "
            "folder)"))
    else:
        lines += config_lines(cfg_dev, Path(repo) if repo else Path("."), bool(trim))
    if licence:
        lines.append(licence)
    lines += ["", "## Runner and versions tested", ""]
    if runtime and runtime.get("versions"):
        rv = runtime["versions"]
        env = runtime.get("env") or {}
        env_text = ("; environment variables set: " + ", ".join(
            f"`{x}={y}`" + (f" ({ENV_NOTES[x]})" if x in ENV_NOTES else "") for x, y in env.items())) if env else ""
        dev_text = ("; deviations from the yaml settings: " + "; ".join(runtime["deviations"])
                    if runtime.get("deviations") else "")
        mem = (runtime.get("engine_args") or {}).get("gpu_memory_utilization")
        mem_text = f" except `gpu_memory_utilization={mem}`" if mem is not None else ""
        if mem is not None and mem == VLLM_DEFAULT_UTIL.get(rv.get("vllm")):
            mem_text = f" (`gpu_memory_utilization={mem}`, passed explicitly, is also vLLM {rv['vllm']}'s default)"
        lines.append(f"- Runner: vLLM {rv.get('vllm', '?')} (transformers {rv.get('transformers', '?')}, torch "
                     f"{rv.get('torch', '?')}) on 1x {runtime.get('gpu', '?')}, fully offline (`HF_HUB_OFFLINE=1`, "
                     "`TRANSFORMERS_OFFLINE=1`), with exactly the settings in `mmbu_eval.yaml` and vLLM's default engine "
                     f"arguments otherwise{mem_text}{dev_text}{env_text}.")
    else:
        lines.append("- Runner: " + M.fill(
            f"the runner line of package.dry_run on this folder (`{yaml_cfg['runner']}` with the settings in "
            "`mmbu_eval.yaml`, fully offline; --dry-run-json)"))
    lines += [f"- {x}" for x in (runtime or {}).get("runner_notes", [])]
    tested = [runtime, *(extra_runs or []), *([dev_examples.get("runner")] if dev_examples else [])]

    def ident(name: str) -> str:
        st = ((same or {}).get(name) or {}).get("status")
        return {"identical": "byte-identical to the base model's",
                "different": "different from the base model's"}.get(st) or M.fill(
            f"`{name}` against the base model's (package.submission --base-dir)")

    lines += [official_image_line(tested), "",
              "## Custom processor and chat template", "",
              "- Processor: stock `Qwen3VLProcessor`, no custom code; `preprocessor_config.json` is "
              f"{ident('preprocessor_config.json')}. The original image size is not added to the prompt.",
              _moe_template_line(same, yaml_cfg, repo, moe)]
    others = [n for n in BASE_COMPARE_FILES if n not in ("chat_template.jinja", "preprocessor_config.json")]
    if same and all(n in same for n in others):
        bits = []
        identical = [f"`{n}`" for n in others if same[n]["status"] == "identical"]
        if identical:
            bits.append("byte-identical to the base model's: " + ", ".join(identical))
        bits += [_differs(n, same[n], bool(trim)) for n in others if same[n]["status"] == "different"]
        if bits:
            lines.append("- Other tokenizer and processor files: " + "; ".join(bits) + ".")
    else:
        lines.append("- Other tokenizer and processor files: " + M.fill(
            "the tokenizer and video-processor files against the base model's (package.submission --base-dir on the "
            "final folder)"))
    issues = []
    if yaml_cfg.get("runner") == "vllm":
        issues.append(REPRO_ISSUE + ((_agreement_of_all([runtime, *(extra_runs or [])]) or "") if runtime else ""))
    issues += list((runtime or {}).get("known_issues", []))
    issues.append(moe_kernel_issue(moe))
    storage = moe_storage_issue(moe, bool(runtime and runtime.get("versions")))
    if storage:
        issues.append(storage)
    if moe["linear"]:
        ok = (f" {_vllm(runtime)} with default settings ran correctly in the dry run below."
              if runtime and runtime.get("versions") else "")
        issues.append(GDN_PREFILL_ISSUE.format(ok=ok))
    if image_issue:
        issues.append(image_issue)
    length = moe_length_issue(moe)
    if length:
        issues.append(length)
    if n_fp32 and not fp32_cast:
        issues.append(f"{n_fp32} small tensors (`linear_attn.A_log`, `linear_attn.norm.weight`) are stored in FP32; "
                      "everything else is BF16. vLLM keeps `A_log` in FP32 and casts the norm weights to the model "
                      "dtype.")
    lines += ["", "## Known issues and workarounds", ""] + [f"- {x}" for x in issues]
    lines += ["", "## Expected GPU memory and seconds per question", ""]
    if runtime and runtime.get("resources"):
        lines += resource_lines(runtime, list(extra_runs or []))
    else:
        lines.append("- " + M.fill(
            "package.dry_run of this folder in vLLM 0.32.0 on 1x H100 at vLLM's default gpu_memory_utilization "
            "(0.92) and at 0.90 (--dry-run-json, --extra-dry-run-json): weights in GiB, peak GPU memory, seconds per "
            "question batched and one request at a time"))
    lines += [f"- {x}" for x in (runtime or {}).get("resource_notes", [])]
    lines += ["", "## Dev-set examples with exact expected outputs", ""]
    if dev_examples:
        lines += dev_example_lines(dev_examples, yaml_cfg)
    else:
        lines += [M.fill("three dev-set examples with this model's exact expected outputs (Pass 1 and Pass 2), "
                         "generated on the final weights by eval/harness_replica/sanity/dev_examples.py only and given "
                         "to package.submission --dev-examples; never written by hand"), ""]
    return "\n".join(lines)


# -------------------------------------------------------------------------------------------- licence and model card
def base_licence_text(export: Path, base_dir: Path | None) -> tuple[bytes, str]:
    """The base model's licence text for LICENSE.base-model: the base snapshot's LICENSE with --base-dir, otherwise the
    export's (the exporter copied it from the base). Returns (bytes, where it came from)."""
    for d, where in ((base_dir, "base snapshot"), (export, "export")):
        if d is not None and (Path(d) / "LICENSE").is_file():
            return (Path(d) / "LICENSE").read_bytes(), where
    raise SystemExit("no LICENSE in --base-dir or the export: the base model's licence text must go with the model "
                     "(Apache-2.0 section 4)")


def tokenizer_id_count(repo: Path) -> int | None:
    """Distinct token ids of the folder's tokenizer (tokenizer.json vocab and added tokens, tokenizer_config.json
    added_tokens_decoder), as package.validate_submission counts them; None without tokenizer.json."""
    try:
        tj = json.loads((Path(repo) / "tokenizer.json").read_text())
    except (OSError, ValueError):
        return None
    ids = set(tj.get("model", {}).get("vocab", {}).values()) | {a["id"] for a in tj.get("added_tokens", [])}
    tc = Path(repo) / "tokenizer_config.json"
    if tc.is_file():
        ids |= {int(k) for k in (json.loads(tc.read_text()).get("added_tokens_decoder") or {})}
    return len(ids)


TRAINABLE_CHOICES = ("all", "mlp_gate_up", "mlp_gate_up_vision", "moe_nonrouted", "moe_heal")   # train/sft.sh TRAINABLE; run97.sh
_LAYER = re.compile(r"^model\.language_model\.layers\.([0-9]+)\.")


def trained_scope(repo: Path, base_dir: Path | None, trainable: str = "all") -> dict | None:
    """What README.md and MMBU_EVAL.md may say about which weights were fine-tuned. 'all' (the full-SFT recipe): None,
    and the texts say that the weights were fine-tuned. A recipe that trains only some weights
    (model_card.TRAINABLE_SCOPES): every tensor of the folder is compared with the base snapshot's tensor of the same name
    (dtype, shape and bytes; package.identity_check.compare_tensors), and the build stops unless every tensor that
    differs is one the recipe trains, at least one does, the folder holds no tensor that the base lacks, and the base
    tensors it lacks are only the MTP head's (mtp.*, stated as not included). A cast, rounded or row-trimmed frozen
    tensor (--cast-fp32, a reduced vocabulary) therefore stops the build. Returns the counts the texts state."""
    if trainable == "all":
        return None
    from package import model_card as M
    if trainable not in M.TRAINABLE_SCOPES:
        raise SystemExit(f"--trainable {trainable}: unknown recipe (one of {', '.join(TRAINABLE_CHOICES)})")
    if base_dir is None:
        raise SystemExit(f"--trainable {trainable}: the texts state that only these weights were fine-tuned, which is "
                         "checked tensor by tensor against the base snapshot: give --base-dir")
    from package.identity_check import compare_tensors
    from package.safetensors_io import iter_tensors, numel
    pattern = M.TRAINABLE_SCOPES[trainable]["pattern"]
    cmp = compare_tensors(Path(base_dir), Path(repo))      # "export" = the base snapshot, "repo" = this folder
    changed = sorted(d["name"] for d in cmp["different"])
    outside = [n for n in changed if not pattern.match(n)]
    lacking = [n for n in cmp["only_export"] if not n.startswith("mtp.")]
    problems = []
    if outside:
        problems.append(f"{len(outside)} tensor(s) that the recipe does not train differ from the base (dtype, shape or "
                        f"bytes), e.g. {outside[:3]}")
    if cmp["only_repo"]:
        problems.append(f"{len(cmp['only_repo'])} tensor(s) that the base does not have, e.g. {cmp['only_repo'][:3]}")
    if lacking:
        problems.append(f"{len(lacking)} base tensor(s) other than the MTP head's are missing, e.g. {lacking[:3]}")
    if not changed:
        problems.append("no tensor differs from the base")
    if problems:
        raise SystemExit(f"--trainable {trainable} against {base_dir}: " + "; ".join(problems))
    shapes = {n: sh for n, dt, sh, *_ in iter_tensors(sorted(Path(repo).glob("*.safetensors")))}
    scope = sorted(n for n in shapes if pattern.match(n))
    layers = {int(m.group(1)) for m in map(_LAYER.match, scope) if m}
    try:
        tc = json.loads((Path(repo) / "config.json").read_text())
        total = (tc.get("text_config") or tc).get("num_hidden_layers")
    except (OSError, ValueError):
        total = None
    return {"trainable": trainable, "base_dir": str(base_dir), "tensors": len(shapes), "scope_tensors": len(scope),
            "scope_params": sum(numel(shapes[n]) for n in scope), "scope_layers": len(layers),
            "layers_total": total if isinstance(total, int) and not isinstance(total, bool) else None,
            "changed": len(changed), "identical": cmp["identical"], "base_only": cmp["only_export"]}


# ------------------------------------------------------------------- mixture-of-experts models: stages, checks, context
# The Track-3 MoE route (docs/overhaul_addendum_moe_2026-12-20.md 2.2-2.5, approved 2026-12-20 09:35 CET). --trainable
# names the last training stage: moe_nonrouted (run 1 alone: every weight but the routed experts trained, as X_U) or
# moe_heal (X_P: run 1, then the expert pruning, then the heal of the kept experts' gate/up, the routers and the shared
# experts' gate/up, and the uniform average of the heals). README.md and MMBU_EVAL.md state each stage only after
# moe_trained_scope has checked it tensor by tensor, mapping the checkpoint's per-expert tensors to the base's fused
# ones (expert_blocks). The other MoE inputs (keep-set, selection report, number of heals averaged: 1, or the count of
# the soup's report, whose heals are checked too; the MoE kernel of the dry run, the template check) are the
# packaging's; what is missing reads a fill marker (model_card.fill).
MOE_TRAINABLE = ("moe_nonrouted", "moe_heal")
VOCAB_TENSORS = ("model.language_model.embed_tokens.weight", "lm_head.weight")
_EXPERT = re.compile(r"^model\.language_model\.layers\.(?P<l>\d+)\.mlp\.experts\.(?P<e>\d+)\."
                     r"(?P<proj>gate_proj|up_proj|down_proj)\.weight$")
_FUSED = re.compile(r"^model\.language_model\.layers\.(?P<l>\d+)\.mlp\.experts\.(?P<proj>gate_up_proj|down_proj)$")


class _Reader:
    """Byte ranges of safetensors files, one open handle per file."""

    def __init__(self):
        self.handles: dict = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for f in self.handles.values():
            f.close()

    def read(self, fp, start: int, end: int) -> bytes:
        f = self.handles.get(fp)
        if f is None:
            f = self.handles[fp] = open(fp, "rb")
        f.seek(start)
        b = f.read(end - start)
        if len(b) != end - start:
            raise OSError(f"short read in {fp} at {start}")
        return b


def expert_blocks(folder: Path) -> dict:
    """(layer, expert, projection) -> (dtype, shape, file, start, end) of every routed expert's gate, up and down
    projection in a folder's language model, in either layout: one tensor per expert (experts.<e>.gate_proj / up_proj /
    down_proj.weight, as ms-swift's save under transformers 5.16.1 writes them) or fused, as on the Hub
    (experts.gate_up_proj [E, 2I, H]: rows 0..I-1 of expert e are its gate projection and rows I..2I-1 its up
    projection, the order in which transformers' forward splits them and tools/moe/prune_experts.py joins them;
    experts.down_proj [E, H, I]). The MTP head's experts are left out."""
    from package.safetensors_io import DTYPE_BYTES, numel
    out = {}
    for name, dt, shape, fp, s, e in iter_tensors_of(folder):
        m = _EXPERT.match(name)
        if m:
            out[(int(m["l"]), int(m["e"]), m["proj"])] = (dt, list(shape), fp, s, e)
            continue
        m = _FUSED.match(name)
        if not m:
            continue
        layer, per = int(m["l"]), numel(shape[1:]) * DTYPE_BYTES[dt]
        for x in range(int(shape[0])):
            a = s + x * per
            if m["proj"] == "down_proj":
                out[(layer, x, "down_proj")] = (dt, list(shape[1:]), fp, a, a + per)
            else:
                half = [int(shape[1]) // 2, int(shape[2])]
                out[(layer, x, "gate_proj")] = (dt, half, fp, a, a + per // 2)
                out[(layer, x, "up_proj")] = (dt, half, fp, a + per // 2, a + per)
    return out


def iter_tensors_of(folder: Path):
    from package.safetensors_io import iter_tensors
    return iter_tensors(sorted(Path(folder).glob("*.safetensors")))


def routed_vs_base(folder: Path, base_dir: Path, keep: list[list[int]] | None = None) -> dict:
    """Every routed expert projection of `folder` against the base checkpoint's expert it comes from, by dtype, shape
    and bytes: expert j of layer l is the base's expert keep[l][j] (a pruned model numbers its kept experts 0..K-1 in
    the order of their base ids) or, without keep, the base's expert j. {"compared", "identical", "different":
    {projection: count}, "experts": experts compared, "problems"}."""
    ours, ref = expert_blocks(folder), expert_blocks(base_dir)
    problems, diff, same, experts = [], {}, 0, set()
    if not ours:
        problems.append(f"{folder} holds no routed-expert tensor")
    if keep is not None:
        layers = {lj[0] for lj in ours}
        if layers != set(range(len(keep))):
            problems.append(f"the keep-set has {len(keep)} layers; {folder} has routed experts in {len(layers)}")
        for li in sorted(layers & set(range(len(keep)))):
            got = {j for (lx, j, _) in ours if lx == li}
            if got != set(range(len(keep[li]))):
                problems.append(f"layer {li}: {len(got)} experts in {folder}, {len(keep[li])} kept in the keep-set")
    else:
        mine = {(li, j) for (li, j, _) in ours}
        theirs = {(li, j) for (li, j, _) in ref}
        if mine != theirs:
            problems.append(f"{folder} holds {len(mine)} routed experts, the base {len(theirs)} in the same layers or "
                            "not: without a keep-set every expert of the base is compared with the expert of the same "
                            "id (a pruned model is checked with its keep-set, --trainable moe_heal)")
    with _Reader() as r:
        for (li, j, proj), a in sorted(ours.items()):
            if keep is not None and not (li < len(keep) and j < len(keep[li])):
                continue                                                      # counted in the problems above
            src = keep[li][j] if keep is not None else j
            b = ref.get((li, src, proj))
            if b is None:
                problems.append(f"the base has no {proj} of expert {src} in layer {li}")
                continue
            if a[0] != b[0] or a[1] != b[1]:
                problems.append(f"layer {li} expert {j} {proj}: {a[0]} {a[1]}, the base's expert {src}: {b[0]} {b[1]}")
                continue
            experts.add((li, j))
            if r.read(*a[2:]) == r.read(*b[2:]):
                same += 1
            else:
                diff[proj] = diff.get(proj, 0) + 1
    return {"compared": same + sum(diff.values()), "identical": same, "different": diff, "experts": len(experts),
            "problems": problems[:20]}


def heal_vs_start(repo: Path, start: Path, remap: list[int] | None = None) -> dict:
    """The final weights of a healed model against the pruned model its heals started from, tensor by tensor (dtype,
    shape, bytes): a tensor that differs must be one the heal trains (model_card.MOE_SCOPES['moe_heal']). A soup of
    heals that all started from `start` passes too, since the average of equal values is that value. The input
    embedding and the output projection of a reduced vocabulary are compared on the rows the reduction kept (remap:
    train/trim_vocab's vocab_remap.json `keep`, the source row of every kept row). {"tensors", "scope", "changed",
    "identical", "rows": the row-compared tensors, "problems"}."""
    import numpy as np
    from package import model_card as M
    pattern = M.MOE_SCOPES["moe_heal"]["pattern"]
    a = {n: (dt, list(sh), fp, s, e) for n, dt, sh, fp, s, e in iter_tensors_of(repo)}
    b = {n: (dt, list(sh), fp, s, e) for n, dt, sh, fp, s, e in iter_tensors_of(start)}
    problems, outside = [], []
    missing, extra = sorted(set(b) - set(a)), sorted(set(a) - set(b))
    if missing:
        problems.append(f"{len(missing)} tensor(s) of the pruned model are missing, e.g. {missing[:3]}")
    if extra:
        problems.append(f"{len(extra)} tensor(s) that the pruned model does not have, e.g. {extra[:3]}")
    scope = changed = identical = 0
    rows = []
    with _Reader() as r:
        for n in sorted(set(a) & set(b)):
            x, y = a[n], b[n]
            in_scope = bool(pattern.match(n))
            scope += in_scope
            if x[0] != y[0]:
                problems.append(f"{n}: {x[0]}, the pruned model's {y[0]}")
                continue
            if x[1] == y[1]:
                same = r.read(*x[2:]) == r.read(*y[2:])
            elif (n in VOCAB_TENSORS and remap and x[1][1:] == y[1][1:] and x[1][0] == len(remap)
                  and max(remap) < y[1][0] and min(remap) >= 0):
                width = (x[4] - x[3]) // x[1][0]
                xa = np.frombuffer(r.read(*x[2:]), np.uint8).reshape(x[1][0], width)
                ya = np.frombuffer(r.read(*y[2:]), np.uint8).reshape(y[1][0], width)
                same = bool(np.array_equal(xa, ya[np.asarray(remap, dtype=np.int64)]))
                rows.append(n)
            else:
                problems.append(f"{n}: shape {x[1]}, the pruned model's {y[1]}")
                continue
            if same:
                identical += 1
            elif in_scope:
                changed += 1
            else:
                outside.append(n)
    if outside:
        problems.append(f"{len(outside)} tensor(s) that the heal does not train differ from the pruned model, e.g. "
                        f"{outside[:3]}")
    if not changed:
        problems.append("no tensor that the heal trains differs from the pruned model")
    return {"tensors": len(a), "scope": scope, "changed": changed, "identical": identical, "rows": rows,
            "problems": problems}


def cleared_snapshot(d: Path) -> bool:
    """A snapshot export (<run>/snapshot_exports/checkpoint-<step>) that is still there without any weight file."""
    return (SNAPSHOT_NAME.fullmatch(d.name) is not None and d.parent.name == "snapshot_exports"
            and (d / "config.json").is_file() and not any(d.glob("*.safetensors")))


def snapshot_record_problems(d: Path, averaged: dict, healed: dict) -> list[str]:
    """Why the record <d>_verify.json, which train/x2_avg.py wrote while the snapshot's weights existed, does not show that
    the averaged files (averaged: soup_report.json's sha256) were a heal of the pruned model; nothing if it does. It
    compared every tensor with the healed model the training started from: the tensors outside the heal's scope were
    byte-identical to it, and healed (heal_vs_start of that model, from its files) says that they are the pruned model's.
    Its counts must be exactly the heal's scope and the rest."""
    f = d.with_name(d.name + "_verify.json")
    try:
        ev = json.loads(f.read_text())
        sha = {k: x for k, x in ev["tensors"]["sha256"].items() if k.endswith(".safetensors")}
        x, n = ev["against_x"], ev["tensors"]["tensors"]
        same, changed, still = x["untrained_identical"], x["trained_changed"], x["trained_unchanged"]
        clean = ev["ok"] is True and ev["problems"] == [] and x["problems"] == [] and ev["tensors"]["problems"] == []
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        return [f"its weights are gone and {f.name} does not describe them: {e!r}"]
    bad = []
    if not clean:
        bad.append(f"its weights are gone and {f.name} is not ok")
    if not sha or sha != averaged:
        bad.append(f"its weights are gone and {f.name} is of other files than the averaged ones (soup_report.json)")
    if not changed or (n, same, still) != (healed["tensors"], healed["tensors"] - healed["scope"], []) \
            or changed != healed["scope"]:
        bad.append(f"its weights are gone and {f.name} does not count exactly the {healed['scope']} healed tensors as changed "
                   f"and the other {healed['tensors'] - healed['scope']} as identical to the healed model")
    return bad


def soup_checks(soup: dict, trainable: str, base_dir: Path, heal_start: Path | None) -> dict:
    """The runs that a soup of N >= 2 averaged (soup_info), checked before the texts state N: the soup folder's
    safetensors are the files package.soup wrote and every ingredient's are the files it averaged (sha256 against
    soup_report.json, as the MoE gate's soup_check), and each ingredient is a run of the recipe, tensor by tensor: for
    moe_heal a heal of the pruned model the heals started from (heal_vs_start: only tensors the heal trains differ from
    it, and some do), for moe_nonrouted a run 1 (routed_vs_base: its routed experts are the base's). The snapshots of a
    further training may have been cleared after the average: snapshot_record_problems. {"n", "report",
    "ingredients": the counts of each check, "problems"}."""
    problems, ings = [], []
    healed = None                                     # the live check of the first ingredient, which snapshots continue
    if weights_sha256(soup["dir"]) != soup["soup_sha256"]:
        problems.append(f"{soup['dir']}: its safetensors are not the files package.soup wrote (soup_report.json)")
    for i in soup["ingredients"]:
        d = i["export"]
        if healed and cleared_snapshot(d):
            bad = snapshot_record_problems(d, i["safetensors_sha256"], healed)
            ings.append({"export": str(d), "weights": "cleared after the average; checked by its verification record"})
            problems += [f"ingredient {d}: {p}" for p in bad]
            continue
        if weights_sha256(d) != i["safetensors_sha256"]:
            problems.append(f"ingredient {d}: its safetensors changed since the soup was made (soup_report.json)")
            continue
        if trainable == "moe_heal":
            r = heal_vs_start(d, heal_start)
            bad = r["problems"]
            if i is soup["ingredients"][0] and not bad:
                healed = r
            ings.append({"export": str(d), "scope": r["scope"], "changed": r["changed"], "identical": r["identical"]})
        else:
            r = routed_vs_base(d, base_dir)
            bad = r["problems"] + ([f"routed expert projections differ from the base: {r['different']}"]
                                   if r["different"] else [])
            ings.append({"export": str(d), "compared": r["compared"], "identical": r["identical"]})
        problems += [f"ingredient {d}: {p}" for p in bad]
    return {"n": soup["n"], "report": str(soup["report"]), "ingredients": ings, "problems": problems}


def moe_trained_scope(repo: Path, base_dir: Path | None, trainable: str, keep: list[list[int]] | None = None,
                      heal_start: Path | None = None, remap: list[int] | None = None, soup: dict | None = None) -> dict:
    """The tensor-by-tensor checks behind the MoE texts; the build stops on any problem.
    - moe_nonrouted (run 1 alone): every routed expert projection of the folder equals the base checkpoint's (the same
      expert ids; no expert was removed).
    - moe_heal (X_P): the pruned model the heals started from (heal_start) holds, in every layer, the base's experts
      keep[l] byte for byte (run 1 left the routed experts frozen and the pruning copied them: 'start'), and the final
      weights differ from it only in tensors the heal trains ('heal', heal_vs_start).
    - soup (soup_info, an average of N >= 2 runs): every ingredient is the file averaged and a run of the recipe
      ('soup', soup_checks).
    Returns {"recipe", "routed"} or {"recipe", "start", "heal"}, with "soup" for a soup, with the counts the texts
    state."""
    if trainable not in MOE_TRAINABLE:
        raise SystemExit(f"--trainable {trainable}: not a mixture-of-experts recipe ({', '.join(MOE_TRAINABLE)})")
    if base_dir is None:
        raise SystemExit(f"--trainable {trainable}: the texts' statements are checked against the base checkpoint: "
                         "give --base-dir")
    if trainable == "moe_nonrouted":
        routed = routed_vs_base(repo, base_dir)
        bad = list(routed["problems"])
        if routed["different"]:
            bad.append(f"routed expert projections differ from the base: {routed['different']}")
        out = {"recipe": trainable, "routed": routed}
    else:
        if keep is None or heal_start is None:
            raise SystemExit("--trainable moe_heal needs --moe-keep (the keep-set) and --moe-heal-start (the pruned "
                             "model the heals started from)")
        start = routed_vs_base(heal_start, base_dir, keep)
        bad = [f"pruned model: {p}" for p in start["problems"]]
        if start["different"]:
            bad.append(f"pruned model: kept-expert projections differ from the base's experts: {start['different']}")
        heal = heal_vs_start(repo, heal_start, remap)
        bad += heal["problems"]
        out = {"recipe": trainable, "start": start, "heal": heal}
    if soup is not None:
        out["soup"] = soup_checks(soup, trainable, base_dir, heal_start)
        bad += [f"soup: {p}" for p in out["soup"]["problems"]]
    if bad:
        raise SystemExit(f"--trainable {trainable}: " + "; ".join(bad))
    return out


def check_keep(doc: dict) -> dict:
    """tools/moe/prune_experts.py's keep_experts.json: {"k", "num_experts", "num_layers", "criterion", "n_cal",
    "keep": [layer][K increasing expert ids]}, checked for shape."""
    from package import model_card as M
    if not isinstance(doc, dict):
        raise SystemExit("--moe-keep: not a JSON object")
    keep, k, e = doc.get("keep"), doc.get("k"), doc.get("num_experts")
    ok = (isinstance(keep, list) and isinstance(k, int) and isinstance(e, int) and 0 < k <= e
          and len(keep) == doc.get("num_layers")
          and all(isinstance(row, list) and len(row) == k and row == sorted(set(row))
                  and all(isinstance(x, int) and 0 <= x < e for x in row) for row in keep))
    if not ok or doc.get("criterion") not in M.MOE_CRITERIA or not isinstance(doc.get("n_cal"), int):
        raise SystemExit("--moe-keep: not a keep-set of tools/moe/prune_experts.py (k, num_experts, num_layers, "
                         "criterion, n_cal, keep: per layer k increasing expert ids)")
    return doc


def select_info(doc: dict, keep: dict) -> dict:
    """What the card states from tools/moe/prune_experts.py's select_report.json: the candidate criteria, the
    selection rows and the guard; it must have chosen the keep-set's criterion for its k."""
    from package import model_card as M
    chosen = (doc.get("decision") or {}).get("chosen")
    cands = [c for c in M.MOE_CRITERIA if c in (doc.get("results") or {})]
    if chosen != keep["criterion"] or doc.get("k") != keep["k"] or not cands or not isinstance(doc.get("n_sel"), int):
        raise SystemExit(f"--moe-select-report: it chose {chosen!r} for k {doc.get('k')}, the keep-set is "
                         f"{keep['criterion']!r} for k {keep['k']} (or it lists no candidates or selection rows)")
    return {"candidates": cands, "n_sel": doc["n_sel"], "guard": doc.get("guard")}


def kernel_record(doc: dict) -> dict:
    """The MoE kernel of the dry run: {"backend", "candidates": [...], "vllm", "gpu", "experts_class" (optional)}
    (kernel_record_from_log, or written by hand from vLLM's log as --moe-kernel-json)."""
    want = ("backend", "candidates", "vllm", "gpu")
    if not (isinstance(doc, dict) and all(doc.get(x) for x in want) and isinstance(doc["candidates"], list)):
        raise SystemExit(f"--moe-kernel-json: expected {{{', '.join(want)}, experts_class}} (candidates a list)")
    return {x: doc.get(x) for x in want + ("experts_class",)}


# vLLM 0.32.0 logs, once per engine, 'Using <backend> Unquantized MoE backend out of potential backends: [...]'
# (fused_moe/oracle/unquantized.py) and 'Using <experts class> MoE backend' (tools/moe/prune_experts.py kernel_from_log
# reads the same lines for MS1; tools/moe/score_moe.sh keeps each dry run's log next to its dry_run.json).
KERNEL_LINE = re.compile(r"Using (?P<backend>[A-Za-z0-9_ ]+?) Unquantized MoE backend out of potential backends: "
                         r"\[(?P<cands>[^\]]*)\]")
KERNEL_CLASS = re.compile(r"Using (\w+) MoE backend\b")


def kernel_record_from_log(text: str, runtime: dict | None) -> dict:
    """The MoE kernel record of a dry run from its vLLM log, with the GPU and the vLLM version from the same dry run's
    record (--dry-run-json): exactly one backend must have been chosen."""
    found = {(b, c) for b, c in KERNEL_LINE.findall(text)}
    if len(found) != 1:
        raise SystemExit(f"--moe-kernel-log: {len(found)} different 'Using ... Unquantized MoE backend' lines, expected 1")
    backend, cands = found.pop()
    classes = [c for c in KERNEL_CLASS.findall(text) if c != "Unquantized"]
    return kernel_record({"backend": backend, "candidates": [x.strip().strip("'\"") for x in cands.split(",")
                                                             if x.strip()],
                          "experts_class": classes[-1] if classes else None,
                          "vllm": ((runtime or {}).get("versions") or {}).get("vllm"), "gpu": (runtime or {}).get("gpu")})


def template_check_record(doc: dict, repo: Path) -> dict:
    """tools/moe/template_check.py's report for the shipped template: the folder's chat_template.jinja must be the
    template it checked (sha256), and with enable_thinking false and not passed every prompt, full conversation and
    token sequence must have matched the training render."""
    sha = hashlib.sha256((Path(repo) / "chat_template.jinja").read_bytes()).hexdigest()
    n = doc.get("n")
    if (doc.get("templates_sha") or {}).get("b_qwen36_shipped") != sha:
        raise SystemExit("--moe-template-check: its shipped template is not this folder's chat_template.jinja")
    for mode in ("false", "unset"):
        r = (doc.get("results") or {}).get(f"b_qwen36_shipped|enable_thinking={mode}") or {}
        if not (isinstance(n, int) and n > 0 and all(r.get(x) == n for x in ("prompt_ok", "full_ok", "token_full_ok",
                                                                             "token_prompt_ok"))):
            raise SystemExit(f"--moe-template-check: with enable_thinking {mode}, not every row matched the training "
                             "render")
    return {"n": n, "strata": len(doc.get("strata_sampled") or {})}


def moe_context(repo: Path, cfg: dict, c: dict, base: str, base_dir: Path, trainable: str, *, keep: dict | None = None,
                select: dict | None = None, heal_start: Path | None = None, soup_n: int | None = None,
                kernel: dict | None = None, template_check: dict | None = None, checks: dict | None = None,
                planned: str | None = None, continued: dict | None = None, length: dict | None = None,
                low: dict | None = None, look: dict | None = None) -> dict:
    """What README.md and MMBU_EVAL.md state about a mixture-of-experts model (model_card.moe_card_head,
    _render_md_moe): the expert geometry (config.json, the census c), the base's expert count and run 1's trainable
    count (the base snapshot, MTP head excluded), the pruning (keep: check_keep; select: select_info), the heal's
    trainable count (the tensors model_card.MOE_SCOPES['moe_heal'] matches) and the pruned model's total, the number of
    runs averaged (soup_n), the MoE kernel of the dry run, the template check, the tensor checks (moe_trained_scope) and,
    for a draft, `planned` (a fill marker saying that the counts are planned). continued: continued_training of an
    average of the healed model and the snapshots of its further training (None: any other model), with length, its
    gate record's truncated replies (length_record). low: package.fewer_experts.lineage of a model that sends each token to
    fewer experts than the base (X3, U), with look, its one dev look (fewer_experts.look_info). Without low the number must be
    the base's, since the texts say so."""
    from package import model_card as M
    from package.param_count import census
    from package.safetensors_io import numel
    tc = cfg.get("text_config") or cfg
    bcfg = json.loads((Path(base_dir) / "config.json").read_text())
    btc = bcfg.get("text_config") or bcfg
    lt = tc.get("layer_types") or []
    m = c["moe"]
    layers = tc.get("num_hidden_layers")
    shared_layers, shared_params, per_expert, heal = set(), 0, False, 0
    for n, dt, shape, *_ in iter_tensors_of(repo):
        if n.startswith("mtp."):
            continue
        if ".mlp.shared_expert." in n or ".mlp.shared_expert_gate." in n:
            shared_params += numel(shape)
            shared_layers.add(n.split(".mlp.", 1)[0])
        per_expert = per_expert or bool(_EXPERT.match(n))
        if M.MOE_SCOPES["moe_heal"]["pattern"].match(n):
            heal += numel(shape)
    if len(shared_layers) != m["layers"] or not tc.get("shared_expert_intermediate_size"):
        raise SystemExit(f"{repo}: the texts describe one shared expert per MoE layer; {len(shared_layers)} of "
                         f"{m['layers']} layers have one")
    base_total = base_routed = 0
    for n, dt, shape, *_ in iter_tensors_of(base_dir):
        if n.startswith("mtp."):
            continue
        base_total += numel(shape)
        if ".mlp.experts." in n:
            base_routed += numel(shape)
    vc = cfg.get("vision_config") or {}
    fam = re.search(r"Qwen\d+(?:\.\d+)?", base)
    ctx = {"recipe": trainable, "family": fam.group(0) if fam else "base",
           "architecture": (cfg.get("architectures") or ["?"])[0], "model_type": cfg.get("model_type"),
           "experts": m["num_experts"], "base_experts": btc.get("num_experts"), "top_k": m["top_k"],
           "layers": layers, "linear": lt.count("linear_attention"), "full": lt.count("full_attention"),
           "hidden": tc.get("hidden_size"), "expert_width": tc.get("moe_intermediate_size"), "shared": 1,
           "shared_width": tc.get("shared_expert_intermediate_size"),
           "vision": {"depth": vc.get("depth"), "hidden": vc.get("hidden_size"), "patch": vc.get("patch_size"),
                      "merge": vc.get("spatial_merge_size")},
           "layout": "per_expert" if per_expert else "fused", "tied": bool(c.get("tie_word_embeddings")),
           "routed": m["routed"], "routed_active": m["routed"] - m["routed_inactive"], "router": m["router"],
           "shared_params": shared_params,
           "stage1": {"trainable": base_total - base_routed, "base_total": base_total},
           "prune": None, "heal": None, "soup_n": soup_n, "checks": checks, "planned": planned, "kernel": kernel,
           "template_check": template_check, "continued": continued, "length": length, "base_top_k": btc.get("num_experts_per_tok"),
           "low": low, "look": look}
    if (low["k"], low["from_k"]) != (ctx["top_k"], ctx["base_top_k"]) if low else ctx["top_k"] != ctx["base_top_k"]:
        raise SystemExit(f"{repo}: {ctx['top_k']} experts per token, the base has {ctx['base_top_k']}: " + (
            f"--moe-start-verify describes a change from {low['from_k']} to {low['k']}" if low else
            "a model with another number needs --moe-start-verify and --moe-k-chosen, which say how it came about"))
    if not isinstance(ctx["base_experts"], int) or ctx["experts"] > ctx["base_experts"]:
        raise SystemExit(f"{base_dir}: the base declares {ctx['base_experts']!r} routed experts, the model "
                         f"{ctx['experts']}")
    if trainable == "moe_heal":
        if keep is None:
            raise SystemExit("--trainable moe_heal needs --moe-keep")
        if (keep["k"], keep["num_experts"], keep["num_layers"]) != (ctx["experts"], ctx["base_experts"], layers):
            raise SystemExit(f"--moe-keep keeps {keep['k']} of {keep['num_experts']} experts in {keep['num_layers']} "
                             f"layers; the model has {ctx['experts']} of the base's {ctx['base_experts']} in {layers}")
        ctx["prune"] = {"k": keep["k"], "criterion": keep["criterion"], "n_cal": keep["n_cal"],
                        **(select or {"candidates": None, "n_sel": None, "guard": None})}
        ctx["heal"] = {"trainable": heal, "start_total": census(heal_start)["total"] if heal_start else None}
    elif M.moe_pruned(ctx):
        raise SystemExit(f"--trainable moe_nonrouted, but the model keeps {ctx['experts']} of the base's "
                         f"{ctx['base_experts']} routed experts: a pruned model is described with --trainable moe_heal")
    return ctx


MOE_INPUTS = ("keep", "select", "heal_start", "soup_n", "soup_report", "kernel", "template_check", "gate_record",
              "length_note", "start_verify", "k_chosen", "calib_log", "look_record")


def weights_source(export: Path) -> Path | None:
    """The folder the export's weights come from: the folder its vocabulary trim started from (trim_report.json's
    source), or the export itself when it has no trim_report.json; None when the trim records no source."""
    trim = Path(export) / "trim_report.json"
    if not trim.is_file():
        return Path(export)
    src = json.loads(trim.read_text()).get("source")
    return Path(src) if isinstance(src, str) and src else None


def soup_info(path: Path, export: Path) -> dict:
    """package.soup's soup_report.json (--moe-soup-report) of the soup this package comes from: it lies in the export
    folder itself (an untrimmed soup) or in the folder the export's vocabulary trim started from (trim_report.json's
    source), and records a verified uniform average of 2 or more different exports, each by absolute path with the
    sha256 of its safetensors files. N, the number of runs averaged, is its ingredient count; check_moe_inputs checks
    the ingredients' export records and soup_checks their files and weights."""
    path = Path(path)
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        raise SystemExit(f"--moe-soup-report {path}: {e}") from None
    ings = doc.get("ingredients") if isinstance(doc, dict) else None

    def shas(x) -> bool:
        return isinstance(x, dict) and bool(x) and all(isinstance(v, str) for v in x.values())

    if not (isinstance(ings, list) and len(ings) >= 2 and doc.get("kind") == "uniform weight average"
            and shas(doc.get("soup_safetensors_sha256"))
            and all(isinstance(i, dict) and isinstance(i.get("export"), str) and Path(i["export"]).is_absolute()
                    and shas(i.get("safetensors_sha256")) for i in ings)):
        raise SystemExit(f"--moe-soup-report {path}: not a soup_report.json of package.soup (kind 'uniform weight "
                         "average'; 2 or more ingredients, each an absolute export path with the sha256 of its "
                         "safetensors files)")
    if doc.get("verify_ok") is not True:
        raise SystemExit(f"--moe-soup-report {path}: package.export.verify did not pass on the soup (verify_ok)")
    if len({json.dumps(i["safetensors_sha256"], sort_keys=True) for i in ings}) != len(ings):
        raise SystemExit(f"--moe-soup-report {path}: two ingredients hold the same weights (one run counted twice)")
    soup_dir, src = path.resolve().parent, weights_source(export)
    if src is None or src.resolve() != soup_dir:
        raise SystemExit(f"--moe-soup-report {path}: this package's weights come from {src} (the export {export}, or "
                         f"the folder its vocabulary trim started from: trim_report.json's source), not from the soup "
                         f"folder {soup_dir}")
    return {"report": path, "dir": soup_dir, "n": len(ings), "soup_sha256": dict(doc["soup_safetensors_sha256"]),
            "ingredients": [{"export": Path(i["export"]), "safetensors_sha256": dict(i["safetensors_sha256"])}
                            for i in ings]}


SNAPSHOT_NAME = re.compile(r"checkpoint-([1-9][0-9]*)")
CONTINUED_ARGS = ("model", "dataset", "learning_rate", "lr_scheduler_type", "warmup_ratio", "seed", "data_seed",
                  "num_train_epochs", "global_world_size", "freeze_parameters_ratio", "trainable_parameters_regex")


def continued_training(soup: dict, heal_start: Path) -> dict | None:
    """Which kind of average a moe_heal soup (soup_info) is, read from the ingredients of its soup_report.json and the
    runs' own records, never from an option:
    - None: an average of separate healing runs. Refused if a run's args.json (<run>/v*/args.json, next to
      <run>/export) names another start than the pruned model: the texts say that the runs differ only in seed and data
      order.
    - the facts of a further training (X2, docs/overhaul_addendum_larger_2026-12-22.md section 9), when ingredients are
      snapshots (<run>/snapshot_exports/checkpoint-<step>, train/x2_avg.py): one healed model first, then every
      snapshot of one run that started from it. Checked, and refused otherwise: each export is the verified export of
      its snapshot; one recipe for all of them; the healed model is one healing run, trained on the same data file; the
      parameters trained are the heal's; one epoch, completed, at a constant rate after the warm-up; the snapshots are
      all saves of the run at one interval, none left out; no distillation teacher.
    {"n", "every", "steps", "gpus", "learning_rate", "warmup_ratio", "seed", "data_seed", "resumed_from", "data", "run",
    "healed"}."""
    from package import model_card as M
    exports = [i["export"] for i in soup["ingredients"]]
    steps = [int(m.group(1)) if (m := SNAPSHOT_NAME.fullmatch(e.name)) else None for e in exports]

    def refuse(why: str):
        raise SystemExit(f"--moe-soup-report {soup['report']}: {why}")

    def load(p: Path) -> dict:
        try:
            doc = json.loads(p.read_text())
        except (OSError, ValueError) as e:
            refuse(f"the record {p} is needed to describe this average: {e}")
        return doc if isinstance(doc, dict) else refuse(f"{p} is no JSON object")

    def same_path(a, b) -> bool:
        return isinstance(a, str) and Path(a).resolve() == Path(b).resolve()

    if not any(steps):
        for e in exports:
            for f in sorted(e.parent.glob("v*/args.json")) if e.name == "export" else []:
                if not same_path(load(f).get("model"), heal_start):
                    refuse(f"ingredient {e} is no healing run of {heal_start}: {f} names another start model, and it is "
                           "no snapshot (<run>/snapshot_exports/checkpoint-<step>) either")
        return None
    healed, snaps, at = exports[0], exports[1:], steps[1:]
    parents = {s.parent for s in snaps}
    if (steps[0] is not None or not all(at) or len(at) < 2 or len(parents) != 1
            or snaps[0].parent.name != "snapshot_exports"):
        refuse("an average with snapshots must be one healed model, first, and 2 or more snapshots of one run "
               f"(<run>/snapshot_exports/checkpoint-<step>), not {[str(e) for e in exports]}")
    run = snaps[0].parent.parent
    problems, records, sources, resumed = [], [], set(), set()
    state: dict = {}
    for i, e, n in sorted(zip(soup["ingredients"][1:], snaps, at), key=lambda x: x[2]):
        s = run / "snapshots" / e.name
        ev, origin = load(e.with_name(e.name + "_verify.json")), load(s / "SNAPSHOT.json")
        sha = {k: v for k, v in ((ev.get("tensors") or {}).get("sha256") or {}).items() if k.endswith(".safetensors")}
        if ev.get("ok") is not True or not same_path(ev.get("checkpoint"), s) or sha != i["safetensors_sha256"]:
            problems.append(f"{e} is not the verified export of {s} that was averaged")
        args, state = load(s / "args.json"), load(s / "trainer_state.json")
        if (origin.get("step"), state.get("global_step")) != (n, n):
            problems.append(f"{s} holds step {state.get('global_step')} (SNAPSHOT.json: {origin.get('step')})")
        records.append({k: args.get(k) for k in CONTINUED_ARGS})
        sources.add(str(Path(str(origin.get("source"))).parent))
        if args.get("resume_from_checkpoint"):
            resumed.add(str(args["resume_from_checkpoint"]))
        teacher = sorted(k for k, v in args.items() if v and ("teacher" in k or k == "rlhf_type"))
        if teacher:
            problems.append(f"{s}/args.json names a distillation teacher or another loss: {teacher}")
    a = records[-1]
    if any(r != a for r in records):
        problems.append("the snapshots' args.json differ in the recipe")
    if not same_path(a["model"], healed):
        problems.append(f"the run started from {a['model']}, not from the healed model {healed}")
    if (healed / "soup_report.json").exists():
        problems.append(f"{healed} is an average itself, not one healing run")
    own = sorted(healed.parent.glob("v*/args.json"))
    if not own:
        problems.append(f"no args.json of the healed model's own training under {healed.parent}/v*")
    for f in own:
        x = load(f)
        if not same_path(x.get("model"), heal_start):
            problems.append(f"{f}: the healed model's training did not start from the pruned model {heal_start}")
        if not x.get("dataset") or x["dataset"] != a["dataset"]:
            problems.append(f"the run trained on {a['dataset']}, the healed model on {x.get('dataset')}")
    if a["freeze_parameters_ratio"] != 1 or a["trainable_parameters_regex"] != M.MOE_SCOPES["moe_heal"]["train_regex"]:
        problems.append("the run did not train exactly the heal's parameters")
    at, last = sorted(at), max(at)
    if at != [at[0] * k for k in range(1, len(at) + 1)] or state.get("save_steps") != at[0]:
        problems.append(f"the snapshots {at} are not every save of the run (one every {state.get('save_steps')} steps)")
    if a["num_train_epochs"] != 1 or state.get("max_steps") != last:
        problems.append(f"not one completed epoch: {a['num_train_epochs']} epochs, {state.get('max_steps')} steps "
                        f"planned, last snapshot at step {last}")
    numbers = all(isinstance(a[k], (int, float)) and not isinstance(a[k], bool)
                  for k in ("learning_rate", "warmup_ratio", "seed", "data_seed", "global_world_size"))
    if not numbers or a["lr_scheduler_type"] != "constant_with_warmup":
        problems.append("no constant learning rate after a warm-up with its seeds and GPU count in args.json")
    else:
        logged = [h for h in state.get("log_history") or []
                  if "learning_rate" in h and h["step"] >= last * a["warmup_ratio"] + 1]
        if not logged or any(abs(h["learning_rate"] / a["learning_rate"] - 1) > 1e-6 for h in logged):
            problems.append(f"the logged learning rate is not constant at {a['learning_rate']} after the warm-up")
    back = sorted(int(m.group(1)) if (m := SNAPSHOT_NAME.fullmatch(Path(r).name)) else -1 for r in resumed)
    if -1 in back or len(back) != len(sources) - 1:
        problems.append(f"snapshots from {len(sources)} attempt(s), resumed from {sorted(resumed)}: not one training with "
                        "its resumes")
    if problems:
        refuse("; ".join(problems))
    return {"n": len(at), "every": at[0], "steps": last, "gpus": a["global_world_size"],
            "learning_rate": a["learning_rate"], "warmup_ratio": a["warmup_ratio"], "seed": a["seed"],
            "data_seed": a["data_seed"], "resumed_from": back, "data": list(a["dataset"]), "run": str(run),
            "healed": str(healed)}


def length_record(doc: dict, note: str | None, soup: dict) -> dict:
    """The replies that reached the token limit on our own validation sets, from the model's own gate record
    (tools/x2/x2_gate.py's prelook.json: bars.FORMAT.truncated over every own-set reply; run.safetensors names the
    scored weights, which must be the average's). The record of the dev look (final.json) is refused. note: the sentence
    that MMBU_EVAL.md states, needed exactly when the count is not 0 (the record only counts the replies)."""
    if doc.get("phase") != "prelook":
        raise SystemExit(f"--moe-gate-record: phase {doc.get('phase')!r}; only the gate's own-set record (prelook.json)")
    if (doc.get("run") or {}).get("safetensors") != soup["soup_sha256"]:
        raise SystemExit("--moe-gate-record: its scored weights (run.safetensors) are not this average's")
    n = ((doc.get("bars") or {}).get("FORMAT") or {}).get("truncated")
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        raise SystemExit("--moe-gate-record: no count of truncated replies (bars.FORMAT.truncated)")
    note = (note or "").strip() or None
    if n and not note:
        raise SystemExit(f"--moe-gate-record counts {n} truncated repl{'y' if n == 1 else 'ies'}: describe it with "
                         "--moe-length-note (of how many replies, which pass, what repeated, whether it still parsed)")
    if note and not n:
        raise SystemExit("--moe-length-note, but --moe-gate-record counts no truncated reply")
    return {"truncated": n, "note": note}


def check_continued_data(continued: dict | None, meta) -> None:
    """TRAINING_DATA.md of a further training says that it used the listed examples: the --training-meta it is made from
    must be the metadata of the run's own data files (<name>.jsonl -> <name>.meta.jsonl)."""
    if continued is None or not meta:
        return
    want = sorted(str(Path(d).with_suffix(".meta.jsonl").resolve()) for d in continued["data"])
    if sorted(str(Path(m).resolve()) for m in meta) != want:
        raise SystemExit(f"--training-meta {[str(m) for m in meta]} is not the metadata of the data that the further "
                         f"training used ({want})")


def check_soup_starts(soup: dict, start: Path) -> None:
    """Every ingredient of an average must be an export of a run whose recipe starts at `start` (its export_base.json)."""
    from package.export import BASE_DTYPES, base_id
    for i in soup["ingredients"]:
        rec = i["export"] / BASE_DTYPES
        named = json.loads(rec.read_text()).get("base") if rec.is_file() else None
        if named != base_id(start):
            raise SystemExit(f"--moe-soup-report: ingredient {i['export']} is not an export of a run that started "
                             f"from {start} (its export_base.json names {named!r}, package.export's name for that "
                             f"start is {base_id(start)!r})")


def check_low_inputs(moe_in: dict, out: dict, export: Path) -> dict:
    """The inputs of a model with fewer experts per token than its base (package.fewer_experts): {"low": lineage, "length":
    the known issue on cut-off replies from its own gate record, "look": look_info}."""
    from package import fewer_experts as F
    if moe_in.get("k_chosen") is None or out["heal_start"] is None:
        raise SystemExit("--moe-start-verify needs --moe-k-chosen (how the number was chosen) and --trainable moe_heal with "
                         "--moe-heal-start")
    if any(moe_in.get(k) is not None for k in ("soup_n", "soup_report", "length_note")):
        raise SystemExit("--moe-start-verify: the averages and the replies at the token limit are read from the runs' records; "
                         "--moe-soup-n, --moe-soup-report and --moe-length-note do not go with it")
    low = F.lineage(moe_in["start_verify"], moe_in["k_chosen"], moe_in.get("calib_log"), export, out["heal_start"])
    gate, length = moe_in.get("gate_record"), None
    if gate is not None:
        if gate.get("phase") != "prelook" or (gate.get("run") or {}).get("safetensors") != low["weights"] \
                or gate.get("candidate") != ("X3" if low["again"] else "U"):
            raise SystemExit("--moe-gate-record: not the own-set record (prelook.json) of these weights "
                             f"(phase {gate.get('phase')!r}, candidate {gate.get('candidate')!r})")
        try:
            note = F.cut_replies(gate, YAML_DEFAULTS["max_new_tokens"])
        except (KeyError, TypeError, AttributeError) as e:
            raise SystemExit(f"--moe-gate-record: no counts of the replies that were cut off (bars.FORMAT): {e!r}") from None
        length = {"truncated": gate["bars"]["FORMAT"]["cut_off"]["total"], "note": note}
    look = F.look_info(moe_in["look_record"], gate) if moe_in.get("look_record") is not None else None
    return {"low": low, "length": length, "look": look}


def check_moe_inputs(is_moe: bool, trainable: str, base_dir: Path | None, moe_in: dict, src: Path, *,
                     export: Path) -> dict:
    """Before anything is written: the inputs of a mixture-of-experts package (build's moe), checked and normalized
    ({"keep": check_keep, "select": select_info, "heal_start", "soup_n", "soup": soup_info, "kernel": kernel_record,
    "template_check": template_check_record, "continued": continued_training, "length": length_record}). A dense
    folder takes no MoE input and no MoE recipe; an MoE folder needs
    one (moe_nonrouted or moe_heal), the base snapshot, and for moe_heal the keep-set and the pruned model the heals
    started from. N, the number of runs averaged, is 1 (soup_n; refused when the weights come from a soup folder, one
    with a soup_report.json) or the ingredient count of the soup's report (soup_report: soup_info, whose count soup_n
    must equal if given): 2 or more is never taken from soup_n alone, and every ingredient must be an export of a run
    that started where the recipe's runs start (its export_base.json, which package.export writes: the pruned model for
    moe_heal, the base for moe_nonrouted; soup_checks then checks its weights). src: the folder whose
    chat_template.jinja the package ships (the export, or the folder itself with --text-only); export: the export the
    package is built from (weights_source)."""
    unknown = sorted(set(moe_in) - set(MOE_INPUTS))
    if unknown:
        raise SystemExit(f"unknown MoE inputs {unknown} (one of {', '.join(MOE_INPUTS)})")
    given = sorted(k for k in MOE_INPUTS if moe_in.get(k) is not None)
    if not is_moe:
        if trainable in MOE_TRAINABLE or given:
            raise SystemExit(f"{src} holds a dense model: --trainable {trainable} and the MoE inputs {given} describe "
                             "a mixture-of-experts model")
        return {}
    if trainable not in MOE_TRAINABLE:
        raise SystemExit("a mixture-of-experts folder needs --trainable moe_nonrouted (run 1 alone) or moe_heal (run 1, "
                         "expert pruning, heal): README.md and MMBU_EVAL.md state which weights each stage trained, "
                         "checked tensor by tensor against the base checkpoint (and the pruned model the heals started "
                         "from), and count active parameters first")
    if base_dir is None:
        raise SystemExit(f"--trainable {trainable} needs --base-dir: the stages are checked against the base checkpoint")
    if trainable == "moe_heal" and (moe_in.get("keep") is None or moe_in.get("heal_start") is None):
        raise SystemExit("--trainable moe_heal needs --moe-keep (keep_experts.json) and --moe-heal-start (the pruned "
                         "model the heals started from)")
    if trainable == "moe_nonrouted" and any(moe_in.get(k) is not None for k in ("keep", "select", "heal_start")):
        raise SystemExit("--moe-keep, --moe-select-report and --moe-heal-start describe a pruned model: --trainable "
                         "moe_heal")
    n = moe_in.get("soup_n")
    if n is not None and not (isinstance(n, int) and not isinstance(n, bool) and n >= 1):
        raise SystemExit(f"--moe-soup-n must be a whole number of runs >= 1, not {n!r}")
    soup = soup_info(moe_in["soup_report"], export) if moe_in.get("soup_report") is not None else None
    if soup is not None:
        if n is not None and n != soup["n"]:
            raise SystemExit(f"--moe-soup-n {n}, but the soup of --moe-soup-report {soup['report']} averaged "
                             f"{soup['n']} runs")
        n = soup["n"]
    elif n is not None and n >= 2:
        raise SystemExit(f"--moe-soup-n {n}: an average of {n} runs is stated only from the soup's soup_report.json "
                         "(--moe-soup-report), whose ingredients give N and are checked as runs of the recipe")
    elif n == 1:
        w = weights_source(export)
        if w is not None and (w / "soup_report.json").is_file():
            raise SystemExit(f"--moe-soup-n 1, but this package's weights come from the soup {w} (its "
                             "soup_report.json): give --moe-soup-report")
    out = {"soup_n": n, "soup": soup,
           "heal_start": Path(moe_in["heal_start"]) if moe_in.get("heal_start") is not None else None}
    if out["heal_start"] is not None and not any(out["heal_start"].glob("*.safetensors")):
        raise SystemExit(f"--moe-heal-start {out['heal_start']}: no safetensors there")
    if soup is not None:
        check_soup_starts(soup, out["heal_start"] if trainable == "moe_heal" else Path(base_dir))
    out["continued"] = continued_training(soup, out["heal_start"]) if soup and trainable == "moe_heal" else None
    out["length"] = out["low"] = out["look"] = None
    if moe_in.get("start_verify") is not None:
        out.update(check_low_inputs(moe_in, out, export))
    elif any(moe_in.get(k) is not None for k in ("k_chosen", "calib_log", "look_record")):
        raise SystemExit("--moe-k-chosen, --moe-calib-log and --moe-look-record go with --moe-start-verify")
    elif moe_in.get("gate_record") is not None or moe_in.get("length_note") is not None:
        if out["continued"] is None or moe_in.get("gate_record") is None:
            raise SystemExit("--moe-gate-record (and with it --moe-length-note) is for an average of a healed model and "
                             "the snapshots of its further training; another package takes --known-issue")
        out["length"] = length_record(moe_in["gate_record"], moe_in.get("length_note"), soup)
    out["keep"] = check_keep(moe_in["keep"]) if moe_in.get("keep") is not None else None
    out["select"] = select_info(moe_in["select"], out["keep"]) if moe_in.get("select") is not None else None
    out["kernel"] = kernel_record(moe_in["kernel"]) if moe_in.get("kernel") is not None else None
    out["template_check"] = (template_check_record(moe_in["template_check"], src)
                             if moe_in.get("template_check") is not None else None)
    return out


def write_licences(out: Path, base_licence: bytes) -> None:
    """LICENSE (the CC BY-NC-SA 4.0 legal code) and LICENSE.base-model (the base model's licence text)."""
    from package import model_card as M
    (out / "LICENSE").write_bytes(M.legal_code())
    (out / M.BASE_LICENSE_NAME).write_bytes(base_licence)


def write_card_files(out: Path, *, base: str, track: int, team_name: str, params: dict, tied: bool,
                     trim: dict | None, base_licence: bytes, card: dict | None,
                     trained: dict | None = None, moe: dict | None = None, further: dict | None = None) -> dict | None:
    """README.md (model card) and, with training metadata (card["meta"]: .meta.jsonl files), TRAINING_DATA.md; without
    it a TRAINING_DATA.md left from an earlier build is removed. trained: trained_scope (None: all weights trained).
    moe: moe_context of a mixture-of-experts model (None: dense). further: package.further_training's context, whose card also
    gets the wording for readers outside the team. Returns the data disclosure (None without metadata)."""
    from package import model_card as M
    card = card or {}
    disc = None
    if card.get("meta"):
        disc = M.disclosure(M.dataset_rows([Path(p) for p in card["meta"]]),
                            Path(card.get("inventory") or M.DEFAULT_INVENTORY),
                            Path(card.get("ledger") or M.DEFAULT_LEDGER), card.get("registry"), card.get("shards"))
        disc["rows_per_task"] = dict(M.task_rows([Path(p) for p in card["meta"]]))   # the card states the metadata rows
        if (moe and moe.get("low")) or further:
            disc = M.reader_texts(disc)
        if further:
            disc["former_tests"] = further["former_tests"]
        if card.get("reader_fixes") is not None:
            disc = M.reader_fixes(disc, card["reader_fixes"])
            if further:
                from package import further_training as F
                further = F.reader_fixes(further, card["reader_fixes"])
        if card.get("word_licence") is not None:
            disc["word_licence"] = M.word_decision(card["word_licence"])
        (out / M.DATA_LIST_NAME).write_text(M.render_dataset_list(disc, f"the MMBU Challenge Track {track} model",
                                                                  M.moe_data_note(moe) if moe else None, further))
    elif (out / M.DATA_LIST_NAME).exists():
        (out / M.DATA_LIST_NAME).unlink()
    (out / M.CARD_NAME).write_text(M.render_card(
        base=base, track=track, team_name=team_name, params=params, tied=tied, trim=trim, disc=disc,
        teacher=card.get("teacher"), generators=list(card.get("generators") or []),
        base_license=base_licence.decode("utf-8", errors="replace"), tokenizer_ids=tokenizer_id_count(out),
        trained=trained, moe=moe, further=further))
    return disc


def licence_line(out: Path, base_licence_identical: bool | None) -> str:
    """MMBU_EVAL.md bullet for the files the harness does not read (licences, model card, data list)."""
    from package import model_card as M
    names = [f"`{M.CARD_NAME}` (model card)"]
    if (out / M.DATA_LIST_NAME).exists():
        names.append(f"`{M.DATA_LIST_NAME}` (training data list)")
    same = ", byte-identical to the base repository's `LICENSE`" if base_licence_identical else ""
    return ("- Files the harness does not read: " + ", ".join(names) + ", `LICENSE` (this model's licence, CC BY-NC-SA "
            f"4.0) and `{M.BASE_LICENSE_NAME}` (the base model's Apache-2.0 licence text{same}).")


# ----------------------------------------------------------------------------------------------------------- build
TEXT_FILES = ("README.md", "TRAINING_DATA.md", "MMBU_EVAL.md")


def check_text_only_target(out: Path, ycfg: dict, base_licence: bytes, cast_fp32: bool, n_fp32: int) -> None:
    """--text-only rewrites the generated texts of an existing submission folder and nothing else, so the folder must
    be one whose settings and licence files are exactly what a full build with the same arguments writes."""
    from package import model_card as M
    if not (out / "mmbu_eval.yaml").is_file() or not sorted(out.glob("*.safetensors")):
        raise SystemExit(f"--text-only: {out} is not a submission folder (no mmbu_eval.yaml or weights)")
    have = (out / "mmbu_eval.yaml").read_text()
    if have != render_yaml(ycfg):
        import yaml
        try:
            old = yaml.safe_load(have)
        except yaml.YAMLError:
            old = None
        old = old if isinstance(old, dict) else {}
        diff = "; ".join(f"{k} {old.get(k)!r} there, {ycfg.get(k)!r} here" for k in YAML_DEFAULTS
                         if old.get(k) != ycfg.get(k)) or "same values, other text"
        raise SystemExit(f"--text-only: {out}/mmbu_eval.yaml differs from the yaml these arguments give ({diff}): the "
                         "texts would describe other settings. Pass the team name, --track and --enable-thinking it was "
                         "built with; a folder built under other defaults (e.g. max_model_len 16384 before 2026-12-10) "
                         "needs a full rebuild (--force)")
    if not (out / "LICENSE").is_file() or (out / "LICENSE").read_bytes() != M.legal_code():
        raise SystemExit(f"--text-only: {out}/LICENSE is not the CC BY-NC-SA 4.0 legal code")
    if not (out / M.BASE_LICENSE_NAME).is_file() or (out / M.BASE_LICENSE_NAME).read_bytes() != base_licence:
        raise SystemExit(f"--text-only: {out}/{M.BASE_LICENSE_NAME} differs from the base model's licence text")
    if cast_fp32 and n_fp32:
        raise SystemExit(f"--text-only --cast-fp32: {out} still holds {n_fp32} FP32 tensors")


def build(export: Path, out: Path, base: str, team_name: str = TEAM_PLACEHOLDER, overrides: dict | None = None,
          runtime: dict | None = None, cast_fp32: bool = False, force: bool = False,
          base_dir: Path | None = None, known_issues: list[str] | None = None,
          resource_notes: list[str] | None = None, runner_notes: list[str] | None = None,
          extra_runs: list[dict] | None = None, card: dict | None = None, text_only: bool = False,
          trainable: str = "all", dev_examples: dict | None = None, moe: dict | None = None, further: dict | None = None) -> dict:
    """extra_runs: further package.dry_run results of this folder (e.g. a lower gpu_memory_utilization), each listed
    under 'Expected GPU memory and seconds per question' with its own numbers. card: model card inputs, {"meta": [the
    training JSONL's .meta.jsonl files], "teacher": distillation teacher, "generators": [synthetic text sources],
    "inventory": training_data_inventory.csv, "ledger": license_ledger.csv, "registry": registry entries by id or the
    registry directory, "shards": the shard build directory the training JSONL was assembled from, or its manifests by
    dataset id (needed when a trained dataset has an evaluation-overlap exclusion list; model_card.disclosure)}
    (package/model_card.py). text_only: regenerate only README.md, TRAINING_DATA.md and
    MMBU_EVAL.md of the existing submission folder `out` (weights, configuration, tokenizer, yaml and licence files are
    left untouched and must match what these arguments would write; see check_text_only_target). trainable: the weights
    the training recipe trained (train/sft.sh TRAINABLE; TRAINABLE_CHOICES); a recipe other than 'all' is stated in
    README.md and MMBU_EVAL.md after trained_scope has checked the folder against base_dir (required). dev_examples: the
    document eval/harness_replica/sanity/dev_examples.py wrote for this package; it fills MMBU_EVAL.md's dev-set examples
    after check_dev_examples, which runs before anything is written (its weights' sha256 against the folder's with
    text_only, else against the export's, which the build copies byte for byte; refused with cast_fp32 unless
    text_only, since the cast weights exist only after the build). runtime and extra_runs must have been run under
    this package's yaml settings (check_runs, before anything is written). moe: the inputs of a mixture-of-experts
    package (check_moe_inputs, before anything is written): {"keep": keep_experts.json, "select": select_report.json,
    "heal_start": the pruned model the heals started from, "soup_n": the number of runs averaged (1, or the count of
    soup_report), "soup_report": the path of package.soup's soup_report.json for an average of 2 or more runs
    (soup_info), "kernel": the dry run's MoE kernel (kernel_record), "template_check": tools/moe/template_check.py's
    report, "gate_record" and "length_note": length_record, only for an average with the snapshots of a further training
    (continued_training decides that from the soup's report)}; an MoE folder also needs trainable moe_nonrouted or
    moe_heal and base_dir, and its texts state each stage
    after moe_trained_scope. further: for a dense model that was trained further from an earlier one of ours (package.further_training):
    {"facts": the packaging's facts on its training data, "records": folder with copies of the runs' records or None, "choice": the record of
    the comparison on our own validation sets or None, "look": the record of its dev look or None}; its card also says what the run for the
    dev_examples asked. An export with such records (average_report.json, MIX.txt) is refused without it."""
    from package.param_count import census
    from package.safetensors_io import iter_tensors
    from package.validate_submission import validate

    export, out = Path(export), Path(out)
    src = out if text_only else export                     # before anything is written; a folder without weights
    is_moe = any(src.glob("*.safetensors")) and bool(census(src).get("moe"))   # is left to the checks below
    moe_in = check_moe_inputs(is_moe, trainable, base_dir, dict(moe or {}), src, export=export)
    low = moe_in.get("low")
    check_continued_data({"data": low["again"]["data"] if low["again"] else low["continued"]["data"]} if low else
                         moe_in.get("continued"), (card or {}).get("meta"))
    if trainable not in TRAINABLE_CHOICES:
        raise SystemExit(f"trainable must be one of {', '.join(TRAINABLE_CHOICES)}, not {trainable!r}")
    if trainable != "all" and base_dir is None:      # before anything is written
        raise SystemExit(f"--trainable {trainable} needs --base-dir: the texts' statement that only these weights were "
                         "fine-tuned is checked tensor by tensor against the base snapshot")
    from package import further_training as F
    if further is None and not is_moe and any((export / n).is_file() for n in (F.REPORT, F.MIX)):
        raise SystemExit(f"{export} holds {F.REPORT} or {F.MIX}: its texts must say how it was trained further (--further-facts)")
    if further is not None and (is_moe or cast_fp32 or trainable == "all"):
        raise SystemExit("--further-facts is for a dense model with --trainable (not all) and without --cast-fp32")
    further_ctx = F.context(export, base, base_dir, trainable, (card or {}).get("meta"), {**further, "dev_examples": dev_examples}) if further is not None else None
    ycfg = dict(YAML_DEFAULTS, team_name=team_name, **(overrides or {}))
    check_runs([("--dry-run-json", runtime)] + [(f"--extra-dry-run-json #{i}", r) for i, r in
                                                enumerate(extra_runs or [], 1)], ycfg)   # before anything is written
    base_licence, _ = base_licence_text(export, base_dir)
    cast_names: list[str] = []
    if text_only:
        n_fp32 = sum(1 for n, dt, *_ in iter_tensors(sorted(out.glob("*.safetensors"))) if dt == "F32")
        check_text_only_target(out, ycfg, base_licence, cast_fp32, n_fp32)
        if dev_examples is not None:
            check_dev_examples(dev_examples, weights_sha256(out), ycfg)
    else:
        if dev_examples is not None:                 # before anything is written
            if cast_fp32:
                raise SystemExit("--dev-examples with --cast-fp32: the cast weights exist only after the build; give "
                                 "the dev examples generated on the built folder to its --text-only rewrite")
            check_dev_examples(dev_examples, weights_sha256(export), ycfg)
        if out.exists() and any(out.iterdir()):
            if not force or not (out / "mmbu_eval.yaml").exists():
                raise SystemExit(f"{out} is not empty (use --force to rebuild a previous submission folder)")
            shutil.rmtree(out)
        out.mkdir(parents=True)
        weights = sorted(export.glob("*.safetensors"))
        if not weights:
            raise SystemExit(f"no safetensors in {export}")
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
        (out / "mmbu_eval.yaml").write_text(render_yaml(ycfg))
        write_licences(out, base_licence)
        n_fp32 = sum(1 for n, dt, *_ in iter_tensors(sorted(out.glob("*.safetensors"))) if dt == "F32")
    cfg = json.loads((out / "config.json").read_text())
    c = census(out)
    trim = json.loads((export / "trim_report.json").read_text()) if (export / "trim_report.json").exists() else None
    same = compare_with_base(out, base_dir)
    moe_ctx = checks = None
    if is_moe:
        remap = (json.loads((export / "vocab_remap.json").read_text()).get("keep")
                 if (export / "vocab_remap.json").is_file() else None)
        keep_doc = moe_in.get("keep")
        if low:
            from package import fewer_experts
            checks = fewer_experts.checks(out, base_dir, keep_doc["keep"], moe_in["heal_start"], remap, low)
        else:
            checks = moe_trained_scope(out, base_dir, trainable, keep=(keep_doc or {}).get("keep"),
                                       heal_start=moe_in.get("heal_start"), remap=remap, soup=moe_in.get("soup"))
        moe_ctx = moe_context(out, cfg, c, base, base_dir, trainable, keep=keep_doc, select=moe_in.get("select"),
                              heal_start=moe_in.get("heal_start"), soup_n=moe_in.get("soup_n"),
                              kernel=moe_in.get("kernel"), template_check=moe_in.get("template_check"),
                              checks=checks, continued=moe_in.get("continued"), length=moe_in.get("length"), low=low,
                              look=moe_in.get("look"))
        trained = None
    else:
        trained = trained_scope(out, base_dir, trainable)
        if further_ctx:
            further_ctx["checks"] = F.checks(out, trained, further_ctx)
    write_card_files(out, base=base, track=ycfg["track"], team_name=team_name, params=c,
                     tied=bool(c["tie_word_embeddings"]), trim=trim, base_licence=base_licence, card=card,
                     trained=trained, moe=moe_ctx, further=further_ctx)
    base_lic = Path(base_dir) / "LICENSE" if base_dir is not None else None
    lic_same = base_lic.read_bytes() == base_licence if base_lic is not None and base_lic.is_file() else None
    if known_issues:
        runtime = dict(runtime or {}, known_issues=list((runtime or {}).get("known_issues", [])) + list(known_issues))
    if resource_notes:
        runtime = dict(runtime or {}, resource_notes=list(resource_notes))
    if runner_notes:
        runtime = dict(runtime or {}, runner_notes=list(runner_notes))
    (out / "MMBU_EVAL.md").write_text(render_md(
        cfg, ycfg, c, base, trim, runtime, cast_fp32, n_fp32, same, cfg_dev=config_deviations(out, base_dir),
        extra_runs=extra_runs, image_issue=image_limit_issue(image_limit(out, ycfg), runtime), repo=out,
        licence=licence_line(out, lic_same), trained=trained, dev_examples=dev_examples, moe=moe_ctx, further=further_ctx))
    report = validate(out)
    report["cast_fp32_tensors"] = len(cast_names)
    report["trained"] = trained
    if further_ctx:
        report["further"] = {k: further_ctx[k] for k in ("nodes", "checks", "records", "trial")} | {"look": bool(further_ctx["look"]), "choice": (further_ctx["choice"] or {}).get("case"), "dev_step": further_ctx["dev_step"]}
    if is_moe:
        report["moe"] = {"recipe": trainable, "soup_n": moe_in.get("soup_n"),
                         "checks": {k: {x: y for x, y in v.items() if x != "problems"} if isinstance(v, dict) else v
                                    for k, v in checks.items()}}
        if moe_in.get("continued"):
            report["moe"].update(continued=moe_in["continued"], length=moe_in["length"])
        if low:
            report["moe"].update({k: low[k] for k in ("k", "from_k", "form", "n_cal", "compared", "first", "continued", "again", "growth")},
                                 candidate="X3" if low["again"] else "U", length=moe_in["length"], look=moe_in["look"])
    report["dev_examples"] = None if dev_examples is None else {
        "examples": len(dev_examples["examples"]), "dev_snapshot": dev_examples["dev_snapshot"]["commit"],
        "weights_sha256": "equal to the package's"}
    if text_only:
        report["text_only"] = [n for n in TEXT_FILES if (out / n).exists()]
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
    ap.add_argument("--extra-dry-run-json", type=Path, action="append", default=[],
                    help="another package.dry_run output of this folder, e.g. at a lower --gpu-mem (repeatable)")
    ap.add_argument("--cast-fp32", action="store_true", help="cast the FP32 linear-attention tensors to BF16")
    ap.add_argument("--force", action="store_true", help="replace a previous submission folder at --out")
    ap.add_argument("--text-only", action="store_true",
                    help="rewrite only README.md, TRAINING_DATA.md and MMBU_EVAL.md of the existing folder --out "
                         "(weights, configuration, tokenizer, yaml and licence files untouched; they must match)")
    ap.add_argument("--known-issue", action="append", default=[], help="extra MMBU_EVAL.md known issue (repeatable)")
    ap.add_argument("--resource-note", action="append", default=[], help="extra measured resource fact (repeatable)")
    ap.add_argument("--runner-note", action="append", default=[],
                    help="extra line under 'Runner and versions tested', e.g. a second vLLM version (repeatable)")
    ap.add_argument("--base-dir", type=Path, default=None,
                    help="local snapshot of the base model, to state which processor/template files are identical")
    ap.add_argument("--training-meta", type=Path, action="append", default=[],
                    help="the training JSONL's .meta.jsonl (dataset_id per row): the model card's data disclosure")
    ap.add_argument("--kd-teacher", default=None, help="distillation teacher, as the model card should name it")
    ap.add_argument("--text-generator", action="append", default=[],
                    help="synthetic training text source and its use, for the model card (repeatable)")
    ap.add_argument("--inventory", type=Path, default=None, help="training_data_inventory.csv (default: docs/)")
    ap.add_argument("--ledger", type=Path, default=None, help="license_ledger.csv (default: docs/)")
    ap.add_argument("--registry", type=Path, default=None,
                    help="registry directory of the dataset YAMLs (default: data_engine/registry/datasets)")
    ap.add_argument("--shards", type=Path, default=None,
                    help="the shard build the training JSONL was assembled from (e.g. <work>/v9/shards): the data list "
                         "states per dataset whether that build applied its evaluation-overlap exclusion list, as the "
                         "training-data inventory does; needed when a trained dataset has one")
    ap.add_argument("--reader-fixes", type=Path, default=None,
                    help="corrections of names, split phrases and attributions for the readers of TRAINING_DATA.md, and sections for its end "
                         "(model_card.reader_fixes); the ledger, the inventory and the registry keep their texts")
    ap.add_argument("--word-licence", type=Path, default=None,
                    help="the user's recorded decision to name WORD (word_organs) in the card's item on ShareAlike and copyleft licences: "
                         "{\"approved\": true, \"at\": time, \"words\": the user's words}")
    ap.add_argument("--trainable", choices=TRAINABLE_CHOICES, default="all",
                    help="the weights the training recipe trained (train/sft.sh TRAINABLE). mlp_gate_up: README.md and "
                         "MMBU_EVAL.md state that only the language model's MLP gate and up projections were "
                         "fine-tuned, after a tensor-by-tensor check against --base-dir (required) that no other tensor "
                         "differs from the base. mlp_gate_up_vision: these and the vision encoder with its projector (with "
                         "--further-facts). A mixture-of-experts folder needs moe_nonrouted (run 1 alone: the "
                         "routed experts checked equal to the base's) or moe_heal (run 1, expert pruning, heal: with "
                         "--moe-keep and --moe-heal-start)")
    ap.add_argument("--moe-keep", type=Path, default=None,
                    help="MoE moe_heal: tools/moe/prune_experts.py's keep_experts.json (the kept experts per layer)")
    ap.add_argument("--moe-select-report", type=Path, default=None,
                    help="MoE moe_heal: tools/moe/prune_experts.py's select_report.json (how the criterion was chosen)")
    ap.add_argument("--moe-heal-start", type=Path, default=None,
                    help="MoE moe_heal: the pruned model the heals started from (the final weights are checked "
                         "against it, its experts against --base-dir)")
    ap.add_argument("--moe-soup-n", type=int, default=None,
                    help="MoE: the number of runs averaged into the weights: 1 (one run); 2 or more only with "
                         "--moe-soup-report, whose ingredient count it must equal (and gives N when this is omitted)")
    ap.add_argument("--moe-soup-report", type=Path, default=None,
                    help="MoE, an average of 2 or more runs: package.soup's soup_report.json of the soup this package "
                         "comes from (in the export folder, or in the folder the export's vocabulary trim started "
                         "from: trim_report.json's source). N is its ingredient count; every ingredient is checked to "
                         "be the files averaged and a run of the recipe (moe_heal: a heal of --moe-heal-start)")
    ap.add_argument("--moe-kernel-log", type=Path, default=None,
                    help="MoE: the vLLM log of the --dry-run-json run (tools/moe/score_moe.sh keeps it as dry_run.log): "
                         "the MoE kernel vLLM chose, stated in MMBU_EVAL.md's known issues")
    ap.add_argument("--moe-kernel-json", type=Path, default=None,
                    help="MoE: the dry run's MoE kernel as a record, {backend, candidates, vllm, gpu, experts_class} "
                         "(instead of --moe-kernel-log)")
    ap.add_argument("--moe-template-check", type=Path, default=None,
                    help="MoE: tools/moe/template_check.py's report on this folder's chat template")
    ap.add_argument("--moe-gate-record", type=Path, default=None,
                    help="MoE, an average with the snapshots of a further training (X2): the model's own gate record "
                         "before the dev look (eval_x2/gate/X2/prelook.json, never final.json), for the known issue on "
                         "replies that reached the token limit")
    ap.add_argument("--moe-length-note", default=None,
                    help="MoE, with --moe-gate-record: the known issue's sentence, needed when the record counts such "
                         "replies and refused when it counts none")
    ap.add_argument("--moe-start-verify", type=Path, default=None,
                    help="MoE with fewer experts per token than the base (X3, U): the record of the start folder that "
                         "train/x3_start.py made (x3_start_k4_verify.json); the runs and averages are read from their records")
    ap.add_argument("--moe-k-chosen", type=Path, default=None,
                    help="MoE, with --moe-start-verify: K_CHOSEN, with the rule's rule_output.txt next to it")
    ap.add_argument("--moe-calib-log", type=Path, default=None,
                    help="MoE, with --moe-start-verify: the log of the calibration of the factors (its number of training rows)")
    ap.add_argument("--moe-look-record", type=Path, default=None,
                    help="MoE, with --moe-start-verify and --moe-gate-record: look.json, that the one dev look passed (no dev number)")
    ap.add_argument("--further-facts", type=Path, default=None,
                    help="a dense model trained further from an earlier one of ours: the facts on the data of its trainings (facts.py of its "
                         "packaging); how it was trained is read from the export's average_report.json or MIX.txt and the runs' records")
    ap.add_argument("--further-records", type=Path, default=None,
                    help="with --further-facts: folder with copies of those records at their full paths, made when the model was chosen")
    ap.add_argument("--further-choice", type=Path, default=None,
                    help="with --further-facts: the record of the comparison on our own validation sets that decided which of the new models goes on")
    ap.add_argument("--further-look", type=Path, default=None,
                    help="with --further-facts and --further-choice: the record that the model passed its dev look (no dev number)")
    ap.add_argument("--dev-examples", type=Path, default=None,
                    help="the JSON eval/harness_replica/sanity/dev_examples.py wrote for this package: fills "
                         "MMBU_EVAL.md's three dev-set examples (refused when its weights' sha256 or generation "
                         "settings differ from this package's)")
    a = ap.parse_args(argv)
    if a.text_only and a.force:
        ap.error("--text-only keeps the folder; --force rebuilds it: pass one of them")
    if a.trainable != "all" and a.base_dir is None:
        ap.error(f"--trainable {a.trainable} needs --base-dir (the statement is checked against the base snapshot)")
    dev = None
    if a.dev_examples is not None:
        if a.dev_examples.resolve().is_relative_to(a.out.resolve()):
            ap.error("--dev-examples lies inside --out, whose files are published: keep it in the package's work dir")
        try:
            dev = json.loads(a.dev_examples.read_text())
        except (OSError, ValueError) as e:
            ap.error(f"--dev-examples {a.dev_examples}: {e}")
    runtime = json.loads(a.dry_run_json.read_text()) if a.dry_run_json else None
    card = {"meta": a.training_meta, "teacher": a.kd_teacher, "generators": a.text_generator,
            "inventory": a.inventory, "ledger": a.ledger, "registry": a.registry, "shards": a.shards,
            "word_licence": json.loads(a.word_licence.read_text()) if a.word_licence else None,
            "reader_fixes": json.loads(a.reader_fixes.read_text()) if a.reader_fixes else None}
    moe = {k: (json.loads(p.read_text()) if p is not None else None)
           for k, p in (("keep", a.moe_keep), ("select", a.moe_select_report), ("kernel", a.moe_kernel_json),
                        ("template_check", a.moe_template_check))}
    if a.moe_gate_record is not None:
        if a.moe_gate_record.name != "prelook.json":     # before it is read: final.json holds dev numbers
            ap.error("--moe-gate-record takes the gate's prelook.json only")
        raw = a.moe_gate_record.read_bytes()
        moe["gate_record"] = json.loads(raw) | ({"_sha256": hashlib.sha256(raw).hexdigest()} if a.moe_start_verify else {})
    if a.moe_look_record is not None:
        moe["look_record"] = json.loads(a.moe_look_record.read_text())
    moe.update(start_verify=a.moe_start_verify, k_chosen=a.moe_k_chosen, calib_log=a.moe_calib_log)
    moe["length_note"] = a.moe_length_note
    moe.update(heal_start=a.moe_heal_start, soup_n=a.moe_soup_n, soup_report=a.moe_soup_report)
    if a.moe_kernel_log is not None:
        if a.moe_kernel_json is not None or runtime is None:
            ap.error("--moe-kernel-log needs the --dry-run-json of the same run, and replaces --moe-kernel-json")
        moe["kernel"] = kernel_record_from_log(a.moe_kernel_log.read_text(errors="replace"), runtime)
    if a.further_facts is None and (a.further_records or a.further_choice or a.further_look):
        ap.error("--further-records, --further-choice and --further-look need --further-facts")
    further = None if a.further_facts is None else {
        "facts": json.loads(a.further_facts.read_text()), "records": a.further_records,
        "choice": json.loads(a.further_choice.read_text()) if a.further_choice else None, "look": json.loads(a.further_look.read_text()) if a.further_look else None}
    r = build(a.export, a.out, a.base, a.team_name, {"track": a.track, "enable_thinking": a.enable_thinking == "true"},
              runtime, a.cast_fp32, a.force, a.base_dir, a.known_issue, a.resource_note, a.runner_note,
              [json.loads(p.read_text()) for p in a.extra_dry_run_json], card, a.text_only, a.trainable, dev,
              {k: v for k, v in moe.items() if v is not None} or None, further)
    print(json.dumps(r, indent=2, default=str))
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
