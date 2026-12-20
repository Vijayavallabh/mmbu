"""Export a trained (or base) Qwen3.5 / Qwen3.6 checkpoint into a submission-ready HF repo directory (feat-008, WS5;
Qwen3.6-35B-A3B MoE: docs/overhaul_addendum_moe_2026-12-20.md section 2.5).

What it does (see MMBU_PLAN.md WS5 and docs/compliance.md section 8):
- Weights: byte-exact copy, MTP heads dropped; tied models store the embedding once (no lm_head); untied
  models (e.g. Qwen3.5-9B, Qwen3.6-35B-A3B) must keep lm_head.
- The FP32-required tensors (linear_attn.A_log, linear_attn.norm.weight) keep the dtype of the BASE model the run
  started from. The base is --base (a local model directory), else the checkpoint's args.json model_dir (ms-swift),
  else unknown, which keeps the Qwen3.5 rule (F32).
  - Qwen3.5 bases store them in F32. DeepSpeed bf16 checkpoints store them in BF16, so their FP32 masters come from
    fp32_overrides.safetensors (package.fp32_from_zero), and export refuses a DeepSpeed checkpoint without it.
  - Qwen/Qwen3.6-35B-A3B stores them in BF16 (its whole checkpoint is BF16), and the trainer's forward used its BF16
    copies (ms-swift keeps them in FP32 only when the checkpoint does), so the trainer's BF16 values are shipped.
    Entries of an fp32_overrides.safetensors for such tensors (written by package.fp32_from_zero before it became
    dtype-aware, e.g. MoE run 1) are not applied: the report counts them and checks that each rounds (bfloat16,
    nearest even) to the value shipped. export_base.json then records the base's dtypes, so that verify checks against
    them here, on soups (package.soup copies it) and on trimmed copies (train/trim_vocab.py copies it). It is written
    only when some FP32-required tensor of the base is not F32, so Qwen3.5 exports are unchanged.
- Tokenizer/processor/template files: copied verbatim from the Qwen instruct sibling (a repo id, or the absolute path of
  a local snapshot; never written by a transformers 5.x save_pretrained, which emits a TokenizersBackend class that
  breaks transformers-4.x stacks); for Qwen3.6-35B-A3B the sibling is the base itself (its tokenizer_config.json
  differs from Qwen3.5's). eos_token is <|im_end|> (instruct files); padding_side is set to "left". The chat template
  is the sibling's own template with only its enable_thinking default set to non-thinking (non_thinking_default;
  docs/compliance.md section 8), written to chat_template.jinja and, where the sibling embeds one, to
  tokenizer_config.json. For the Qwen3.5 siblings (0.8B, 2B, 4B, 9B) this is byte-identical to Qwen/Qwen3.5-2B's
  template, which every earlier export shipped (tests/test_export_moe.py). For Qwen3.6-35B-A3B (sha256 c742fd6e...)
  tools/moe/template_check.py rendered 200 stratified v9.4 training rows (all 19 container x thinking-branch x system
  strata, one image each) on 2026-12-20: with enable_thinking false or not passed, every inference prompt and every
  full conversation equals ms-swift's qwen3_5 training render byte for byte, and the base processor's token ids equal
  the training ids; Qwen3.6's unmodified template differs only when enable_thinking is not passed (it opens a think
  block), and the Qwen3.5 template, although it renders these rows identically, is not the base's
  (/home/prachh/work/mmbu/eval_moe/packaging/template_check_v94_200.json).
- generation_config.json: only bos/eos/pad (eos [<|im_end|>, <|endoftext|>]); no sampling fields.
- Verifies: no MTP, tie/lm_head consistency, FP32-required tensors in the base's dtype, the census of a mixture-of-
  experts model (package.param_count: expert counts consistent with config.json), and with --track 3 the Track-3
  limits: dense total < 4.0e9; MoE active <= 4e9 and total <= 12e9, an MoE over the 12B total cap (the unpruned X_U)
  only with --moe-over-12b-answers citing the organizers' written answers to Q1, Q2 and Q3 (package.param_count
  .check_answers_citation; MoE addendum U2). Scoring exports of X_U are made without --track.

  uv run python -m package.export --checkpoint <dir> --out <dir> --sibling Qwen/Qwen3.5-2B [--track 3] [--base <dir>]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

from data_engine.guard import assert_allowed_hf_repo, assert_not_quarantined
from package.param_count import census, track3_moe_check
from package.safetensors_io import iter_tensors, read_header, write_filtered, write_sharded

SIBLING_FILES = ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja",
                 "preprocessor_config.json", "video_preprocessor_config.json", "LICENSE"]
NON_THINKING_TEMPLATE_REPO = "Qwen/Qwen3.5-2B"   # the template every Qwen3.5 export shipped (= non_thinking_default of
                                                 # each Qwen3.5 instruct template; tests/test_export_moe.py)
TRACK3_LIMIT = 4_000_000_000
FP32_SUFFIXES = ("linear_attn.A_log", "linear_attn.norm.weight")
OVERRIDES = "fp32_overrides.safetensors"          # written by package.fp32_from_zero (DeepSpeed FP32 masters)
BASE_DTYPES = "export_base.json"                  # the base's dtypes of FP32_SUFFIXES tensors when not all F32
_STAGED_OVERRIDES = ".fp32_overrides.applied.safetensors"
_THINK_BLOCK = re.compile(
    r"(\{%-?\s*if\s+enable_thinking\s+is\s+defined\s+and\s+enable_thinking\s+is\s+)(true|false)(\s*-?%\})"
    r"(.*?)(\{%-?\s*else\s*-?%\})(.*?)(\{%-?\s*endif\s*-?%\})", re.DOTALL)
_HF_CACHE_SNAPSHOT = re.compile(r"models--(?P<org>[^/]+?)--(?P<name>[^/]+)/snapshots/(?P<rev>[0-9a-f]{40})/?$")


def _snapshot(repo: str, files: list[str]) -> Path:
    """The sibling's files: an absolute local directory as is, else the HF snapshot of the repo (HF_HUB_OFFLINE=1
    reads the local cache only)."""
    p = Path(repo)
    if p.is_absolute() and p.is_dir():
        assert_not_quarantined(p)
        return p
    from huggingface_hub import snapshot_download

    assert_allowed_hf_repo(repo, purpose="train")
    return Path(snapshot_download(repo, allow_patterns=files))


def _tie_flag(cfg: dict) -> bool:
    top = cfg.get("tie_word_embeddings")
    text = cfg.get("text_config", {}).get("tie_word_embeddings")
    vals = {v for v in (top, text) if v is not None}
    if len(vals) > 1:
        raise ValueError(f"inconsistent tie_word_embeddings: top={top} text_config={text}")
    return bool(vals.pop()) if vals else False


def non_thinking_default(template: str) -> str:
    """The chat template with its enable_thinking default set to non-thinking and nothing else changed
    (docs/compliance.md section 8). Every block `{%- if enable_thinking is defined and enable_thinking is false %}A
    {%- else %}B{%- endif %}` (B, the thinking prefix, when enable_thinking is not passed) becomes `{%- if
    enable_thinking is defined and enable_thinking is true %}B{%- else %}A{%- endif %}`: the same text for true and for
    false, A when it is not passed. A block already in the `is true` form renders its false branch when the flag is not
    passed and is kept. Qwen/Qwen3.5-2B's template is exactly this transform of Qwen/Qwen3.5-9B's. A template without
    such a block is refused."""
    found = []

    def flip(m):
        found.append(m.group(2))
        if m.group(2) == "true":
            return m.group(0)
        return m.group(1) + "true" + m.group(3) + m.group(6) + m.group(5) + m.group(4) + m.group(7)
    out = _THINK_BLOCK.sub(flip, template)
    if not found:
        raise ValueError("the chat template has no `if enable_thinking is defined and enable_thinking is ...` block")
    from package.submission import template_relation, thinking_default
    if thinking_default(out) != "non-thinking" or template_relation(out, template) not in ("identical",
                                                                                           "thinking_default_only"):
        raise ValueError("could not set the template's enable_thinking default without changing anything else")
    return out


def _sibling_template(sib: Path) -> str:
    if (sib / "chat_template.jinja").is_file():
        return (sib / "chat_template.jinja").read_text()
    t = json.loads((sib / "tokenizer_config.json").read_text()).get("chat_template")
    if not isinstance(t, str):
        raise ValueError(f"sibling {sib} has no chat template")
    return t


def _suffix(name: str) -> str:
    return next(s for s in FP32_SUFFIXES if name.endswith(s))


def fp32_suffix_dtypes(model_dir: Path) -> dict[str, str]:
    """{suffix: dtype} of the FP32-required tensors of a model directory, from its safetensors headers (MTP tensors left
    out; fp32_overrides.safetensors ignored). A suffix stored in several dtypes is refused."""
    files = sorted(p for p in Path(model_dir).glob("*.safetensors") if p.name != OVERRIDES)
    if not files:
        raise FileNotFoundError(f"no safetensors in {model_dir}")
    seen: dict[str, set] = {}
    for n, dt, *_ in iter_tensors(files):
        if n.endswith(FP32_SUFFIXES) and not n.startswith("mtp."):
            seen.setdefault(_suffix(n), set()).add(dt)
    mixed = {s: sorted(d) for s, d in seen.items() if len(d) > 1}
    if mixed:
        raise ValueError(f"{model_dir} stores FP32-required tensors in mixed dtypes: {mixed}")
    return {s: d.pop() for s, d in seen.items()}


def _base_dir(checkpoint: Path, base: str | Path | None) -> Path | None:
    """The base model directory: --base (a local directory), else ms-swift's args.json model_dir, else None."""
    if base is not None:
        p = Path(base)
        if not (p.is_absolute() and p.is_dir()):
            raise ValueError(f"--base must be the absolute path of the base model's local directory, not {base!r}")
        return p
    args = checkpoint / "args.json"
    if args.is_file():
        md = json.loads(args.read_text()).get("model_dir")
        if md and Path(md).is_dir():
            return Path(md)
    return None


def base_id(base_dir: Path | None) -> str | None:
    """A stable name for the base: <org>/<name>@<revision> for an HF cache snapshot, else the resolved path."""
    if base_dir is None:
        return None
    m = _HF_CACHE_SNAPSHOT.search(str(base_dir))
    return f"{m.group('org')}/{m.group('name')}@{m.group('rev')}" if m else str(Path(base_dir).resolve())


def recorded_dtypes(out: Path) -> dict[str, str]:
    """What verify expects for each FP32_SUFFIXES tensor: export_base.json's dtypes, else F32 (the Qwen3.5 rule)."""
    want = dict.fromkeys(FP32_SUFFIXES, "F32")
    p = Path(out) / BASE_DTYPES
    if p.is_file():
        want.update(json.loads(p.read_text())["fp32_suffix_dtypes"])
    return want


def _f32_to_bf16(raw: bytes) -> bytes:
    """IEEE float32 bytes -> bfloat16 bytes, round to nearest even (no NaNs among these tensors)."""
    import numpy as np
    u = np.frombuffer(raw, dtype="<u4").astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2").tobytes()


def _tensor_bytes(files: list[Path], names: set[str]) -> dict[str, tuple[str, bytes]]:
    out = {}
    for n, dt, _, fp, s, e in iter_tensors(files):
        if n in names:
            with open(fp, "rb") as f:
                f.seek(s)
                out[n] = (dt, f.read(e - s))
    return out


def export(checkpoint: Path, out: Path, sibling: str, track: int | None = None, base: str | Path | None = None,
           moe_answers: str | None = None) -> dict:
    checkpoint, out = Path(checkpoint), Path(out)
    cfg = json.loads((checkpoint / "config.json").read_text())
    tied = _tie_flag(cfg)
    overrides = checkpoint / OVERRIDES
    plain = sorted(p for p in checkpoint.glob("*.safetensors") if p.name != OVERRIDES)
    deepspeed = any(checkpoint.glob("global_step*"))
    base_dir = _base_dir(checkpoint, base)
    want = dict.fromkeys(FP32_SUFFIXES, "F32")
    if base_dir is not None:
        want.update(fp32_suffix_dtypes(base_dir))
    saved = {n: dt for n, dt, *_ in iter_tensors(plain) if n.endswith(FP32_SUFFIXES) and not n.startswith("mtp.")}
    ov_names = sorted(read_header(overrides)[0]) if overrides.exists() else []
    apply = [n for n in ov_names if want[_suffix(n)] == "F32"]
    ignored = [n for n in ov_names if want[_suffix(n)] != "F32"]
    ignored_check = None
    if ignored:     # not applied: the base keeps these tensors in 16 bits; they must round to what is shipped
        ov_b, sv_b = _tensor_bytes([overrides], set(ignored)), _tensor_bytes(plain, set(ignored))
        bad = [n for n in ignored if n not in sv_b or ov_b[n][0] != "F32" or sv_b[n][0] != want[_suffix(n)]
               or want[_suffix(n)] != "BF16" or _f32_to_bf16(ov_b[n][1]) != sv_b[n][1]]
        ignored_check = {"n": len(ignored), "round_to_shipped": not bad, "mismatched": bad[:5]}
        if bad:
            raise ValueError(f"{len(bad)} entries of {OVERRIDES} for tensors the base keeps in "
                             f"{sorted(set(want.values()) - {'F32'})} do not round to the checkpoint's saved values "
                             f"(another step?), e.g. {bad[:2]}")
    out.mkdir(parents=True, exist_ok=True)
    staged = out / _STAGED_OVERRIDES
    src = list(plain)
    if apply and not ignored:
        src = [overrides] + plain        # FP32 masters take precedence (first occurrence wins in iter_tensors)
    elif apply:
        write_filtered([overrides], staged, lambda n: n in set(apply), metadata={"format": "pt"})
        src = [staged] + plain
    final = {n: dt for n, dt, *_ in iter_tensors(src) if n in saved}
    lost = sorted(n for n, dt in final.items() if want[_suffix(n)] == "F32" and dt != "F32")
    if deepspeed and lost:
        staged.unlink(missing_ok=True)
        raise ValueError(f"DeepSpeed checkpoint stores {len(lost)} FP32-required tensors in BF16; run "
                         "`python -m package.fp32_from_zero <checkpoint>` in Env A first")
    names = {n for n, *_ in iter_tensors(src)}
    if not tied and not any(n.startswith("lm_head.") for n in names):
        staged.unlink(missing_ok=True)
        raise ValueError("untied model without lm_head weights")

    def keep(n: str) -> bool:
        if n.startswith("mtp."):
            return False
        if tied and n.startswith("lm_head."):
            return False
        return True

    for old in list(out.glob("*.safetensors")) + list(out.glob("model.safetensors.index.json")):
        if old != staged:
            old.unlink()
    try:
        write_sharded(src, out, keep)
    finally:
        staged.unlink(missing_ok=True)

    # config: make the tie flag explicit and identical at both levels (HF reads top-level, vLLM text_config)
    cfg["tie_word_embeddings"] = tied
    if "text_config" in cfg:
        cfg["text_config"]["tie_word_embeddings"] = tied
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    sib = _snapshot(sibling, SIBLING_FILES)
    for f in SIBLING_FILES:
        if (sib / f).exists():
            shutil.copyfile(sib / f, out / f)
    sib_template = _sibling_template(sib)
    template = non_thinking_default(sib_template)
    (out / "chat_template.jinja").write_text(template)
    tok_cfg = json.loads((out / "tokenizer_config.json").read_text())
    tok_cfg["padding_side"] = "left"
    if "chat_template" in tok_cfg:
        tok_cfg["chat_template"] = template
    assert tok_cfg.get("eos_token") == "<|im_end|>", f"unexpected eos_token {tok_cfg.get('eos_token')}"
    (out / "tokenizer_config.json").write_text(json.dumps(tok_cfg, indent=2, ensure_ascii=False) + "\n")

    vocab = json.loads((out / "tokenizer.json").read_text())
    added = {t["content"]: t["id"] for t in vocab.get("added_tokens", [])}
    im_end, endoftext = added["<|im_end|>"], added["<|endoftext|>"]
    (out / "generation_config.json").write_text(json.dumps(
        {"bos_token_id": endoftext, "eos_token_id": [im_end, endoftext], "pad_token_id": endoftext}, indent=2) + "\n")

    (out / BASE_DTYPES).unlink(missing_ok=True)
    if any(v != "F32" for v in want.values()):
        (out / BASE_DTYPES).write_text(json.dumps({
            "base": base_id(base_dir), "fp32_suffix_dtypes": {s: want[s] for s in FP32_SUFFIXES},
            "note": "dtypes the base model stores these tensors in; package.export.verify checks the export against "
                    "them (written by package.export)"}, indent=2) + "\n")

    report = verify(out, track, moe_answers)
    report["export"] = {
        "checkpoint": str(checkpoint), "base": base_id(base_dir), "deepspeed": deepspeed,
        "fp32_suffix_dtypes": want, "fp32_overrides": {"file": str(overrides) if ov_names else None,
                                                       "applied": len(apply), "not_applied": ignored_check},
        "sibling": {"repo": sibling, "dir": str(sib)},
        "chat_template": {"source": "the sibling's own template, enable_thinking default set to non-thinking",
                          "sibling_sha256": hashlib.sha256(sib_template.encode()).hexdigest(),
                          "sha256": hashlib.sha256(template.encode()).hexdigest(),
                          "changed": template != sib_template}}
    (out / "export_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def verify(out: Path, track: int | None = None, moe_answers: str | None = None) -> dict:
    c = census(out)
    want = recorded_dtypes(out)
    files = sorted(out.glob("*.safetensors"))
    fp32 = {}
    for fp in files:
        header, _ = read_header(fp)
        for n, meta in header.items():
            if n.endswith(FP32_SUFFIXES):
                fp32[n] = meta["dtype"]
    problems = []
    if c["has_mtp"]:
        problems.append("MTP weights present")
    if c["tie_word_embeddings"] and c["has_lm_head"]:
        problems.append("tied model stores lm_head (would double-count parameters)")
    if not c["tie_word_embeddings"] and not c["has_lm_head"]:
        problems.append("untied model missing lm_head")
    bad = sorted(n for n, d in fp32.items() if d != want[_suffix(n)])
    if bad:
        kinds = sorted({want[_suffix(n)] for n in bad})
        what = "FP32" if kinds == ["F32"] else f"in the base's dtype {'/'.join(kinds)} ({BASE_DTYPES})"
        problems.append(f"{len(bad)} linear-attention tensors not {what}, e.g. {bad[:2]}")
    if c["moe"]:
        problems += [f"MoE census: {p}" for p in c["moe"]["problems"]]
    track3 = None
    if track == 3 and c["moe"]:
        track3 = track3_moe_check(c, moe_answers)
        problems += track3["problems"]
    elif track == 3 and c["total"] >= TRACK3_LIMIT:
        problems.append(f"Track 3 limit exceeded: {c['total']:,} >= {TRACK3_LIMIT:,}")
    tok_cfg = json.loads((out / "tokenizer_config.json").read_text())
    if tok_cfg.get("padding_side") != "left":
        problems.append("padding_side is not left")
    if (out / "chat_template.jinja").read_text() != tok_cfg.get("chat_template", (out / "chat_template.jinja").read_text()):
        problems.append("chat_template.jinja differs from tokenizer_config.json chat_template")
    gen = json.loads((out / "generation_config.json").read_text())
    if set(gen) - {"bos_token_id", "eos_token_id", "pad_token_id"}:
        problems.append(f"generation_config has extra fields {sorted(set(gen) - {'bos_token_id', 'eos_token_id', 'pad_token_id'})}")
    report = {"census": c, "fp32_tensors": len(fp32), "problems": problems, "ok": not problems}
    if any(v != "F32" for v in want.values()):
        report["fp32_suffix_dtypes_expected"] = want
    if track3 is not None:
        report["track3"] = track3
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--sibling", required=True, help="Qwen instruct repo matching the model size, e.g. Qwen/Qwen3.5-2B "
                    "(Qwen/Qwen3.6-35B-A3B for the MoE), or the absolute path of its local snapshot")
    ap.add_argument("--track", type=int, choices=[2, 3], default=None)
    ap.add_argument("--base", default=None, help="absolute path of the base model's local directory, whose dtypes the "
                    "FP32-required tensors keep (default: the checkpoint's args.json model_dir)")
    ap.add_argument("--moe-over-12b-answers", dest="moe_answers", default=None, metavar="CITATION",
                    help="Track 3 only: lets an MoE over the brief's 12B total cap (the unpruned X_U) pass; must cite "
                         "the organizers' written answers to Q1, Q2 and Q3 as filed, e.g. "
                         "'docs/office_hours_log.md:31 (Q1, Q2, Q3)' (MoE addendum U2)")
    a = ap.parse_args()
    r = export(a.checkpoint, a.out, a.sibling, a.track, a.base, a.moe_answers)
    print(json.dumps(r, indent=2))
    if not r["ok"]:
        raise SystemExit("export verification FAILED")


if __name__ == "__main__":
    main()
