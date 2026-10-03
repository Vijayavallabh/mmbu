"""Export a trained (or base) Qwen3.5 checkpoint into a submission-ready HF repo directory (feat-008, WS5).

What it does (see MMBU_PLAN.md WS5 and docs/compliance.md section 8):
- Weights: byte-exact copy, MTP heads dropped; tied models store the embedding once (no lm_head); untied
  models (e.g. Qwen3.5-9B) must keep lm_head. FP32 tensors (linear_attn.A_log, norm) stay FP32; for DeepSpeed
  bf16 checkpoints (which store them in BF16) the FP32 masters come from fp32_overrides.safetensors
  (package.fp32_from_zero), and export refuses a DeepSpeed checkpoint without it.
- Tokenizer/processor/template files: copied verbatim from the Qwen instruct sibling (never written by a
  transformers 5.x save_pretrained, which emits a TokenizersBackend class that breaks transformers-4.x stacks).
  eos_token is <|im_end|> (instruct files); padding_side is set to "left"; the chat template is the Qwen3.5
  non-thinking-default template (identical to the base template except the enable_thinking default), written
  byte-identically to chat_template.jinja and tokenizer_config.json.
- generation_config.json: only bos/eos/pad (eos [<|im_end|>, <|endoftext|>]); no sampling fields.
- Verifies: no MTP, tie/lm_head consistency, FP32 tensors preserved, Track-3 parameter limit.

  uv run python -m package.export --checkpoint <dir> --out <dir> --sibling Qwen/Qwen3.5-2B [--track 3]
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from data_engine.guard import assert_allowed_hf_repo
from package.param_count import census
from package.safetensors_io import iter_tensors, read_header, write_sharded

SIBLING_FILES = ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja",
                 "preprocessor_config.json", "video_preprocessor_config.json", "LICENSE"]
NON_THINKING_TEMPLATE_REPO = "Qwen/Qwen3.5-2B"   # its template defaults to non-thinking; otherwise identical
TRACK3_LIMIT = 4_000_000_000
FP32_SUFFIXES = ("linear_attn.A_log", "linear_attn.norm.weight")
OVERRIDES = "fp32_overrides.safetensors"          # written by package.fp32_from_zero (DeepSpeed FP32 masters)


def _snapshot(repo: str, files: list[str]) -> Path:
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


def export(checkpoint: Path, out: Path, sibling: str, track: int | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((checkpoint / "config.json").read_text())
    tied = _tie_flag(cfg)
    overrides = checkpoint / OVERRIDES
    src = sorted(p for p in checkpoint.glob("*.safetensors") if p.name != OVERRIDES)
    if overrides.exists():
        src = [overrides] + src          # FP32 masters take precedence (first occurrence wins in iter_tensors)
    elif any(checkpoint.glob("global_step*")):
        bf16 = [n for n, dt, *_ in iter_tensors(src) if n.endswith(FP32_SUFFIXES) and dt != "F32"]
        if bf16:
            raise ValueError(f"DeepSpeed checkpoint stores {len(bf16)} FP32-required tensors in BF16; run "
                             "`python -m package.fp32_from_zero <checkpoint>` in Env A first")
    names = {n for n, *_ in iter_tensors(src)}
    if not tied and not any(n.startswith("lm_head.") for n in names):
        raise ValueError("untied model without lm_head weights")

    def keep(n: str) -> bool:
        if n.startswith("mtp."):
            return False
        if tied and n.startswith("lm_head."):
            return False
        return True

    for old in list(out.glob("*.safetensors")) + list(out.glob("model.safetensors.index.json")):
        old.unlink()
    write_sharded(src, out, keep)

    # config: make the tie flag explicit and identical at both levels (HF reads top-level, vLLM text_config)
    cfg["tie_word_embeddings"] = tied
    if "text_config" in cfg:
        cfg["text_config"]["tie_word_embeddings"] = tied
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    sib = _snapshot(sibling, SIBLING_FILES)
    for f in SIBLING_FILES:
        if (sib / f).exists():
            shutil.copyfile(sib / f, out / f)
    template = (_snapshot(NON_THINKING_TEMPLATE_REPO, ["chat_template.jinja"]) / "chat_template.jinja").read_text()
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

    report = verify(out, track)
    (out / "export_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def verify(out: Path, track: int | None = None) -> dict:
    c = census(out)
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
    bad = sorted(n for n, d in fp32.items() if d != "F32")
    if bad:
        problems.append(f"{len(bad)} linear-attention tensors not FP32, e.g. {bad[:2]}")
    if track == 3 and c["total"] >= TRACK3_LIMIT:
        problems.append(f"Track 3 limit exceeded: {c['total']:,} >= {TRACK3_LIMIT:,}")
    tok_cfg = json.loads((out / "tokenizer_config.json").read_text())
    if tok_cfg.get("padding_side") != "left":
        problems.append("padding_side is not left")
    if (out / "chat_template.jinja").read_text() != tok_cfg.get("chat_template", (out / "chat_template.jinja").read_text()):
        problems.append("chat_template.jinja differs from tokenizer_config.json chat_template")
    gen = json.loads((out / "generation_config.json").read_text())
    if set(gen) - {"bos_token_id", "eos_token_id", "pad_token_id"}:
        problems.append(f"generation_config has extra fields {sorted(set(gen) - {'bos_token_id', 'eos_token_id', 'pad_token_id'})}")
    return {"census": c, "fp32_tensors": len(fp32), "problems": problems, "ok": not problems}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--sibling", required=True, help="Qwen instruct repo matching the model size, e.g. Qwen/Qwen3.5-2B")
    ap.add_argument("--track", type=int, choices=[2, 3], default=None)
    a = ap.parse_args()
    r = export(a.checkpoint, a.out, a.sibling, a.track)
    print(json.dumps(r, indent=2))
    if not r["ok"]:
        raise SystemExit("export verification FAILED")


if __name__ == "__main__":
    main()
