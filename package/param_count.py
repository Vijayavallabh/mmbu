"""Parameter census from safetensors headers (local dir or files). Mirrors how the HF Hub reports
`safetensors.total`, with a component breakdown and Track-3 limit check.

  uv run python -m package.param_count <model_dir> [--limit 4000000000]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from package.safetensors_io import iter_tensors, numel


def component(name: str) -> str:
    if name.startswith("mtp."):
        return "mtp"
    if ".visual." in name or name.startswith("visual.") or name.startswith("model.visual."):
        return "vision"
    if "embed_tokens" in name:
        return "embedding"
    if name.startswith("lm_head"):
        return "lm_head"
    return "language"


def census(model_dir: str | Path) -> dict:
    files = sorted(Path(model_dir).glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no safetensors in {model_dir}")
    by_comp, by_dtype = Counter(), Counter()
    for name, dtype, shape, *_ in iter_tensors(files):
        n = numel(shape)
        by_comp[component(name)] += n
        by_dtype[dtype] += n
    total = sum(by_comp.values())
    cfg_path = Path(model_dir) / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    tied = cfg.get("tie_word_embeddings", cfg.get("text_config", {}).get("tie_word_embeddings"))
    return {"total": total, "by_component": dict(by_comp), "by_dtype": dict(by_dtype), "tie_word_embeddings": tied,
            "has_lm_head": by_comp.get("lm_head", 0) > 0, "has_mtp": by_comp.get("mtp", 0) > 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--limit", type=int, default=None, help="fail if total >= limit (e.g. 4000000000 for Track 3)")
    a = ap.parse_args()
    c = census(a.model_dir)
    print(json.dumps(c, indent=2))
    if a.limit is not None and c["total"] >= a.limit:
        raise SystemExit(f"FAIL: total {c['total']:,} >= limit {a.limit:,}")


if __name__ == "__main__":
    main()
