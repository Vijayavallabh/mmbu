"""Dev-set access (feat-011). QUARANTINE-ALLOWED MODULE (configs/denylist.yaml quarantine_allowed_modules).

The MMBU dev set may be used ONLY for (docs/compliance.md section 2): (a) aggregate design statistics with no
per-item strings, (b) parse/format sanity checks of our outputs, (c) perceptual-hash decontamination, (d) one
judge-scored run of the frozen final model, (e) judge-scoring our checkpoints and the stock bases with the strict
official parser, to choose among checkpoints and to decide which datasets to add (sanity/dev_score.py; basis:
docs/compliance.md section 2 (e), user approval 2026-11-26, after the organizers' Submission Guide asked teams to
disclose "how the public dev set was used (checkpoint or data selection only)"). Only aggregate scores leave the
quarantine; per-item predictions and judgments stay inside it. Never: tuning on dev (prompts, decoding, processor or
training settings), training on dev, or copying any label, option, question text or metadata value into code, the
registry, generators, prompts or training data. Every access is logged by data_engine.guard to dev_access.log.

  uv run python -m eval.harness_replica.sanity.dev_access fetch      # snapshot into /home/prachh/work/mmbu/dev_quarantine
  uv run python -m eval.harness_replica.sanity.dev_access schema     # column names/types only
  uv run python -m eval.harness_replica.sanity.dev_access stats      # aggregate design statistics (numbers only)
"""
from __future__ import annotations

import io
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

from data_engine.guard import assert_allowed_hf_repo, assert_not_quarantined

REPO = "mmbu/mmbu-public"
DEV = Path("/home/prachh/work/mmbu/dev_quarantine")
STATS_OUT = Path("/home/prachh/work/mmbu/logs/dev_design_stats.json")


def fetch() -> Path:
    from huggingface_hub import snapshot_download
    assert_allowed_hf_repo(REPO, purpose="reference")
    assert_not_quarantined(DEV)
    return Path(snapshot_download(REPO, repo_type="dataset", local_dir=DEV / "mmbu-public", cache_dir=DEV / ".cache"))


def _tables() -> list[Path]:
    assert_not_quarantined(DEV)
    return sorted(p for p in (DEV / "mmbu-public").rglob("*") if p.suffix in (".parquet", ".arrow"))


def schema() -> dict:
    from data_engine.decontam.build_reference_hashes import table_schema
    return {p.relative_to(DEV).as_posix(): table_schema(p) for p in _tables()}


def _jpeg_quality(data: bytes) -> int | None:
    """Estimate libjpeg quality from the first luminance quantization table (no content is kept)."""
    from PIL import Image
    try:
        im = Image.open(io.BytesIO(data))
        q = getattr(im, "quantization", None)
        if not q:
            return None
        t = q[0]
        std = [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29,
               51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121,
               120, 101, 72, 92, 95, 98, 112, 100, 103, 99]
        scale = statistics.mean(100.0 * t[i] / std[i] for i in range(64))
        return round((200 - scale) / 2) if scale <= 100 else round(5000 / scale)
    except Exception:
        return None


def _overlay(im) -> dict | None:
    """Saturated-primary stroke pixels as a fraction and their dominant colour bucket (aggregate only)."""
    import numpy as np
    from data_engine.decontam.hashing import overlay_mask
    a = np.asarray(im.convert("RGB"))
    m = overlay_mask(im)
    if m.mean() < 0.0005:
        return None
    px = a[m]
    r, g, b = (int(v) for v in px.mean(axis=0))
    colour = max({"red": r - (g + b) / 2, "green": g - (r + b) / 2, "blue": b - (r + g) / 2,
                  "yellow": (r + g) / 2 - b, "cyan": (g + b) / 2 - r, "magenta": (r + b) / 2 - g}.items(), key=lambda kv: kv[1])[0]
    return {"frac": float(m.mean()), "colour": colour}


def stats(max_items: int | None = None) -> dict:
    """Aggregate design statistics. Only counts, histograms and quantiles are returned; no strings from items.
    Layout: <dev>/mmbu-public/images/* and metadata.jsonl (one record per item)."""
    import numpy as np
    from PIL import Image
    root = DEV / "mmbu-public"
    assert_not_quarantined(root)
    sizes, quals, fmts, colours, overlays = [], [], Counter(), Counter(), 0
    for i, p in enumerate(sorted((root / "images").iterdir())):
        if max_items and i >= max_items:
            break
        data = p.read_bytes()
        im = Image.open(io.BytesIO(data))
        sizes.append(im.size)
        fmts[im.format or "?"] += 1
        if im.format == "JPEG":
            q = _jpeg_quality(data)
            if q:
                quals.append(q)
        ov = _overlay(im)
        if ov:
            overlays += 1
            colours[ov["colour"]] += 1
    opt_counts, q_words, kinds, context_prefix, n = Counter(), [], Counter(), 0, 0
    colour_by_kind = Counter()
    for line in open(root / "metadata.jsonl"):
        d = json.loads(line)
        n += 1
        t0 = (d.get("task") or "").lower()
        kind0 = "mask" if "from segmentation" in t0 else "box" if "from detection" in t0 else None
        fn = str(d.get("file_name") or "")
        img = next((c for c in (root / fn, root / "images" / Path(fn).name) if fn and c.is_file()), None)
        if kind0 and img is not None:
            ov = _overlay(Image.open(img))
            colour_by_kind[f"{kind0}:{ov['colour'] if ov else 'none'}"] += 1
        opts = d.get("options") or ""
        k = len(re.findall(r"(?m)^\s*[A-Z][.)]\s", opts)) or len(re.findall(r"'[^']*'|\"[^\"]*\"", opts))
        opt_counts[k] += 1
        q = d.get("question") or ""
        q_words.append(len(q.split()))
        context_prefix += q.strip().lower().startswith("context:")
        t = (d.get("task") or "").lower()
        kinds["detection" if t.startswith("object detection") else "mask" if "from segmentation" in t
              else "box" if "from detection" in t else "other"] += 1
    longest = [max(s) for s in sizes]
    pct = lambda xs, ps: [float(np.percentile(xs, p)) for p in ps] if xs else []     # noqa: E731
    out = {"items": n, "images": len(sizes), "formats": dict(fmts),
           "longest_side_pct_5_25_50_75_95": pct(longest, [5, 25, 50, 75, 95]),
           "share_longest_side_le_512": float(np.mean([x <= 512 for x in longest])) if longest else None,
           "share_square": float(np.mean([w == h for w, h in sizes])) if sizes else None,
           "jpeg_quality_pct_5_25_50_75_95": pct(quals, [5, 25, 50, 75, 95]),
           "overlay_share": overlays / max(1, len(sizes)), "overlay_colours": dict(colours),
           "option_count_hist": dict(sorted(opt_counts.items())), "question_words_pct_5_50_95": pct(q_words, [5, 50, 95]),
           "share_questions_with_context_prefix": context_prefix / max(1, n), "task_kind_counts": dict(kinds),
           "overlay_colour_by_kind": dict(sorted(colour_by_kind.items()))}
    STATS_OUT.write_text(json.dumps(out, indent=1))
    return out


def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else "stats"
    if cmd == "fetch":
        print(fetch())
    elif cmd == "schema":
        print(json.dumps(schema(), indent=1))
    else:
        print(json.dumps(stats(), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
