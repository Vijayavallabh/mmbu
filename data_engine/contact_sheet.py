"""Contact sheets for human QA of rendered samples (feat-013/014): a grid of model-input images with the task,
answer and detection targets drawn in the stored frame, so label/geometry mistakes are visible at a glance.

  uv run python -m data_engine.contact_sheet <samples.jsonl> <out.png> [n]
"""
from __future__ import annotations

import json
import random
import sys
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw

from eval.harness_replica.parsers import extract_json, extract_tags, parse_boxes, strip_think

TILE = 256
CAPTION = 64


def _answer(sample: dict) -> str:
    body = strip_think(sample["messages"][-1]["content"])
    c = sample.get("container", "")
    if c == "tags":
        return str(extract_tags(body).answer)
    if c in ("json:metadata", "json:metadata_fields", "json:metadata_official"):
        return body
    if c == "tags:metadata":
        return str(extract_tags(body).answer)
    if c.startswith("json:"):
        return str(extract_json(body).answer)
    return body.rsplit("Answer:", 1)[-1].strip()


def make_sheet(samples: list[dict], out: Path, cols: int = 6) -> Path:
    rows = (len(samples) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * TILE, rows * (TILE + CAPTION)), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    for k, s in enumerate(samples):
        im = Image.open(s["images"][0]).convert("RGB")
        if s["task"] == "detection":           # draw parsed targets (stored frame) on the model input
            dd = ImageDraw.Draw(im)
            for x, y, w, h in parse_boxes(_answer(s)) or []:
                dd.rectangle([x, y, x + w - 1, y + h - 1], outline=(255, 0, 255), width=2)
        im.thumbnail((TILE, TILE))
        x0, y0 = (k % cols) * TILE, (k // cols) * (TILE + CAPTION)
        sheet.paste(im, (x0, y0))
        text = f"{s['dataset_id']} | {s['task']}\n" + "\n".join(textwrap.wrap(_answer(s), 40)[:3])
        d.multiline_text((x0 + 2, y0 + TILE + 2), text, fill=(0, 0, 0), spacing=1)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def main(argv: list[str]) -> int:
    path, out = Path(argv[0]), Path(argv[1])
    n = int(argv[2]) if len(argv) > 2 else 36
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    random.Random(0).shuffle(rows)
    make_sheet(rows[:n], out)
    print(f"wrote {out} ({min(n, len(rows))} samples)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
