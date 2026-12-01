"""Synthetic compact caches of source entries (FETAL_PLANES_DB, HC18) for the source-matching adapters' tests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import zoom

from data_engine.adapters.core import Context


def texture(seed: int, size=(96, 72)) -> Image.Image:
    """Smooth random grey texture (unrelated across seeds), 8-bit L."""
    rng = np.random.default_rng(seed)
    w, h = size
    a = np.clip(40 + 180 * zoom(rng.random((h // 8 + 1, w // 8 + 1)), 8, order=3)[:h, :w], 0, 255).astype(np.uint8)
    return Image.fromarray(a)


def side(namespace: str, group: str, frac: float = 0.08) -> str:
    return Context({"id": namespace}, Path("/x"), Path("/x"), {"holdout_frac": frac}).assign(group)


def first_group(namespace: str, want: str, start: int = 1, fmt: str = "{}") -> str:
    """The first group name (fmt of 1, 2, ...) whose side under namespace is `want`."""
    n = start
    while side(namespace, fmt.format(n)) != want:
        n += 1
    return fmt.format(n)


def write_cache(root: Path, entry: str, items: list[tuple[str, str, Image.Image, list[str]]], namespace: str,
                frac: float = 0.08, sides: dict | None = None) -> dict[str, Path]:
    """items [(relpath, group, image, labels)] -> <root>/<entry>/{images/, records.jsonl, manifest.json}; the side of each
    record is core's hash under namespace (or sides[group]). Returns {relpath: cached image path}."""
    cache = root / entry
    (cache / "images").mkdir(parents=True, exist_ok=True)
    out = {}
    with open(cache / "records.jsonl", "w") as f:
        for i, (rel, group, img, labels) in enumerate(items):
            p = cache / "images" / f"{i:04d}.png"
            img.save(p)
            out[rel] = p
            s = (sides or {}).get(group) or side(namespace, group, frac)
            f.write(json.dumps({"dataset_id": entry, "image": f"images/{i:04d}.png", "relpath": rel,
                                "official_split": "train", "group": group, "split": s, "labels": labels}) + "\n")
    (cache / "manifest.json").write_text(json.dumps({"dataset_id": entry, "records": len(items)}))
    return out
