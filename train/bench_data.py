"""Synthetic MMBU-shaped data for throughput benchmarking (feat-006). No real medical data.

Images: random sizes 224-512 px (most padded to a 512x512 canvas like the organizer pipeline), JPEG.
Text: full-context question (~60 tokens) + short rationale and <answer> tag (~30 tokens).
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image

QUESTIONS = [
    "Context: A {mod} image of a human {part} is provided. Which {opt} is most consistent with the visual characteristics of the image?",
    "Context: A {mod} image of a {part} specimen stained with {stain} is provided. Based on the morphology, what is the most likely {opt}?",
    "Context: A {mod} image of the {part} is provided with the region of interest outlined. Which {opt} best describes the outlined region?",
]
ANSWERS = ["The region shows features typical of this class. <answer>{label}</answer>",
           "Visible texture and boundaries match the category. <answer>{label}</answer>"]
WORDS = dict(mod=["brightfield microscopy", "dermoscopy", "chest X-ray", "structural MRI", "white-light endoscopy"],
             part=["bone marrow smear", "skin lesion", "chest", "brain", "colon"],
             stain=["H&E", "May-Gruenwald-Giemsa", "Ki-67 IHC"],
             opt=["cell type", "diagnosis", "tissue type", "finding"],
             label=["immature granulocyte", "melanocytic nevus", "pleural effusion", "glioma", "adenomatous polyp"])


def make(out: Path, n: int, seed: int = 0) -> Path:
    rng = random.Random(seed)
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(n):
        w, h = rng.randint(224, 512), rng.randint(224, 512)
        arr = np.random.default_rng(seed + i).integers(0, 255, (h, w, 3), dtype=np.uint8)
        img = Image.fromarray(arr)
        if rng.random() < 0.7:  # organizer-style pad_to_512 (black, right/bottom)
            canvas = Image.new("RGB", (512, 512))
            canvas.paste(img, (0, 0))
            img = canvas
        p = img_dir / f"{i:06d}.jpg"
        img.save(p, quality=rng.randint(60, 95))
        fill = {k: rng.choice(v) for k, v in WORDS.items()}
        rows.append({"messages": [{"role": "user", "content": "<image>" + rng.choice(QUESTIONS).format(**fill)},
                                  {"role": "assistant", "content": rng.choice(ANSWERS).format(**fill)}],
                     "images": [str(p)]})
    jsonl = out / "bench.jsonl"
    with open(jsonl, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return jsonl


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/prachh/work/mmbu/cache/bench")
    ap.add_argument("-n", type=int, default=20000)
    a = ap.parse_args()
    print(make(Path(a.out), a.n))
