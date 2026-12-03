"""Variant H: HF transformers harness mirroring the organizers' paper-era adapter.

Greedy generate(do_sample=False), batch 10, max_new_tokens 1024/2048, pad_to_512, qwen-vl-utils
process_vision_info with defaults (factor-28 resize) followed by the processor's own resize, no
enable_thinking argument, skip_special_tokens decoding. Padding side defaults to the model repo's tokenizer
config ("shipped"); --padding-side right reproduces the organizers' right-padding as a diagnostic.

Run in Env A:  uv run --project envs/train --no-sync python -m eval.harness_replica.run_hf --model ... --items items.jsonl --out preds.jsonl
items.jsonl rows: {"id", "image", "question", "task"} (our own proxy items; never the dev set here). MSV item files are
read only as their filtered file (eval.msv.resolve; a set without one is refused), and an item file without MSV
provenance only with --non-selection compat|smoke.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from data_engine.guard import assert_not_quarantined
from eval.harness_replica.images import pad_to_512
from eval.harness_replica.prompts import build_messages
from eval.msv import add_non_selection_arg, read_items


def load(model_path: str, padding_side: str | None, dtype: str = "bfloat16"):
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_path)
    if padding_side:
        processor.tokenizer.padding_side = padding_side
    model = AutoModelForImageTextToText.from_pretrained(model_path, dtype=getattr(torch, dtype), device_map="cuda")
    model.eval()
    return model, processor


def run(model, processor, rows, container: str, system: bool, max_new_tokens: int, batch_size: int):
    from qwen_vl_utils import process_vision_info

    eos_ids = set()
    gc = getattr(model, "generation_config", None)
    if gc is not None and gc.eos_token_id is not None:
        eos_ids = set(gc.eos_token_id if isinstance(gc.eos_token_id, list) else [gc.eos_token_id])
    out = []
    for i in range(0, len(rows), batch_size):
        batch = rows[i:i + batch_size]
        texts, msgs_all = [], []
        for r in batch:
            assert_not_quarantined(r["image"])
            img = pad_to_512(Image.open(r["image"]))
            msgs = build_messages(r["question"], r["task"], container=container, system=system)
            msgs[-1]["content"] = [{"type": "image", "image": img}, {"type": "text", "text": msgs[-1]["content"]}]
            msgs_all.append(msgs)
            texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        image_inputs, _ = process_vision_info(msgs_all)          # defaults: factor 28 (organizer behaviour)
        inputs = processor(text=texts, images=image_inputs, padding="longest", return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens)
        new = gen[:, inputs["input_ids"].shape[1]:]
        decoded = processor.batch_decode(new, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        for r, ids, text in zip(batch, new.tolist(), decoded):
            pad_id = processor.tokenizer.pad_token_id
            ids = [t for t in ids if t != pad_id]
            hit_eos = any(t in eos_ids for t in ids)
            out.append({"id": r["id"], "raw": text, "n_tokens": len(ids),
                        "truncated": (not hit_eos) and len(ids) >= max_new_tokens, "variant": "H",
                        "container": container, "max_new_tokens": max_new_tokens})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--container", default="tags")
    ap.add_argument("--no-system", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--padding-side", choices=["left", "right"], default=None)
    ap.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    add_non_selection_arg(ap)
    a = ap.parse_args()
    rows = read_items(a.items, non_selection=a.non_selection)    # filtered MSV files only, before the model loads
    model, processor = load(a.model, a.padding_side, a.dtype)
    preds = run(model, processor, rows, a.container, not a.no_system, a.max_new_tokens, a.batch_size)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for p in preds:
            f.write(json.dumps(p) + "\n")
    print(f"wrote {len(preds)} predictions to {a.out}")


if __name__ == "__main__":
    main()
