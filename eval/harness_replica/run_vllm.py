"""Variant V: vLLM harness (temperature 0, max_tokens 2048 by default), images pad_to_512.

Run in Env A:  uv run --project envs/train --no-sync python -m eval.harness_replica.run_vllm --model ... --items items.jsonl --out preds.jsonl
MSV item files are read only as their filtered file (eval.msv.resolve; a set without one is refused), and an item file
without MSV provenance only with --non-selection compat|smoke.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from data_engine.guard import assert_not_quarantined
from eval import vllm_env  # noqa: F401  (vLLM usage statistics off; before vLLM is imported)
from eval.harness_replica.images import pad_to_512, to_rgb_like_qwen_vl_utils
from eval.harness_replica.prompts import build_messages, size_line
from eval.msv import add_non_selection_arg, read_items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--container", default="tags")
    ap.add_argument("--no-system", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    # Geometry variants (detection coordinate-frame checks, 2026-11-01): the default is pad_to_512 + the processor's
    # own resize. --no-pad skips the padding, --pre-resize adds the qwen-vl-utils factor-28 resize before the processor
    # (the organizer HF path), --size-line prepends prompts.size_line(W, H) with W, H of the image before any step.
    ap.add_argument("--no-pad", action="store_true")
    ap.add_argument("--pre-resize", action="store_true")
    ap.add_argument("--size-line", action="store_true")
    ap.add_argument("--enable-thinking", choices=["default", "true", "false"], default="default")
    # vLLM 0.19.1 'auto' picks flashinfer's GDN prefill on Hopper, which crashed here ("run failed",
    # flashinfer 0.6.6, 2026-10-03). Default to vLLM's Triton GDN kernels; test 'flashinfer'/'auto' in the compat matrix.
    ap.add_argument("--gdn-prefill-backend", choices=["triton", "flashinfer", "auto"], default="triton")
    add_non_selection_arg(ap)
    a = ap.parse_args()
    rows = read_items(a.items, non_selection=a.non_selection)    # filtered MSV files only, before vLLM loads

    from vllm import LLM, SamplingParams

    max_len = a.max_model_len
    try:                                   # never ask for more context than the model supports (e.g. LLaVA-1.5: 4096)
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(a.model)
        native = getattr(getattr(cfg, "text_config", None), "max_position_embeddings", None) or \
            getattr(cfg, "max_position_embeddings", None)
        if native:
            max_len = min(max_len, int(native))
    except Exception:
        pass
    from eval.gpu_mem import fit_gpu_mem
    base = dict(model=a.model, dtype=a.dtype, max_model_len=max_len, gpu_memory_utilization=fit_gpu_mem(a.gpu_mem),
                limit_mm_per_prompt={"image": 1})
    if a.gdn_prefill_backend == "auto":
        llm = LLM(**base)
    else:
        try:
            llm = LLM(**base, gdn_prefill_backend=a.gdn_prefill_backend)
        except TypeError:  # older vLLM (e.g. 0.17.x) has no gdn_prefill_backend engine arg
            llm = LLM(**base)
    convs = []
    for r in rows:
        assert_not_quarantined(r["image"])
        raw = Image.open(r["image"])
        orig_w, orig_h = raw.size                       # the original frame: before pad / resize
        img = to_rgb_like_qwen_vl_utils(raw if a.no_pad else pad_to_512(raw))
        if a.pre_resize:
            from data_engine.harness_view import smart_resize_qwen_vl_utils
            h, w = smart_resize_qwen_vl_utils(img.height, img.width)
            if (w, h) != img.size:
                img = img.resize((w, h), Image.BICUBIC)
        msgs = build_messages(r["question"], r["task"], container=a.container, system=not a.no_system)
        text = msgs[-1]["content"]
        if a.size_line:
            text = f"{size_line(orig_w, orig_h)}\n{text}"
        msgs[-1]["content"] = [{"type": "image_pil", "image_pil": img}, {"type": "text", "text": text}]
        convs.append(msgs)
    kwargs = {}
    if a.enable_thinking != "default":
        kwargs["chat_template_kwargs"] = {"enable_thinking": a.enable_thinking == "true"}
    outs = llm.chat(convs, SamplingParams(temperature=0.0, max_tokens=a.max_tokens), **kwargs)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r, o in zip(rows, outs):
            c = o.outputs[0]
            f.write(json.dumps({"id": r["id"], "raw": c.text, "n_tokens": len(c.token_ids),
                                "truncated": c.finish_reason == "length", "variant": "V",
                                "container": a.container, "max_new_tokens": a.max_tokens}) + "\n")
    print(f"wrote {len(rows)} predictions to {a.out}")


if __name__ == "__main__":
    main()
