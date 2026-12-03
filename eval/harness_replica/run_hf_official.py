"""Organizer-like HF transformers runner (the Submission Guide's `runner: transformers` path) on OUR proxy items (MSV).

What it mirrors (Submission Guide, "Required repo files" / "Inference settings" / "Evaluation environment"):
- Offline: HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1 and an empty HF_HOME, so every file comes from the model folder.
- AutoProcessor + AutoModelForImageTextToText from the folder, dtype from the yaml (bfloat16), trust_remote_code from
  the yaml (false), default attention implementation (whatever transformers picks; recorded).
- The model's own chat template through the processor, the image as a message part, enable_thinking from the yaml;
  the ORIGINAL image (only the RGB conversion qwen-vl-utils also does; no pad, no resize: the processor config and the
  yaml's mm_processor_kwargs decide).
- Greedy generate (do_sample False, num_beams 1), max_new_tokens from the yaml (4096, thinking included), one
  generation per request, Pass 1 and Pass 2 as separate requests with no shared context; decode skipping special tokens.
- Prompts: eval.harness_replica.prompts.pass1_messages / pass2_messages (Pass-2 fields in the brief's order, as in
  run_official); strict parsing with eval.harness_replica.official_parse.
- Requests one at a time (--sequential, the organizers may run sequentially) and in left-padded batches (--batch-size).
- Records which GatedDeltaNet / causal-conv1d implementation ran (fast kernels vs the reference PyTorch fallback), the
  versions, load time, seconds per question, truncation and peak GPU memory.

  OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=7 uv run --project envs/<env> --no-sync python -m \\
      eval.harness_replica.run_hf_official --model <folder> --p1 p1.jsonl --p2 p2.jsonl --out <dir> --gpu-index 7 \\
      [--n 50] [--sequential 50] [--batch-size 10] [--block-fast-kernels]

--block-fast-kernels (diagnostic) hides fla / causal_conv1d so transformers takes its reference PyTorch GatedDeltaNet
path, i.e. what an organizer image without those packages would run.

Never pass dev items here (data_engine.guard refuses quarantined paths). MSV item files are read only as their filtered
file (eval.msv.resolve; a set without one is refused), and an item file without MSV provenance only with
--non-selection compat|smoke.
"""
from __future__ import annotations

import os

os.environ["HF_HUB_OFFLINE"] = "1"          # before any Hugging Face import
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

DEFAULTS = {"dtype": "bfloat16", "trust_remote_code": False, "enable_thinking": False, "max_new_tokens": 4096,
            "mm_processor_kwargs": {}, "chat_template": "tokenizer"}


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def _versions() -> dict:
    import importlib.metadata as md
    out = {}
    for p in ("transformers", "torch", "torchvision", "tokenizers", "accelerate", "flash-linear-attention", "fla-core",
              "causal-conv1d", "flash-attn", "kernels", "pillow"):
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    return out


def _resolve(fn, depth: int = 0):
    """The callable a (possibly wrapped) function finally runs: the first non-transformers callable in its closures."""
    mod = getattr(fn, "__module__", "") or ""
    if not mod.startswith("transformers"):
        return fn
    if depth < 4:
        for cell in getattr(fn, "__closure__", None) or ():
            try:
                v = cell.cell_contents
            except ValueError:
                continue
            if callable(v) and v is not fn:
                r = _resolve(v, depth + 1)
                if not (getattr(r, "__module__", "") or "").startswith("transformers"):
                    return r
        w = getattr(fn, "__wrapped__", None)
        if w is not None:
            return _resolve(w, depth + 1)
    return fn


def kernel_path(model) -> dict:
    """Which implementation each GatedDeltaNet op resolves to in this transformers build: the fast package (fla,
    causal_conv1d) or transformers' reference PyTorch code. Checks a live GatedDeltaNet layer (5.2-era code binds the
    ops as attributes) and the module-level wrappers (5.16+ code uses use_kernel_func_from_hub_with_fallback)."""
    import importlib
    layer = next((m for m in model.modules() if type(m).__name__.endswith("GatedDeltaNet")), None)
    mods = [importlib.import_module(type(layer).__module__)] if layer is not None else []
    groups = {"chunk_gated_delta_rule": ("chunk_gated_delta_rule", "torch_chunk_gated_delta_rule"),
              "recurrent_gated_delta_rule": ("recurrent_gated_delta_rule", "fused_recurrent_gated_delta_rule",
                                             "torch_recurrent_gated_delta_rule"),
              "causal_conv1d_fn": ("causal_conv1d_fn",), "causal_conv1d_update": ("causal_conv1d_update",)}
    res = {}
    for op, names in groups.items():
        found = None
        for src in ([layer] if layer is not None else []) + mods:
            for n in names:
                fn = getattr(src, n, None)
                if callable(fn):
                    found = _resolve(fn)
                    break
            if found is not None:
                break
        res[op] = ("absent (torch path)" if found is None
                   else f"{getattr(found, '__module__', '?')}.{getattr(found, '__name__', '?')}")
    for m in mods:
        if hasattr(m, "is_fast_path_available"):
            res["is_fast_path_available"] = bool(m.is_fast_path_available)
    res["fast"] = all(not (v.startswith("transformers") or v.startswith("absent")) for k, v in res.items()
                      if k in groups)
    return res


def load_image(path: str):
    from PIL import Image

    from data_engine.guard import assert_not_quarantined
    from eval.harness_replica.images import to_rgb_like_qwen_vl_utils
    assert_not_quarantined(path)
    with Image.open(path) as im:
        im.load()
        return to_rgb_like_qwen_vl_utils(im)


def conversations(p1_rows: list[dict], p2_rows: list[dict]):
    """(pass-1 messages, pass-2 messages), text only; the image is attached as the first part of the last user turn."""
    from eval.harness_replica.prompts import pass1_messages, pass2_messages
    from eval.harness_replica.run_official import ordered_fields
    c1 = [pass1_messages(r["question"], r["task"]) for r in p1_rows]
    c2 = [pass2_messages(ordered_fields(r["metadata_gt"])) for r in p2_rows]
    return c1, c2


def with_image(msgs: list[dict], img) -> list[dict]:
    msgs = [dict(m) for m in msgs]
    msgs[-1]["content"] = [{"type": "image", "image": img}, {"type": "text", "text": msgs[-1]["content"]}]
    return msgs


class Runner:
    def __init__(self, model_dir: str, cfg: dict, attn_impl: str | None = None):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        self.cfg = cfg
        dtype = getattr(torch, cfg["dtype"])
        trc = bool(cfg["trust_remote_code"])
        self.processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=trc,
                                                       **(cfg["mm_processor_kwargs"] or {}))
        kw = dict(trust_remote_code=trc, device_map="cuda")
        if attn_impl:
            kw["attn_implementation"] = attn_impl
        try:
            self.model = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=dtype, **kw)
        except TypeError:
            self.model = AutoModelForImageTextToText.from_pretrained(model_dir, torch_dtype=dtype, **kw)
        self.model.eval()
        ct = cfg["chat_template"]
        self.chat_template = None
        if isinstance(ct, str) and ct.startswith("file:"):
            self.chat_template = (Path(model_dir) / ct[len("file:"):]).read_text()
        gc = self.model.generation_config
        eos = gc.eos_token_id if gc.eos_token_id is not None else []
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.pad_id = self.processor.tokenizer.pad_token_id

    def render(self, msgs: list[dict]) -> str:
        kw = {"enable_thinking": bool(self.cfg["enable_thinking"])}
        if self.chat_template is not None:
            kw["chat_template"] = self.chat_template
        return self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)

    def generate(self, convs: list[list[dict]], images: list) -> tuple[list[dict], dict]:
        torch = self.torch
        t0 = time.time()
        texts = [self.render(with_image(m, im)) for m, im in zip(convs, images)]
        self.processor.tokenizer.padding_side = "left"
        inputs = self.processor(text=texts, images=list(images), padding=True, return_tensors="pt").to(self.model.device)
        torch.cuda.synchronize()
        t1 = time.time()
        with torch.inference_mode():
            gen = self.model.generate(**inputs, do_sample=False, num_beams=1,
                                      max_new_tokens=int(self.cfg["max_new_tokens"]))
        torch.cuda.synchronize()
        t2 = time.time()
        new = gen[:, inputs["input_ids"].shape[1]:]
        decoded = self.processor.batch_decode(new, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        t3 = time.time()
        rows = []
        mask = inputs["attention_mask"]
        for b, (ids, text) in enumerate(zip(new.tolist(), decoded)):
            n = len(ids)
            for j, t in enumerate(ids):                  # stop at the first EOS; trailing pads follow it
                if t in self.eos:
                    n = j + 1
                    break
            hit = any(t in self.eos for t in ids[:n])
            rows.append({"raw": text, "n_tokens": n, "truncated": (not hit) and n >= int(self.cfg["max_new_tokens"]),
                         "prompt_tokens": int(mask[b].sum())})
        return rows, {"prep_s": t1 - t0, "gen_s": t2 - t1, "decode_s": t3 - t2, "total_s": t3 - t0}


def parse_stats(p1_rows, p1_out, p2_rows, p2_out, opened_think: bool) -> dict:
    from collections import Counter

    from eval.harness_replica import official_parse as op
    from eval.harness_replica.prompts import PASS1_ANSWER_KEY
    s1 = [op.parse_pass1(o["raw"], PASS1_ANSWER_KEY, opened_think) for o in p1_out]
    s2 = [op.parse_pass2(o["raw"], [k.replace("_", " ") for k in r["metadata_gt"]], opened_think)
          for r, o in zip(p2_rows, p2_out)]
    fields_ok = sum(sum(v == "ok" for v in p.field_status.values()) for p in s2)
    fields_n = sum(len(p.field_status) for p in s2)
    return {"pass1_ok": sum(p.ok for p in s1), "pass1_n": len(s1),
            "pass1_status": dict(Counter(p.status for p in s1)),
            "pass2_ok": sum(p.ok for p in s2), "pass2_n": len(s2), "pass2_status": dict(Counter(p.status for p in s2)),
            "pass2_fields_ok": fields_ok, "pass2_fields_n": fields_n}


def _write(path: Path, rows: list[dict], outs: list[dict], extra: dict) -> None:
    with open(path, "w") as f:
        for r, o in zip(rows, outs):
            f.write(json.dumps({"id": r["id"], **o, **extra}) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Organizer-like HF transformers runner on MSV items")
    ap.add_argument("--model", required=True)
    ap.add_argument("--p1", type=Path, default=None, help="MSV task items (Pass 1)")
    ap.add_argument("--p2", type=Path, default=None, help="MSV metadata items (Pass 2)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--gpu-index", type=int, required=True, help="physical GPU index (for nvidia-smi)")
    ap.add_argument("--n", type=int, default=None, help="first n items per pass")
    ap.add_argument("--sequential", type=int, default=None, help="requests per pass run one at a time (default all)")
    ap.add_argument("--batch-size", type=int, default=0, help="also run all items in batches of this size (0: skip)")
    ap.add_argument("--enable-thinking", choices=["yaml", "true", "false"], default="yaml")
    ap.add_argument("--attn-impl", default=None, help="override attention implementation (diagnostic)")
    ap.add_argument("--block-fast-kernels", action="store_true",
                    help="diagnostic: make `import fla` / `import causal_conv1d` fail, so transformers takes its "
                         "reference PyTorch GatedDeltaNet path even where the fast kernels are installed")
    from eval.msv import add_non_selection_arg, read_items  # MSV items: filtered files only (refused otherwise)
    add_non_selection_arg(ap)
    a = ap.parse_args(argv)
    if a.block_fast_kernels:                              # before any transformers import
        import sys
        for m in ("fla", "causal_conv1d"):
            sys.modules[m] = None

    a.out.mkdir(parents=True, exist_ok=True)
    empty_home = a.out / "empty_hf_home"
    empty_home.mkdir(exist_ok=True)
    os.environ["HF_HOME"] = str(empty_home)
    os.environ.pop("HF_TOKEN", None)

    cap = _Capture()
    logging.getLogger("transformers").addHandler(cap)

    import yaml
    cfg = dict(DEFAULTS)
    yml = Path(a.model) / "mmbu_eval.yaml"
    if yml.exists():
        y = yaml.safe_load(yml.read_text())
        cfg.update({k: y[k] for k in DEFAULTS if k in y})
    if a.enable_thinking != "yaml":
        cfg["enable_thinking"] = a.enable_thinking == "true"

    from package.dry_run import GpuPoller
    p1_rows = read_items(a.p1, non_selection=a.non_selection)[:a.n] if a.p1 else []
    p2_rows = read_items(a.p2, non_selection=a.non_selection)[:a.n] if a.p2 else []
    c1, c2 = conversations(p1_rows, p2_rows)
    im1 = [load_image(r["image"]) for r in p1_rows]
    im2 = [load_image(r["image"]) for r in p2_rows]

    import torch
    res: dict = {"model": a.model, "cfg": cfg, "versions": _versions(), "gpu": torch.cuda.get_device_name(0),
                 "n_pass1": len(p1_rows), "n_pass2": len(p2_rows), "block_fast_kernels": a.block_fast_kernels}
    with GpuPoller(a.gpu_index) as mem:
        t0 = time.time()
        try:
            run = Runner(a.model, cfg, a.attn_impl)
        except Exception as e:                            # load failure is a result, not a crash of this tool
            res["load_ok"] = False
            res["load_error"] = f"{type(e).__name__}: {e}"
            (a.out / "report.json").write_text(json.dumps(res, indent=2, default=str) + "\n")
            print(json.dumps({"load_ok": False, "error": res["load_error"]}))
            return 1
        res["load_ok"] = True
        res["load_s"] = round(time.time() - t0, 1)
        res["model_class"] = type(run.model).__name__
        res["processor_class"] = type(run.processor).__name__
        res["attn_implementation"] = getattr(run.model.config, "_attn_implementation", None)
        res["kernel_path"] = kernel_path(run.model)
        res["mem_after_load_mib"] = mem._used() - mem.baseline
        opened = bool(cfg["enable_thinking"])
        res["prompt_example_tail"] = (run.render(with_image(c1[0], im1[0]))[-200:] if c1 else None)

        modes = {}
        nseq = a.sequential
        for mode in (["seq"] + (["batch"] if a.batch_size > 0 else [])):
            torch.cuda.reset_peak_memory_stats()
            outs, times = {}, {}
            for pname, convs, ims in (("p1", c1, im1), ("p2", c2, im2)):
                if not convs:
                    continue
                o_all, t_all = [], []
                if mode == "seq":
                    k = len(convs) if nseq is None else min(nseq, len(convs))
                    for conv, im in zip(convs[:k], ims[:k]):
                        o, t = run.generate([conv], [im])
                        o[0]["seconds"] = round(t["total_s"], 4)
                        o[0]["gen_seconds"] = round(t["gen_s"], 4)
                        o_all += o
                        t_all.append(t)
                else:
                    for i in range(0, len(convs), a.batch_size):
                        o, t = run.generate(convs[i:i + a.batch_size], ims[i:i + a.batch_size])
                        o_all += o
                        t_all.append(t)
                outs[pname] = o_all
                tot = sum(t["total_s"] for t in t_all)
                times[pname] = {"n": len(o_all), "total_s": round(tot, 2), "s_per_request": round(tot / len(o_all), 4),
                                "gen_s_per_request": round(sum(t["gen_s"] for t in t_all) / len(o_all), 4),
                                "prep_s_per_request": round(sum(t["prep_s"] for t in t_all) / len(o_all), 4),
                                "max_request_s": round(max(t["total_s"] for t in t_all), 3)}
                rows = p1_rows if pname == "p1" else p2_rows
                _write(a.out / f"preds_{pname}_{mode}.jsonl", rows, o_all,
                       {"mode": mode, "batch_size": 1 if mode == "seq" else a.batch_size,
                        "max_new_tokens": cfg["max_new_tokens"], "opened_think": opened})
            all_o = outs.get("p1", []) + outs.get("p2", [])
            modes[mode] = {
                "timing": times,
                "s_per_question_p1_plus_p2": round(sum(v["s_per_request"] for v in times.values()), 4),
                "truncated": sum(o["truncated"] for o in all_o),
                "max_new_tokens_seen": max((o["n_tokens"] for o in all_o), default=0),
                "max_prompt_tokens": max((o["prompt_tokens"] for o in all_o), default=0),
                "torch_peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20),
                "torch_peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20),
                "parse": parse_stats(p1_rows[:len(outs.get("p1", []))], outs.get("p1", []),
                                     p2_rows[:len(outs.get("p2", []))], outs.get("p2", []), opened),
            }
        res["modes"] = modes
    res["gpu_peak_minus_before_mib"] = mem.peak - mem.baseline
    res["warnings"] = sorted(set(m[:300] for m in cap.messages))
    (a.out / "report.json").write_text(json.dumps(res, indent=2, default=str) + "\n")
    print(json.dumps({k: res[k] for k in ("load_ok", "load_s", "kernel_path", "attn_implementation")}, default=str))
    for m, v in modes.items():
        print(m, json.dumps({k: v[k] for k in ("s_per_question_p1_plus_p2", "truncated", "max_new_tokens_seen",
                                                "torch_peak_reserved_mib", "parse")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
