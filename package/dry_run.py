"""Dry run of a submission folder: load it fully offline in vLLM with exactly the mmbu_eval.yaml settings, run Pass 1
and Pass 2 on MSV items (greedy, one generation, no shared context), and measure seconds per question and GPU memory.

- Offline: HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1 and an empty HF_HOME, so every file must come from the folder.
- Engine: dtype, max_model_len, trust_remote_code, model_impl, limit_mm_per_prompt, mm_processor_kwargs and
  tensor_parallel_size from the yaml; everything else at vLLM defaults (the yaml cannot set more). gpu_memory_utilization
  is the organizers' choice; --gpu-mem sets ours. --gdn-prefill-backend is a diagnostic override, recorded as a
  deviation from the yaml settings.
- Decoding: temperature 0, n=1, seed 0, max_tokens = max_new_tokens, chat_template_kwargs enable_thinking from the yaml.
- Requests: exactly what the official-protocol replica sends (eval.harness_replica.run_official): the Pass-1 stand-in
  (prompts.pass1_messages) and the published Pass-2 prompt naming the item's fields in the brief's order
  (prompts.pass2_messages(run_official.ordered_fields(...))), each with the ORIGINAL image (RGB conversion only;
  Submission Guide: "The original image is passed to your processor"). --pad restores the paper-era pad_to_512 inputs
  (diagnostic only).
- Parsing: the strict official parser (eval.harness_replica.official_parse), with the status of every reply and, for
  Pass 2, of every requested field (ok / unknown / missing / flat_metadata_object ...): a flat Pass-2 object scores 0.
- Memory: peak device memory used (nvidia-smi, polled every 0.25 s) minus the memory in use before the run.

Run it in a correctly built vLLM env (envs/compat-vllm030 or -034, venvs in the main checkout). envs/train's vLLM 0.19.1
crashes in the FlashInfer GDN prefill kernel on this node with the yaml settings (progress.md 2026-11-26).

  source envs/compat-vllm030/env.sh && CUDA_VISIBLE_DEVICES=7 uv run --project envs/compat-vllm030 --no-sync \\
      python -m package.dry_run --repo /home/prachh/work/mmbu/release/rc1_t3_08b --p1 p1.jsonl --p2 p2.jsonl \\
      --out <dir> --gpu-index 7
"""
from __future__ import annotations

import os

os.environ["HF_HUB_OFFLINE"] = "1"          # before any Hugging Face import
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402


class GpuPoller:
    def __init__(self, index: int, period: float = 0.25):
        self.index, self.period = index, period
        self.peak = self.baseline = self._used()
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _used(self) -> int:
        out = subprocess.run(["nvidia-smi", "-i", str(self.index), "--query-gpu=memory.used",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
        return int(out.strip().splitlines()[0])

    def _run(self):
        while not self._stop.is_set():
            try:
                self.peak = max(self.peak, self._used())
            except Exception:
                pass
            time.sleep(self.period)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()


def _versions() -> dict:
    import importlib.metadata as md
    out = {}
    for p in ("vllm", "transformers", "torch", "tokenizers"):
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    return out


def _load_image(path: str, pad: bool):
    """The original image as run_official loads it (quarantine guard, RGB conversion only); pad=True: the paper-era
    pad_to_512 variant (diagnostic)."""
    from eval.harness_replica.run_official import load_image
    if not pad:
        return load_image(path)
    from PIL import Image

    from data_engine.guard import assert_not_quarantined
    from eval.harness_replica.images import pad_to_512, to_rgb_like_qwen_vl_utils
    assert_not_quarantined(path)
    with Image.open(path) as img:
        img.load()
        return to_rgb_like_qwen_vl_utils(pad_to_512(img))


def _with_image(msgs: list[dict], img) -> list[dict]:
    msgs[-1]["content"] = [{"type": "image_pil", "image_pil": img}, {"type": "text", "text": msgs[-1]["content"]}]
    return msgs


def build_conversations(p1_rows: list[dict], p2_rows: list[dict], pad: bool = False) -> tuple[list, list]:
    """Pass-1 and Pass-2 chat requests as the official-protocol replica (run_official) builds them."""
    from eval.harness_replica import prompts as P
    from eval.harness_replica.run_official import ordered_fields
    c1 = [_with_image(P.pass1_messages(r["question"], r["task"]), _load_image(r["image"], pad)) for r in p1_rows]
    c2 = [_with_image(P.pass2_messages(ordered_fields(r["metadata_gt"])), _load_image(r["image"], pad))
          for r in p2_rows]
    return c1, c2


def parse_rates(p1_rows, p1_out, p2_rows, p2_out, opened_think: bool) -> dict:
    """Strict official parse of every reply: counts per status, and for Pass 2 per requested field (a flat object
    without predicted_metadata, a missing field or an 'unknown' value all score 0)."""
    from collections import Counter

    from eval.harness_replica import official_parse as op
    from eval.harness_replica import prompts as P
    key = P.PASS1_ANSWER_KEY
    s1 = Counter(op.parse_pass1(o, key, opened_think).status for o in p1_out)
    s2, fields = Counter(), Counter()
    for r, o in zip(p2_rows, p2_out):
        res = op.parse_pass2(o, [k.replace("_", " ") for k in r["metadata_gt"]], opened_think)
        s2[res.status] += 1
        fields.update(res.field_status.values())
    n_fields = sum(fields.values())
    return {"pass1_parse_ok": s1["ok"], "pass1_n": len(p1_out), "pass2_parse_ok": s2["ok"], "pass2_n": len(p2_out),
            "pass1_status": dict(s1), "pass2_status": dict(s2),
            "pass2_fields": {"requested": n_fields, "ok": fields["ok"], "unknown": fields["unknown"],
                             "missing": fields["missing"], "ok_fraction": fields["ok"] / n_fields if n_fields else None,
                             "by_status": dict(fields)}}


def run(repo: Path, p1: Path, p2: Path, out: Path, gpu_index: int, gpu_mem: float | None, sequential: int, pad: bool,
        gdn_prefill_backend: str | None) -> dict:
    import yaml

    from package.validate_submission import validate

    out.mkdir(parents=True, exist_ok=True)
    empty_home = out / "empty_hf_home"
    empty_home.mkdir(exist_ok=True)
    os.environ["HF_HOME"] = str(empty_home)
    os.environ.pop("HF_TOKEN", None)
    val = validate(repo)
    if not val["ok"]:
        raise SystemExit(f"submission folder fails validation: {val['errors']}")
    y = yaml.safe_load((repo / "mmbu_eval.yaml").read_text())
    if y["runner"] != "vllm":
        raise SystemExit("this dry run covers runner: vllm only")
    p1_rows = [json.loads(l) for l in open(p1)]
    p2_rows = [json.loads(l) for l in open(p2)]
    c1, c2 = build_conversations(p1_rows, p2_rows, pad)

    from vllm import LLM, SamplingParams
    engine = dict(model=str(repo), tokenizer=str(repo), dtype=y["dtype"], max_model_len=y["max_model_len"],
                  trust_remote_code=y["trust_remote_code"], model_impl=y["model_impl"],
                  limit_mm_per_prompt=y["limit_mm_per_prompt"], tensor_parallel_size=y["tensor_parallel_size"],
                  seed=0)
    if gpu_mem is not None:          # default: vLLM's own (0.9), as an unconfigured harness would run it
        engine["gpu_memory_utilization"] = gpu_mem
    if y["mm_processor_kwargs"]:
        engine["mm_processor_kwargs"] = y["mm_processor_kwargs"]
    deviations = ["images padded to 512 (paper-era harness; the Guide passes the original image)"] if pad else []
    if gdn_prefill_backend:
        engine["gdn_prefill_backend"] = gdn_prefill_backend
        deviations.append(f"gdn_prefill_backend={gdn_prefill_backend} (not settable in mmbu_eval.yaml)")
    chat_kw = {"chat_template_kwargs": {"enable_thinking": y["enable_thinking"]}}
    ct = y["chat_template"]
    if isinstance(ct, str) and ct.startswith("file:"):
        chat_kw["chat_template"] = (repo / ct[len("file:"):]).read_text()
    elif ct == "organizer_default":
        raise SystemExit("chat_template: organizer_default cannot be reproduced here")
    sp = SamplingParams(temperature=0.0, max_tokens=y["max_new_tokens"], n=1, seed=0)

    with GpuPoller(gpu_index) as mem:
        t0 = time.time()
        llm = LLM(**engine)
        t_load = time.time() - t0
        after_load = mem._used()
        t0 = time.time()
        o1 = llm.chat(c1, sp, **chat_kw)
        t1 = time.time() - t0
        t0 = time.time()
        o2 = llm.chat(c2, sp, **chat_kw)
        t2 = time.time() - t0
        seq = []
        for conv in (c1[:sequential] + c2[:sequential]):
            t0 = time.time()
            llm.chat([conv], sp, use_tqdm=False, **chat_kw)
            seq.append(time.time() - t0)
    raw1 = [o.outputs[0].text for o in o1]
    raw2 = [o.outputs[0].text for o in o2]
    for name, rows, outs in (("preds_p1.jsonl", p1_rows, o1), ("preds_p2.jsonl", p2_rows, o2)):
        with open(out / name, "w") as f:
            for r, o in zip(rows, outs):
                c = o.outputs[0]
                f.write(json.dumps({"id": r["id"], "raw": c.text, "n_tokens": len(c.token_ids),
                                    "truncated": c.finish_reason == "length"}) + "\n")
    import torch
    n_trunc = sum(o.outputs[0].finish_reason == "length" for o in list(o1) + list(o2))
    weights_bytes = sum(p.stat().st_size for p in repo.glob("*.safetensors"))
    s1, s2 = t1 / max(1, len(c1)), t2 / max(1, len(c2))
    seq1, seq2 = seq[:min(sequential, len(c1))], seq[min(sequential, len(c1)):]
    res = {
        "repo": str(repo), "yaml": y, "engine_args": {k: v for k, v in engine.items()}, "deviations": deviations,
        "offline": {k: os.environ.get(k) for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HOME")},
        "versions": _versions(), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "n_pass1": len(c1), "n_pass2": len(c2), "truncated": n_trunc, "images": "pad_to_512" if pad else "original",
        "prompts": {"pass1": "prompts.pass1_messages", "pass2": "prompts.pass2_messages(run_official.ordered_fields)"},
        "timing": {"load_s": round(t_load, 1), "pass1_batch_s": round(t1, 2), "pass2_batch_s": round(t2, 2),
                   "pass1_s_per_request_batched": round(s1, 4), "pass2_s_per_request_batched": round(s2, 4),
                   "pass1_s_per_request_sequential": round(sum(seq1) / max(1, len(seq1)), 3),
                   "pass2_s_per_request_sequential": round(sum(seq2) / max(1, len(seq2)), 3)},
        "memory_mib": {"before": mem.baseline, "after_load": after_load, "peak": mem.peak,
                       "peak_minus_before": mem.peak - mem.baseline},
        "parse": parse_rates(p1_rows, raw1, p2_rows, raw2, opened_think=bool(y["enable_thinking"])),
    }
    res["resources"] = {
        "weights_gib": round(weights_bytes / 2**30, 2), "peak_gib": round((mem.peak - mem.baseline) / 1024, 1),
        "gpu_memory_utilization": gpu_mem if gpu_mem is not None else "vLLM default (0.9)", "n_questions": len(c1) + len(c2),
        "s_per_q_batched": round(s1 + s2, 3),
        "s_per_q_sequential": round(res["timing"]["pass1_s_per_request_sequential"]
                                    + res["timing"]["pass2_s_per_request_sequential"], 3)}
    (out / "dry_run.json").write_text(json.dumps(res, indent=2, default=str) + "\n")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Offline vLLM dry run of a submission folder")
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--p1", required=True, type=Path, help="MSV task items (Pass 1)")
    ap.add_argument("--p2", required=True, type=Path, help="MSV metadata items (Pass 2)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--gpu-index", type=int, required=True, help="physical GPU index (for nvidia-smi)")
    ap.add_argument("--gpu-mem", type=float, default=None, help="gpu_memory_utilization (default: vLLM's)")
    ap.add_argument("--sequential", type=int, default=10, help="requests per pass timed one at a time")
    ap.add_argument("--pad", action="store_true", help="pad images to 512 as the paper-era harness did (diagnostic)")
    ap.add_argument("--no-pad", action="store_true", help=argparse.SUPPRESS)    # the default now; kept for old scripts
    ap.add_argument("--gdn-prefill-backend", choices=["triton", "flashinfer", "cutedsl"], default=None)
    a = ap.parse_args(argv)
    if a.pad and a.no_pad:
        ap.error("--pad and --no-pad contradict each other")
    r = run(a.repo, a.p1, a.p2, a.out, a.gpu_index, a.gpu_mem, a.sequential, a.pad, a.gdn_prefill_backend)
    print(json.dumps({k: r[k] for k in ("timing", "memory_mib", "resources", "parse", "truncated", "deviations")},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
