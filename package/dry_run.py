"""Dry run of a submission folder: load it fully offline in vLLM with exactly the mmbu_eval.yaml settings, run Pass 1
and Pass 2 on MSV items (greedy, one generation, no shared context), and measure seconds per question and GPU memory.

- Offline: HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1 and an empty HF_HOME, so every file must come from the folder.
- No telemetry: VLLM_NO_USAGE_STATS=1 and DO_NOT_TRACK=1 are set at import (eval.vllm_env), before vLLM loads (vLLM
  otherwise records every engine start in ~/.config/vllm/usage_stats.json and sends it to stats.vllm.ai).
- Engine (engine_args): dtype, max_model_len, trust_remote_code, model_impl, limit_mm_per_prompt, mm_processor_kwargs
  and tensor_parallel_size from the yaml; everything else at vLLM defaults (the yaml cannot set more).
  gpu_memory_utilization is the organizers' choice; --gpu-mem sets ours. --gdn-prefill-backend is a diagnostic
  override, recorded as a deviation from the yaml settings.
- Decoding: temperature 0, n=1, seed 0, max_tokens = max_new_tokens, chat_template_kwargs enable_thinking from the yaml.
- Requests: exactly what the official-protocol replica sends (eval.harness_replica.run_official): the Pass-1 stand-in
  (prompts.pass1_messages) and the published Pass-2 prompt naming the item's fields in the brief's order
  (prompts.pass2_messages(run_official.ordered_fields(...))), each with the ORIGINAL image (RGB conversion only;
  Submission Guide: "The original image is passed to your processor"). --pad restores the pre-Guide replica
  (pad_to_512), recorded as a deviation (diagnostic only).
- Parsing: the strict official parser (eval.harness_replica.official_parse), with the status of every reply and, for
  Pass 2, of every requested field (ok / unknown / missing / flat_metadata_object ...): a flat Pass-2 object scores 0.
- Memory: peak device memory used (nvidia-smi, polled every 0.25 s) minus the memory in use before the run, and the
  peak of this process tree alone. resources.gpu_memory_utilization is the fraction the engine resolved (read from its
  cache config: vLLM 0.30 defaults to 0.92, 0.34 resolves an unset value to 1.0), never a guess.
- Counting: n_requests = Pass-1 + Pass-2 requests (two per question). Seconds per question = Pass-1 plus Pass-2 seconds
  per request, batched (each pass sent as one batch) and one request at a time (the first --sequential of each pass).
- Environment: the behaviour-relevant VLLM_* variables that were set (env), e.g. VLLM_USE_FLASHINFER_SAMPLER=0 from
  the compat env.sh; never path-like ones.
- Outputs in --out: dry_run.json; preds_p1/p2.jsonl (batched); preds_seq_p1/p2.jsonl (the first --sequential requests
  of each pass again, one at a time), with the batched = one-at-a-time agreement on those requests.

  CUDA_VISIBLE_DEVICES=1 uv run --project envs/compat-vllm030 --no-sync python -m package.dry_run \\
      --repo /home/prachh/work/mmbu/release/rc1_t2_9b --p1 p1.jsonl --p2 p2.jsonl --out <dir> --gpu-index 1
Use a correctly built vLLM env (envs/compat-vllm030 or compat-vllm034, run as package/compat_official.sh does): on this
node envs/train's vLLM 0.19.1 JIT-links FlashInfer's GDN prefill kernel against the system CUDA 11.5 runtime and dies at
the first prefill (/home/prachh/work/mmbu/compat/vllm_matrix_2026-11-26.md; progress.md 2026-11-26).
"""
from __future__ import annotations

import os

os.environ["HF_HUB_OFFLINE"] = "1"          # before any Hugging Face import
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from eval import vllm_env  # noqa: E402,F401  (vLLM usage statistics off; before vLLM is imported)

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402


def apps_memory(text: str, uuid: str, own_pids: set[int]) -> tuple[int, int]:
    """(MiB held by own_pids, MiB held by every other process) on the GPU with this uuid, from the output of
    `nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits`."""
    own = foreign = 0
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3 or parts[0] != uuid:
            continue
        try:
            pid, mib = int(parts[1]), int(parts[2])
        except ValueError:
            continue
        if pid in own_pids:
            own += mib
        else:
            foreign += mib
    return own, foreign


def _own_pids() -> set[int]:
    """This process and all its descendants (the vLLM engine core runs in a child process)."""
    try:
        import psutil
        me = psutil.Process()
        return {me.pid} | {c.pid for c in me.children(recursive=True)}
    except Exception:
        return {os.getpid()}


class GpuPoller:
    """Peak memory on one physical GPU, polled with nvidia-smi every `period` s: the whole device (`peak`, and
    `baseline` at start), this process tree alone (`own_peak`, summed over its compute processes) and every other
    process on that GPU (`foreign_peak`; 0 when the GPU was ours alone during the run)."""

    def __init__(self, index: int, period: float = 0.25):
        self.index, self.period = index, period
        self.uuid = self._smi("-i", str(index), "--query-gpu=uuid", "--format=csv,noheader").strip().splitlines()[0]
        self.peak = self.baseline = self._used()
        self.own_peak = self.foreign_peak = 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    @staticmethod
    def _smi(*args: str) -> str:
        return subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, check=True).stdout

    def _used(self) -> int:
        out = self._smi("-i", str(self.index), "--query-gpu=memory.used", "--format=csv,noheader,nounits")
        return int(out.strip().splitlines()[0])

    def _run(self):
        while not self._stop.is_set():
            try:
                self.peak = max(self.peak, self._used())
                own, foreign = apps_memory(self._smi("--query-compute-apps=gpu_uuid,pid,used_memory",
                                                     "--format=csv,noheader,nounits"), self.uuid.strip(), _own_pids())
                self.own_peak, self.foreign_peak = max(self.own_peak, own), max(self.foreign_peak, foreign)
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
    for p in ("vllm", "transformers", "torch", "tokenizers", "flashinfer-python"):
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    return out


def _load_image(path: str, pad: bool):
    """The original image exactly as run_official.load_image loads it (quarantine guard, RGB conversion only);
    pad=True: the pre-Guide pad_to_512 variant (diagnostic)."""
    from PIL import Image

    from data_engine import guard
    from eval.harness_replica.images import pad_to_512, to_rgb_like_qwen_vl_utils
    guard.assert_not_quarantined(path)
    with Image.open(path) as img:
        img.load()
        return to_rgb_like_qwen_vl_utils(pad_to_512(img) if pad else img)


def build_conversations(p1_rows: list[dict], p2_rows: list[dict], pad: bool = False) -> tuple[list, list]:
    """Official-protocol conversations, as eval.harness_replica.run_official builds them: Pass 1 =
    prompts.pass1_messages, Pass 2 = prompts.pass2_messages with the fields in the brief's order; the image goes first in
    the last user turn. pad=True pads it to 512 (pre-Guide replica) instead of passing the original image."""
    from eval.harness_replica import prompts as P
    from eval.harness_replica.run_official import ordered_fields, with_image
    c1 = [with_image(P.pass1_messages(r["question"], r["task"]), _load_image(r["image"], pad)) for r in p1_rows]
    c2 = [with_image(P.pass2_messages(ordered_fields(r["metadata_gt"])), _load_image(r["image"], pad))
          for r in p2_rows]
    return c1, c2


def engine_args(repo: Path, y: dict, gpu_mem: float | None = None, gdn_prefill_backend: str | None = None,
                template_root: Path | None = None) -> tuple[dict, dict, list[str]]:
    """(vLLM engine kwargs, llm.chat kwargs, deviations) for loading `repo` with exactly the mmbu_eval.yaml settings.
    template_root: folder that a `chat_template: file:<path>` is relative to (default: repo)."""
    engine = dict(model=str(repo), tokenizer=str(repo), dtype=y["dtype"], max_model_len=y["max_model_len"],
                  trust_remote_code=y["trust_remote_code"], model_impl=y["model_impl"],
                  limit_mm_per_prompt=y["limit_mm_per_prompt"], tensor_parallel_size=y["tensor_parallel_size"],
                  seed=0)
    if gpu_mem is not None:          # else vLLM's own default, as an unconfigured harness runs it (0.92 in vLLM 0.30,
        engine["gpu_memory_utilization"] = gpu_mem      # resolved at start-up in 0.34); run() records the resolved value
    if y["mm_processor_kwargs"]:
        engine["mm_processor_kwargs"] = y["mm_processor_kwargs"]
    deviations = []
    if gdn_prefill_backend:
        engine["gdn_prefill_backend"] = gdn_prefill_backend
        deviations.append(f"gdn_prefill_backend={gdn_prefill_backend} (not settable in mmbu_eval.yaml)")
    chat_kw = {"chat_template_kwargs": {"enable_thinking": y["enable_thinking"]}}
    ct = y["chat_template"]
    if isinstance(ct, str) and ct.startswith("file:"):
        chat_kw["chat_template"] = (Path(template_root or repo) / ct[len("file:"):]).read_text()
    elif ct == "organizer_default":
        raise SystemExit("chat_template: organizer_default cannot be reproduced here")
    return engine, chat_kw, deviations


def parse_rates(p1_rows, p1_out, p2_rows, p2_out, opened_think: bool) -> dict:
    """Strict official parse of every reply: counts per status, and for Pass 2 per requested field (a flat object
    without predicted_metadata, a missing field or an 'unknown' value all score 0)."""
    from eval.harness_replica import official_parse as op
    from eval.harness_replica import prompts as P
    from eval.harness_replica.run_official import ordered_fields
    s1 = Counter(op.parse_pass1(o, P.PASS1_ANSWER_KEY, opened_think).status for o in p1_out)
    s2, fields = Counter(), Counter()
    for r, o in zip(p2_rows, p2_out):
        res = op.parse_pass2(o, [k.replace("_", " ") for k in ordered_fields(r["metadata_gt"])], opened_think)
        s2[res.status] += 1
        fields.update(res.field_status.values())
    n_fields = sum(fields.values())
    return {"pass1_parse_ok": s1["ok"], "pass1_n": len(p1_out), "pass2_parse_ok": s2["ok"], "pass2_n": len(p2_out),
            "pass1_status": dict(s1), "pass2_status": dict(s2),
            "pass2_fields": {"requested": n_fields, "ok": fields["ok"], "unknown": fields["unknown"],
                             "missing": fields["missing"], "ok_fraction": fields["ok"] / n_fields if n_fields else None,
                             "by_status": dict(sorted(fields.items()))}}


def engine_memory_settings(llm) -> dict:
    """The engine's effective gpu_memory_utilization (vLLM 0.30 defaults to 0.92; 0.34 sizes an extensible KV cache
    from the memory left after warm-up and resolves an unset value to 1.0) and whether the extensible KV cache is on."""
    try:
        cc = llm.llm_engine.vllm_config.cache_config
    except AttributeError:
        return {}
    util = getattr(cc, "resolved_gpu_memory_utilization", None)
    return {"gpu_memory_utilization": util if util is not None else getattr(cc, "gpu_memory_utilization", None),
            "extensible_kv_cache": getattr(cc, "enable_extensible_kv_cache", None)}


RECORDED_ENV = ("VLLM_USE_FLASHINFER_SAMPLER", "VLLM_ATTENTION_BACKEND", "VLLM_USE_V1", "VLLM_ENABLE_V1_MULTIPROCESSING",
                "VLLM_USE_TRITON_FLASH_ATTN", "VLLM_NO_USAGE_STATS", "DO_NOT_TRACK", "VLLM_DO_NOT_TRACK")


def recorded_env() -> dict:
    """The behaviour-relevant environment variables that are set (no paths: nothing here may leak a local path)."""
    return {k: os.environ[k] for k in RECORDED_ENV if k in os.environ}


def resources_summary(weights_bytes: int, memory_mib: dict, engine_memory: dict, gpu_mem: float | None, n1: int,
                      n2: int, timing: dict) -> dict:
    """The dry run's headline numbers for MMBU_EVAL.md. gpu_memory_utilization: the fraction the engine resolved
    (engine_memory_settings), set by --gpu-mem or vLLM's default; None if the engine's cache config was unreadable.
    A question is one Pass-1 plus one Pass-2 request, so its seconds add the two passes' seconds per request."""
    util = engine_memory.get("gpu_memory_utilization")
    return {"weights_gib": round(weights_bytes / 2**30, 2), "peak_gib": round(memory_mib["peak_minus_before"] / 1024, 1),
            "own_processes_peak_gib": round(memory_mib["own_processes_peak"] / 1024, 1),
            "gpu_memory_utilization": util if util is not None else gpu_mem,
            "gpu_memory_utilization_set_by": "--gpu-mem" if gpu_mem is not None else "vLLM default",
            "n_pass1_requests": n1, "n_pass2_requests": n2, "n_requests": n1 + n2,
            "s_per_q_batched": round(timing["pass1_s_per_request_batched"] + timing["pass2_s_per_request_batched"], 3),
            "s_per_q_sequential": round(timing["pass1_s_per_request_sequential"]
                                        + timing["pass2_s_per_request_sequential"], 3)}


def agreement(a: list[str], b: list[str]) -> str:
    """'k/n': how many of the first n = min(len) replies are identical."""
    n = min(len(a), len(b))
    return f"{sum(x == y for x, y in zip(a[:n], b[:n]))}/{n}"


def _write_preds(path: Path, rows: list[dict], outs) -> None:
    with open(path, "w") as f:
        for r, o in zip(rows, outs):
            c = o.outputs[0]
            f.write(json.dumps({"id": r["id"], "raw": c.text, "n_tokens": len(c.token_ids),
                                "truncated": c.finish_reason == "length"}) + "\n")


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
    engine, chat_kw, deviations = engine_args(repo, y, gpu_mem, gdn_prefill_backend)
    if pad:
        deviations.append("images padded to 512 (pad_to_512, pre-Guide replica); the Guide passes the original image")

    from vllm import LLM, SamplingParams
    sp = SamplingParams(temperature=0.0, max_tokens=y["max_new_tokens"], n=1, seed=0)

    with GpuPoller(gpu_index) as mem:
        t0 = time.time()
        llm = LLM(**engine)
        t_load = time.time() - t0
        after_load = mem._used()
        mem_settings = engine_memory_settings(llm)
        t0 = time.time()
        o1 = llm.chat(c1, sp, **chat_kw)
        t1 = time.time() - t0
        t0 = time.time()
        o2 = llm.chat(c2, sp, **chat_kw)
        t2 = time.time() - t0
        seq = {1: ([], []), 2: ([], [])}             # pass -> (outputs, seconds)
        for p, convs in ((1, c1[:sequential]), (2, c2[:sequential])):
            for conv in convs:
                t0 = time.time()
                seq[p][0].append(llm.chat([conv], sp, use_tqdm=False, **chat_kw)[0])
                seq[p][1].append(time.time() - t0)
    _write_preds(out / "preds_p1.jsonl", p1_rows, o1)
    _write_preds(out / "preds_p2.jsonl", p2_rows, o2)
    _write_preds(out / "preds_seq_p1.jsonl", p1_rows, seq[1][0])
    _write_preds(out / "preds_seq_p2.jsonl", p2_rows, seq[2][0])
    raw1 = [o.outputs[0].text for o in o1]
    raw2 = [o.outputs[0].text for o in o2]
    import torch
    n_trunc = sum(o.outputs[0].finish_reason == "length" for o in list(o1) + list(o2))
    weights_bytes = sum(p.stat().st_size for p in repo.glob("*.safetensors"))
    s1, s2 = t1 / max(1, len(c1)), t2 / max(1, len(c2))
    seq1, seq2 = seq[1][1], seq[2][1]
    res = {
        "repo": str(repo), "yaml": y, "engine_args": {k: v for k, v in engine.items()}, "deviations": deviations,
        "images": "pad_to_512" if pad else "original",
        "prompts": {"pass1": "prompts.pass1_messages", "pass2": "prompts.pass2_messages(run_official.ordered_fields)"},
        "offline": {k: os.environ.get(k) for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HOME")},
        "env": recorded_env(),
        "versions": _versions(), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "n_pass1": len(c1), "n_pass2": len(c2), "truncated": n_trunc,
        "timing": {"load_s": round(t_load, 1), "pass1_batch_s": round(t1, 2), "pass2_batch_s": round(t2, 2),
                   "pass1_s_per_request_batched": round(s1, 4), "pass2_s_per_request_batched": round(s2, 4),
                   "pass1_s_per_request_sequential": round(sum(seq1) / max(1, len(seq1)), 3),
                   "pass2_s_per_request_sequential": round(sum(seq2) / max(1, len(seq2)), 3),
                   "pass1_s_per_request_sequential_max": round(max(seq1, default=0), 3),
                   "pass2_s_per_request_sequential_max": round(max(seq2, default=0), 3)},
        "sequential": {"n_pass1": len(seq1), "n_pass2": len(seq2),
                       "batched_equals_one_at_a_time_pass1": agreement(raw1, [o.outputs[0].text for o in seq[1][0]]),
                       "batched_equals_one_at_a_time_pass2": agreement(raw2, [o.outputs[0].text for o in seq[2][0]])},
        "memory_mib": {"before": mem.baseline, "after_load": after_load, "peak": mem.peak,
                       "peak_minus_before": mem.peak - mem.baseline, "own_processes_peak": mem.own_peak,
                       "other_processes_peak": mem.foreign_peak},
        "engine_memory": mem_settings,
        "parse": parse_rates(p1_rows, raw1, p2_rows, raw2, opened_think=bool(y["enable_thinking"])),
    }
    res["resources"] = resources_summary(weights_bytes, res["memory_mib"], mem_settings, gpu_mem, len(c1), len(c2),
                                         res["timing"])
    (out / "dry_run.json").write_text(json.dumps(res, indent=2, default=str) + "\n")
    try:  # shut the engine-core subprocess down explicitly so its GPU memory is released at once
        llm.llm_engine.engine_core.shutdown()
    except Exception:
        pass
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Offline vLLM dry run of a submission folder")
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--p1", required=True, type=Path, help="MSV task items (Pass 1)")
    ap.add_argument("--p2", required=True, type=Path, help="MSV metadata items (Pass 2)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--gpu-index", type=int, required=True, help="physical GPU index (for nvidia-smi)")
    ap.add_argument("--gpu-mem", type=float, default=None, help="gpu_memory_utilization (default: vLLM's)")
    ap.add_argument("--sequential", type=int, default=10, help="requests per pass re-run one at a time")
    ap.add_argument("--pad", action="store_true", help="pad images to 512 (pre-Guide replica; a deviation)")
    ap.add_argument("--no-pad", action="store_true", help="original image (the default; accepted for old scripts)")
    ap.add_argument("--gdn-prefill-backend", choices=["triton", "flashinfer", "cutedsl"], default=None)
    from eval.msv import add_non_selection_arg, resolve  # MSV items: filtered files only (refused otherwise)
    add_non_selection_arg(ap)
    a = ap.parse_args(argv)
    if a.pad and a.no_pad:
        ap.error("--pad and --no-pad contradict each other")
    a.p1, a.p2 = resolve(a.p1, non_selection=a.non_selection), resolve(a.p2, non_selection=a.non_selection)
    r = run(a.repo, a.p1, a.p2, a.out, a.gpu_index, a.gpu_mem, a.sequential, a.pad, a.gdn_prefill_backend)
    print(json.dumps({k: r[k] for k in ("timing", "memory_mib", "engine_memory", "resources", "parse", "sequential",
                                        "truncated", "deviations", "images")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
