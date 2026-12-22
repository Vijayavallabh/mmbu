"""The scoring wrapper for the Track-2 27B (docs/overhaul_addendum_t2_27b_2026-12-22.md, LA-3): run_official and dev_score
exactly as they are in eval/, with three engine settings of vLLM changed, because the defaults do not fit a 27B beside our
1.6 GB reservation (scratch/larger_models/plan_work/v2/memtest, measured 2026-12-22):

    max_num_seqs 256, gpu_memory_utilization 0.89, compilation_config max_cudagraph_capture_size 256

Everything else (prompts, images, greedy decoding, 4,096 new tokens, 16,384 context, parser, judge) is eval/'s own code,
imported and not copied. The same wrapper serves both stock models and every 27B, on GPUs 3-6 and on GPU 0.

    cd <code> && source envs/train/env.sh && CUDA_VISIBLE_DEVICES=<g> uv run --project envs/train --no-sync python \\
        -m tools.t2_27b.engine27 --thinking off --record R.json run_official --model M --items I --out O [--meta-items .. --meta-out ..]
        -m tools.t2_27b.engine27 --thinking on  --record R.json dev_score --snapshot C infer --model M --run N --passes 1

- --thinking is what the model's own template must do when nothing is passed; it is checked after loading, before any item.
- --record gets the settings that the engine was really given; the gate reads it.
- A GPU without room for exactly 0.89 is refused; eval.gpu_mem would lower the value silently.
- dev_score's judge, judge-meta and score steps load no candidate: they run here unchanged (the judge keeps its own settings).
- --rehearsal-root DIR (rehearsal only): dev_score reads made-up records from DIR instead of its own folder.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from eval import vllm_env  # noqa: F401  (vLLM usage statistics off; before vLLM is imported)

GPU_MEM = 0.89
MAX_NUM_SEQS = 256
CAPTURE = 256
SETTINGS = {"max_num_seqs": MAX_NUM_SEQS, "gpu_memory_utilization": GPU_MEM,
            "compilation_config": {"max_cudagraph_capture_size": CAPTURE}}
REHEARSAL_AREA = Path("/home/prachh/work/mmbu/scratch/larger_models/judge27/rehearsal")
OFF_TAIL, ON_TAIL = "<think>\n\n</think>\n\n", "<think>\n"


def mode_problem(tok, thinking: str) -> str | None:
    """What the template really does when enable_thinking is not passed (the harness never passes it)."""
    text = tok.apply_chat_template([{"role": "user", "content": "Question?"}], tokenize=False, add_generation_prompt=True)
    if thinking == "off":
        if not text.endswith(OFF_TAIL):
            return "the template does not end in a closed think block: thinking is not off"
        if text.count("<|im_start|>") != 2 or not text.startswith("<|im_start|>user"):
            return "the template adds a message of its own (such as the 'xhigh' reasoning message)"
    elif not text.endswith(ON_TAIL):
        return "the template does not open a think block: thinking is not on"
    return None


def wrap(real, record: Path, thinking: str):
    """vllm.LLM with the three settings; refuses anything that would make them differ between two runs."""
    def LLM(*args, **kw):
        used = kw.get("gpu_memory_utilization")
        if used != GPU_MEM:
            raise SystemExit(f"engine27: refused: this GPU has no room for gpu_memory_utilization {GPU_MEM} (it would be {used})")
        clash = sorted({"max_num_seqs", "compilation_config"} & set(kw))
        if clash:
            raise SystemExit(f"engine27: refused: eval/ sets {clash} itself")
        full = {**kw, "max_num_seqs": MAX_NUM_SEQS, "compilation_config": dict(SETTINGS["compilation_config"])}
        t = time.time()
        llm = real(*args, **full)
        bad = mode_problem(llm.get_tokenizer(), thinking)
        if bad:
            raise SystemExit(f"engine27: refused: {kw.get('model')}: {bad}")
        import vllm
        rec = {"model": kw.get("model"), "thinking": thinking, "engine": {k: full[k] for k in sorted(full) if k != "model"},
               "changed": SETTINGS, "vllm": vllm.__version__, "load_s": round(time.time() - t),
               "wrapper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
               "at": dt.datetime.now().astimezone().isoformat(timespec="seconds")}
        record.parent.mkdir(parents=True, exist_ok=True)
        tmp = record.with_name(record.name + ".tmp")
        tmp.write_text(json.dumps(rec, indent=1) + "\n")
        os.replace(tmp, record)
        return llm
    return LLM


def install(record: Path, thinking: str) -> None:
    """eval/'s load_llm takes `LLM` from the vllm module when it is called, so replacing that name is enough."""
    import vllm
    from vllm import LLM as real
    vllm.LLM = wrap(real, record, thinking)


def rehearsal(root: Path) -> None:
    """dev_score on made-up records: every path of it moves to root; only inside the rehearsal folder."""
    from eval.harness_replica.sanity import dev_score as ds
    root = root.resolve()
    if not root.is_relative_to(REHEARSAL_AREA) or root == REHEARSAL_AREA:
        raise SystemExit(f"engine27: refused: --rehearsal-root must be a folder in {REHEARSAL_AREA}")
    ds.DEV, ds.ROOT, ds.RUNS, ds.SCORES = root, root / ds.LIVE, root / "runs", root / "scores"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument("--thinking", choices=("on", "off"))
    ap.add_argument("--record", type=Path)
    ap.add_argument("--rehearsal-root", type=Path)
    ap.add_argument("tool", choices=("run_official", "dev_score"))
    ap.add_argument("args", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    bad = [x for x in a.args if x.startswith(("--g", "--si", "--l"))]
    if bad:
        raise SystemExit(f"engine27: refused: {bad[0]} is not for the caller to set")
    loads = a.tool == "run_official" or "infer" in a.args
    if loads:
        if not a.thinking or not a.record:
            raise SystemExit("engine27: refused: --thinking and --record are needed when a model is loaded")
        a.args += ["--gpu-mem", str(GPU_MEM)]
        install(a.record, a.thinking)
    if a.tool == "run_official":
        if a.rehearsal_root:
            raise SystemExit("engine27: refused: --rehearsal-root is for dev_score")
        from eval.harness_replica import run_official
        sys.argv = ["run_official", *a.args]
        run_official.main()
        return 0
    from eval.harness_replica.sanity import dev_score
    if a.rehearsal_root:
        if "--snapshot" in a.args:
            raise SystemExit("engine27: refused: a rehearsal has no snapshot")
        rehearsal(a.rehearsal_root)
    elif "--snapshot" not in a.args:
        raise SystemExit("engine27: refused: dev_score needs --snapshot (the pinned dev revision)")
    return dev_score.main(a.args)


if __name__ == "__main__":
    sys.exit(main())
