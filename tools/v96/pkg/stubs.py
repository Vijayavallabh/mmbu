"""TEST mode only: writes what vLLM runs and the Hub would leave behind, with fake content (stubs.sh calls it with the
arguments of the real command). land <package> <head.json> makes the fake Hub head hold the package."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

if os.environ.get("V96_TEST") != "1":
    sys.exit("TEST mode only")
VERSIONS = {"vllm": "0.32.0", "transformers": "5.19.0", "torch": "2.13.0", "tokenizers": "0.23.3"}
REPLY = json.dumps({"final_answer": "fake", "rationale": "fake"})
RULE = "f" * 64
rows = lambda n: "".join(json.dumps({"id": f"i{k}", "pass": 1, "raw": REPLY, "ids": [1, 2], "finish_reason": "stop",
                                     "n_tokens": 9, "truncated": False}) + "\n" for k in range(n))


def dry_run(a) -> None:
    from tests.test_submission import _dry
    run = _dry(versions=VERSIONS, parse={"pass1_parse_ok": 1000, "pass2_parse_ok": 600}, truncated=0)
    if a.gpu_mem:
        run["engine_args"]["gpu_memory_utilization"] = float(a.gpu_mem)
        run["resources"] |= {"gpu_memory_utilization": float(a.gpu_mem), "gpu_memory_utilization_set_by": "us"}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "dry_run.json").write_text(json.dumps(run))
    for f in ("preds_p1", "preds_p2", "preds_seq_p1", "preds_seq_p2"):
        (out / f"{f}.jsonl").write_text(rows(3))


def identity(a) -> None:
    Path(a.out).write_text(rows(3))


def large_images(a) -> None:
    img = [{"name": n, "width": 4096, "height": 4096, "megapixels": 16.8, "resized_width": 4096, "resized_height": 4096,
            "visual_tokens": 16384} for n in ("a", "b", "c")]
    single = [{"image": i["name"], "pass": p, "prompt_tokens": 17000, "seconds": 1.0, "accepted": True, "finish_reason": "stop",
               "parse_status": "ok", "reply": REPLY} for i in img for p in (1, 2)]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "large_images.json").write_text(json.dumps({
        "errors": [], "batch": {"all_accepted": True, "finish_reasons": ["stop"] * 6}, "single": single, "images": img,
        "yaml": {"max_model_len": 32768}, "engine_memory": {"gpu_memory_utilization": 0.92}, "gpu": "fake GPU",
        "memory_mib": {"peak_minus_before": 70000}, "versions": VERSIONS}))
    print("GPU KV cache size: 100,000 tokens\nMaximum concurrency for 32,768 tokens per request: 3.05x")


def dev_doc(weights: dict, ycfg: dict) -> dict:
    """A made-up dev_examples.json (no dev item)."""
    from tests.test_submission_final import _doc
    d = _doc(weights, ycfg)
    d["selection"] |= {"rule_sha256": RULE, "order_salt": "salt", "probed": 9, "stable": 9, "batched_equals_one_at_a_time": 9,
                       "ended_on_stop": 9}
    for e in d["examples"]:
        e["order_key"] = hashlib.sha256(("salt" + e["dev_item_id"]).encode()).hexdigest()
    return d


def dev_examples(a) -> None:
    import yaml
    from package.submission import weights_sha256
    Path(a.out).write_text(json.dumps(dev_doc(weights_sha256(Path(a.repo)), yaml.safe_load((Path(a.repo) / "mmbu_eval.yaml").read_text()))))


def head_of(d: Path) -> dict:
    """A fake Hub head that holds exactly this folder: weights as LFS files, the rest as git blobs."""
    files = {".gitattributes": {"lfs": None, "blob_id": "0" * 40}}
    for p in d.iterdir():
        b = p.read_bytes()
        files[p.name] = {"lfs": {"sha256": hashlib.sha256(b).hexdigest(), "size": len(b)} if p.suffix == ".safetensors" else None,
                         "blob_id": hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()}
    return {"test": True, "exists": True, "private": True, "head": hashlib.sha1(str(d).encode()).hexdigest(), "files": files}


def main() -> None:
    v = sys.argv[1:]
    if v[0] == "land":
        Path(v[2]).write_text(json.dumps(head_of(Path(v[1]))))
        return
    what, rest = (v[1], v[2:]) if v[0] == "-m" else (Path(v[0]).name, v[1:])
    ap = argparse.ArgumentParser()
    for k in ("repo", "out", "gpu-mem"):
        ap.add_argument(f"--{k}")
    a, _ = ap.parse_known_args(rest)
    {"package.dry_run": dry_run, "package.identity_check": identity, "large_images.py": large_images,
     "eval.harness_replica.sanity.dev_examples": dev_examples}[what](a)


if __name__ == "__main__":
    main()
