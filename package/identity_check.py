"""Do the packaged weights reproduce the export? Identity check for release candidates (MMBU_PLAN.md WS5).

  # 1. files (CPU, main env): weight shards by sha256 (tensor by tensor when a shard was rewritten, e.g. --cast-fp32),
  #    then the repo files (config, generation config, tokenizer, processor, template, index, base licence); --export
  #    may also be an earlier submission folder (e.g. rc1 against rc1b). A package keeps the base model's LICENSE as
  #    LICENSE.base-model (its LICENSE is CC BY-NC-SA 4.0), so the export's LICENSE is compared with that file.
  uv run python -m package.identity_check files --export <export_dir> --repo <submission_dir> --out files.json
  # 2. one request at a time, greedy, for each folder, with the submission's mmbu_eval.yaml engine settings, in a
  #    correctly built vLLM env (the caller pins the GPU), both staged under ONE path (--stage-dir, see below)
  CUDA_VISIBLE_DEVICES=1 uv run --project envs/compat-vllm030 --no-sync python -m package.identity_check run \\
      --model <submission_dir> --yaml <submission_dir>/mmbu_eval.yaml --p1 p1.jsonl --p2 p2.jsonl --out repo.jsonl \\
      --stage-dir <scratch>/stage
  ...                                                 run --model <export_dir> ... --out export.jsonl --stage-dir <same>
  #    a package with a reduced vocabulary against its UNTRIMMED export: add --remap <trimmed export>/vocab_remap.json
  #    to the package's run (see --remap below)
  # 3. compare (any env)
  uv run python -m package.identity_check compare --a export.jsonl --b repo.jsonl --out compare.json

`run` builds the dry run's conversations (package.dry_run.build_conversations: Pass-1 replica prompt, published Pass-2
prompt, original image) and the dry run's engine (package.dry_run.engine_args), then sends one request at a time, so
batch composition cannot change the numerics. It records each reply, its token ids and the top-k logprobs of every
step. `compare` reports, per pass, how many replies have identical token ids and identical text, and for each
divergence the step, both tokens and each run's top-1/top-2 logprob margin (near-ties flip under numerical noise).

--remap: a package with a reduced vocabulary (train.trim_vocab) numbers its tokens 0..kept-1, so its token ids differ
from the untrimmed export's for every token after the first removed one. To compare the package with the UNTRIMMED
export, run the package with --remap <trimmed export>/vocab_remap.json: its reply and top-k token ids are then recorded
as the source ids (as train.trim_vocab greedy --remap does), and a remap whose size is not the model's vocab_size is
refused. Each run records the token-id space of its ids in <out stem>.run.json (`token_id_space`: the remap's source
rows, else the model's vocab_size), and `compare` refuses two runs whose recorded id spaces differ.

--stage-dir: vLLM keys its torch.compile cache (and FlashInfer's autotune cache) by the model path, so two
byte-identical folders at different paths are compiled separately, and Inductor's benchmarked kernel choices can then
differ by a BF16 step at exact logit ties (rc1_t2_9b, 2026-12-01: 447/600 identical replies from separate paths,
600/600 from one path). With --stage-dir the folder's files are symlinked into <stage-dir>/model, which is emptied
first, and vLLM loads from there; give both runs the same stage dir.
Never pass dev items (data_engine.guard refuses quarantined image paths). Nothing is downloaded or uploaded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from eval import vllm_env  # noqa: F401  (vLLM usage statistics off at import, before run() loads vLLM)

REPO_FILES = ("config.json", "generation_config.json", "model.safetensors.index.json", "tokenizer.json",
              "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja", "chat_template.json",
              "special_tokens_map.json", "added_tokens.json", "preprocessor_config.json",
              "video_preprocessor_config.json", "processor_config.json", "LICENSE", "LICENSE.base-model")
BASE_LICENSE = "LICENSE.base-model"     # package.submission keeps the base model's LICENSE under this name
SAME = ("byte-identical", "same JSON content (formatting differs)")


def sha256(path: Path, chunk: int = 64 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


def _tensor_digests(folder: Path) -> dict[str, tuple[str, list, str]]:
    """name -> (dtype, shape, sha256 of the tensor's bytes), over every safetensors file of a folder."""
    from package.safetensors_io import iter_tensors
    out = {}
    for name, dtype, shape, fp, s, e in iter_tensors(sorted(folder.glob("*.safetensors"))):
        h = hashlib.sha256()
        with open(fp, "rb") as f:
            f.seek(s)
            left = e - s
            while left:
                b = f.read(min(left, 64 << 20))
                if not b:
                    raise OSError(f"short read in {fp} ({name})")
                h.update(b)
                left -= len(b)
        out[name] = (dtype, list(shape), h.hexdigest())
    return out


def compare_tensors(export: Path, repo: Path) -> dict:
    """Tensor-by-tensor comparison (names, dtypes, shapes, bytes) of two folders' weights."""
    a, b = _tensor_digests(export), _tensor_digests(repo)
    common = sorted(set(a) & set(b))
    changed = [n for n in common if a[n] != b[n]]
    return {"n_export": len(a), "n_repo": len(b), "only_export": sorted(set(a) - set(b)),
            "only_repo": sorted(set(b) - set(a)), "identical": len(common) - len(changed),
            "different": [{"name": n, "export": list(a[n][:2]), "repo": list(b[n][:2])} for n in changed]}


def compare_files(export: Path, repo: Path, tensors: bool = False) -> dict:
    """Weight shards by sha256 (tensor by tensor when they differ or tensors=True) and the repo files."""
    export, repo = Path(export), Path(repo)
    names = sorted({p.name for p in export.glob("*.safetensors")} | {p.name for p in repo.glob("*.safetensors")})
    shards = {}
    for n in names:
        a, b = export / n, repo / n
        da = sha256(a) if a.exists() else None
        db = sha256(b) if b.exists() else None
        shards[n] = {"export": da, "repo": db, "identical": da is not None and da == db}
    weights_identical = bool(shards) and all(v["identical"] for v in shards.values())
    files = {}
    # An export (or an older package) has the base model's licence as LICENSE; a package built since the licence
    # decision (MMBU_PLAN.md 12.4b item 8) keeps it as LICENSE.base-model and has the CC BY-NC-SA 4.0 text as LICENSE.
    mapped = (repo / BASE_LICENSE).exists() and not (export / BASE_LICENSE).exists()
    for n in REPO_FILES:
        if mapped and n == BASE_LICENSE:
            continue
        a, b = export / n, repo / (BASE_LICENSE if mapped and n == "LICENSE" else n)
        if not a.exists() and not b.exists():
            continue
        if not (a.exists() and b.exists()):
            files[n] = "only in the export" if a.exists() else "only in the submission"
        elif a.read_bytes() == b.read_bytes():
            files[n] = "byte-identical"
        elif n.endswith(".json") and _json_or_none(a) is not None and _json_or_none(a) == _json_or_none(b):
            files[n] = "same JSON content (formatting differs)"
        else:
            files[n] = "different"
        if b.name != n:
            files[n] += f" (submission file {b.name})"
    res = {"export": str(export), "repo": str(repo), "shards": shards, "weights_byte_identical": weights_identical,
           "files": files}
    if tensors or not weights_identical:
        res["tensors"] = compare_tensors(export, repo)
    t = res.get("tensors")
    res["weights_ok"] = weights_identical or bool(
        t and t["n_export"] and not t["different"] and not t["only_export"] and not t["only_repo"])
    res["files_ok"] = all(v.startswith(SAME) for v in files.values())
    res["ok"] = res["weights_ok"] and res["files_ok"]
    return res


def _json_or_none(p: Path):
    try:
        return json.loads(p.read_text())
    except (ValueError, OSError):
        return None


# ------------------------------------------------------------------------------------------------------ generation
def stage(model: Path, stage_dir: Path) -> Path:
    """Symlink every file of `model` into <stage_dir>/model (emptied first; only symlinks are ever removed there) and
    return that path, so runs of different folders load from one path (see --stage-dir)."""
    dst = Path(stage_dir) / "model"
    dst.mkdir(parents=True, exist_ok=True)
    for p in dst.iterdir():
        if not p.is_symlink():
            raise SystemExit(f"{dst} holds a non-symlink entry {p.name}; use an empty stage dir")
        p.unlink()
    for p in sorted(Path(model).iterdir()):
        if p.is_file():
            (dst / p.name).symlink_to(p.resolve())
    return dst


def config_vocab_size(folder: Path) -> int | None:
    """vocab_size of a model folder's config.json (text_config first, as for Qwen3.5), or None."""
    try:
        cfg = json.loads((Path(folder) / "config.json").read_text())
    except (OSError, ValueError):
        return None
    vs = (cfg.get("text_config") or {}).get("vocab_size", cfg.get("vocab_size"))
    return vs if isinstance(vs, int) and not isinstance(vs, bool) else None


def load_remap(path: Path, vocab_size: int | None) -> tuple[list[int], int]:
    """(keep, source rows) of a train.trim_vocab vocab_remap.json: keep[new id] = source id. Refused when the remap does
    not map exactly the model's vocab_size ids (the remap of another trim) or the model's size is unknown."""
    doc = json.loads(Path(path).read_text())
    keep = doc.get("keep") if isinstance(doc, dict) else None
    if not (isinstance(keep, list) and keep and all(isinstance(t, int) and not isinstance(t, bool) and t >= 0
                                                    for t in keep)):
        raise SystemExit(f"--remap {path}: no `keep` list of token ids (not a train.trim_vocab vocab_remap.json)")
    if vocab_size is None:
        raise SystemExit(f"--remap {path}: the model's config.json gives no vocab_size to check the remap against")
    if len(keep) != vocab_size:
        raise SystemExit(f"--remap {path}: it maps {len(keep):,} token ids, but the model's vocab_size is "
                         f"{vocab_size:,}; it belongs to another trim")
    rows = doc.get("source_rows")
    rows = rows if isinstance(rows, int) and not isinstance(rows, bool) else max(keep) + 1
    if max(keep) >= rows:
        raise SystemExit(f"--remap {path}: source id {max(keep)} outside its {rows:,} source rows")
    return keep, rows


def to_source_ids(ids: list[int], top: list, keep: list[int] | None) -> tuple[list[int], list]:
    """A reply's token ids and top-k entries ([[id, logprob], ...] per step) in source ids (unchanged without keep)."""
    if keep is None:
        return list(ids), top
    return [keep[t] for t in ids], [[[keep[t], lp] for t, lp in step] for step in top]


def run_record_path(out: Path) -> Path:
    """The run record `run` writes next to its output: <out stem>.run.json."""
    return Path(out).parent / (Path(out).stem + ".run.json")


def run(model: Path, yaml_path: Path, p1: Path | None, p2: Path | None, out: Path, gpu_mem: float | None,
        logprobs: int = 5, pad: bool = False, stage_dir: Path | None = None, remap: Path | None = None) -> dict:
    """One request at a time, greedy, official-protocol conversations, the yaml's engine settings; fully offline.
    remap: vocab_remap.json of a trimmed model; token ids are then recorded as source ids (module docstring)."""
    source = Path(model)
    vocab_size = config_vocab_size(source)
    keep, id_rows = load_remap(remap, vocab_size) if remap is not None else (None, vocab_size)
    if stage_dir is not None:
        model = stage(source, stage_dir)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import yaml

    from package.dry_run import build_conversations, engine_args

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    home = out.parent / "empty_hf_home"
    home.mkdir(exist_ok=True)
    os.environ["HF_HOME"] = str(home)
    os.environ.pop("HF_TOKEN", None)
    y = yaml.safe_load(Path(yaml_path).read_text())
    p1_rows = [json.loads(l) for l in open(p1)] if p1 else []
    p2_rows = [json.loads(l) for l in open(p2)] if p2 else []
    c1, c2 = build_conversations(p1_rows, p2_rows, pad)
    engine, chat_kw, deviations = engine_args(Path(model), y, gpu_mem, template_root=Path(yaml_path).parent)
    if pad:
        deviations.append("images padded to 512 (pad_to_512, pre-Guide replica); the Guide passes the original image")
    from vllm import LLM, SamplingParams
    sp = SamplingParams(temperature=0.0, max_tokens=y["max_new_tokens"], n=1, seed=0, logprobs=logprobs)
    t0 = time.time()
    llm = LLM(**engine)
    load_s = time.time() - t0
    n, t0 = 0, time.time()
    with open(out, "w") as f:
        for pass_, rows, convs in ((1, p1_rows, c1), (2, p2_rows, c2)):
            for r, conv in zip(rows, convs):
                c = llm.chat([conv], sp, use_tqdm=False, **chat_kw)[0].outputs[0]
                top = [[[t, round(lp.logprob, 6)] for t, lp in sorted(step.items(), key=lambda kv: kv[1].rank)]
                       for step in (c.logprobs or [])]
                ids, top = to_source_ids(list(c.token_ids), top, keep)
                f.write(json.dumps({"id": r["id"], "pass": pass_, "raw": c.text, "ids": ids, "top": top,
                                    "finish_reason": c.finish_reason}) + "\n")
                n += 1
    res = {"model": str(source), "loaded_from": str(model), "yaml": str(yaml_path), "engine_args": engine,
           "deviations": deviations, "n": n, "load_s": round(load_s, 1), "gen_s": round(time.time() - t0, 1),
           "out": str(out), "vocab_size": vocab_size, "remap": str(remap) if remap is not None else None,
           "token_id_space": id_rows}
    run_record_path(out).write_text(json.dumps(res, indent=2, default=str) + "\n")
    try:  # shut the engine-core subprocess down explicitly so its GPU memory is released at once
        llm.llm_engine.engine_core.shutdown()
    except Exception:
        pass
    return res


# ------------------------------------------------------------------------------------------------------- compare
def _margin(top: list, step: int) -> float | None:
    if step < len(top) and len(top[step]) >= 2:
        return round(top[step][0][1] - top[step][1][1], 6)
    return None


def compare_runs(a_rows: list[dict], b_rows: list[dict], max_examples: int = 20) -> dict:
    """Per pass: replies with identical token ids / identical text; each divergence's step, tokens and margins."""
    a = {(r["pass"], r["id"]): r for r in a_rows}
    b = {(r["pass"], r["id"]): r for r in b_rows}
    out = {"passes": {}, "divergences": [], "missing_in_b": sorted(f"{p}:{i}" for p, i in set(a) - set(b)),
           "missing_in_a": sorted(f"{p}:{i}" for p, i in set(b) - set(a))}
    for key in sorted(set(a) & set(b), key=lambda k: (k[0], k[1])):
        x, y = a[key], b[key]
        s = out["passes"].setdefault(str(key[0]), {"compared": 0, "identical_ids": 0, "identical_text": 0})
        s["compared"] += 1
        s["identical_text"] += x["raw"] == y["raw"]
        if x["ids"] == y["ids"]:
            s["identical_ids"] += 1
            continue
        k = next((j for j in range(min(len(x["ids"]), len(y["ids"]))) if x["ids"][j] != y["ids"][j]),
                 min(len(x["ids"]), len(y["ids"])))
        out["divergences"].append({
            "pass": key[0], "id": key[1], "step": k,
            "a_token": x["ids"][k] if k < len(x["ids"]) else None, "b_token": y["ids"][k] if k < len(y["ids"]) else None,
            "a_margin": _margin(x.get("top") or [], k), "b_margin": _margin(y.get("top") or [], k)})
    out["n_divergences"] = len(out["divergences"])
    out["divergences"] = out["divergences"][:max_examples]
    out["ok"] = out["n_divergences"] == 0 and not out["missing_in_b"] and not out["missing_in_a"] \
        and bool(out["passes"])
    return out


def id_space(path: Path) -> int | None:
    """The token-id space recorded by `run` for an output file (its <stem>.run.json), or None for a run without that
    record (older runs, other tools)."""
    rec = run_record_path(path)
    try:
        v = json.loads(rec.read_text()).get("token_id_space")
    except (OSError, ValueError, AttributeError):
        return None
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def check_id_spaces(a: Path, b: Path) -> dict:
    """Refuse to compare two runs whose recorded token-id spaces differ (e.g. a trimmed package run without --remap
    against its untrimmed export: every token after the first removed id would count as a divergence)."""
    sa, sb = id_space(a), id_space(b)
    if sa is not None and sb is not None and sa != sb:
        raise SystemExit(f"{a} and {b} record token ids of different vocabularies ({sa:,} vs {sb:,} ids): run the "
                         "trimmed model with --remap <its vocab_remap.json> so that both runs record source ids")
    return {"a": sa, "b": sb, "checked": sa is not None and sb is not None}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("files")
    f.add_argument("--export", required=True, type=Path)
    f.add_argument("--repo", required=True, type=Path)
    f.add_argument("--tensors", action="store_true", help="also compare tensor by tensor when the shards are identical")
    f.add_argument("--out", type=Path, default=None)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True, type=Path, help="export or submission folder")
    r.add_argument("--yaml", required=True, type=Path, help="the submission's mmbu_eval.yaml (engine settings)")
    r.add_argument("--p1", type=Path, default=None, help="MSV Pass-1 items")
    r.add_argument("--p2", type=Path, default=None, help="MSV Pass-2 items")
    r.add_argument("--out", required=True, type=Path)
    r.add_argument("--gpu-mem", type=float, default=None, help="gpu_memory_utilization (default: vLLM's)")
    r.add_argument("--logprobs", type=int, default=5)
    r.add_argument("--pad", action="store_true", help="pad images to 512 (pre-Guide replica; not the official protocol)")
    r.add_argument("--stage-dir", type=Path, default=None,
                   help="load the folder through symlinks in <stage-dir>/model (same dir for both runs; see above)")
    r.add_argument("--remap", type=Path, default=None,
                   help="vocab_remap.json of a trimmed model (train.trim_vocab): record source token ids, to compare "
                        "with the untrimmed export")
    c = sub.add_parser("compare")
    c.add_argument("--a", required=True, type=Path)
    c.add_argument("--b", required=True, type=Path)
    c.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "files":
        res = compare_files(a.export, a.repo, a.tensors)
    elif a.cmd == "run":
        res = run(a.model, a.yaml, a.p1, a.p2, a.out, a.gpu_mem, a.logprobs, a.pad, a.stage_dir, a.remap)
        res["ok"] = True
    else:
        spaces = check_id_spaces(a.a, a.b)
        res = compare_runs([json.loads(l) for l in open(a.a)], [json.loads(l) for l in open(a.b)])
        res["token_id_space"] = spaces
    text = json.dumps(res, indent=2, default=str)
    if getattr(a, "out", None) and a.cmd != "run":
        Path(a.out).write_text(text + "\n")
    print(text)
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
