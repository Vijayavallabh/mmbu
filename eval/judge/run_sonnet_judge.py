"""Decision-grade judging with Claude Sonnet via the Message Batches API (feat-015).

Replicates the organizers' judge settings: verbatim `open_per_dataset_v3` prompt (built upstream by
eval.harness_replica.score), text only, temperature 0, 96 max tokens, one 192-token retry for unparsable
verdicts. Results are cached per (model, max_tokens, prompt) so no item is paid for twice; `--retest` submits
an independent second pass for the test-retest baseline.

Compliance (docs/compliance.md section 2): only OUR proxy items are judged. Every request must carry
`source` in JUDGEABLE_SOURCES; MMBU dev items are judged once, for the frozen final model only, through the
quarantined sanity path, never here.

  ANTHROPIC_API_KEY=... uv run python -m eval.judge.run_sonnet_judge --requests reqs.jsonl --out verdicts.jsonl
  uv run python -m eval.judge.run_sonnet_judge --check-model        # confirm the model id is served
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from eval.harness_replica.scoring import parse_judge_verdict

DEFAULT_MODEL = os.environ.get("MMBU_SONNET_JUDGE", "claude-sonnet-5")
JUDGEABLE_SOURCES = {"msv", "calibration", "sanity", "anchor"}
CACHE = Path(os.environ.get("MMBU_JUDGE_CACHE", "/home/prachh/work/mmbu/cache/judge/sonnet_cache.jsonl"))
FIRST_MAX_TOKENS, RETRY_MAX_TOKENS = 96, 192


class JudgeRequestError(ValueError):
    pass


def assert_judgeable(req: dict) -> None:
    if req.get("source") not in JUDGEABLE_SOURCES:
        raise JudgeRequestError(f"request {req.get('id')!r}: source {req.get('source')!r} not in {sorted(JUDGEABLE_SOURCES)}")
    if not isinstance(req.get("prompt"), str) or not req["prompt"].strip():
        raise JudgeRequestError(f"request {req.get('id')!r}: empty prompt")


def _key(model: str, max_tokens: int, prompt: str, rep: int = 0) -> str:
    return hashlib.sha1(json.dumps([model, max_tokens, prompt, rep]).encode()).hexdigest()


def _custom_id(key: str) -> str:
    return "j" + key[:40]                      # Batches API: ^[a-zA-Z0-9_-]{1,64}$


def load_cache(path: Path = CACHE) -> dict[str, str]:
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            out[d["key"]] = d["text"]
    return out


def _append_cache(rows: list[tuple[str, str]], path: Path = CACHE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        for k, t in rows:
            f.write(json.dumps({"key": k, "text": t}) + "\n")


def _get(obj, name, default=None):
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


def _text_of(result) -> str | None:
    if _get(result, "type") != "succeeded":
        return None
    blocks = _get(_get(result, "message"), "content") or []
    return "".join(_get(b, "text", "") or "" for b in blocks if _get(b, "type", "text") == "text").strip()


def run_batch(client, model: str, prompts: dict[str, str], max_tokens: int, poll_s: float = 30.0) -> dict[str, str | None]:
    """prompts: {cache key: prompt}. Returns {cache key: text or None (errored/expired)}."""
    if not prompts:
        return {}
    by_cid = {_custom_id(k): k for k in prompts}
    reqs = [{"custom_id": cid, "params": {"model": model, "max_tokens": max_tokens, "temperature": 0.0,
                                          "messages": [{"role": "user", "content": prompts[k]}]}}
            for cid, k in by_cid.items()]
    batch = client.messages.batches.create(requests=reqs)
    bid = _get(batch, "id")
    while _get(client.messages.batches.retrieve(bid), "processing_status") != "ended":
        time.sleep(poll_s)
    out: dict[str, str | None] = {k: None for k in prompts}
    for entry in client.messages.batches.results(bid):
        k = by_cid.get(_get(entry, "custom_id"))
        if k is not None:
            out[k] = _text_of(_get(entry, "result"))
    return out


def judge(requests: list[dict], client, model: str = DEFAULT_MODEL, rep: int = 0, cache_path: Path = CACHE,
          poll_s: float = 30.0) -> list[dict]:
    for r in requests:
        assert_judgeable(r)
    cache = load_cache(cache_path)
    rows: dict[str, dict] = {}
    retry_ids: set[str] = set()
    for max_tokens in (FIRST_MAX_TOKENS, RETRY_MAX_TOKENS):
        todo = requests if max_tokens == FIRST_MAX_TOKENS else [r for r in requests if r["id"] in retry_ids]
        keys = {r["id"]: _key(model, max_tokens, r["prompt"], rep) for r in todo}
        missing = {keys[r["id"]]: r["prompt"] for r in todo if keys[r["id"]] not in cache}
        got = run_batch(client, model, missing, max_tokens, poll_s)
        new = [(k, t) for k, t in got.items() if t is not None]
        _append_cache(new, cache_path)
        cache.update(new)
        for r in todo:
            text = cache.get(keys[r["id"]])
            verdict = parse_judge_verdict(text.splitlines()[-1]) if text else None
            rows[r["id"]] = {"id": r["id"], "verdict": verdict, "judge_output": text, "judge_model": model,
                             "max_tokens": max_tokens, "rep": rep}
        retry_ids = {i for i, x in rows.items() if x["verdict"] is None}
        if not retry_ids:
            break
    return [rows[r["id"]] for r in requests]


def _client():
    import anthropic
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY is not set (challenge credits or a team key are needed for Sonnet judging)")
    return anthropic.Anthropic()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests")
    ap.add_argument("--out")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--retest", action="store_true", help="independent second pass (rep=1) for test-retest")
    ap.add_argument("--check-model", action="store_true")
    a = ap.parse_args()
    client = _client()
    if a.check_model:
        ids = [m.id for m in client.models.list(limit=100)]
        print(("OK " if a.model in ids else "MISSING ") + a.model + "\nserved: " + ", ".join(sorted(ids)))
        return
    reqs = [json.loads(line) for line in open(a.requests) if line.strip()]
    rows = judge(reqs, client, a.model, rep=1 if a.retest else 0)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    bad = sum(r["verdict"] is None for r in rows)
    print(f"judged {len(rows)} with {a.model}; unparsable {bad}; "
          f"accuracy among parsed {sum(r['verdict'] == 1 for r in rows) / max(1, len(rows) - bad):.3f}")


if __name__ == "__main__":
    main()
