"""Judge calibration (feat-015): build the calibration set and compare the local judge with Sonnet.

Calibration set (MMBU_PLAN.md WS2): >=2k judge requests from >=4 checkpoints (incl. RL ones), at least 50%
non-exact answers; only our proxy items (MSV), never dev.
Report: agreement and Cohen's kappa per stratum (exact / non-exact / borderline), local-vs-Sonnet accuracy gap,
and Sonnet test-retest agreement as the noise floor. Gate: borderline-stratum agreement within 0.02 of the
Sonnet test-retest agreement.

  uv run python -m eval.judge.calibrate sample --inputs a.jsonl b.jsonl ... --out calib_requests.jsonl
  uv run python -m eval.judge.calibrate report --requests calib_requests.jsonl --local local.jsonl \
      --sonnet sonnet.jsonl [--retest sonnet_rep1.jsonl]
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

GATE_MARGIN = 0.02


def _norm(s: str | None) -> str:
    s = (s or "").lower().strip().rstrip(".")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def stratum(req: dict) -> str:
    """exact: normalized answer == truth; borderline: shares a content token with the truth or a label;
    nonexact: everything else."""
    ans, truth = _norm(req.get("model_answer")), _norm(req.get("true_answer"))
    if ans and ans == truth:
        return "exact"
    toks = set(ans.split()) - {"the", "a", "of", "and", "or", "with", "in", "type", "grade"}
    pool = set(truth.split())
    for o in req.get("options") or []:
        pool |= set(_norm(re.sub(r"^\s*[A-Z][\).]\s*", "", o)).split())
    return "borderline" if toks & pool else "nonexact"


def sample(inputs: list[Path], n: int = 2000, min_nonexact: float = 0.5, seed: int = 0) -> list[dict]:
    rows, ckpts = [], set()
    for p in inputs:
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("source") not in {"msv", "calibration"}:
                    continue
                r["stratum"] = stratum(r)
                rows.append(r)
                ckpts.add(r.get("checkpoint"))
    if len(ckpts) < 4:
        print(f"warning: {len(ckpts)} checkpoint(s); the plan asks for >= 4 including RL ones")
    rng = random.Random(seed)
    rng.shuffle(rows)
    hard = [r for r in rows if r["stratum"] != "exact"]
    easy = [r for r in rows if r["stratum"] == "exact"]
    k_hard = min(len(hard), max(int(n * min_nonexact), n - len(easy)))
    out = hard[:k_hard] + easy[: n - k_hard]
    rng.shuffle(out)
    for r in out:
        r["source"] = "calibration"
    return out


def _kappa(pairs: list[tuple[int, int]]) -> float:
    n = len(pairs)
    if n == 0:
        return float("nan")
    po = sum(a == b for a, b in pairs) / n
    pa, pb = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def _load(path: Path) -> dict[str, int | None]:
    return {d["id"]: d["verdict"] for d in map(json.loads, filter(str.strip, path.read_text().splitlines()))}


def report(requests: list[dict], local: dict, sonnet: dict, retest: dict | None = None) -> dict:
    by = defaultdict(list)
    for r in requests:
        a, b = local.get(r["id"]), sonnet.get(r["id"])
        if a is None or b is None:
            by["_unparsed"].append(r["id"])
            continue
        s = r.get("stratum") or stratum(r)
        by[s].append((a, b))
        by["all"].append((a, b))
    out = {"n": len(requests), "unparsed": len(by.pop("_unparsed", []))}
    for s, pairs in sorted(by.items()):
        out[s] = {"n": len(pairs), "agreement": round(sum(a == b for a, b in pairs) / len(pairs), 4),
                  "kappa": round(_kappa(pairs), 4), "local_acc": round(sum(a for a, _ in pairs) / len(pairs), 4),
                  "sonnet_acc": round(sum(b for _, b in pairs) / len(pairs), 4)}
    if retest:
        rt = [(sonnet[i], retest[i]) for i in sonnet if retest.get(i) is not None and sonnet[i] is not None]
        out["sonnet_test_retest"] = round(sum(a == b for a, b in rt) / max(1, len(rt)), 4)
        if "borderline" in out:
            out["gate_pass"] = out["borderline"]["agreement"] >= out["sonnet_test_retest"] - GATE_MARGIN
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--inputs", nargs="+", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--n", type=int, default=2000)
    r = sub.add_parser("report")
    r.add_argument("--requests", required=True)
    r.add_argument("--local", required=True)
    r.add_argument("--sonnet", required=True)
    r.add_argument("--retest")
    a = ap.parse_args()
    if a.cmd == "sample":
        rows = sample([Path(p) for p in a.inputs], a.n)
        Path(a.out).write_text("".join(json.dumps(x) + "\n" for x in rows))
        print(f"wrote {len(rows)} calibration requests; strata: "
              + json.dumps({k: sum(x['stratum'] == k for x in rows) for k in ('exact', 'borderline', 'nonexact')}))
    else:
        reqs = [json.loads(x) for x in open(a.requests) if x.strip()]
        res = report(reqs, _load(Path(a.local)), _load(Path(a.sonnet)), _load(Path(a.retest)) if a.retest else None)
        print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
