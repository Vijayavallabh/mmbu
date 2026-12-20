"""Parameter census from safetensors headers (local dir or files). Mirrors how the HF Hub reports
`safetensors.total`, with a component breakdown, the active count of a mixture-of-experts (MoE) model and the
Track-3 MoE limits.

Active parameters. A dense model uses every parameter for every token: active = total. In an MoE layer each token passes
through only top_k of the num_experts routed experts, so
    active = total - routed x (1 - top_k / num_experts)
where `routed` counts the routed-expert weights (fused `mlp.experts.gate_up_proj` / `mlp.experts.down_proj` as in
Qwen3.5/3.6-MoE, or per-expert `mlp.experts.<i>.{gate,up,down}_proj.weight`) and num_experts / num_experts_per_tok
come from config.json (text_config first). The router (`mlp.gate.weight`, which scores every expert for every token),
the shared expert, attention, norms, embeddings, lm_head and the vision tower count fully. MTP tensors, when present,
are counted like everything else (exports drop them). The counts are checked against the tensors: every fused routed
tensor and every router has num_experts rows, and a per-expert layout has num_experts experts per layer; a mismatch
is listed in moe["problems"], since the active count would then be wrong. (docs/overhaul_addendum_moe_2026-12-20.md
section 2.5; Qwen/Qwen3.6-35B-A3B without MTP: 35,107,181,936 total, 3,901,560,176 active.)

Track-3 limits. Dense models are held to total < 4.0e9 by package.export and package.validate_submission. For MoE
models the brief says "For MoE models, submissions are limited to <= 12B total parameters and <= 4B active
parameters" (track3_moe_check): active > 4e9 always fails; total > 12e9 (the unpruned Qwen3.6-35B-A3B, X_U) fails
unless the caller passes a citation of the organizers' written answers to Q1, Q2 and Q3 (MoE addendum U2; shipping
rule recorded in progress.md on 2026-12-20 09:35) of the form `docs/<file>:<line> ... Q1 ... Q2 ... Q3`, which
check_answers_citation resolves to an existing non-empty line under docs/. The Track-3 multiplier (4.66e9 / P)^0.1
uses the active count (brief: "P is the submitted model's active parameter count"); the total-basis multiplier is
reported next to it.

  uv run python -m package.param_count <model_dir> [--limit 4000000000]
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from package.safetensors_io import iter_tensors, numel

REPO = Path(__file__).resolve().parents[1]
TRACK3_P_REF = 4.66e9
TRACK3_MOE_TOTAL_LIMIT = 12_000_000_000
TRACK3_MOE_ACTIVE_LIMIT = 4_000_000_000
FUSED_ROUTED = re.compile(r"^(?P<layer>.+)\.mlp\.experts\.(?:gate_up_proj|down_proj)$")
PER_EXPERT_ROUTED = re.compile(r"^(?P<layer>.+)\.mlp\.experts\.(?P<e>\d+)\.(?:gate_proj|up_proj|down_proj)\.weight$")
ROUTER = re.compile(r"^(?P<layer>.+)\.mlp\.gate\.weight$")
CITATION = re.compile(r"(?P<path>docs/[\w./-]+):(?P<line>\d+)")


def component(name: str) -> str:
    if name.startswith("mtp."):
        return "mtp"
    if ".visual." in name or name.startswith("visual.") or name.startswith("model.visual."):
        return "vision"
    if "embed_tokens" in name:
        return "embedding"
    if name.startswith("lm_head"):
        return "lm_head"
    return "language"


def moe_config(cfg: dict) -> tuple:
    """(num_experts, num_experts_per_tok) from config.json (text_config first), or (None, None) for a dense model."""
    for src in (cfg.get("text_config") or {}, cfg):
        e, k = src.get("num_experts"), src.get("num_experts_per_tok")
        if e is not None or k is not None:
            return e, k
    return None, None


def _moe(cfg: dict, routed: dict, routers: dict) -> dict | None:
    """The MoE part of the census (None for a dense model). routed / routers: {tensor name: shape}."""
    e, k = moe_config(cfg)
    if not routed and e is None:
        return None
    n_routed = sum(numel(s) for s in routed.values())
    out = {"num_experts": e, "top_k": k, "routed": n_routed, "routed_inactive": None,
           "router": sum(numel(s) for s in routers.values()), "layers": None, "problems": [],
           "formula": "active = total - routed x (1 - top_k / num_experts)"}
    problems = out["problems"]
    if not routed:
        problems.append(f"config.json declares num_experts {e} but the weights hold no routed-expert tensor")
    if not (isinstance(e, int) and isinstance(k, int) and not isinstance(e, bool) and 0 < k <= e):
        problems.append(f"config.json num_experts {e!r} and num_experts_per_tok {k!r} are not a valid top-k of "
                        "routed experts")
        return out
    per_layer: dict = defaultdict(set)
    for n, shape in routed.items():
        m = FUSED_ROUTED.match(n)
        if m:
            if not shape or shape[0] != e:
                problems.append(f"{n} has {shape[0] if shape else '?'} experts on dim 0; config num_experts is {e}")
            per_layer[m.group("layer")].add("fused")
        else:
            m = PER_EXPERT_ROUTED.match(n)
            per_layer[m.group("layer")].add(int(m.group("e")))
    for layer, idx in sorted(per_layer.items()):
        experts = idx - {"fused"}
        if experts and "fused" in idx:
            problems.append(f"{layer}: fused and per-expert routed tensors together")
        elif experts and experts != set(range(e)):
            problems.append(f"{layer}: per-expert tensors of {len(experts)} experts; config num_experts is {e}")
    for n, shape in routers.items():
        if not shape or shape[0] != e:
            problems.append(f"router {n} has {shape[0] if shape else '?'} rows; config num_experts is {e}")
    if set(per_layer) != {ROUTER.match(n).group("layer") for n in routers}:
        problems.append("the routers and the routed-expert tensors are not in the same layers")
    if (n_routed * (e - k)) % e:
        problems.append(f"routed parameters {n_routed} x (1 - {k}/{e}) is not a whole number")
    out["routed_inactive"] = n_routed * (e - k) // e
    out["layers"] = len(per_layer)
    return out


def census(model_dir: str | Path) -> dict:
    files = sorted(Path(model_dir).glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no safetensors in {model_dir}")
    by_comp, by_dtype = Counter(), Counter()
    routed, routers = {}, {}
    for name, dtype, shape, *_ in iter_tensors(files):
        n = numel(shape)
        by_comp[component(name)] += n
        by_dtype[dtype] += n
        if ".mlp.experts." in name:
            if not (FUSED_ROUTED.match(name) or PER_EXPERT_ROUTED.match(name)):
                raise ValueError(f"unrecognised routed-expert tensor {name}: its active share cannot be counted")
            routed[name] = list(shape)
        elif ROUTER.match(name):
            routers[name] = list(shape)
    total = sum(by_comp.values())
    cfg_path = Path(model_dir) / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    tied = cfg.get("tie_word_embeddings", cfg.get("text_config", {}).get("tie_word_embeddings"))
    moe = _moe(cfg, routed, routers)
    active = total if moe is None or moe["routed_inactive"] is None else total - moe["routed_inactive"]
    return {"total": total, "active": active, "by_component": dict(by_comp), "by_dtype": dict(by_dtype),
            "tie_word_embeddings": tied, "has_lm_head": by_comp.get("lm_head", 0) > 0,
            "has_mtp": by_comp.get("mtp", 0) > 0, "moe": moe}


def track3_multiplier(p: int | float) -> float:
    return (TRACK3_P_REF / float(p)) ** 0.1


OHL = "docs/office_hours_log.md"
OHL_ANSWERS_FROM = "2026-12-20"     # the MoE questions were e-mailed on 2026-12-20: an answer row is dated then or later


def ohl_written_row(text: str) -> str | None:
    """Why a line is not a filed written answer of docs/office_hours_log.md, or None: a table row with the log's six
    cells, a Date cell starting with a date on or after OHL_ANSWERS_FROM and a 'Confirmed in writing?' cell starting with
    'Yes' (the same rule as tools/moe/moe_gate.py's rule_status)."""
    cells = text.split("|")
    if len(cells) != 8 or cells[0].strip() or cells[7].strip():
        return "is not a row of the log's table (six cells)"
    m = re.match(r"\s*(\d{4}-\d{2}-\d{2})\b", cells[1])
    if not m or m.group(1) < OHL_ANSWERS_FROM:
        return f"is not dated {OHL_ANSWERS_FROM} or later (the MoE questions were sent then)"
    if not cells[5].strip().startswith("Yes"):
        return "is not confirmed in writing (its 'Confirmed in writing?' cell does not start with 'Yes')"
    return None


def check_answers_citation(citation: str | None, repo: Path | None = None) -> tuple:
    """(record, None) for a valid citation of the organizers' written answers, else (None, reason). Valid: it names a
    line of docs/office_hours_log.md as docs/office_hours_log.md:<line> that is a filed written answer (ohl_written_row:
    a dated row, on or after 2026-12-20, whose 'Confirmed in writing?' cell starts with 'Yes'), and it names Q1, Q2 and
    Q3 (the questions of the MoE addendum's section 5 e-mail that an unpruned MoE needs answered in writing). The record
    keeps the cited line's text, so every report that relies on it shows what it relied on."""
    if not citation or not citation.strip():
        return None, "the citation is empty"
    m = CITATION.search(citation)
    if not m:
        return None, f"{citation!r} names no filed answer as docs/<file>:<line>"
    rel, line = m.group("path"), int(m.group("line"))
    repo = Path(repo) if repo is not None else REPO
    p = (repo / rel).resolve()
    if not p.is_relative_to((repo / "docs").resolve()) or not p.is_file():
        return None, f"{rel} is not a file under docs/"
    lines = p.read_text(errors="replace").splitlines()
    if not 1 <= line <= len(lines) or not lines[line - 1].strip():
        return None, f"{rel}:{line} is not a non-empty line ({len(lines)} lines)"
    if p != (repo / OHL).resolve():
        return None, f"{rel} is not {OHL} (the organizers' answers are filed there, MoE addendum U2)"
    why = ohl_written_row(lines[line - 1])
    if why:
        return None, f"{rel}:{line} {why}"
    missing = [q for q in ("Q1", "Q2", "Q3") if not re.search(rf"\b{q}\b", citation)]
    if missing:
        return None, f"{citation!r} does not name the written answers to {', '.join(missing)}"
    return {"citation": citation, "file": rel, "line": line, "text": lines[line - 1].strip()[:500]}, None


def track3_moe_check(c: dict, moe_answers: str | None = None) -> dict:
    """The Track-3 limits of an MoE census (c["moe"] set): {"problems": [...], "waiver": the citation record or None,
    "basis": "active", "multiplier": from the active count, "multiplier_total_basis": from the total}."""
    if not c.get("moe"):
        raise ValueError("track3_moe_check needs the census of an MoE model")
    problems, waiver = [], None
    if c["active"] > TRACK3_MOE_ACTIVE_LIMIT:
        problems.append(f"Track 3 MoE active limit exceeded: {c['active']:,} > {TRACK3_MOE_ACTIVE_LIMIT:,} active "
                        "parameters")
    if c["total"] > TRACK3_MOE_TOTAL_LIMIT:
        if moe_answers is None:
            problems.append(f"Track 3 MoE total cap exceeded: {c['total']:,} > {TRACK3_MOE_TOTAL_LIMIT:,} (brief: 'For "
                            "MoE models, submissions are limited to <= 12B total parameters and <= 4B active "
                            "parameters'); an unpruned MoE passes only with --moe-over-12b-answers citing the "
                            "organizers' written answers to Q1, Q2 and Q3 filed under docs/ (MoE addendum U2)")
        else:
            waiver, why = check_answers_citation(moe_answers)
            if waiver is None:
                problems.append(f"Track 3 MoE total cap exceeded ({c['total']:,} > {TRACK3_MOE_TOTAL_LIMIT:,}) and "
                                f"--moe-over-12b-answers is not a valid citation: {why}")
    return {"problems": problems, "waiver": waiver, "basis": "active",
            "multiplier": round(track3_multiplier(c["active"]), 5),
            "multiplier_total_basis": round(track3_multiplier(c["total"]), 5)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--limit", type=int, default=None, help="fail if total >= limit (e.g. 4000000000 for Track 3)")
    a = ap.parse_args()
    c = census(a.model_dir)
    print(json.dumps(c, indent=2))
    if a.limit is not None and c["total"] >= a.limit:
        raise SystemExit(f"FAIL: total {c['total']:,} >= limit {a.limit:,}")


if __name__ == "__main__":
    main()
