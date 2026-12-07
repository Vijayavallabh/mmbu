"""AdaOPD pre-check: the student's language-style gap under a teacher, measured before any distillation (strategy update
2026-12-04 row A5, second trigger condition; docs/research/moonshot_strategy_2026-12-04.md, moonshot 4). No training.

Source: Wan et al., "AdaOPD: Mitigating Language-Style Gap in On-Policy Distillation for Medical VLM Post-Training",
arXiv 2612.02892v1 (2026-12-01), read from its HTML version on 2026-12-06. The definition implemented (DEFINITION):
  - Def. 3.1 / Eq. 3, per token y_t of a student-sampled response with image v and prefix c_t, in nats:
        language-style gap  g_t = log pi_student(y_t | v, c_t) - log pi_teacher(y_t | c_t)      (teacher WITHOUT the image)
        visual evidence     e_t = log pi_teacher(y_t | v, c_t) - log pi_teacher(y_t | c_t)
        advantage           A_t = log pi_teacher(y_t | v, c_t) - log pi_student(y_t | v, c_t),  so g_t = e_t - A_t, and
        the OPD per-token penalty is l_t = g_t - e_t = -A_t.
  - Appendix S2 (the gap probe): 128 training prompts; two student responses per prompt, one at temperature 1 and one
    greedy; every response token scored by teacher and student, with and without the image. Token classes: the end
    token itself; tokens after the point where the teacher would have ended the response (its end-of-sequence
    probability above 0.5); tokens that complete a 4-gram already present in the same response (repeated); the rest
    (fresh). Tables S1/S2: share, A, e and g per class; g_hat = mean g_t over fresh tokens, pooled over the responses
    (nats per fresh token), for the sampled and for the greedy responses; e_bar = mean e_t on sampled fresh tokens.
  - Sec. 3.4 / Eq. 11: mu_s = clip((g_bar_s - tau) / max(g_bar_0 - tau, 1), 0, 1), g_bar_0 = g_hat_0 from the student's
    temperature-1 rollouts, tau = 1 nat by default (Table S5: the 2B student keeps 1 nat in both tasks, the 4B student
    preferred 0). At the pre-check g_bar = g_bar_0 = g_hat (sampled). mu = 0 (g_hat <= tau): AdaOPD trains as plain OPD
    (Sec. 5.4: the VQA teacher, 0.64 nats, OPD best or tied on 2 of 3 benchmarks); mu > 0: SFT on the teacher's greedy
    outputs is mixed in with weight mu. Limitations: a gap below tau "indicates, but does not guarantee" that OPD needs
    no SFT; Sec. 5.5: across 17 pairs only narrow specialists exceed 2 nats; the check takes about a quarter of an hour.
Choices the paper leaves open, fixed here before any measurement (OPEN_CHOICES, recorded in the result).

Prompts (A5's would-be training prompts): the unseen-source proxy's role-train sources (unseen_v91 manifest; its
msv_ood entries are evaluation-only and never trained, so they are left out), their official TRAINING-split records
(registry exclusions applied, msv_ok only), minus every (dataset_id, group) of the proxy sets' items (unseen_v91 and
unseen_v92, Pass 1 and Pass 2; an entry whose every training group holds a proxy item, e.g. MiniVess volumes or
RxRx1 experiments, falls back to excluding the proxy items' own records, identified by the MSV item id key); drafted per
task and class, hash-checked against every reference set (a hit drops the
group), rendered exactly as data_engine.msv.build_msv renders MSV items (held-out question bank v0 at 100% full context,
MMBU storage geometry, overlays for grounded tasks, single-concept masks), and asked under the official Pass-1 protocol
(eval.harness_replica.prompts.pass1_messages, the model's own chat template and shipped thinking default).

  uv run python -m eval.adaopd_check prompts --out <dir>                                  # main env, CPU
  source envs/train/env.sh && CUDA_VISIBLE_DEVICES=<gpu> uv run --project envs/train --no-sync \
      python -m eval.adaopd_check sample --student <export> --dir <dir>                   # vLLM, temperature 1 + greedy
  ... python -m eval.adaopd_check score --student <export> --teacher <export> --dir <dir> # HF, four scorings per response
  uv run python -m eval.adaopd_check summarize --dir <dir> --out <result.json>            # classes, g_hat, mu_0, verdict
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

from eval import vllm_env  # noqa: F401  (vLLM usage statistics off; before vLLM is imported)

W = Path("/home/prachh/work/mmbu")
PROXY_MANIFEST = W / "msv" / "unseen_v91" / "manifest.json"
PROXY_SETS = ("unseen_v91", "unseen_v92")
N_PROMPTS = 128
SEED = "a5-adaopd"
MAX_NEW_TOKENS = 2048           # the paper's VQA response limit (Table S4); the probe's own limit is not stated
TAU = 1.0                       # nats, AdaOPD's default threshold
NGRAM = 4
TEACHER_END_P = 0.5
MSV_KINDS = ("ungrounded_classification", "grounded_box", "grounded_mask", "detection")
KIND_OF_TASK = (("object detection", "detection"), ("(from segmentation)", "grounded_mask"),
                ("(from detection)", "grounded_box"), ("classification", "ungrounded_classification"))
CLASSES = ("fresh", "repeated", "after_teacher_end", "end")
DEFINITION = {
    "paper": "Wan et al., AdaOPD: Mitigating Language-Style Gap in On-Policy Distillation for Medical VLM Post-Training, "
             "arXiv 2612.02892v1 (2026-12-01)",
    "g_t": "log pi_student(y_t | image, c_t) - log pi_teacher(y_t | c_t) (teacher without the image; Def. 3.1, Eq. 3)",
    "e_t": "log pi_teacher(y_t | image, c_t) - log pi_teacher(y_t | c_t) (visual evidence; Def. 3.1)",
    "A_t": "log pi_teacher(y_t | image, c_t) - log pi_student(y_t | image, c_t) (advantage; g = e - A, Table S1)",
    "probe": "128 training prompts, two student responses per prompt (temperature 1 and greedy), every token scored by "
             "teacher and student with and without the image (Appendix S2)",
    "classes": "end token; after the teacher's end (teacher end-of-sequence probability > 0.5); repeated (completes a "
               "4-gram already present in the same response); fresh (the rest) (Appendix S2, Table S1)",
    "g_hat": "mean g_t over fresh tokens pooled over the responses, nats per fresh token (Table S2; sampled = the "
             "temperature-1 responses, the statistic AdaOPD thresholds as g_bar_0; greedy reported alongside)",
    "mu": "mu = clip((g_bar - tau) / max(g_bar_0 - tau, 1), 0, 1), tau = 1 nat by default (Sec. 3.4, Eq. 11); at the "
          "pre-check g_bar = g_bar_0 = g_hat (sampled); mu = 0 means AdaOPD trains as plain on-policy distillation",
}
OPEN_CHOICES = {
    "teacher_end": "the image-conditioned teacher (the OPD teacher) defines 'the point where the teacher would have "
                   "ended': the first non-end position whose summed probability of the end tokens (generation_config "
                   "eos_token_id) exceeds 0.5; that token and every later non-end token are 'after teacher end'",
    "precedence": "end > after_teacher_end > repeated > fresh (the four classes partition the tokens, as Table S1's "
                  "shares sum to 100%)",
    "sampling": "pure temperature-1 sampling (top_p 1, top_k off, no penalties; the paper's rollouts: vLLM, temperature "
                "1, no top-p stated), one sample per prompt with seed base+index; greedy = temperature 0",
    "max_new_tokens": MAX_NEW_TOKENS,
    "image_free_prompt": "the same chat (system prompt, user text, chat template, assistant prefix) with the image item "
                         "removed from the user turn",
    "prompt_protocol": "official Pass-1 replica (eval.harness_replica.run_official): pass1_messages, the original stored "
                       "image to the model's own processor, the export's chat template with its shipped thinking default",
    "tau_reference": "tau = 1 nat (the paper's default, kept by its 2B student in both tasks); tau = 0 (its 4B student's "
                     "choice) reported as a sensitivity",
    "scoring_prompt": "image-conditioned scorings (student and teacher) read the sampler's own prompt token ids: vLLM's "
                      "chat joins the image placeholder and the text with a newline, the processor's template does not "
                      "(the template variant is recorded under 'sensitivity'); image-free scorings read the template "
                      "rendering of the same chat without the image item",
    "prompt_pool": "A5's would-be training prompts: the proxy's role-train sources (msv_ood entries are evaluation-only), "
                   "their official training-split records outside the proxy items' groups (an entry whose every "
                   "training group holds a proxy item falls back to excluding the proxy items' own records), one "
                   "prompt per group and task, entries in equal shares and tasks round robin within an entry",
}
PAPER_REFERENCE = {   # Table S2 (g_hat sampled / greedy, e_bar sampled; nats per fresh token) and the text
    "vqa_teacher": {"pair": "MediX-R1-8B -> Qwen3-VL-2B, PMC-VQA", "g_hat_sampled": 0.64, "g_hat_greedy": 0.75,
                    "e_bar": 0.11, "mu": 0.0, "outcome": "below tau: AdaOPD = OPD; OPD best PMC-VQA accuracy, tied "
                    "best on MedXpertQA, behind the fixed mixtures on MMMU-H&M (136 questions) (Sec. 5.4)"},
    "report_teacher": {"pair": "UniRG-CXR-8B -> Qwen3-VL-2B, report generation", "g_hat_sampled": 3.05,
                       "g_hat_greedy": 3.04, "e_bar": -0.44, "outcome": "OPD loops into repetition; AdaOPD mixes SFT"},
    "general_teacher": {"pair": "Qwen2.5-VL-7B -> Qwen2.5-VL-3B", "g_hat_sampled": 0.47, "g_hat_greedy": 0.41},
    "qoq_med": {"pair": "QoQ-Med3-VL-8B -> Qwen3-VL-2B", "g_hat_sampled": 1.07},
    "specialists": "across 17 teacher-student pairs only narrow specialists exceed 2 nats (Sec. 5.5, Table S2)",
}


# --- pure parts (tests/test_adaopd_check.py) --------------------------------------------------------------------------
def task_kind(task: str) -> str:
    head = task.split("|")[0].strip().lower()
    return next(k for key, k in KIND_OF_TASK if key in head)


def repeat_flags(ids: list[int], n: int = NGRAM) -> list[bool]:
    """True where the token completes an n-gram that already ended at an earlier position of the same response."""
    seen, out = set(), []
    for t in range(len(ids)):
        if t < n - 1:
            out.append(False)
            continue
        g = tuple(ids[t - n + 1:t + 1])
        out.append(g in seen)
        seen.add(g)
    return out


def token_classes(ids: list[int], eos_ids, teacher_eos_p: list[float], n: int = NGRAM,
                  threshold: float = TEACHER_END_P) -> list[str]:
    """Appendix S2 token classes, precedence end > after_teacher_end > repeated > fresh (OPEN_CHOICES)."""
    L = len(ids)
    end = L - 1 if L and ids[-1] in set(eos_ids) else None
    t_star = next((t for t in range(L) if t != end and teacher_eos_p[t] > threshold), None)
    rep = repeat_flags(ids, n)
    return ["end" if t == end else "after_teacher_end" if t_star is not None and t >= t_star
            else "repeated" if rep[t] else "fresh" for t in range(L)]


def adaopd_mu(g_bar: float, g_bar0: float, tau: float = TAU) -> float:
    """Eq. 11: the SFT weight; 0 means plain on-policy distillation."""
    return min(1.0, max(0.0, (g_bar - tau) / max(g_bar0 - tau, 1.0)))


def per_token(score: dict) -> dict:
    """g, e, A (and the student's own image reliance) per response token from the four log-probability arrays."""
    s, si = score["lp_s_img"], score["lp_s_noimg"]
    t, tn = score["lp_t_img"], score["lp_t_noimg"]
    return {"g": [a - b for a, b in zip(s, tn)], "e": [a - b for a, b in zip(t, tn)],
            "A": [a - b for a, b in zip(t, s)], "e_student": [a - b for a, b in zip(s, si)]}


def class_table(responses: list[dict]) -> dict:
    """Table S1 for one set of responses: per class the token share and the mean A, e, g (nats per token)."""
    acc = {c: defaultdict(float) for c in CLASSES}
    total = 0
    for r in responses:
        for i, c in enumerate(r["classes"]):
            a = acc[c]
            a["n"] += 1
            for k in ("g", "e", "A", "e_student"):
                a[k] += r["tok"][k][i]
            total += 1
    out = {}
    for c in CLASSES:
        a = acc[c]
        if not a["n"]:
            continue
        out[c] = {"tokens": int(a["n"]), "share": a["n"] / total} | {k: a[k] / a["n"] for k in ("A", "e", "g", "e_student")}
    return out


def fresh_sums(r: dict, key: str = "g") -> tuple[float, int]:
    idx = [i for i, c in enumerate(r["classes"]) if c == "fresh"]
    return sum(r["tok"][key][i] for i in idx), len(idx)


def pooled_fresh_mean(responses: list[dict], key: str = "g") -> float | None:
    s = n = 0
    for r in responses:
        a, b = fresh_sums(r, key)
        s += a
        n += b
    return s / n if n else None


def bootstrap_ci(responses: list[dict], key: str = "g", reps: int = 4000, seed: int = 0) -> list[float] | None:
    """95% percentile interval of the pooled fresh-token mean, resampling responses (prompts) with replacement."""
    import numpy as np
    sums = np.array([fresh_sums(r, key) for r in responses], dtype=float)
    if not len(sums) or sums[:, 1].sum() == 0:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), size=(reps, len(sums)))
    s, n = sums[idx, 0].sum(1), sums[idx, 1].sum(1)
    vals = s[n > 0] / n[n > 0]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def quota_round_robin(items_by_entry: dict[str, dict[str, list]], n: int, rng: random.Random) -> list:
    """n items over the entries as evenly as possible (entry order shuffled once; an entry short of items passes its
    share on), and within an entry round robin over its task kinds in MSV_KINDS order."""
    entries = sorted(items_by_entry)
    rng.shuffle(entries)
    queues = {e: {k: list(v) for k, v in items_by_entry[e].items() if v} for e in entries}
    taken = {e: 0 for e in entries}
    turn = {e: 0 for e in entries}
    out = []
    while len(out) < n:
        progressed = False
        for e in entries:                       # one item per entry per sweep: shares differ by at most one
            if len(out) >= n:
                break
            kinds = [k for k in MSV_KINDS if queues[e].get(k)]
            if not kinds:
                continue
            k = kinds[turn[e] % len(kinds)]
            turn[e] += 1
            out.append(queues[e][k].pop(0))
            taken[e] += 1
            progressed = True
        if not progressed:
            break
    return out


def verdict(g_hat: float, tau: float = TAU) -> dict:
    mu0 = adaopd_mu(g_hat, g_hat, tau)
    return {"tau": tau, "g_hat_sampled": g_hat, "mu_0": mu0, "passes": mu0 == 0.0,
            "reading": ("g_hat <= tau: AdaOPD's weight is 0 at the start, so it trains as plain on-policy distillation "
                        "(the paper's VQA case)") if mu0 == 0.0 else
                       (f"g_hat > tau: AdaOPD mixes SFT on the teacher's greedy outputs with initial weight mu_0 = "
                        f"{mu0:.3f}, decaying as the running gap falls toward tau")}


# --- prompts (main env, CPU) ------------------------------------------------------------------------------------------
def _read_jsonl(path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def proxy_keys() -> tuple[set[tuple[str, str]], set[str]]:
    """(dataset_id, group) keys and item ids of every item of the proxy sets (raw files: a superset of the filtered)."""
    groups, ids = set(), set()
    for s in PROXY_SETS:
        for name in ("items.jsonl", "metadata_items.jsonl"):
            p = W / "msv" / s / name
            if p.exists():
                for r in _read_jsonl(p):
                    groups.add((r["dataset_id"], str(r["group"])))
                    ids.add(r["id"])
    return groups, ids


def record_item_ids(ds: str, relpath: str) -> set[str]:
    """Every MSV item id a record can carry (build_msv / build_proxy key: sha1 of 'entry|relpath|kind', 16 hex)."""
    key = lambda k: hashlib.sha1(f"{ds}|{relpath}|{k}".encode()).hexdigest()[:16]   # noqa: E731
    return {f"{ds}-{key(k)}" for k in MSV_KINDS} | {f"{ds}-{key('meta')}-meta"}


def exclude_proxy(ds: str, recs: list[dict], groups: set, ids: set) -> tuple[list[dict], str]:
    """Records outside every proxy group; if none is left, the records that no proxy item was made from."""
    kept = [r for r in recs if (ds, str(r["group"])) not in groups]
    if kept:
        return kept, "group"
    return [r for r in recs if not record_item_ids(ds, r["relpath"]) & ids], "record"


def draft(entry: dict, recs: list[dict], rng: random.Random, per_class: int) -> list[dict]:
    """Up to per_class records per (task kind, class), distinct groups within a task; their union by relpath."""
    from data_engine.build_shards import class_key, eligible, task_labels
    chosen = {}
    for kind in [t["type"] for t in entry["tasks"] if t["type"] in MSV_KINDS]:
        elig = [r for r in recs if eligible(r, kind)]
        freq = Counter(l for r in elig for l in task_labels(r, kind))
        by_class = defaultdict(list)
        for r in elig:
            by_class[class_key(r, kind, freq)].append(r)
        for c in sorted(by_class):
            pool = by_class[c][:]
            rng.shuffle(pool)
            groups = set()
            for r in pool:
                if len(groups) >= per_class:
                    break
                if r["group"] in groups:
                    continue
                groups.add(r["group"])
                chosen[r["relpath"]] = r
    return list(chosen.values())


def cmd_prompts(a) -> int:
    from unittest import mock

    import yaml

    from data_engine.adapters.core import iter_dataset
    from data_engine.build_shards import apply_exclusions, required_reference_sets
    from data_engine.decontam.index import Deduper, RefIndex, candidate_variants
    from data_engine.download import raw_dir
    from data_engine.guard import assert_not_quarantined
    from data_engine.msv import build_msv
    from data_engine.registry.ledger import load_entries, load_ledger

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(PROXY_MANIFEST.read_text())
    entries, ledger = load_entries(), load_ledger()
    used, skipped = [], {}
    for ds in sorted(manifest["datasets"]):
        e = entries[ds]
        if e.get("role") == "msv_ood":
            skipped[ds] = "role msv_ood: evaluation-only, never trained (not an A5 training prompt)"
        elif (ledger.get(ds) or {}).get("status") != "approved":
            skipped[ds] = "ledger row not approved"
        elif e.get("training_hold"):
            skipped[ds] = "training_hold"
        else:
            used.append(ds)
    refs = sorted((W / "reference_hashes").glob("*.npz"))
    missing = sorted(required_reference_sets() - {p.stem for p in refs})
    if missing:
        raise SystemExit(f"reference hashes missing for {missing}")
    dedup = Deduper(RefIndex.load(refs), workers=a.workers)
    bank = yaml.safe_load(build_msv.BANK.read_text())
    groups, ids = proxy_keys()
    by_entry, stats, rules = {}, {}, {}
    for ds in used:
        e = entries[ds]
        st = Counter()
        rd = raw_dir(e, Path(a.raw_root))
        recs = [r for r in iter_dataset(e, rd, out / "work" / ds, st) if r["split"] == "train"]
        st["train_records"] = len(recs)
        recs = apply_exclusions(e, recs, st)
        recs = [r for r in recs if r.get("msv_ok", True)]
        n0 = len(recs)
        recs, rules[ds] = exclude_proxy(ds, recs, groups, ids)
        st["proxy_records_excluded"] = n0 - len(recs)
        rng = random.Random(f"{SEED}:{ds}")
        cands = draft(e, recs, rng, a.draft_per_class)
        for r in cands:
            assert_not_quarantined(r["image"])
        st["drafted"] = len(cands)
        variants = candidate_variants(e)
        clean = dedup.filter(cands) if variants is None else dedup.filter(cands, candidate_variants=variants)
        st["reference_dropped"] = len(cands) - len(clean)

        def fake_iter(entry, raw, work=None, stats=None, _recs=clean):
            return iter(_recs)
        with mock.patch.object(build_msv, "iter_dataset", fake_iter):    # render exactly as MSV items are rendered
            items, _meta, bst = build_msv.build_dataset_items({**e, "role": "msv_ood"}, rd, out, bank, rng,
                                                              per_class=a.per_class, max_items=a.max_items,
                                                              max_per_group=1)
        st.update({f"render:{k}": v for k, v in bst.items() if k.startswith(("items:", "skip:"))})
        kinds = defaultdict(list)
        for it in items:
            it["kind"] = task_kind(it["task"])
            kinds[it["kind"]].append(it)
        by_entry[ds] = dict(kinds)
        stats[ds] = dict(st)
    chosen = quota_round_robin(by_entry, a.n, random.Random(f"{SEED}:order"))
    for i, it in enumerate(chosen):
        it["index"] = i
        it.pop("msv_split", None)
    (out / "prompts.jsonl").write_text("".join(json.dumps(it) + "\n" for it in chosen))
    comp = {"per_entry": Counter(it["dataset_id"] for it in chosen), "per_kind": Counter(it["kind"] for it in chosen),
            "per_modality": Counter(manifest["datasets"][it["dataset_id"]]["modality"] for it in chosen),
            "per_tier": Counter(manifest["datasets"][it["dataset_id"]]["tier"] for it in chosen)}
    (out / "prompts_manifest.json").write_text(json.dumps({
        "n": len(chosen), "seed": SEED, "proxy_manifest": str(PROXY_MANIFEST), "proxy_manifest_sha256": _sha256(PROXY_MANIFEST),
        "entries_used": used, "entries_skipped": skipped, "proxy_exclusion": rules,
        "proxy_groups": len(groups), "proxy_item_ids": len(ids),
        "bank_status": bank.get("status"), "bank_sha256": _sha256(build_msv.BANK),
        "reference_sets": [p.stem for p in refs], "per_entry_stats": stats,
        "composition": {k: dict(v) for k, v in comp.items()}, "prompts_sha256": _sha256(out / "prompts.jsonl")}, indent=1))
    print(json.dumps({"n": len(chosen), **{k: dict(v) for k, v in comp.items()}}))
    return 0 if len(chosen) == a.n else 1


# --- GPU stages (envs/train) ------------------------------------------------------------------------------------------
def _eos_ids(export: str) -> list[int]:
    gc = json.loads((Path(export) / "generation_config.json").read_text())
    e = gc["eos_token_id"]
    return list(e) if isinstance(e, list) else [e]


def same_processing(student: str, teacher: str) -> dict:
    """The paper's pairs share a tokenizer; here every processing file must be byte-identical."""
    files = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "preprocessor_config.json",
             "generation_config.json")
    res = {f: _sha256(Path(student) / f) == _sha256(Path(teacher) / f) for f in files}
    if not all(res.values()):
        raise SystemExit(f"student and teacher processing differ: {res}")
    return res


def cmd_sample(a) -> int:
    from vllm import SamplingParams

    from eval.harness_replica.prompts import pass1_messages
    from eval.harness_replica.run_official import load_image, load_llm, with_image
    d = Path(a.dir)
    rows = _read_jsonl(d / "prompts.jsonl")
    t0 = time.time()
    llm = load_llm(a.student, a.gpu_mem)
    t_load = time.time() - t0
    msgs = [with_image(pass1_messages(r["question"], r["task"]), load_image(r["image"])) for r in rows]
    sps = [SamplingParams(temperature=1.0, top_p=1.0, top_k=0, max_tokens=a.max_new_tokens, seed=a.seed + i, n=1)
           for i in range(len(rows))]
    sps += [SamplingParams(temperature=0.0, max_tokens=a.max_new_tokens, seed=0, n=1) for _ in rows]
    t1 = time.time()
    outs = llm.chat(msgs + msgs, sps, use_tqdm=False)
    t_gen = time.time() - t1
    eos = set(_eos_ids(a.student))
    with open(d / "samples.jsonl", "w") as f:
        for j, o in enumerate(outs):
            r, mode = rows[j % len(rows)], ("sampled" if j < len(rows) else "greedy")
            c = o.outputs[0]
            ids = list(c.token_ids)
            f.write(json.dumps({"id": r["id"], "index": r["index"], "mode": mode, "token_ids": ids, "text": c.text,
                                "finish_reason": c.finish_reason, "ends_with_eos": bool(ids) and ids[-1] in eos,
                                "prompt_token_ids": list(o.prompt_token_ids)}) + "\n")
    (d / "sample_meta.json").write_text(json.dumps({"student": a.student, "max_new_tokens": a.max_new_tokens,
                                                    "seed_base": a.seed, "load_s": round(t_load, 1),
                                                    "generate_s": round(t_gen, 1)}, indent=1))
    print(json.dumps({"samples": len(outs), "load_s": round(t_load, 1), "generate_s": round(t_gen, 1)}))
    return 0


def cmd_score(a) -> int:
    import torch
    from PIL import Image  # noqa: F401  (processor input)
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from eval.harness_replica.prompts import pass1_messages
    from eval.harness_replica.run_official import load_image
    d = Path(a.dir)
    same = same_processing(a.student, a.teacher)
    rows = {r["id"]: r for r in _read_jsonl(d / "prompts.jsonl")}
    samples = _read_jsonl(d / "samples.jsonl")
    eos_ids = _eos_ids(a.student)
    proc = AutoProcessor.from_pretrained(a.student)
    images = {i: load_image(r["image"]) for i, r in rows.items()}

    def encode(r, with_img: bool):
        msgs = pass1_messages(r["question"], r["task"])
        user = [{"type": "text", "text": msgs[-1]["content"]}]
        msgs[-1] = {"role": "user", "content": ([{"type": "image"}] if with_img else []) + user}
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return proc(text=[text], images=[images[r["id"]]] if with_img else None, return_tensors="pt")

    enc_img = {i: encode(r, True) for i, r in rows.items()}
    enc_txt = {i: encode(r, False) for i, r in rows.items()}
    match = sum(enc_img[s["id"]]["input_ids"][0].tolist() == s["prompt_token_ids"] for s in samples)
    # vLLM's chat (the official replica and the sampler) joins the image placeholder and the text with a newline, the
    # processor's own template does not: with --prompt-ids vllm (default) the image-conditioned scorings read exactly
    # the prompt the student sampled from (the processor's pixels; image tokens marked as the processor marks them).
    pad_id = proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    vids, diffs = {}, Counter()
    for s in samples:
        if vids.setdefault(s["id"], s["prompt_token_ids"]) != s["prompt_token_ids"]:
            raise SystemExit(f"{s['id']}: the sampled and the greedy response saw different prompts")
    for i, ids in vids.items():
        enc = enc_img[i]
        hf = enc["input_ids"][0].tolist()
        j = next((k for k in range(min(len(hf), len(ids))) if hf[k] != ids[k]), min(len(hf), len(ids)))
        diffs[f"len {len(ids) - len(hf):+d}, vLLM token at the first difference {proc.tokenizer.decode(ids[j:j + 1])!r}"
              if ids != hf else "identical"] += 1
        if "mm_token_type_ids" in enc and enc["mm_token_type_ids"][0].tolist() != [int(t == pad_id) for t in hf]:
            raise SystemExit("mm_token_type_ids marks more than the image pad tokens")
        if sum(t == pad_id for t in ids) != sum(t == pad_id for t in hf):
            raise SystemExit(f"{i}: vLLM and the processor give the image a different number of tokens")
        if a.prompt_ids == "vllm":
            new = dict(enc)
            new["input_ids"] = torch.tensor([ids], dtype=enc["input_ids"].dtype)
            new["attention_mask"] = torch.ones_like(new["input_ids"])
            if "mm_token_type_ids" in enc:
                new["mm_token_type_ids"] = torch.tensor([[int(t == pad_id) for t in ids]],
                                                        dtype=enc["mm_token_type_ids"].dtype)
            enc_img[i] = new

    @torch.inference_mode()
    def score(model, enc, resp: list[int]):
        dev = model.device
        L = len(resp)
        r = torch.tensor(resp, device=dev)[None]
        shape = tuple(enc["input_ids"].shape)
        inputs = {}
        for k, v in enc.items():
            if torch.is_tensor(v) and v.dim() == 2 and tuple(v.shape) == shape:
                tail = r if k == "input_ids" else (torch.ones if k == "attention_mask" else torch.zeros)(
                    (1, L), dtype=v.dtype, device=dev)
                v = torch.cat([v.to(dev), tail], 1)
            inputs[k] = v.to(dev) if torch.is_tensor(v) else v
        try:
            logits = model(**inputs, logits_to_keep=L + 1).logits
        except TypeError:
            logits = model(**inputs).logits
        logp = torch.log_softmax(logits[0, -(L + 1):-1].float(), -1)
        lp = logp.gather(1, r[0][:, None])[:, 0]
        peos = logp[:, eos_ids].exp().sum(-1)
        return lp.tolist(), peos.tolist()

    res = {(s["id"], s["mode"]): {} for s in samples}
    timing = {}
    for tag, path in (("s", a.student), ("t", a.teacher)):
        t0 = time.time()
        model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, device_map=a.device).eval()
        t1 = time.time()
        for s in samples:
            ids = s["token_ids"]
            lp_i, pe_i = score(model, enc_img[s["id"]], ids)
            lp_n, pe_n = score(model, enc_txt[s["id"]], ids)
            res[(s["id"], s["mode"])].update({f"lp_{tag}_img": lp_i, f"lp_{tag}_noimg": lp_n,
                                              f"peos_{tag}_img": pe_i, f"peos_{tag}_noimg": pe_n})
        timing[tag] = {"load_s": round(t1 - t0, 1), "score_s": round(time.time() - t1, 1)}
        del model
        torch.cuda.empty_cache()
    with open(d / f"scores{a.tag}.jsonl", "w") as f:
        for s in samples:
            f.write(json.dumps({"id": s["id"], "mode": s["mode"], "token_ids": s["token_ids"],
                                **res[(s["id"], s["mode"])]}) + "\n")
    (d / f"score_meta{a.tag}.json").write_text(json.dumps({
        "student": a.student, "teacher": a.teacher, "same_processing": same, "eos_ids": eos_ids,
        "prompt_ids": a.prompt_ids, "prompt_ids_match_vllm": match, "prompt_diff_vllm_vs_processor": dict(diffs),
        "responses": len(samples), "timing": timing}, indent=1))
    print(json.dumps({"responses": len(samples), "prompt_ids_match_vllm": match, "timing": timing}))
    return 0


# --- summary ----------------------------------------------------------------------------------------------------------
def answer_span_mask(pieces: list[str]) -> list[bool]:
    """True for the tokens of the reply's "final_answer" value (pieces: each token's text as the cumulative decode
    adds it). A diagnostic beside the paper's statistic: the labels the image decides vs the JSON and rationale text."""
    text = "".join(pieces)
    i = text.find('"final_answer"')
    if i < 0:
        return [False] * len(pieces)
    j = text.find(":", i + len('"final_answer"'))
    k = j + 1
    while k < len(text) and text[k].isspace():
        k += 1
    try:
        _, end = json.JSONDecoder().raw_decode(text, k)
    except ValueError:
        return [False] * len(pieces)
    out, pos = [], 0
    for piece in pieces:
        a, b = pos, pos + len(piece)
        out.append(a < end and b > k)
        pos = b
    return out


def token_pieces(tokenizer, ids: list[int]) -> list[str]:
    """Each token's text as the cumulative decode adds it (multi-byte characters land on their last token)."""
    out, prev = [], ""
    for t in range(len(ids)):
        cur = tokenizer.decode(ids[:t + 1], skip_special_tokens=True)
        out.append(cur[len(prev):] if cur.startswith(prev) else cur)
        prev = cur
    return out


def masked_fresh_mean(rs: list[dict], key: str, want: bool) -> tuple[float | None, int]:
    s = n = 0
    for r in rs:
        m = r.get("answer")
        if m is None:
            continue
        for i, c in enumerate(r["classes"]):
            if c == "fresh" and m[i] == want:
                s += r["tok"][key][i]
                n += 1
    return (s / n if n else None), n


def summarize(prompts: list[dict], samples: list[dict], scores: list[dict], eos_ids: list[int],
              tau: float = TAU, answer_masks: dict | None = None) -> dict:
    kind = {p["id"]: p["kind"] for p in prompts}
    text = {(s["id"], s["mode"]): s for s in samples}
    resp = defaultdict(list)
    for sc in scores:
        s = text[(sc["id"], sc["mode"])]
        if sc["token_ids"] != s["token_ids"]:
            raise SystemExit(f"{sc['id']} {sc['mode']}: scored tokens differ from the sample")
        resp[sc["mode"]].append({"id": sc["id"], "kind": kind[sc["id"]], "tok": per_token(sc),
                                 "classes": token_classes(sc["token_ids"], eos_ids, sc["peos_t_img"]),
                                 "n": len(sc["token_ids"]), "truncated": s["finish_reason"] == "length",
                                 "answer": (answer_masks or {}).get((sc["id"], sc["mode"]))})
    out = {}
    for mode, rs in resp.items():
        lens = sorted(r["n"] for r in rs)
        out[mode] = {
            "responses": len(rs), "tokens": sum(lens), "mean_tokens": sum(lens) / len(lens),
            "median_tokens": lens[len(lens) // 2], "max_tokens": lens[-1], "truncated": sum(r["truncated"] for r in rs),
            "g_hat": pooled_fresh_mean(rs, "g"), "g_hat_ci95_by_prompt": bootstrap_ci(rs, "g"),
            "g_all_tokens": sum(sum(r["tok"]["g"]) for r in rs) / max(1, sum(lens)),
            "e_bar": pooled_fresh_mean(rs, "e"), "A_bar": pooled_fresh_mean(rs, "A"),
            "e_student_bar": pooled_fresh_mean(rs, "e_student"),
            "responses_g_hat_above_tau": sum(1 for r in rs if fresh_sums(r)[1] and
                                             fresh_sums(r)[0] / fresh_sums(r)[1] > tau),
            "classes": class_table(rs),
            "per_kind": {k: {"responses": len(g), "g_hat": pooled_fresh_mean(g, "g"), "e_bar": pooled_fresh_mean(g, "e"),
                             "A_bar": pooled_fresh_mean(g, "A"), "fresh_tokens": sum(fresh_sums(r)[1] for r in g)}
                         for k, g in sorted(_group(rs, "kind").items())},
            "per_response_g_hat_quartiles": _quartiles([a / b for a, b in (fresh_sums(r) for r in rs) if b]),
        }
        if answer_masks:
            out[mode]["fresh_by_span"] = {
                name: {k: masked_fresh_mean(rs, k, want)[0] for k in ("g", "e", "A")} | {
                    "tokens": masked_fresh_mean(rs, "g", want)[1]}
                for name, want in (("final_answer_value", True), ("json_and_rationale", False))}
    g = out["sampled"]["g_hat"]
    dec = verdict(g, tau)
    dec["ci_upper_below_tau"] = out["sampled"]["g_hat_ci95_by_prompt"][1] <= tau
    dec["sensitivity_tau0"] = verdict(g, 0.0)
    return {"modes": out, "decision": dec}


def _group(rs, key):
    g = defaultdict(list)
    for r in rs:
        g[r[key]].append(r)
    return g


def _quartiles(v: list[float]) -> list[float] | None:
    if not v:
        return None
    v = sorted(v)
    return [v[int(q * (len(v) - 1))] for q in (0.25, 0.5, 0.75)]


def cmd_summarize(a) -> int:
    d = Path(a.dir)
    prompts, samples, scores = (_read_jsonl(d / n) for n in ("prompts.jsonl", "samples.jsonl", f"scores{a.tag}.jsonl"))
    smeta = json.loads((d / f"score_meta{a.tag}.json").read_text())
    masks = None
    try:                                           # the answer-span split needs the tokenizer (envs/train)
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(smeta["student"])
        masks = {(s["id"], s["mode"]): answer_span_mask(token_pieces(tok, s["token_ids"])) for s in samples}
    except ImportError:
        pass
    res = summarize(prompts, samples, scores, smeta["eos_ids"], a.tau, masks)
    pm = json.loads((d / "prompts_manifest.json").read_text())
    sam = json.loads((d / "sample_meta.json").read_text())
    g = res["modes"]["sampled"]["g_hat"]
    import subprocess
    commit = subprocess.run(["git", "-C", str(Path(__file__).resolve().parents[1]), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    result = {
        "check": "AdaOPD language-style-gap pre-check (strategy update 2026-12-04 row A5, second trigger condition)",
        "code": {"module": "eval/adaopd_check.py", "commit": commit, "dir": str(d)},
        "definition": DEFINITION, "open_choices": OPEN_CHOICES, "paper_reference": PAPER_REFERENCE,
        "setting": {"student": smeta["student"], "teacher": smeta["teacher"], "same_processing": smeta["same_processing"],
                    "prompts": {k: pm[k] for k in ("n", "seed", "entries_used", "entries_skipped", "composition",
                                                   "bank_status", "bank_sha256", "proxy_manifest_sha256",
                                                   "proxy_exclusion", "prompts_sha256")},
                    "sampling": {"sampled": "temperature 1.0, top_p 1.0, top_k off, vLLM, seed base + index",
                                 "greedy": "temperature 0", "max_new_tokens": sam["max_new_tokens"],
                                 "seed_base": sam["seed_base"]},
                    "prompt_ids": smeta.get("prompt_ids", "processor"),
                    "prompt_ids_match_vllm": smeta["prompt_ids_match_vllm"],
                    "prompt_diff_vllm_vs_processor": smeta.get("prompt_diff_vllm_vs_processor"),
                    "eos_ids": smeta["eos_ids"],
                    "timing": {"sample": sam, "score": smeta["timing"]}},
        **res,
        "comparison": {"vqa_teacher_g_hat": 0.64, "report_teacher_g_hat": 3.05, "ours_g_hat_sampled": g,
                       "ours_minus_vqa": g - 0.64, "specialist_band_2_nats": g > 2.0},
    }
    if a.compare_tag is not None:                 # the same samples scored under another prompt rendering
        cmeta = json.loads((d / f"score_meta{a.compare_tag}.json").read_text())
        cres = summarize(prompts, samples, _read_jsonl(d / f"scores{a.compare_tag}.jsonl"), cmeta["eos_ids"], a.tau)
        result["sensitivity"] = {"scores": f"scores{a.compare_tag}.jsonl",
                                 "prompt_ids": cmeta.get("prompt_ids", "processor"),
                                 "g_hat_sampled": cres["modes"]["sampled"]["g_hat"],
                                 "g_hat_ci95_by_prompt": cres["modes"]["sampled"]["g_hat_ci95_by_prompt"],
                                 "g_hat_greedy": cres["modes"]["greedy"]["g_hat"], "mu_0": cres["decision"]["mu_0"]}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=1))
    print(json.dumps({"g_hat_sampled": g, "ci95": res["modes"]["sampled"]["g_hat_ci95_by_prompt"],
                      "g_hat_greedy": res["modes"]["greedy"]["g_hat"], "mu_0": res["decision"]["mu_0"],
                      "passes": res["decision"]["passes"]}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=N_PROMPTS)
    p.add_argument("--raw-root", default=str(W / "raw"))
    p.add_argument("--draft-per-class", type=int, default=6)
    p.add_argument("--per-class", type=int, default=4)
    p.add_argument("--max-items", type=int, default=12)
    p.add_argument("--workers", type=int, default=4)
    p = sub.add_parser("sample")
    p.add_argument("--student", required=True)
    p.add_argument("--dir", required=True)
    p.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--gpu-mem", type=float, default=0.35)
    p = sub.add_parser("score")
    p.add_argument("--student", required=True)
    p.add_argument("--teacher", required=True)
    p.add_argument("--device", default="cuda", help="cpu: a dry run of the scoring path only")
    p.add_argument("--dir", required=True)
    p.add_argument("--prompt-ids", choices=("vllm", "processor"), default="vllm",
                   help="image-conditioned prompts: the sampler's own token ids (default) or the processor's template")
    p.add_argument("--tag", default="", help="suffix of scores<tag>.jsonl / score_meta<tag>.json")
    p = sub.add_parser("summarize")
    p.add_argument("--dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tau", type=float, default=TAU)
    p.add_argument("--tag", default="")
    p.add_argument("--compare-tag", default=None, help="also summarize scores<compare-tag>.jsonl as a sensitivity")
    a = ap.parse_args(argv)
    return {"prompts": cmd_prompts, "sample": cmd_sample, "score": cmd_score, "summarize": cmd_summarize}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
