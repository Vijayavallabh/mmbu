"""Track-2 stock probe of Qwen/Qwen3.6-35B-A3B (docs/overhaul_addendum_bases_2026-12-20.md section 3.3, decision E4).

Approved by the user on 2026-12-20 at 09:35 CET ("approve all the decisions in the addendum"): E4 = yes to the probe,
with BOTH T_base readings required by the screen (arm d: default thinking, as the organizers measure T_base, "Track 2
base is measured with default settings"; arm n: non-thinking, our conservative policy). Information only: no dev data,
no dev look. CPU only: the GPU steps are tools/moe/probe_t2.sh's, which calls this file for everything it decides.

WHAT IS MEASURED (section 3.3, as written)
  Model: Qwen/Qwen3.6-35B-A3B at 345d467b (cached), stock weights, processor and template; comparator: the stock
  Qwen/Qwen3.5-9B (plan M8) in the same two arms, in the same harness, on the same items.
  Arms: d = the stock snapshot as it is (its template opens a think block when enable_thinking is not passed);
        n = a folder holding the stock files with ONE change: the chat template's enable_thinking default flipped to
            non-thinking (the same edit as rc5 Track 2's shipped template, which M8's non-thinking arm used; checked
            with package.submission.template_relation: 'thinking_default_only').
  Both arms: greedy, n 1, at most 4,096 new tokens (thinking included).
  Sets: the full proxy (msv/unseen_v92: 2,053 Pass-1 and 224 Pass-2 rows) and a fixed 1,500-row MSV-ID Pass-1 subsample
        (seed 42, stratified by modality x task group), built once here as a derived MSV set (eval.msv provenance).
  The 9B's proxy predictions are M8's own (eval_v95/stock_qwen35_9b_{think,nothink}, read only); its subsample
  predictions are new and made by probe_t2.sh in the same two arms.
  Outputs (new root /home/prachh/work/mmbu/eval_moe/probe_t2): T, parse rate, truncations, opened and unclosed thinks
  per modality; C (Pass 2, proxy); the screen input dTb(a) = T(stock Qwen3.6, a) - T(stock 9B, a), pooled over both sets
  (item-weighted, 3,553 Pass-1 rows), for each arm a. The screen itself is applied by tools/moe/e5_check.py at the E5
  check, because its comparator R is the model adopted at the G1 decision.

READINGS (written before any probe statistic existed)
  1. Harness: eval.harness_replica.run_official, unchanged, the runner of M8 (the comparator) and of every MSV scoring
     the gates read. Section 3.3 names run_vllm.py's arguments, but run_vllm.py is the padded single-pass Variant V
     harness: it has no Pass 2 (so no C), no opened_think field and is not M8's harness, so it cannot give "the same
     harness, on the same items". run_official has --gpu-mem (0.92 for Qwen3.6, which needs it at TP 1; M8's 0.85 for
     the 9B) and fixes max_new_tokens 4,096 and max_model_len 16,384 (M8's); thinking is set by the model folder's
     template (arm d: the stock snapshot; arm n: the flipped-default folder), as M8 did. No eval/ edit.
  2. Pass-1 credit: the gates' strict rule (v95_gate.score_pass1: official_parse, exact match or the local judge, IoU
     for detection); a prompt judged unparsable after the 192-token retry scores 0 (standing ruling); a prompt never
     judged refuses the record. Verdicts are looked up by exact prompt in every judged pair (v95_gate.global_pairs,
     then this probe's pairs in creation order; a later pair's verdict holds).
  3. Pass-2 C: the MSV-side deterministic field credit the gates use (v95_gate.score_pass2: taxonomy synonyms and the
     narrower-value rule). Section 3.3's "C from the local judge" is read as: the judge scores Pass 1; the MSV sets
     have no Pass-2 field-judge path in the gates. C is reported only; the screen holds C at rc5's.
  4. Modality: the set's metadata rows of the item's dataset (as v95_gate.slice_info); task group: v95_gate.task_group.
  5. Subsample: proportional allocation of 1,500 over the (modality, task group) strata of MSV-ID Pass 1 (6,702 rows),
     floors plus the largest remainders (ties by stratum name); one random.Random(42) draws each stratum's rows in
     sorted stratum order, from the stratum's rows sorted by id; the file keeps the source's line order and bytes.
  6. Pooled T over both sets: the item-weighted mean of the 2,053 + 1,500 Pass-1 credits.

  cd /home/prachh/v/mmbu-moe && env -u VIRTUAL_ENV CUDA_VISIBLE_DEVICES= TMPDIR=/home/prachh/work/tmp \\
      uv run --no-sync python tools/moe/probe_t2.py <prepare|stage-args|complete|pending|status|record> ...
Tests: tests/test_moe_probe_t2.py (synthetic inputs).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import random  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
W = Path("/home/prachh/work/mmbu")
ROOT = W / "eval_moe" / "probe_t2"
RUNS_ROOT = ROOT / "runs"
JUDGE_ROOT = ROOT / "judge"
MODELS_ROOT = ROOT / "models"
LOADTEST = ROOT / "loadtest"
RECORD = ROOT / "probe.json"
HF_HUB = Path("/home/prachh/work/cache/huggingface/hub")
CET = dt.timezone(dt.timedelta(hours=1))

APPROVAL = ('2026-12-20 09:35 CET: "approve all the decisions in the addendum" (E4: the probe, both T_base readings '
            "required)")
ADDENDUM = "docs/overhaul_addendum_bases_2026-12-20.md"
ADDENDUM_COMMIT = "464afbb"                       # the addenda as approved (committed before the approval)

Q36_ID = "Qwen/Qwen3.6-35B-A3B"
Q36_SNAP = HF_HUB / "models--Qwen--Qwen3.6-35B-A3B" / "snapshots" / "345d467b117d1fd5eda9b879a5988de9ae5f47a7"
Q9_ID = "Qwen/Qwen3.5-9B"
Q9_SNAP = HF_HUB / "models--Qwen--Qwen3.5-9B" / "snapshots" / "c202236235762e1c871ad0ccb60c8ee5ba337b9a"   # V95 STOCK_9B_SNAPSHOT
JUDGE_SNAP = HF_HUB / "models--Qwen--Qwen3.5-35B-A3B-FP8" / "snapshots" / "9d1823d2dee688a6b25e77009dc727688c44936e"
# V95 pin NONTHINK_TEMPLATE: rc5 Track 2's shipped template = the template of M8's non-thinking arm
NONTHINK_9B_FILE = W / "ckpt" / "sft_t2_9b_v94_mlp" / "export" / "chat_template.jinja"
NONTHINK_9B_SHA256 = "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80"
M8_ROOT = W / "eval_v95"
M8_LABEL = "stock_qwen35_9b"

MSV = W / "msv"
MSVID_P1 = MSV / "v1cu" / "items_f_f2.jsonl"            # MSV-ID Pass 1 (filtered; 6,702 rows)
MSVID_META = MSV / "v1cu" / "metadata_items_f2.jsonl"   # its metadata rows (modality per dataset)
MSVID_P1_ROWS = 6702
PROXY_P1_RAW = MSV / "unseen_v92" / "items.jsonl"      # run_official / eval.msv read the filtered copies
PROXY_P2_RAW = MSV / "unseen_v92" / "metadata_items.jsonl"
PROXY_ROWS = (2053, 224)
SUB_NAME = "msvid_sub1500"
SUB_DIR = ROOT / "sets" / SUB_NAME
SUB_FILE = SUB_DIR / "items.jsonl"
SUB_MANIFEST = SUB_DIR / "manifest.json"
SUB_N, SUB_SEED = 1500, 42
POOLED_N = PROXY_ROWS[0] + SUB_N
LOAD_P1, LOAD_P2 = 12, 6                                # load-test rows (never scored)

MAX_NEW_TOKENS, MAX_MODEL_LEN = 4096, 16384             # run_official's fixed values (M8's)
GPU_MEM = {"q36": 0.92, "q9": 0.85}                     # Qwen3.6 needs 0.92 at TP 1; the 9B as M8 ran it
ARMS = ("d", "n")                                       # d: default thinking; n: non-thinking
ARM_SUFFIX = {"d": "think", "n": "nothink"}
LABEL = {"q36": "stock_qwen36_35b_a3b", "q9": M8_LABEL}
SET_DIRS = {"proxy": ("official_unseen_v92", "official_unseen_v92_meta"), "msvid_sub": (f"official_{SUB_NAME}", None)}

# the GPU stages, in the order probe_t2.sh runs them (short ones first; the long thinking arms last)
STAGES = ("load", "q36_nothink_proxy", "q36_nothink_sub", "q9_nothink_sub", "q9_think_sub", "q36_think_proxy",
          "q36_think_sub")

# the thinking-default block of the Qwen3.5 / Qwen3.6 templates and its non-thinking-default form (rc5's edit)
THINK_DEFAULT_ON = ("    {%- if enable_thinking is defined and enable_thinking is false %}\n"
                    "        {{- '<think>\\n\\n</think>\\n\\n' }}\n"
                    "    {%- else %}\n"
                    "        {{- '<think>\\n' }}\n"
                    "    {%- endif %}\n")
THINK_DEFAULT_OFF = ("    {%- if enable_thinking is defined and enable_thinking is true %}\n"
                     "        {{- '<think>\\n' }}\n"
                     "    {%- else %}\n"
                     "        {{- '<think>\\n\\n</think>\\n\\n' }}\n"
                     "    {%- endif %}\n")


class Refused(Exception):
    """Inputs that do not hold: nothing written (exit 2)."""


# --- small helpers ---------------------------------------------------------------------------------------------------
def now() -> dt.datetime:
    return dt.datetime.now(CET)


def iso(t: dt.datetime) -> str:
    return t.astimezone(CET).isoformat(timespec="seconds")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def rows_in(p: Path) -> int:
    """Non-blank lines (eval.msv.read_items skips blank ones)."""
    if not Path(p).is_file():
        return -1
    with open(p, "rb") as f:
        return sum(1 for line in f if line.strip())


def jsonl(p: Path) -> list[dict]:
    with open(p) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_atomic(p: Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp{os.getpid()}")
    tmp.write_text(text)
    tmp.replace(p)


def frac_txt(x: Fraction) -> str:
    return f"{x.numerator}/{x.denominator}"


def fl(x, nd: int = 6):
    return None if x is None else round(float(x), nd)


_V95: list = []


def v95():
    """tools/v95/v95_gate.py of this checkout (imported read-only for its scoring functions; never its pins)."""
    if not _V95:
        f = REPO / "tools" / "v95" / "v95_gate.py"
        spec = importlib.util.spec_from_file_location("v95_gate_for_probe_t2", f)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _V95.append(m)
    return _V95[0]


# --- the non-thinking template -----------------------------------------------------------------------------------------
def nonthinking_template(stock: str) -> str:
    """The stock template with only its enable_thinking default flipped to non-thinking (exactly rc5's edit)."""
    if stock.count(THINK_DEFAULT_ON) != 1 or THINK_DEFAULT_OFF in stock:
        raise Refused("the stock template does not hold exactly one thinking-default block of the Qwen3.5 form")
    out = stock.replace(THINK_DEFAULT_ON, THINK_DEFAULT_OFF)
    from package.submission import template_relation, thinking_default
    if thinking_default(stock) != "thinking" or thinking_default(out) != "non-thinking":
        raise Refused(f"thinking defaults: stock {thinking_default(stock)}, flipped {thinking_default(out)}")
    if template_relation(out, stock) != "thinking_default_only":
        raise Refused(f"the flipped template relates to the stock one as {template_relation(out, stock)}")
    return out


def build_nonthinking_folder(snap: Path, dest: Path, expect_sha256: str | None = None) -> dict:
    """dest: every stock file linked (resolved), chat_template.jinja = nonthinking_template(stock), and
    tokenizer_config.json patched only where it carries a chat_template key (as M8's folder). Idempotent: an existing
    folder must hold exactly this."""
    stock_t = (snap / "chat_template.jinja").read_text()
    nt = nonthinking_template(stock_t)
    if expect_sha256 is not None and sha256_text(nt) != expect_sha256:
        raise Refused(f"the non-thinking template of {snap} has sha256 {sha256_text(nt)[:12]}.., not the expected "
                      f"{expect_sha256[:12]}.. (M8's)")
    tc_src = snap / "tokenizer_config.json"
    tc = json.loads(tc_src.read_text()) if tc_src.is_file() else None
    patched = tc is not None and "chat_template" in tc
    if patched:
        tc["chat_template"] = nt
    want_links = {f.name: str(f.resolve()) for f in sorted(snap.iterdir())
                  if f.name not in ("chat_template.jinja", "tokenizer_config.json") and not f.name.startswith(".")}
    if dest.exists():
        problems = []
        if (dest / "chat_template.jinja").read_text() != nt:
            problems.append("chat_template.jinja")
        for name, target in want_links.items():
            p = dest / name
            if not p.is_symlink() or os.readlink(p) != target:
                problems.append(name)
        if tc is not None and json.loads((dest / "tokenizer_config.json").read_text()) != tc:
            problems.append("tokenizer_config.json")
        extra = sorted({p.name for p in dest.iterdir()} - set(want_links) - {"chat_template.jinja",
                                                                             "tokenizer_config.json"})
        if problems or extra:
            raise Refused(f"{dest} exists and differs ({problems[:5]}, extra {extra[:5]}): stop and ask")
    else:
        tmp = dest.with_name(dest.name + f".tmp{os.getpid()}")
        tmp.mkdir(parents=True)
        for name, target in want_links.items():
            os.symlink(target, tmp / name)
        (tmp / "chat_template.jinja").write_text(nt)
        if tc is not None:
            if patched:
                (tmp / "tokenizer_config.json").write_text(json.dumps(tc, indent=2, ensure_ascii=False) + "\n")
            else:
                (tmp / "tokenizer_config.json").write_bytes(tc_src.read_bytes())
        tmp.rename(dest)
    return {"folder": str(dest), "stock": str(snap), "stock_template_sha256": sha256_text(stock_t),
            "template_sha256": sha256_text(nt), "tokenizer_config_patched": patched,
            "relation": "thinking_default_only", "default": "non-thinking"}


# --- the MSV-ID subsample ------------------------------------------------------------------------------------------------
def dataset_modality(meta_rows: list[dict]) -> dict:
    """dataset_id -> modality from the set's metadata rows (the first row of each dataset; v95_gate.slice_info)."""
    mod: dict = {}
    for r in meta_rows:
        gt = r.get("metadata_gt") or {}
        mod.setdefault(r["dataset_id"], str(gt.get("modality") or "unknown"))
    return mod


def allocate(sizes: dict, n: int) -> dict:
    """Proportional allocation of n over strata: floors, then the largest remainders (ties by stratum key)."""
    N = sum(sizes.values())
    if not 0 < n <= N:
        raise Refused(f"cannot draw {n} of {N} rows")
    q = {k: n * s // N for k, s in sizes.items()}
    rest = n - sum(q.values())
    for k in sorted(sizes, key=lambda k: (-(n * sizes[k] % N), k))[:rest]:
        q[k] += 1
    return q


def draw_subsample(rows: list[dict], strata_of, n: int = SUB_N, seed: int = SUB_SEED) -> tuple[list[int], dict]:
    """(sorted source indices, {stratum: [rows, drawn]}): READING 5."""
    strata: dict = defaultdict(list)
    for i, r in enumerate(rows):
        strata[strata_of(r)].append(i)
    q = allocate({k: len(v) for k, v in strata.items()}, n)
    rng = random.Random(seed)
    chosen: list[int] = []
    for k in sorted(strata):
        idx = sorted(strata[k], key=lambda i: (rows[i]["id"], i))
        chosen += rng.sample(idx, q[k])
    return sorted(chosen), {" x ".join(k): [len(strata[k]), q[k]] for k in sorted(strata)}


def build_subsample() -> dict:
    """The fixed 1,500-row MSV-ID Pass-1 subsample as a derived MSV set (once; an existing one must match)."""
    from eval.msv import read_items, write_provenance
    V = v95()
    src_rows = read_items(MSVID_P1)
    if len(src_rows) != MSVID_P1_ROWS:
        raise Refused(f"{MSVID_P1}: {len(src_rows)} rows, expected {MSVID_P1_ROWS}")
    mod = dataset_modality(read_items(MSVID_META))
    idx, table = draw_subsample(src_rows, lambda r: (mod.get(r["dataset_id"], "unknown"), V.task_group(r["task"])))
    with open(MSVID_P1, "rb") as f:
        lines = [x for x in f if x.strip()]
    if len(lines) != len(src_rows):
        raise Refused(f"{MSVID_P1}: line count differs from its rows")
    body = b"".join(lines[i] if lines[i].endswith(b"\n") else lines[i] + b"\n" for i in idx)
    ids = [src_rows[i]["id"] for i in idx]
    man = {"what": "fixed MSV-ID Pass-1 subsample of the Track-2 stock probe (bases addendum 3.3)",
           "source": str(MSVID_P1), "source_sha256": sha256_file(MSVID_P1), "metadata": str(MSVID_META),
           "metadata_sha256": sha256_file(MSVID_META), "n": len(idx), "seed": SUB_SEED,
           "strata": "modality (the set's metadata rows of the dataset) x task group (v95_gate.task_group)",
           "allocation": "proportional; floors plus the largest remainders, ties by stratum name",
           "table": table, "items_sha256": hashlib.sha256(body).hexdigest(),
           "ids_sha256": sha256_text("".join(i + "\n" for i in ids)), "builder": "tools/moe/probe_t2.py prepare"}
    if SUB_FILE.exists():
        old = json.loads(SUB_MANIFEST.read_text()) if SUB_MANIFEST.is_file() else {}
        same = SUB_FILE.read_bytes() == body and all(old.get(k) == man[k] for k in
                                                     ("source_sha256", "n", "seed", "items_sha256", "ids_sha256"))
        if not same:
            raise Refused(f"{SUB_FILE} exists and is not this subsample: stop and ask")
        read_items(SUB_FILE)                       # eval.msv still admits it (provenance current)
        return old
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    SUB_FILE.write_bytes(body)
    write_provenance(SUB_DIR, {SUB_FILE.name: MSVID_P1},
                     "tools/moe/probe_t2.py prepare (1,500 rows, seed 42, stratified by modality x task group)")
    man["built_at"] = iso(now())
    write_atomic(SUB_MANIFEST, json.dumps(man, indent=1) + "\n")
    if len(read_items(SUB_FILE)) != SUB_N:
        raise Refused(f"{SUB_FILE}: eval.msv does not read {SUB_N} rows back")
    return man


def build_loadtest_items() -> dict:
    """The load test's rows: the first rows of the proxy's filtered files, as a derived MSV set (eval.msv provenance),
    so run_official reads them through eval.msv like every other set. The load test's replies are never scored."""
    from eval.msv import read_items, resolve, write_provenance
    out, src = {}, {}
    for raw, k, name in ((PROXY_P1_RAW, LOAD_P1, "items_p1.jsonl"), (PROXY_P2_RAW, LOAD_P2, "items_p2.jsonl")):
        f = Path(resolve(raw))
        with open(f, "rb") as fh:
            lines = [x if x.endswith(b"\n") else x + b"\n" for x in fh if x.strip()][:k]
        dest = LOADTEST / name
        if dest.exists() and dest.read_bytes() != b"".join(lines):
            raise Refused(f"{dest} exists and differs")
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"".join(lines))
        src[name] = f
        out[name] = {"rows": len(lines), "from": str(f)}
    write_provenance(LOADTEST, src, "tools/moe/probe_t2.py prepare (load-test rows: the first rows; never scored)")
    for name, d in out.items():
        if len(read_items(LOADTEST / name)) != d["rows"]:
            raise Refused(f"{LOADTEST / name}: eval.msv does not read {d['rows']} rows back")
    return out


def prepare() -> dict:
    for p in (Q36_SNAP, Q9_SNAP, JUDGE_SNAP):
        if not (p / "config.json").is_file():
            raise Refused(f"{p} is not a cached snapshot (no download here)")
    if not NONTHINK_9B_FILE.is_file() or sha256_file(NONTHINK_9B_FILE) != NONTHINK_9B_SHA256:
        raise Refused(f"{NONTHINK_9B_FILE} is not M8's non-thinking template (sha256 {NONTHINK_9B_SHA256[:12]}..)")
    return {"subsample": build_subsample(),
            "q36_nothink": build_nonthinking_folder(Q36_SNAP, MODELS_ROOT / f"{LABEL['q36']}_nothink"),
            "q9_nothink": build_nonthinking_folder(Q9_SNAP, MODELS_ROOT / f"{LABEL['q9']}_nothink", NONTHINK_9B_SHA256),
            "loadtest_items": build_loadtest_items()}


# --- stages ------------------------------------------------------------------------------------------------------------
def run_name(model: str, arm: str) -> str:
    return f"{LABEL[model]}_{ARM_SUFFIX[arm]}"


def model_dir(model: str, arm: str) -> Path:
    if arm == "d":
        return Q36_SNAP if model == "q36" else Q9_SNAP
    return MODELS_ROOT / f"{LABEL[model]}_nothink"


def pred_files(model: str, arm: str, set_key: str) -> tuple[Path, Path | None]:
    """Pass-1 (and Pass-2) prediction files; the 9B's proxy files are M8's (eval_v95, read only)."""
    d1, d2 = SET_DIRS[set_key]
    root = M8_ROOT if (model == "q9" and set_key == "proxy") else RUNS_ROOT
    run = run_name(model, arm)
    return root / run / d1 / "preds.jsonl", (root / run / d2 / "preds.jsonl" if d2 else None)


def stage_args(stage: str) -> dict:
    """What probe_t2.sh runs for a GPU stage: run_official's arguments and the files that make it complete."""
    if stage == "load":
        return {"stage": stage, "model": str(model_dir("q36", "n")), "items": str(LOADTEST / "items_p1.jsonl"),
                "out": str(LOADTEST / "preds_p1.jsonl"), "meta_items": str(LOADTEST / "items_p2.jsonl"),
                "meta_out": str(LOADTEST / "preds_p2.jsonl"), "gpu_mem": GPU_MEM["q36"], "rows": [LOAD_P1, LOAD_P2],
                "q36": True}
    parts = stage.split("_")
    if len(parts) != 3 or parts[0] not in LABEL or parts[1] not in ("think", "nothink") or parts[2] not in ("proxy", "sub"):
        raise Refused(f"unknown stage {stage}")
    model, arm = parts[0], "d" if parts[1] == "think" else "n"
    set_key = "proxy" if parts[2] == "proxy" else "msvid_sub"
    if model == "q9" and set_key == "proxy":
        raise Refused("the 9B's proxy predictions are M8's (eval_v95); the probe does not re-run them")
    f1, f2 = pred_files(model, arm, set_key)
    out = {"stage": stage, "model": str(model_dir(model, arm)), "run": run_name(model, arm), "arm": arm,
           "out": str(f1), "gpu_mem": GPU_MEM[model], "q36": model == "q36"}
    if set_key == "proxy":
        out.update(items=str(PROXY_P1_RAW), meta_items=str(PROXY_P2_RAW), meta_out=str(f2), rows=list(PROXY_ROWS))
    else:
        out.update(items=str(SUB_FILE), meta_items=None, meta_out=None, rows=[SUB_N, None])
    return out


def complete(stage: str) -> bool:
    a = stage_args(stage)
    if stage == "load":
        f = LOADTEST / "load.json"
        try:
            return bool(json.loads(f.read_text()).get("ok"))
        except (OSError, ValueError):
            return False
    if rows_in(Path(a["out"])) != a["rows"][0]:
        return False
    return a["meta_out"] is None or rows_in(Path(a["meta_out"])) == a["rows"][1]


# --- judge prompts -------------------------------------------------------------------------------------------------------
def probe_pairs() -> list[tuple[Path, Path]]:
    out = []
    for d in sorted(JUDGE_ROOT.glob("S_*")):
        if d.is_dir() and (d / "pending.jsonl").is_file() and (d / "verdicts.jsonl").is_file():
            out.append((d / "pending.jsonl", d / "verdicts.jsonl"))
    return out


def cache(tries: int = 4, wait_s: float = 30.0):
    """Every judged pair (v95_gate.global_pairs, then this probe's). A pair file another job is writing at this moment
    (a truncated last line) is retried after wait_s, at most tries times, before the refusal stands."""
    import time
    V = v95()
    for k in range(tries):
        try:
            return V.Cache(V.global_pairs() + probe_pairs())
        except Exception as e:      # noqa: BLE001 -- v95_gate.Refused only; anything else raises at once
            if type(e).__name__ != "Refused" or "judge pair file" not in str(e) or k == tries - 1:
                raise
            time.sleep(wait_s)


def sides_wanted() -> list[tuple[str, str, str]]:
    return [(m, a, s) for m in ("q36", "q9") for a in ARMS for s in ("proxy", "msvid_sub")]


def p1_rows(set_key: str) -> list[dict]:
    if set_key == "proxy":
        return v95().items("unseen_v92")[0]
    from eval.msv import read_items
    rows = read_items(SUB_FILE)
    if len(rows) != SUB_N:
        raise Refused(f"{SUB_FILE}: {len(rows)} rows, expected {SUB_N}")
    return rows


def pending(out: Path) -> dict:
    """Pass-1 judge prompts of the probe's sides (those whose predictions exist) that no judged pair holds (a prompt
    judged unparsable is not judged again: the standing ruling)."""
    V = v95()
    M = V.mods()
    C = cache()
    reqs: dict[str, str] = {}
    seen_sides = 0
    for model, arm, set_key in sides_wanted():
        f1, _ = pred_files(model, arm, set_key)
        if not f1.is_file():
            continue
        seen_sides += 1
        it = {r["id"]: r for r in p1_rows(set_key)}
        for p in jsonl(f1):
            row = it.get(p["id"])
            if row is None:
                continue
            x = M["parse_pass1"](p["raw"], M["key"], bool(p.get("opened_think")))
            if M["needs_judge"](row, x):
                pr = M["judge_prompt"](row, x)
                if C.get(pr) is None and not C.judged_null(pr):
                    reqs.setdefault(pr, p["id"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for i, (pr, item_id) in enumerate(reqs.items()):
            f.write(json.dumps({"id": f"{item_id}#{i}", "prompt": pr}) + "\n")
    return {"pending": len(reqs), "out": str(out), "pairs": len(C.files), "sides_with_predictions": seen_sides}


# --- the record ----------------------------------------------------------------------------------------------------------
def modality_maps() -> dict:
    from eval.msv import read_items
    V = v95()
    return {"proxy": dataset_modality(V.items("unseen_v92")[1]), "msvid_sub": dataset_modality(read_items(MSVID_META))}


def score_side(model: str, arm: str, set_key: str, C, mods_by_set: dict) -> dict:
    """One side's per-item Pass-1 credits (and Pass-2 credits on the proxy) with per-modality counts."""
    V = v95()
    M = V.mods()
    f1, f2 = pred_files(model, arm, set_key)
    for f in (f1, f2):
        if f is not None and not f.is_file():
            raise Refused(f"{run_name(model, arm)} {set_key}: no predictions {f} (probe_t2.sh makes them)")
    rows = p1_rows(set_key)
    preds = jsonl(f1)
    what = f"{run_name(model, arm)} {set_key} Pass 1"
    a = V.score_pass1(rows, preds, C, what)
    it = {r["id"]: r for r in rows}
    mod = mods_by_set[set_key]
    per: dict = defaultdict(Counter)
    credit_by_mod: dict = defaultdict(lambda: Fraction(0))
    seen: Counter = Counter()
    for p in preds:
        row = it.get(p["id"])
        if row is None:
            continue
        key = (p["id"], seen[p["id"]])
        seen[p["id"]] += 1
        m = mod.get(row["dataset_id"], "unknown")
        opened = bool(p.get("opened_think"))
        x = M["parse_pass1"](p["raw"], M["key"], opened)
        c = per[m]
        c["n"] += 1
        c["parse_ok"] += x.status == "ok"
        c["truncated"] += bool(p.get("truncated"))
        c["opened_think"] += opened
        c["unclosed_think"] += opened and "</think>" not in (p.get("raw") or "")
        credit_by_mod[m] += a["c"][key]
    T = Fraction(sum(a["c"].values()), len(a["c"]))
    side = {"run": run_name(model, arm), "set": set_key, "n1": a["n"], "T": T, "T_exact": frac_txt(T),
            "parse_ok1": a["ok"], "truncated1": a["truncated"], "judged_null": len(a["judged_null"]),
            "grader_guard": a["grader_guard"], "grader_compliance": a["grader_compliance"],
            "opened_think": sum(c["opened_think"] for c in per.values()),
            "unclosed_think": sum(c["unclosed_think"] for c in per.values()),
            "by_modality": {m: {**dict(per[m]), "T": fl(credit_by_mod[m] / per[m]["n"])} for m in sorted(per)},
            "files": {str(f1): sha256_file(f1)}, "_c": a["c"]}
    if f2 is not None:
        r2 = V.items("unseen_v92")[1]
        b = V.score_pass2(r2, jsonl(f2), f"{run_name(model, arm)} proxy Pass 2")
        Cm = Fraction(sum(b["c"].values()), len(b["c"]))
        it2 = {r["id"]: r for r in r2}
        per2: dict = defaultdict(lambda: [0, Fraction(0)])
        for k, v in b["c"].items():
            m = mod.get(it2[k[0]]["dataset_id"], "unknown")
            per2[m][0] += 1
            per2[m][1] += v
        side.update(n2=b["n"], C=Cm, C_exact=frac_txt(Cm), parse_ok2=b["ok"], truncated2=b["truncated"],
                    C_by_modality={m: {"n": n, "C": fl(s / n)} for m, (n, s) in sorted(per2.items())})
        side["grader_guard"] += b["grader_guard"]
        side["grader_compliance"] += b["grader_compliance"]
        side["files"][str(f2)] = sha256_file(f2)
    return side


def pooled(sides: list[dict]) -> dict:
    tot = sum((sum(s["_c"].values()) for s in sides), 0)
    n = sum(len(s["_c"]) for s in sides)
    T = Fraction(tot, n)
    return {"n": n, "T": T, "T_exact": frac_txt(T)}


def screen_input(runs: dict) -> dict:
    """dTb(a) = pooled T(stock Qwen3.6, a) - pooled T(stock 9B, a) for each arm (READING 6)."""
    out = {}
    for arm in ARMS:
        tq, t9 = runs["q36"][arm]["pooled"], runs["q9"][arm]["pooled"]
        if tq["n"] != POOLED_N or t9["n"] != POOLED_N:
            raise Refused(f"arm {arm}: pooled rows {tq['n']} / {t9['n']}, expected {POOLED_N}")
        d = tq["T"] - t9["T"]
        out[arm] = {"dTb": d, "dTb_exact": frac_txt(d), "dTb_points": fl(d * 100, 4), "T_q36": tq["T"],
                    "T_q9": t9["T"], "n": POOLED_N}
    return out


def to_json(x):
    if isinstance(x, Fraction):
        return fl(x)
    if isinstance(x, dict):
        return {str(k): to_json(v) for k, v in x.items() if not str(k).startswith("_")}
    if isinstance(x, (list, tuple)):
        return [to_json(v) for v in x]
    return x


def record() -> dict:
    """The probe record (written once): every side complete and judged, else refused."""
    if RECORD.exists():
        raise Refused(f"{RECORD} exists: the probe is recorded once")
    if not SUB_MANIFEST.is_file():
        raise Refused("no subsample manifest (run prepare)")
    man = json.loads(SUB_MANIFEST.read_text())
    if sha256_file(SUB_FILE) != man.get("items_sha256"):
        raise Refused(f"{SUB_FILE} changed after it was built")
    C = cache()
    mods_by_set = modality_maps()
    runs: dict = {}
    for model, arm, set_key in sides_wanted():
        runs.setdefault(model, {}).setdefault(arm, {})[set_key] = score_side(model, arm, set_key, C, mods_by_set)
    for model in runs:
        for arm in ARMS:
            r = runs[model][arm]
            r["pooled"] = pooled([r["proxy"], r["msvid_sub"]])
    scr = screen_input(runs)
    load = {}
    if (LOADTEST / "load.json").is_file():
        load = json.loads((LOADTEST / "load.json").read_text())
    rec = {"what": "Track-2 stock probe (bases addendum section 3.3, E4): information only, no dev look",
           "approval": APPROVAL, "addendum": {"file": ADDENDUM, "commit": ADDENDUM_COMMIT},
           "written_at": iso(now()), "complete": True,
           "models": {"q36": {"id": Q36_ID, "snapshot": str(Q36_SNAP)}, "q9": {"id": Q9_ID, "snapshot": str(Q9_SNAP)},
                      "nothink_folders": {m: str(model_dir(m, "n")) for m in ("q36", "q9")},
                      "nothink_template_sha256": {m: sha256_file(model_dir(m, "n") / "chat_template.jinja")
                                                  for m in ("q36", "q9")}},
           "arms": {"d": "default settings: the stock template (opens a think block)",
                    "n": "non-thinking: the stock template with only the enable_thinking default flipped"},
           "harness": {"runner": "eval.harness_replica.run_official (unchanged)", "max_new_tokens": MAX_NEW_TOKENS,
                       "max_model_len": MAX_MODEL_LEN, "gpu_mem": GPU_MEM, "greedy": True, "n": 1,
                       "proxy_9b": "M8's predictions (eval_v95/stock_qwen35_9b_{think,nothink}), read only"},
           "sets": {"proxy": {"p1_rows": PROXY_ROWS[0], "p2_rows": PROXY_ROWS[1]},
                    "msvid_sub": {k: man.get(k) for k in ("source", "source_sha256", "n", "seed", "items_sha256",
                                                          "ids_sha256", "table")}},
           "runs": runs, "screen_input": scr, "pooled_rows": POOLED_N,
           "judge": {"pairs": C.files, "conflicts": C.conflicts, "snapshot": str(JUDGE_SNAP)},
           "loadtest": load, "readings": __doc__.split("READINGS (written before any probe statistic existed)")[1]
           .split("  cd /home/prachh")[0].strip()}
    js = json.dumps(to_json(rec), indent=1) + "\n"
    write_atomic(RECORD, js)
    lines = [f"Track-2 stock probe recorded {rec['written_at']} ({RECORD})"]
    for arm in ARMS:
        s = scr[arm]
        lines.append(f"  arm {arm}: T(Qwen3.6) {float(s['T_q36']):.4f}, T(9B) {float(s['T_q9']):.4f}, "
                     f"dTb {float(s['dTb']) * 100:+.2f} points over {POOLED_N} Pass-1 rows")
    write_atomic(ROOT / "probe.txt", "\n".join(lines) + "\n")
    return {"record": str(RECORD), "sha256": sha256_file(RECORD)}


def status() -> dict:
    """Completion of every stage (no score)."""
    return {"root": str(ROOT), "stages": {s: complete(s) for s in STAGES}, "record": RECORD.is_file(),
            "m8_proxy_9b": {a: [rows_in(f) for f in pred_files("q9", a, "proxy")] for a in ARMS}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    s = sub.add_parser("stage-args")
    s.add_argument("stage", choices=STAGES)
    c = sub.add_parser("complete")
    c.add_argument("stage", choices=STAGES)
    p = sub.add_parser("pending")
    p.add_argument("--out", required=True, type=Path)
    sub.add_parser("status")
    sub.add_parser("record")
    a = ap.parse_args(argv)
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    try:
        if a.cmd == "complete":
            return 0 if complete(a.stage) else 1
        out = {"prepare": prepare, "status": status, "record": record}.get(a.cmd)
        if a.cmd == "stage-args":
            res = stage_args(a.stage)
        elif a.cmd == "pending":
            res = pending(a.out)
        else:
            res = out()
        print(json.dumps(to_json(res), default=str))
        return 0
    except Exception as e:     # this file's and v95_gate's Refused (inputs that do not hold); anything else raises
        if isinstance(e, Refused) or type(e).__name__ in ("Refused", "NotYet"):
            print(f"probe_t2 {a.cmd}: REFUSED: {e}", file=sys.stderr)
            return 2
        raise


if __name__ == "__main__":
    sys.exit(main())
