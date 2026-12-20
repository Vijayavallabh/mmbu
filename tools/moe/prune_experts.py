"""Expert pruning for the Track-3 MoE fallback X_P: MoE run 1 (X_U, Qwen/Qwen3.6-35B-A3B @345d467b lineage) cut to one
global K = 72 of its 256 routed experts per layer, then healed (docs/overhaul_addendum_moe_2026-12-20.md section 2.3
steps 1-3 and MS1 of section 4; approved by the user on 2026-12-20 09:35 CET). Method notes: the MoE study's
b_pruning.md; REAP is arXiv 2510.13999 Eq. 9.

GPU steps run only through tools/moe/calibrate.sh and tools/moe/ms1.sh, which take GPUs 3-6 only; every GPU entry point
here refuses another CUDA_VISIBLE_DEVICES. CPU steps run with CUDA_VISIBLE_DEVICES empty.

  rows       (CPU) Samples rows of the frozen v9.4 training file only (sha256 1245c328..., 950,900 rows; every image
             under sft/v94/images; the held-out MSV, proxy and M1 sets are built from holdout splits or unseen sources,
             data_engine/msv/build_msv.py and build_counting.py, so none of their rows is in this file; dev never is).
             Order: entries (dataset_id, the mixture entry) in a seeded order, each entry's rows in a seeded order,
             walked round-robin, so every prefix is stratified by entry (about 9 rows per entry for 4,096). Every row
             is rendered as in training (ms-swift template qwen3_5, non-thinking prefix, loss_scale
             default+ignore_empty_think, norm_bbox none: run 1's args.json) with the export's processor and
             IMAGE_MIN/MAX_TOKEN_NUM 64/16384 (train/sft.sh); a row over 8,192 tokens is skipped. Pools, in walk order:
             512 selection rows, then 20 MS1 rows (14 Pass-1 json:final_answer_rationale + 6 json:metadata_official, one
             per entry) and 8,192 calibration rows (the first 4,096 are the calibration set; the next 4,096 are used
             only if the Jaccard rule doubles it, so the doubled set extends the first). Writes rows.json and smoke.jsonl
             (the first 2,048 calibration rows' lines, for the MS1 ms-swift smoke).
  calibrate  (GPU) One forward per calibration row through the X_U export (one replica per GPU; --plan / --worker /
             --merge, or all three in one process). An instrumented grouped-GEMM experts forward accumulates, per
             (layer, half, token class, expert): the number of routed tokens, the gate mass sum g, the EAN sum ||f|| and
             the REAP numerator sum g*||f||, where f = down(silu(gate x) * up x) is the expert output before weighting
             and g the renormalised top-8 weight. Halves: even and odd calibration positions. Classes: vision (image
             placeholder tokens), answer (positions whose next token is a loss token) and prompt (the rest).
  select     --precheck (CPU): the keep-sets of four criteria, K per layer, ties to the lower expert id: reap (mean of
             g*||f|| over the tokens routed to the expert), frequency (routed tokens), ean (sum of ||f||) and
             reap_modality (union of the top 18 by answer-token REAP and the top 18 by vision-token REAP, filled to K
             by REAP); their half-split Jaccard. --worker (GPU): on the 512 selection rows, the answer-token NLL and the
             KL from the unmasked run 1 for each criterion, the dropped experts' router logits set to -inf (equal to
             slicing). --decide (CPU), the pre-registered rule: the lowest token-weighted NLL; a candidate within
             1e-4 nats per token of the lowest is tied, and a tie goes to REAP (otherwise to the order above). The
             rows are doubled (8,192) once if the chosen keep-set's mean half-split Jaccard is below 0.8 (exit 3; the
             --precheck exits 3 already when every candidate is below 0.8). Writes keep_experts.json.
  slice      (CPU) The pruned checkpoint: per layer, dim-0 index_select of experts.gate_up_proj, experts.down_proj
             (fused layout, as on the Hub) and mlp.gate.weight, or the kept experts.<j>.{gate,up,down}_proj renumbered
             0..K-1 in id order (per-expert layout, as ms-swift's save under transformers 5.16.1 wrote run 1), with one
             global K; text_config.num_experts = K, top-8 unchanged, no router rescaling, mtp.* dropped, every other
             tensor and file byte-identical. Raw bytes are copied, never re-cast.
  ms1        --part static (CPU): census (routed [K, ...] or K experts, router [K, 2048], no mtp.*, 11,939,550,576
             total and 3,886,486,896 active untrimmed for K = 72), config, byte equality with the source, real-layer
             slice equivalence (masked source block vs pruned block, FP32 and BF16), sibling files.
             --part hf (CPU): transformers 5.16.1 loads with no missing, unexpected or mismatched keys.
             --part vllm (GPU, envs/compat-vllm032): vLLM 0.32.0 loads at TP 1 with trust_remote_code false; greedy
             replies on the 20 MS1 rows must parse (official parser). --part report: adds the MoE kernel line of the
             vLLM log and the 20-step ms-swift smoke's losses (tools/moe/ms1.sh runs it), and decides MS1.

  CUDA_VISIBLE_DEVICES= uv run --project envs/train --no-sync python -m tools.moe.prune_experts rows \\
      --model <X_U export> --work /home/prachh/work/mmbu/eval_moe/prune_k72
  tools/moe/calibrate.sh 3,4,5,6 <X_U export> /home/prachh/work/mmbu/eval_moe/prune_k72
  CUDA_VISIBLE_DEVICES= uv run --no-sync python -m tools.moe.prune_experts slice --model <X_U export> \\
      --keep <work>/keep_experts.json --out /home/prachh/work/mmbu/ckpt/<x_p base>
  tools/moe/ms1.sh 3,4,5,6 <X_U export> <x_p base> <work>
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import os
import re
import shutil
import struct
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from data_engine.guard import ComplianceError, assert_not_quarantined, has_grader_directed_text
from eval import vllm_env  # noqa: F401  (vLLM usage statistics off; before vLLM is imported)
from package.safetensors_io import DTYPE_BYTES, iter_tensors, numel, read_header

# ---------------------------------------------------------------------------------------------------- pinned values

REPO = Path(__file__).resolve().parents[2]
WORK = Path("/home/prachh/work/mmbu")
DATA = WORK / "sft" / "v94" / "full.jsonl"
META = WORK / "sft" / "v94" / "full.meta.jsonl"
DATA_SHA256 = "1245c3289643ff86b997c00487ad2d6b1559194afbc6139433d69a709840b2cd"     # v9.4 freeze (chain_moe1.sh)
META_SHA256 = "3f74ac41671604ca96d1da0febd85601d22cce4a00c2f294bdf556067bc79fd2"     # FREEZE_MANIFEST.json verify
DATA_ROWS = 950_900
IMAGE_ROOT = WORK / "sft" / "v94" / "images"       # FREEZE_MANIFEST path_rewrite: every v9.4 training image is here
# Inputs of the sampling may not come from held-out or output roots (MSV, proxy, M1 and eval outputs).
HELD_OUT_MARKERS = ("/msv/", "/eval/", "/eval_v95/", "/eval_moe/", "unseen_v9", "counting_m1", "proxy")
RESERVED_OUTPUT_ROOTS = (WORK / "eval", WORK / "eval_v95", REPO / "eval")

SEED = 42
N_CAL = 4096                     # addendum 2.3 step 1; doubled once to 8,192 by the Jaccard rule
N_SEL = 512                      # addendum 2.3 step 2
MS1_QUOTA = {"json:final_answer_rationale": 14, "json:metadata_official": 6}    # MS1 "greedy replies on 20 rows"
MAX_ROW_TOKENS = 8192            # "at most 8K tokens per row"
SMOKE_ROWS = 2048
K_DEFAULT = 72
GUARD_DEFAULT = 18               # b_pruning section 5 (d): top-18 answer + top-18 vision, filled to K
JACCARD_MIN = 0.8
TIE_TOL = 1e-4                   # nats per answer token: "ties go to REAP" [J]
CRITERIA = ("reap", "frequency", "ean", "reap_modality")       # also the tie order after REAP
CLASSES = ("prompt", "vision", "answer")
STATS = ("count", "gate_mass", "ean", "reap_num")
ALLOWED_GPUS = frozenset({"3", "4", "5", "6"})
MIN_FREE_BYTES = 300 << 30       # CLAUDE.md: keep >= 300 GB free on /home (GiB here: stricter)

# Training-time rendering of run 1 (its args.json: template qwen3_5, add_non_thinking_prefix true, norm_bbox none,
# loss_scale default+ignore_empty_think; train/sft.sh: IMAGE_MIN/MAX_TOKEN_NUM 64/16384). truncation 'raise' skips a
# row over the cap instead of cutting it.
TEMPLATE_KW = {"template_type": "qwen3_5", "norm_bbox": "none", "add_non_thinking_prefix": True,
               "loss_scale": "default+ignore_empty_think", "truncation_strategy": "raise"}
IMAGE_TOKEN_ENV = {"IMAGE_MIN_TOKEN_NUM": "64", "IMAGE_MAX_TOKEN_NUM": "16384"}
MODEL_TYPE = "qwen3_5_moe"

# Qwen/Qwen3.6-35B-A3B @345d467b and the MS1 census (addendum section 4: "11,939,550,576 total and 3,886,486,896
# active untrimmed"); b_pruning section 2 has the derivation.
QWEN36_GEOMETRY = {"num_hidden_layers": 40, "hidden_size": 2048, "moe_intermediate_size": 512, "num_experts": 256,
                   "num_experts_per_tok": 8, "vocab_size": 248320}
QWEN36_TOTAL_256 = 35_107_181_936
MS1_TOTAL = {72: 11_939_550_576}
MS1_ACTIVE = {72: 3_886_486_896}

FUSED_RE = re.compile(r"^(?P<prefix>(?:.*\.)?layers\.(?P<layer>\d+)\.mlp\.experts\.)(?P<proj>gate_up_proj|down_proj)$")
EXPERT_RE = re.compile(r"^(?P<prefix>(?:.*\.)?layers\.(?P<layer>\d+)\.mlp\.experts\.)(?P<expert>\d+)\."
                       r"(?P<proj>gate_proj|up_proj|down_proj)\.weight$")
ROUTER_RE = re.compile(r"^(?:.*\.)?layers\.(?P<layer>\d+)\.mlp\.gate\.weight$")
OVERRIDES = "fp32_overrides.safetensors"
INDEX = "model.safetensors.index.json"
# files of the source directory that describe the source, not the pruned model: never copied
NOT_COPIED = re.compile(r"(^config\.json$|\.safetensors$|^model\.safetensors\.index\.json$|_report\.json$|"
                        r"manifest\.json$|^README\.md$)")
MAX_SHARD_BYTES = 5 << 30
CHUNK = 64 << 20


def now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).astimezone().isoformat(timespec="seconds")


def sha256_file(p: str | Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest()


def sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_json(p: str | Path, obj) -> None:
    p = Path(p)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, p)


# ---------------------------------------------------------------------------------------------------- guards

def assert_training_source(path: str | Path) -> None:
    """The sampling reads only training files: never a quarantined path (guard), a held-out set or an eval root."""
    assert_not_quarantined(path)
    p = Path(path).resolve().as_posix() + "/"
    bad = [m for m in HELD_OUT_MARKERS if m in p]
    if bad:
        raise ComplianceError(f"{path}: not a training source (held-out or eval path marker {bad})")


def assert_training_image(path: str | Path) -> None:
    """Every image of a sampled row is a frozen v9.4 training image (IMAGE_ROOT)."""
    assert_not_quarantined(path)
    p, root = Path(path).resolve(), Path(IMAGE_ROOT).resolve()
    if root != p and root not in p.parents:
        raise ComplianceError(f"{path}: image outside the frozen training images {root}")


def check_output_dir(path: str | Path) -> Path:
    p = Path(path).resolve()
    for r in RESERVED_OUTPUT_ROOTS:
        r = Path(r).resolve()
        if p == r or r in p.parents:
            raise ValueError(f"{p}: never write under {r} (MoE outputs go under {WORK / 'eval_moe'} or ckpt/)")
    assert_not_quarantined(p)
    return p


def require_allowed_gpu() -> list[str]:
    """GPU entry points run only on GPUs 3-6 (the GPUs lent under U3), with CUDA_VISIBLE_DEVICES set explicitly."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    devs = [d.strip() for d in vis.split(",") if d.strip()]
    if not devs or any(d not in ALLOWED_GPUS for d in devs):
        raise SystemExit(f"refused: GPU steps run only on GPUs 3-6 (CUDA_VISIBLE_DEVICES={vis!r}); "
                         "use tools/moe/calibrate.sh or tools/moe/ms1.sh")
    return devs


# ---------------------------------------------------------------------------------------------------- model dirs

def text_config(cfg: dict) -> dict:
    return cfg["text_config"] if isinstance(cfg.get("text_config"), dict) else cfg


def weight_files(model_dir: str | Path) -> list[Path]:
    """The safetensors files of an exported model directory (the index's files, or model.safetensors). A training
    checkpoint (fp32_overrides.safetensors or global_step*) is refused: the input is an export (addendum 2.3 step 1)."""
    d = Path(model_dir)
    if (d / OVERRIDES).exists() or any(d.glob("global_step*")):
        raise ValueError(f"{d} is a training checkpoint; prune its export (package/export.py) instead")
    if (d / INDEX).is_file():
        names = sorted(set(json.loads((d / INDEX).read_text())["weight_map"].values()))
        missing = [n for n in names if not (d / n).is_file()]
        if missing:
            raise FileNotFoundError(f"{d}: files of the index missing: {missing[:3]}")
        stray = sorted(p.name for p in d.glob("*.safetensors") if p.name not in names)
        if stray:
            raise ValueError(f"{d}: safetensors files outside the index: {stray[:3]}")
        return [d / n for n in names]
    if (d / "model.safetensors").is_file():
        return [d / "model.safetensors"]
    raise FileNotFoundError(f"no {INDEX} or model.safetensors in {d}")


def fingerprint(model_dir: str | Path) -> str:
    """Cheap identity of a model directory: config.json, the index and the weight files' names and sizes."""
    d = Path(model_dir)
    h = hashlib.sha256((d / "config.json").read_bytes())
    if (d / INDEX).is_file():
        h.update((d / INDEX).read_bytes())
    for p in weight_files(d):
        h.update(f"{p.name}:{p.stat().st_size}".encode())
    return h.hexdigest()


def geometry(model_dir: str | Path) -> dict:
    cfg = json.loads((Path(model_dir) / "config.json").read_text())
    tc = text_config(cfg)
    g = {k: int(tc[k]) for k in ("num_hidden_layers", "hidden_size", "moe_intermediate_size", "num_experts",
                                 "num_experts_per_tok", "vocab_size")}
    g["image_token_id"] = int(cfg.get("image_token_id", tc.get("image_token_id", -1)))
    g["video_token_id"] = int(cfg.get("video_token_id", tc.get("video_token_id", -1)))
    return g


# ---------------------------------------------------------------------------------------------------- rows: sampling

def _h(seed: int, s: str) -> str:
    return hashlib.sha256(f"{seed}:{s}".encode()).hexdigest()


@dataclass(frozen=True)
class Rec:
    line: int
    offset: int
    length: int
    sample_id: str
    dataset_id: str
    task: str
    container: str
    thinking_branch: bool


def read_records(data: str | Path, meta: str | Path, *, expect_sha256: str | None = DATA_SHA256,
                 expect_meta_sha256: str | None = META_SHA256, expect_rows: int | None = DATA_ROWS) -> list[Rec]:
    """One Rec per training row (byte offset and length in the data file, meta fields), with the frozen file's pinned
    sha256 and row count checked and every meta line naming its data line's sample."""
    assert_training_source(data)
    assert_training_source(meta)
    hd, hm = hashlib.sha256(), hashlib.sha256()
    recs, off = [], 0
    with open(data, "rb") as fd, open(meta, "rb") as fm:
        for i, raw in enumerate(fd):
            mraw = fm.readline()
            if not mraw:
                raise ValueError(f"{meta} has fewer lines than {data}")
            hd.update(raw)
            hm.update(mraw)
            m = json.loads(mraw)
            sid = str(m["sample_id"])
            if sid.encode() not in raw:
                raise ValueError(f"line {i}: meta sample_id {sid} not in the data line")
            recs.append(Rec(i, off, len(raw), sid, str(m["dataset_id"]), str(m["task"]), str(m["container"]),
                            bool(m.get("thinking_branch"))))
            off += len(raw)
        if fm.readline():
            raise ValueError(f"{meta} has more lines than {data}")
    if expect_rows is not None and len(recs) != expect_rows:
        raise ValueError(f"{data}: {len(recs)} rows, expected {expect_rows}")
    if expect_sha256 is not None and hd.hexdigest() != expect_sha256:
        raise ValueError(f"{data}: sha256 {hd.hexdigest()} != pinned {expect_sha256}")
    if expect_meta_sha256 is not None and hm.hexdigest() != expect_meta_sha256:
        raise ValueError(f"{meta}: sha256 {hm.hexdigest()} != pinned {expect_meta_sha256}")
    return recs


def round_robin(recs: list[Rec], seed: int = SEED) -> list[int]:
    """Indices of recs in walk order: entries in a seeded order, each entry's rows in a seeded order, one row of every
    entry per round. Every prefix is stratified by entry; the order does not depend on the file order."""
    by_entry: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(recs):
        by_entry[r.dataset_id].append(i)
    for lst in by_entry.values():
        lst.sort(key=lambda i: (_h(seed, recs[i].sample_id), i))
    entries = sorted(by_entry, key=lambda e: (_h(seed, "entry:" + e), e))
    depth = max((len(v) for v in by_entry.values()), default=0)
    return [by_entry[e][r] for r in range(depth) for e in entries if r < len(by_entry[e])]


def assign_pools(seq: list[int], recs: list[Rec], encode: Callable[[list[Rec]], list[dict]], *, n_sel: int = N_SEL,
                 n_cal_listed: int = 2 * N_CAL, ms1_quota: dict | None = None, batch: int = 256,
                 log: Callable[[str], None] | None = None) -> dict:
    """Walk seq: the first n_sel encodable rows are the selection pool; after them, an encodable row whose container
    still has MS1 quota (one row per entry) is an MS1 row, every other encodable row a calibration row, until
    n_cal_listed calibration rows exist. encode(list of Rec) -> one dict per Rec with ok, reason, n_tokens, ..."""
    quota = dict(MS1_QUOTA if ms1_quota is None else ms1_quota)
    pools: dict[str, list[dict]] = {"sel": [], "ms1": [], "cal": []}
    skipped: list[dict] = []
    ms1_entries: set[str] = set()
    pos = 0

    def done() -> bool:
        return len(pools["sel"]) >= n_sel and len(pools["cal"]) >= n_cal_listed and not any(quota.values())

    while pos < len(seq) and not done():
        chunk = [recs[i] for i in seq[pos:pos + batch]]
        results = encode(chunk)
        if len(results) != len(chunk):
            raise RuntimeError("encoder returned a wrong number of results")
        for k, (rec, res) in enumerate(zip(chunk, results)):
            if len(pools["sel"]) < n_sel:
                pool = "sel"
            elif quota.get(rec.container, 0) > 0 and rec.dataset_id not in ms1_entries:
                pool = "ms1"
            elif len(pools["cal"]) < n_cal_listed:
                pool = "cal"
            else:
                continue
            item = {**rec.__dict__, "walk": pos + k, **{x: res.get(x) for x in
                    ("n_tokens", "n_image_tokens", "n_answer_tokens", "ids_sha256", "line_sha256")}}
            if not res.get("ok"):
                skipped.append({**item, "pool": pool, "reason": res.get("reason")})
                continue
            pools[pool].append(item)
            if pool == "ms1":
                quota[rec.container] -= 1
                ms1_entries.add(rec.dataset_id)
        pos += batch
        if log:
            log(f"walked {min(pos, len(seq))} rows: sel {len(pools['sel'])}, ms1 {len(pools['ms1'])}, "
                f"cal {len(pools['cal'])}, skipped {len(skipped)}")
    if not done():
        raise RuntimeError(f"ran out of rows: sel {len(pools['sel'])}/{n_sel}, cal {len(pools['cal'])}/{n_cal_listed}, "
                           f"MS1 quota left {quota}")
    return {"pools": pools, "skipped": skipped}


def pool_summary(items: list[dict]) -> dict:
    ent = Counter(r["dataset_id"] for r in items)
    toks = [int(r["n_tokens"]) for r in items]
    return {"n": len(items), "entries": len(ent), "rows_per_entry_min": min(ent.values(), default=0),
            "rows_per_entry_max": max(ent.values(), default=0),
            "task": dict(Counter(r["task"] for r in items).most_common()),
            "container": dict(Counter(r["container"] for r in items).most_common()),
            "thinking_branch": sum(bool(r["thinking_branch"]) for r in items),
            "tokens_total": int(sum(toks)), "tokens_mean": round(float(np.mean(toks)), 1) if toks else 0,
            "tokens_max": max(toks, default=0),
            "answer_tokens_total": int(sum(int(r["n_answer_tokens"]) for r in items)),
            "image_tokens_total": int(sum(int(r["n_image_tokens"]) for r in items))}


def read_line(fd, item: dict) -> dict:
    """The training row of a rows.json item, its bytes checked against the recorded sha256 when there is one."""
    fd.seek(int(item["offset"]))
    raw = fd.read(int(item["length"]))
    if item.get("line_sha256") and hashlib.sha256(raw).hexdigest() != item["line_sha256"]:
        raise ValueError(f"line {item['line']}: bytes differ from rows.json")
    return json.loads(raw)


# ---------------------------------------------------------------------------------------------------- rendering

@dataclass
class Encoded:
    input_ids: np.ndarray           # int64 [T]
    labels: np.ndarray              # int64 [T], -100 outside the loss tokens
    cls: np.ndarray                 # int8 [T]: 0 prompt, 1 vision, 2 answer (the next token is a loss token)
    ans_pos: np.ndarray             # int64 positions t whose next token is a loss token
    gold: np.ndarray                # int64 labels[t + 1] at ans_pos
    mm_token_type_ids: np.ndarray | None
    pixel_values: Any = None
    image_grid_thw: Any = None
    ids_sha256: str = ""

    @property
    def n_tokens(self) -> int:
        return int(self.input_ids.size)

    def summary(self) -> dict:
        return {"ok": True, "reason": None, "n_tokens": self.n_tokens, "n_image_tokens": int((self.cls == 1).sum()),
                "n_answer_tokens": int(self.ans_pos.size), "ids_sha256": self.ids_sha256}


def classify_tokens(input_ids, labels, loss_scale=None, image_token_id: int = -1,
                    video_token_id: int = -1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(cls [T] int8, ans_pos, gold): answer positions are those whose next token carries loss (label != -100 and a
    positive loss scale, when one is given); vision positions are the image/video placeholders."""
    ids = np.asarray(input_ids, dtype=np.int64)
    lab = np.asarray(labels, dtype=np.int64)
    if ids.shape != lab.shape or ids.ndim != 1:
        raise ValueError("input_ids and labels must be 1-D and of one length")
    nxt = np.zeros(ids.size, dtype=bool)
    nxt[:-1] = lab[1:] != -100
    if loss_scale is not None:
        ls = np.asarray(loss_scale, dtype=np.float64)
        nxt[:-1] &= ls[1:] > 0
    vis = (ids == image_token_id) | (ids == video_token_id)
    cls = np.zeros(ids.size, dtype=np.int8)
    cls[vis] = 1
    cls[nxt & ~vis] = 2
    ans_pos = np.flatnonzero(cls == 2).astype(np.int64)
    return cls, ans_pos, lab[ans_pos + 1]


def set_image_env() -> None:
    """IMAGE_MIN/MAX_TOKEN_NUM as train/sft.sh, before ms-swift patches qwen_vl_utils."""
    for k, v in IMAGE_TOKEN_ENV.items():
        if os.environ.get(k, v) != v:
            raise SystemExit(f"{k}={os.environ[k]} differs from training's {v}")
        os.environ[k] = v


def make_template(processor, max_tokens: int = MAX_ROW_TOKENS):
    from swift import get_template

    template = get_template(processor, max_length=max_tokens, **TEMPLATE_KW)
    template.set_mode("train")
    try:                                      # the env must have reached qwen_vl_utils (ms-swift patches it on load)
        from qwen_vl_utils import vision_process as vp
        got = (getattr(vp, "IMAGE_MIN_TOKEN_NUM", None), getattr(vp, "IMAGE_MAX_TOKEN_NUM", None))
        if got != (64, 16384):
            raise SystemExit(f"qwen_vl_utils IMAGE_MIN/MAX_TOKEN_NUM {got}, expected (64, 16384) as in training")
    except ImportError:
        pass
    return template


def load_processor(model_dir: str | Path):
    set_image_env()
    from swift import get_model_processor

    _, processor = get_model_processor(str(model_dir), load_model=False, model_type=MODEL_TYPE, use_hf=True)
    return processor


def encode_row(template, row: dict, image_token_id: int, video_token_id: int = -1) -> tuple[Encoded | None, str | None]:
    """Render one training row as in training (labels = the gold answer). (None, reason) for a row over the token cap
    or one that cannot be rendered; a ComplianceError always propagates."""
    images = list(row.get("images") or [])
    for p in images:
        assert_training_image(p)                     # outside the try: never caught
    from swift.template import MaxLengthError

    try:
        enc = template.encode({"messages": row["messages"], "images": images})
    except MaxLengthError:
        return None, "too_long"
    except ComplianceError:
        raise
    except Exception as e:                            # unreadable image, malformed row
        return None, f"encode_error:{type(e).__name__}"
    ids = np.asarray(enc["input_ids"], dtype=np.int64)
    cls, ans_pos, gold = classify_tokens(ids, enc["labels"], enc.get("loss_scale"), image_token_id, video_token_id)
    if ans_pos.size == 0:
        return None, "no_loss_tokens"
    mm = enc.get("mm_token_type_ids")
    if mm is None and enc.get("pixel_values") is not None:
        mm = np.where(ids == image_token_id, 1, np.where(ids == video_token_id, 2, 0))
    mm = None if mm is None else np.asarray(mm, dtype=np.int64).reshape(-1)
    return Encoded(ids, np.asarray(enc["labels"], dtype=np.int64), cls, ans_pos, gold, mm,
                   enc.get("pixel_values"), enc.get("image_grid_thw"),
                   hashlib.sha256(ids.astype(np.int32).tobytes()).hexdigest()), None


class RowEncoder:
    """Renders rows.json items from the data file (in-process, or one per pool worker)."""

    def __init__(self, model_dir, data, max_tokens: int = MAX_ROW_TOKENS, image_root: str | None = None,
                 processor=None):
        global IMAGE_ROOT
        if image_root is not None:
            IMAGE_ROOT = Path(image_root)
        g = geometry(model_dir)
        self.image_token_id, self.video_token_id = g["image_token_id"], g["video_token_id"]
        self.template = make_template(processor if processor is not None else load_processor(model_dir), max_tokens)
        self.data = Path(data)
        self._fd = None

    def fd(self):
        if self._fd is None:
            self._fd = open(self.data, "rb")
        return self._fd

    def encode_item(self, item: dict) -> tuple[Encoded | None, str | None, str]:
        fd = self.fd()
        fd.seek(int(item["offset"]))
        raw = fd.read(int(item["length"]))
        line_sha = hashlib.sha256(raw).hexdigest()
        if item.get("line_sha256") and item["line_sha256"] != line_sha:
            raise ValueError(f"line {item['line']}: bytes differ from rows.json")
        enc, reason = encode_row(self.template, json.loads(raw), self.image_token_id, self.video_token_id)
        if enc is not None and item.get("ids_sha256") and enc.ids_sha256 != item["ids_sha256"]:
            raise ValueError(f"line {item['line']}: rendering differs from rows.json (not deterministic?)")
        return enc, reason, line_sha

    def summary(self, item: dict) -> dict:
        enc, reason, line_sha = self.encode_item(item)
        out = enc.summary() if enc is not None else {"ok": False, "reason": reason}
        out["line_sha256"] = line_sha
        return out


_POOL_ENCODER: RowEncoder | None = None


def _pool_init(model_dir, data, max_tokens, image_root):
    global _POOL_ENCODER
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    _POOL_ENCODER = RowEncoder(model_dir, data, max_tokens, image_root)


def _pool_encode(item: dict) -> dict:
    assert _POOL_ENCODER is not None
    return _POOL_ENCODER.summary(item)


def processor_files(model_dir: str | Path) -> dict:
    d = Path(model_dir)
    return {p.name: sha256_file(p) for p in sorted(d.iterdir())
            if p.is_file() and p.name in ("tokenizer.json", "tokenizer_config.json", "preprocessor_config.json",
                                          "processor_config.json", "chat_template.jinja", "vocab.json", "merges.txt")}


def versions() -> dict:
    out = {"python": sys.version.split()[0], "numpy": np.__version__}
    for mod in ("torch", "transformers", "swift", "qwen_vl_utils", "vllm"):
        m = sys.modules.get(mod)
        if m is not None:
            out[mod] = getattr(m, "__version__", "?")
    return out


def cmd_rows(a) -> int:
    global IMAGE_ROOT
    work = check_output_dir(a.work)
    work.mkdir(parents=True, exist_ok=True)
    assert_not_quarantined(a.model)
    weight_files(a.model)                                   # refuses a training checkpoint
    if a.image_root is not None:
        if not a.no_pin:
            raise SystemExit("--image-root is for tests only (with --no-pin)")
        IMAGE_ROOT = Path(a.image_root)
    t0 = time.time()
    recs = read_records(a.data, a.meta, expect_sha256=None if a.no_pin else DATA_SHA256,
                        expect_meta_sha256=None if a.no_pin else META_SHA256,
                        expect_rows=None if a.no_pin else DATA_ROWS)
    seq = round_robin(recs, a.seed)
    print(f"{len(recs):,} rows, {len({r.dataset_id for r in recs})} entries ({time.time() - t0:.0f} s)", flush=True)
    image_root = str(IMAGE_ROOT)
    if a.workers > 1:
        import concurrent.futures as cf
        import multiprocessing as mp

        ex = cf.ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn"), initializer=_pool_init,
                                    initargs=(str(a.model), str(a.data), a.max_tokens, image_root))
        encode = lambda chunk: list(ex.map(_pool_encode, [r.__dict__ for r in chunk], chunksize=4))  # noqa: E731
    else:
        ex = None
        enc_obj = RowEncoder(a.model, a.data, a.max_tokens, image_root)
        encode = lambda chunk: [enc_obj.summary(r.__dict__) for r in chunk]  # noqa: E731
    try:
        res = assign_pools(seq, recs, encode, n_sel=a.n_sel, n_cal_listed=2 * a.n_cal,
                           batch=max(64, 32 * a.workers), log=lambda s: print(s, flush=True))
    finally:
        if ex is not None:
            ex.shutdown()
    pools = res["pools"]
    with open(a.data, "rb") as fd, open(work / "smoke.jsonl.tmp", "wb") as out:
        for item in pools["cal"][:SMOKE_ROWS]:
            fd.seek(item["offset"])
            out.write(fd.read(item["length"]))
    os.replace(work / "smoke.jsonl.tmp", work / "smoke.jsonl")
    doc = {"created": now(), "tool": "tools/moe/prune_experts.py rows",
           "data": {"path": str(Path(a.data).resolve()), "sha256": None if a.no_pin else DATA_SHA256,
                    "rows": len(recs), "meta": str(Path(a.meta).resolve()),
                    "meta_sha256": None if a.no_pin else META_SHA256, "pinned": not a.no_pin},
           "seed": a.seed, "n_sel": a.n_sel, "n_cal": a.n_cal, "n_cal_listed": 2 * a.n_cal, "ms1_quota": MS1_QUOTA,
           "max_tokens": a.max_tokens, "template": TEMPLATE_KW, "image_env": IMAGE_TOKEN_ENV,
           "model": str(Path(a.model).resolve()), "model_fingerprint": fingerprint(a.model),
           "processor_files": processor_files(a.model), "versions": versions(), "image_root": image_root,
           "summary": {k: pool_summary(v) for k, v in pools.items()},
           "summary_cal_first_n": pool_summary(pools["cal"][:a.n_cal]),
           "skipped": res["skipped"], "skipped_reasons": dict(Counter(s["reason"] for s in res["skipped"])),
           "smoke_rows": min(SMOKE_ROWS, len(pools["cal"])), "seconds": round(time.time() - t0, 1),
           "pools": pools}
    write_json(work / "rows.json", doc)
    print(json.dumps({"rows_json": str(work / "rows.json"), "summary": doc["summary"],
                      "skipped": doc["skipped_reasons"]}, indent=1))
    return 0


def load_rows(work: str | Path) -> dict:
    p = Path(work) / "rows.json"
    assert_not_quarantined(p)
    return json.loads(p.read_text())


# ---------------------------------------------------------------------------------------------------- torch: hooks

def moe_blocks(model) -> list[tuple[int, Any]]:
    """(layer, sparse MoE block) of the language model, layers 0..L-1 (never the vision tower or an MTP head)."""
    out = []
    for name, mod in model.named_modules():
        m = re.search(r"(?:^|\.)layers\.(\d+)\.mlp$", name)
        if m and "visual" not in name and not name.startswith("mtp") and hasattr(mod, "experts") and \
                hasattr(mod, "gate") and hasattr(mod.experts, "gate_up_proj"):
            out.append((int(m.group(1)), mod))
    out.sort(key=lambda t: t[0])
    if not out or [i for i, _ in out] != list(range(len(out))):
        raise RuntimeError(f"MoE blocks not found or not contiguous: {[i for i, _ in out][:5]}")
    return out


class ReapStats:
    """Per (layer, half, class, stat, expert) float64 sums on the model's device; stats: routed-token count, gate mass
    sum g, EAN sum ||f||_2, REAP numerator sum g*||f||_2 (g: the renormalised top-k weight the model mixes with)."""

    def __init__(self, n_layers: int, n_experts: int, top_k: int, device):
        import torch

        self.L, self.E, self.k = n_layers, n_experts, top_k
        self.acc = torch.zeros(n_layers, 2, len(CLASSES), len(STATS), n_experts, dtype=torch.float64, device=device)
        self.tokens = np.zeros((2, len(CLASSES)), dtype=np.int64)
        self.rows = np.zeros(2, dtype=np.int64)
        self._pair_base = None
        self._stat_off = torch.arange(len(STATS), device=device, dtype=torch.long).view(-1, 1) * n_experts

    def set_row(self, cls: np.ndarray, half: int) -> None:
        import torch

        c = torch.as_tensor(np.asarray(cls, dtype=np.int64), device=self.acc.device)
        hc = half * len(CLASSES) + c                                          # [T]
        self._pair_base = (hc * len(STATS) * self.E).repeat_interleave(self.k)  # [T * k], pair order t * k + j
        self.tokens[half] += np.bincount(np.asarray(cls, dtype=np.int64), minlength=len(CLASSES))
        self.rows[half] += 1

    def add(self, layer: int, expert_ids, g, norms) -> None:
        import torch

        if self._pair_base is None or self._pair_base.numel() != expert_ids.numel():
            raise RuntimeError("set_row() was not called for this forward (or a batch of more than one row)")
        g = g.to(torch.float64)
        n = norms.to(torch.float64)
        vals = torch.stack([torch.ones_like(g), g, n, g * n])                  # [4, S]
        idx = self._pair_base.unsqueeze(0) + self._stat_off + expert_ids.long().unsqueeze(0)   # [4, S]
        self.acc[layer].view(-1).index_add_(0, idx.reshape(-1), vals.reshape(-1))

    def numpy(self) -> np.ndarray:
        return self.acc.detach().cpu().numpy()


def _grouped(x, w, counts, offsets):
    """x [S, in] sorted by expert; w [E, out, in]; counts [E] -> [S, out]. CUDA: transformers' grouped GEMM (the
    default experts implementation); CPU: a loop."""
    if x.is_cuda:
        from transformers.integrations.moe import _grouped_linear

        return _grouped_linear(x, w, offsets)
    out = x.new_empty(x.shape[0], w.shape[1])
    start = 0
    for e, n in enumerate(counts.tolist()):
        if n:
            out[start:start + n] = x[start:start + n] @ w[e].transpose(0, 1)
            start += n
    return out


def reap_experts_forward(mod, layer: int, stats: ReapStats | None, hidden_states, top_k_index, top_k_weights):
    """The Qwen3_5MoeExperts forward (grouped by expert, as transformers' grouped_mm implementation), recording
    ||f_j(x)||_2 of every (token, routed expert) pair before the routing weight is applied."""
    import torch

    n_tok, hid = hidden_states.shape
    k = top_k_index.shape[-1]
    ids = top_k_index.reshape(-1)
    w = top_k_weights.reshape(-1)
    ids_g, perm = torch.sort(ids, stable=True)
    x = hidden_states[perm // k]
    counts = torch.bincount(ids_g, minlength=mod.num_experts)
    offsets = torch.cumsum(counts, 0, dtype=torch.int32)
    h = _grouped(x, mod.gate_up_proj, counts, offsets)
    gate, up = h.chunk(2, dim=-1)
    f = _grouped(mod.act_fn(gate) * up, mod.down_proj, counts, offsets)      # [S, hidden] = f_j(x), sorted
    if stats is not None:
        norms = torch.empty(f.shape[0], dtype=torch.float32, device=f.device)
        norms[perm] = torch.linalg.vector_norm(f.float(), dim=-1)
        stats.add(layer, ids, w, norms)
    weighted = f * w[perm].unsqueeze(-1).to(f.dtype)
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(perm.numel(), device=perm.device)
    return weighted[inv].view(n_tok, k, hid).sum(dim=1).to(hidden_states.dtype)


def instrument_experts(model, stats: ReapStats | None) -> Callable[[], None]:
    """Replace every MoE block's experts forward (instance attribute); returns the undo function."""
    patched = []
    for li, block in moe_blocks(model):
        ex = block.experts

        def fwd(hidden_states, top_k_index, top_k_weights, _m=ex, _l=li):
            return reap_experts_forward(_m, _l, stats, hidden_states, top_k_index, top_k_weights)

        ex.forward = fwd
        patched.append(ex)

    def undo():
        for ex in patched:
            if "forward" in ex.__dict__:
                del ex.forward
    return undo


def install_router_masks(model) -> list[Any]:
    """Make every router maskable: router._prune_mask ([E], 0 or -inf, or None) is added to the logits before the
    float32 softmax, top-k and renormalisation of Qwen3_5MoeTopKRouter.forward (otherwise unchanged); dropped experts
    then never route and the kept experts' weights are those of the sliced model. router._route_counts ([E] long, or
    None) counts the routed (token, expert) pairs."""
    return [_patch_router(block.gate) for _, block in moe_blocks(model)]


def install_block_router_mask(block) -> list[Any]:
    """install_router_masks for one Qwen3_5MoeSparseMoeBlock."""
    return [_patch_router(block.gate)]


def _patch_router(r):
    import torch
    import torch.nn.functional as F

    r._prune_mask = None
    r._route_counts = None

    def fwd(hidden_states, _r=r):
        hs = hidden_states.reshape(-1, _r.hidden_dim)
        logits = F.linear(hs, _r.weight)
        if _r._prune_mask is not None:
            logits = logits + _r._prune_mask
        probs = torch.nn.functional.softmax(logits, dtype=torch.float, dim=-1)
        top_v, top_i = torch.topk(probs, _r.top_k, dim=-1)
        top_v /= top_v.sum(dim=-1, keepdim=True)
        top_v = top_v.to(logits.dtype)
        if _r._route_counts is not None:
            _r._route_counts += torch.bincount(top_i.reshape(-1), minlength=_r.num_experts)
        return logits, top_v, top_i

    r.forward = fwd
    return r


def set_masks(routers: list, keep: list[list[int]] | None, counts=None) -> None:
    """keep: per layer the kept expert ids (None: no mask). counts: a [L, E] long tensor to count routes into."""
    import torch

    for li, r in enumerate(routers):
        if keep is None:
            r._prune_mask = None
        else:
            m = torch.full((r.num_experts,), float("-inf"), dtype=r.weight.dtype, device=r.weight.device)
            m[torch.as_tensor(keep[li], device=r.weight.device, dtype=torch.long)] = 0
            r._prune_mask = m
        r._route_counts = None if counts is None else counts[li]


def model_inputs(enc: Encoded, device) -> dict:
    import torch

    kw = {"input_ids": torch.as_tensor(enc.input_ids, device=device).unsqueeze(0), "use_cache": False}
    if enc.pixel_values is not None:
        kw["pixel_values"] = enc.pixel_values.to(device)
        kw["image_grid_thw"] = enc.image_grid_thw.to(device)
    if enc.mm_token_type_ids is not None:
        kw["mm_token_type_ids"] = torch.as_tensor(enc.mm_token_type_ids, device=device).unsqueeze(0)
    return kw


def forward_logits(model, enc: Encoded, device, positions=None):
    """Logits [n, V] at `positions` (default: the last position only), batch of one row, no cache."""
    import torch

    base = getattr(model, "model", None)
    if base is not None and hasattr(base, "rope_deltas"):
        base.rope_deltas = None                        # never reuse the previous row's M-RoPE deltas
    keep = 1 if positions is None else torch.as_tensor(positions, device=device, dtype=torch.long)
    out = model(**model_inputs(enc, device), logits_to_keep=keep)
    return out.logits[0]


def calibrate_rows(model, stats: ReapStats, rows: Iterable[tuple[int, Encoded]], device,
                   on_row: Callable[[int], None] | None = None) -> None:
    """One forward per row (instrumented experts must be installed); the half is the calibration position's parity."""
    import torch

    with torch.inference_mode():
        for idx, enc in rows:
            stats.set_row(enc.cls, idx % 2)
            forward_logits(model, enc, device)
            if on_row is not None:
                on_row(idx)


def select_row(model, routers, keeps: dict[str, list[list[int]]], enc: Encoded, device, route_counts=None) -> dict:
    """Answer-token NLL of the unmasked model and of every candidate keep-set, and the KL from the unmasked model,
    summed over the row's answer positions (float32 log-softmax of the model's logits)."""
    import torch

    gold = torch.as_tensor(enc.gold, device=device, dtype=torch.long)
    out = {"n_ans": int(enc.ans_pos.size), "nll": {}, "kl": {}}
    with torch.inference_mode():
        set_masks(routers, None)
        ref = torch.log_softmax(forward_logits(model, enc, device, enc.ans_pos).float(), dim=-1)
        out["nll"]["ref"] = float(-ref.gather(-1, gold[:, None]).sum())
        p_ref = ref.exp()
        for ci, c in enumerate(keeps):
            set_masks(routers, keeps[c], None if route_counts is None else route_counts[ci])
            lp = torch.log_softmax(forward_logits(model, enc, device, enc.ans_pos).float(), dim=-1)
            out["nll"][c] = float(-lp.gather(-1, gold[:, None]).sum())
            out["kl"][c] = float((p_ref * (ref - lp)).sum())
        set_masks(routers, None)
    return out


# ---------------------------------------------------------------------------------------------------- criteria

def _safe_div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.divide(a, b, out=np.zeros_like(a, dtype=np.float64), where=b > 0)


def criterion_scores(acc: np.ndarray) -> dict[str, np.ndarray]:
    """acc [L, 2 halves, 3 classes, 4 stats, E] (sums) -> per-criterion [L, E] scores, plus the class REAPs."""
    acc = np.asarray(acc, dtype=np.float64)
    if acc.ndim != 5 or acc.shape[2:4] != (len(CLASSES), len(STATS)):
        raise ValueError(f"stats must be [L, halves, {len(CLASSES)}, {len(STATS)}, E], got {acc.shape}")
    if not np.isfinite(acc).all():
        raise ValueError("stats contain NaN/inf")
    tot = acc.sum(axis=(1, 2))                                   # [L, 4, E]
    by_cls = acc.sum(axis=1)                                      # [L, 3, 4, E]
    count, _, ean, reap_num = (tot[:, i] for i in range(4))
    return {"reap": _safe_div(reap_num, count), "frequency": count, "ean": ean,
            "reap_answer": _safe_div(by_cls[:, 2, 3], by_cls[:, 2, 0]),
            "reap_vision": _safe_div(by_cls[:, 1, 3], by_cls[:, 1, 0])}


def _rank(row: np.ndarray) -> np.ndarray:
    """Expert ids by descending score; ties to the lower id."""
    return np.argsort(-np.asarray(row, dtype=np.float64), kind="stable")


def topk_keep(scores: np.ndarray, k: int) -> list[list[int]]:
    scores = np.asarray(scores, dtype=np.float64)
    if not 0 < k <= scores.shape[1]:
        raise ValueError(f"k={k} must be in [1, {scores.shape[1]}]")
    return [sorted(int(e) for e in _rank(row)[:k]) for row in scores]


def modality_keep(reap: np.ndarray, reap_answer: np.ndarray, reap_vision: np.ndarray, k: int, guard: int) -> list[list[int]]:
    if not 0 <= 2 * guard <= k:
        raise ValueError(f"guard {guard} too large for k {k}")
    out = []
    for li in range(reap.shape[0]):
        chosen: list[int] = []
        for s in (reap_answer[li], reap_vision[li]):
            for e in _rank(s)[:guard]:
                if int(e) not in chosen:
                    chosen.append(int(e))
        for e in _rank(reap[li]):
            if len(chosen) >= k:
                break
            if int(e) not in chosen:
                chosen.append(int(e))
        out.append(sorted(chosen))
    return out


def candidate_keeps(acc: np.ndarray, k: int = K_DEFAULT, guard: int = GUARD_DEFAULT) -> dict[str, list[list[int]]]:
    s = criterion_scores(acc)
    return {"reap": topk_keep(s["reap"], k), "frequency": topk_keep(s["frequency"], k), "ean": topk_keep(s["ean"], k),
            "reap_modality": modality_keep(s["reap"], s["reap_answer"], s["reap_vision"], k, guard)}


def jaccard(a: list[list[int]], b: list[list[int]]) -> list[float]:
    out = []
    for x, y in zip(a, b):
        sx, sy = set(x), set(y)
        out.append(len(sx & sy) / len(sx | sy) if sx | sy else 1.0)
    return out


def half_split(acc: np.ndarray, k: int, guard: int) -> dict[str, dict]:
    """Keep-sets of every criterion on each half of the calibration rows, and their per-layer Jaccard."""
    a = candidate_keeps(acc[:, 0:1], k, guard)
    b = candidate_keeps(acc[:, 1:2], k, guard)
    out = {}
    for c in CRITERIA:
        j = jaccard(a[c], b[c])
        out[c] = {"per_layer": [round(x, 4) for x in j], "mean": float(np.mean(j)), "min": float(np.min(j))}
    return out


def decide(nll: dict[str, float], keeps: dict[str, list[list[int]]], jaccard_mean: dict[str, float], doubled: bool,
           tie_tol: float = TIE_TOL) -> dict:
    """The pre-registered rule (addendum 2.3 step 2). nll: token-weighted mean answer-token NLL per criterion."""
    best = min(nll[c] for c in CRITERIA)
    tied = [c for c in CRITERIA if nll[c] <= best + tie_tol or keeps[c] == keeps[min(CRITERIA, key=lambda x: nll[x])]]
    chosen = "reap" if "reap" in tied else tied[0]
    double = jaccard_mean[chosen] < JACCARD_MIN and not doubled
    return {"chosen": chosen, "best_nll": best, "tied": tied, "tie_tol": tie_tol,
            "chosen_jaccard_mean": jaccard_mean[chosen], "jaccard_min": JACCARD_MIN, "doubled": doubled,
            "action": "double" if double else "final",
            "jaccard_below_threshold_after_doubling": bool(doubled and jaccard_mean[chosen] < JACCARD_MIN)}


# ---------------------------------------------------------------------------------------------------- calibrate CLI

def _calib_dir(work) -> Path:
    d = Path(work) / "calib"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _load_shard(p: Path) -> dict:
    with np.load(p, allow_pickle=False) as z:
        return {"acc": z["acc"], "rows": z["rows"], "tokens": z["tokens"], "meta": json.loads(str(z["meta"]))}


def _save_shard(p: Path, stats_acc: np.ndarray, rows: list[int], tokens: np.ndarray, meta: dict) -> None:
    tmp = p.with_name(p.name + ".tmp.npz")
    np.savez(tmp, acc=stats_acc, rows=np.asarray(sorted(rows), dtype=np.int64), tokens=tokens,
             meta=np.asarray(json.dumps(meta)))
    os.replace(tmp, p)


def existing_shards(work) -> dict[tuple[str, int], Path]:
    """(plan id, worker) -> shard file; a final shard supersedes its partial."""
    out: dict[tuple[str, int], Path] = {}
    for p in sorted(_calib_dir(work).glob("shard_*_w*.npz")):
        m = re.match(r"shard_(?P<plan>[0-9a-f]+)_w(?P<w>\d+)(?P<part>\.partial)?\.npz$", p.name)
        if not m:
            continue
        key = (m["plan"], int(m["w"]))
        if m["part"] and key in out:
            continue
        out[key] = p
    return out


def done_rows(work) -> set[int]:
    done: set[int] = set()
    for p in existing_shards(work).values():
        done |= set(int(x) for x in _load_shard(p)["rows"])
    return done


def cmd_calibrate_plan(work, n_cal: int, workers: int) -> dict:
    rows = load_rows(work)
    if n_cal > len(rows["pools"]["cal"]):
        raise SystemExit(f"rows.json lists {len(rows['pools']['cal'])} calibration rows, fewer than {n_cal}")
    remaining = sorted(set(range(n_cal)) - done_rows(work))
    plan_id = hashlib.sha256(f"{now()}:{os.getpid()}:{n_cal}:{workers}".encode()).hexdigest()[:12]
    plan = {"plan": plan_id, "created": now(), "n_cal": n_cal, "workers": workers,
            "rows_sha256": sha256_file(Path(work) / "rows.json"),
            "assign": [remaining[i::workers] for i in range(workers)], "already_done": n_cal - len(remaining)}
    write_json(_calib_dir(work) / "current_plan.json", plan)
    print(f"plan {plan_id}: {len(remaining)} rows to do over {workers} workers ({plan['already_done']} done)")
    return plan


def cmd_calibrate_worker(work, model_dir, worker: int, save_every: int = 128) -> int:
    import torch

    require_allowed_gpu()
    plan = json.loads((_calib_dir(work) / "current_plan.json").read_text())
    if plan["rows_sha256"] != sha256_file(Path(work) / "rows.json"):
        raise SystemExit("rows.json changed since the plan")
    rows = load_rows(work)
    if rows["model_fingerprint"] != fingerprint(model_dir):
        raise SystemExit("the model differs from the one rows.json was rendered with")
    mine = plan["assign"][worker]
    final = _calib_dir(work) / f"shard_{plan['plan']}_w{worker}.npz"
    partial = _calib_dir(work) / f"shard_{plan['plan']}_w{worker}.partial.npz"
    if final.exists() or not mine:
        print(f"worker {worker}: nothing to do ({'final shard exists' if final.exists() else 'no rows assigned'})")
        return 0
    from swift import get_model_processor

    set_image_env()
    t0 = time.time()
    model, processor = get_model_processor(str(model_dir), torch_dtype=torch.bfloat16, attn_impl="flash_attn",
                                           use_hf=True, device_map="cuda", model_type=MODEL_TYPE)
    model.eval()
    g = geometry(model_dir)
    device = next(model.parameters()).device
    stats = ReapStats(g["num_hidden_layers"], g["num_experts"], g["num_experts_per_tok"], device)
    done: list[int] = []
    if partial.exists():
        sh = _load_shard(partial)
        stats.acc.copy_(torch.as_tensor(sh["acc"], device=device))
        stats.tokens[:] = sh["tokens"]
        done = [int(x) for x in sh["rows"]]
        stats.rows[:] = [sum(1 for x in done if x % 2 == h) for h in (0, 1)]
        print(f"worker {worker}: resuming with {len(done)} rows done")
    undo = instrument_experts(model, stats)
    enc = RowEncoder(model_dir, rows["data"]["path"], rows["max_tokens"], rows["image_root"], processor=processor)
    meta = {"plan": plan["plan"], "worker": worker, "model": str(Path(model_dir).resolve()),
            "model_fingerprint": rows["model_fingerprint"], "rows_sha256": plan["rows_sha256"], "versions": versions(),
            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES")}
    done_set = set(done)
    todo = [i for i in mine if i not in done_set]
    cal = rows["pools"]["cal"]
    print(f"worker {worker}: {len(todo)} rows ({time.time() - t0:.0f} s to load)", flush=True)

    def gen():
        for idx in todo:
            e, reason, _ = enc.encode_item(cal[idx])
            if e is None:
                raise RuntimeError(f"calibration row {idx} no longer renders ({reason})")
            yield idx, e

    def on_row(idx):
        done.append(idx)
        if len(done) % save_every == 0:
            _save_shard(partial, stats.numpy(), done, stats.tokens, {**meta, "partial": True})
            print(f"worker {worker}: {len(done)}/{len(mine)} rows, {time.time() - t0:.0f} s", flush=True)

    calibrate_rows(model, stats, gen(), device, on_row)
    undo()
    _save_shard(final, stats.numpy(), done, stats.tokens, {**meta, "partial": False, "seconds": time.time() - t0})
    if partial.exists():
        partial.unlink()
    print(f"worker {worker}: done, {len(done)} rows in {time.time() - t0:.0f} s")
    return 0


def cmd_calibrate_merge(work, n_cal: int) -> dict:
    rows = load_rows(work)
    shards = existing_shards(work)
    acc, tokens, seen, fps = None, np.zeros((2, len(CLASSES)), dtype=np.int64), set(), set()
    used = []
    for key, p in sorted(shards.items()):
        sh = _load_shard(p)
        r = set(int(x) for x in sh["rows"])
        if not r:
            continue
        if max(r) >= n_cal:
            print(f"ignoring {p.name}: rows beyond {n_cal}")
            continue
        if r & seen:
            raise SystemExit(f"{p.name}: rows counted twice ({sorted(r & seen)[:5]})")
        seen |= r
        fps.add(sh["meta"]["model_fingerprint"])
        acc = sh["acc"].copy() if acc is None else acc + sh["acc"]
        tokens += sh["tokens"]
        used.append(p.name)
    if seen != set(range(n_cal)):
        raise SystemExit(f"calibration incomplete: {n_cal - len(seen)} of {n_cal} rows missing")
    if fps != {rows["model_fingerprint"]}:
        raise SystemExit(f"shards from another model: {fps}")
    np.savez(Path(work) / "stats.npz.tmp.npz", acc=acc, tokens=tokens, n_cal=np.asarray(n_cal))
    os.replace(Path(work) / "stats.npz.tmp.npz", Path(work) / "stats.npz")
    count = acc.sum(axis=(1, 2))[:, 0]                                # [L, E]
    summary = {"created": now(), "n_cal": n_cal, "shards": used, "model_fingerprint": rows["model_fingerprint"],
               "rows_sha256": sha256_file(Path(work) / "rows.json"), "stats_sha256": sha256_file(Path(work) / "stats.npz"),
               "tokens": {f"half{h}": dict(zip(CLASSES, map(int, tokens[h]))) for h in (0, 1)},
               "routed_pairs_per_layer": int(count[0].sum()),
               "experts_never_routed_per_layer": [int((c == 0).sum()) for c in count]}
    write_json(Path(work) / "stats.json", summary)
    print(json.dumps({k: summary[k] for k in ("n_cal", "tokens", "routed_pairs_per_layer", "stats_sha256")}, indent=1))
    return summary


def cmd_calibrate(a) -> int:
    work = check_output_dir(a.work)
    if a.plan:
        cmd_calibrate_plan(work, a.n_cal, a.workers)
        return 0
    if a.merge:
        cmd_calibrate_merge(work, a.n_cal)
        return 0
    if a.model is None:
        raise SystemExit("--model is needed")
    assert_not_quarantined(a.model)
    if a.worker is not None:
        return cmd_calibrate_worker(work, a.model, a.worker, a.save_every)
    require_allowed_gpu()                                      # single process: plan, one worker, merge
    cmd_calibrate_plan(work, a.n_cal, 1)
    cmd_calibrate_worker(work, a.model, 0, a.save_every)
    cmd_calibrate_merge(work, a.n_cal)
    return 0


# ---------------------------------------------------------------------------------------------------- select CLI

def cmd_select_precheck(work, k: int, guard: int) -> int:
    stats_p = Path(work) / "stats.npz"
    with np.load(stats_p) as z:
        acc, n_cal = z["acc"], int(z["n_cal"])
    rows = load_rows(work)
    keeps = candidate_keeps(acc, k, guard)
    hs = half_split(acc, k, guard)
    sc = criterion_scores(acc)
    overlaps = {f"{a_}|{b_}": float(np.mean(jaccard(keeps[a_], keeps[b_])))
                for i, a_ in enumerate(CRITERIA) for b_ in CRITERIA[i + 1:]}
    retained = {}
    for c in CRITERIA:
        kept_mask = np.zeros_like(sc["frequency"], dtype=bool)
        for li, kl in enumerate(keeps[c]):
            kept_mask[li, kl] = True
        retained[c] = {"routed_pairs": float((sc["frequency"] * kept_mask).sum() / max(sc["frequency"].sum(), 1)),
                       "reap_mass": float((sc["reap"] * kept_mask).sum() / max(sc["reap"].sum(), 1e-300))}
    doubled = n_cal > rows["n_cal"]
    doc = {"created": now(), "k": k, "guard": guard, "n_cal": n_cal, "doubled": doubled,
           "stats_sha256": sha256_file(stats_p), "model_fingerprint": rows["model_fingerprint"],
           "num_experts": int(acc.shape[-1]), "num_layers": int(acc.shape[0]), "criteria": list(CRITERIA),
           "keeps": keeps, "half_split": hs, "criterion_overlap_mean_jaccard": overlaps,
           "retained_fraction": retained}
    doc["candidates_sha256"] = sha256_json({"keeps": keeps, "stats": doc["stats_sha256"], "k": k, "guard": guard})
    write_json(Path(work) / "candidates.json", doc)
    jm = {c: hs[c]["mean"] for c in CRITERIA}
    print(json.dumps({"n_cal": n_cal, "half_split_mean_jaccard": jm, "overlaps": overlaps}, indent=1))
    if not doubled and all(v < JACCARD_MIN for v in jm.values()):
        print(f"every candidate's mean half-split Jaccard < {JACCARD_MIN}: double the calibration rows (exit 3)")
        return 3
    return 0


def _select_dir(work) -> Path:
    d = Path(work) / "select"
    d.mkdir(parents=True, exist_ok=True)
    return d


def read_part(p: Path, repair: bool = False) -> list[dict]:
    """The complete records of a selection part file. A worker killed mid-write leaves a broken last line: it is
    ignored (the row is redone), and with repair=True the file is rewritten without it before appending."""
    if not p.exists():
        return []
    good, broken = [], 0
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
            if not isinstance(r, dict) or "idx" not in r:
                raise ValueError
            good.append(r)
        except (json.JSONDecodeError, ValueError):
            broken += 1
    if repair and (broken or not p.read_bytes().endswith(b"\n")) and p.stat().st_size:
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in good))
        os.replace(tmp, p)
    return good


def cmd_select_worker(work, model_dir, worker: int, workers: int) -> int:
    import torch

    require_allowed_gpu()
    cands = json.loads((Path(work) / "candidates.json").read_text())
    rows = load_rows(work)
    if rows["model_fingerprint"] != fingerprint(model_dir) or cands["model_fingerprint"] != rows["model_fingerprint"]:
        raise SystemExit("the model differs from the one the rows and candidates were made with")
    tag = cands["candidates_sha256"][:12]
    part = _select_dir(work) / f"part_{tag}_w{worker}.jsonl"
    done = {int(r["idx"]) for r in read_part(part, repair=True)}
    sel = rows["pools"]["sel"]
    todo = [i for i in range(worker, len(sel), workers) if i not in done]
    if not todo:
        print(f"worker {worker}: nothing to do")
        return 0
    from swift import get_model_processor

    set_image_env()
    t0 = time.time()
    model, processor = get_model_processor(str(model_dir), torch_dtype=torch.bfloat16, attn_impl="flash_attn",
                                           experts_impl="grouped_mm", use_hf=True, device_map="cuda",
                                           model_type=MODEL_TYPE)
    model.eval()
    device = next(model.parameters()).device
    routers = install_router_masks(model)
    keeps = {c: cands["keeps"][c] for c in CRITERIA}
    route_counts = torch.zeros(len(CRITERIA), len(routers), routers[0].num_experts, dtype=torch.long, device=device)
    enc = RowEncoder(model_dir, rows["data"]["path"], rows["max_tokens"], rows["image_root"], processor=processor)
    print(f"worker {worker}: {len(todo)} rows ({time.time() - t0:.0f} s to load)", flush=True)
    with open(part, "a") as out:
        for n, idx in enumerate(todo, 1):
            e, reason, _ = enc.encode_item(sel[idx])
            if e is None:
                raise RuntimeError(f"selection row {idx} no longer renders ({reason})")
            r = select_row(model, routers, keeps, e, device, route_counts)
            out.write(json.dumps({"idx": idx, "line": sel[idx]["line"], **r}) + "\n")
            out.flush()
            if n % 32 == 0:
                print(f"worker {worker}: {n}/{len(todo)} rows, {time.time() - t0:.0f} s", flush=True)
    np.save(_select_dir(work) / f"routes_{tag}_w{worker}.npy", route_counts.cpu().numpy())
    print(f"worker {worker}: done in {time.time() - t0:.0f} s")
    return 0


def cmd_select_decide(work) -> int:
    cands = json.loads((Path(work) / "candidates.json").read_text())
    rows = load_rows(work)
    tag = cands["candidates_sha256"][:12]
    got: dict[int, dict] = {}
    for p in sorted(_select_dir(work).glob(f"part_{tag}_w*.jsonl")):
        for r in read_part(p):
            got.setdefault(int(r["idx"]), r)
    n_sel = len(rows["pools"]["sel"])
    if set(got) != set(range(n_sel)):
        raise SystemExit(f"selection incomplete: {n_sel - len(got)} of {n_sel} rows missing")
    n_tok = sum(r["n_ans"] for r in got.values())
    res = {}
    for c in ("ref",) + CRITERIA:
        nll = sum(r["nll"][c] for r in got.values()) / n_tok
        macro = float(np.mean([r["nll"][c] / r["n_ans"] for r in got.values()]))
        res[c] = {"nll": nll, "nll_row_mean": macro}
        if c != "ref":
            res[c]["kl"] = sum(r["kl"][c] for r in got.values()) / n_tok
            res[c]["kl_row_mean"] = float(np.mean([r["kl"][c] / r["n_ans"] for r in got.values()]))
    jm = {c: cands["half_split"][c]["mean"] for c in CRITERIA}
    d = decide({c: res[c]["nll"] for c in CRITERIA}, cands["keeps"], jm, cands["doubled"])
    routes = sorted(_select_dir(work).glob(f"routes_{tag}_w*.npy"))
    unused = None
    if routes:
        rc = sum(np.load(p) for p in routes)                          # [criteria, L, E]
        unused = {}
        for ci, c in enumerate(CRITERIA):
            per_layer = [int(sum(1 for e in cands["keeps"][c][li] if rc[ci, li, e] == 0)) for li in range(rc.shape[1])]
            unused[c] = {"kept_experts_without_tokens_max": max(per_layer), "total": sum(per_layer)}
    report = {"created": now(), "rule": "lowest token-weighted answer-token NLL on the selection rows; within "
              f"{TIE_TOL} nats/token (or an identical keep-set) = tied, ties to REAP; mean half-split Jaccard of the "
              f"chosen < {JACCARD_MIN} doubles the calibration rows once",
              "n_sel": n_sel, "answer_tokens": n_tok, "n_cal": cands["n_cal"], "k": cands["k"],
              "guard": cands["guard"], "results": res, "decision": d,
              "half_split_mean_jaccard": jm, "criterion_overlap_mean_jaccard": cands["criterion_overlap_mean_jaccard"],
              "retained_fraction": cands["retained_fraction"], "kept_experts_unrouted_on_selection_rows": unused,
              "candidates_sha256": cands["candidates_sha256"], "stats_sha256": cands["stats_sha256"],
              "model_fingerprint": cands["model_fingerprint"]}
    write_json(Path(work) / "select_report.json", report)
    print(json.dumps({"results": res, "decision": d}, indent=1))
    if d["action"] == "double":
        print(f"chosen {d['chosen']}: mean half-split Jaccard {d['chosen_jaccard_mean']:.3f} < {JACCARD_MIN}: "
              "double the calibration rows (exit 3)")
        return 3
    keep = {"created": now(), "k": cands["k"], "num_layers": cands["num_layers"], "num_experts": cands["num_experts"],
            "criterion": d["chosen"], "keep": cands["keeps"][d["chosen"]], "n_cal": cands["n_cal"],
            "model": rows["model"], "model_fingerprint": cands["model_fingerprint"],
            "stats_sha256": cands["stats_sha256"], "candidates_sha256": cands["candidates_sha256"],
            "rows_sha256": sha256_file(Path(work) / "rows.json"),
            "select_report_sha256": sha256_file(Path(work) / "select_report.json")}
    write_json(Path(work) / "keep_experts.json", keep)
    print(f"keep_experts.json: criterion {d['chosen']}, K {cands['k']}")
    return 0


def cmd_select(a) -> int:
    work = check_output_dir(a.work)
    if a.precheck:
        return cmd_select_precheck(work, a.k, a.guard)
    if a.decide:
        return cmd_select_decide(work)
    if a.worker is None or a.model is None:
        raise SystemExit("select needs --precheck, --decide, or --worker with --model")
    assert_not_quarantined(a.model)
    return cmd_select_worker(work, a.model, a.worker, a.workers)


# ---------------------------------------------------------------------------------------------------- slice

def load_keep(path: str | Path, n_layers: int, n_experts: int) -> list[list[int]]:
    """The keep lists of keep_experts.json: one list per layer, one K for all, strictly increasing ids in [0, E)."""
    assert_not_quarantined(path)
    doc = json.loads(Path(path).read_text())
    keep = doc["keep"] if isinstance(doc, dict) else doc
    if len(keep) != n_layers:
        raise ValueError(f"keep has {len(keep)} layers, the model {n_layers}")
    ks = {len(k) for k in keep}
    if len(ks) != 1:
        raise ValueError(f"non-uniform keep counts {sorted(ks)}: one global K only (transformers and vLLM take one)")
    for li, k in enumerate(keep):
        if any(not isinstance(e, int) for e in k) or any(b <= a for a, b in zip(k, k[1:])) or k[0] < 0 or \
                k[-1] >= n_experts:
            raise ValueError(f"layer {li}: kept ids must be strictly increasing ints in [0, {n_experts})")
    if isinstance(doc, dict) and doc.get("k") not in (None, len(keep[0])):
        raise ValueError(f"keep file says k={doc['k']} but lists {len(keep[0])}")
    return [list(k) for k in keep]


@dataclass
class Out:
    name: str                 # output tensor name
    dtype: str
    shape: list
    src: str                  # source tensor name
    file: Path
    start: int
    end: int
    rows: list | None = None  # dim-0 rows of the source tensor to keep (None = whole tensor)

    @property
    def nbytes(self) -> int:
        return numel(self.shape) * DTYPE_BYTES[self.dtype]


def plan_slice(model_dir: str | Path, keep: list[list[int]]) -> tuple[list[Out], dict]:
    """The output tensors of the pruned checkpoint and the layout facts, from safetensors headers only."""
    g = geometry(model_dir)
    L, E = g["num_hidden_layers"], g["num_experts"]
    K = len(keep[0])
    pos = [{e: i for i, e in enumerate(k)} for k in keep]
    outs: list[Out] = []
    layout: dict[int, set] = defaultdict(set)
    seen_router, fused_seen, expert_seen = set(), defaultdict(set), defaultdict(set)
    dropped = Counter()
    for name, dtype, shape, fp, s, e in iter_tensors(weight_files(model_dir)):
        shape = [int(x) for x in shape]
        if name.startswith("mtp."):
            dropped["mtp"] += numel(shape)
            continue
        m = FUSED_RE.match(name)
        if m:
            li = int(m["layer"])
            if li >= L or not shape or shape[0] != E:
                raise ValueError(f"{name} {shape}: expected [{E}, ...] in a layer < {L}")
            layout[li].add("fused")
            fused_seen[li].add(m["proj"])
            outs.append(Out(name, dtype, [K] + shape[1:], name, fp, s, e, keep[li]))
            dropped["routed"] += (E - K) * numel(shape[1:])
            continue
        m = EXPERT_RE.match(name)
        if m:
            li, j = int(m["layer"]), int(m["expert"])
            if li >= L or j >= E:
                raise ValueError(f"{name}: layer or expert id out of range")
            layout[li].add("per_expert")
            expert_seen[li].add((j, m["proj"]))
            if j in pos[li]:
                outs.append(Out(f"{m['prefix']}{pos[li][j]}.{m['proj']}.weight", dtype, shape, name, fp, s, e))
            else:
                dropped["routed"] += numel(shape)
            continue
        m = ROUTER_RE.match(name)
        if m:
            li = int(m["layer"])
            if li >= L or shape[0] != E:
                raise ValueError(f"{name} {shape}: expected [{E}, hidden] in a layer < {L}")
            seen_router.add(li)
            outs.append(Out(name, dtype, [K] + shape[1:], name, fp, s, e, keep[li]))
            dropped["router"] += (E - K) * numel(shape[1:])
            continue
        outs.append(Out(name, dtype, shape, name, fp, s, e))
    problems = []
    for li in range(L):
        lay = layout.get(li, set())
        if len(lay) != 1:
            problems.append(f"layer {li}: routed-expert layout {sorted(lay) or 'missing'}")
        elif lay == {"fused"} and fused_seen[li] != {"gate_up_proj", "down_proj"}:
            problems.append(f"layer {li}: fused tensors {sorted(fused_seen[li])}")
        elif lay == {"per_expert"} and expert_seen[li] != {(j, p) for j in range(E) for p in
                                                            ("gate_proj", "up_proj", "down_proj")}:
            problems.append(f"layer {li}: {len(expert_seen[li])} of {3 * E} per-expert tensors")
        if li not in seen_router:
            problems.append(f"layer {li}: router mlp.gate.weight missing")
    if problems:
        raise ValueError("; ".join(problems[:5]))
    layouts = {next(iter(v)) for v in layout.values()}
    names = [o.name for o in outs]
    if len(names) != len(set(names)):
        raise ValueError("output tensor names collide")
    return outs, {"layout": layouts.pop() if len(layouts) == 1 else sorted(layouts), "num_layers": L,
                  "num_experts_before": E, "k": K, "params_dropped": dict(dropped)}


def _emit(out, o: Out) -> int:
    n = 0
    with open(o.file, "rb") as f:
        if o.rows is None:
            f.seek(o.start)
            remaining = o.end - o.start
            while remaining:
                b = f.read(min(remaining, CHUNK))
                if not b:
                    raise EOFError(f"{o.file} truncated")
                out.write(b)
                n += len(b)
                remaining -= len(b)
            return n
        rb = numel(o.shape[1:]) * DTYPE_BYTES[o.dtype]
        rows = o.rows
        i = 0
        while i < len(rows):                         # runs of consecutive rows in one read (<= 64 MiB)
            j = i
            while j + 1 < len(rows) and rows[j + 1] == rows[j] + 1 and (j + 2 - i) * rb <= CHUNK:
                j += 1
            f.seek(o.start + rows[i] * rb)
            b = f.read((j - i + 1) * rb)
            if len(b) != (j - i + 1) * rb:
                raise EOFError(f"short read in {o.src}")
            out.write(b)
            n += len(b)
            i = j + 1
    return n


def _write_shard(path: Path, outs: list[Out]) -> None:
    header, off = {}, 0
    for o in outs:
        header[o.name] = {"dtype": o.dtype, "shape": o.shape, "data_offsets": [off, off + o.nbytes]}
        off += o.nbytes
    header["__metadata__"] = {"format": "pt"}
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * ((8 - len(raw) % 8) % 8)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        for o in outs:
            n = _emit(f, o)
            if n != o.nbytes:
                raise RuntimeError(f"{o.name}: wrote {n} bytes, expected {o.nbytes}")
    os.replace(tmp, path)


def write_sharded(out_dir: Path, outs: list[Out], max_shard_bytes: int = MAX_SHARD_BYTES) -> list[Path]:
    outs = sorted(outs, key=lambda o: o.name)
    shards, cur, size = [], [], 0
    for o in outs:
        if cur and size + o.nbytes > max_shard_bytes:
            shards.append(cur)
            cur, size = [], 0
        cur.append(o)
        size += o.nbytes
    if cur:
        shards.append(cur)
    if len(shards) == 1:
        _write_shard(out_dir / "model.safetensors", shards[0])
        return [out_dir / "model.safetensors"]
    written, weight_map = [], {}
    for i, sh in enumerate(shards, 1):
        fname = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
        _write_shard(out_dir / fname, sh)
        weight_map.update({o.name: fname for o in sh})
        written.append(out_dir / fname)
    write_json(out_dir / INDEX, {"metadata": {"total_size": sum(o.nbytes for o in outs)}, "weight_map": weight_map})
    return written


def moe_census(model_dir: str | Path) -> dict:
    """Parameter census of a Qwen3_5Moe directory from headers: total and active without MTP (active = total -
    routed x (1 - top_k / E)), routed experts per layer, router shapes, layout."""
    g = geometry(model_dir)
    L, E, k = g["num_hidden_layers"], g["num_experts"], g["num_experts_per_tok"]
    total = routed = router = mtp = 0
    per_layer: dict[int, set] = defaultdict(set)
    fused_rows: dict[int, set] = defaultdict(set)
    router_shapes, layouts, dtypes = {}, set(), Counter()
    for name, dtype, shape, *_ in iter_tensors(weight_files(model_dir)):
        n = numel(shape)
        if name.startswith("mtp."):
            mtp += n
            continue
        total += n
        dtypes[dtype] += n
        if (m := FUSED_RE.match(name)):
            routed += n
            layouts.add("fused")
            fused_rows[int(m["layer"])].add(int(shape[0]))
        elif (m := EXPERT_RE.match(name)):
            routed += n
            layouts.add("per_expert")
            per_layer[int(m["layer"])].add(int(m["expert"]))
        elif (m := ROUTER_RE.match(name)):
            router += n
            router_shapes[int(m["layer"])] = [int(x) for x in shape]
    experts_per_layer = []
    for li in range(L):
        if li in fused_rows:
            experts_per_layer.append(sorted(fused_rows[li])[0] if len(fused_rows[li]) == 1 else -1)
        else:
            ids = per_layer.get(li, set())
            experts_per_layer.append(len(ids) if ids == set(range(len(ids))) else -1)
    active = total - routed + (routed * k // E if E else 0)
    return {"total": total, "active": active, "routed": routed, "router": router, "mtp_params": mtp,
            "layout": sorted(layouts), "experts_per_layer": experts_per_layer, "router_shapes": router_shapes,
            "num_experts_config": E, "top_k": k, "num_layers": L, "dtypes": dict(dtypes),
            "routed_exact_division": (routed * k) % E == 0 if E else True}


def copy_siblings(src: Path, dst: Path) -> dict:
    copied, skipped = [], []
    for p in sorted(src.iterdir()):
        if not p.is_file():
            continue
        if NOT_COPIED.search(p.name):
            if p.suffix != ".safetensors" and p.name not in (INDEX, "config.json"):
                skipped.append(p.name)
            continue
        shutil.copyfile(p, dst / p.name)
        copied.append(p.name)
    return {"copied": copied, "not_copied": skipped}


def slice_checkpoint(model_dir: str | Path, keep_path: str | Path, out_dir: str | Path, *,
                     max_shard_bytes: int = MAX_SHARD_BYTES, hash_outputs: bool = True,
                     allow_other_source: bool = False) -> dict:
    model_dir, out_dir = Path(model_dir), check_output_dir(out_dir)
    assert_not_quarantined(model_dir)
    if out_dir == model_dir.resolve():
        raise ValueError("the output directory must differ from the source")
    if out_dir.exists() and any(out_dir.iterdir()) and not (out_dir / "prune_manifest.json").is_file():
        raise SystemExit(f"refused: {out_dir} is not empty and holds no prune_manifest.json of an earlier slice: slice "
                         "writes only into a new or empty directory, or over its own earlier output (it replaces the "
                         "*.safetensors and the index there), never over another model folder")
    g = geometry(model_dir)
    keep = load_keep(keep_path, g["num_hidden_layers"], g["num_experts"])
    kdoc = json.loads(Path(keep_path).read_text())
    src_fp = fingerprint(model_dir)
    if isinstance(kdoc, dict) and kdoc.get("model_fingerprint") and kdoc["model_fingerprint"] != src_fp \
            and not allow_other_source:
        raise ValueError("keep_experts.json was computed on another model (fingerprint differs); this slices only the "
                         "X_U export the calibration ran on")
    if len(keep[0]) < g["num_experts_per_tok"]:
        raise ValueError(f"K={len(keep[0])} < top_k={g['num_experts_per_tok']}")
    outs, facts = plan_slice(model_dir, keep)
    need = sum(o.nbytes for o in outs)
    out_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out_dir).free
    if free - need < MIN_FREE_BYTES:
        raise SystemExit(f"refused: {free / 1e9:.0f} GB free, the slice needs {need / 1e9:.1f} GB and the floor is "
                         f"{MIN_FREE_BYTES / 2**30:.0f} GiB")
    for old in list(out_dir.glob("*.safetensors")) + list(out_dir.glob(INDEX)):
        old.unlink()
    t0 = time.time()
    shards = write_sharded(out_dir, outs, max_shard_bytes)
    src_cfg_text = (model_dir / "config.json").read_text()
    cfg = json.loads(src_cfg_text)
    text_config(cfg)["num_experts"] = facts["k"]
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    sib = copy_siblings(model_dir, out_dir)
    census = moe_census(out_dir)
    manifest = {"created": now(), "tool": "tools/moe/prune_experts.py slice", "source": str(model_dir.resolve()),
                "source_fingerprint": src_fp, "keep_file": str(Path(keep_path).resolve()),
                "keep_sha256": sha256_file(keep_path), "criterion": kdoc.get("criterion") if isinstance(kdoc, dict) else None,
                "k": facts["k"], "keep": keep, **facts, "census": census,
                "config_change": {"text_config.num_experts": [g["num_experts"], facts["k"]]},
                "config_source_formatting_kept": src_cfg_text == json.dumps(json.loads(src_cfg_text), indent=2) + "\n",
                "siblings": sib, "shards": [p.name for p in shards], "bytes": need,
                "seconds": round(time.time() - t0, 1)}
    if hash_outputs:
        manifest["shard_sha256"] = {p.name: sha256_file(p) for p in shards}
    write_json(out_dir / "prune_manifest.json", manifest)
    return manifest


def cmd_slice(a) -> int:
    m = slice_checkpoint(a.model, a.keep, a.out, max_shard_bytes=int(a.max_shard_gib * (1 << 30)),
                         hash_outputs=not a.no_hash, allow_other_source=a.allow_other_source)
    c = m["census"]
    print(json.dumps({"out": str(Path(a.out).resolve()), "layout": m["layout"], "k": m["k"], "total": c["total"],
                      "active": c["active"], "shards": len(m["shards"]), "seconds": m["seconds"]}, indent=1))
    return 0


# ---------------------------------------------------------------------------------------------------- MS1: static

def _read(fp: Path, start: int, n: int) -> bytes:
    with open(fp, "rb") as f:
        f.seek(start)
        b = f.read(n)
    if len(b) != n:
        raise EOFError(f"short read in {fp}")
    return b


def _equal_ranges(fa: Path, sa: int, fb: Path, sb: int, n: int) -> bool:
    with open(fa, "rb") as a, open(fb, "rb") as b:
        a.seek(sa)
        b.seek(sb)
        while n:
            m = min(n, CHUNK)
            if a.read(m) != b.read(m):
                return False
            n -= m
    return True


def ms1_bytes(source: Path, pruned: Path, keep: list[list[int]]) -> dict:
    """Every pruned tensor equals its source bytes (kept rows of a sliced tensor, a renumbered expert's whole tensor,
    anything else whole); every source tensor except mtp.* and the dropped experts is present; same dtypes."""
    outs, facts = plan_slice(source, keep)
    want = {o.name: o for o in outs}
    got = {n: (dt, [int(x) for x in sh], fp, s, e) for n, dt, sh, fp, s, e in iter_tensors(weight_files(pruned))}
    problems = []
    missing, extra = sorted(set(want) - set(got)), sorted(set(got) - set(want))
    if missing:
        problems.append(f"{len(missing)} tensors missing, e.g. {missing[:2]}")
    if extra:
        problems.append(f"{len(extra)} unexpected tensors, e.g. {extra[:2]}")
    checked = 0
    for name in sorted(set(want) & set(got)):
        o, (dt, sh, fp, s, e) = want[name], got[name]
        if dt != o.dtype or sh != o.shape:
            problems.append(f"{name}: {dt} {sh}, expected {o.dtype} {o.shape}")
            continue
        if o.rows is None:
            ok = (e - s) == (o.end - o.start) and _equal_ranges(fp, s, o.file, o.start, e - s)
        else:
            rb = numel(o.shape[1:]) * DTYPE_BYTES[o.dtype]
            ok = all(_equal_ranges(fp, s + i * rb, o.file, o.start + r * rb, rb) for i, r in enumerate(o.rows))
        if not ok:
            problems.append(f"{name}: bytes differ from the source")
        checked += 1
    return {"ok": not problems, "tensors_checked": checked, "layout": facts["layout"], "problems": problems[:20]}


def ms1_census(pruned: Path, source: Path, k: int, pinned: bool = True) -> dict:
    c = moe_census(pruned)
    s = moe_census(source)
    g = geometry(source)
    L, H, I = g["num_hidden_layers"], g["hidden_size"], g["moe_intermediate_size"]
    per = 3 * H * I
    exp_total = s["total"] - L * (g["num_experts"] - k) * (per + H)
    exp_active = exp_total - L * (k - g["num_experts_per_tok"]) * per
    problems = []
    if c["mtp_params"]:
        problems.append("mtp.* tensors present")
    if c["experts_per_layer"] != [k] * L:
        problems.append(f"experts per layer {sorted(set(c['experts_per_layer']))}, expected {k}")
    if any(v != [k, H] for v in c["router_shapes"].values()) or len(c["router_shapes"]) != L:
        problems.append(f"router shapes {sorted({tuple(v) for v in c['router_shapes'].values()})}, expected [{k}, {H}]")
    if c["num_experts_config"] != k:
        problems.append(f"config num_experts {c['num_experts_config']} != {k}")
    if (c["total"], c["active"]) != (exp_total, exp_active):
        problems.append(f"total/active {c['total']:,}/{c['active']:,} != {exp_total:,}/{exp_active:,} (from the source)")
    pin = None
    if pinned:
        pin = {"total": MS1_TOTAL.get(k), "active": MS1_ACTIVE.get(k), "source_total": QWEN36_TOTAL_256,
               "geometry": QWEN36_GEOMETRY}
        if pin["total"] is None:
            problems.append(f"no pinned census for K={k}")
        elif (c["total"], c["active"]) != (pin["total"], pin["active"]):
            problems.append(f"total/active {c['total']:,}/{c['active']:,} != pinned {pin['total']:,}/{pin['active']:,} "
                            "(untrimmed)")
        if s["total"] != QWEN36_TOTAL_256 or any(g[x] != v for x, v in QWEN36_GEOMETRY.items()):
            problems.append("the source is not the untrimmed Qwen3.6-35B-A3B geometry (trimmed vocabulary or another "
                            "model)")
    return {"ok": not problems, "census": c, "expected": {"total": exp_total, "active": exp_active}, "pinned": pin,
            "problems": problems}


def ms1_config(source: Path, pruned: Path, k: int) -> dict:
    a = json.loads((source / "config.json").read_text())
    b = json.loads((pruned / "config.json").read_text())
    problems = []
    ta, tb = text_config(a), text_config(b)
    if tb.get("num_experts") != k:
        problems.append(f"num_experts {tb.get('num_experts')} != {k}")
    if tb.get("num_experts_per_tok") != ta.get("num_experts_per_tok"):
        problems.append("num_experts_per_tok changed")
    tb2 = dict(tb, num_experts=ta.get("num_experts"))
    b2 = dict(b, text_config=tb2) if "text_config" in b else tb2
    if b2 != a:
        problems.append("config.json differs from the source beyond text_config.num_experts")
    if b.get("architectures") != ["Qwen3_5MoeForConditionalGeneration"]:
        problems.append(f"architectures {b.get('architectures')}")
    return {"ok": not problems, "num_experts": tb.get("num_experts"), "top_k": tb.get("num_experts_per_tok"),
            "problems": problems}


def ms1_siblings(source: Path, pruned: Path) -> dict:
    problems = []
    names = [p.name for p in sorted(source.iterdir()) if p.is_file() and not NOT_COPIED.search(p.name)]
    for n in names:
        q = pruned / n
        if not q.is_file() or q.read_bytes() != (source / n).read_bytes():
            problems.append(f"{n} missing or not byte-identical")
    return {"ok": not problems, "files": names, "problems": problems}


def _layer_weights(model_dir: Path, layer: int) -> dict[str, Any]:
    """One MoE block's tensors as float32 torch tensors in the HF in-memory layout (fused experts)."""
    import torch

    want = {}
    files = weight_files(model_dir)
    pre = None
    per_expert: dict[int, dict[str, Any]] = defaultdict(dict)
    for name, dtype, shape, fp, s, e in iter_tensors(files):
        if name.startswith("mtp."):
            continue
        m = re.match(rf"^(?P<pre>(?:.*\.)?layers\.{layer}\.mlp\.)(?P<rest>.+)$", name)
        if not m:
            continue
        pre = m["pre"]
        arr = _to_torch(_read(fp, s, e - s), dtype, shape)
        rest = m["rest"]
        em = re.match(r"^experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$", rest)
        if em:
            per_expert[int(em.group(1))][em.group(2)] = arr
        else:
            want[rest] = arr
    if pre is None:
        raise ValueError(f"layer {layer} not found in {model_dir}")
    if per_expert:
        ids = sorted(per_expert)
        if ids != list(range(len(ids))):
            raise ValueError(f"layer {layer}: expert ids not contiguous")
        want["experts.gate_up_proj"] = torch.stack([torch.cat([per_expert[j]["gate_proj"], per_expert[j]["up_proj"]], 0)
                                                    for j in ids])
        want["experts.down_proj"] = torch.stack([per_expert[j]["down_proj"] for j in ids])
    return want


def _to_torch(b: bytes, dtype: str, shape):
    import torch

    np_dt = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16, "F64": np.float64}[dtype]
    a = np.frombuffer(b, dtype=np.dtype(np_dt).newbyteorder("<")).reshape([int(x) for x in shape])
    if dtype == "BF16":
        a = (a.astype(np.uint32) << 16).view(np.float32)
    return torch.from_numpy(np.array(a, dtype=np.float32))


def _block(text_cfg: dict, n_experts: int, weights: dict, dtype):
    import torch
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeSparseMoeBlock

    cfg = Qwen3_5MoeTextConfig(hidden_size=text_cfg["hidden_size"], num_experts=n_experts,
                               num_experts_per_tok=text_cfg["num_experts_per_tok"],
                               moe_intermediate_size=text_cfg["moe_intermediate_size"],
                               shared_expert_intermediate_size=text_cfg["shared_expert_intermediate_size"],
                               hidden_act=text_cfg.get("hidden_act", "silu"), num_hidden_layers=1)
    cfg._experts_implementation = "eager"
    blk = Qwen3_5MoeSparseMoeBlock(cfg)
    sd = blk.state_dict()
    missing = set(sd) - set(weights)
    if missing:
        raise ValueError(f"block tensors missing: {sorted(missing)[:4]}")
    blk.load_state_dict({k: weights[k] for k in sd}, strict=True)
    return blk.to(dtype).eval()


def ms1_layer_equivalence(source: Path, pruned: Path, keep: list[list[int]], layers: list[int], n_tokens: int = 512,
                          seed: int = 0) -> dict:
    """Real-layer slice equivalence: the source block with the dropped experts' router logits at -inf against the
    pruned block (eager experts, CPU), on random hidden states. FP32: tokens whose 8th and 9th kept logits are within
    1e-3 of the logits' SD are left out (a near-tie may route either way), at least 90% of the tokens remain, every
    remaining token routes to the same experts and the max error is <= 1e-5 of the largest output. BF16: at least 90%
    of the tokens route identically (BF16 rounding can create exact ties), and on them the max error is <= 2^-7 of the
    largest output (one BF16 step)."""
    import torch
    import torch.nn.functional as F

    tc = text_config(json.loads((source / "config.json").read_text()))
    hid, top_k = int(tc["hidden_size"]), int(tc["num_experts_per_tok"])
    res, ok = {}, True
    for li in layers:
        ws, wp = _layer_weights(source, li), _layer_weights(pruned, li)
        kmap = torch.as_tensor(keep[li], dtype=torch.long)
        out = {}
        for name, dtype, tol in (("fp32", torch.float32, 1e-5), ("bf16", torch.bfloat16, 2.0 ** -7)):
            full = _block(tc, int(ws["gate.weight"].shape[0]), ws, dtype)
            small = _block(tc, len(keep[li]), wp, dtype)
            routers = install_block_router_mask(full)
            set_masks(routers, [keep[li]])
            gen = torch.Generator().manual_seed(seed + li)
            x = torch.randn(1, n_tokens, hid, generator=gen).to(dtype)
            with torch.no_grad():
                ref, got = full(x), small(x)
                # a token whose 8th and 9th kept logits (FP32) nearly tie may route either way: left out
                lg = F.linear(x.reshape(-1, hid).float(), ws["gate.weight"][kmap].float())
                top = torch.topk(lg, top_k + 1, dim=-1).values
                clear = (top[:, top_k - 1] - top[:, top_k]) > 1e-3 * lg.std(dim=-1)
                i_full = full.gate(x)[2]                                  # original ids (masked router)
                i_small = kmap[small.gate(x)[2]]                          # pruned ids mapped back to original ids
                same = torch.sort(i_full, -1).values.eq(torch.sort(i_small, -1).values).all(-1)
                compared = clear if dtype == torch.float32 else same
                d = (ref - got).reshape(-1, hid).float().abs().amax(-1)
                scale = ref.float().abs().max().item() or 1.0
                rel = (d[compared].max().item() / scale) if bool(compared.any()) else float("inf")
            frac = compared.float().mean().item()
            routed_ok = bool(same[clear].all()) if dtype == torch.float32 else True
            passed = frac >= 0.9 and routed_ok and rel <= tol
            out[name] = {"ok": passed, "rel_max_err": rel, "tol": tol, "tokens_compared": int(compared.sum()),
                         "tokens": n_tokens, "routing_identical_on_compared": routed_ok,
                         "routing_identical_all": bool(same.all())}
            ok &= passed
        res[str(li)] = out
    return {"ok": ok, "layers": res}


def cmd_ms1_static(a) -> int:
    src, pr, out = Path(a.source), Path(a.pruned), check_output_dir(a.out)
    for p in (src, pr, a.keep):
        assert_not_quarantined(p)
    out.mkdir(parents=True, exist_ok=True)
    g = geometry(src)
    keep = load_keep(a.keep, g["num_hidden_layers"], g["num_experts"])
    k = len(keep[0])
    t0 = time.time()
    checks = {"census": ms1_census(pr, src, k, pinned=not a.no_pin), "config": ms1_config(src, pr, k),
              "siblings": ms1_siblings(src, pr)}
    checks["bytes"] = ms1_bytes(src, pr, keep)
    layers = [int(x) for x in a.layers.split(",")] if a.layers else [0, g["num_hidden_layers"] - 1]
    checks["layer_equivalence"] = ms1_layer_equivalence(src, pr, keep, layers)
    doc = {"created": now(), "part": "static", "source": str(src.resolve()), "pruned": str(pr.resolve()), "k": k,
           "checks": checks, "ok": all(c["ok"] for c in checks.values()), "seconds": round(time.time() - t0, 1)}
    write_json(out / "static.json", doc)
    print(json.dumps({n: c["ok"] for n, c in checks.items()} | {"ok": doc["ok"]}, indent=1))
    return 0 if doc["ok"] else 1


def cmd_ms1_hf(a) -> int:
    import torch
    from transformers import Qwen3_5MoeForConditionalGeneration

    pr, out = Path(a.pruned), check_output_dir(a.out)
    assert_not_quarantined(pr)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model, info = Qwen3_5MoeForConditionalGeneration.from_pretrained(str(pr), dtype=torch.bfloat16, device_map="cpu",
                                                                      output_loading_info=True)
    info = {k: sorted(map(str, v)) if isinstance(v, (list, set, tuple)) else v for k, v in info.items()}
    g = geometry(pr)
    shapes = sorted({tuple(b.experts.gate_up_proj.shape[:1]) + tuple(b.gate.weight.shape[:1])
                     for _, b in moe_blocks(model)})
    problems = [f"{k}: {v[:3]}" for k, v in info.items() if v]
    if shapes != [(g["num_experts"], g["num_experts"])]:
        problems.append(f"loaded expert/router rows {shapes}")
    import transformers

    doc = {"created": now(), "part": "hf", "pruned": str(pr.resolve()), "transformers": transformers.__version__,
           "loading_info": info, "experts_router_rows": shapes, "ok": not problems, "problems": problems,
           "seconds": round(time.time() - t0, 1)}
    write_json(out / "hf.json", doc)
    print(json.dumps({"ok": doc["ok"], "problems": problems, "seconds": doc["seconds"]}, indent=1))
    return 0 if doc["ok"] else 1


# ---------------------------------------------------------------------------------------------------- MS1: vLLM

def vllm_messages(row: dict, image) -> list[dict]:
    """The row's prompt (system and user turns, no gold answer) as vLLM chat messages, the image where <image> stood."""
    msgs = []
    for m in row["messages"]:
        if m["role"] == "assistant":
            break
        content = m["content"]
        if m["role"] == "user" and "<image>" in content:
            if content.count("<image>") != 1:
                raise ValueError("one image per row expected")
            before, after = content.split("<image>")
            items = ([{"type": "text", "text": before}] if before.strip() else []) + \
                [{"type": "image_pil", "image_pil": image}] + ([{"type": "text", "text": after}] if after else [])
            msgs.append({"role": "user", "content": items})
        else:
            msgs.append({"role": m["role"], "content": content})
    return msgs


def parse_reply(raw: str | None, container: str, gold: str) -> dict:
    """The official parser on an MS1 reply: Pass 1 (final_answer) or Pass 2 (the gold row's metadata fields)."""
    from eval.harness_replica import official_parse as OP

    if container == "json:metadata_official":
        fields = list((json.loads(gold).get("predicted_metadata") or {}).keys())
        r = OP.parse_pass2(raw, fields)
        return {"ok": r.status == "ok", "status": r.status, "pass": 2,
                "fields_missing": [f for f, s in r.field_status.items() if s in ("missing", "key_case_mismatch")]
                if hasattr(r, "field_status") else None}
    r = OP.parse_pass1(raw, "final_answer")
    return {"ok": r.ok, "status": r.status, "pass": 1}


def cmd_ms1_vllm(a) -> int:
    require_allowed_gpu()
    if a.work is None or a.pruned is None:
        raise SystemExit("ms1 --part vllm needs --pruned and --work (the directory with rows.json)")
    pr, out = Path(a.pruned), check_output_dir(a.out)
    assert_not_quarantined(pr)
    out.mkdir(parents=True, exist_ok=True)
    rows = load_rows(a.work)
    items = rows["pools"]["ms1"]
    global IMAGE_ROOT
    IMAGE_ROOT = Path(rows["image_root"])
    from PIL import Image

    from eval.harness_replica.images import to_rgb_like_qwen_vl_utils

    data = []
    with open(rows["data"]["path"], "rb") as fd:
        for it in items:
            row = read_line(fd, it)
            imgs = row.get("images") or []
            if len(imgs) != 1:
                raise ValueError(f"line {it['line']}: one image expected")
            assert_training_image(imgs[0])
            img = to_rgb_like_qwen_vl_utils(Image.open(imgs[0]))
            data.append((it, row, vllm_messages(row, img)))
    from vllm import LLM, SamplingParams
    import vllm as _vllm

    t0 = time.time()
    kw = {} if a.gpu_mem is None else {"gpu_memory_utilization": a.gpu_mem}
    llm = LLM(model=str(pr), tensor_parallel_size=1, trust_remote_code=False, dtype="bfloat16",
              max_model_len=a.max_model_len, limit_mm_per_prompt={"image": 1}, seed=0, **kw)
    t_load = time.time() - t0
    outs = llm.chat([d[2] for d in data], SamplingParams(temperature=0.0, max_tokens=a.max_tokens),
                    chat_template_kwargs={"enable_thinking": False})
    replies, n_ok = [], 0
    for (it, row, _), o in zip(data, outs):
        c = o.outputs[0]
        gold = row["messages"][-1]["content"]
        p = parse_reply(c.text, it["container"], gold)
        n_ok += p["ok"]
        replies.append({"line": it["line"], "dataset_id": it["dataset_id"], "task": it["task"],
                        "container": it["container"], "raw": c.text, "n_tokens": len(c.token_ids),
                        "truncated": c.finish_reason == "length", "grader_directed": has_grader_directed_text(c.text),
                        "parse": p})
    with open(out / "vllm_replies.jsonl", "w") as f:
        for r in replies:
            f.write(json.dumps(r) + "\n")
    doc = {"created": now(), "part": "vllm", "pruned": str(pr.resolve()), "vllm": _vllm.__version__,
           "tensor_parallel_size": 1, "trust_remote_code": False, "gpu_memory_utilization": a.gpu_mem or "vLLM default",
           "max_tokens": a.max_tokens, "enable_thinking": False, "load_seconds": round(t_load, 1),
           "n": len(replies), "parsed": n_ok, "truncated": sum(r["truncated"] for r in replies),
           "grader_directed": sum(r["grader_directed"] for r in replies),
           "status": dict(Counter(r["parse"]["status"] for r in replies)), "ok": n_ok == len(replies) == 20}
    write_json(out / "vllm.json", doc)
    print(json.dumps({k: doc[k] for k in ("n", "parsed", "truncated", "status", "load_seconds", "ok")}, indent=1))
    return 0 if doc["ok"] else 1


# ---------------------------------------------------------------------------------------------------- MS1: report

KERNEL_RE = re.compile(r"Using (\S+) Unquantized MoE backend out of potential backends: (\[[^\]]*\])")
KERNEL_CLS_RE = re.compile(r"Using (\S+) MoE backend\b")


def kernel_from_log(text: str) -> dict:
    m = KERNEL_RE.findall(text)
    c = [x for x in KERNEL_CLS_RE.findall(text) if x not in ("Unquantized",)]
    return {"backend": m[-1][0] if m else None, "candidates": m[-1][1] if m else None,
            "experts_class": c[-1] if c else None, "ok": bool(m)}


def smoke_from_logging(path: str | Path, max_steps: int = 20) -> dict:
    """The ms-swift smoke's logging.jsonl: every logged loss and grad_norm finite, and the run reached max_steps."""
    losses, steps, finished = [], [], False
    for line in Path(path).read_text().splitlines():
        if not line.strip().startswith("{"):
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        gs = r.get("global_step/max_steps")
        if "loss" in r and gs:
            losses.append(r["loss"])
            if r.get("grad_norm") is not None:
                losses.append(r["grad_norm"])
            steps.append(tuple(int(x) for x in str(gs).split("/")))
        if "train_runtime" in r and gs:
            finished = tuple(int(x) for x in str(gs).split("/")) == (max_steps, max_steps)
    finite = bool(losses) and all(isinstance(x, (int, float)) and math.isfinite(x) for x in losses)
    return {"ok": finite and finished, "logged_values": len(losses), "finite": finite, "finished": finished,
            "last_step": steps[-1] if steps else None, "path": str(path)}


def latest_logging(run_dir: str | Path) -> Path | None:
    cands = sorted(Path(run_dir).glob("v*/logging.jsonl"), key=lambda p: p.stat().st_mtime)
    return cands[-1] if cands else None


def cmd_ms1_report(a) -> int:
    out = check_output_dir(a.out)
    parts = {}
    for name in ("static", "hf", "vllm"):
        p = out / f"{name}.json"
        parts[name] = json.loads(p.read_text()) if p.exists() else {"ok": False, "problems": [f"{p.name} missing"]}
    log = Path(a.vllm_log) if a.vllm_log else out / "vllm.log"
    kernel = kernel_from_log(log.read_text(errors="ignore")) if log.exists() else {"ok": False, "backend": None}
    smoke = {"ok": False, "problem": "no smoke run given"}
    if a.smoke_run:
        lg = latest_logging(Path(a.smoke_run))
        smoke = smoke_from_logging(lg, a.smoke_steps) if lg else {"ok": False, "problem": f"no logging.jsonl in {a.smoke_run}"}
        smoke["checkpoints_written"] = sorted(str(p) for p in Path(a.smoke_run).glob("v*/checkpoint-*"))
    checks = {"static": parts["static"].get("ok", False), "transformers_load": parts["hf"].get("ok", False),
              "vllm_load_and_replies_parse": parts["vllm"].get("ok", False), "moe_kernel_logged": kernel["ok"],
              "swift_smoke_finite_loss": smoke["ok"]}
    if parts["static"].get("checks"):
        checks.update({f"static.{k}": v["ok"] for k, v in parts["static"]["checks"].items()})
    doc = {"created": now(), "ms1": "addendum section 4: census; real-layer slice equivalence; transformers 5.16.1 loads "
           "with no missing or unexpected keys; vLLM 0.32.0 loads at TP 1, trust_remote_code false, MoE kernel logged; "
           "greedy replies on 20 training rows parse; a 20-step ms-swift smoke has finite loss",
           "checks": checks, "kernel": kernel, "smoke": smoke,
           "hf": {k: parts["hf"].get(k) for k in ("transformers", "ok")},
           "vllm": {k: parts["vllm"].get(k) for k in ("n", "parsed", "truncated", "status", "vllm", "load_seconds",
                                                      "tensor_parallel_size", "trust_remote_code")},
           "ok": all(checks.values())}
    write_json(out / "ms1_report.json", doc)
    print(json.dumps({"checks": checks, "kernel": kernel.get("backend"), "MS1": "PASS" if doc["ok"] else "FAIL"},
                     indent=1))
    return 0 if doc["ok"] else 1


def cmd_ms1(a) -> int:
    return {"static": cmd_ms1_static, "hf": cmd_ms1_hf, "vllm": cmd_ms1_vllm, "report": cmd_ms1_report}[a.part](a)


# ---------------------------------------------------------------------------------------------------- CLI

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Expert pruning of the Track-3 MoE (X_P; MoE addendum 2.3 and MS1)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("rows", help="CPU: sample and render the selection, MS1 and calibration rows")
    r.add_argument("--model", required=True, type=Path, help="the X_U export (its processor renders the rows)")
    r.add_argument("--work", required=True, type=Path)
    r.add_argument("--data", type=Path, default=DATA)
    r.add_argument("--meta", type=Path, default=META)
    r.add_argument("--seed", type=int, default=SEED)
    r.add_argument("--n-cal", type=int, default=N_CAL)
    r.add_argument("--n-sel", type=int, default=N_SEL)
    r.add_argument("--max-tokens", type=int, default=MAX_ROW_TOKENS)
    r.add_argument("--workers", type=int, default=16, help="CPU processes that render rows")
    r.add_argument("--no-pin", action="store_true", help="tests only: skip the frozen-file sha256/row-count pins")
    r.add_argument("--image-root", type=Path, default=None, help="tests only (with --no-pin): another image root")

    c = sub.add_parser("calibrate", help="GPU: REAP/frequency/EAN statistics (or --plan / --merge on CPU)")
    c.add_argument("--work", required=True, type=Path)
    c.add_argument("--model", type=Path)
    c.add_argument("--n-cal", type=int, default=N_CAL)
    c.add_argument("--plan", action="store_true")
    c.add_argument("--workers", type=int, default=1)
    c.add_argument("--worker", type=int)
    c.add_argument("--merge", action="store_true")
    c.add_argument("--save-every", type=int, default=128)

    s = sub.add_parser("select", help="--precheck (CPU), --worker (GPU), --decide (CPU)")
    s.add_argument("--work", required=True, type=Path)
    s.add_argument("--model", type=Path)
    s.add_argument("--precheck", action="store_true")
    s.add_argument("--decide", action="store_true")
    s.add_argument("--worker", type=int)
    s.add_argument("--workers", type=int, default=1)
    s.add_argument("--k", type=int, default=K_DEFAULT)
    s.add_argument("--guard", type=int, default=GUARD_DEFAULT)

    sl = sub.add_parser("slice", help="CPU: write the pruned checkpoint")
    sl.add_argument("--model", required=True, type=Path, help="the X_U export the calibration ran on")
    sl.add_argument("--keep", required=True, type=Path, help="keep_experts.json")
    sl.add_argument("--out", required=True, type=Path)
    sl.add_argument("--max-shard-gib", type=float, default=5.0)
    sl.add_argument("--no-hash", action="store_true")
    sl.add_argument("--allow-other-source", action="store_true", help="tests only")

    m = sub.add_parser("ms1", help="MS1 checks: --part static | hf | vllm | report")
    m.add_argument("--part", required=True, choices=["static", "hf", "vllm", "report"])
    m.add_argument("--out", required=True, type=Path, help="the MS1 record directory")
    m.add_argument("--source", type=Path, help="static: the X_U export")
    m.add_argument("--pruned", type=Path)
    m.add_argument("--keep", type=Path)
    m.add_argument("--work", type=Path, help="vllm: the prune work directory (rows.json)")
    m.add_argument("--layers", default=None, help="static: layers of the real-layer check (default: first,last)")
    m.add_argument("--no-pin", action="store_true", help="tests only: skip the pinned Qwen3.6 census")
    m.add_argument("--max-tokens", type=int, default=1024)
    m.add_argument("--max-model-len", type=int, default=16384)
    m.add_argument("--gpu-mem", type=float, default=None, help="vllm: gpu_memory_utilization (default: vLLM's)")
    m.add_argument("--vllm-log", default=None)
    m.add_argument("--smoke-run", default=None, help="report: the ms-swift smoke's output dir (ckpt/<run>)")
    m.add_argument("--smoke-steps", type=int, default=20)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    return {"rows": cmd_rows, "calibrate": cmd_calibrate, "select": cmd_select, "slice": cmd_slice,
            "ms1": cmd_ms1}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
