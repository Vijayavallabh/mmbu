"""Tests for tools/moe/prune_experts.py (MoE addendum 2.3 steps 1-3 and MS1: the X_P expert-prune tool).

Main env (numpy only): row sampling (pins, alignment, seeded round-robin stratification, pools, the doubling prefix),
criteria and keep-sets (REAP, frequency, EAN, modality guard, ties, half-split Jaccard), the pre-registered decision
rule, slicing of synthetic fused and per-expert checkpoints (bytes, renumbering, config, siblings, mtp drop, census),
the MS1 static checks that need no torch, the parse / kernel-log / smoke-log readers and the guards.
Env A (torch + transformers on CPU): a tiny random Qwen3_5Moe model: the instrumented experts forward equals the stock
one and its statistics equal a brute-force computation; router masking equals slicing (fused and per-expert layouts,
reloaded with from_pretrained without missing or unexpected keys); the selection and calibration loops; the real-layer
MS1 check and the transformers load check; and, if the Qwen3.6 base snapshot is cached, row rendering with its real
processor and the training template.
  uv run pytest -q tests/test_prune_experts.py
  CUDA_VISIBLE_DEVICES= uv run --project envs/train --no-sync pytest -q tests/test_prune_experts.py
"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest

from data_engine.guard import ComplianceError, rules
from tools.moe import prune_experts as P

L, H, I, E, TOPK, V = 2, 8, 4, 6, 2, 16
PRE = "model.language_model.layers"
KEEP = [[0, 2, 3, 5], [1, 2, 4, 5]]
QWEN36_BASE = Path("/home/prachh/work/cache/huggingface/hub/models--Qwen--Qwen3.6-35B-A3B/snapshots/"
                   "345d467b117d1fd5eda9b879a5988de9ae5f47a7")


# ------------------------------------------------------------------------------------------------- helpers

def _bf16(a) -> np.ndarray:
    u = np.asarray(a, dtype=np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def save_st(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    """{name: (safetensors dtype, array)} -> one safetensors file (BF16 given as uint16 bits)."""
    header, blobs, off = {}, [], 0
    for n in sorted(tensors):
        dt, a = tensors[n]
        b = np.ascontiguousarray(a).tobytes()
        header[n] = {"dtype": dt, "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * ((8 - len(raw) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        for b in blobs:
            f.write(b)


def make_ckpt(path: Path, layout: str = "fused", seed: int = 0, mtp: bool = True, shards: int = 1) -> dict:
    rng = np.random.default_rng(seed)
    path.mkdir(parents=True, exist_ok=True)
    bf = lambda *s: ("BF16", _bf16(rng.normal(size=s)))  # noqa: E731
    t = {"model.language_model.embed_tokens.weight": bf(V, H), "lm_head.weight": bf(V, H),
         "model.language_model.norm.weight": bf(H),
         f"{PRE}.0.linear_attn.A_log": ("F32", rng.normal(size=4).astype(np.float32)),
         "model.visual.blocks.0.mlp.linear_fc1.weight": bf(I, H)}
    for li in range(L):
        p = f"{PRE}.{li}.mlp."
        t[p + "gate.weight"] = bf(E, H)
        t[p + "shared_expert.gate_proj.weight"] = bf(I, H)
        t[p + "shared_expert.up_proj.weight"] = bf(I, H)
        t[p + "shared_expert.down_proj.weight"] = bf(H, I)
        t[p + "shared_expert_gate.weight"] = bf(1, H)
        if layout == "fused":
            t[p + "experts.gate_up_proj"] = bf(E, 2 * I, H)
            t[p + "experts.down_proj"] = bf(E, H, I)
        else:
            for j in range(E):
                t[p + f"experts.{j}.gate_proj.weight"] = bf(I, H)
                t[p + f"experts.{j}.up_proj.weight"] = bf(I, H)
                t[p + f"experts.{j}.down_proj.weight"] = bf(H, I)
    if mtp:
        t["mtp.layers.0.mlp.experts.gate_up_proj"] = bf(E, 2 * I, H)
        t["mtp.fc.weight"] = bf(H, 2 * H)
    names = sorted(t)
    if shards == 1:
        save_st(path / "model.safetensors", t)
    else:
        wm = {}
        for s in range(shards):
            part = {n: t[n] for n in names[s::shards]}
            fn = f"model-{s + 1:05d}-of-{shards:05d}.safetensors"
            save_st(path / fn, part)
            wm.update({n: fn for n in part})
        (path / P.INDEX).write_text(json.dumps({"metadata": {}, "weight_map": wm}))
    cfg = {"architectures": ["Qwen3_5MoeForConditionalGeneration"], "model_type": "qwen3_5_moe",
           "image_token_id": 15, "video_token_id": 14, "tie_word_embeddings": False,
           "text_config": {"num_hidden_layers": L, "hidden_size": H, "moe_intermediate_size": I, "num_experts": E,
                           "num_experts_per_tok": TOPK, "vocab_size": V, "shared_expert_intermediate_size": I,
                           "hidden_act": "silu", "router_aux_loss_coef": 0.001}}
    (path / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "preprocessor_config.json",
              "generation_config.json", "export_report.json", "README.md"):
        (path / f).write_bytes(rng.bytes(32))
    return t


def keep_file(path: Path, keep=KEEP, **extra) -> Path:
    path.write_text(json.dumps({"k": len(keep[0]), "keep": keep, **extra}))
    return path


def raw_bytes(d: Path, name: str) -> bytes:
    for n, dt, sh, fp, s, e in P.iter_tensors(P.weight_files(d)):
        if n == name:
            with open(fp, "rb") as f:
                f.seek(s)
                return f.read(e - s)
    raise KeyError(name)


# ------------------------------------------------------------------------------------------------- guards

def test_guards(tmp_path, monkeypatch):
    q = rules()["quarantined_paths"][0]
    with pytest.raises(ComplianceError):
        P.assert_training_source(q + "/x.jsonl")
    for bad in ("/home/prachh/work/mmbu/msv/v1cu/items.jsonl", "/tmp/unseen_v92/a.jsonl",
                "/tmp/counting_m1_v1/items.jsonl", "/home/prachh/work/mmbu/eval_moe/x.jsonl"):
        with pytest.raises(ComplianceError):
            P.assert_training_source(bad)
    P.assert_training_source(tmp_path / "train.jsonl")
    monkeypatch.setattr(P, "IMAGE_ROOT", tmp_path / "img")
    P.assert_training_image(tmp_path / "img" / "a" / "b.png")
    with pytest.raises(ComplianceError):
        P.assert_training_image(tmp_path / "other" / "b.png")
    for bad in (P.WORK / "eval" / "x", P.WORK / "eval_v95", P.REPO / "eval" / "y"):
        with pytest.raises(ValueError):
            P.check_output_dir(bad)
    assert P.check_output_dir(tmp_path / "ok") == (tmp_path / "ok").resolve()
    for vis in ("", "0", "3,7", "1,2"):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", vis)
        with pytest.raises(SystemExit):
            P.require_allowed_gpu()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,4,5,6")
    assert P.require_allowed_gpu() == ["3", "4", "5", "6"]


def test_training_checkpoint_is_refused(tmp_path):
    make_ckpt(tmp_path / "ck")
    (tmp_path / "ck" / P.OVERRIDES).write_bytes(b"x")
    with pytest.raises(ValueError, match="training checkpoint"):
        P.weight_files(tmp_path / "ck")
    make_ckpt(tmp_path / "ck2")
    (tmp_path / "ck2" / "global_step10").mkdir()
    with pytest.raises(ValueError, match="training checkpoint"):
        P.weight_files(tmp_path / "ck2")


# ------------------------------------------------------------------------------------------------- rows

def make_data(tmp_path: Path, sizes: dict[str, int], containers=("tags", "json:final_answer_rationale",
                                                                    "json:metadata_official")) -> tuple[Path, Path]:
    img_root = tmp_path / "img"
    data, meta = tmp_path / "full.jsonl", tmp_path / "full.meta.jsonl"
    n = 0
    with open(data, "w") as fd, open(meta, "w") as fm:
        for e, k in sizes.items():
            for j in range(k):
                sid = f"{n:020x}"
                c = containers[j % len(containers)]
                task = "metadata" if c == "json:metadata_official" else "ungrounded_classification"
                fd.write(json.dumps({"messages": [{"role": "user", "content": "<image>q"},
                                                  {"role": "assistant", "content": "a"}],
                                     "images": [str(img_root / e / f"{sid}.png")]}) + "\n")
                fm.write(json.dumps({"sample_id": sid, "dataset_id": e, "task": task, "container": c,
                                     "thinking_branch": False}) + "\n")
                n += 1
    return data, meta


def test_read_records_pins_and_alignment(tmp_path):
    data, meta = make_data(tmp_path, {"a": 3, "b": 2})
    recs = P.read_records(data, meta, expect_sha256=None, expect_meta_sha256=None, expect_rows=5)
    assert [r.dataset_id for r in recs] == ["a"] * 3 + ["b"] * 2
    raw = data.read_bytes().splitlines(keepends=True)
    assert recs[3].offset == len(b"".join(raw[:3])) and recs[3].length == len(raw[3])
    with pytest.raises(ValueError, match="sha256"):
        P.read_records(data, meta, expect_sha256="0" * 64, expect_meta_sha256=None, expect_rows=None)
    with pytest.raises(ValueError, match="rows"):
        P.read_records(data, meta, expect_sha256=None, expect_meta_sha256=None, expect_rows=6)
    lines = meta.read_text().splitlines()
    meta.write_text("\n".join([lines[1], lines[0]] + lines[2:]) + "\n")      # misaligned meta
    with pytest.raises(ValueError, match="not in the data line"):
        P.read_records(data, meta, expect_sha256=None, expect_meta_sha256=None, expect_rows=None)


def test_round_robin_is_stratified_seeded_and_order_free(tmp_path):
    data, meta = make_data(tmp_path, {"a": 10, "b": 3, "c": 7, "d": 1})
    recs = P.read_records(data, meta, expect_sha256=None, expect_meta_sha256=None, expect_rows=None)
    seq = P.round_robin(recs, 42)
    assert sorted(seq) == list(range(len(recs)))
    first = [recs[i].dataset_id for i in seq[:4]]
    assert sorted(first) == ["a", "b", "c", "d"]                    # one row of every entry per round
    second = [recs[i].dataset_id for i in seq[4:7]]
    assert sorted(second) == ["a", "b", "c"]
    assert P.round_robin(recs, 42) == seq and P.round_robin(recs, 7) != seq
    shuffled = list(reversed(recs))                                 # the walk does not depend on the file order
    seq2 = P.round_robin(shuffled, 42)
    assert [shuffled[i].sample_id for i in seq2] == [recs[i].sample_id for i in seq]


def _fake_encode(too_long: set[str]):
    def enc(chunk):
        return [{"ok": False, "reason": "too_long"} if r.sample_id in too_long else
                {"ok": True, "n_tokens": 100, "n_image_tokens": 64, "n_answer_tokens": 5, "ids_sha256": "x",
                 "line_sha256": "y"} for r in chunk]
    return enc


def test_assign_pools_disjoint_quota_skips_and_doubling_prefix(tmp_path):
    data, meta = make_data(tmp_path, {e: 30 for e in "abcdefgh"})
    recs = P.read_records(data, meta, expect_sha256=None, expect_meta_sha256=None, expect_rows=None)
    seq = P.round_robin(recs, 42)
    long_ = {recs[seq[1]].sample_id, recs[seq[20]].sample_id}
    quota = {"json:final_answer_rationale": 3, "json:metadata_official": 2}
    res = P.assign_pools(seq, recs, _fake_encode(long_), n_sel=10, n_cal_listed=24, ms1_quota=quota, batch=7)
    pools = res["pools"]
    assert [len(pools[k]) for k in ("sel", "ms1", "cal")] == [10, 5, 24]
    ids = [r["sample_id"] for k in pools for r in pools[k]]
    assert len(ids) == len(set(ids)) and not (set(ids) & long_)
    assert {s["sample_id"] for s in res["skipped"]} == long_
    assert Counter_(r["container"] for r in pools["ms1"]) == {"json:final_answer_rationale": 3,
                                                               "json:metadata_official": 2}
    assert len({r["dataset_id"] for r in pools["ms1"]}) == 5                       # one MS1 row per entry
    walks = [r["walk"] for r in pools["sel"]]
    assert walks == sorted(walks) and max(walks) < min(r["walk"] for r in pools["cal"])
    res12 = P.assign_pools(seq, recs, _fake_encode(long_), n_sel=10, n_cal_listed=12, ms1_quota=quota, batch=5)
    assert [r["line"] for r in res12["pools"]["cal"]] == [r["line"] for r in pools["cal"][:12]]   # prefix property
    assert P.pool_summary(pools["sel"])["entries"] == 8
    with pytest.raises(RuntimeError, match="ran out"):
        P.assign_pools(seq, recs, _fake_encode(set()), n_sel=10, n_cal_listed=10_000, ms1_quota=quota)


def Counter_(it):
    from collections import Counter
    return dict(Counter(it))


# ------------------------------------------------------------------------------------------------- criteria

def test_classify_tokens():
    ids = [1, 15, 15, 2, 3, 4, 5, 6]
    labels = [-100, -100, -100, -100, 4, 5, 6, -100]       # loss on tokens 4, 5, 6 (positions 4..6)
    cls, pos, gold = P.classify_tokens(ids, labels, None, image_token_id=15)
    assert cls.tolist() == [0, 1, 1, 2, 2, 2, 0, 0]          # positions 3, 4, 5 predict loss tokens
    assert pos.tolist() == [3, 4, 5] and gold.tolist() == [4, 5, 6]
    cls2, pos2, _ = P.classify_tokens(ids, labels, [0, 0, 0, 0, 1, 0, 1, 0], image_token_id=15)
    assert pos2.tolist() == [3, 5]


def _acc(rng, L_=3, E_=10):
    acc = np.zeros((L_, 2, 3, 4, E_))
    cnt = rng.integers(0, 20, size=(L_, 2, 3, E_)).astype(float)
    g = cnt * rng.uniform(0.05, 0.5, size=cnt.shape)
    n = cnt * rng.uniform(0.5, 2, size=cnt.shape)
    acc[..., 0, :], acc[..., 1, :], acc[..., 2, :], acc[..., 3, :] = cnt, g, n, g * n / np.maximum(cnt, 1)
    return acc


def test_criterion_scores_and_keeps():
    rng = np.random.default_rng(0)
    acc = _acc(rng)
    acc[0, :, :, :, 3] = 0                                    # never routed: REAP 0, frequency 0
    s = P.criterion_scores(acc)
    tot = acc.sum(axis=(1, 2))
    np.testing.assert_allclose(s["frequency"], tot[:, 0])
    np.testing.assert_allclose(s["ean"], tot[:, 2])
    np.testing.assert_allclose(s["reap"][1], tot[1, 3] / tot[1, 0])
    assert s["reap"][0, 3] == 0
    np.testing.assert_allclose(s["reap_vision"], np.divide(acc[:, :, 1, 3].sum(1), acc[:, :, 1, 0].sum(1),
                                                            out=np.zeros((3, 10)), where=acc[:, :, 1, 0].sum(1) > 0))
    keeps = P.candidate_keeps(acc, k=4, guard=1)
    for c, kp in keeps.items():
        assert len(kp) == 3 and all(len(x) == 4 and x == sorted(x) for x in kp)
    for li in range(3):
        dropped = sorted(set(range(10)) - set(keeps["reap"][li]))
        assert s["reap"][li, keeps["reap"][li]].min() >= s["reap"][li, dropped].max()
    with pytest.raises(ValueError):
        P.criterion_scores(np.zeros((2, 2, 3, 3, 5)))
    bad = acc.copy()
    bad[0, 0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        P.criterion_scores(bad)


def test_topk_ties_go_to_lower_id_and_modality_guard():
    assert P.topk_keep(np.array([[1.0, 3, 3, 0, 3]]), 2) == [[1, 2]]
    reap = np.array([[9, 8, 7, 6, 5, 4, 3, 2.0]])
    ans = np.array([[0, 0, 0, 0, 0, 0, 0, 1.0]])            # answer tokens favour expert 7
    vis = np.array([[0, 0, 0, 0, 0, 0, 2, 1.0]])            # vision tokens favour 6, then 7
    assert P.modality_keep(reap, ans, vis, 4, 1) == [[0, 1, 6, 7]]     # 7 (answer) + 6 (vision) + top REAP fill
    assert P.modality_keep(reap, ans, vis, 4, 0) == [[0, 1, 2, 3]]
    with pytest.raises(ValueError):
        P.modality_keep(reap, ans, vis, 4, 3)


def test_jaccard_and_half_split():
    assert P.jaccard([[1, 2, 3]], [[2, 3, 4]]) == [0.5]
    acc = _acc(np.random.default_rng(1), L_=2, E_=12)
    acc[:, 1] = acc[:, 0]                                    # identical halves -> Jaccard 1
    hs = P.half_split(acc, 6, 1)
    assert all(hs[c]["mean"] == 1.0 for c in P.CRITERIA)


def test_decide_rule():
    keeps = {c: [[i, i + 1]] for i, c in enumerate(P.CRITERIA)}
    jm = {c: 0.9 for c in P.CRITERIA}
    d = P.decide({"reap": 1.0, "frequency": 0.9, "ean": 0.95, "reap_modality": 1.1}, keeps, jm, False)
    assert d["chosen"] == "frequency" and d["action"] == "final"
    d = P.decide({"reap": 0.90005, "frequency": 0.9, "ean": 0.95, "reap_modality": 1.1}, keeps, jm, False)
    assert d["chosen"] == "reap" and set(d["tied"]) == {"reap", "frequency"}      # within 1e-4: tie -> REAP
    d = P.decide({"reap": 1.0, "frequency": 0.9, "ean": 0.90001, "reap_modality": 1.1}, keeps, jm, False)
    assert d["chosen"] == "frequency"                                              # tie without REAP: order
    same = dict(keeps, ean=keeps["frequency"])
    d = P.decide({"reap": 1.0, "frequency": 0.9, "ean": 0.93, "reap_modality": 1.1}, same, jm, False)
    assert "ean" in d["tied"]                                                       # identical keep-set: tied
    low = dict(jm, frequency=0.79)
    d = P.decide({"reap": 1.0, "frequency": 0.9, "ean": 0.95, "reap_modality": 1.1}, keeps, low, False)
    assert d["action"] == "double"
    d = P.decide({"reap": 1.0, "frequency": 0.9, "ean": 0.95, "reap_modality": 1.1}, keeps, low, True)
    assert d["action"] == "final" and d["jaccard_below_threshold_after_doubling"]


# ------------------------------------------------------------------------------------------------- slice

@pytest.mark.parametrize("layout,shards", [("fused", 1), ("per_expert", 3)])
def test_slice_bytes_names_config_siblings(tmp_path, layout, shards):
    t = make_ckpt(tmp_path / "src", layout, shards=shards)
    kf = keep_file(tmp_path / "keep.json")
    m = P.slice_checkpoint(tmp_path / "src", kf, tmp_path / "out", max_shard_bytes=2000, allow_other_source=True)
    out = tmp_path / "out"
    assert m["layout"] == layout and m["k"] == 4 and len(m["shards"]) > 1
    names = {n for n, *_ in P.iter_tensors(P.weight_files(out))}
    assert not any(n.startswith("mtp.") for n in names)
    for li in range(L):
        p = f"{PRE}.{li}.mlp."
        rows = KEEP[li]
        g = t[p + "gate.weight"][1]
        assert raw_bytes(out, p + "gate.weight") == g[rows].tobytes()
        if layout == "fused":
            for proj in ("gate_up_proj", "down_proj"):
                assert raw_bytes(out, p + f"experts.{proj}") == t[p + f"experts.{proj}"][1][rows].tobytes()
        else:
            for new, old in enumerate(rows):
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    assert raw_bytes(out, p + f"experts.{new}.{proj}.weight") == \
                        t[p + f"experts.{old}.{proj}.weight"][1].tobytes()
            assert not any(f"{p}experts.{j}." in n for n in names for j in range(4, E))
    for n, (dt, a) in t.items():                               # every other tensor byte-identical
        if not n.startswith("mtp.") and ".mlp.gate." not in n and ".mlp.experts." not in n:
            assert raw_bytes(out, n) == a.tobytes(), n
    cfg, src = json.loads((out / "config.json").read_text()), json.loads((tmp_path / "src" / "config.json").read_text())
    assert cfg["text_config"]["num_experts"] == 4
    cfg["text_config"]["num_experts"] = E
    assert cfg == src
    for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "preprocessor_config.json",
              "generation_config.json"):
        assert (out / f).read_bytes() == (tmp_path / "src" / f).read_bytes()
    assert not (out / "export_report.json").exists() and not (out / "README.md").exists()
    c = m["census"]
    per = 3 * H * I
    src_total = P.moe_census(tmp_path / "src")["total"]
    assert c["total"] == src_total - L * (E - 4) * (per + H)
    assert c["active"] == c["total"] - L * (4 - TOPK) * per
    assert c["experts_per_layer"] == [4] * L and c["mtp_params"] == 0
    assert set(m["shard_sha256"]) == set(m["shards"])
    # the MS1 static checks that need no torch
    k = P.load_keep(kf, L, E)
    assert P.ms1_census(out, tmp_path / "src", 4, pinned=False)["ok"]
    assert P.ms1_census(out, tmp_path / "src", 4, pinned=True)["ok"] is False      # not the Qwen3.6 geometry
    assert P.ms1_config(tmp_path / "src", out, 4)["ok"]
    assert P.ms1_siblings(tmp_path / "src", out)["ok"]
    b = P.ms1_bytes(tmp_path / "src", out, k)
    assert b["ok"] and b["tensors_checked"] == len(names)


def test_ms1_bytes_and_config_catch_tampering(tmp_path):
    make_ckpt(tmp_path / "src")
    kf = keep_file(tmp_path / "keep.json")
    P.slice_checkpoint(tmp_path / "src", kf, tmp_path / "out", allow_other_source=True)
    out = tmp_path / "out"
    name = "model.language_model.norm.weight"
    for n, dt, sh, fp, s, e in P.iter_tensors(P.weight_files(out)):
        if n == name:
            with open(fp, "r+b") as f:
                f.seek(s)
                b = f.read(1)
                f.seek(s)
                f.write(bytes([b[0] ^ 1]))
    r = P.ms1_bytes(tmp_path / "src", out, P.load_keep(kf, L, E))
    assert not r["ok"] and any(name in p for p in r["problems"])
    cfg = json.loads((out / "config.json").read_text())
    cfg["text_config"]["num_experts_per_tok"] = 3
    (out / "config.json").write_text(json.dumps(cfg))
    assert not P.ms1_config(tmp_path / "src", out, 4)["ok"]


def test_slice_rejects_bad_keep_and_foreign_keep(tmp_path):
    make_ckpt(tmp_path / "src")
    for bad in ([[0, 2, 3, 5]], [[0, 2, 3, 5], [1, 2, 4]], [[2, 0, 3, 5], [1, 2, 4, 5]], [[0, 0, 3, 5], [1, 2, 4, 5]],
                [[0, 2, 3, 6], [1, 2, 4, 5]], [[-1, 2, 3, 5], [1, 2, 4, 5]]):
        with pytest.raises(ValueError):
            P.slice_checkpoint(tmp_path / "src", keep_file(tmp_path / "k.json", bad), tmp_path / "out",
                               allow_other_source=True)
    with pytest.raises(ValueError, match="top_k"):
        P.slice_checkpoint(tmp_path / "src", keep_file(tmp_path / "k1.json", [[0], [1]]), tmp_path / "o1",
                           allow_other_source=True)
    kf = keep_file(tmp_path / "k2.json", model_fingerprint="0" * 64)
    with pytest.raises(ValueError, match="another model"):
        P.slice_checkpoint(tmp_path / "src", kf, tmp_path / "out")
    ok = keep_file(tmp_path / "k3.json", model_fingerprint=P.fingerprint(tmp_path / "src"))
    P.slice_checkpoint(tmp_path / "src", ok, tmp_path / "out")
    with pytest.raises(ValueError):
        P.slice_checkpoint(tmp_path / "src", ok, tmp_path / "src")


def test_pinned_census_arithmetic():
    g = P.QWEN36_GEOMETRY
    Lq, Hq, Iq, Eq, kq = g["num_hidden_layers"], g["hidden_size"], g["moe_intermediate_size"], g["num_experts"], \
        g["num_experts_per_tok"]
    per = 3 * Hq * Iq
    assert per == 3_145_728
    total = lambda K: P.QWEN36_TOTAL_256 - Lq * (Eq - K) * (per + Hq)  # noqa: E731
    active = lambda K: total(K) - Lq * (K - kq) * per                  # noqa: E731
    assert (total(256), active(256)) == (35_107_181_936, 3_901_560_176)    # b_pruning section 2
    assert (total(72), active(72)) == (P.MS1_TOTAL[72], P.MS1_ACTIVE[72]) == (11_939_550_576, 3_886_486_896)
    assert total(72) - 2 * (248_320 - 127_961) * Hq == 11_446_560_112     # addendum 2.3: trimmed X_P
    assert total(72) < 12e9 < total(76)


# ------------------------------------------------------------------------------------------------- MS1 readers

def test_parse_reply_official_parser():
    gold_md = json.dumps({"predicted_metadata": {"modality": "mri", "body part": "brain"}, "perception_rationale": "x"})
    ok = P.parse_reply('{"final_answer": "melanoma", "rationale": "r"}', "json:final_answer_rationale", "")
    assert ok["ok"] and ok["pass"] == 1
    assert not P.parse_reply("melanoma", "json:final_answer_rationale", "")["ok"]
    assert not P.parse_reply('{"answer": "x"}', "json:final_answer_rationale", "")["ok"]
    r = P.parse_reply('{"predicted_metadata": {"modality": "mri"}}', "json:metadata_official", gold_md)
    assert r["ok"] and r["pass"] == 2 and r["fields_missing"] == ["body part"]
    assert not P.parse_reply('{"modality": "mri"}', "json:metadata_official", gold_md)["ok"]


def test_vllm_messages():
    row = {"messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "<image>What?"},
                        {"role": "assistant", "content": "gold"}]}
    m = P.vllm_messages(row, "IMG")
    assert m[0] == {"role": "system", "content": "sys"}
    assert m[1]["content"] == [{"type": "image_pil", "image_pil": "IMG"}, {"type": "text", "text": "What?"}]
    assert len(m) == 2


def test_kernel_and_smoke_logs(tmp_path):
    log = ("INFO x [unquantized.py:294] Using TRITON Unquantized MoE backend out of potential backends: "
           "['FLASHINFER_TRTLLM', 'TRITON'].\n(EngineCore pid=1) INFO Using TritonExperts MoE backend\n")
    k = P.kernel_from_log(log)
    assert k["ok"] and k["backend"] == "TRITON" and k["experts_class"] == "TritonExperts"
    assert not P.kernel_from_log("nothing")["ok"]
    lg = tmp_path / "logging.jsonl"
    lines = [{"loss": 1.9, "grad_norm": 20.0, "global_step/max_steps": "1/20"},
             {"loss": 1.5, "grad_norm": 9.0, "global_step/max_steps": "10/20"},
             {"loss": 1.2, "grad_norm": 4.0, "global_step/max_steps": "20/20"},
             {"train_runtime": 99.0, "global_step/max_steps": "20/20"}]
    lg.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    s = P.smoke_from_logging(lg)
    assert s["ok"] and s["finished"] and s["last_step"] == (20, 20)
    lines[1]["loss"] = float("nan")
    lg.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    assert not P.smoke_from_logging(lg)["ok"]
    lg.write_text("\n".join(json.dumps(x) for x in lines[:2]) + "\n")
    assert not P.smoke_from_logging(lg)["finished"]


# ------------------------------------------------------------------------------------------------- Env A: tiny model

@pytest.fixture
def tiny(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import transformers.models.qwen3_5_moe.modeling_qwen3_5_moe as M
    from transformers import Qwen3_5MoeConfig, Qwen3_5MoeForConditionalGeneration

    for name in ("causal_conv1d_fn", "causal_conv1d_update", "torch_chunk_gated_delta_rule",
                 "torch_recurrent_gated_delta_rule"):                  # CPU: the torch fallbacks
        f = getattr(M, name)
        monkeypatch.setattr(M, name, getattr(f, "__wrapped__", f))
    cfg = Qwen3_5MoeConfig(
        text_config=dict(hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                         head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16,
                         linear_value_head_dim=16, linear_conv_kernel_dim=4,
                         layer_types=["linear_attention"] * 3 + ["full_attention"], full_attention_interval=4,
                         vocab_size=512, max_position_embeddings=512, tie_word_embeddings=False,
                         mtp_num_hidden_layers=0, num_experts=16, num_experts_per_tok=4, moe_intermediate_size=32,
                         shared_expert_intermediate_size=32,
                         rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                                          "mrope_section": [1, 1, 0], "mrope_interleaved": True}),
        vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64,
                           patch_size=16, spatial_merge_size=2, temporal_patch_size=2, num_position_embeddings=64),
        tie_word_embeddings=False)
    torch.manual_seed(0)
    model = Qwen3_5MoeForConditionalGeneration(cfg).eval()
    with torch.no_grad():                                         # spread the routers so routing is not uniform
        for _, blk in P.moe_blocks(model):
            blk.gate.weight.normal_(0, 0.5)
    return torch, Qwen3_5MoeForConditionalGeneration, model


def save_fused(model, d: Path) -> None:
    """The Hub layout (fused experts), which save_pretrained under transformers 5.16.1 does not write."""
    from safetensors.torch import save_file

    d.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(d / "model.safetensors"),
              metadata={"format": "pt"})
    model.config.save_pretrained(d)


def tiny_keep(n_layers=4, n_exp=16, k=8, seed=3):
    rng = np.random.default_rng(seed)
    return [sorted(rng.choice(n_exp, size=k, replace=False).tolist()) for _ in range(n_layers)]


def _enc(ids, n_ans=6):
    ids = np.asarray(ids, dtype=np.int64)
    labels = np.full(ids.size, -100, dtype=np.int64)
    labels[-n_ans:] = ids[-n_ans:]
    cls, pos, gold = P.classify_tokens(ids, labels)
    return P.Encoded(ids, labels, cls, pos, gold, None)


def test_instrumented_forward_matches_and_brute_force_stats(tiny):
    torch, _, model = tiny
    ids = torch.randint(0, 512, (1, 40), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        ref = model(input_ids=ids).logits
    inputs = []
    hooks = [blk.register_forward_pre_hook(lambda m, a, li=li: inputs.append((li, a[0].detach().clone())))
             for li, blk in P.moe_blocks(model)]
    stats = P.ReapStats(4, 16, 4, "cpu")
    undo = P.instrument_experts(model, stats)
    cls = np.zeros(40, dtype=np.int8)
    cls[5:12], cls[30:] = 1, 2
    stats.set_row(cls, 1)
    with torch.no_grad():
        got = model(input_ids=ids).logits
    undo()
    for h in hooks:
        h.remove()
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)
    acc = stats.numpy()
    assert acc[:, 0].sum() == 0 and stats.rows.tolist() == [0, 1]
    assert stats.tokens[1].tolist() == [40 - 7 - 10, 7, 10]
    exp = np.zeros_like(acc)
    for li, x in inputs:
        blk = dict(P.moe_blocks(model))[li]
        xs = x.reshape(-1, 64)
        _, w, idx = blk.gate(xs)
        for t in range(xs.shape[0]):
            for j in range(4):
                e = int(idx[t, j])
                gu = blk.experts.gate_up_proj[e] @ xs[t]
                f = blk.experts.down_proj[e] @ (torch.nn.functional.silu(gu[:32]) * gu[32:])
                n, g = float(f.norm()), float(w[t, j])
                exp[li, 1, cls[t], :, e] += [1, g, n, g * n]
    np.testing.assert_allclose(acc, exp, rtol=1e-5, atol=1e-6)
    assert "forward" not in model.model.language_model.layers[0].mlp.experts.__dict__     # undone


def test_router_mask_off_is_the_stock_router(tiny):
    torch, _, model = tiny
    blk = P.moe_blocks(model)[0][1]
    x = torch.randn(13, 64)
    with torch.no_grad():
        a = blk.gate(x)
        P.install_block_router_mask(blk)
        b = blk.gate(x)
    for u, v in zip(a, b):
        assert torch.equal(u, v)


@pytest.mark.parametrize("layout", ["fused", "per_expert"])
def test_masking_equals_slicing_and_reload(tiny, tmp_path, layout):
    torch, cls_, model = tiny
    src = tmp_path / "src"
    if layout == "fused":
        save_fused(model, src)
    else:
        model.save_pretrained(src)                               # transformers 5.16.1 writes experts.<j>.* tensors
    assert P.plan_slice(src, tiny_keep())[1]["layout"] == layout
    keep = tiny_keep()
    kf = keep_file(tmp_path / "keep.json", keep)
    P.slice_checkpoint(src, kf, tmp_path / "out", allow_other_source=True)
    pruned, info = cls_.from_pretrained(tmp_path / "out", output_loading_info=True)
    assert not any(info[k] for k in ("missing_keys", "unexpected_keys", "mismatched_keys"))
    assert pruned.config.text_config.num_experts == 8
    ids = torch.randint(0, 512, (1, 48), generator=torch.Generator().manual_seed(2))
    routers = P.install_router_masks(model)
    counts = torch.zeros(4, 16, dtype=torch.long)
    with torch.no_grad():
        P.set_masks(routers, keep, counts)
        masked = model(input_ids=ids).logits
        P.set_masks(routers, None)
        full = model(input_ids=ids).logits
        small = pruned.eval()(input_ids=ids).logits
    torch.testing.assert_close(small, masked, rtol=1e-4, atol=1e-5)
    assert not torch.allclose(full, masked, atol=1e-3)
    for li in range(4):                                         # dropped experts never route under the mask
        assert counts[li, [e for e in range(16) if e not in keep[li]]].sum() == 0
        assert counts[li].sum() == 48 * 4
    for name, p in pruned.state_dict().items():                  # everything outside the experts and routers untouched
        if ".mlp.experts." not in name and not name.endswith(".mlp.gate.weight"):
            assert torch.equal(p, model.state_dict()[name]), name
    r = P.ms1_layer_equivalence(src, tmp_path / "out", keep, [0, 3], n_tokens=256)
    assert r["ok"], r
    assert P.ms1_bytes(src, tmp_path / "out", keep)["ok"]
    assert P.ms1_census(tmp_path / "out", src, 8, pinned=False)["ok"]


def test_layer_equivalence_detects_a_wrong_router_row(tiny, tmp_path):
    torch, _, model = tiny
    save_fused(model, tmp_path / "src")
    keep = tiny_keep()
    P.slice_checkpoint(tmp_path / "src", keep_file(tmp_path / "keep.json", keep), tmp_path / "out",
                       allow_other_source=True)
    name = f"{PRE}.0.mlp.gate.weight"
    for n, dt, sh, fp, s, e in P.iter_tensors(P.weight_files(tmp_path / "out")):
        if n == name:                                            # swap two router rows
            row = (e - s) // sh[0]
            with open(fp, "r+b") as f:
                f.seek(s)
                a, b = f.read(row), f.read(row)
                f.seek(s)
                f.write(b + a)
    assert not P.ms1_layer_equivalence(tmp_path / "src", tmp_path / "out", keep, [0], n_tokens=128)["ok"]


def test_select_row_identity_and_pruned_model_nll(tiny, tmp_path):
    torch, cls_, model = tiny
    save_fused(model, tmp_path / "src")
    keep = tiny_keep()
    P.slice_checkpoint(tmp_path / "src", keep_file(tmp_path / "keep.json", keep), tmp_path / "out",
                       allow_other_source=True)
    pruned = cls_.from_pretrained(tmp_path / "out").eval()
    routers = P.install_router_masks(model)
    enc = _enc(torch.randint(0, 512, (30,), generator=torch.Generator().manual_seed(5)).numpy())
    keeps = {"reap": [list(range(16))] * 4, "frequency": keep}
    r = P.select_row(model, routers, keeps, enc, "cpu")
    assert r["n_ans"] == 6 and math.isclose(r["nll"]["reap"], r["nll"]["ref"], rel_tol=1e-6)
    assert abs(r["kl"]["reap"]) < 1e-5 and r["kl"]["frequency"] > 0
    with torch.no_grad():
        lp = torch.log_softmax(P.forward_logits(pruned, enc, "cpu", enc.ans_pos).float(), -1)
    nll = float(-lp.gather(-1, torch.as_tensor(enc.gold)[:, None]).sum())
    assert math.isclose(r["nll"]["frequency"], nll, rel_tol=1e-4)
    assert all(rt._prune_mask is None for rt in routers)


def test_calibrate_rows_halves_and_classes(tiny):
    torch, _, model = tiny
    stats = P.ReapStats(4, 16, 4, "cpu")
    undo = P.instrument_experts(model, stats)
    rows = [(i, _enc(torch.randint(0, 512, (20 + i,), generator=torch.Generator().manual_seed(i)).numpy()))
            for i in range(3)]
    seen = []
    P.calibrate_rows(model, stats, rows, "cpu", seen.append)
    undo()
    acc = stats.numpy()
    assert seen == [0, 1, 2] and stats.rows.tolist() == [2, 1]
    assert acc[:, 0, :, 0].sum() == 4 * 4 * (20 + 22) and acc[:, 1, :, 0].sum() == 4 * 4 * 21
    assert stats.tokens[:, 2].tolist() == [12, 6] and stats.tokens[:, 1].sum() == 0


def test_hf_load_check_on_a_tiny_pruned_dir(tiny, tmp_path):
    torch, _, model = tiny
    save_fused(model, tmp_path / "src")
    P.slice_checkpoint(tmp_path / "src", keep_file(tmp_path / "keep.json", tiny_keep()), tmp_path / "out",
                       allow_other_source=True)
    import argparse
    rc = P.cmd_ms1_hf(argparse.Namespace(pruned=tmp_path / "out", out=tmp_path / "ms1"))
    doc = json.loads((tmp_path / "ms1" / "hf.json").read_text())
    assert rc == 0 and doc["ok"] and doc["experts_router_rows"] == [[8, 8]]


# ------------------------------------------------------------------------------------------------- Env A: real processor

def test_render_with_the_qwen36_processor(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("swift")
    if not (QWEN36_BASE / "preprocessor_config.json").exists():
        pytest.skip("Qwen3.6 base snapshot not cached")
    from PIL import Image

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("IMAGE_MIN_TOKEN_NUM", "64")
    monkeypatch.setenv("IMAGE_MAX_TOKEN_NUM", "16384")
    monkeypatch.setattr(P, "IMAGE_ROOT", tmp_path / "img")
    img = tmp_path / "img" / "e" / "x.png"
    img.parent.mkdir(parents=True)
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (200, 300, 3), dtype=np.uint8)).save(img)
    answer = '{"final_answer": "melanoma", "rationale": "Pigmented."}'
    row = {"messages": [{"role": "system", "content": "You are a medical vision-language assistant."},
                        {"role": "user", "content": "<image>Which finding? Respond with a JSON object."},
                        {"role": "assistant", "content": answer}], "images": [str(img)]}
    data = tmp_path / "d.jsonl"
    data.write_text(json.dumps(row) + "\n")
    enc_obj = P.RowEncoder(QWEN36_BASE, data, 8192, str(tmp_path / "img"))
    item = {"line": 0, "offset": 0, "length": data.stat().st_size}
    enc, reason, _ = enc_obj.encode_item(item)
    assert reason is None and enc is not None
    tok = enc_obj.template.tokenizer
    assert int((enc.cls == 1).sum()) == int(enc.image_grid_thw.prod()) // 4 >= 64     # IMAGE_MIN_TOKEN_NUM 64
    gold = tok.decode(enc.gold.tolist())
    assert gold.startswith(answer) and gold.rstrip("\n").endswith("<|im_end|>") and "<think>" not in gold  # empty think: no loss
    prompt = tok.decode(enc.input_ids[:enc.ans_pos[0] + 1].tolist())
    assert prompt.endswith("<think>\n\n</think>\n\n") and "You are a medical" in prompt
    assert enc.mm_token_type_ids is not None and int((enc.mm_token_type_ids == 1).sum()) == int((enc.cls == 1).sum())
    s = enc_obj.summary({**item, "ids_sha256": enc.ids_sha256})
    assert s["ok"] and s["n_tokens"] == enc.n_tokens
    with pytest.raises(ValueError, match="rendering differs"):
        enc_obj.encode_item({**item, "ids_sha256": "0" * 64})
    short = P.RowEncoder(QWEN36_BASE, data, 32, str(tmp_path / "img"))
    assert short.encode_item(item)[1] == "too_long"
    monkeypatch.setattr(P, "IMAGE_ROOT", tmp_path / "elsewhere")
    with pytest.raises(ComplianceError):
        enc_obj.encode_item(item)


# ------------------------------------------------------------------------------------------------- CLI glue (CPU)

def _work(tmp_path, n_cal=8, n_sel=6, fp="fp"):
    work = tmp_path / "work"
    work.mkdir()
    rows = {"n_cal": n_cal, "model_fingerprint": fp, "model": "/m",
            "pools": {"cal": [{"line": i} for i in range(2 * n_cal)], "sel": [{"line": 100 + i} for i in range(n_sel)],
                      "ms1": []}}
    (work / "rows.json").write_text(json.dumps(rows))
    return work


def _shard(work, plan, w, rows, rng, fp="fp", partial=False, L_=3, E_=10):
    acc = np.zeros((L_, 2, 3, 4, E_))
    for r in rows:
        acc[:, r % 2] += _acc(rng, L_, E_)[:, 0]
    name = f"shard_{plan}_w{w}{'.partial' if partial else ''}.npz"
    P._save_shard(P._calib_dir(work) / name, acc, list(rows), np.zeros((2, 3), np.int64), {"model_fingerprint": fp})
    return acc


def test_calibrate_plan_merge_and_resume(tmp_path):
    rng = np.random.default_rng(0)
    work = _work(tmp_path)
    plan = P.cmd_calibrate_plan(work, 8, 3)
    assert sorted(sum(plan["assign"], [])) == list(range(8))
    a0 = _shard(work, plan["plan"], 0, plan["assign"][0], rng)
    a1 = _shard(work, plan["plan"], 1, plan["assign"][1], rng)
    a2 = _shard(work, plan["plan"], 2, plan["assign"][2][:1], rng, partial=True)      # worker 2 died after 1 row
    with pytest.raises(SystemExit, match="incomplete"):
        P.cmd_calibrate_merge(work, 8)
    plan2 = P.cmd_calibrate_plan(work, 8, 2)                                        # the resume
    assert sorted(sum(plan2["assign"], [])) == plan["assign"][2][1:] and plan2["already_done"] == 8 - len(
        plan["assign"][2][1:])
    b = [_shard(work, plan2["plan"], w, plan2["assign"][w], rng) for w in range(2)]
    _shard(work, plan["plan"], 0, plan["assign"][0][:1], rng, partial=True)            # stale partial: superseded
    P.cmd_calibrate_merge(work, 8)
    with np.load(work / "stats.npz") as z:
        np.testing.assert_allclose(z["acc"], a0 + a1 + a2 + b[0] + b[1])
        assert int(z["n_cal"]) == 8
    assert json.loads((work / "stats.json").read_text())["n_cal"] == 8
    _shard(work, "beef", 0, [8, 9], rng, fp="other")                                 # doubling rows, foreign model
    plan3 = P.cmd_calibrate_plan(work, 16, 2)
    assert sorted(sum(plan3["assign"], [])) == list(range(10, 16))
    for w in range(2):
        _shard(work, plan3["plan"], w, plan3["assign"][w], rng)
    with pytest.raises(SystemExit, match="another model"):
        P.cmd_calibrate_merge(work, 16)


def _stats(work, acc, n_cal):
    np.savez(work / "stats.npz", acc=acc, tokens=np.zeros((2, 3), np.int64), n_cal=np.asarray(n_cal))


def _parts(work, nll_by_c, n_sel=6, workers=2):
    cands = json.loads((work / "candidates.json").read_text())
    tag = cands["candidates_sha256"][:12]
    for w in range(workers):
        with open(P._select_dir(work) / f"part_{tag}_w{w}.jsonl", "w") as f:
            for i in range(w, n_sel, workers):
                f.write(json.dumps({"idx": i, "line": i, "n_ans": 10, "nll": {"ref": 5.0, **{c: 10 * v for c, v in
                                    nll_by_c.items()}}, "kl": {c: 0.1 for c in P.CRITERIA}}) + "\n")


def test_precheck_and_decide(tmp_path):
    rng = np.random.default_rng(1)
    work = _work(tmp_path)
    acc = _acc(rng, 3, 10)
    acc[:, 1] = acc[:, 0]                                       # identical halves: Jaccard 1
    _stats(work, acc, 8)
    assert P.cmd_select_precheck(work, 4, 1) == 0
    cands = json.loads((work / "candidates.json").read_text())
    assert set(cands["keeps"]) == set(P.CRITERIA) and not cands["doubled"]
    _parts(work, {"reap": 0.6, "frequency": 0.5, "ean": 0.7, "reap_modality": 0.8})
    assert P.cmd_select_decide(work) == 0
    keep = json.loads((work / "keep_experts.json").read_text())
    rep = json.loads((work / "select_report.json").read_text())
    assert keep["criterion"] == "frequency" and keep["keep"] == cands["keeps"]["frequency"] and keep["k"] == 4
    assert math.isclose(rep["results"]["frequency"]["nll"], 0.5) and rep["answer_tokens"] == 60
    (work / "keep_experts.json").unlink()
    lines = (P._select_dir(work) / f"part_{cands['candidates_sha256'][:12]}_w1.jsonl").read_text().splitlines()
    (P._select_dir(work) / f"part_{cands['candidates_sha256'][:12]}_w1.jsonl").write_text(lines[0] + "\n")
    with pytest.raises(SystemExit, match="incomplete"):
        P.cmd_select_decide(work)
    # unstable halves, not doubled: every candidate below 0.8 -> exit 3 before any GPU selection
    acc2 = _acc(np.random.default_rng(2), 3, 40)
    acc2[:, 1] = _acc(np.random.default_rng(3), 3, 40)[:, 0]
    _stats(work, acc2, 8)
    assert P.cmd_select_precheck(work, 4, 1) == 3
    _stats(work, acc2, 16)                                      # after doubling: no second doubling
    assert P.cmd_select_precheck(work, 4, 1) == 0
    _parts(work, {"reap": 0.6, "frequency": 0.5, "ean": 0.7, "reap_modality": 0.8})
    assert P.cmd_select_decide(work) == 0
    assert json.loads((work / "select_report.json").read_text())["decision"]["jaccard_below_threshold_after_doubling"]


def test_decide_exits_3_when_the_chosen_keep_set_is_unstable(tmp_path):
    work = _work(tmp_path)
    acc = _acc(np.random.default_rng(4), 3, 40)
    acc[:, 1] = acc[:, 0]
    _stats(work, acc, 8)
    assert P.cmd_select_precheck(work, 4, 1) == 0
    cands = json.loads((work / "candidates.json").read_text())
    cands["half_split"]["frequency"]["mean"] = 0.5                 # pretend only frequency is unstable
    (work / "candidates.json").write_text(json.dumps(cands))
    _parts(work, {"reap": 0.6, "frequency": 0.5, "ean": 0.7, "reap_modality": 0.8})
    assert P.cmd_select_decide(work) == 3 and not (work / "keep_experts.json").exists()


def test_rows_cli_with_the_qwen36_processor_and_a_spawn_pool(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("swift")
    if not (QWEN36_BASE / "preprocessor_config.json").exists():
        pytest.skip("Qwen3.6 base snapshot not cached")
    from PIL import Image

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(P, "IMAGE_ROOT", P.IMAGE_ROOT)
    img_root = tmp_path / "img"
    data, meta = make_data(tmp_path, {f"e{i:02d}": 3 for i in range(24)})
    md = json.dumps({"predicted_metadata": {"modality": "mri"}, "perception_rationale": "x"})
    rows = [json.loads(x) for x in data.read_text().splitlines()]
    metas = [json.loads(x) for x in meta.read_text().splitlines()]
    rng = np.random.default_rng(0)
    for r, m in zip(rows, metas):
        p = Path(r["images"][0])
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)).save(p)
        r["messages"][1]["content"] = md if m["container"] == "json:metadata_official" else '{"final_answer": "a"}'
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    work = tmp_path / "work"
    assert P.main(["rows", "--model", str(QWEN36_BASE), "--work", str(work), "--data", str(data), "--meta", str(meta),
                   "--no-pin", "--image-root", str(img_root), "--n-sel", "4", "--n-cal", "4", "--workers", "2"]) == 0
    doc = json.loads((work / "rows.json").read_text())
    pools = doc["pools"]
    assert [len(pools[k]) for k in ("sel", "ms1", "cal")] == [4, 20, 8]
    assert doc["summary"]["ms1"]["container"] == {"json:final_answer_rationale": 14, "json:metadata_official": 6}
    assert all(r["n_tokens"] > r["n_image_tokens"] >= 64 and r["ids_sha256"] for p in pools.values() for r in p)
    assert len((work / "smoke.jsonl").read_text().splitlines()) == 8
    enc = P.RowEncoder(QWEN36_BASE, data, 8192, str(img_root))
    e, reason, _ = enc.encode_item(pools["cal"][3])                # a worker renders the same tokens
    assert reason is None and e.ids_sha256 == pools["cal"][3]["ids_sha256"]
    with pytest.raises(SystemExit):
        P.main(["rows", "--model", str(QWEN36_BASE), "--work", str(work), "--data", str(data), "--meta", str(meta),
                "--image-root", str(img_root)])                     # --image-root without --no-pin


def test_read_part_ignores_and_repairs_a_broken_last_line(tmp_path):
    p = tmp_path / "part.jsonl"
    p.write_text(json.dumps({"idx": 0, "n_ans": 1}) + "\n" + json.dumps({"idx": 2, "n_ans": 1}) + "\n" + '{"idx": 4, "n')
    assert [r["idx"] for r in P.read_part(p)] == [0, 2]
    assert p.read_text().endswith('"n')                                  # untouched without repair
    assert [r["idx"] for r in P.read_part(p, repair=True)] == [0, 2]
    assert p.read_text().endswith("\n") and len(p.read_text().splitlines()) == 2
    assert P.read_part(tmp_path / "missing.jsonl") == []


def test_select_row_counts_routes_under_inference_mode(tiny):
    torch, _, model = tiny
    routers = P.install_router_masks(model)
    keep = tiny_keep()
    enc = _enc(torch.randint(0, 512, (25,), generator=torch.Generator().manual_seed(9)).numpy())
    counts = torch.zeros(2, 4, 16, dtype=torch.long)
    P.select_row(model, routers, {"reap": keep, "frequency": [list(range(16))] * 4}, enc, "cpu", counts)
    assert counts[0].sum() == 4 * 25 * 4 and counts[1].sum() == 4 * 25 * 4
    for li in range(4):
        assert counts[0, li, [e for e in range(16) if e not in keep[li]]].sum() == 0


def test_ms1_report_carries_the_versions_the_moe_gate_requires(tmp_path):
    """The report `ms1 --part report` writes from the three parts is the one tools/moe/moe_gate.py accepts: it carries
    the transformers version of the hf part and the vLLM version, TP and trust_remote_code of the vLLM part (MS1:
    'transformers 5.16.1 loads ...; vLLM 0.32.0 loads at TP 1 with trust_remote_code false'). CPU only, no model."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("moe_gate_for_prune_tests",
                                                  Path(__file__).resolve().parents[1] / "tools" / "moe" / "moe_gate.py")
    G = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(G)
    out = tmp_path / "ms1"
    out.mkdir()
    (out / "static.json").write_text(json.dumps({"ok": True, "checks": {"bytes": {"ok": True}}}))
    (out / "vllm.log").write_text("INFO Using TRITON Unquantized MoE backend out of potential backends: ['TRITON']\n")
    smoke = tmp_path / "smoke" / "v0-1"
    smoke.mkdir(parents=True)
    (smoke / "logging.jsonl").write_text("".join(json.dumps(r) + "\n" for r in (
        [{"loss": 1.0 - s / 100, "grad_norm": 1.0, "global_step/max_steps": f"{s}/20"} for s in range(1, 21)] +
        [{"train_runtime": 10.0, "global_step/max_steps": "20/20"}])))

    def report(tf: str, vl: str, tp: int = 1, trust: bool = False):
        (out / "hf.json").write_text(json.dumps({"ok": True, "transformers": tf}))
        (out / "vllm.json").write_text(json.dumps({"ok": True, "vllm": vl, "n": 20, "parsed": 20, "truncated": 0,
                                                   "tensor_parallel_size": tp, "trust_remote_code": trust,
                                                   "status": {"ok": 20}, "load_seconds": 1.0}))
        P.main(["ms1", "--part", "report", "--out", str(out), "--smoke-run", str(tmp_path / "smoke")])
        return json.loads((out / "ms1_report.json").read_text())

    rep = report("5.16.1", "0.32.0")
    assert rep["ok"] is True and rep["hf"]["transformers"] == "5.16.1" and rep["vllm"]["vllm"] == "0.32.0"
    assert G.ms1_report_problems(rep) == ([], [])
    for args in (("5.19.0", "0.32.0"), ("5.16.1", "0.19.1"), ("5.16.1", "0.32.0", 2), ("5.16.1", "0.32.0", 1, True)):
        assert G.ms1_report_problems(report(*args))[1], args            # not run as pre-registered: refused


def test_slice_refuses_a_non_empty_folder_it_did_not_write(tmp_path):
    """V3's finding: slice unlinks *.safetensors in its --out; a typo naming another model folder must not lose its
    weights. Refused before anything is written unless the folder is new, empty or an earlier slice's output."""
    other = tmp_path / "eval_moe_like" / "release_pkg"
    other.mkdir(parents=True)
    (other / "model.safetensors").write_bytes(b"weights of another model")
    with pytest.raises(SystemExit, match="not empty and holds no prune_manifest.json"):
        P.slice_checkpoint(tmp_path / "missing_model", tmp_path / "keep.json", other)
    assert (other / "model.safetensors").read_bytes() == b"weights of another model"
